"""Ticket 08 del mapa littlebit-moe (vigia/.scratch/littlebit-moe): NanoQuant sobre Granite MoE, brazo A (por experto).
NanoQuant es de SamsungLabs (github.com/SamsungLabs/NanoQuant, Apache 2.0, commit a9e0a43). Corre en Colab con ese
paquete instalado y transformers==4.51.3, la versión que fija NanoQuant. Los cambios van todos acá, sin tocar el repo:
- los expertos fusionados de Granite se parten en un nn.Linear por experto y proyección (SplitExperts);
- el bloque se ajusta una vez por grupo (q, v, o, k, todos los gate, todos los up, todos los down), no por lineal;
- la importancia del bloque es la media de o_norm de los down de los expertos (en un denso es o_norm de mlp.down_proj);
- los hooks de estadísticas ignoran a los expertos que no reciben tokens en una muestra;
- la pérdida de calibración usa los logits reales de Granite, divididos por logits_scaling.
Uso: python -m colab.nanoquant_moe SALIDA.json [--bits 1.0] [--bloques N] [--semilla 0]
Con --bloques N < 24 es la prueba corta: comprime los N primeros bloques dos veces (pipeline completo y solo init),
sin la fase global de KD, y mide tiempo y perplejidad.
"""

import argparse
import copy
import json
import math
import os
import time

import torch
import torch.nn as nn
import torch.nn.functional as F

MODEL = "ibm-granite/granite-3.1-1b-a400m-base"
SEQ = 2048


class SplitExperts(nn.Module):
    """Un nn.Linear por experto en lugar de GraniteMoeParallelExperts (pesos [E, out, in]), con el mismo
    forward(inputs, expert_size). Con names=("gate", "up") parte la salida en mitades, en el orden del chunk(2)."""

    def __init__(self, weight, names):
        super().__init__()
        E, out, inp = weight.shape
        d = out // len(names)
        self.names, self.num_experts = names, E
        for j, n in enumerate(names):
            lins = nn.ModuleList(nn.Linear(inp, d, bias=False, device=weight.device, dtype=weight.dtype) for _ in range(E))
            for e, lin in enumerate(lins):
                lin.weight.data.copy_(weight[e, j * d:(j + 1) * d])
            setattr(self, n, lins)

    def forward(self, inputs, expert_size):
        xs = inputs.split(expert_size, dim=0)
        return torch.cat([torch.cat([getattr(self, n)[e](xs[e]) for n in self.names], -1)
                          for e in range(self.num_experts)], 0)


def unfuse(model):
    for layer in model.model.layers:
        moe = layer.block_sparse_moe
        moe.input_linear = SplitExperts(moe.input_linear.weight.data, ("gate", "up"))
        moe.output_linear = SplitExperts(moe.output_linear.weight.data, ("down",))
    return model


def load_granite():
    """En lugar de nanoquant.utils.load_utils.load_model, que pasa dtype= y transformers 4.51.3 espera torch_dtype=."""
    from transformers import AutoModelForCausalLM

    m = AutoModelForCausalLM.from_pretrained(MODEL, torch_dtype=torch.bfloat16, attn_implementation="sdpa",
                                             low_cpu_mem_usage=True, device_map={"": "cpu"})
    m.config.use_cache = False
    m.seqlen = SEQ  # NanoQuant lee model.seqlen para el tamaño de las entradas y de las ventanas de evaluación
    return unfuse(m)


def groups(E):
    att = [[f"self_attn.{p}"] for p in ("q_proj", "v_proj", "o_proj", "k_proj")]  # orden de NanoQuant
    exp = [[f"block_sparse_moe.input_linear.{p}.{e}" for e in range(E)] for p in ("gate", "up")]
    return att + exp + [[f"block_sparse_moe.output_linear.down.{e}" for e in range(E)]]


class _Finalize:
    """tune_fact endurece un solo lineal al final; acá endurece el grupo entero."""

    def __init__(self, lins):
        self.lins = lins

    def finalize(self):
        for lin in self.lins:
            lin.finalize()


def patch_nanoquant():
    import nanoquant.modules  # noqa: F401  primero, como main.py: importar core antes rompe por import circular
    from nanoquant.core import compress_model as CM, importance as I
    from nanoquant.utils import load_utils as L, utils as U

    for mod in (U, L, CM):  # NanoQuant no conoce granitemoe
        mod.get_decoder_layers = lambda model: model.model.layers
    orig = I._online_clipping_hook

    def hook(module, inputs, outputs, *a, is_forward=True, **k):
        x = inputs[0] if is_forward else outputs[0]
        if x is None or x.numel() == 0:  # experto sin tokens: la media daría NaN
            return
        return orig(module, inputs, outputs, *a, is_forward=is_forward, **k)

    def loss(embs, lm_logits, model, batch, use_truefisher, model_offload):
        logits = model.lm_head(embs).float() / model.config.logits_scaling
        return F.cross_entropy(logits[:, :-1].flatten(0, 1), batch[:, 1:].reshape(-1).to(logits.device))

    I._online_clipping_hook, I._calculate_loss = hook, loss


def _fit(block, optimizer, eta_min, x, y, imp, kwargs, batch_size, epochs, seed, micro=None):
    """Bucle de tune_nonfact y tune_fact de NanoQuant (Samsung, Apache 2.0) con lotes reales de `micro` muestras.
    NanoQuant hace un forward por muestra y acumula gradientes: con micro = batch_size (el default) los pasos del
    optimizador son los mismos, pero con un forward por lote."""
    micro = micro or batch_size
    assert batch_size % micro == 0
    torch.manual_seed(seed)  # el orden de randperm de set_seed de NanoQuant
    n = x.shape[0]
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=math.ceil(n / batch_size) * epochs,
                                                       eta_min=eta_min)
    for _ in range(epochs):
        order = torch.randperm(n, device="cpu", dtype=torch.long)
        for i in range(0, n, micro):
            idx = order[i:i + micro].to(x.device)
            out = block(x[idx], **kwargs)[0]
            ((out.float() - y[idx].float()).square() * imp).sum().div(batch_size).backward()
            if (i + micro) % batch_size == 0 or i + micro >= n:
                optimizer.step()
                sched.step()
                optimizer.zero_grad(set_to_none=True)


@torch.enable_grad()
def tune_nonfact_b(block, x, y, imp, kwargs, cfg):
    from nanoquant.optimi import AdamW

    params = [m.weight for m in block.modules() if isinstance(m, nn.Linear)]
    for p in params:
        p.requires_grad = True
    _fit(block, AdamW(params, lr=cfg["nonfact_lr"], weight_decay=0), 1e-4 * cfg["nonfact_lr"], x, y, imp, kwargs,
         cfg["nonfact_batch_size"], cfg["nonfact_epochs"], cfg["seed"])
    for p in params:
        p.requires_grad = False
    block.zero_grad(set_to_none=True)


@torch.enable_grad()
def tune_fact_b(block, target, x, y, imp, kwargs, cfg):
    from nanoquant.core.compress_block import get_param_group_config
    from nanoquant.optimi import AdamW

    groups = get_param_group_config(block, binary_lr=cfg["fact_binary_lr"], scale_lr=cfg["fact_scale_lr"],
                                    bias_lr=cfg["fact_bias_lr"])
    _fit(block, AdamW(groups, weight_decay=0), 1e-4 * cfg["fact_scale_lr"], x, y, imp, kwargs,
         cfg["fact_batch_size"], cfg["fact_epochs"], cfg["seed"])
    target.finalize()


def _fp32(v):
    if torch.is_tensor(v):
        return v.float() if v.is_floating_point() else v
    return tuple(map(_fp32, v)) if isinstance(v, tuple) else v


@torch.no_grad()
def check_batched(block, x, kwargs, n=4):
    """Los lotes reales necesitan que los kwargs cacheados con lote 1 (máscara, RoPE) se difundan a n muestras.
    Se compara en una copia fp32: en bf16 el lote cambia el orden de las sumas y algunos tokens cambian de experto
    (la primera corrida midió 1,6e-2 en bf16). Un error de difusión da un error de orden 1 también en fp32."""
    def err(blk, xs, kw):
        ref = torch.cat([blk(xs[j:j + 1], **kw)[0] for j in range(n)]).float()
        return ((blk(xs, **kw)[0].float() - ref).norm() / ref.norm()).item()

    e16 = err(block, x[:n], kwargs)
    e32 = err(copy.deepcopy(block).float(), x[:n].float(), {k: _fp32(v) for k, v in kwargs.items()})
    print(f"error relativo lote real contra muestra por muestra: bf16 {e16:.2e}, fp32 {e32:.2e}", flush=True)
    assert e32 < 1e-3, e32
    return e32


@torch.no_grad()
def compress_blocks(model, fp_model, dataloader, cfg, n_blocks):
    """Copia de nanoquant.core.compress_model.compress_block_recon (Samsung, Apache 2.0) con ajuste por grupo
    y lotes reales."""
    from nanoquant.core.compress_block import factorize_and_replace
    from nanoquant.utils.load_utils import cache_inputs_and_kwargs
    from nanoquant.utils.utils import calculate_ranks, cleanup_memory, find_layers, set_seed

    set_seed(cfg["seed"])
    dev = "cuda"
    for m in (model, fp_model):
        m.cpu()
        m.gradient_checkpointing_disable()
        m.eval()
        m.config.use_cache = False
    q_blocks, fp_blocks = model.model.layers, fp_model.model.layers
    E = model.config.num_local_experts
    grps = groups(E)
    ranks = calculate_ranks(model, [n for g in grps for n in g], cfg)
    original_inputs, kwargs = cache_inputs_and_kwargs(fp_model, dataloader, dev)
    kwargs = {k: v.detach() if isinstance(v, torch.Tensor) else v for k, v in kwargs.items()}
    kwargs["use_cache"] = False
    if "past_key_value" in kwargs:
        kwargs["past_key_value"] = None
    compressed_inputs = original_inputs.clone()
    n, secs = cfg["num_calib_samples"], []
    for i in range(n_blocks):
        t0 = time.time()
        cleanup_memory()
        q_block, fp_block = q_blocks[i].to(dev), fp_blocks[i].to(dev)
        target = torch.zeros_like(original_inputs)
        for j in range(n):
            target[j:j + 1] = fp_block(original_inputs[j:j + 1].to(dev), **kwargs)[0].cpu()
        sub = find_layers(q_block)
        imp = torch.stack([sub[f"block_sparse_moe.output_linear.down.{e}"].o_norm for e in range(E)]).mean(0).to(dev)
        x, y = compressed_inputs.to(dev), target.to(dev)
        if i == 0:
            check_batched(q_block, x, kwargs)
        for g in grps:
            if cfg["tune_nonfact"]:
                tune_nonfact_b(q_block, x, y, imp, kwargs, cfg)
            lins = [factorize_and_replace(q_block, name, ranks[f"{i}.{name}"], cfg)[0] for name in g]
            if cfg["tune_fact"]:
                tune_fact_b(q_block, _Finalize(lins), x, y, imp, kwargs, cfg)
            cleanup_memory()
        fp_blocks[i] = fp_block.cpu()
        original_inputs = target
        for j in range(n):
            compressed_inputs[j:j + 1] = q_block(compressed_inputs[j:j + 1].to(dev), **kwargs)[0].cpu()
        q_blocks[i] = q_block.cpu()
        del q_block, fp_block, x, y
        secs.append(time.time() - t0)
        print(f"bloque {i}: {secs[-1]:.0f} s", flush=True)
    return model, secs, ranks


def run(args, solo_init, log):
    from nanoquant.core.compress_model import compress_model_recon
    from nanoquant.core.importance import collect_stats, get_shrunk_stats, register_stats
    from nanoquant.modules.hub import NanoQuantConfigDataclass
    from nanoquant.utils.data_utils import get_calib_loader, get_test_loaders, prepare_dataset
    from nanoquant.utils.eval_utils import evaluate_ppl
    from nanoquant.utils.load_utils import load_tokenizer

    cfg = NanoQuantConfigDataclass(model_id=MODEL, bits=args.bits, seed=args.semilla, seqlen=SEQ,
                                   tune_nonfact=not solo_init, tune_fact=not solo_init,
                                   tune_model=not solo_init and args.bloques == 24).to_dict()
    model, fp_model = load_granite(), load_granite()
    _, test = get_test_loaders("wikitext2", seqlen=SEQ, model_name=MODEL)
    if "ppl_base" not in log:
        log["ppl_base"] = evaluate_ppl(fp_model, test, "cuda", "wikitext2", None, verbose=False)
        log["nll_ventanas_base"] = nll_per_window(fp_model, test)
        fp_model.cpu()
    dataloader = get_calib_loader(prepare_dataset(MODEL, cfg), load_tokenizer(MODEL), cfg["num_calib_samples"],
                                  cfg["seed"], SEQ)
    t0 = time.time()
    stats = collect_stats(model, dataloader, "cuda", strategy=cfg["calib_strategy"])
    nan = sum(int(torch.isnan(v).any()) for d in ("i_norm", "o_norm") for v in stats[d].values())
    model = register_stats(model, get_shrunk_stats(stats, shrinkage=cfg["calib_shrinkage"]))
    t_stats = time.time() - t0
    model, secs, ranks = compress_blocks(model, fp_model, dataloader, cfg, args.bloques)
    t_kd = 0.0
    if cfg["tune_model"]:
        t0 = time.time()
        model = compress_model_recon(model, fp_model, dataloader, cfg)
        t_kd = time.time() - t0
    ppl = evaluate_ppl(model, test, "cuda", "wikitext2", None, verbose=False)
    nll = nll_per_window(model, test)
    print(f"ppl NanoQuant {ppl:.3f} | ppl de nll_per_window {math.exp(sum(nll) / (len(nll) * (SEQ - 1))):.3f}")
    rangos = {k: v for k, v in ranks.items() if k.startswith("0.") and ("self_attn" in k or k.endswith(".0"))}
    return {"ppl": ppl, "nll_ventanas": nll, "seg_estadisticas": t_stats, "seg_por_bloque": secs, "seg_kd": t_kd,
            "stats_con_nan": nan, "rangos_bloque0": rangos}


VARIANTES = (("g0.4", 0.4, 1), ("g0.2", 0.2, 1), ("g0.6", 0.6, 1), ("g0.4_fact4", 0.4, 4))  # nombre, shrinkage, fact_batch_size


def sweep(args, log):
    """Ticket 09: estadísticas una sola vez; por variante, un modelo nuevo con los N primeros bloques comprimidos,
    sin la fase global de KD. El shrinkage se aplica después de juntar las estadísticas."""
    from nanoquant.core.importance import collect_stats, get_shrunk_stats, register_stats
    from nanoquant.modules.hub import NanoQuantConfigDataclass
    from nanoquant.utils.data_utils import get_calib_loader, get_test_loaders, prepare_dataset
    from nanoquant.utils.eval_utils import evaluate_ppl
    from nanoquant.utils.load_utils import load_tokenizer
    from nanoquant.utils.utils import cleanup_memory

    base = NanoQuantConfigDataclass(model_id=MODEL, bits=args.bits, seed=args.semilla, seqlen=SEQ,
                                    tune_model=False).to_dict()
    fp_model = load_granite()
    _, test = get_test_loaders("wikitext2", seqlen=SEQ, model_name=MODEL)
    log["ppl_base"] = evaluate_ppl(fp_model, test, "cuda", "wikitext2", None, verbose=False)
    log["nll_ventanas_base"] = nll_per_window(fp_model, test)
    fp_model.cpu()
    dataloader = get_calib_loader(prepare_dataset(MODEL, base), load_tokenizer(MODEL), base["num_calib_samples"],
                                  base["seed"], SEQ)
    t0 = time.time()
    stats = collect_stats(load_granite(), dataloader, "cuda", strategy=base["calib_strategy"])
    log["seg_estadisticas"] = time.time() - t0
    for nombre, gamma, fact_bs in VARIANTES:
        cfg = base | {"calib_shrinkage": gamma, "fact_batch_size": fact_bs}
        model = register_stats(load_granite(), get_shrunk_stats(stats, shrinkage=gamma))
        model, secs, _ = compress_blocks(model, fp_model, dataloader, cfg, args.bloques)
        log[nombre] = {"shrinkage": gamma, "fact_batch_size": fact_bs, "seg_por_bloque": secs,
                       "ppl": evaluate_ppl(model, test, "cuda", "wikitext2", None, verbose=False),
                       "nll_ventanas": nll_per_window(model, test)}
        print(nombre, log[nombre]["ppl"], [round(s) for s in secs], flush=True)
        json.dump(log, open(args.salida, "w"), indent=1)
        del model
        cleanup_memory()


@torch.no_grad()
def nll_per_window(model, testenc):
    """NLL sumada por ventana, con las ventanas de evaluate_ppl: la regla 2 hace bootstrap pareado sobre ellas."""
    ids = testenc.input_ids if hasattr(testenc, "input_ids") else testenc
    model.to("cuda").eval()
    out = []
    for i in range(ids.numel() // SEQ):
        x = ids[:, i * SEQ:(i + 1) * SEQ].to("cuda")
        logits = model(x).logits[0, :-1].float()
        out.append(float(F.cross_entropy(logits, x[0, 1:], reduction="sum")))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("salida")
    ap.add_argument("--bits", type=float, default=1.0)
    ap.add_argument("--bloques", type=int, default=24)
    ap.add_argument("--semilla", type=int, default=0)
    ap.add_argument("--barrido", action="store_true", help="ticket 09: las VARIANTES sobre los N primeros bloques")
    args = ap.parse_args()
    patch_nanoquant()
    ram = os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES") / 1e9
    log = {"config": vars(args) | {"modelo": MODEL, "nanoquant": "a9e0a43"}, "ram_vm_gb": round(ram, 1)}
    if args.barrido:
        return sweep(args, log)
    modos = [("completo", False)] + ([("solo_init", True)] if args.bloques < 24 else [])
    for nombre, solo_init in modos:
        log[nombre] = run(args, solo_init, log)
        print(nombre, json.dumps(log[nombre]), flush=True)
        json.dump(log, open(args.salida, "w"), indent=1)
    print("ppl_base", log["ppl_base"], flush=True)


if __name__ == "__main__":
    main()
