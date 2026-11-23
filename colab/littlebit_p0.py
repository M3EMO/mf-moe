"""P0 del mapa littlebit-moe (vigia/.scratch/littlebit-moe, ticket 03): con los mismos bits por peso, ¿una base
binaria compartida entre los expertos de una capa (brazo B) reconstruye mejor que LittleBit por experto (brazo A)?
Solo inicialización (Dual-SVID + Joint-ITQ), sin QAT ni entrenamiento, en CPU. Reimplementado desde los papers
(arXiv:2506.13771 y LittleBit-2); el código de Samsung es CC BY-NC y no se copia.
Se comprimen solo los expertos; atención, router y embeddings quedan en bf16. Gate, up y down van por separado.
Uso: python -m colab.littlebit_p0 SALIDA.json [--ventanas 16] [--bits 1.0,0.55,0.3,0.1] [--semilla 0] [--solo-pesos]
"""

import argparse
import json
import time

import pyarrow.parquet as pq
import torch
from huggingface_hub import hf_hub_download
from transformers import AutoModelForCausalLM, AutoTokenizer

MODEL = "ibm-granite/granite-3.1-1b-a400m-base"
WIKI = ("Salesforce/wikitext", "wikitext-2-raw-v1/test-00000-of-00001.parquet")
SEQ = 2048
B, A = 512, 1024  # cada matriz de experto como [lado interno, lado del residual]; down se traspone


def rank_per_expert(bpw, a=A, b=B):
    return max(8, int((a * b * bpw - 16 * (a + b)) / (a + b + 16)) // 8 * 8)


def bits_per_expert(r, a=A, b=B):
    return (r * (a + b + 16) + 16 * (a + b)) / (a * b)


def rank_shared(bpw, e, a=A, b=B):
    return max(8, int((e * a * b * bpw - 16 * a - 16 * e * b) / (a + e * b + 16 + 16 * e)) // 8 * 8)


def bits_shared(r, e, a=A, b=B):
    return (r * a + 16 * (r + a) + e * (b * r + 16 * (b + r))) / (e * a * b)


def sgn(x):
    return torch.where(x >= 0, 1.0, -1.0)


def itq(X, n_iter, gen):
    """Rotación R que acerca X @ R a los vértices del hipercubo (Procrustes); X: [..., n, r]."""
    r = X.shape[-1]
    R = torch.linalg.qr(torch.randn(*X.shape[:-2], r, r, generator=gen))[0]
    for _ in range(n_iter):
        U, _, Vh = torch.linalg.svd(sgn(X @ R).transpose(-1, -2) @ X)
        R = Vh.transpose(-1, -2) @ U.transpose(-1, -2)
    return R


def rank_one(M):
    """Par de vectores no negativos de la SVD de rango 1 de M ≥ 0."""
    U, S, Vh = torch.linalg.svd(M, full_matrices=False)
    s = S[..., :1].sqrt()
    return (U[..., :, 0] * s).abs(), (Vh[..., 0, :] * s).abs()


def compress(W, r, shared, mode, gen, n_iter=50):
    """W: [E, b, a]. mode: 'bin' (LittleBit), 'fp' (mismo rango sin binarizar) o 'rand' (signos al azar)."""
    E, b, a = W.shape
    if shared:  # una V de [r, a] para los E expertos, sobre el lado del residual
        Uf, S, Vh = torch.linalg.svd(W.reshape(E * b, a), full_matrices=False)
        s = S[:r].sqrt()
        U, V = (Uf[:, :r] * s).reshape(E, b, r), s[:, None] * Vh[:r]
    else:
        Uf, S, Vh = torch.linalg.svd(W, full_matrices=False)
        s = S[:, :r].sqrt()
        U, V = Uf[..., :r] * s[:, None, :], s[:, :, None] * Vh[:, :r]
    if mode == "fp":
        return U @ V
    if shared:
        R = itq(torch.cat([U.reshape(E * b, r), V.T]), n_iter, gen)
        U, V = U @ R, R.T @ V
    else:
        R = itq(torch.cat([U, V.transpose(-1, -2)], dim=-2), n_iter, gen)
        U, V = U @ R, R.transpose(-1, -2) @ V
    u1, u2 = rank_one(U.abs())
    v1, v2 = rank_one(V.abs())
    sU, sV = sgn(U), sgn(V)
    if mode == "rand":
        sU, sV = sgn(torch.randn(sU.shape, generator=gen)), sgn(torch.randn(sV.shape, generator=gen))
    return (u1[..., :, None] * sU * u2[..., None, :]) @ (v1[..., :, None] * sV * v2[..., None, :])


def compress_model(m, bpw, arm, mode, gen):
    errs = []
    for layer in m.model.layers:
        ex = layer.block_sparse_moe.experts
        gu = ex.gate_up_proj.data.float()
        mats = [gu[:, :B], gu[:, B:], ex.down_proj.data.float().transpose(1, 2)]
        E = gu.shape[0]
        r = rank_shared(bpw, E) if arm == "B" else rank_per_expert(bpw)
        out = [compress(w, r, arm == "B", mode, gen) for w in mats]
        errs += [float((o - w).norm() / w.norm()) for o, w in zip(out, mats)]
        ex.gate_up_proj.data = torch.cat(out[:2], 1).to(ex.gate_up_proj.dtype)
        ex.down_proj.data = out[2].transpose(1, 2).contiguous().to(ex.down_proj.dtype)
    bits = bits_shared(r, E) if arm == "B" else bits_per_expert(r)
    return r, bits, errs


def evaluate(m, ids, n_win, base=None):
    """NLL por ventana; top-k del router por capa; salida del MoE por capa en la ventana 0."""
    tops, outs, hooks = {}, {}, []
    for i, layer in enumerate(m.model.layers):
        moe = layer.block_sparse_moe
        hooks.append(moe.router.register_forward_hook(lambda mod, inp, out, i=i: tops.__setitem__(i, out[0])))
        hooks.append(moe.register_forward_hook(
            lambda mod, inp, out, i=i: outs.__setitem__(i, (out[0] if isinstance(out, tuple) else out).detach())))
    nll, top_all, overlap, layer_err = [], [], [], []
    L = len(m.model.layers)
    with torch.no_grad():
        for w in range(n_win):
            x = ids[:, w * SEQ:(w + 1) * SEQ]
            logits = m(x).logits[0, :-1].float()
            nll.append(float(torch.nn.functional.cross_entropy(logits, x[0, 1:], reduction="sum")))
            t = torch.stack([tops[i] for i in range(L)]).to(torch.int8)
            top_all.append(t)
            if w == 0:
                out0 = [outs[i] for i in range(L)]
            if base is not None:
                k, n_exp = t.shape[-1], m.config.num_local_experts
                oh = lambda z: torch.zeros(*z.shape[:-1], n_exp).scatter_(-1, z.long(), 1.0)
                overlap.append([float(v) for v in (oh(t) * oh(base["top"][w])).sum(-1).mean(-1) / k])
    for h in hooks:
        h.remove()
    if base is not None:
        layer_err = [float((o.float() - b.float()).norm() / b.float().norm()) for o, b in zip(out0, base["out"])]
    return nll, {"top": top_all, "out": out0}, overlap, layer_err


def paired_bootstrap(nll_x, nll_y, ntok, n=2000, seed=0):
    """Diferencia de log-perplejidad x − y, remuestreando ventanas pareadas; IC 95 %."""
    g = torch.Generator().manual_seed(seed)
    x, y = torch.tensor(nll_x), torch.tensor(nll_y)
    idx = torch.randint(len(x), (n, len(x)), generator=g)
    d = (x[idx] - y[idx]).sum(1) / (ntok * len(x))
    return float((x - y).sum() / (ntok * len(x))), float(d.quantile(0.025)), float(d.quantile(0.975))


def weights_sweep(args, bits):
    """Barrido exploratorio del ticket 03: error de pesos B − A por matriz, pareado, con bootstrap sobre las 72."""
    res = {"config": vars(args) | {"modelo": MODEL, "n_iter_itq": 50}, "corridas": {}, "resumen": {}}
    for bpw in bits:
        for arm, mode in (("A", "bin"), ("B", "bin")) + (() if args.sin_fp else (("A", "fp"), ("B", "fp"))):
            t0 = time.time()
            m = AutoModelForCausalLM.from_pretrained(MODEL, dtype=torch.bfloat16)
            r, bits_real, errs = compress_model(m, bpw, arm, mode, torch.Generator().manual_seed(args.semilla))
            del m
            res["corridas"][f"{arm}|{mode}|{bpw}"] = {"rango": r, "bits_reales": bits_real, "error_frob": errs,
                                                     "seg": time.time() - t0}
            print(f"{arm}|{mode}|{bpw}: rango {r}, error medio {sum(errs) / len(errs):.4f}, {time.time() - t0:.0f} s",
                  flush=True)
            json.dump(res, open(args.salida, "w"), indent=1)
        d = torch.tensor(res["corridas"][f"B|bin|{bpw}"]["error_frob"]) - torch.tensor(
            res["corridas"][f"A|bin|{bpw}"]["error_frob"])
        idx = torch.randint(len(d), (2000, len(d)), generator=torch.Generator().manual_seed(0))
        boot = d[idx].mean(1)
        lo, hi = float(boot.quantile(0.025)), float(boot.quantile(0.975))
        res["resumen"][str(bpw)] = {"B_menos_A": float(d.mean()), "ic95": [lo, hi], "B_gana": hi < 0}
        json.dump(res, open(args.salida, "w"), indent=1)
    print(json.dumps(res["resumen"], indent=1))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("salida")
    ap.add_argument("--ventanas", type=int, default=16)
    ap.add_argument("--bits", default="1.0,0.55,0.3,0.1")
    ap.add_argument("--semilla", type=int, default=0)
    ap.add_argument("--solo-pesos", action="store_true", help="solo error de Frobenius por matriz, sin texto")
    ap.add_argument("--sin-fp", action="store_true", help="omite los brazos fp: no dependen de la semilla")
    args = ap.parse_args()
    bits = [float(b) for b in args.bits.split(",")]
    if args.solo_pesos:
        return weights_sweep(args, bits)
    tok = AutoTokenizer.from_pretrained(MODEL)
    text = "\n\n".join(pq.read_table(hf_hub_download(*WIKI, repo_type="dataset")).column("text").to_pylist())
    ids = tok(text, return_tensors="pt").input_ids
    assert ids.shape[1] >= args.ventanas * SEQ, "no hay tantas ventanas en WikiText-2 test"
    load = lambda: AutoModelForCausalLM.from_pretrained(MODEL, dtype=torch.bfloat16).eval()
    res = {"config": vars(args) | {"modelo": MODEL, "seq": SEQ, "tokens_test": ids.shape[1], "n_iter_itq": 50},
           "corridas": {}}
    t0 = time.time()
    nll, base, _, _ = evaluate(load(), ids, args.ventanas)
    res["corridas"]["base"] = {"nll": nll, "seg": time.time() - t0}
    runs = [(bpw, arm, mode) for bpw in bits for arm, mode in (("A", "bin"), ("B", "bin"), ("A", "fp"), ("B", "fp"))]
    runs.append((0.55, "A", "rand"))  # control negativo: la perplejidad tiene que explotar
    ntok = SEQ - 1
    for bpw, arm, mode in runs:
        t0 = time.time()
        m = load()
        r, bits_real, errs = compress_model(m, bpw, arm, mode, torch.Generator().manual_seed(args.semilla))
        nll, _, overlap, layer_err = evaluate(m, ids, args.ventanas, base)
        del m
        res["corridas"][f"{arm}|{mode}|{bpw}"] = {
            "rango": r, "bits_reales": bits_real, "error_frob": errs, "nll": nll, "coincidencia_top8": overlap,
            "error_salida_capa": layer_err, "seg": time.time() - t0}
        json.dump(res, open(args.salida, "w"), indent=1)
        print(f"{arm}|{mode}|{bpw}: rango {r}, ppl {torch.tensor(sum(nll) / (ntok * len(nll))).exp():.2f}, "
              f"{time.time() - t0:.0f} s", flush=True)
    # Regla del ticket 03: B gana un nivel si su log-ppl es menor que la de A y el IC 95 % excluye 0.
    c = res["corridas"]
    res["resumen"] = {}
    for bpw in bits:
        d, lo, hi = paired_bootstrap(c[f"B|bin|{bpw}"]["nll"], c[f"A|bin|{bpw}"]["nll"], ntok)
        res["resumen"][str(bpw)] = {"dlogppl_B_menos_A": d, "ic95": [lo, hi], "B_gana": hi < 0}
    res["resumen"]["B_gana_la_regla"] = sum(v["B_gana"] for v in res["resumen"].values()) >= 2
    json.dump(res, open(args.salida, "w"), indent=1)
    print(json.dumps(res["resumen"], indent=1))


if __name__ == "__main__":
    main()
