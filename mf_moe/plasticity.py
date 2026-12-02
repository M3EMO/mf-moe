"""Plasticidad en 250 tareas: reinicio de neuronas contra reinicio de expertos (ticket 17 del mapa mf-moe-olvido).

Cada tarea es una de las 12 reglas con una permutación propia de los dígitos de la respuesta, y su nombre en la
entrada (`suma.17: ...`): sin el nombre, dos cifrados de la misma regla piden respuestas opuestas a la misma entrada.
Cada tarea recibe 1 000 pasos fijos, sin repetición. Cada 10 tareas, dos sondas miden la plasticidad en una copia
que se descarta: `mod` con un cifrado reservado y `primsuma`, una regla que nunca aparece en la fila. En los mismos
puntos se mide el olvido sobre 20 tareas viejas sorteadas. Al cerrar cada tarea se mide el rango efectivo de los
rasgos de expertos pesados por el gate (SPHERE, ICML 2026) y la fracción de neuronas dormidas (ReDo).
Las cuatro condiciones reinician el mismo presupuesto por capa y por tarea: 2 expertos, o sus 1 024 neuronas.
"""

from __future__ import annotations

import copy
import json
import math
import random
import sys
import time
from dataclasses import dataclass

import torch
import torch.nn.functional as F

from mf_moe.model import build, moe, router_valid, routers
from mf_moe.resume import apply_state, read_state, rng_state, save_state, set_rng_state
from mf_moe.sequential import reinit, usage
from mf_moe.tasks import EOS, TASKS, Example, _number, make_example
from mf_moe.train import adamw, encode, scores

N_TASKS, STEPS, BATCH = 250, 1000, 128
PROBE_EVERY, PROBE_STEPS, PROBE_EVAL = 10, 500, 100  # la sonda evalúa cada 100 pasos
PROBE_C_STEPS = 2000  # la calibración dejó la sonda c en 0,035 a los 500 pasos en la tarea 10 (ticket 17)
EVAL_N, FORGET_N, CALIB = 200, 20, 32  # ejemplos de evaluación por tarea, tareas viejas por medición, calibración
N_EXPERTS, RESET_EXPERTS = 12, 2
MATURITY, DECAY, DORMANT_TAU = 100, 0.99, 0.1  # continual backprop (Dohare 2024) y ReDo (Sokar 2023)
DIGITS = "0123456789"
PROBE_B = "mod.s"  # `mod` con el cifrado reservado
PROBE_C = "primsuma"
PRIMES = [p for p in range(2, 100) if all(p % q for q in range(2, p))]
LETTERS, LETTER_LEN = "cefhjk", 8  # ningún nombre de la fila usa estas letras: la entrada no comparte símbolos


def cuenta(s: str) -> str:
    """Dígito i: cuántas veces apareció la letra i hasta la posición i. Letras a dígitos, sin aritmética de la fila."""
    return "".join(str(s[: i + 1].count(c)) for i, c in enumerate(s))


def unicas(s: str) -> str:
    """Las letras sin repetir, en el orden de su primera aparición. Letras a letras: la fila nunca respondió letras."""
    return "".join(dict.fromkeys(s))


LETTER_RULES = {"cuenta": cuenta, "unicas": unicas}
LONG_PROBES = {PROBE_C, *LETTER_RULES}  # las sondas de reglas nuevas entrenan PROBE_C_STEPS


def primsuma(o: list[str]) -> str:
    """Dígito i: x mod p, con x la suma de los dígitos 1 a i y p el primo más grande menor que x (x ≤ 2: x)."""
    out, x = [], 0
    for d in o[0]:
        x += int(d)
        out.append(str(x - max(p for p in PRIMES if p < x)) if x > 2 else str(x))  # Bertrand: p > x/2
    return "".join(out)


@dataclass(frozen=True)
class CTask:
    rule: str
    perm: str  # imagen de 0..9; la identidad deja la respuesta como está
    name: str


def sequence(seed: int, n: int = N_TASKS) -> tuple[list[CTask], CTask, CTask]:
    """La fila (bloques de las 12 reglas en orden sorteado) y las dos sondas. Ningún cifrado se repite."""
    rng = random.Random(f"plasticidad-{seed}")
    reserved = "".join(rng.sample(DIGITS, 10))
    blocks = math.ceil(max(n, N_TASKS) / len(TASKS))  # mismos sorteos con cualquier n: la calibración ve el principio
    rules = [r for _ in range(blocks) for r in rng.sample(TASKS, len(TASKS))][:n]
    seen, order = {reserved, DIGITS}, []
    for i, r in enumerate(rules):
        while (p := "".join(rng.sample(DIGITS, 10))) in seen:
            pass
        seen.add(p)
        order.append(CTask(r, p, f"{r}.{i}"))
    return order, CTask("mod", reserved, PROBE_B), CTask(PROBE_C, DIGITS, PROBE_C)


def example(t: CTask, rng: random.Random) -> Example:
    if t.rule == PROBE_C:
        ops = [_number(rng, 10)]
        base = Example(t.rule, " ".join(ops) + " =", primsuma(ops) + EOS)
    elif t.rule in LETTER_RULES:
        s = "".join(rng.choice(LETTERS) for _ in range(LETTER_LEN))
        base = Example(t.rule, s + " =", LETTER_RULES[t.rule](s) + EOS)
    else:
        base = make_example(t.rule, rng, False)
    return Example(t.name, f"{t.name}: {base.prompt}", base.answer.translate(str.maketrans(DIGITS, t.perm)))


def eval_set(t: CTask, n: int = EVAL_N) -> list[Example]:
    rng = random.Random(f"eval-{t.name}-{t.perm}")
    return [example(t, rng) for _ in range(n)]


def acc(model, t: CTask, device: str) -> float:
    return scores(model, eval_set(t), device)[0]


class NeuronUtility:
    """Utilidad de cada neurona de los expertos ruteados, como continual backprop: |h_j| por el peso del router,
    por la suma de |w_out_j|. Un hook en cada bloque de expertos la lee de las entradas de `grouped_mm`, sin tocar
    el kernel. `ema` la promedia por paso con DECAY; `mean` la acumula en una pasada de calibración.
    shortcut: el hook también cuenta las posiciones de PAD, que el router rutea igual; filtrar si sesga el reinicio."""

    def __init__(self, model):
        self.experts = [moe(model, i)[0] for i in range(len(model.model.layers))]
        e = self.experts[0]
        shape = (len(self.experts), e.num_experts, e.intermediate_dim)
        dev = e.down_proj.device
        self.u, self.age = torch.zeros(shape, device=dev), torch.zeros(shape, dtype=torch.long, device=dev)
        self.act_sum, self.act_n = torch.zeros(shape, device=dev), torch.zeros(shape[:2], device=dev)
        self.owed = torch.zeros(len(self.experts))  # neuronas a reiniciar acumuladas por capa (tasa fraccionaria)
        self.mode = None  # None, "ema" o "mean"
        for layer, ex in enumerate(self.experts):
            ex.register_forward_hook(lambda m, args, out, layer=layer: self._hook(layer, m, *args))

    @torch.no_grad()
    def _hook(self, layer: int, ex, x, idx, w) -> None:
        if self.mode is None:
            return
        x = x.float()
        inst, act, n = torch.zeros_like(self.u[layer]), torch.zeros_like(self.u[layer]), torch.zeros_like(self.act_n[layer])
        for e in range(ex.num_experts):
            tok, pos = torch.where(idx == e)
            if not len(tok):
                continue
            gate, up = F.linear(x[tok], ex.gate_up_proj[e].float()).chunk(2, dim=-1)
            h = (ex.act_fn(gate) * up).abs()
            act[e], n[e] = h.sum(0), len(tok)
            inst[e] = (h * w[tok, pos, None].float()).mean(0) * ex.down_proj[e].float().abs().sum(0)
        if self.mode == "ema":
            self.u[layer].mul_(DECAY).add_(inst, alpha=1 - DECAY)
        else:
            self.u[layer] += inst * n[:, None]
            self.act_sum[layer] += act
            self.act_n[layer] += n

    def measure(self, model, ids: torch.Tensor) -> None:
        """Utilidad media y activación media de cada neurona en `ids` (modo `mean`); deja la EMA como estaba."""
        ema, self.mode = self.u.clone(), "mean"
        self.u.zero_(), self.act_sum.zero_(), self.act_n.zero_()
        model.eval()
        with torch.no_grad(), torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=ids.is_cuda):
            model.model(input_ids=ids)
        model.train()
        self.mean_u = self.u / self.act_n[..., None].clamp(min=1)
        self.u.copy_(ema)
        self.mode = None

    def dormant(self) -> list[float]:
        """Fracción de neuronas τ-dormidas por capa tras `measure` (ReDo: activación media / media de la capa ≤ τ)."""
        a = self.act_sum / self.act_n[..., None].clamp(min=1)
        return [round(float((al / al.mean().clamp(min=1e-12) <= DORMANT_TAU).float().mean()), 4) for al in a]


@torch.no_grad()
def reset_neurons(model, opt, util: NeuronUtility, layer: int, flat: list[int], std: float) -> None:
    """Continual backprop: entradas nuevas al azar, salida en cero (la función no cambia), momentos en cero."""
    ex = util.experts[layer]
    i_dim = ex.intermediate_dim
    e = torch.tensor([f // i_dim for f in flat], device=ex.down_proj.device)
    j = torch.tensor([f % i_dim for f in flat], device=ex.down_proj.device)
    for p, rows in ((ex.gate_up_proj, j), (ex.gate_up_proj, j + i_dim)):
        p[e, rows] = torch.randn(len(flat), p.shape[-1], device=p.device) * std
    ex.down_proj[e, :, j] = 0
    for p, ix in ((ex.gate_up_proj, (e, j)), (ex.gate_up_proj, (e, j + i_dim)), (ex.down_proj, (e, slice(None), j))):
        for v in opt.state.get(p, {}).values():
            if torch.is_tensor(v) and v.dim():
                v[ix] = 0
    util.u[layer, e, j], util.age[layer, e, j] = 0, 0


@torch.no_grad()
def rank_features(model, ids: torch.Tensor, tokens: int = 2048) -> list[float]:
    """Rango efectivo (Roy y Vetterli) por capa de la matriz [token, experto·d] de salidas pesadas por el gate."""
    rs, out = routers(model), []
    for r in rs:
        r.record = True
    caught = {}
    hooks = [moe(model, i)[0].register_forward_hook(lambda m, a, o, i=i: caught.__setitem__(i, a))
             for i in range(len(rs))]  # fmt: skip
    model.eval()
    with torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=ids.is_cuda):
        model.model(input_ids=ids)
    model.train()
    for h in hooks:
        h.remove()
    for r in rs:
        r.record = False
    g = torch.Generator().manual_seed(0)
    for i in range(len(rs)):
        x, idx, w = caught[i]
        keep = torch.randperm(len(x), generator=g)[:tokens].to(x.device)
        x, idx, w = x[keep].float(), idx[keep], w[keep].float()
        ex = moe(model, i)[0]
        z = torch.zeros(len(x), ex.num_experts, ex.hidden_dim, device=x.device)
        for e in range(ex.num_experts):
            tok, pos = torch.where(idx == e)
            if len(tok):
                gate, up = F.linear(x[tok], ex.gate_up_proj[e].float()).chunk(2, dim=-1)
                z[tok, e] = F.linear(ex.act_fn(gate) * up, ex.down_proj[e].float()) * w[tok, pos, None]
        s = torch.linalg.svdvals(z.reshape(len(x), -1))
        p = s / s.sum()
        out.append(round(float(torch.exp(-(p * torch.log(p.clamp(min=1e-12))).sum())), 2))
    return out


def train_steps(model, opt, t: CTask, n: int, rng: random.Random, device: str, util: NeuronUtility | None = None,
                cbp: bool = False, every: int = 0, log=None) -> dict:  # fmt: skip
    """n pasos sobre la tarea t. Con `cbp`, reinicia por paso las neuronas maduras menos útiles (continual
    backprop) con la tasa que iguala el presupuesto de 2 expertos por tarea. Devuelve tiempos y curva."""
    held, curve, t0 = {e.prompt for e in eval_set(t)}, [], time.perf_counter()
    if util and cbp:
        util.mode = "ema"
    rate = RESET_EXPERTS / N_EXPERTS * util.u[0].numel() / STEPS if util else 0.0  # neuronas por paso y capa
    model.train()
    for step in range(1, n + 1):
        exs = []
        while len(exs) < BATCH:
            ex = example(t, rng)
            if ex.prompt not in held:
                exs.append(ex)
        ids, labels = encode(exs, device)
        with torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=device == "cuda"):
            loss = model(input_ids=ids, labels=labels).loss
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        opt.zero_grad(set_to_none=True)
        if util and cbp:
            util.age += 1
            util.owed += rate
            for layer in range(len(util.experts)):
                k = int(util.owed[layer])
                if not k:
                    continue
                util.owed[layer] -= k
                u = util.u[layer].flatten().masked_fill(util.age[layer].flatten() < MATURITY, float("inf"))
                low = u.topk(k, largest=False).indices
                low = low[torch.isfinite(u[low])].tolist()
                if low:
                    reset_neurons(model, opt, util, layer, low, model.config.initializer_range)
        if every and step % every == 0:
            curve.append(acc(model, t, device))
            if log:
                log({"tarea": t.name, "paso": step, "acc": curve[-1], "loss": round(loss.item(), 4)})
    if util:
        util.mode = None
    return {"seg": time.perf_counter() - t0, "curva": curve}


def neuron_groups(util: NeuronUtility, model, learned: list[CTask], key: str) -> dict[str, torch.Tensor] | None:
    """Grupos excluyentes [capa, experto, neurona] sobre las tareas aprendidas: reiniciadas en la última tarea,
    dormidas (ReDo), alta utilidad (cuartil superior de su capa) y el resto. None antes de la primera tarea."""
    if not learned:
        return None
    device = str(util.u.device)
    util.measure(model, calibration_ids(model, learned, random.Random(key), device))  # rng propio: la fila no cambia
    a = util.act_sum / util.act_n[..., None].clamp(min=1)
    dorm = a / a.flatten(1).mean(1).clamp(min=1e-12)[:, None, None] <= DORMANT_TAU
    high = util.mean_u >= util.mean_u.flatten(1).quantile(0.75, dim=1)[:, None, None]
    recent = util.age < STEPS
    return {"reiniciadas": recent, "dormidas": dorm & ~recent, "alta": high & ~recent & ~dorm,
            "resto": ~(recent | dorm | high)}  # fmt: skip


@torch.no_grad()
def neuron_change(experts, before) -> torch.Tensor:
    """Norma del cambio de cada neurona [capa, experto, neurona]: sus filas gate y up y su columna down."""
    out = []
    for ex, (gu, dn) in zip(experts, before):
        i = ex.intermediate_dim
        d_gu = (ex.gate_up_proj.float() - gu).pow(2).sum(-1)
        out.append((d_gu[:, :i] + d_gu[:, i:] + (ex.down_proj.float() - dn).pow(2).sum(1)).sqrt())
    return torch.stack(out)


def probe(model, t: CTask, rng: random.Random, device: str, groups: dict[str, torch.Tensor] | None = None) -> dict:
    """Plasticidad en una copia con AdamW nuevo, que se descarta: la sonda no cambia la corrida. Con `groups`,
    mide qué parte del cambio de las neuronas cae en cada grupo a mitad de la sonda, cuando la curva sigue baja."""
    clone = copy.deepcopy(model)  # los hooks de NeuronUtility viajan, pero leen `mode`, que está en None
    steps = PROBE_C_STEPS if t.rule in LONG_PROBES else PROBE_STEPS
    half, opt = max(steps // 2 // PROBE_EVAL * PROBE_EVAL, 1), adamw(clone)  # múltiplo de PROBE_EVAL: la curva no cambia
    experts = [moe(clone, i)[0] for i in range(len(clone.model.layers))]
    before = [(e.gate_up_proj.detach().float().clone(), e.down_proj.detach().float().clone()) for e in experts] if groups else None
    r = train_steps(clone, opt, t, half, rng, device, every=PROBE_EVAL)
    out = {"sonda": t.name, **r}
    if groups:
        ch = neuron_change(experts, before)
        del before
        total = ch.sum().clamp(min=1e-12)
        out["cambio"] = {"paso": half, "grupos": {k: {"neuronas": round(float(m.float().mean()), 4),
                                                      "cambio": round(float(ch[m].sum() / total), 4)}
                                                  for k, m in groups.items()}}  # fmt: skip
    r = train_steps(clone, opt, t, steps - half, rng, device, every=PROBE_EVAL)
    out["curva"], out["seg"] = out["curva"] + r["curva"], out["seg"] + r["seg"]
    del clone
    return out


def calibration_ids(model, learned: list[CTask], rng: random.Random, device: str) -> torch.Tensor:
    pick = learned if len(learned) <= 24 else learned[-12:] + rng.sample(learned[:-12], 12)  # recientes y viejas
    exs = []
    for t in pick:
        r = random.Random(f"calib-{t.name}")
        exs += [example(t, r) for _ in range(CALIB)]
    return encode(exs, device)[0]


CONDITIONS = ("sin reinicio", "expertos al cierre", "neuronas al cierre", "neuronas por paso",
              "expertos al cierre, capas altas", "expertos al cierre, capas con peso")  # fmt: skip
LIVE_WEIGHT = 0.05  # ticket 18: el peso de gate casi nulo de los reiniciados va de 0,000 a 0,028; el menor sano, 0,079


def reset_layers(cond: str, model, util: NeuronUtility, ids: torch.Tensor) -> list[int]:
    """Capas que reinician expertos al cierre. Las capas altas son las capas 3 a 7 de 8 (ticket 18, semilla 2).
    Las capas con peso son las capas donde el router da a los últimos reiniciados un peso de gate de LIVE_WEIGHT o más:
    reiniciar donde el router los ignora borra expertos sin sumar plasticidad (ticket 18, semillas 2 a 4)."""
    n = len(util.experts)
    if cond.endswith("capas altas"):
        return list(range(n * 3 // 8, n))
    if cond.endswith("capas con peso"):
        # shortcut: una capa salteada sigue midiendo a los mismos reiniciados y puede quedar salteada para siempre
        last = [a[:, 0] == a[:, 0].min() for a in util.age]  # los últimos reiniciados de cada capa tienen la edad menor
        return [layer for layer, s in enumerate(route_stats(model, ids, last)) if (s["peso_r"] or 0) >= LIVE_WEIGHT]
    return list(range(n))


def run(cond: str, seed: int, device: str, ckpt: str | None = None, n_tasks: int = N_TASKS, log=print,
        reference: bool | None = None, **kw) -> dict:  # fmt: skip
    """Una corrida de la fila. `reference` (por defecto, solo la condición sin reinicio) entrena un modelo desde
    cero 1 000 pasos por regla, en su primer cifrado: la brecha de plasticidad se resta contra eso."""
    assert cond in CONDITIONS, cond
    model = build(N_EXPERTS, seed=seed, **kw).to(device)
    opt, util = adamw(model), NeuronUtility(model)
    order, pb, pc = sequence(seed, n_tasks)
    rng = random.Random(seed)
    key = f"plasticidad/{cond}/semilla{seed}/{n_tasks}"
    st = {"tarea": 0, "final": [], "sondas": [], "olvido": [], "rango": [], "dormidas": [], "reinicios": 0,
          "referencia": {}, "seg": {"entrenar": 0.0, "pasos": 0, "sondas": 0.0, "cierre": 0.0, "referencia": 0.0}}
    ck = read_state(ckpt, key)
    start = st["tarea"] if ck is None else ck["state"]["tarea"]  # el guardado de la tarea i ya trae sus sondas
    if ck is not None:
        st = apply_state(ck, model, opt)
        util.u.copy_(st.pop("u")), util.age.copy_(st.pop("age")), util.owed.copy_(st.pop("owed"))
        set_rng_state(rng, st.pop("rng"))
    std = model.config.initializer_range

    def save(i: int) -> None:
        if not ckpt:
            return
        save_state(ckpt, key, model, opt, {**st, "tarea": i, "u": util.u, "age": util.age, "owed": util.owed,
                                          "rng": rng_state(rng)})  # fmt: skip
        from mf_moe.phase2 import drive_sync  # import tardío: phase2 trae Granite, que la corrida no usa

        drive_sync(ckpt, f"{time.time():.3f}")

    if (cond == CONDITIONS[0] if reference is None else reference) and not st["referencia"]:
        t0 = time.perf_counter()
        for rule in TASKS:
            first = next(t for t in order if t.rule == rule) if any(t.rule == rule for t in order) else None
            if first is None:
                continue
            fresh = build(N_EXPERTS, seed=seed, **kw).to(device)
            train_steps(fresh, adamw(fresh), first, STEPS, random.Random(f"ref-{seed}-{rule}"), device)
            st["referencia"][rule] = acc(fresh, first, device)
            del fresh
        st["seg"]["referencia"] = time.perf_counter() - t0
        log(json.dumps({"referencia": st["referencia"]}))
    for i in range(st["tarea"], len(order) + 1):
        if i % PROBE_EVERY == 0 and not (ck is not None and i == start):
            t0 = time.perf_counter()
            groups = neuron_groups(util, model, order[:i], f"grupos-{seed}-{i}")
            st["sondas"] += [{"tarea": i, **probe(model, p, random.Random(f"sonda-{seed}-{i}-{p.name}"), device, groups)}
                             for p in (pb, pc)]  # fmt: skip
            old = order[:i]
            sample = random.Random(f"olvido-{seed}-{i}").sample(old, min(FORGET_N, len(old)))
            st["olvido"].append({"tarea": i, "tareas": [t.name for t in sample],
                                 "acc": [acc(model, t, device) for t in sample]})  # fmt: skip
            st["seg"]["sondas"] += time.perf_counter() - t0
            log(json.dumps({"tarea": i, "sondas": [(s["sonda"], s["curva"][-1]) for s in st["sondas"][-2:]],
                            "olvido": round(sum(st["olvido"][-1]["acc"]) / max(len(sample), 1), 3)}))  # fmt: skip
            save(i)
        if i == len(order):
            break
        t = order[i]
        r = train_steps(model, opt, t, STEPS, rng, device, util, cbp=cond == "neuronas por paso")
        if cond != "neuronas por paso":
            util.age += STEPS  # continual backprop ya la cuenta por paso; las sondas leen la edad en todas
        st["seg"]["entrenar"] += r["seg"]
        st["seg"]["pasos"] += STEPS
        t0 = time.perf_counter()
        st["final"].append(acc(model, t, device))
        ids = calibration_ids(model, order[: i + 1], rng, device)
        util.measure(model, ids)
        st["dormidas"].append(util.dormant())
        st["rango"].append(rank_features(model, ids))
        if cond.startswith("expertos al cierre"):
            layers = reset_layers(cond, model, util, ids)
            for layer, u in enumerate(usage(model, ids)):
                if layer in layers:
                    low = u.argsort()[:RESET_EXPERTS].tolist()
                    reinit(model, opt, layer, low, std)
                    util.age[layer, low] = 0
            st["reinicios"] += RESET_EXPERTS * len(layers)
            st.setdefault("capas", []).append(layers)  # setdefault: los checkpoints viejos no traen la clave
        elif cond == "neuronas al cierre":
            k = RESET_EXPERTS * util.experts[0].intermediate_dim
            for layer in range(len(util.experts)):
                reset_neurons(model, opt, util, layer, util.mean_u[layer].flatten().topk(k, largest=False).indices.tolist(), std)
            st["reinicios"] += k * len(util.experts)
        st["seg"]["cierre"] += time.perf_counter() - t0
        log(json.dumps({"tarea": i, "nombre": t.name, "final": st["final"][-1], "rango": st["rango"][-1][:2],
                        "dormidas": st["dormidas"][-1][:2], "seg_paso": round(r["seg"] / STEPS, 4)}))  # fmt: skip
    if cond == "neuronas por paso":
        st["reinicios"] = None  # el bucle no cuenta los reinicios por paso; la tasa fija el presupuesto
    return {"condicion": cond, "semilla": seed, "orden": [t.name for t in order], "cifrados": [t.perm for t in order],
            "sonda_b": pb.perm, **{k: v for k, v in st.items() if k != "tarea"}}  # fmt: skip


def diagnose(cond: str, seed: int, device: str, ckpt: str | None = None, log=print, **kw) -> dict:
    """Sondas `primsuma`, `cuenta` y `unicas` con la medida por grupo, sobre el checkpoint final de una corrida o
    sobre un modelo nuevo (`cond` = "nuevo"). Los grupos se miden sobre la fila entera en los dos casos.
    Separa interferencia (la red entrenada tarda solo en reglas que se parecen a las viejas) de pérdida general."""
    assert cond == "nuevo" or cond in CONDITIONS, cond
    order = sequence(seed)[0]
    model = build(N_EXPERTS, seed=seed, **kw).to(device)
    util = NeuronUtility(model)
    opt = adamw(model)
    if cond != "nuevo":
        ck = read_state(ckpt, f"plasticidad/{cond}/semilla{seed}/{N_TASKS}")
        assert ck is not None and ck["state"]["tarea"] == N_TASKS, ckpt
        util.age.copy_(apply_state(ck, model, opt)["age"])
    if not util.age.any():
        util.age.fill_(STEPS)  # shortcut: corridas anteriores al 2026-11-27 no contaban la edad fuera de continual backprop
        if cond == "expertos al cierre":  # el último cierre dejó en cero los momentos de los expertos nuevos
            for layer, ex in enumerate(util.experts):
                util.age[layer, opt.state[ex.gate_up_proj]["exp_avg"].flatten(1).abs().sum(1) == 0] = 0
    groups = neuron_groups(util, model, order, f"grupos-diag-{seed}")
    res = {"modelo": cond, "semilla": seed, "sondas": []}
    for name in (PROBE_C, *LETTER_RULES):
        s = probe(model, CTask(name, DIGITS, name), random.Random(f"diag-{seed}-{name}"), device, groups)
        res["sondas"].append(s)
        log(json.dumps({"sonda": name, "area": round(sum(s["curva"]) / len(s["curva"]), 3), "cambio": s["cambio"]}))
    return res


@torch.no_grad()
def route_stats(model, ids: torch.Tensor, reset: list[torch.Tensor]) -> list[dict]:
    """Por capa: parte de los lugares del top-k que toman los expertos `reset` (máscara [expertos]), su peso medio
    de gate contra el de los demás, y su sesgo medio contra el de los demás."""
    rs = routers(model)
    for r in rs:
        r.record = True
    model.eval()
    model.model(input_ids=ids)
    model.train()
    valid, out = router_valid(model, ids), []
    for layer, r in enumerate(rs):
        _, probs, idx = r.last
        probs, idx = probs[valid], idx[valid]
        w, m = probs.gather(-1, idx), reset[layer][idx]
        out.append({"lugares": round(float(m.float().mean()), 4), "peso_r": round(float(w[m].mean()), 4) if m.any() else None,
                    "peso_otros": round(float(w[~m].mean()), 4), "sesgo_r": round(float(r.bias[reset[layer]].mean()), 4),
                    "sesgo_otros": round(float(r.bias[~reset[layer]].mean()), 4)})  # fmt: skip
        r.record = False
    return out


def mechanism(cond: str, seed: int, device: str, ckpt: str, n_tasks: int = 100, every: int = 50, log=print, **kw) -> dict:
    """Ticket 18, P1: desde el checkpoint de la tarea i (el cierre de la tarea i - 1 ya reinició), entrena la tarea i
    y mide cada `every` pasos qué lugares del top-k, qué peso y qué sesgo tienen los expertos reiniciados. Al final
    mide qué parte del cambio de neuronas cae en ellos. Separa un router que no los elige de uno que los pesa poco."""
    assert cond == "expertos al cierre", cond
    model = build(N_EXPERTS, seed=seed, **kw).to(device)
    opt = adamw(model)
    ck = read_state(ckpt, f"plasticidad/{cond}/semilla{seed}/{n_tasks}")
    assert ck is not None, ckpt
    apply_state(ck, model, opt)
    i = ck["state"]["tarea"]
    t = sequence(seed)[0][i]  # la fila de 250 empieza igual que la de 100
    experts = [moe(model, layer)[0] for layer in range(len(model.model.layers))]
    reset = [opt.state[ex.gate_up_proj]["exp_avg"].flatten(1).abs().sum(1) == 0 for ex in experts]  # momentos en cero
    assert all(int(m.sum()) == RESET_EXPERTS for m in reset), [int(m.sum()) for m in reset]
    ids = calibration_ids(model, [t], random.Random(f"mec-{seed}"), device)
    before = [(e.gate_up_proj.detach().float().clone(), e.down_proj.detach().float().clone()) for e in experts]
    rng, curve = random.Random(f"mec-{seed}-{i}"), [{"paso": 0, "capas": route_stats(model, ids, reset)}]
    for step in range(every, STEPS + 1, every):
        train_steps(model, opt, t, every, rng, device)
        curve.append({"paso": step, "capas": route_stats(model, ids, reset)})
        log(json.dumps({"paso": step, "lugares": [c["lugares"] for c in curve[-1]["capas"]]}))
    ch = neuron_change(experts, before)
    share = [round(float(ch[layer][m].sum() / ch[layer].sum().clamp(min=1e-12)), 4) for layer, m in enumerate(reset)]
    log(json.dumps({"cambio_reiniciados": share}))
    return {"condicion": cond, "semilla": seed, "tarea": i, "nombre": t.name, "final": acc(model, t, device),
            "reiniciados": [m.nonzero().flatten().tolist() for m in reset], "curva": curve, "cambio_reiniciados": share,
            "parte_justa": RESET_EXPERTS / N_EXPERTS}  # fmt: skip


def calibrate(seed: int, device: str, log=print, n_tasks: int = 10, cap: int = 5000, **kw) -> dict:
    """La prueba que no entró en la CPU (2026-11-26) y la calibración de costo: pasos hasta el 88 % de `suma`, `suma`
    cifrada y `primsuma` desde cero, y 10 tareas de la condición más cara, con sus sondas."""
    order, _, pc = sequence(seed, N_TASKS)
    tasks = [CTask("suma", DIGITS, "suma"), next(t for t in order if t.rule == "suma"), pc]
    learn = {}
    for t in tasks:
        model = build(N_EXPERTS, seed=seed, **kw).to(device)
        opt, rng, t0, steps = adamw(model), random.Random(f"cal-{t.name}"), time.perf_counter(), 0
        while steps < cap:
            train_steps(model, opt, t, 250, rng, device)
            steps += 250
            a = acc(model, t, device)
            log(json.dumps({"aprender": t.name, "paso": steps, "acc": a}))
            if a >= 0.88:
                break
        learn[t.name] = {"pasos": steps, "acc": a, "llego": a >= 0.88, "seg": time.perf_counter() - t0}
        del model
    res = run("neuronas por paso", seed, device, n_tasks=n_tasks, log=log, reference=False, **kw)
    return {"aprender": learn, "corrida": res}


def main(out: str, cond: str, seed: str, ckpt: str | None = None, mode: str = "correr") -> None:
    """Uso (VM con GPU): python -m mf_moe.plasticity OUT_DIR CONDICION SEMILLA CHECKPOINT correr|calibrar|corto|cien|diagnostico|mecanismo.
    `corto` y `cien` corren las primeras 10 o 100 tareas de la condición, sin referencia desde cero. `diagnostico` corre las sondas
    nuevas sobre el checkpoint de la tarea 250; la condición "nuevo" las corre sobre un modelo sin entrenar. `mecanismo`
    mide el ruteo a los expertos reiniciados desde un checkpoint de `cien` (ticket 18)."""
    from pathlib import Path

    device = "cuda" if torch.cuda.is_available() else "cpu"
    if mode == "calibrar":
        res = calibrate(int(seed), device)
    elif mode == "diagnostico":
        res = diagnose(cond, int(seed), device, ckpt)
    elif mode == "mecanismo":
        res = mechanism(cond, int(seed), device, ckpt)
    elif mode == "corto":
        res = run(cond, int(seed), device, ckpt, n_tasks=10, reference=False)
    elif mode == "cien":
        res = run(cond, int(seed), device, ckpt, n_tasks=100, reference=False)
    else:
        assert mode == "correr", mode
        res = run(cond, int(seed), device, ckpt)
    res["meta"] = {"device": device, "gpu": torch.cuda.get_device_name() if device == "cuda" else None}
    Path(out).mkdir(parents=True, exist_ok=True)
    Path(out, "result.json").write_text(json.dumps(res, ensure_ascii=False))


if __name__ == "__main__":
    main(*sys.argv[1:])
