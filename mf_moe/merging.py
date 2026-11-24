"""Fusión de expertos (ticket 07 del mapa): al terminar cada tarea, une pares redundantes de cada capa.

Criterio, una condición por variante:
- "salidas": coseno entre las salidas medias de los expertos sobre un set fijo de tokens (estilo HC-SMoE);
- "pesos": coseno entre los pesos aplanados de los expertos;
- "ambas": fusiona solo si los dos criterios pasan el umbral.
Umbral relativo: un par se fusiona si su similitud supera en `z` desvíos a la media de los pares de su capa.
Los pares se toman disjuntos, de mayor a menor similitud, y la capa nunca baja de `min_experts`.

Operador (HC-SMoE): promedio de pesos ponderado por la frecuencia de uso (la carga del router). La fila
del router y el sesgo quedan los del experto más usado, que suma la carga del otro; los momentos de
AdamW se promedian con los mismos pesos, así el experto fusionado sigue entrenando sin saltos.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import torch
import torch.nn.functional as F
from scipy.optimize import linear_sum_assignment
from torch import nn

from mf_moe.model import moe, router_valid, routers

CRITERIA = ("salidas", "pesos", "ambas")


def _shrink_param(opt, module: nn.Module, name: str, keep: int, drop: int, wk: float, wd: float, mix: bool) -> None:
    """Quita la fila `drop` del parámetro `name`; con `mix`, la fila `keep` pasa a ser el promedio ponderado."""
    old = getattr(module, name)
    rows = [i for i in range(old.shape[0]) if i != drop]

    def fold(v: torch.Tensor) -> torch.Tensor:
        v = v.clone()
        if mix:
            v[keep] = wk * v[keep] + wd * v[drop]
        return v[rows]

    new = nn.Parameter(fold(old.data))
    for g in opt.param_groups:
        g["params"] = [new if q is old else q for q in g["params"]]
    st = opt.state.pop(old, None)
    if st:
        opt.state[new] = {k: fold(v) if torch.is_tensor(v) and v.dim() else v for k, v in st.items()}
    setattr(module, name, new)


@torch.no_grad()
def merge_pair(model, opt, layer: int, a: int, b: int) -> tuple[int, int]:
    """Fusiona los expertos `a` y `b` de la capa `layer`; devuelve (conservado, quitado) en índices previos."""
    experts, router = moe(model, layer)
    keep, drop = (a, b) if router.load[a] >= router.load[b] else (b, a)
    total = float(router.load[keep] + router.load[drop])
    wk = float(router.load[keep]) / total if total > 0 else 0.5
    for name in ("gate_up_proj", "down_proj"):
        _shrink_param(opt, experts, name, keep, drop, wk, 1 - wk, mix=True)
    _shrink_param(opt, router, "weight", keep, drop, 1.0, 0.0, mix=False)  # fila del más usado
    rows = [i for i in range(router.num_experts) if i != drop]
    router.load[keep] = total
    router.bias, router.load = router.bias[rows], router.load[rows]
    experts.num_experts -= 1
    router.num_experts -= 1
    if drop < getattr(router, "n_born", 0):  # Granite: un viejo menos, los nacidos corren un lugar
        router.n_born -= 1
    return keep, drop


@torch.no_grad()
def align(model, opt, layer: int, a: int, b: int, hs: torch.Tensor) -> None:
    """Permuta las neuronas del experto `b` para emparejarlas con las de `a` (MC-SMoE), sin cambiar lo que
    `b` calcula. Empareja por la correlación de sus activaciones intermedias sobre `hs`, con el algoritmo
    húngaro. Sin esto, promediar dos expertos entrenados por separado mezcla neuronas que no se corresponden
    (factorial, 2026-10-16: la fusión ingenua bajó la tarea recién aprendida hasta 1 %)."""
    ex = moe(model, layer)[0]
    inter = ex.gate_up_proj.shape[1] // 2

    def acts(e: int) -> torch.Tensor:
        gate, up = F.linear(hs, ex.gate_up_proj[e]).chunk(2, dim=-1)
        h = (ex.act_fn(gate) * up).float()
        return (h - h.mean(0)) / (h.std(0) + 1e-6)

    corr = (acts(a).T @ acts(b)).float() / hs.shape[0]  # (neuronas de a, b); float: bajo autocast sale en bf16
    _, cols = linear_sum_assignment(corr.cpu().numpy(), maximize=True)
    perm = torch.as_tensor(cols, device=ex.gate_up_proj.device)
    rows = torch.cat([perm, perm + inter])  # gate_up_proj apila [gate; up]
    for p, fix in ((ex.gate_up_proj, lambda v: v[rows]), (ex.down_proj, lambda v: v[:, perm])):
        p.data[b] = fix(p.data[b])
        for v in opt.state.get(p, {}).values():
            if torch.is_tensor(v) and v.dim():
                v[b] = fix(v[b])


def _pair_z(sim: torch.Tensor) -> torch.Tensor:
    sd = sim.std()
    return torch.zeros_like(sim) if not torch.isfinite(sd) or sd == 0 else (sim - sim.mean()) / sd


@torch.no_grad()
def _similarities(experts, hs: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Matrices de coseno entre expertos: salidas medias sobre `hs` y pesos aplanados."""
    outs = []
    for e in range(experts.num_experts):
        gate, up = F.linear(hs, experts.gate_up_proj[e]).chunk(2, dim=-1)
        outs.append(F.linear(experts.act_fn(gate) * up, experts.down_proj[e]).mean(0))
    o = F.normalize(torch.stack(outs).float(), dim=-1)
    w = torch.cat([experts.gate_up_proj.flatten(1), experts.down_proj.flatten(1)], dim=1).float()
    w = F.normalize(w, dim=-1)
    return (o @ o.T).float(), (w @ w.T).float()


@dataclass
class Merger:
    criterion: str = "salidas"
    z: float = 2.0
    align: bool = False  # empareja las neuronas antes de promediar (MC-SMoE)
    layers: tuple[int, ...] | None = None  # capas que pueden fusionar; None = todas
    min_experts: int = 6
    events: list[dict] = field(default_factory=list)

    def __post_init__(self):
        assert self.criterion in CRITERIA, self.criterion

    @torch.no_grad()
    def __call__(self, model, opt, calib_ids: torch.Tensor, task: str = "") -> None:
        """Fusiona usando `calib_ids` (lote fijo de entradas de entrenamiento) para las salidas medias."""
        rs = routers(model)
        was = [r.record for r in rs]
        for r in rs:
            r.record = True
        model.eval()
        with torch.no_grad():
            model.model(input_ids=calib_ids)  # sin la cabeza: los logits de 32 secuencias de Granite ocupan GB
        model.train()
        valid = router_valid(model, calib_ids)
        hidden = [r.last[0][valid].float() if self.layers is None or i in self.layers else None
                  for i, r in enumerate(rs)]  # fmt: skip
        for r, w in zip(rs, was):
            r.record = w
        for layer, (r, hs) in enumerate(zip(rs, hidden)):
            if self.layers is not None and layer not in self.layers:
                continue
            experts = moe(model, layer)[0]
            so, sw = _similarities(experts, hs.to(experts.gate_up_proj.dtype))
            i, j = torch.triu_indices(r.num_experts, r.num_experts, offset=1)
            zo, zw = _pair_z(so[i, j]), _pair_z(sw[i, j])
            score = {"salidas": zo, "pesos": zw, "ambas": torch.minimum(zo, zw)}[self.criterion]
            alive, used = list(range(r.num_experts)), set()  # índices originales todavía presentes
            for p in score.argsort(descending=True).tolist():
                a, b = int(i[p]), int(j[p])
                if score[p] <= self.z or r.num_experts <= self.min_experts:
                    break
                if a in used or b in used:
                    continue
                if self.align:
                    align(model, opt, layer, alive.index(a), alive.index(b), hs.to(experts.gate_up_proj.dtype))
                _, drop = merge_pair(model, opt, layer, alive.index(a), alive.index(b))
                used |= {a, b}
                orig_drop = alive.pop(drop)
                self.events.append({"tarea": task, "capa": layer, "par": (a, b), "quitado": orig_drop,
                                    "z": round(float(score[p]), 3), "expertos": r.num_experts})  # fmt: skip
