"""Bucle secuencial del experimento: las doce tareas en fila, cada una sola hasta 88 % o hasta la alarma.

Después de cada tarea se evalúan las doce y se llena una fila de la matriz R: R[i][t] es la exactitud en la
tarea t al terminar la i-ésima tarea del orden. De R salen la exactitud media final, el BWT y el olvido; los
pasos de cada tarea, comparados con los de la tarea sola, dan la transferencia hacia adelante (ticket 09).

Orden (ticket 04): uno al azar por semilla, el mismo para todas las condiciones de esa semilla.
Repetición (ticket 08): al terminar cada tarea se guardan 1.000 ejemplos suyos, con entradas fuera de la
evaluación; desde la segunda tarea, el 10 % de cada lote sale de ese buffer, parejo entre tareas viejas.
Condiciones (ticket 09): las 14 de `CONDITIONS`. La división revisa cada 500 pasos dentro de la tarea; la
fusión consolida al terminar la tarea, antes de evaluar; Lifelong-MoE crece al empezar la tarea.
"""

from __future__ import annotations

import random
from dataclasses import asdict, astuple, dataclass
from functools import partial

import torch

from mf_moe import tree
from mf_moe.division import Divider, resize
from mf_moe.hnet import boundaries, build_hnet
from mf_moe.lifelong import Lifelong, freeze_rows
from mf_moe.merging import Merger
from mf_moe.model import PAD, build, moe, router_valid, routers
from mf_moe.resume import apply_state, read_state, rng_state, save_state, set_rng_state
from mf_moe.tasks import TASKS, Example, eval_set
from mf_moe.train import accuracy, adamw, encode, sample, train_until

BUFFER = 1000  # ejemplos guardados por tarea (ticket 08)
CALIB = 32  # entradas por tarea aprendida en el lote fijo con que la fusión compara salidas


@dataclass(frozen=True)
class Condition:
    name: str
    n_experts: int = 12  # expertos ruteados por capa al empezar
    replay: bool = False
    divide: str | None = None  # señal del disparador: "duda", "perdida" o "ambas"
    merge: str | None = None  # criterio de fusión: "salidas", "pesos" o "ambas"
    lifelong: bool = False
    heal: bool = False  # tras fusionar, vuelve a entrenar la tarea actual hasta 88 %
    merge_align: bool = False  # alinea las neuronas por permutación antes de promediar
    tree: bool = False  # router en árbol y división por mitosis con partición (ticket 13)
    freeze_old: bool = False  # en la mitosis, la hija vieja queda congelada
    hnet: bool = False  # el MoE corre sobre los chunks dinámicos de H-Net, no sobre bytes (ticket 16)
    freeze_chunker: bool = False  # al cerrar la primera tarea, una copia fija del chunker decide las fronteras
    reset: int = 0  # al cerrar cada tarea reinicia los k expertos libres que menos eligió en las tareas aprendidas
    consolidate: int = 0  # al cerrar cada tarea congela los k expertos que más eligió en ella (ticket 16, brazo C)


FIJO = Condition("fijo")
FIJO_REPETICION = Condition("fijo+repetición", replay=True)
PRINCIPAL = Condition("fractal/duda+salidas", 6, replay=True, divide="duda", merge="salidas")
CONDITIONS = {c.name: c for c in [
    FIJO,
    FIJO_REPETICION,
    Condition("lifelong-moe", 6, lifelong=True),
    *[Condition(f"fractal/{d}+{m}", 6, replay=True, divide=d, merge=m)
      for d in ("duda", "perdida", "ambas") for m in ("salidas", "pesos", "ambas")],
    Condition("fractal/duda, sin fusión", 6, replay=True, divide="duda"),
    Condition("fractal/duda+salidas, sin repetición", 6, divide="duda", merge="salidas"),
    # Agregada el 2026-10-16: la fusión al cierre de cada tarea dañaba la tarea recién aprendida (factorial,
    # semilla 0: diagonal de R hasta 0,01). Esta variante recupera la tarea después de fusionar.
    Condition("fractal/duda+salidas, con recuperación", 6, replay=True, divide="duda", merge="salidas", heal=True),
    # Agregada el 2026-10-16 (ticket 11): la fusión ingenua promediaba neuronas que no se correspondían.
    Condition("fractal/duda+salidas, fusión alineada", 6, replay=True, divide="duda", merge="salidas",
              merge_align=True),
    # Agregadas el 2026-10-20 (ticket 13): la versión plana no es fractal; el router baja por un árbol y la
    # división reparte el territorio del padre.
    Condition("jerárquico/duda", 6, replay=True, divide="duda", tree=True),
    Condition("jerárquico/duda+congelar", 6, replay=True, divide="duda", tree=True, freeze_old=True),
    # Agregadas el 2026-11-24 (ticket 16, brazo B): las mismas condiciones sobre los chunks de H-Net.
    Condition("hnet/fijo+repetición", replay=True, hnet=True),
    Condition("hnet/fractal/duda+salidas", 6, replay=True, divide="duda", merge="salidas", hnet=True),
    # Agregadas el 2026-11-24 (ticket 16, brazo C, opción b): 24 expertos desde el inicio y 2 congelados por tarea,
    # como el control con consolidación de la fase 2; 11 cierres congelan a lo sumo 22.
    Condition("consolidación/uso", 24, replay=True, consolidate=2),
    Condition("hnet/consolidación/uso", 24, replay=True, hnet=True, consolidate=2),
    # Agregada el 2026-11-25 (ticket 16): el piloto mueve 23-32 % de las fronteras por tarea. Con el chunker fijo
    # desde la segunda tarea, el contraste con hnet/fijo+repetición separa el olvido de la segmentación.
    Condition("hnet/fijo+repetición, chunker congelado", replay=True, hnet=True, freeze_chunker=True),
    # Agregada el 2026-11-25 (ticket 16): olvido elegido. Protege los 2 más usados en la tarea y libera los 2 menos
    # usados en todas las aprendidas; el contraste con consolidación/uso mide si liberar acelera las tareas nuevas.
    Condition("consolidación/uso+reinicio", 24, replay=True, consolidate=2, reset=2),
]}  # fmt: skip


def task_order(seed: int) -> list[str]:
    order = list(TASKS)
    random.Random(f"orden-{seed}").shuffle(order)
    return order


def metrics(R: list[dict[str, float]], order: list[str], learned: list[float] | None = None) -> dict[str, float]:
    """Exactitud media final, BWT y olvido (Chaudhry et al. 2018) sobre la matriz R en el orden de entrenamiento.

    `learned[j]` es la exactitud de la tarea j al terminar de entrenarla, antes de fusionar. El BWT clásico
    usa R[j][j], medido después de la fusión: si la fusión daña la tarea recién aprendida, ese BWT esconde el
    daño (factorial, 2026-10-16). `bwt_aprendido` mide la caída desde lo aprendido; `dano_fusion`, el daño."""
    last, T = R[-1], len(order)
    old = range(T - 1)
    out = {
        "exactitud_media": sum(last[t] for t in order) / T,
        "bwt": sum(last[order[j]] - R[j][order[j]] for j in old) / (T - 1),
        "olvido": sum(max(R[i][order[j]] for i in range(j, T - 1)) - last[order[j]] for j in old) / (T - 1),
    }
    if learned and None not in learned:  # sin el dato completo, analysis usa una cota
        out["bwt_aprendido"] = sum(last[order[j]] - learned[j] for j in old) / (T - 1)
        out["dano_fusion"] = sum(learned[j] - R[j][order[j]] for j in range(T)) / T
    return out


def _calibration(tasks: list[str], seed: int, named: bool, evals: dict, device: str):
    """Lote fijo de entradas de entrenamiento de las tareas aprendidas, fuera de la evaluación."""
    exs = []
    for t in tasks:
        rng, held = random.Random(f"calib-{seed}-{t}"), {e.prompt for e in evals[t]}
        exs += [sample([t], rng, named, None, held) for _ in range(CALIB)]
    return encode(exs, device)[0]


@torch.no_grad()
def usage(model, ids: torch.Tensor) -> list[torch.Tensor]:
    """Cuántas veces el router de cada capa elige cada experto en `ids`, sin contar el PAD."""
    rs = routers(model)
    for r in rs:
        r.record = True
    model.eval()
    model.model(input_ids=ids)
    model.train()
    valid = router_valid(model, ids)
    out = [torch.bincount(r.last[2][valid].reshape(-1), minlength=r.num_experts) for r in rs]
    for r in rs:
        r.record = False
    return out


def most_used(model, ids: torch.Tensor, k: int) -> list[set[int]]:
    """Los k expertos de cada capa que el router más elige en `ids` (`_most_used` de phase2)."""
    return [set(u.topk(k).indices.tolist()) for u in usage(model, ids)]


@torch.no_grad()
def reinit(model, opt, layer: int, rows: list[int], std: float) -> None:
    """Pesos nuevos para esos expertos y su fila del router, con la escala de la inicialización, y momentos en cero."""
    experts, router = moe(model, layer)
    for p in (experts.gate_up_proj, experts.down_proj, router.weight):
        p[rows] = torch.randn_like(p[rows]) * std
        for v in opt.state.get(p, {}).values():
            if torch.is_tensor(v) and v.dim():
                v[rows] = 0


def freeze(model, opt, frozen: list[list[int]]) -> None:
    """Congela esas filas de expertos y router; repetir la llamada suma hooks con máscaras que ya cubren las viejas."""
    for layer, rows in enumerate(frozen):
        if rows:
            experts, router = moe(model, layer)
            for p in (experts.gate_up_proj, experts.down_proj, router.weight):
                freeze_rows(opt, p, rows)


def run(cond: Condition, seed: int, named: bool, device: str, eval_n: int = 1000, ckpt: str | None = None,
        order: list[str] | None = None, **train_kw) -> dict:  # fmt: skip
    """Con `ckpt`, guarda cada 10.000 pasos y al cerrar cada tarea, y retoma desde ahí si el archivo existe.
    `order` reemplaza el orden de la semilla, por ejemplo en un piloto con menos tareas."""
    model = (build_hnet if cond.hnet else build)(cond.n_experts, seed=seed).to(device)
    if cond.tree:
        tree.install(model)
    rng, order = random.Random(seed), order or task_order(seed)
    evals = {t: eval_set(t, named, n=eval_n) for t in TASKS}
    key = f"secuencial/{cond.name}/semilla{seed}/{'con' if named else 'sin'}_nombre/eval{eval_n}/{'-'.join(order)}"
    div = Divider(signal=cond.divide, splitter=partial(tree.split, freeze_old=cond.freeze_old) if cond.tree else None) \
        if cond.divide else None  # fmt: skip
    mer = Merger(criterion=cond.merge, align=cond.merge_align) if cond.merge else None
    ll = Lifelong() if cond.lifelong else None
    buffer: dict[str, list[Example]] = {}
    R, steps, stalled, experts, learned, start, inner = [], [], [], [], [], 0, None
    # P1b del ticket 16: fronteras de H-Net sobre 32 entradas fijas por tarea, comparadas al cerrar cada tarea
    bnd_ids = encode([e for u in TASKS for e in evals[u][:32]], device)[0] if cond.hnet else None
    bnd = {"cambio": [], "bytes_por_chunk": [], "previas": None}
    frozen: list[list[int]] = [[] for _ in routers(model)]
    resets: list[dict] = []
    ck = read_state(ckpt, key)
    if ck is not None:  # un modelo que creció necesita sus capas del tamaño guardado antes de cargar
        st = ck["state"]
        (tree.resize if cond.tree else resize)(model, st["expertos_por_capa"])
        opt = adamw(model)  # antes de la copia fija: el optimizador guardado no la tiene
        if cond.freeze_chunker and st["tarea"] >= 1:
            model.model.freeze_boundaries()
        apply_state(ck, model, opt)
        if cond.tree:  # los hooks del congelado no viajan en el checkpoint
            for layer in range(len(routers(model))):
                tree.refreeze(model, opt, layer)
        R, steps, stalled, experts = st["R"], st["pasos"], st["estancada"], st["expertos"]
        learned = st.get("aprendido", [None] * len(R))  # checkpoints anteriores al 2026-10-16 no lo guardan
        start, inner = st["tarea"], st["dentro"]
        buffer = {t: [Example(*e) for e in exs] for t, exs in st["buffer"].items()}
        if div:
            # el checkpoint se lee en la CPU: la señal acumulada va al dispositivo del modelo (falla del 2026-10-17)
            div.events = st["division"]
            div._acc = [{k: v.to(device) for k, v in a.items()} for a in st["division_acumulada"]]
        if mer:
            mer.events = st["fusion"]
        if ll and st["maestro"] is not None:
            teacher = build(cond.n_experts, seed=seed).to(device)
            resize(teacher, st["maestro_expertos"])
            teacher.load_state_dict(st["maestro"])
            ll.teacher, ll.frozen = teacher.eval().requires_grad_(False), st["congeladas"]
            ll.refreeze(model, opt)
        if cond.hnet:
            bnd = st["fronteras"]
        resets = st.get("reinicios", resets)
        frozen = st.get("consolidados", frozen)  # los hooks del congelado no viajan en el checkpoint
        freeze(model, opt, frozen)
        set_rng_state(rng, st["rng"])
    else:
        opt = adamw(model)
    if div:
        div.attach(model)

    def save(i: int, inside: dict | None) -> None:
        teacher = ll.teacher if ll else None
        save_state(ckpt, key, model, opt, {
            "R": R, "pasos": steps, "estancada": stalled, "expertos": experts, "aprendido": learned, "tarea": i,
            "dentro": inside,
            "buffer": {t: [astuple(e) for e in exs] for t, exs in buffer.items()}, "rng": rng_state(rng),
            "expertos_por_capa": [r.num_experts for r in routers(model)],
            "division": div.events if div else [], "division_acumulada": div._acc if div and inside else [],
            "fusion": mer.events if mer else [],
            "maestro": teacher.state_dict() if teacher else None,
            "maestro_expertos": [r.num_experts for r in routers(teacher)] if teacher else None,
            "congeladas": ll.frozen if ll else [],
            "fronteras": bnd, "consolidados": frozen, "reinicios": resets,
        })  # fmt: skip

    for i in range(start, len(order)):
        t, resumed = order[i], i == start and inner is not None
        if ll and not resumed:
            ll.start_task(model, opt, i)
        if div and not resumed:
            div._acc = []  # ventana nueva en cada tarea: la fusión y el crecimiento cambian las capas
        r = train_until(model, opt, [t], {t: evals[t]}, named=named, rng=rng, device=device,
                        replay=buffer if cond.replay else None, resume=inner if resumed else None,
                        save=(lambda inside, i=i: save(i, inside)) if ckpt else None,
                        on_step=div, aux_loss=ll.aux_loss if ll else None,
                        **{"patience": 40, **train_kw})  # fmt: skip
        learned.append(accuracy(model, evals[t], device))
        if cond.freeze_chunker and i == 0:
            model.model.freeze_boundaries()
        n_steps = r.steps
        if cond.consolidate and i < len(order) - 1:  # como phase2: el top-k puede repetir congelados viejos
            top = most_used(model, _calibration([t], seed, named, evals, device), cond.consolidate)
            frozen = [sorted(set(f) | s) for f, s in zip(frozen, top)]
            freeze(model, opt, frozen)
        if cond.reset and i < len(order) - 1:  # el uso de todas las tareas aprendidas: no libera lo de una vieja
            for layer, u in enumerate(usage(model, _calibration(order[: i + 1], seed, named, evals, device))):
                free = [e for e in u.argsort().tolist() if e not in frozen[layer]][: cond.reset]
                reinit(model, opt, layer, free, model.config.initializer_range)
                resets.append({"tarea": t, "capa": layer, "expertos": free, "uso": [int(u[e]) for e in free]})
        if mer:
            mer(model, opt, _calibration(order[: i + 1], seed, named, evals, device), task=t)
            if cond.heal:  # sin checkpoint: un corte acá retoma desde el cierre o el guardado anterior
                n_steps += train_until(model, opt, [t], {t: evals[t]}, named=named, rng=rng, device=device,
                                       replay=buffer if cond.replay else None, on_step=div,
                                       **{"patience": 40, **train_kw}).steps  # fmt: skip
        R.append({u: accuracy(model, evals[u], device) for u in TASKS})
        steps.append(n_steps)
        stalled.append(r.stalled)
        experts.append([x.num_experts for x in routers(model)])
        if cond.hnet:
            b, real = boundaries(model, bnd_ids).cpu(), (bnd_ids != PAD).cpu()
            prev = bnd["previas"]
            bnd["cambio"].append(None if prev is None else round(float((b != prev)[real].float().mean()), 4))
            bnd["bytes_por_chunk"].append(round(float(real.sum() / b.sum()), 3))
            bnd["previas"] = b
        if cond.replay:
            held = {e.prompt for e in evals[t]}
            buffer[t] = [sample([t], rng, named, None, held) for _ in range(BUFFER)]
        if ckpt:
            save(i + 1, None)
    spec = tree.specialization(model, {t: encode(evals[t][:64], device)[0] for t in TASKS})
    return {"condicion": asdict(cond), "semilla": seed, "con_nombre": named, "orden": order, "R": R,
            "especializacion": spec,
            "pasos": steps, "pasos_totales": sum(steps), "estancada": stalled, "expertos": experts, "aprendido": learned,
            "eventos_division": div.events if div else [], "eventos_fusion": mer.events if mer else [],
            "fronteras_cambio": bnd["cambio"], "bytes_por_chunk": bnd["bytes_por_chunk"], "consolidados": frozen,
            "reinicios": resets,
            **metrics(R, order, learned)}  # fmt: skip


def main(out: str, name: str, seed: str, named: str, ckpt: str | None = None) -> None:
    """Uso (VM con GPU): python -m mf_moe.sequential OUT_DIR CONDICION SEMILLA con|sin [CHECKPOINT]."""
    import json
    from pathlib import Path

    import torch

    device = "cuda" if torch.cuda.is_available() else "cpu"
    res = run(CONDITIONS[name], int(seed), named == "con", device, ckpt=ckpt)
    res["meta"] = {"device": device, "gpu": torch.cuda.get_device_name() if device == "cuda" else None}
    slug = f"{name.replace('/', '_').replace(', ', '_').replace(' ', '_')}_s{seed}_{named}"
    Path(out).mkdir(parents=True, exist_ok=True)
    Path(out, f"{slug}.json").write_text(json.dumps(res, ensure_ascii=False))
    print(f"== {slug}: bwt={res['bwt']:.4f} exactitud={res['exactitud_media']:.4f} pasos={res['pasos_totales']}",
          flush=True)  # fmt: skip


if __name__ == "__main__":
    import sys

    main(*sys.argv[1:6])
