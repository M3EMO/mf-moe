import copy
import random

import pytest
import torch

from mf_moe import plasticity as P
from mf_moe.model import build, moe
from mf_moe.train import adamw

TINY = {"d": 64, "layers": 2}


def test_primsuma():
    assert P.primsuma(["1234567890"]) == "1113225522"
    assert P.primsuma(["6988442154"]) == "1242424144"


def test_sequence_cifrados_unicos_y_estables():
    order, pb, pc = P.sequence(0, 30)
    perms = [t.perm for t in order] + [pb.perm]
    assert len(set(perms)) == len(perms) and P.DIGITS not in perms
    assert {t.rule for t in order[:12]} == set(P.TASKS)
    assert P.sequence(0, 10)[0] == order[:10]  # la calibración corre el mismo principio de la fila
    assert pc.rule == "primsuma" and pb.rule == "mod"


def test_example_cifra_solo_la_respuesta():
    t = P.CTask("suma", "9876543210", "suma.3")
    plain = P.CTask("suma", P.DIGITS, "suma.3")
    a, b = P.example(t, random.Random(1)), P.example(plain, random.Random(1))
    assert a.prompt == b.prompt and a.prompt.startswith("suma.3: ")
    assert a.answer == b.answer.translate(str.maketrans(P.DIGITS, "9876543210"))


def test_reset_neurons_conserva_la_funcion():
    model = build(12, seed=0, **TINY)
    opt, util = adamw(model), P.NeuronUtility(model)
    ids = torch.randint(0, 200, (4, 16))
    model.eval()
    ref = copy.deepcopy(model)
    with torch.no_grad():
        moe(ref, 0)[0].down_proj[torch.tensor([0, 0, 1]), :, torch.tensor([0, 5, 3])] = 0
    P.reset_neurons(model, opt, util, 0, [0, 5, 64 + 3], 0.02)
    # la neurona nueva no aporta nada: la red calcula lo mismo que sin la vieja
    assert torch.allclose(model(input_ids=ids).logits, ref(input_ids=ids).logits, atol=1e-5)
    ex = moe(model, 0)[0]
    assert not torch.equal(ex.gate_up_proj[0, 5], moe(ref, 0)[0].gate_up_proj[0, 5])
    assert ex.down_proj[0, :, 5].abs().sum() == 0 and ex.down_proj[1, :, 3].abs().sum() == 0


def test_measure_y_rango():
    model = build(12, seed=0, **TINY)
    util = P.NeuronUtility(model)
    ids = torch.randint(0, 200, (8, 16))
    util.measure(model, ids)
    assert util.mean_u.shape == (2, 12, 64) and (util.mean_u >= 0).all() and util.mean_u.sum() > 0
    assert util.u.abs().sum() == 0  # la EMA no cambia
    assert all(0 <= d <= 1 for d in util.dormant())
    r = P.rank_features(model, ids, tokens=64)
    assert len(r) == 2 and all(1 <= x <= 64 for x in r)


def test_reglas_de_letras():
    assert P.cuenta("cefcchce") == "11123142" and P.unicas("cefcchce") == "cefh"
    t = P.CTask("unicas", P.DIGITS, "unicas")
    ex = P.example(t, random.Random(0))
    body = ex.prompt.removeprefix("unicas: ").removesuffix(" =")
    assert len(body) == P.LETTER_LEN and set(body) <= set(P.LETTERS) and ex.answer == P.unicas(body) + P.EOS


def test_diagnose(tmp_path, monkeypatch):
    for k, v in {"N_TASKS": 3, "STEPS": 2, "BATCH": 4, "PROBE_EVERY": 3, "PROBE_STEPS": 1, "PROBE_C_STEPS": 2,
                 "PROBE_EVAL": 1, "EVAL_N": 2, "FORGET_N": 1, "CALIB": 1, "MATURITY": 1}.items():  # fmt: skip
        monkeypatch.setattr(P, k, v)
    ck = str(tmp_path / "ck.pt")
    P.run("neuronas por paso", 0, "cpu", ck, n_tasks=3, log=lambda *_: None, reference=False, **TINY)
    for cond, path in (("neuronas por paso", ck), ("nuevo", None)):
        res = P.diagnose(cond, 0, "cpu", path, log=lambda *_: None, **TINY)
        assert [s["sonda"] for s in res["sondas"]] == ["primsuma", "cuenta", "unicas"]
        assert all(len(s["curva"]) == 2 and "grupos" in s["cambio"] for s in res["sondas"])
        assert (res["sondas"][0]["cambio"]["grupos"]["reiniciadas"]["neuronas"] > 0) == (cond != "nuevo")
    ck2 = str(tmp_path / "ck2.pt")
    P.run("expertos al cierre", 0, "cpu", ck2, n_tasks=3, log=lambda *_: None, reference=False, **TINY)
    old = torch.load(ck2, weights_only=True)
    old["state"]["age"].zero_()  # el código viejo no anotaba la edad
    torch.save(old, ck2)
    g = P.diagnose("expertos al cierre", 0, "cpu", ck2, log=lambda *_: None, **TINY)["sondas"][0]["cambio"]["grupos"]
    assert abs(g["reiniciadas"]["neuronas"] - P.RESET_EXPERTS / 12) < 1e-3  # los dos expertos del último cierre


def test_neuron_change_por_neurona():
    model = build(12, seed=0, **TINY)
    experts = [moe(model, i)[0] for i in range(2)]
    before = [(e.gate_up_proj.detach().float().clone(), e.down_proj.detach().float().clone()) for e in experts]
    assert P.neuron_change(experts, before).abs().sum() == 0
    with torch.no_grad():
        experts[1].gate_up_proj[3, 64 + 7] += 1.0  # la fila up de la neurona 7 del experto 3
        experts[0].down_proj[2, :, 5] += 1.0
    ch = P.neuron_change(experts, before)
    assert ch.shape == (2, 12, 64) and set(map(tuple, ch.nonzero().tolist())) == {(1, 3, 7), (0, 2, 5)}


@pytest.mark.parametrize("cond", P.CONDITIONS)
def test_run_y_resume(cond, tmp_path, monkeypatch):
    for k, v in {"STEPS": 4, "BATCH": 8, "PROBE_EVERY": 2, "PROBE_STEPS": 2, "PROBE_C_STEPS": 3, "PROBE_EVAL": 1,
                 "EVAL_N": 4, "FORGET_N": 2, "CALIB": 2, "MATURITY": 1}.items():  # fmt: skip
        monkeypatch.setattr(P, k, v)
    ck = str(tmp_path / "ck.pt")
    res = P.run(cond, 0, "cpu", ck, n_tasks=4, log=lambda *_: None, reference=False, **TINY)
    assert len(res["final"]) == 4 and len(res["rango"]) == 4 and len(res["olvido"]) == 3
    assert len(res["sondas"]) == 6  # dos sondas en las tareas 0, 2 y 4
    assert [len(x["curva"]) for x in res["sondas"][:2]] == [2, 3]  # la sonda c entrena más pasos
    assert "cambio" not in res["sondas"][0]  # antes de la primera tarea no hay grupos
    g = res["sondas"][2]["cambio"]["grupos"]
    assert abs(sum(v["neuronas"] for v in g.values()) - 1) < 1e-3 and abs(sum(v["cambio"] for v in g.values()) - 1) < 1e-3
    assert (g["reiniciadas"]["neuronas"] > 0) == (cond != "sin reinicio")
    again = P.run(cond, 0, "cpu", ck, n_tasks=4, log=lambda *_: None, reference=False, **TINY)
    assert len(again["sondas"]) == 6 and len(again["final"]) == 4  # el resume no repite sondas ni tareas


@pytest.mark.parametrize("cond", ["expertos al cierre, capas altas", "expertos al cierre, capas con peso"])
def test_reinicio_por_capas(cond, monkeypatch):
    for k, v in {"STEPS": 4, "BATCH": 8, "PROBE_EVERY": 10, "EVAL_N": 4, "CALIB": 2, "MATURITY": 1}.items():
        monkeypatch.setattr(P, k, v)
    kw = {"d": 64, "layers": 4}
    model, opts, masks = P.build(P.N_EXPERTS, seed=0, **kw), [], []
    monkeypatch.setattr(P, "build", lambda *a, **k: model)  # la corrida usa este modelo: se puede mirar al final
    monkeypatch.setattr(P, "adamw", lambda m, _f=P.adamw: opts.append(_f(m)) or opts[-1])

    def stats(m, ids, last, _f=P.route_stats):  # la capa 0 ignora a sus reiniciados; las demás les dan peso
        masks.append([int(x.sum()) for x in last])
        return [{**s, "peso_r": 0.0 if i == 0 else 0.5} for i, s in enumerate(_f(m, ids, last))]

    monkeypatch.setattr(P, "route_stats", stats)
    res = P.run(cond, 0, "cpu", n_tasks=2, log=lambda *_: None, reference=False, **kw)
    assert res["reinicios"] == 2 * P.RESET_EXPERTS * 3 and res["capas"] == [[1, 2, 3]] * 2  # capas altas de 4: 1 a 3
    zeroed = [int((opts[0].state[ly.mlp.experts.gate_up_proj]["exp_avg"].flatten(1).abs().sum(1) == 0).sum())
              for ly in model.model.layers]  # el último cierre deja en cero los momentos de los reiniciados
    assert zeroed == [0] + [P.RESET_EXPERTS] * 3
    if cond.endswith("capas con peso"):  # 1.er cierre: todos tienen la misma edad; 2.º: los últimos reiniciados
        assert masks == [[P.N_EXPERTS] * 4, [P.N_EXPERTS] + [P.RESET_EXPERTS] * 3]


def test_calibrate(monkeypatch):
    for k, v in {"STEPS": 2, "BATCH": 4, "PROBE_STEPS": 1, "PROBE_C_STEPS": 1, "PROBE_EVAL": 1, "EVAL_N": 4, "FORGET_N": 1, "CALIB": 1,
                 "MATURITY": 1}.items():  # fmt: skip
        monkeypatch.setattr(P, k, v)
    monkeypatch.setattr(P, "train_steps", lambda *a, _f=P.train_steps, **k: _f(*a[:3], min(a[3], 2), *a[4:], **k))
    res = P.calibrate(0, "cpu", log=lambda *_: None, n_tasks=2, cap=500, **TINY)
    assert len(res["aprender"]) == 3 and {"suma", "primsuma"} <= set(res["aprender"])
    assert len(res["corrida"]["final"]) == 2


def test_mechanism(tmp_path, monkeypatch):
    for k, v in {"STEPS": 4, "BATCH": 4, "PROBE_EVERY": 3, "PROBE_STEPS": 1, "PROBE_C_STEPS": 1, "PROBE_EVAL": 1,
                 "EVAL_N": 2, "FORGET_N": 1, "CALIB": 2}.items():  # fmt: skip
        monkeypatch.setattr(P, k, v)
    ck = str(tmp_path / "ck.pt")
    P.run("expertos al cierre", 0, "cpu", ck, n_tasks=3, log=lambda *_: None, reference=False, **TINY)
    res = P.mechanism("expertos al cierre", 0, "cpu", ck, n_tasks=3, every=2, log=lambda *_: None, **TINY)
    assert res["tarea"] == 3 and res["nombre"] == P.sequence(0)[0][3].name
    assert [c["paso"] for c in res["curva"]] == [0, 2, 4] and all(len(r) == P.RESET_EXPERTS for r in res["reiniciados"])
    assert all(0 <= x["lugares"] <= 1 for c in res["curva"] for x in c["capas"])
    assert len(res["cambio_reiniciados"]) == 2 and all(0 <= s <= 1 for s in res["cambio_reiniciados"])
