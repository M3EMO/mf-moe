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
    again = P.run(cond, 0, "cpu", ck, n_tasks=4, log=lambda *_: None, reference=False, **TINY)
    assert len(again["sondas"]) == 6 and len(again["final"]) == 4  # el resume no repite sondas ni tareas


def test_calibrate(monkeypatch):
    for k, v in {"STEPS": 2, "BATCH": 4, "PROBE_STEPS": 1, "PROBE_C_STEPS": 1, "PROBE_EVAL": 1, "EVAL_N": 4, "FORGET_N": 1, "CALIB": 1,
                 "MATURITY": 1}.items():  # fmt: skip
        monkeypatch.setattr(P, k, v)
    monkeypatch.setattr(P, "train_steps", lambda *a, _f=P.train_steps, **k: _f(*a[:3], min(a[3], 2), *a[4:], **k))
    res = P.calibrate(0, "cpu", log=lambda *_: None, n_tasks=2, cap=500, **TINY)
    assert len(res["aprender"]) == 3 and {"suma", "primsuma"} <= set(res["aprender"])
    assert len(res["corrida"]["final"]) == 2
