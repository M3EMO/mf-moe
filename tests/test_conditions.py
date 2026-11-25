import pytest

import mf_moe.sequential as S
from mf_moe.division import Divider
from mf_moe.hnet import build_hnet
from mf_moe.model import build

KW = {"seed": 0, "named": True, "device": "cpu", "eval_n": 5, "batch": 8, "eval_every": 2, "patience": 2,
      "log": lambda r: None}  # fmt: skip


@pytest.fixture(autouse=True)
def tiny(monkeypatch):
    monkeypatch.setattr(S, "build", lambda n, seed=0: build(n, seed=seed, d=64, layers=1))
    monkeypatch.setattr(S, "build_hnet", lambda n, seed=0: build_hnet(n, seed=seed, d=64, main_layers=1))
    monkeypatch.setattr(S, "BUFFER", 3)
    monkeypatch.setattr(S, "CALIB", 2)
    # división frecuente para que crezca en pocos pasos
    monkeypatch.setattr(S, "Divider", lambda signal, **kw: Divider(signal=signal, z=-1e9, every=2, max_experts=9, **kw))


def test_fourteen_preregistered_conditions_two_merge_repairs_and_two_trees():
    assert len(S.CONDITIONS) == 24 and S.CONDITIONS[S.PRINCIPAL.name] == S.PRINCIPAL
    assert [c.name for c in S.CONDITIONS.values() if c.hnet] == [
        "hnet/fijo+repetición", "hnet/fractal/duda+salidas", "hnet/consolidación/uso",
        "hnet/fijo+repetición, chunker congelado"]
    assert [c.name for c in S.CONDITIONS.values() if c.consolidate] == [
        "consolidación/uso", "hnet/consolidación/uso", "consolidación/uso+reinicio"]
    assert [c.name for c in S.CONDITIONS.values() if c.merge_align] == ["fractal/duda+salidas, fusión alineada"]
    assert [c.name for c in S.CONDITIONS.values() if c.heal] == ["fractal/duda+salidas, con recuperación"]
    assert [c.name for c in S.CONDITIONS.values() if c.tree] == ["jerárquico/duda", "jerárquico/duda+congelar"]


@pytest.mark.parametrize("name", list(S.CONDITIONS))
def test_every_condition_runs_end_to_end(name):
    out = S.run(S.CONDITIONS[name], **KW)
    cond = S.CONDITIONS[name]
    assert len(out["R"]) == 12 and len(out["expertos"]) == 12
    if cond.divide:
        assert out["eventos_division"] and max(out["expertos"][-1]) > 6
    if cond.hnet:  # P1b del ticket 16: una medida de fronteras por tarea, la primera sin anterior
        assert len(out["fronteras_cambio"]) == 12 and out["fronteras_cambio"][0] is None
        assert all(0 <= c <= 1 for c in out["fronteras_cambio"][1:]) and min(out["bytes_por_chunk"]) >= 1
    if cond.freeze_chunker:  # la copia fija se toma al cerrar la primera tarea: después nada se mueve
        assert out["fronteras_cambio"][1:] == [0.0] * 11
    if cond.lifelong:
        assert out["expertos"][-1] == [12]
    if not (cond.divide or cond.lifelong):
        assert out["expertos"][-1] == [cond.n_experts] and not out["eventos_division"]
    n_frozen = len(out["consolidados"][0])
    assert (cond.consolidate <= n_frozen <= 11 * cond.consolidate) if cond.consolidate else n_frozen == 0
    assert len(out["reinicios"]) == 11 * (cond.reset > 0)  # una capa en las pruebas, sin la última tarea
    assert all(len(ev["expertos"]) == cond.reset for ev in out["reinicios"])


def test_reset_never_touches_a_frozen_expert(monkeypatch):
    frozen, seen = [[]], []
    real_freeze, real_reinit = S.freeze, S.reinit

    def freeze(model, opt, f):
        frozen[0] = [list(x) for x in f]
        real_freeze(model, opt, f)

    def reinit(model, opt, layer, rows, std):
        assert not set(rows) & set(frozen[0][layer]), (rows, frozen[0][layer])
        seen.append(rows)
        real_reinit(model, opt, layer, rows, std)

    monkeypatch.setattr(S, "freeze", freeze)
    monkeypatch.setattr(S, "reinit", reinit)
    S.run(S.CONDITIONS["consolidación/uso+reinicio"], **KW)
    assert len(seen) == 11


def test_consolidation_freezes_the_most_used_experts():
    import torch

    from mf_moe.train import adamw

    model = S.build(6)
    opt = adamw(model)
    ids = torch.randint(1, 256, (4, 16))
    top = S.most_used(model, ids, 2)
    assert len(top) == 1 and len(top[0]) == 2
    S.freeze(model, opt, [sorted(top[0])])
    experts, router = S.moe(model, 0)
    params = (experts.gate_up_proj, experts.down_proj, router.weight)
    before = [p.detach().clone() for p in params]
    for _ in range(2):
        model(input_ids=ids, labels=ids).loss.backward()
        opt.step()
        opt.zero_grad()
    rows, rest = sorted(top[0]), sorted(set(range(6)) - top[0])
    assert all(torch.equal(p[rows], b[rows]) for p, b in zip(params, before))
    assert all(not torch.equal(p[rest], b[rest]) for p, b in zip(params, before))


def test_reinit_draws_new_rows_and_clears_their_moments():
    import torch

    from mf_moe.train import adamw

    model = S.build(6)
    opt = adamw(model)
    ids = torch.randint(1, 256, (4, 16))
    model(input_ids=ids, labels=ids).loss.backward()
    opt.step()
    experts, router = S.moe(model, 0)
    params = (experts.gate_up_proj, experts.down_proj, router.weight)
    before = [p.detach().clone() for p in params]
    S.reinit(model, opt, 0, [1, 4], 0.02)
    for p, b in zip(params, before):
        assert not torch.equal(p[[1, 4]], b[[1, 4]]) and torch.equal(p[[0, 2, 3, 5]], b[[0, 2, 3, 5]])
        assert abs(p[[1, 4]].std().item() - 0.02) < 0.005
        assert all(not v[[1, 4]].any() for v in opt.state[p].values() if v.dim())


def test_checkpoint_restores_the_exact_state_of_a_grown_and_merged_model(tmp_path):
    import torch

    from mf_moe.division import resize, split
    from mf_moe.merging import merge_pair
    from mf_moe.resume import apply_state, read_state, save_state
    from mf_moe.train import adamw

    model = S.build(6)
    opt = adamw(model)
    for _ in range(3):
        split(model, opt, 0, 1, row_dir=torch.randn(64))
    merge_pair(model, opt, 0, 2, 7)
    ckpt = str(tmp_path / "ckpt.pt")
    save_state(ckpt, "k", model, opt, {"expertos_por_capa": [8]})
    fresh = S.build(6)
    ck = read_state(ckpt, "k")
    resize(fresh, ck["state"]["expertos_por_capa"])
    opt2 = adamw(fresh)
    apply_state(ck, fresh, opt2)
    assert all(torch.equal(a, b) for a, b in zip(model.state_dict().values(), fresh.state_dict().values()))
    assert opt2.state_dict()["state"].keys() == opt.state_dict()["state"].keys()


@pytest.mark.parametrize("name", [S.PRINCIPAL.name, "lifelong-moe", "jerárquico/duda+congelar", "consolidación/uso",
                                  "hnet/fijo+repetición, chunker congelado", "consolidación/uso+reinicio"])
def test_resume_mid_task_restores_the_run_of_a_growing_model(name, monkeypatch, tmp_path):
    # Bit a bit no coincide: en CPU, grouped_mm elige kernel según la alineación de los tensores cargados,
    # y una fusión cerca del umbral puede cambiar de lado. Lo ya hecho antes del corte sí tiene que coincidir.
    cond = S.CONDITIONS[name]
    full = S.run(cond, **KW)
    real, calls = S.accuracy, {"n": 0}

    def crash(*a, **k):
        calls["n"] += 1
        if calls["n"] == 12 * 6 + 1:  # en la evaluación posterior a la séptima tarea
            raise RuntimeError("VM retirada")
        return real(*a, **k)

    ckpt = str(tmp_path / "ckpt.pt")
    monkeypatch.setattr(S, "accuracy", crash)
    with pytest.raises(RuntimeError):
        S.run(cond, ckpt=ckpt, save_every=2, **KW)
    monkeypatch.setattr(S, "accuracy", real)
    resumed = S.run(cond, ckpt=ckpt, save_every=2, **KW)
    assert len(resumed["R"]) == 12 and resumed["orden"] == full["orden"]
    assert resumed["expertos"][:6] == full["expertos"][:6] and resumed["pasos"][:6] == full["pasos"][:6]

