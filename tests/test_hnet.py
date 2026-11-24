import torch

from mf_moe.hnet import boundaries, build_hnet, smooth, ssd
from mf_moe.model import PAD, build


def _params(m):
    return sum(p.numel() for p in m.parameters())


def test_ssd_matches_naive_recurrence():
    g = torch.Generator().manual_seed(0)
    b, L, h, p, n = 2, 37, 3, 4, 5  # largo que no es múltiplo del bloque
    X, B, C = torch.randn(b, L, h, p, generator=g), torch.randn(b, L, h, n, generator=g), torch.randn(b, L, h, n, generator=g)
    A = -torch.rand(b, L, h, generator=g)
    state, ys = torch.zeros(b, h, p, n), []
    for t in range(L):
        state = torch.exp(A[:, t])[..., None, None] * state + X[:, t, :, :, None] * B[:, t, :, None, :]
        ys.append((state * C[:, t, :, None, :]).sum(-1))
    assert torch.allclose(ssd(X, A, B, C, block=8), torch.stack(ys, 1), atol=1e-4)


def test_smooth_matches_ema():
    g = torch.Generator().manual_seed(1)
    z, P = torch.randn(2, 9, 4, generator=g), torch.rand(2, 9, generator=g)
    P[:, 0] = 1.0
    ref, prev = [], torch.zeros(2, 4)
    for t in range(9):
        pt = P[:, t].clamp(1e-4, 1 - 1e-4)[:, None]
        prev = pt * z[:, t] + (1 - pt) * prev
        ref.append(prev)
    assert torch.allclose(smooth(z, P), torch.stack(ref, 1), atol=1e-4)


def _tiny(n_experts=4):
    return build_hnet(n_experts, seed=0, main_layers=2, d=128).eval()


def test_hnet_is_causal():
    model = _tiny()
    g = torch.Generator().manual_seed(2)
    ids = torch.randint(1, 256, (2, 40), generator=g)
    with torch.no_grad():
        a = model(ids).logits
        ids2 = ids.clone()
        ids2[:, 25:] = torch.randint(1, 256, (2, 15), generator=g)
        b = model(ids2).logits
    assert torch.allclose(a[:, :25], b[:, :25], atol=1e-4)
    assert not torch.allclose(a[:, 25:], b[:, 25:], atol=1e-4)


def test_every_byte_a_chunk_and_router_positions():
    model = _tiny()
    ids = torch.randint(1, 256, (3, 20))
    ids[0, 15:] = PAD
    with torch.no_grad():
        model(ids, force_p=1.0)
    assert model.model.last["M"] == 20
    assert int(model.router_valid().sum()) == int((ids != PAD).sum())
    assert torch.allclose(model.router_mean(torch.arange(60.0).reshape(3, 20)), torch.arange(60.0))
    with torch.no_grad():
        model(ids, force_p=0.0)  # un solo chunk por fila
    assert model.model.last["M"] == 1
    x = torch.full((3, 20), float("nan"))
    x[1, 3] = 5.0
    m = model.router_mean(x)
    assert m[1] == 5.0 and m[0].isnan() and m[2].isnan()


def test_training_step_reaches_the_chunker():
    model = build_hnet(4, seed=0, main_layers=2, d=128).train()
    ids = torch.randint(1, 256, (2, 30))
    labels = ids.clone()
    out = model(ids, labels=labels)
    out.loss.backward()
    assert out.loss.isfinite()
    assert model.model.q.weight.grad is not None and model.model.q.weight.grad.abs().sum() > 0
    assert boundaries(model, ids).shape == ids.shape


def test_hnet_matches_byte_parameters():
    """P4: H-Net con 7 capas de MoE y 12 expertos queda a menos del 3 % del brazo sobre bytes con 8."""
    byte, hnet = _params(build(12, seed=0)), _params(build_hnet(12, seed=0))
    assert abs(hnet - byte) / byte < 0.03, (hnet, byte)
