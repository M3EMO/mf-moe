import torch
import torch.nn.functional as F

from colab.nanoquant_moe import SplitExperts, groups


def fused(weight, inputs, expert_size):  # GraniteMoeParallelExperts.forward de transformers 4.51.3
    xs = inputs.split(expert_size, dim=0)
    return torch.cat([F.linear(xs[i], weight[i]) for i in range(weight.shape[0])], 0)


def test_split_experts_matches_fused_moe():
    g = torch.Generator().manual_seed(0)
    E, H, I = 4, 16, 8
    w_in, w_out = torch.randn(E, 2 * I, H, generator=g), torch.randn(E, H, I, generator=g)
    sizes = [5, 0, 3, 7]  # un experto sin tokens
    x = torch.randn(sum(sizes), H, generator=g)
    s_in, s_out = SplitExperts(w_in, ("gate", "up")), SplitExperts(w_out, ("down",))

    def moe(f_in, f_out):
        a, b = f_in(x, sizes).chunk(2, dim=-1)
        return f_out(F.silu(a) * b, sizes)

    ref = moe(lambda z, s: fused(w_in, z, s), lambda z, s: fused(w_out, z, s))
    assert torch.allclose(moe(s_in, s_out), ref, atol=1e-5)
    assert s_in.gate[2].weight.shape == (I, H) and s_out.down[0].weight.shape == (H, I)


def test_groups_cover_every_expert_linear_once():
    names = [n for g in groups(32) for n in g]
    assert len(names) == len(set(names)) == 4 + 3 * 32


def test_fit_real_batches_match_accumulation():
    import copy

    from colab.nanoquant_moe import _fit

    class Block(torch.nn.Module):  # forward(x, **kwargs) -> tupla, como un bloque decoder
        def __init__(self):
            super().__init__()
            self.a, self.b = torch.nn.Linear(6, 12), torch.nn.Linear(12, 6)

        def forward(self, x, **kwargs):
            return (self.b(F.silu(self.a(x))),)

    g = torch.Generator().manual_seed(1)
    x, y, imp = torch.randn(10, 5, 6, generator=g), torch.randn(10, 5, 6, generator=g), torch.rand(6, generator=g)
    torch.manual_seed(0)
    blocks = [Block(), None]
    blocks[1] = copy.deepcopy(blocks[0])
    w0 = blocks[0].a.weight.detach().clone()
    for blk, micro in zip(blocks, (1, 4)):  # 10 muestras: el último lote queda de 2, como en NanoQuant
        opt = torch.optim.AdamW(blk.parameters(), lr=1e-2, weight_decay=0)
        _fit(blk, opt, 1e-6, x, y, imp, {}, batch_size=4, epochs=3, seed=0, micro=micro)
    for p, q in zip(*(b.parameters() for b in blocks)):
        assert torch.allclose(p, q, atol=1e-5)
    assert not torch.allclose(blocks[0].a.weight, w0)  # el ajuste movió los pesos


def test_check_batched_catches_samples_mixing():
    import pytest

    from colab.nanoquant_moe import check_batched

    class Ok(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.lin = torch.nn.Linear(6, 6)

        def forward(self, x, **kwargs):
            return (self.lin(x) * kwargs["scale"][0],)

    class Mixes(Ok):  # mezcla muestras del lote, como un kwarg que no se difunde bien
        def forward(self, x, **kwargs):
            return (self.lin(x) - self.lin(x).mean(0, keepdim=True),)

    x = torch.randn(4, 5, 6).to(torch.bfloat16)
    kw = {"scale": (torch.ones(1, 5, 1, dtype=torch.bfloat16),)}
    assert check_batched(Ok().to(torch.bfloat16), x, kw) < 1e-3
    with pytest.raises(AssertionError):
        check_batched(Mixes().to(torch.bfloat16), x, kw)
