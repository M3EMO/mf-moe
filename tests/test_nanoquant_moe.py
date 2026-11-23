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
