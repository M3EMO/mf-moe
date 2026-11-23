import torch

from colab import littlebit_p0 as lb


def test_bit_accounting_matches_target():
    assert lb.rank_per_expert(0.55) == 168  # rango del ticket 01 para 512×1024
    for bpw in (1.0, 0.55, 0.3, 0.1):
        assert lb.bits_per_expert(lb.rank_per_expert(bpw)) <= bpw + 1e-9 or lb.rank_per_expert(bpw) == 8
        assert lb.bits_shared(lb.rank_shared(bpw, 32), 32) <= bpw + 1e-9
        assert lb.rank_shared(bpw, 32) > lb.rank_per_expert(bpw)  # compartir libera rango


def test_fp_full_rank_reconstructs_and_bin_beats_random_signs():
    g = torch.Generator().manual_seed(0)
    W = torch.randn(4, 16, 8, generator=g) @ torch.randn(8, 32, generator=g)  # rango 8 por experto
    for shared in (False, True):
        r = 32 if shared else 8
        assert (lb.compress(W, r, shared, "fp", g) - W).norm() / W.norm() < 1e-4
        err = {m: float((lb.compress(W, 8, shared, m, torch.Generator().manual_seed(1)) - W).norm() / W.norm())
               for m in ("bin", "rand")}
        assert err["bin"] < err["rand"] and err["bin"] < 1.0


def test_itq_rotation_is_orthogonal():
    R = lb.itq(torch.randn(50, 6), 10, torch.Generator().manual_seed(0))
    assert torch.allclose(R @ R.T, torch.eye(6), atol=1e-5)
