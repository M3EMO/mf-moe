"""Brazo H-Net (ticket 16 de vigia/.scratch/mf-moe-olvido): el MoE de `model.build` corre sobre los chunks
dinámicos de H-Net (Hwang, Wang y Gu, ICLR 2026; github.com/goombalab/hnet, MIT), no sobre bytes.

Una etapa: bytes → encoder (Mamba-2, Mamba-2, atención) → fronteras → chunks → capas del MoE → suavizado →
bytes → decoder (atención, Mamba-2, Mamba-2) → logits. El chunker se entrena junto con el MoE (usuario, P1b).
- Fronteras como `hnet/modules/dc.py`: p_t = (1 − cos(q_{t−1}, k_t)) / 2, frontera si p ≥ 0,5; la primera
  posición siempre es frontera. q y k arrancan en la identidad.
- Pérdida de razón (paper, ec. 10) con N = 3 (usuario, P3) y peso 0,03.
- Suavizado z̄_t = P_t ẑ_t + (1 − P_t) z̄_{t−1} sobre los chunks, como matriz triangular en espacio log; el
  estimador recto multiplica por 1 y deja pasar el gradiente de la confianza de la frontera.
- Mamba-2 en PyTorch puro: SSD por bloques como `ssd_minimal.py` de state-spaces/mamba (Apache 2.0). Corre en
  CPU para las pruebas; la prueba corta de Colab lo compara con los kernels de mamba_ssm.
- La atención del encoder y del decoder no lleva MLP: así H-Net con 7 capas de MoE iguala los parámetros del
  brazo sobre bytes con 8 (usuario, P4; ver `test_hnet_matches_byte_parameters`).
`HNet.model` es el cuerpo (bytes → capas del MoE sobre chunks): `moe`, `routers` y `Merger` lo usan como en el
brazo sobre bytes, y `model.router_valid` da las posiciones reales en el orden de `router.last`.
"""

from __future__ import annotations

import copy
import math

import torch
import torch.nn.functional as F
from torch import nn
from transformers.modeling_outputs import CausalLMOutput

from mf_moe.model import PAD, build

RATIO_N = 3  # bytes por chunk en media (usuario, P3)
RATIO_W = 0.03  # peso de la pérdida de razón (paper)
MAIN_LAYERS = 7  # capas del MoE sobre chunks: iguala los parámetros del brazo sobre bytes con 8 (P4)


def _segsum(x: torch.Tensor) -> torch.Tensor:
    """segsum[..., i, j] = x[..., j+1] + ... + x[..., i] para j ≤ i, −inf arriba de la diagonal."""
    T = x.size(-1)
    x = x[..., None].expand(*x.shape, T)
    x = x.masked_fill(~torch.tril(torch.ones(T, T, dtype=torch.bool, device=x.device), -1), 0)
    s = x.cumsum(-2)
    return s.masked_fill(~torch.tril(torch.ones(T, T, dtype=torch.bool, device=x.device)), -torch.inf)


def ssd(X, A, B, C, block: int = 64) -> torch.Tensor:
    """Recurrencia h_t = exp(A_t) h_{t−1} + B_t ⊗ X_t, y_t = C_t · h_t por bloques (Mamba-2, `ssd_minimal`).
    X (b, l, h, p), A (b, l, h), B y C (b, l, h, n). Rellena el largo con ceros al final: es causal."""
    b, length = X.shape[:2]
    pad = -length % block
    X, A, B, C = (F.pad(t, (0, 0) * (t.dim() - 2) + (0, pad)) for t in (X, A, B, C))
    c = (length + pad) // block
    X, B, C = (t.reshape(b, c, block, *t.shape[2:]) for t in (X, B, C))
    A = A.reshape(b, c, block, -1).permute(0, 3, 1, 2)  # b h c l
    Acs = A.cumsum(-1)
    Y_diag = torch.einsum("bclhn,bcshn,bhcls,bcshp->bclhp", C, B, torch.exp(_segsum(A)), X)
    states = torch.einsum("bclhn,bhcl,bclhp->bchpn", B, torch.exp(Acs[..., -1:] - Acs), X)
    states = torch.cat([torch.zeros_like(states[:, :1]), states], 1)
    decay = torch.exp(_segsum(F.pad(Acs[..., -1], (1, 0))))
    states = torch.einsum("bhzc,bchpn->bzhpn", decay, states)[:, :-1]
    Y_off = torch.einsum("bclhn,bchpn,bhcl->bclhp", C, states, torch.exp(Acs))
    return (Y_diag + Y_off).reshape(b, c * block, *X.shape[3:])[:, :length]


class Mamba2(nn.Module):
    """Capa Mamba-2 con la forma de `mamba_ssm.modules.mamba2.Mamba2` (ngroups = 1), en PyTorch puro."""

    def __init__(self, d: int, d_state: int = 128, d_conv: int = 4, expand: int = 2, headdim: int = 64):
        super().__init__()
        self.di, self.ds, self.nh, self.hd = expand * d, d_state, expand * d // headdim, headdim
        conv_dim = self.di + 2 * d_state
        self.in_proj = nn.Linear(d, 2 * self.di + 2 * d_state + self.nh, bias=False)
        self.conv1d = nn.Conv1d(conv_dim, conv_dim, d_conv, groups=conv_dim, padding=d_conv - 1)
        dt = torch.exp(torch.rand(self.nh) * (math.log(0.1) - math.log(1e-3)) + math.log(1e-3)).clamp(min=1e-4)
        self.dt_bias = nn.Parameter(dt + torch.log(-torch.expm1(-dt)))  # softplus⁻¹, como mamba_ssm
        self.A_log = nn.Parameter(torch.log(torch.empty(self.nh).uniform_(1, 16)))
        self.D = nn.Parameter(torch.ones(self.nh))
        self.norm = nn.RMSNorm(self.di, eps=1e-5)
        self.out_proj = nn.Linear(self.di, d, bias=False)

    def forward(self, u: torch.Tensor) -> torch.Tensor:
        b, length, _ = u.shape
        z, xBC, dt = self.in_proj(u).split([self.di, self.di + 2 * self.ds, self.nh], -1)
        xBC = F.silu(self.conv1d(xBC.transpose(1, 2))[..., :length].transpose(1, 2))
        x, Bm, Cm = xBC.split([self.di, self.ds, self.ds], -1)
        dt = F.softplus(dt.float() + self.dt_bias)
        x = x.reshape(b, length, self.nh, self.hd).float()
        y = ssd(x * dt[..., None], -torch.exp(self.A_log.float()) * dt,
                *(m.float()[:, :, None].expand(b, length, self.nh, self.ds) for m in (Bm, Cm)))
        y = (y + self.D.float()[:, None] * x).reshape(b, length, self.di)
        return self.out_proj(self.norm((y * F.silu(z.float())).to(u.dtype)))


class Attention(nn.Module):
    """Atención causal sin posiciones: las capas Mamba-2 de antes ya las codifican."""

    def __init__(self, d: int, heads: int):
        super().__init__()
        self.h = heads
        self.qkv, self.o = nn.Linear(d, 3 * d, bias=False), nn.Linear(d, d, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, length, d = x.shape
        q, k, v = self.qkv(x).reshape(b, length, 3, self.h, d // self.h).permute(2, 0, 3, 1, 4)
        return self.o(F.scaled_dot_product_attention(q, k, v, is_causal=True).transpose(1, 2).reshape(b, length, d))


class Stack(nn.Module):
    """Capas pre-norm con residuo y RMSNorm al final, como `isotropic.py`. `layout`: "m" Mamba-2, "t" atención."""

    def __init__(self, layout: str, d: int, heads: int):
        super().__init__()
        self.mix = nn.ModuleList(Mamba2(d) if c == "m" else Attention(d, heads) for c in layout)
        self.pre = nn.ModuleList(nn.RMSNorm(d, eps=1e-5) for _ in layout)
        self.norm = nn.RMSNorm(d, eps=1e-5)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        for pre, mix in zip(self.pre, self.mix):
            x = x + mix(pre(x))
        return self.norm(x)


def smooth(z: torch.Tensor, P: torch.Tensor) -> torch.Tensor:
    """z̄_t = P_t z_t + (1 − P_t) z̄_{t−1} sobre el eje 1, con una matriz triangular en espacio log (fp32)."""
    P = P.float().clamp(1e-4, 1 - 1e-4)
    cs = torch.log1p(-P).cumsum(1)
    W = torch.exp((cs[:, :, None] - cs[:, None, :]).masked_fill(
        ~torch.tril(torch.ones(P.shape[1], P.shape[1], dtype=torch.bool, device=P.device)), -torch.inf))
    return (W * P[:, None, :]) @ z.float()


class Body(nn.Module):
    """bytes → encoder → chunks → capas del MoE. Guarda el chunking de la última pasada en `last`."""

    def __init__(self, main, enc: str = "mmt"):
        super().__init__()
        d, heads = main.config.hidden_size, main.config.num_attention_heads
        self.main = main
        self.enc = Stack(enc, d, heads)
        self.q, self.k = nn.Linear(d, d, bias=False), nn.Linear(d, d, bias=False)
        for lin in (self.q, self.k):
            nn.init.eye_(lin.weight)
        self.last: dict = {}
        self.frozen: nn.ModuleDict | None = None  # copia fija que decide las fronteras (`freeze_boundaries`)

    def freeze_boundaries(self) -> None:
        """Copia fija de embeddings, encoder, q y k: las fronteras dejan de moverse y el resto sigue entrenando.
        La copia no ata los embeddings a la cabeza: los embeddings entrenables siguen atados."""
        parts = {"embed": self.main.embed_tokens, "enc": self.enc, "q": self.q, "k": self.k}
        self.frozen = copy.deepcopy(nn.ModuleDict(parts)).requires_grad_(False)

    @property
    def layers(self):
        return self.main.layers

    def forward(self, input_ids: torch.Tensor, force_p: float | None = None, **_):
        h = self.enc(self.main.embed_tokens(input_ids))
        hb, q, k = h, self.q, self.k
        if self.frozen is not None:
            with torch.no_grad():
                f = self.frozen
                hb, q, k = f["enc"](f["embed"](input_ids)), f["q"], f["k"]
        cos = F.cosine_similarity(q(hb[:, :-1]).float(), k(hb[:, 1:]).float(), dim=-1)
        p = F.pad(((1 - cos) / 2).clamp(0, 1), (1, 0), value=1.0)
        if force_p is not None:  # para las pruebas: todas fronteras (1) o ninguna salvo la primera
            p = torch.full_like(p, force_p).index_fill(1, torch.tensor([0], device=p.device), 1.0)
        b = p >= 0.5
        cid = b.long().cumsum(1) - 1  # chunk de cada byte
        rows, cols = b.nonzero(as_tuple=True)
        counts = b.sum(1)
        M = int(counts.max())
        idx = (rows, cid[rows, cols])
        chunks = h.new_zeros(h.shape[0], M, h.shape[2]).index_put(idx, h[rows, cols])
        Pc = p.new_zeros(h.shape[0], M).index_put(idx, p[rows, cols])
        real = (input_ids != PAD).float()
        has_real = real.new_zeros(h.shape[0], M).index_put((torch.arange(h.shape[0], device=h.device)[:, None]
                                                             .expand_as(cid), cid), real, accumulate=True) > 0
        self.last = {"b": b, "p": p, "cid": cid, "M": M, "valid": has_real, "real": real > 0}
        zc = self.main(inputs_embeds=chunks).last_hidden_state
        return h, zc, Pc


class HNet(nn.Module):
    """El brazo entero: `Body`, suavizado, residuo, decoder y la cabeza atada a los embeddings de bytes."""

    def __init__(self, main_lm, enc: str = "mmt", dec: str = "tmm", ratio_n: int = RATIO_N):
        super().__init__()
        cfg = main_lm.config
        self.config, self.ratio_n = cfg, ratio_n
        self.model = Body(main_lm.model, enc)
        self.lm_head = main_lm.lm_head  # atada a model.main.embed_tokens
        self.residual = nn.Linear(cfg.hidden_size, cfg.hidden_size)
        nn.init.zeros_(self.residual.weight)
        nn.init.zeros_(self.residual.bias)
        self.dec = Stack(dec, cfg.hidden_size, cfg.num_attention_heads)

    def forward(self, input_ids: torch.Tensor, labels: torch.Tensor | None = None, force_p: float | None = None,
                **_) -> CausalLMOutput:  # fmt: skip
        h, zc, Pc = self.model(input_ids, force_p=force_p)
        st = self.model.last
        zbar = smooth(zc, Pc).to(h.dtype)
        up = zbar[torch.arange(h.shape[0], device=h.device)[:, None], st["cid"]]
        c = torch.where(st["b"], st["p"], 1 - st["p"])
        x = up * (1 + c - c.detach())[..., None].to(h.dtype) + self.residual(h)  # estimador recto: vale 1
        logits = self.lm_head(self.dec(x))
        loss = None
        if labels is not None:
            ce = F.cross_entropy(logits[:, :-1].flatten(0, 1).float(), labels[:, 1:].reshape(-1), ignore_index=-100)
            loss = ce + RATIO_W * ratio_loss(st["b"][st["real"]], st["p"][st["real"]], self.ratio_n)
        return CausalLMOutput(loss=loss, logits=logits)

    def router_valid(self, ids: torch.Tensor | None = None) -> torch.Tensor:
        """Chunks con algún byte real, aplanados en el orden de `router.last` de la última pasada."""
        return self.model.last["valid"].reshape(-1)

    def router_mean(self, x: torch.Tensor) -> torch.Tensor:
        """Media por chunk de un valor por byte (b, l), ignorando NaN; NaN si el chunk no tiene ninguno."""
        st = self.model.last
        ok = ~x.isnan()
        rows = torch.arange(x.shape[0], device=x.device)[:, None].expand_as(st["cid"])
        s = x.new_zeros(x.shape[0], st["M"]).index_put((rows, st["cid"]), x.nan_to_num(), accumulate=True)
        n = x.new_zeros(x.shape[0], st["M"]).index_put((rows, st["cid"]), ok.to(x.dtype), accumulate=True)
        return torch.where(n > 0, s / n.clamp_min(1), float("nan")).reshape(-1)


def ratio_loss(b: torch.Tensor, p: torch.Tensor, n: int) -> torch.Tensor:
    """N/(N−1) · ((N−1)·F·G + (1−F)(1−G)), F = fracción de fronteras, G = probabilidad media (ec. 10)."""
    Fr, G = b.float().mean(), p.float().mean()
    return n / (n - 1) * ((n - 1) * Fr * G + (1 - Fr) * (1 - G))


def build_hnet(n_experts: int, seed: int = 0, main_layers: int = MAIN_LAYERS, **kw) -> HNet:
    main = build(n_experts, seed=seed, layers=main_layers, **kw)
    torch.manual_seed(seed + 1)  # el encoder y el decoder no mueven la inicialización del MoE
    return HNet(main)


@torch.no_grad()
def boundaries(model: HNet, ids: torch.Tensor) -> torch.Tensor:
    """Fronteras (b, l) sobre `ids` fijos: la estabilidad entre tareas compara estas máscaras (P1b)."""
    was = model.training
    model.eval()
    model.model(ids)
    model.train(was)
    return model.model.last["b"] & model.model.last["real"]
