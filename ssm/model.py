"""A small language model whose layers are attention, Mamba-2, a liquid CfC cell, or a mix.

Every layer is   x + Mixer(RMSNorm(x))   then   x + MLP(RMSNorm(x)),
so the only thing that changes between models is the mixer: how a position
reads from earlier positions. `pattern` names the mixer of each layer:
"AAAA" is a Transformer, "MMMM" is Mamba-2, "MMAM" a hybrid, "LLLL" a liquid
network (cfc.py).

The Mamba-2 mixer (`Mamba2Mixer`) is written out here; its core recurrence is
in ssd.py. The attention mixer uses PyTorch's fused scaled_dot_product_attention:
it is the baseline, not the subject.

Positions: models with at least one recurrent (Mamba or CfC) layer use no
positional encoding, because the recurrence already knows order (as in Jamba).
The pure attention model gets learned position embeddings.

Both mixers support `step`, one token at a time with a cache, for generation:
attention caches every past key and value (grows with length), Mamba caches a
fixed-size state (does not).
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F

from .cfc import CfCMixer
from .ssd import ssd_chunked

MIXERS = "AML"   # A = attention, M = Mamba-2, L = liquid (CfC)


@dataclass
class ModelConfig:
    vocab_size: int
    pattern: str = "AAAA"       # one letter per layer: A = attention, M = Mamba-2
    d_model: int = 128
    n_head: int = 4             # attention heads
    block_size: int = 256       # training context (attention positions)
    d_inner: int = 160          # Mamba expansion width (160 ~ matches attention's parameters)
    headdim: int = 16           # Mamba channels per head (d_inner / headdim heads)
    d_state: int = 16           # Mamba state size N
    d_conv: int = 4             # Mamba causal convolution width
    chunk: int = 16             # SSD chunk length (16 was fastest on CPU at length 256)
    cfc_hidden: int = 96        # CfC state size (96 / 96 ~ matches attention's parameters)
    cfc_backbone: int = 96      # CfC backbone width
    dropout: float = 0.0

    def to_dict(self) -> dict:
        return asdict(self)


class RMSNorm(nn.Module):
    def __init__(self, d: int, eps: float = 1e-5):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(d))

    def forward(self, x):
        return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps) * self.weight


class Attention(nn.Module):
    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.h = cfg.n_head
        self.qkv = nn.Linear(cfg.d_model, 3 * cfg.d_model, bias=False)
        self.out = nn.Linear(cfg.d_model, cfg.d_model, bias=False)

    def _split(self, x):
        b, T, _ = x.shape
        q, k, v = self.qkv(x).chunk(3, dim=-1)
        return [t.view(b, T, self.h, -1).transpose(1, 2) for t in (q, k, v)]

    def forward(self, x):
        b, T, D = x.shape
        q, k, v = self._split(x)
        y = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        return self.out(y.transpose(1, 2).reshape(b, T, D))

    def step(self, x, cache):
        """x: (b, 1, D). cache: (k, v) of all previous positions, or None."""
        q, k, v = self._split(x)
        if cache is not None:
            k, v = torch.cat([cache[0], k], 2), torch.cat([cache[1], v], 2)
        y = F.scaled_dot_product_attention(q, k, v)  # one query sees every cached position
        return self.out(y.transpose(1, 2).reshape(x.shape)), (k, v)


class Mamba2Mixer(nn.Module):
    """in_proj -> (z, x, B, C, dt); causal depthwise conv on (x, B, C); SSD; gate with z; out_proj."""

    def __init__(self, cfg: ModelConfig):
        super().__init__()
        assert cfg.d_inner % cfg.headdim == 0
        self.cfg = cfg
        self.n_heads = cfg.d_inner // cfg.headdim
        self.conv_dim = cfg.d_inner + 2 * cfg.d_state
        self.in_proj = nn.Linear(cfg.d_model, 2 * cfg.d_inner + 2 * cfg.d_state + self.n_heads, bias=False)
        self.conv = nn.Conv1d(self.conv_dim, self.conv_dim, cfg.d_conv, groups=self.conv_dim, padding=cfg.d_conv - 1)
        # dt = softplus(raw + dt_bias), initialised so dt starts between 0.001 and 0.1 (as in Mamba)
        dt = torch.exp(torch.rand(self.n_heads) * (math.log(0.1) - math.log(1e-3)) + math.log(1e-3))
        self.dt_bias = nn.Parameter(dt + torch.log(-torch.expm1(-dt)))   # inverse softplus
        self.A_log = nn.Parameter(torch.log(torch.empty(self.n_heads).uniform_(1, 16)))  # A in [-16, -1]
        self.D = nn.Parameter(torch.ones(self.n_heads))                  # skip connection per head
        self.norm = RMSNorm(cfg.d_inner)
        self.out_proj = nn.Linear(cfg.d_inner, cfg.d_model, bias=False)

    def _split(self, zxbcdt):
        c = self.cfg
        return torch.split(zxbcdt, [c.d_inner, self.conv_dim, self.n_heads], dim=-1)

    def _ssm_inputs(self, xBC, dt):
        c = self.cfg
        x, B, C = torch.split(F.silu(xBC), [c.d_inner, c.d_state, c.d_state], dim=-1)
        x = x.view(*x.shape[:-1], self.n_heads, c.headdim)
        return x, F.softplus(dt + self.dt_bias), -torch.exp(self.A_log), B, C

    def _out(self, y, x, z):
        y = y + x * self.D[:, None]                                    # skip connection
        y = y.reshape(*y.shape[:-2], self.cfg.d_inner)
        return self.out_proj(self.norm(y) * F.silu(z))                  # gated output

    def forward(self, u):
        T = u.size(1)
        z, xBC, dt = self._split(self.in_proj(u))
        xBC = self.conv(xBC.transpose(1, 2))[..., :T].transpose(1, 2)  # causal: drop the right padding
        x, dt, A, B, C = self._ssm_inputs(xBC, dt)
        y, _ = ssd_chunked(x, dt, A, B, C, chunk=self.cfg.chunk)
        return self._out(y, x, z)

    def step(self, u, cache):
        """u: (b, 1, D). cache: (last d_conv-1 conv inputs, SSM state); fixed size whatever the length."""
        c = self.cfg
        b = u.size(0)
        z, xBC, dt = self._split(self.in_proj(u[:, 0]))
        if cache is None:
            cache = (u.new_zeros(b, self.conv_dim, c.d_conv - 1), u.new_zeros(b, self.n_heads, c.headdim, c.d_state))
        conv_buf, state = cache
        window = torch.cat([conv_buf, xBC[..., None]], dim=-1)          # (b, conv_dim, d_conv)
        xBC = (window * self.conv.weight[:, 0]).sum(-1) + self.conv.bias
        x, dt, A, B, C = self._ssm_inputs(xBC, dt)
        state = torch.exp(dt * A)[..., None, None] * state + torch.einsum("bhp,bn->bhpn", x * dt[..., None], B)
        y = torch.einsum("bhpn,bn->bhp", state, C)
        return self._out(y, x, z)[:, None], (window[..., 1:], state)


class MLP(nn.Module):
    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.fc = nn.Linear(cfg.d_model, 4 * cfg.d_model)
        self.proj = nn.Linear(4 * cfg.d_model, cfg.d_model)
        self.drop = nn.Dropout(cfg.dropout)

    def forward(self, x):
        return self.drop(self.proj(F.gelu(self.fc(x))))


class Layer(nn.Module):
    def __init__(self, cfg: ModelConfig, kind: str):
        super().__init__()
        self.kind = kind
        self.n1, self.n2 = RMSNorm(cfg.d_model), RMSNorm(cfg.d_model)
        if kind == "A":
            self.mixer = Attention(cfg)
        elif kind == "M":
            self.mixer = Mamba2Mixer(cfg)
        else:
            self.mixer = CfCMixer(cfg.d_model, cfg.cfc_hidden, cfg.cfc_backbone)
        self.mlp = MLP(cfg)
        self.drop = nn.Dropout(cfg.dropout)

    def forward(self, x):
        x = x + self.drop(self.mixer(self.n1(x)))
        return x + self.mlp(self.n2(x))

    def step(self, x, cache):
        y, cache = self.mixer.step(self.n1(x), cache)
        x = x + y
        return x + self.mlp(self.n2(x)), cache


class LM(nn.Module):
    def __init__(self, cfg: ModelConfig):
        super().__init__()
        if not cfg.pattern or set(cfg.pattern) - set(MIXERS):
            raise ValueError(f"pattern must use the letters {MIXERS}, got {cfg.pattern!r}")
        self.cfg = cfg
        self.emb = nn.Embedding(cfg.vocab_size, cfg.d_model)
        # only a pure attention model needs positions; any recurrent layer already knows order
        self.pos = nn.Embedding(cfg.block_size, cfg.d_model) if set(cfg.pattern) == {"A"} else None
        self.layers = nn.ModuleList(Layer(cfg, k) for k in cfg.pattern)
        self.norm = RMSNorm(cfg.d_model)
        self.head = nn.Linear(cfg.d_model, cfg.vocab_size, bias=False)
        self.head.weight = self.emb.weight
        for name, p in self.named_parameters():
            if p.dim() == 2 and "conv" not in name:
                nn.init.normal_(p, std=0.02)
            if name.endswith(("out.weight", "out_proj.weight", "mlp.proj.weight")):
                nn.init.normal_(p, std=0.02 / math.sqrt(2 * len(cfg.pattern)))

    def num_params(self) -> int:
        return sum(p.numel() for p in self.parameters())

    def forward(self, idx, targets=None):
        x = self.emb(idx)
        if self.pos is not None:
            x = x + self.pos(torch.arange(idx.size(1), device=idx.device))
        for layer in self.layers:
            x = layer(x)
        logits = self.head(self.norm(x))
        loss = None if targets is None else F.cross_entropy(logits.flatten(0, 1), targets.flatten())
        return logits, loss

    @torch.no_grad()
    def step(self, idx_t, pos: int, caches):
        """Logits for one new token per sequence. idx_t: (b,), caches: list per layer (None at start)."""
        x = self.emb(idx_t)[:, None]
        if self.pos is not None:
            x = x + self.pos.weight[pos]
        new = []
        for layer, cache in zip(self.layers, caches):
            x, cache = layer.step(x, cache)
            new.append(cache)
        return self.head(self.norm(x))[:, 0], new


def cache_bytes(caches) -> int:
    """Memory held by the generation caches."""
    total = 0
    for cache in caches:
        for t in cache or ():
            total += t.numel() * t.element_size()
    return total
