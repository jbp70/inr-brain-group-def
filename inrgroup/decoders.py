"""Point decoders u_i(x) = MLP(x_n, f_i(x), m(x)) (design 4.2).

Common call: ``decoder(x_n [K, 3], f [N, K, Cf], m [K, Cm]) -> u [N, K, 3]`` (mm), with x_n the
normalized template coordinate, f the sampled subject features and m the sampled group-mean
features; ``cond_dim`` = Cf + Cm. The N x K inputs are processed as one flattened batch. The
output layer is zero-initialized, so u = 0 (T_i = identity) at initialization.

``ckpt_chunk`` (attribute, default None): in training with grad enabled, the flattened batch is
split into chunks of that many rows and each chunk is checkpointed (recomputed in the backward).
"""
import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from . import compat


class FourierFeatures(nn.Module):
    """gamma(x) = [x, sin(pi 2^l x), cos(pi 2^l x)], l = 0 .. n_freqs-1 (NeRF bands per axis).

    The sin and cos blocks are ordered band-major: (l=0: x0, x1, x2), (l=1: x0, x1, x2), ..."""

    def __init__(self, n_freqs=6):
        super().__init__()
        self.n_freqs = int(n_freqs)

    @property
    def out_dim(self):
        return 3 * (1 + 2 * self.n_freqs)

    def forward(self, x):
        if self.n_freqs == 0:
            return x
        freqs = math.pi * 2.0 ** torch.arange(self.n_freqs, dtype=x.dtype, device=x.device)
        xf = (x[..., None, :] * freqs[:, None]).flatten(-2)
        return torch.cat([x, torch.sin(xf), torch.cos(xf)], dim=-1)


class _PointDecoder(nn.Module):
    """Shared flattening, shape checks and point-chunk checkpointing."""

    def __init__(self, cond_dim):
        super().__init__()
        self.cond_dim = int(cond_dim)
        self.ckpt_chunk = None

    def _mlp(self, x, z):  # x [B, 3] normalized coordinates, z [B, cond_dim] -> [B, 3]
        raise NotImplementedError

    def forward(self, x_n, f, m):
        n, k = int(f.shape[0]), int(f.shape[1])
        if x_n.shape != (k, 3) or m.shape[0] != k or f.shape[2] + m.shape[1] != self.cond_dim:
            raise ValueError("bad decoder inputs: x_n {}, f {}, m {} (cond_dim {})".format(
                tuple(x_n.shape), tuple(f.shape), tuple(m.shape), self.cond_dim))
        x = x_n.unsqueeze(0).expand(n, -1, -1).reshape(n * k, 3)
        z = torch.cat([f, m.unsqueeze(0).expand(n, -1, -1)], dim=-1).reshape(n * k, self.cond_dim)
        c = self.ckpt_chunk
        if c and self.training and torch.is_grad_enabled():
            c = int(c)
            u = torch.cat([compat.checkpoint(self._mlp, x[s:s + c], z[s:s + c])
                           for s in range(0, n * k, c)], dim=0)
        else:
            u = self._mlp(x, z)
        return u.reshape(n, k, 3)


class FourierMLP(_PointDecoder):
    """Input concat(gamma(x_n), z), ``layers`` Linear + SiLU layers of width ``hidden`` with one
    input skip (the input is concatenated again before layer layers // 2 + 1, 1-based), output
    Linear(hidden, 3) zero-initialized."""

    def __init__(self, cond_dim, hidden=128, layers=4, n_freqs=6):
        super().__init__(cond_dim)
        if int(layers) < 1:
            raise ValueError("layers must be >= 1, got {}".format(layers))
        self.gamma = FourierFeatures(n_freqs)
        d_in = self.gamma.out_dim + self.cond_dim
        self.skip_at = int(layers) // 2  # 0-based index of the layer that gets the skip
        self.hidden = nn.ModuleList()
        for i in range(int(layers)):
            fan_in = d_in if i == 0 else hidden + (d_in if i == self.skip_at else 0)
            self.hidden.append(nn.Linear(fan_in, hidden))
        self.out = nn.Linear(hidden, 3)
        nn.init.zeros_(self.out.weight)
        nn.init.zeros_(self.out.bias)

    def _mlp(self, x, z):
        inp = torch.cat([self.gamma(x), z], dim=-1)
        h = inp
        for i, lin in enumerate(self.hidden):
            if i == self.skip_at and i > 0:
                h = torch.cat([h, inp], dim=-1)
            h = F.silu(lin(h))
        return self.out(h)


class FiLMSiren(_PointDecoder):
    """SIREN on x_n with FiLM conditioning on z = concat(f, m).

    h_1 = sin(omega0 (W_1 x_n + b_1)); h_{l+1} = sin(omega0 (gamma_l(z) (W_{l+1} h_l + b_{l+1})
    + beta_l(z))) with gamma_l = 1 + dgamma_l and (dgamma, beta) from one zero-initialized
    Linear(cond_dim -> 2 hidden (layers - 1)), so FiLM starts at identity. Sitzmann init (first
    layer U(-1/in, 1/in), others U(-sqrt(6/in)/omega0, +sqrt(6/in)/omega0)); output
    Linear(hidden, 3) zero-initialized."""

    def __init__(self, cond_dim, hidden=128, layers=4, omega0=30.0):
        super().__init__(cond_dim)
        if int(layers) < 2:
            raise ValueError("FiLMSiren needs layers >= 2 (FiLM acts on the hidden layers), got {}".format(layers))
        self.omega0 = float(omega0)
        self.n_hidden = int(hidden)
        self.first = nn.Linear(3, hidden)
        self.hidden = nn.ModuleList([nn.Linear(hidden, hidden) for _ in range(int(layers) - 1)])
        self.film = nn.Linear(self.cond_dim, 2 * hidden * (int(layers) - 1))
        self.out = nn.Linear(hidden, 3)
        with torch.no_grad():
            self.first.weight.uniform_(-1.0 / 3, 1.0 / 3)
            bound = math.sqrt(6.0 / hidden) / self.omega0
            for lin in self.hidden:
                lin.weight.uniform_(-bound, bound)
        for lin in (self.film, self.out):
            nn.init.zeros_(lin.weight)
            nn.init.zeros_(lin.bias)

    def _mlp(self, x, z):
        h = torch.sin(self.omega0 * self.first(x))
        film = self.film(z).reshape(z.shape[0], 2, len(self.hidden), self.n_hidden)
        for l, lin in enumerate(self.hidden):
            h = torch.sin(self.omega0 * ((1.0 + film[:, 0, l]) * lin(h) + film[:, 1, l]))
        return self.out(h)


DECODERS = {"fourier": FourierMLP, "siren": FiLMSiren}


def build_decoder(kind, cond_dim, **kw):
    """'fourier' -> FourierMLP(cond_dim, hidden, layers, n_freqs); 'siren' -> FiLMSiren(cond_dim,
    hidden, layers, omega0)."""
    if kind not in DECODERS:
        raise ValueError("decoder must be one of {}, got {!r}".format(tuple(DECODERS), kind))
    return DECODERS[kind](cond_dim, **kw)
