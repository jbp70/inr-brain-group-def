"""Stationary velocity fields on a coarse grid: group centring and scaling and squaring (design 4.3, 5.4).

Fields are [N, 3, X', Y', Z'] tensors in mm; component a is the displacement along world (and
array) axis a, the convention of `coords`. ``integrate_svf`` computes exp(v) by scaling and
squaring (Arsigny et al. 2006; the sibling's ``models/diffeo.py``): u = v / 2^T, then T times
u <- u + u o (id + u), with trilinear sampling and border clamping on the coarse grid
(``grid_sample(align_corners=True)``, i.e. voxel centres at -1 / +1). The integration always runs
in float32 (float64 is kept) and outside autocast.
"""
import torch
import torch.nn.functional as F

from . import compat
from .coords import norm_to_grid


def _acc_dtype(v):
    return torch.float64 if v.dtype == torch.float64 else torch.float32


def velocity_mean(v):
    """Group mean (1/N) sum_j v_j [1, 3, ...] of v [N, 3, ...], summed in float32 (float64 for
    float64 input)."""
    return v.sum(0, keepdim=True, dtype=_acc_dtype(v)) / int(v.shape[0])


def center_velocities(v):
    """v_i - (1/N) sum_j v_j for v [N, 3, ...] (log-Euclidean centring, sum_i v_i = 0)."""
    return v - velocity_mean(v)


def _triple(spacing):
    if isinstance(spacing, (int, float)):
        return (float(spacing),) * 3
    s = tuple(float(e) for e in spacing)
    if len(s) != 3 or any(e <= 0 for e in s):
        raise ValueError("spacing must be 3 positive values, got {}".format(spacing))
    return s


def _square(u, base, half):
    """One squaring step u <- u + u o (id + u) of a voxel displacement u [N, 3, X, Y, Z].
    ``base``: identity in normalized coordinates [1, X, Y, Z, 3] (x, y, z order); ``half``:
    (m - 1) / 2 per axis (1 for a size-1 axis)."""
    g = norm_to_grid(base + u.permute(0, 2, 3, 4, 1) / half)
    return u + F.grid_sample(u, g, mode="bilinear", padding_mode="border", align_corners=True)


def integrate_svf(v_mm, spacing_mm, steps, checkpoint=False):
    """exp(v) of velocities v_mm [N, 3, X', Y', Z'] (mm) on a grid with ``spacing_mm`` (scalar or
    per axis) by ``steps`` squarings. Returns the displacement [N, 3, X', Y', Z'] in mm (float32,
    float64 for float64 input). ``steps`` 0 returns ``v_mm`` itself (no integration).

    With ``checkpoint`` and grad enabled every squaring is checkpointed (only its input is kept
    and it is recomputed in the backward; exact)."""
    steps = int(steps)
    if steps < 0:
        raise ValueError("steps must be >= 0, got {}".format(steps))
    if v_mm.dim() != 5 or v_mm.shape[1] != 3:
        raise ValueError("velocity must be [N, 3, X, Y, Z], got {}".format(tuple(v_mm.shape)))
    if steps == 0:
        return v_mm
    sp = _triple(spacing_mm)
    with compat.autocast(False, device_type=v_mm.device.type):
        v = v_mm if v_mm.dtype in (torch.float32, torch.float64) else v_mm.float()
        s = torch.tensor(sp, dtype=v.dtype, device=v.device).view(1, 3, 1, 1, 1)
        shape = tuple(v.shape[2:])
        half = torch.tensor([(m - 1) / 2.0 if m > 1 else 1.0 for m in shape], dtype=v.dtype, device=v.device)
        axes = [torch.arange(m, dtype=v.dtype, device=v.device) for m in shape]
        base = (torch.stack(torch.meshgrid(*axes, indexing="ij"), dim=-1) / half - 1.0)[None]
        u = v / s / float(2 ** steps)
        use_ckpt = bool(checkpoint) and torch.is_grad_enabled()
        for _ in range(steps):
            u = compat.checkpoint(_square, u, base, half) if use_ckpt else _square(u, base, half)
        return u * s
