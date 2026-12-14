"""Grid geometry and point sampling of volumes and feature grids (design 2, 4.6).

Conventions:
* Centered mm coordinates: voxel index p maps to x = (p - c) * s, c = (n - 1) / 2 per axis,
  s = spacing. Component a of a point is world (and array) axis a.
* Normalized coordinates: x_n = x / ((n - 1) / 2 * s) in [-1, 1] per axis. ``grid_sample``
  wants the components in (W, H, D) = (z, y, x) order, so `norm_to_grid` reverses the last
  dimension; sampling always uses ``align_corners=True`` (-1 / +1 = the first / last voxel
  center).
"""
from dataclasses import dataclass
from typing import Tuple

import torch
import torch.nn.functional as F


def _triple(v, cast):
    if isinstance(v, (int, float)):
        return (cast(v),) * 3
    v = tuple(cast(e) for e in v)
    if len(v) != 3:
        raise ValueError("expected 3 values, got {}".format(v))
    return v


@dataclass(frozen=True)
class Grid:
    """A 3D voxel grid: ``shape`` (X, Y, Z) and ``spacing`` (mm, scalar or per axis)."""
    shape: Tuple[int, int, int]
    spacing: Tuple[float, float, float] = (1.0, 1.0, 1.0)

    def __post_init__(self):
        object.__setattr__(self, "shape", _triple(self.shape, int))
        object.__setattr__(self, "spacing", _triple(self.spacing, float))
        if any(n < 1 for n in self.shape) or any(s <= 0 for s in self.spacing):
            raise ValueError("invalid grid shape {} / spacing {}".format(self.shape, self.spacing))

    def center(self):
        """Voxel index of the origin per axis, (n - 1) / 2."""
        return tuple((n - 1) / 2.0 for n in self.shape)

    def half_extent_mm(self):
        """Distance (mm) from the origin to the first / last voxel center, (n - 1) / 2 * s."""
        return tuple((n - 1) / 2.0 * s for n, s in zip(self.shape, self.spacing))


def _vec(values, ref):
    return torch.tensor(values, dtype=ref.dtype, device=ref.device)


def vox_to_mm(p, grid):
    """Voxel indices [..., 3] -> centered mm [..., 3]."""
    return (p - _vec(grid.center(), p)) * _vec(grid.spacing, p)


def mm_to_vox(x, grid):
    """Centered mm [..., 3] -> voxel indices [..., 3] (fractional)."""
    return x / _vec(grid.spacing, x) + _vec(grid.center(), x)


def _norm_scale(grid):
    # A 1-voxel axis has a zero half extent; any finite scale works there because
    # grid_sample(align_corners=True) maps every coordinate of a size-1 axis to voxel 0.
    return tuple(h if h > 0 else 1.0 for h in grid.half_extent_mm())


def mm_to_norm(x, grid):
    """Centered mm [..., 3] -> normalized [-1, 1] coordinates [..., 3] (same component order)."""
    return x / _vec(_norm_scale(grid), x)


def norm_to_grid(xn):
    """Normalized (x, y, z) components -> grid_sample order (z, y, x)."""
    return xn.flip(-1)


def voxel_center_points(grid, device=None, dtype=torch.float32):
    """All voxel centers in centered mm, [X * Y * Z, 3], C order (x slowest)."""
    axes = [torch.arange(n, device=device, dtype=dtype) for n in grid.shape]
    p = torch.stack(torch.meshgrid(*axes, indexing="ij"), dim=-1).reshape(-1, 3)
    return vox_to_mm(p, grid)


def sample_volume(vol, pts, grid, padding_mode="zeros"):
    """Trilinear samples of ``vol`` [N, C, X, Y, Z] at ``pts`` [N, K, 3] (or [K, 3], shared) mm.

    Returns [N, K, C]. ``grid`` describes vol's voxel grid (its shape must equal vol's
    spatial shape). Zero padding by default (the evaluator's warp rule)."""
    if tuple(vol.shape[2:]) != grid.shape:
        raise ValueError("volume shape {} does not match the grid {}".format(tuple(vol.shape[2:]), grid.shape))
    n = vol.shape[0]
    if pts.dim() == 2:
        pts = pts.unsqueeze(0).expand(n, -1, -1)
    k = pts.shape[1]
    g = norm_to_grid(mm_to_norm(pts, grid)).to(vol.dtype).reshape(n, k, 1, 1, 3)
    out = F.grid_sample(vol, g, mode="bilinear", padding_mode=padding_mode, align_corners=True)
    return out.reshape(n, vol.shape[1], k).transpose(1, 2)


def coarse_shape(shape, factor):
    """Shape of a feature grid with ``factor`` (stride-2 convs, kernel 3, padding 1): ceil(n / f)."""
    return tuple(-(-int(n) // int(factor)) for n in shape)


def sample_features(grids, factors, x, grid):
    """Sample feature grids at template points shared by all subjects.

    ``grids``: list of [B, C_l, ...] tensors (B = N subject grids or 1 for group means),
    ``factors``: their downsampling factors relative to ``grid`` (e.g. (2, 4, 8)),
    ``x``: [K, 3] centered mm on ``grid``. Returns the concatenation [B, K, sum_l C_l].

    Alignment (design 4.6): a stride-2 conv with kernel 3 and padding 1 centers coarse voxel q
    on fine voxel 2q, so a grid with factor f (shape ceil(n / f)) has voxel q at fine index
    f q. A point x therefore maps to the coarse index q = (x / s + (n - 1) / 2) / f, normalized
    with the coarse grid's own shape m (q / ((m - 1) / 2) - 1, align_corners=True). Points
    beyond the last coarse voxel (fine index > f (m - 1)) read the border value. Training and
    inference use this one rule."""
    if len(grids) != len(factors):
        raise ValueError("got {} grids but {} factors".format(len(grids), len(factors)))
    k = x.shape[0]
    p = mm_to_vox(x, grid)
    out = []
    for g, f in zip(grids, factors):
        m = tuple(g.shape[2:])
        if m != coarse_shape(grid.shape, f):
            raise ValueError("feature grid shape {} != ceil({} / {})".format(m, grid.shape, f))
        # A size-1 axis reads voxel 0 for any coordinate (align_corners=True), so its scale is 1.
        half = _vec(tuple((mi - 1) / 2.0 if mi > 1 else 1.0 for mi in m), p)
        qn = (p / float(f)) / half - 1.0
        b = g.shape[0]
        gg = norm_to_grid(qn).to(g.dtype).reshape(1, k, 1, 1, 3).expand(b, -1, -1, -1, -1)
        s = F.grid_sample(g, gg, mode="bilinear", padding_mode="border", align_corners=True)
        out.append(s.reshape(b, g.shape[1], k).transpose(1, 2))
    return torch.cat(out, dim=-1)


def sample_features_points(grids, factors, pts, grid):
    """Sample feature grids at per-subject points: grid b of every scale is read at ``pts[b]``.

    ``grids``: list of [N, C_l, ...] tensors, ``factors`` their downsampling factors relative to
    ``grid``, ``pts``: [N, K, 3] centered mm on ``grid``. Returns [N, K, sum_l C_l]. Same
    alignment rule and border padding as `sample_features` (coarse voxel q at fine index f q)."""
    if len(grids) != len(factors):
        raise ValueError("got {} grids but {} factors".format(len(grids), len(factors)))
    if pts.dim() != 3 or pts.shape[-1] != 3:
        raise ValueError("pts must be [N, K, 3], got {}".format(tuple(pts.shape)))
    n, k = int(pts.shape[0]), int(pts.shape[1])
    p = mm_to_vox(pts, grid)
    out = []
    for g, f in zip(grids, factors):
        m = tuple(g.shape[2:])
        if m != coarse_shape(grid.shape, f):
            raise ValueError("feature grid shape {} != ceil({} / {})".format(m, grid.shape, f))
        if int(g.shape[0]) != n:
            raise ValueError("feature grids have {} subjects but pts {}".format(int(g.shape[0]), n))
        half = _vec(tuple((mi - 1) / 2.0 if mi > 1 else 1.0 for mi in m), p)
        qn = (p / float(f)) / half - 1.0
        gg = norm_to_grid(qn).to(g.dtype).reshape(n, k, 1, 1, 3)
        s = F.grid_sample(g, gg, mode="bilinear", padding_mode="border", align_corners=True)
        out.append(s.reshape(n, g.shape[1], k).transpose(1, 2))
    return torch.cat(out, dim=-1)
