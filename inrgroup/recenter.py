"""Post-hoc group re-centring of the exported dense fields (`python -m inrgroup.predict --recenter K`;
the sibling's option C1, brain-group-rad inference/recenter.py).

Models whose centring is not exact (``svf_coarse`` centres the velocities, not the integrated
maps) leave a non-zero group mean of the forward displacements. One common diffeomorphism psi,
applied to every subject, removes it:

  fwd_i' = T_i o psi        fwd_i'(x) = p(x) + fwd_i(x + p(x)),      p = psi - id
  inv_i' = psi^-1 o T_i^-1  inv_i'(y) = inv_i(y) + q(y + inv_i(y)),  q = psi^-1 - id

so the subject-to-subject maps T_i' o T_j'^-1 = T_i o T_j^-1 do not change (up to one trilinear
resampling of fwd_i and the exp(-w) / exp(+w) discretisation). psi = exp(-w) and psi^-1 = exp(+w)
are integrated together by scaling and squaring (``RECENTER_STEPS`` = 7) on the 1 mm template
grid, so they form an exact inverse pair by construction.

Rounds (K >= 1), all formed from the ORIGINAL fields:

  m_0 = mean_i fwd_i (float64 sum over all N), w_1 = m_0
  round r: psi_r = exp(-w_r); m_r = mean_i (fwd_i o psi_r); w_{r+1} = w_r + m_r

Trilinear sampling with border clamping is linear in the sampled field and every subject is
sampled at the same points x + p_r(x), so mean_i (fwd_i o psi_r) = p_r + m_0(x + p_r) =
`compose_mm`(p_r, m_0) exactly up to float rounding: a round costs one exp pair and one
composition of a single field, with no pass over the subjects.

Fields are [X, Y, Z, 3] float32 displacements in mm on the template grid (the export convention,
xyz +++ mm); composition follows `fields.compose_grid` (the evaluator's compose rule).
"""
from dataclasses import dataclass, field
from typing import List

import torch

from . import fields as FL
from . import svf as SVF
from .coords import Grid

RECENTER_STEPS = 7
METHOD = ("psi = exp(-w), psi^-1 = exp(+w) (scaling and squaring, T = 7, 1 mm template grid); fwd_i' = T_i o psi, "
          "inv_i' = psi^-1 o T_i^-1, formed from the original fields; w_1 = mean_i fwd_i, "
          "w_{r+1} = w_r + mean_i fwd_i^(r), mean_i fwd_i^(r) = compose(p_r, mean_i fwd_i) (linearity)")
NONCONVERGED_MM = 0.1


def _grid(grid):
    return grid if isinstance(grid, Grid) else Grid(tuple(grid))


def _spacing(grid, ref):
    return torch.tensor(grid.spacing, dtype=torch.float32, device=ref.device)


def exp_pair(w_mm, grid, steps=RECENTER_STEPS):
    """(p_mm, q_mm): the displacements of exp(-w) and exp(+w) [X, Y, Z, 3] float32 mm for a
    velocity w_mm [X, Y, Z, 3] mm on ``grid``, integrated in one batch."""
    grid = _grid(grid)
    v = w_mm.float().permute(3, 0, 1, 2)[None]
    out = SVF.integrate_svf(torch.cat([-v, v]), grid.spacing, steps)
    return out[0].permute(1, 2, 3, 0).contiguous(), out[1].permute(1, 2, 3, 0).contiguous()


def compose_mm(a_mm, b_mm, grid):
    """x -> a(x) + b(x + a(x)) in mm [X, Y, Z, 3] float32 (`fields.compose_grid` in voxels)."""
    grid = _grid(grid)
    s = _spacing(grid, a_mm)
    return FL.compose_grid(a_mm.float() / s, b_mm.float() / s) * s


def group_mean(fwd, device):
    """Group mean [X, Y, Z, 3] float64 of fwd [N, X, Y, Z, 3] (e.g. on the host), summed in float64
    on ``device`` one subject at a time."""
    n = int(fwd.shape[0])
    acc = torch.zeros(tuple(fwd.shape[1:]), dtype=torch.float64, device=device)
    for i in range(n):
        acc += fwd[i].to(device=device, dtype=torch.float64)
    return acc / n


def centrality(mean_mm, mask=None):
    """{mean_mm, max_mm} of |mean_mm| [X, Y, Z, 3] over ``mask`` (all voxels if None or empty;
    the evaluator's centrality on its atlas mask) and max_all_mm over all voxels."""
    norm = torch.linalg.vector_norm(mean_mm.double(), dim=-1)
    sel = norm.reshape(-1) if mask is None or not bool(mask.any()) else norm[mask.to(norm.device).bool()]
    return {"mean_mm": float(sel.mean()), "max_mm": float(sel.max()), "max_all_mm": float(norm.max())}


@dataclass
class RecenterPlan:
    """Result of `plan_recentering`: ``p_mm`` / ``q_mm`` the displacements of psi_K / psi_K^-1
    ([X, Y, Z, 3] float32 on the device of m_0), ``means`` the predicted group means
    [m_0, ..., m_K] (CPU float32), ``max_abs_w_mm`` max |w_r| of every round."""
    p_mm: torch.Tensor
    q_mm: torch.Tensor
    means: List[torch.Tensor] = field(default_factory=list)
    max_abs_w_mm: List[float] = field(default_factory=list)


def plan_recentering(m0_mm, grid, rounds, steps=RECENTER_STEPS):
    """K = ``rounds`` >= 1 re-centring rounds for the group mean m0_mm [X, Y, Z, 3] mm (module
    docstring); returns a `RecenterPlan`."""
    k = int(rounds)
    if k < 1:
        raise ValueError("re-centring needs rounds >= 1, got {}".format(rounds))
    grid = _grid(grid)
    with torch.no_grad():
        m0 = m0_mm.float()
        w = m0.clone()
        means = [m0.cpu()]
        max_w = []
        p = q = None
        for r in range(1, k + 1):
            p, q = exp_pair(w, grid, steps)
            m = compose_mm(p, m0, grid)
            means.append(m.cpu())
            max_w.append(float(w.abs().max()))
            if r < k:
                w = w + m
    return RecenterPlan(p, q, means, max_w)


def pair_residual_stats(fwd_mm, inv_mm, grid, mask=None):
    """{residual_mean_mm, residual_max_mm, nonconverged_frac} of |inv(p) + fwd(p + inv(p))| (mm)
    over ``mask`` (all voxels if None; NaN for an empty mask): the formula of
    `fields.invert_fixed_point` / `SVFCoarse.invert`, nonconverged = residual > 0.1 mm."""
    grid = _grid(grid)
    with torch.no_grad():
        s = _spacing(grid, fwd_mm)
        f = fwd_mm.float() / s
        e = inv_mm.float() / s
        p = FL._identity_vox(grid.shape, f)
        res = torch.linalg.vector_norm((e + FL._sample_border(f, p + e)) * s, dim=-1)
        m = torch.ones(grid.shape, dtype=torch.bool, device=f.device) if mask is None else mask.bool().to(f.device)
        r = res[m]
        if not r.numel():
            return {"residual_mean_mm": float("nan"), "residual_max_mm": float("nan"),
                    "nonconverged_frac": float("nan")}
        return {"residual_mean_mm": float(r.mean()), "residual_max_mm": float(r.max()),
                "nonconverged_frac": float((r > NONCONVERGED_MM).float().mean())}
