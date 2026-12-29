"""Training penalty on the folding of subject-space pair maps (pair-fold design 2-4).

The evaluator (and `validate.subject_pair_metrics`) measures, for an ordered pair i != j, the pair
map j -> i on subject j's voxel grid,

  u_ij = compose(inv_j, fwd_i):  u_ij(p) = inv_j(p) + fwd_i(p + inv_j(p))      (trilinear, border clamping)

and counts det(I + grad u_ij) <= 0 over image_j > 0 (np.gradient rule). This module evaluates the
same map at voxel-aligned lattice points p of sampled pairs, differentiably, for svf_coarse models
without a residual (single pass, or a recursive cascade of K passes):

* Inverse chain (pass 1 first): z_0 = p, z_k = z_{k-1} + w_k,j(z_{k-1}) with
  w_k,j = exp(-(v_k,j - vbar_k)) integrated on the coarse grid at the training integration
  (`svf.integrate_svf`, the operation of `SVFCoarse.invert`); equal to the dense inv_j at p.
* Forward part (pass K first), dense-equivalent corner rule (design 3.3): the 8 voxel-centre
  neighbours c_b of z carry the point-exact chain F(c_b) = T_i(c_b) - c_b (= the dense fwd_i
  there), interpolated trilinearly with the cell weights t of z (gradient into z through t);
  this is the evaluator's trilinear sampling of the dense fwd_i, for every K.
* det J by central differences on the lattice interior (`losses.jacobian_det_patches`, lattice
  spacing = grid spacing, so the stencil is np.gradient's), penalised with the fold form
  (`losses.fold_elementwise`, hinge or barrier) over the mask image_j > 0.

Pairs come from their own CPU generator (seed stream `PAIR_STREAM`), lattices from their own
`PatchSampler` (align "voxel"), so the existing RNG streams are untouched. Per-pass inputs are
`PassFields` records: the forward's own velocity, group mean and integrated u (never a second
integration). The term runs in chunks of pairs, each one activation checkpoint (`_chunk`).
"""
from dataclasses import dataclass
from typing import Any, Tuple

import numpy as np
import torch

from . import compat
from . import losses as LS
from . import svf as SVF
from .coords import Grid, mm_to_vox, sample_features_points, vox_to_mm
from .sampling import _CORNERS, PatchSampler
from .stage import unsupported_message

PAIR_STREAM = 3          # seed stream of the pair draws (1: flips, 2: compute_losses pair subset)
KEYS = ("loss_pair_fold", "pair_fold_frac", "pair_neardet_frac", "pair_inv_fold_frac", "pair_logdet_std",
        "pair_det_points")
_INTEGRATION_MSG = "--lambda-pair-fold needs the training integration (set_integration was called)"


def _seed_for(seed, step, stream):
    """Copy of `train._seed_for` (train imports this module; a test pins the two equal)."""
    return int(np.random.SeedSequence([int(seed), int(step), int(stream)]).generate_state(1, dtype=np.uint64)[0]) >> 1


@dataclass
class PassFields:
    """Per-pass fields of one training step (design 4.3): ``velocity`` [N, 3, X', Y', Z'] the
    uncentred velocities, ``vbar`` [1, 3, X', Y', Z'] their group mean (the tensor the forward
    used), ``u`` [N, 3, X', Y', Z'] the integrated, centred forward displacement (mm), ``factor`` the
    velocity grid factor, ``spacing`` the coarse spacing (mm), ``steps`` the squaring steps and
    ``deformation`` the live `SVFCoarse` (its `_default_integration` is checked before use)."""
    velocity: torch.Tensor
    vbar: torch.Tensor
    u: torch.Tensor
    factor: int
    spacing: Tuple[float, float, float]
    steps: int
    deformation: Any


def _check_integration(dfm):
    if not dfm._default_integration():
        raise ValueError(_INTEGRATION_MSG)


def single_pass_fields(dfm, feats, parts):
    """The `PassFields` record of a single-pass svf_coarse step: u = ``parts.coarse_disp`` (the
    tensor `forward_parts` integrated; `dfm.coarse` is not called again, design 4.3)."""
    _check_integration(dfm)
    return PassFields(feats.velocity, dfm._vbar(feats), parts.coarse_disp, dfm.factor, tuple(dfm.coarse_spacing),
                      dfm.steps, dfm)


def check_supported(cfg, cascade_mode, loss_cfg=None, group_size=None):
    """Raise ValueError unless the term supports the model ``cfg`` (a ModelConfig) with
    ``cascade_mode`` (design 8.1); with ``loss_cfg`` the pair lattice must fit the grid, with
    ``group_size`` the number of pairs must not exceed it. Implicit-stage models are rejected first
    (implicit-group-stage design 8.4: the term would see the coarse maps only)."""
    msg = unsupported_message(cfg, "--lambda-pair-fold")
    if msg is not None:
        raise ValueError(msg)
    if cfg.deformation != "svf_coarse":
        raise ValueError("--lambda-pair-fold needs --deformation svf_coarse (exact inverse exp(-v)), got {}".format(
            cfg.deformation))
    if cfg.svf_residual:
        raise ValueError("--lambda-pair-fold needs svf_coarse without a residual: the residual's inverse is a "
                         "fixed-point iteration, not differentiable at training cost")
    if int(cfg.svf_steps) < 1:
        raise ValueError("--lambda-pair-fold needs --svf-steps >= 1 (exp(-v) is the inverse), got {}".format(
            cfg.svf_steps))
    if int(cfg.svf_factor) < 2:
        raise ValueError("--lambda-pair-fold needs --svf-factor >= 2, got {}".format(cfg.svf_factor))
    if cascade_mode == "frozen":
        raise ValueError("--lambda-pair-fold does not support --cascade frozen (only none or recursive)")
    if cascade_mode not in ("none", "recursive"):
        raise ValueError("--lambda-pair-fold needs --cascade none or recursive, got {!r}".format(cascade_mode))
    grid = Grid(cfg.grid_shape, cfg.spacing)
    if len(set(grid.spacing)) != 1:
        raise ValueError("--lambda-pair-fold needs an isotropic grid spacing, got {}".format(grid.spacing))
    if any(n < 2 for n in grid.shape):
        raise ValueError("--lambda-pair-fold needs every grid axis >= 2, got {}".format(grid.shape))
    if loss_cfg is not None:
        k = int(loss_cfg.pair_fold_patch_size)
        radius = (k - 1) / 2.0 * grid.spacing[0]
        if any(h < radius for h in grid.half_extent_mm()):
            raise ValueError("--pair-fold-patch-size {} does not fit the grid {}".format(k, grid.shape))
        if group_size is not None and int(loss_cfg.pair_fold_pairs) > int(group_size):
            raise ValueError("--pair-fold-pairs {} exceeds --group-size {}".format(loss_cfg.pair_fold_pairs,
                                                                                  group_size))


class PairFoldSampler:
    """Pairs and voxel-aligned lattices of the term (design 4.2), deterministic per (seed, step).

    ``pairs`` M pairs per step, ``patches`` P' patches of ``patch_size`` k^3 points per pair
    (lattice spacing = grid spacing); centres from ``fg_mask`` / ``fg_fraction`` as `PatchSampler`."""

    def __init__(self, grid, pairs, patches, patch_size, seed, fg_mask=None, fg_fraction=0.9):
        self.grid = grid
        self.n_pairs = int(pairs)
        self.patches = int(patches)
        self.patch_size = int(patch_size)
        self.seed = int(seed)
        self.points = PatchSampler(grid, self.n_pairs * self.patches, self.patch_size, float(grid.spacing[0]),
                                   fg_mask, fg_fraction, seed=_seed_for(seed, 0, PAIR_STREAM), align="voxel")

    def pairs(self, step, n):
        """(i_idx, j_idx) long CPU tensors [M]: distinct targets j, sources i != j uniform."""
        n, m = int(n), self.n_pairs
        if n < 2:
            raise ValueError("the pair fold term needs a group of N >= 2, got {}".format(n))
        if m > n:
            raise ValueError("--pair-fold-pairs {} exceeds the group size {}".format(m, n))
        g = torch.Generator().manual_seed(_seed_for(self.seed, step, PAIR_STREAM))
        j = torch.randperm(n, generator=g)[:m]
        i = (j + 1 + torch.randint(0, n - 1, (m,), generator=g)) % n
        return i, j

    def lattices(self, step, flips, device, dtype):
        """(pts [M, P' k^3, 3] in ``dtype`` on ``device``, patch_shape (P', k, k, k)) of a step."""
        x, _ = self.points.sample(step, flips, device)
        k = self.patch_size
        return x.reshape(self.n_pairs, self.patches * k ** 3, 3).to(dtype), (self.patches, k, k, k)


_B = torch.tensor(_CORNERS, dtype=torch.float64)          # [8, 3], dx slowest


def _corners(z, grid):
    """(corners [C, 8 L, 3] mm, t [C, L, 3]) for points z [C, L, 3] mm (design 3.3): the 8
    voxel-centre neighbours of the clamped voxel position and its cell weights' coordinates."""
    q = mm_to_vox(z, grid)
    lo = torch.zeros(3, dtype=q.dtype, device=q.device)
    hi = torch.tensor([n - 1 for n in grid.shape], dtype=q.dtype, device=q.device)
    q_c = torch.clamp(q, min=lo, max=hi)
    i0 = torch.clamp(torch.floor(q_c.detach()), min=lo, max=hi - 1.0)
    t = q_c - i0
    b = _B.to(dtype=q.dtype, device=q.device)
    c, l = int(z.shape[0]), int(z.shape[1])
    corners = vox_to_mm(i0[..., None, :] + b, grid).reshape(c, 8 * l, 3).detach()
    return corners, t


def _cell_weights(t):
    """[C, L, 8] trilinear weights w_b(t) = prod_a (t_a if b_a else 1 - t_a), `_CORNERS` order."""
    ws = []
    for b in _CORNERS:
        w = None
        for a in range(3):
            wa = t[..., a] if b[a] else 1.0 - t[..., a]
            w = wa if w is None else w * wa
        ws.append(w)
    return torch.stack(ws, dim=-1)


def pair_displacements(pts, i_idx, j_idx, fields, grid):
    """(d [C, L, 3], z [C, L, 3]): pair displacements u_ij at the points pts [C, L, 3] (subject
    j's space) and the inverse-chain points z = T_j^-1(p), for the pairs (i_idx[c], j_idx[c]) and
    the per-pass records ``fields`` (pass 1 first). The chunk maths without checkpointing."""
    dt = fields[-1].u.dtype
    pts = pts.to(dt)
    z = pts
    for f in fields:                                        # inverse chain, pass 1 first
        w = SVF.integrate_svf(-(f.velocity[j_idx] - f.vbar), f.spacing, f.steps, checkpoint=True)
        z = z + sample_features_points([w], (f.factor,), z, grid)
    corners, t = _corners(z, grid)
    y = corners
    for f in reversed(fields):                              # forward chain at the corners, pass K first
        y = y + sample_features_points([f.u[i_idx]], (f.factor,), y, grid)
    c, l = int(pts.shape[0]), int(pts.shape[1])
    corner_disp = (y - corners).reshape(c, l, 8, 3)
    fwd = (_cell_weights(t)[..., None] * corner_disp).sum(2)
    return z + fwd - pts, z


class PairFoldTerm:
    """The pair-map fold term of a training step (design 4.4-4.7). ``loss_cfg``: the
    `LossConfig` (pair_fold_* fields; the weight itself is the trainer's); ``seed``: the run seed;
    ``fg_mask`` / ``fg_fraction``: the lattice centre distribution (template foreground)."""

    def __init__(self, grid, loss_cfg, seed, fg_mask=None, fg_fraction=0.9):
        self.grid = grid
        self.form = loss_cfg.pair_fold_form
        self.tau = float(loss_cfg.pair_fold_tau)
        self.delta = float(loss_cfg.pair_fold_delta)
        self.chunk = int(loss_cfg.pair_fold_chunk)
        self.h = float(grid.spacing[0])
        self.sampler = PairFoldSampler(grid, loss_cfg.pair_fold_pairs, loss_cfg.pair_fold_patches,
                                       loss_cfg.pair_fold_patch_size, seed, fg_mask, fg_fraction)

    def __call__(self, images, step, flips, pass_fields):
        """dict of 0-dim tensors on images.device (`KEYS`) for the (flipped) group images
        [N, 1, X, Y, Z], the step, its flips and the per-pass records (pass 1 first); only
        ``loss_pair_fold`` carries a gradient."""
        for f in pass_fields:
            _check_integration(f.deformation)
        dev = images.device
        dt = pass_fields[-1].u.dtype
        i_all, j_all = self.sampler.pairs(step, int(images.shape[0]))
        i_all, j_all = i_all.to(dev), j_all.to(dev)
        pts_all, patch_shape = self.sampler.lattices(step, flips, dev, dt)
        m_pairs = int(pts_all.shape[0])
        with torch.no_grad():
            inner = pts_all.reshape((m_pairs,) + tuple(patch_shape) + (3,))[:, :, 1:-1, 1:-1, 1:-1]
            q = torch.round(mm_to_vox(inner, self.grid)).long()
            m_all = images[j_all[:, None, None, None, None], 0, q[..., 0], q[..., 1], q[..., 2]] > 0
        meta = [(f.factor, f.spacing, f.steps, f.deformation) for f in pass_fields]
        flat = []
        for f in pass_fields:
            flat += [f.velocity, f.vbar, f.u]
        grid, h, form, tau, delta = self.grid, self.h, self.form, self.tau, self.delta
        n_pass = len(pass_fields)

        def _chunk(pts, m, ii, jj, *tensors):
            recs = [PassFields(tensors[3 * p], tensors[3 * p + 1], tensors[3 * p + 2], *meta[p])
                    for p in range(n_pass)]
            d, z = pair_displacements(pts, ii, jj, recs, grid)
            det = LS.jacobian_det_patches(d, patch_shape, h)
            pen = LS.fold_elementwise(det, form, tau, delta)
            pen_sum = (pen * m.to(det.dtype)).sum()
            with torch.no_grad():
                dd = det.detach()
                n_fold = ((dd <= 0) & m).sum()
                n_near = ((dd <= tau) & m).sum()
                det_inv = LS.jacobian_det_patches((z - pts.to(z.dtype)).detach(), patch_shape, h)
                n_inv = ((det_inv <= 0) & m).sum()
                pos = m & (dd > 0)
                ld = torch.log(torch.where(pos, dd, torch.ones_like(dd))).double() * pos.double()
                n_pos = pos.sum()
                s1 = ld.sum()
                s2 = (ld * ld).sum()
            return pen_sum, n_fold, n_near, n_inv, n_pos, s1, s2

        use_ckpt = torch.is_grad_enabled()
        acc = None
        for s in range(0, m_pairs, self.chunk):
            e = min(s + self.chunk, m_pairs)
            args = (pts_all[s:e], m_all[s:e], i_all[s:e], j_all[s:e]) + tuple(flat)
            out = compat.checkpoint(_chunk, *args) if use_ckpt else _chunk(*args)
            acc = list(out) if acc is None else [a + b for a, b in zip(acc, out)]
        pen_sum, n_fold, n_near, n_inv, n_pos, s1, s2 = acc
        count = m_all.sum()
        denom = count.clamp(min=1).to(dt)
        zero = torch.zeros((), dtype=dt, device=dev)

        def frac(n):
            return torch.where(count > 0, n.to(dt) / denom, zero)

        with torch.no_grad():
            npos = n_pos.double()
            mean = s1 / npos.clamp(min=1.0)
            var = (s2 / npos.clamp(min=1.0) - mean * mean).clamp(min=0.0)
            std = torch.where(n_pos >= 2, torch.sqrt(var), torch.zeros_like(var)).to(dt)
            stats = {"pair_fold_frac": frac(n_fold), "pair_neardet_frac": frac(n_near),
                     "pair_inv_fold_frac": frac(n_inv), "pair_logdet_std": std,
                     "pair_det_points": count.to(dt)}
        out = {"loss_pair_fold": pen_sum / denom}
        out.update(stats)
        return out
