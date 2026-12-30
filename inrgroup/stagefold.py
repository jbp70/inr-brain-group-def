"""Fold penalty on the composed maps of the implicit group stage (stage-composed-fold design 2-5).

The evaluator measures folding on the composed maps of a stage model, built from the dense 1 mm fields
that predict writes (before re-centring; `validate.stage_dense_fields`, predict.py):

  fwd_i = compose_forward(s_i, [d_1,i .. d_K,i])     inv_j = compose_mm(inv_c,j, e_j)
  u_ij  = compose_mm(inv_j, fwd_i)                   (the pair map T_i o T_j^-1 on subject j's grid)

(trilinear sampling with border clamping, det J by np.gradient). The stage maps exp(+-w) alone hardly
fold; the extra folds of a stage model appear when they are composed with the coarse maps on the voxel
grid. This term evaluates the composed maps themselves with the dense rule, at voxel-aligned lattices in
the target subjects' spaces:

1. Lattices. For M sampled pairs (i, j) (distinct targets j, own seed stream STAGE_PAIR_STREAM) and every
   training patch g of the step, a k_s^3 lattice of voxel centres of subject j's grid centred at the voxel
   nearest to phi_j(c_g) (c_g the centre of patch g, phi_j the coarse map); for moderate stretch its
   preimage lies in patch g's template block.
2. Coarse inverse z = phi_j^-1(p): pairfold's chain (pass 1 first), equal to the dense inv_c,j at p.
3. Stage inverse y = z + e_j(z): the trilinear interpolant of e_j's voxel-corner values
   (`fields._sample_border`'s rule), each read from patch g's integrated enlarged lattice of
   exp(-w_j) (`stage.enlarged_lattice_maps`; no second decode).
4. Pair map: d = y + fwd_i(y) - p, fwd_i(y) the trilinear interpolant of the dense forward at the voxel
   corners c_b of y; a corner value is chain_points_from(us_i, f, c_b + s_i(c_b)) - c_b with s_i(c_b) read
   from patch g's lattice of exp(+w_i) (the point-exact value of compose_forward(s_i, parts_i) at a voxel
   centre). Map "inverse": d = y - p (the final inverse inv_j(p)).
5. det J by central differences at the interior lattice points (`losses.jacobian_det_patches`,
   np.gradient's interior stencil), the fold form `losses.fold_elementwise`, mean over the interior
   points with image_j > 0 whose 6 stencil neighbours are valid ("counted").

A corner value is used only if its lattice node lies at least ``guard`` nodes inside the enlarged lattice's
boundary (guard = margin: the inner block, where the lattice integration equals the dense one to float
rounding); points with other corners are invalid and never counted. In training mode stage the coarse
model is frozen, so z, the lattice positions, the cell indices, the validity and the mask are constants
(`StageComposedFoldTerm.prepare`, no grad, run in `Trainer._stage_maps` before the stage decode so that
the velocity records are released early); the gradient reaches the stage through the corner values of
exp(+-w), the cell weights of y and the coarse sampling positions c_b + s_i(c_b)
(`StageComposedFoldTerm.__call__`, chunks of pairs, each one activation checkpoint).
"""
from dataclasses import dataclass
from typing import List, Optional

import torch

from . import compat
from . import losses as LS
from . import pairfold as PF
from . import svf as SVF
from .coords import mm_to_vox, sample_features_points, vox_to_mm
from .sampling import _CORNERS
from .stage import chain_points_from

STAGE_PAIR_STREAM = 4    # seed stream of the pair draws (1: flips, 2: compute_losses pairs, 3: pairfold)
KEYS = ("loss_stage_composed_fold", "stage_composed_fold_frac", "stage_composed_neardet_frac",
        "stage_composed_inv_fold_frac", "stage_composed_coverage", "stage_composed_det_points")
MAPS = LS.STAGE_COMPOSED_MAPS
_INTEGRATION_MSG = "--lambda-stage-composed-fold needs the training integration (set_integration was called)"
_B = torch.tensor(_CORNERS, dtype=torch.float64)       # [8, 3], dx slowest (pairfold's corner order)
_B_LONG = torch.tensor(_CORNERS, dtype=torch.long)


def check_integration(dfm):
    """ValueError unless the svf_coarse deformation ``dfm`` uses the training integration."""
    if not dfm._default_integration():
        raise ValueError(_INTEGRATION_MSG)


def pass_record(dfm, feats, u):
    """The `pairfold.PassFields` record of one coarse pass (velocity, its group mean, the integrated u the
    forward used). Call it in the coarse integration's grad mode (the vbar cache hit)."""
    check_integration(dfm)
    return PF.PassFields(feats.velocity, dfm._vbar(feats), u, dfm.factor, tuple(dfm.coarse_spacing), dfm.steps, dfm)


def draw_pairs(seed, step, n, m):
    """(i_idx, j_idx) long CPU tensors [m]: distinct targets j = randperm(n)[:m], sources i != j uniform
    (pairfold's rule) from the CPU generator of seed stream STAGE_PAIR_STREAM; deterministic per (seed, step)."""
    n, m = int(n), int(m)
    if n < 2:
        raise ValueError("the composed stage fold term needs a group of N >= 2, got {}".format(n))
    if m > n:
        raise ValueError("--stage-composed-fold-pairs {} exceeds the group size {}".format(m, n))
    g = torch.Generator().manual_seed(PF._seed_for(seed, step, STAGE_PAIR_STREAM))
    j = torch.randperm(n, generator=g)[:m]
    i = (j + 1 + torch.randint(0, n - 1, (m,), generator=g)) % n
    return i, j


@dataclass
class TemplateBlocks:
    """The template blocks of a step's patches (design 4.2, 4.3), per patch g: ``e0`` [P, 3] long the voxel
    index of the first enlarged lattice node, ``lo`` / ``hi`` [P, 3] long the lowest / highest usable corner
    node (``guard`` nodes inside the lattice boundary), ``centres`` [P, 3] float64 mm the centre of the inner
    patch; ``k2`` the enlarged lattice side, ``margin`` E, ``guard`` G and ``usable`` U = k + 2 (E - G) the
    side of the usable block."""
    e0: torch.Tensor
    lo: torch.Tensor
    hi: torch.Tensor
    centres: torch.Tensor
    k2: int
    margin: int
    guard: int
    usable: int

    def per_point(self, k_s):
        """`PointBlocks` of target lattices of ``k_s``^3 points per patch (patch-major, the order of
        `target_lattices`)."""
        p = int(self.e0.shape[0])
        g_of = torch.arange(p, device=self.e0.device).repeat_interleave(int(k_s) ** 3)
        return PointBlocks(g_of, self.e0[g_of], self.lo[g_of], self.hi[g_of], p)


@dataclass
class PointBlocks:
    """Per target-lattice point l: ``g_of`` [L] long its template patch, ``e0`` / ``lo`` / ``hi`` [L, 3] long
    that patch's `TemplateBlocks` entries; ``patches`` P (enlarged lattice row = subject x P + g)."""
    g_of: torch.Tensor
    e0: torch.Tensor
    lo: torch.Tensor
    hi: torch.Tensor
    patches: int


def template_blocks(x, patch_shape, enl_shape, grid, guard):
    """`TemplateBlocks` of the step's inner lattice points x [P k^3, 3] mm (voxel-aligned, every lattice
    increasing along every axis, `PatchSampler.sample_stage`), ``patch_shape`` (P, k, k, k), ``enl_shape``
    (P, k', k', k'), ``guard`` in [0, E]."""
    p, k = int(patch_shape[0]), int(patch_shape[1])
    k2 = int(enl_shape[1])
    if int(enl_shape[0]) != p or k2 < k or (k2 - k) % 2:
        raise ValueError("enlarged lattices {} do not match the patches {}".format(tuple(enl_shape),
                                                                                   tuple(patch_shape)))
    if int(x.shape[0]) != p * k ** 3:
        raise ValueError("lattice points {} do not match the patches {}".format(tuple(x.shape), tuple(patch_shape)))
    margin = (k2 - k) // 2
    guard = int(guard)
    if not 0 <= guard <= margin:
        raise ValueError("--stage-composed-fold-guard {} exceeds the stage margin {}".format(guard, margin))
    first = x.detach().reshape(p, k ** 3, 3)[:, 0].double()
    o = torch.round(mm_to_vox(first, grid)).long()
    e0 = o - margin
    return TemplateBlocks(e0, e0 + guard, e0 + (k2 - 1 - guard), vox_to_mm(o.double() + (k - 1) / 2.0, grid), k2,
                          margin, guard, k + 2 * (margin - guard))


def target_lattices(a, grid, k_s):
    """(pts [M, P k_s^3, 3] mm in a's dtype, first [M, P, 3] long): one k_s^3 lattice of voxel centres per
    lattice centre a [M, P, 3] mm (design 4.2): first = clamp(round(vox(a) - (k_s - 1) / 2), 0, n - k_s) per
    axis, points first + r, r in {0 .. k_s - 1}^3 in C order (increasing along every axis)."""
    k_s = int(k_s)
    if any(n < k_s for n in grid.shape):
        raise ValueError("--stage-composed-fold-patch-size {} exceeds the grid {}".format(k_s, grid.shape))
    m, p = int(a.shape[0]), int(a.shape[1])
    q = mm_to_vox(a.detach().double(), grid)
    hi = torch.tensor([n - k_s for n in grid.shape], dtype=torch.float64, device=a.device)
    first = torch.minimum(torch.maximum(torch.round(q - (k_s - 1) / 2.0), torch.zeros_like(hi)), hi)
    r = torch.arange(k_s, dtype=torch.float64, device=a.device)
    off = torch.stack(torch.meshgrid(r, r, r, indexing="ij"), dim=-1).reshape(-1, 3)
    pts = vox_to_mm(first[:, :, None, :] + off, grid).reshape(m, p * k_s ** 3, 3).to(a.dtype)
    return pts, first.long()


def interior_mask(images, j_idx, first, k_s):
    """bool [M, P, k_s - 2, k_s - 2, k_s - 2]: image_j > 0 at the interior points of the lattices with first
    voxels ``first`` [M, P, 3] (images [N, 1, X, Y, Z], targets j_idx [M])."""
    k_s = int(k_s)
    r = torch.arange(1, k_s - 1, device=first.device)
    off = torch.stack(torch.meshgrid(r, r, r, indexing="ij"), dim=-1).reshape(-1, 3)
    q = first[:, :, None, :] + off
    mask = images[j_idx.to(images.device)[:, None, None], 0, q[..., 0], q[..., 1], q[..., 2]] > 0
    return mask.reshape(int(first.shape[0]), int(first.shape[1]), k_s - 2, k_s - 2, k_s - 2)


def coarse_inverse_points(pts, j_idx, records, grid, chunk):
    """z = phi_j^-1(p) [M, L, 3] at the target lattices pts [M, L, 3] (no grad): pairfold's inverse chain
    (pass 1 first, z = z + exp(-(v_k,j - vbar_k))(z), each exp integrated at the training integration), in
    target chunks of ``chunk`` (one `svf.integrate_svf` per chunk and pass). Equal to the dense inv_c,j at p."""
    dt = records[-1].u.dtype
    chunk = int(chunk)
    out = []
    with torch.no_grad():
        for s in range(0, int(pts.shape[0]), chunk):
            jj = j_idx[s:s + chunk]
            z = pts[s:s + chunk].to(dt)
            for f in records:                                   # inverse chain, pass 1 first
                w = SVF.integrate_svf(-(f.velocity[jj] - f.vbar), f.spacing, f.steps, checkpoint=True)
                z = z + sample_features_points([w], (f.factor,), z, grid)
            out.append(z)
    return out[0] if len(out) == 1 else torch.cat(out, dim=0)


def _cell(points, grid):
    """(i0 [C, L, 3], t [C, L, 3]): the trilinear cell of points [C, L, 3] mm by pairfold's corner rule (the
    voxel position clamped to [0, n - 1], i0 its floor clamped to [0, n - 2], t = position - i0 with gradient:
    `grid_sample`'s border rule)."""
    q = mm_to_vox(points, grid)
    lo = torch.zeros(3, dtype=q.dtype, device=q.device)
    hi = torch.tensor([n - 1 for n in grid.shape], dtype=q.dtype, device=q.device)
    q_c = torch.clamp(q, min=lo, max=hi)
    i0 = torch.clamp(torch.floor(q_c.detach()), min=lo, max=hi - 1.0)
    return i0, q_c - i0


def _valid(i0, lo, hi):
    """bool [C, L]: every corner node of the cells i0 [C, L, 3] lies in [lo, hi] [L, 3] on every axis."""
    il = i0.long()
    return ((il >= lo) & (il + 1 <= hi)).all(-1)


def _gather(field_enl, rows, i0, e0):
    """Corner values [C, L, 8, 3] (`_CORNERS` order) of the enlarged lattice maps field_enl [B, 3, k', k', k']
    for the cells i0 [C, L, 3] (voxel indices) of points in lattice rows ``rows`` [C, L] whose first nodes are
    the voxels e0 [L, 3]: node = i0 + b - e0, clamped into the lattice (out-of-block corners only occur at
    invalid points)."""
    k2 = int(field_enl.shape[-1])
    node = ((i0.long() - e0)[..., None, :] + _B_LONG.to(e0.device)).clamp(0, k2 - 1)
    r = rows[..., None].expand(node.shape[:-1])
    return field_enl[r, :, node[..., 0], node[..., 1], node[..., 2]]


def interp_lattice(field_enl, rows, points, e0, lo, hi, grid):
    """A stage map at off-grid points (design 4.3): (values [C, L, 3], valid [C, L], i0, t) for points [C, L, 3]
    mm, the trilinear interpolant (`pairfold._cell_weights`) of the voxel-corner values read from the enlarged
    lattice maps field_enl [B, 3, k', k', k'] (rows [C, L], first nodes e0 [L, 3]); valid = every corner node in
    the usable block [lo, hi] [L, 3]. At valid points this is `fields._sample_border` of the dense field."""
    i0, t = _cell(points, grid)
    vals = _gather(field_enl, rows, i0, e0)
    return (PF._cell_weights(t)[..., None] * vals).sum(2), _valid(i0, lo, hi), i0, t


def composed_displacements(pts, z, i_idx, j_idx, s_enl, e_enl, us, factor, blocks, grid, map_name):
    """The chunk maths without checkpointing (design 5): (d, d_inv, valid) for the target lattice points
    pts [C, L, 3] (subject j_idx[c]'s space), their coarse inverses z [C, L, 3], the sources i_idx [C], the
    enlarged lattice maps s_enl / e_enl [N P, 3, k', k', k'], the coarse displacements ``us`` (passes 1..K at
    grid ``factor``), `PointBlocks` ``blocks``: d the composed displacement (map "pair": u_ij = inv_j + fwd_i o
    (id + inv_j); "inverse": inv_j), d_inv = inv_j(p) = y - p, valid [C, L] (every corner value used lies in
    the usable block)."""
    c, l = int(pts.shape[0]), int(pts.shape[1])
    pp = int(blocks.patches)
    rows_e = j_idx[:, None] * pp + blocks.g_of[None]
    e_val, valid, _, _ = interp_lattice(e_enl, rows_e, z, blocks.e0, blocks.lo, blocks.hi, grid)
    y = z + e_val                                           # T_j^-1(p) = exp(-w_j)(phi_j^-1(p))
    d_inv = y - pts
    if map_name == "inverse":
        return d_inv, d_inv, valid
    i0, t = _cell(y, grid)
    valid = valid & _valid(i0, blocks.lo, blocks.hi)
    corners = vox_to_mm(i0[..., None, :] + _B.to(dtype=i0.dtype, device=i0.device), grid).reshape(c, 8 * l, 3)
    corners = corners.detach()
    s_b = _gather(s_enl, i_idx[:, None] * pp + blocks.g_of[None], i0, blocks.e0)       # s_i at the corners of y
    ys = chain_points_from([u.index_select(0, i_idx) for u in us], factor, corners + s_b.reshape(c, 8 * l, 3), grid)
    fwd = (PF._cell_weights(t)[..., None] * (ys - corners).reshape(c, l, 8, 3)).sum(2)
    return y + fwd - pts, d_inv, valid


def stencil_valid(valid, target_shape):
    """bool [C, P, k_s - 2, k_s - 2, k_s - 2]: the 6 central-difference neighbours of every interior lattice
    point are valid (valid [C, P k_s^3], target_shape (P, k_s, k_s, k_s))."""
    v = valid.reshape((int(valid.shape[0]),) + tuple(target_shape))
    return (v[:, :, :-2, 1:-1, 1:-1] & v[:, :, 2:, 1:-1, 1:-1] & v[:, :, 1:-1, :-2, 1:-1]
            & v[:, :, 1:-1, 2:, 1:-1] & v[:, :, 1:-1, 1:-1, :-2] & v[:, :, 1:-1, 1:-1, 2:])


@dataclass
class StageComposedContext:
    """The step's input of the term (`StageComposedFoldTerm.prepare`): ``i_idx`` / ``j_idx`` [M] long (sources
    / targets, on the device), ``pts`` [M, P k_s^3, 3] the target lattices (mm), ``z`` [M, P k_s^3, 3] their
    coarse inverses (no grad), ``mask`` [M, P, k_s - 2, k_s - 2, k_s - 2] image_j > 0 at the interior points,
    ``blocks`` the `PointBlocks`, ``us`` the coarse displacements (passes 1..K), ``factor`` their grid factor;
    ``s_enl`` / ``e_enl`` [N P, 3, k', k', k'] the step's enlarged lattice maps exp(+-w) - id (set by
    `train.Trainer._stage_maps` after the stage decode)."""
    i_idx: torch.Tensor
    j_idx: torch.Tensor
    pts: torch.Tensor
    z: torch.Tensor
    mask: torch.Tensor
    blocks: PointBlocks
    us: List[torch.Tensor]
    factor: int
    s_enl: Optional[torch.Tensor] = None
    e_enl: Optional[torch.Tensor] = None


class StageComposedFoldTerm:
    """The composed stage fold term of a training step (design 4-5). ``grid``: the template `Grid`
    (isotropic); ``loss_cfg``: the `LossConfig` (stage_composed_fold_* fields; the weight is the trainer's);
    ``seed``: the run seed (pair draws, stream STAGE_PAIR_STREAM)."""

    def __init__(self, grid, loss_cfg, seed):
        self.grid = grid
        self.map = loss_cfg.stage_composed_fold_map
        if self.map not in MAPS:
            raise ValueError("stage_composed_fold_map must be one of {}, got {!r}".format(MAPS, self.map))
        self.form = loss_cfg.stage_composed_fold_form
        self.tau = float(loss_cfg.stage_composed_fold_tau)
        self.delta = float(loss_cfg.stage_composed_fold_delta)
        self.pairs = int(loss_cfg.stage_composed_fold_pairs)
        self.k_s = int(loss_cfg.stage_composed_fold_patch_size)
        self.guard = int(loss_cfg.stage_composed_fold_guard)
        self.chunk = int(loss_cfg.stage_composed_fold_chunk)
        self.seed = int(seed)
        if len(set(grid.spacing)) != 1:
            raise ValueError("the composed stage fold term needs an isotropic grid spacing, got {}".format(
                grid.spacing))
        if any(n < self.k_s for n in grid.shape):
            raise ValueError("--stage-composed-fold-patch-size {} exceeds the grid {}".format(self.k_s, grid.shape))
        self.h = float(grid.spacing[0])

    def check_lattices(self, patch_size, margin):
        """ValueError unless the guard and the target lattice fit the stage lattices of ``patch_size`` k and
        ``margin`` E (guard <= E, k_s <= U - 1, U = k + 2 (E - G))."""
        k, e = int(patch_size), int(margin)
        if self.guard > e:
            raise ValueError("--stage-composed-fold-guard {} exceeds --stage-margin {}".format(self.guard, e))
        usable = k + 2 * (e - self.guard)
        if self.k_s > usable - 1:
            raise ValueError("--stage-composed-fold-patch-size {} does not fit the usable template block {}^3 "
                             "(--patch-size {} + 2 x (--stage-margin {} - --stage-composed-fold-guard {}); needs <= "
                             "{})".format(self.k_s, usable, k, e, self.guard, usable - 1))

    def prepare(self, images, step, us, factor, records, x, patch_shape, enl_shape):
        """The no-grad part of a step (design 5): pairs, template blocks, target lattices, the interior mask and
        the coarse inverse z, as a `StageComposedContext` (s_enl / e_enl unset). ``images`` the (flipped)
        group [N, 1, X, Y, Z], ``us`` / ``factor`` the coarse displacements, ``records`` their
        `pairfold.PassFields` (pass 1 first, `pass_record`), x / patch_shape / enl_shape the step's stage
        lattices (`PatchSampler.sample_stage`). ValueError for M > N, N < 2, records of another
        integration, or lattices that do not fit."""
        for f in records:
            check_integration(f.deformation)
        if len(records) != len(us):
            raise ValueError("got {} pass records for {} coarse passes".format(len(records), len(us)))
        self.check_lattices(patch_shape[1], (int(enl_shape[1]) - int(patch_shape[1])) // 2)
        dev = images.device
        n = int(images.shape[0])
        i_idx, j_idx = draw_pairs(self.seed, step, n, self.pairs)
        i_idx, j_idx = i_idx.to(dev), j_idx.to(dev)
        blocks = template_blocks(x, patch_shape, enl_shape, self.grid, self.guard)
        dt = us[-1].dtype
        with torch.no_grad():
            c = blocks.centres.to(device=dev, dtype=dt)
            a = chain_points_from(us, factor, c[None].expand(n, -1, -1), self.grid).index_select(0, j_idx)
            pts, first = target_lattices(a, self.grid, self.k_s)
            mask = interior_mask(images, j_idx, first, self.k_s)
            z = coarse_inverse_points(pts, j_idx, records, self.grid, self.chunk)
        return StageComposedContext(i_idx, j_idx, pts, z, mask, blocks.per_point(self.k_s), list(us), int(factor))

    def __call__(self, ctx):
        """dict of 0-dim tensors (`KEYS`, in that order) on the device: the unweighted masked mean penalty
        (with gradient into s_enl / e_enl), the shares of counted det points with det <= 0, det <= tau and
        (pair map) det J(inv_j) <= 0, the coverage (counted / interior points with image_j > 0) and the number
        of counted det points."""
        if ctx.s_enl is None or ctx.e_enl is None:
            raise ValueError("StageComposedContext without the enlarged lattice maps s_enl / e_enl")
        dt = ctx.s_enl.dtype
        dev = ctx.pts.device
        k_s = self.k_s
        tshape = (int(ctx.blocks.patches), k_s, k_s, k_s)
        grid, h, form, tau, delta, map_name = self.grid, self.h, self.form, self.tau, self.delta, self.map
        blocks, factor = ctx.blocks, ctx.factor
        pair = map_name == "pair"

        def _composed_chunk(pts, z, mask, ii, jj, s_enl, e_enl, *us):
            d, d_inv, valid = composed_displacements(pts, z, ii, jj, s_enl, e_enl, list(us), factor, blocks, grid,
                                                     map_name)
            det = LS.jacobian_det_patches(d, tshape, h)
            counted = stencil_valid(valid, tshape) & mask
            pen_sum = (LS.fold_elementwise(det, form, tau, delta) * counted.to(det.dtype)).sum()
            with torch.no_grad():
                dd = det.detach()
                n_fold = ((dd <= 0) & counted).sum()
                n_near = ((dd <= tau) & counted).sum()
                if pair:
                    n_inv = ((LS.jacobian_det_patches(d_inv.detach(), tshape, h) <= 0) & counted).sum()
                else:
                    n_inv = n_fold.clone()
                n_cnt = counted.sum()
            return pen_sum, n_fold, n_near, n_inv, n_cnt

        use_ckpt = torch.is_grad_enabled()
        m_pairs = int(ctx.pts.shape[0])
        acc = None
        for s in range(0, m_pairs, self.chunk):
            e = min(s + self.chunk, m_pairs)
            args = (ctx.pts[s:e], ctx.z[s:e], ctx.mask[s:e], ctx.i_idx[s:e], ctx.j_idx[s:e], ctx.s_enl,
                    ctx.e_enl) + tuple(ctx.us)
            out = compat.checkpoint(_composed_chunk, *args) if use_ckpt else _composed_chunk(*args)
            acc = list(out) if acc is None else [a + b for a, b in zip(acc, out)]
        pen_sum, n_fold, n_near, n_inv, count = acc
        n_mask = ctx.mask.sum()
        denom = count.clamp(min=1).to(dt)
        zero = torch.zeros((), dtype=dt, device=dev)

        def frac(v):
            return torch.where(count > 0, v.to(dt) / denom, zero)

        out = {"loss_stage_composed_fold": pen_sum / denom}
        with torch.no_grad():
            out["stage_composed_fold_frac"] = frac(n_fold)
            out["stage_composed_neardet_frac"] = frac(n_near)
            out["stage_composed_inv_fold_frac"] = frac(n_inv)
            out["stage_composed_coverage"] = torch.where(n_mask > 0, count.to(dt) / n_mask.clamp(min=1).to(dt), zero)
            out["stage_composed_det_points"] = count.to(dt)
        return out
