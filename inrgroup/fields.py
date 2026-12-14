"""Dense-grid fields and metrics in torch (design 5 validation, 8 export).

Rules follow the sibling evaluator (evaluation/fields.py, evaluation/metrics.py):
* warps pull through voxel coordinates q = p + fwd / s; any q outside [0, n - 1] on some axis
  gives 0 (scipy map_coordinates mode='constant'); order 1 = trilinear, order 0 = nearest with
  rounding floor(q + 0.5);
* Jacobian det(I + grad u) of a voxel displacement with np.gradient (central differences
  inside, one-sided at the borders);
* folding % = 100 mean(det <= 0) over a mask; majority vote with ties to the smaller label;
  hard Dice per label with NaN where the label is absent in both maps.
"""
import math

import torch
import torch.nn.functional as F

from .coords import Grid, vox_to_mm


def _grid(grid):
    return grid if isinstance(grid, Grid) else Grid(tuple(grid))


def _spacing(grid, ref):
    return torch.tensor(grid.spacing, dtype=ref.dtype, device=ref.device)


# ------------------------------------------------------------------ dense maps
def grid_points(grid, chunk, device=None, dtype=torch.float32):
    """Iterate (start, x_mm [c, 3]) over the voxel centers of ``grid`` in C order, ``chunk`` at a time."""
    grid = _grid(grid)
    sx, sy, sz = grid.shape
    total = sx * sy * sz
    chunk = int(chunk)
    if chunk < 1:
        raise ValueError("chunk must be >= 1")
    for start in range(0, total, chunk):
        idx = torch.arange(start, min(start + chunk, total), device=device, dtype=torch.long)
        p = torch.stack([idx // (sy * sz), (idx // sz) % sy, idx % sz], dim=-1).to(dtype)
        yield start, vox_to_mm(p, grid)


def dense_maps(model, feats, grid=None, point_chunk=131072, subject_chunk=None, device=None, out_device=None,
               with_parts=False):
    """Centered displacements d_i at every voxel center: [N, X, Y, Z, 3] float32 mm (no grad).

    ``device``: where the decoder runs (default: the model's); ``out_device``: where the result
    is stored (default ``device``). ``subject_chunk``: decoder subject chunks (feature grids stay
    where they are and are moved per chunk). ``with_parts``: return ``(disp, reg_disp)``, the
    dense reg_disp of `DeformationModel.forward_parts` ([N, X, Y, Z, 3] float32 on
    ``out_device``) for models with a coarse field (``has_coarse``; None if the model has no
    residual); other models keep the ``displacements`` path and return reg_disp None (their
    ``invert`` does not read it)."""
    grid = _grid(grid if grid is not None else model.grid)
    if device is None:
        device = next(model.parameters()).device
    device = torch.device(device)
    out_device = torch.device(out_device) if out_device is not None else device
    if subject_chunk is None:
        feats = feats.to(device=device)
    n = feats.n_subjects
    total = grid.shape[0] * grid.shape[1] * grid.shape[2]
    out = torch.empty((n, total, 3), dtype=torch.float32, device=out_device)
    parts = with_parts and bool(getattr(model.deformation, "has_coarse", False))
    reg = None
    with torch.no_grad():
        for start, x in grid_points(grid, point_chunk, device=device):
            stop = start + x.shape[0]
            if parts:
                p = model.deformation.forward_parts(feats, x, subject_chunk)
                d = p.maps - x
                if p.reg_disp is not None:
                    if reg is None:
                        reg = torch.empty((n, total, 3), dtype=torch.float32, device=out_device)
                    reg[:, start:stop] = p.reg_disp.to(device=out_device, dtype=torch.float32)
                del p
            else:
                d = model.deformation.displacements(feats, x, subject_chunk)
            out[:, start:stop] = d.to(device=out_device, dtype=torch.float32)
    out = out.reshape((n,) + grid.shape + (3,))
    if not with_parts:
        return out
    return out, None if reg is None else reg.reshape((n,) + grid.shape + (3,))


# ------------------------------------------------------------------ warps
def _voxel_coords(fwd_mm, grid):
    """q = p + fwd / s, [..., X, Y, Z, 3] float32 voxel coordinates (as evaluation/fields._coords)."""
    shape = grid.shape
    axes = [torch.arange(n, device=fwd_mm.device, dtype=fwd_mm.dtype) for n in shape]
    p = torch.stack(torch.meshgrid(*axes, indexing="ij"), dim=-1)
    return p + fwd_mm / _spacing(grid, fwd_mm)


def _inside(q, grid):
    hi = torch.tensor([n - 1 for n in grid.shape], dtype=q.dtype, device=q.device)
    return ((q >= 0) & (q <= hi)).all(-1)


def _check(vols, fwd_mm, grid):
    if tuple(vols.shape[1:]) != grid.shape or tuple(fwd_mm.shape) != (vols.shape[0],) + grid.shape + (3,):
        raise ValueError("volumes {} / fields {} do not match the grid {}".format(
            tuple(vols.shape), tuple(fwd_mm.shape), grid.shape))


def warp_linear(images, fwd_mm, grid):
    """Pull images [N, X, Y, Z] through fwd_mm [N, X, Y, Z, 3]: out(p) = img(p + fwd(p) / s),
    trilinear, 0 where the point lies outside [0, n - 1] (evaluator warp, order 1). Float32."""
    grid = _grid(grid)
    _check(images, fwd_mm, grid)
    out = torch.empty(images.shape, dtype=torch.float32, device=images.device)
    half = torch.tensor([(n - 1) / 2.0 if n > 1 else 1.0 for n in grid.shape], device=images.device)
    for i in range(images.shape[0]):
        q = _voxel_coords(fwd_mm[i].float(), grid)
        g = (q / half - 1.0).flip(-1)[None]
        v = F.grid_sample(images[i].float()[None, None], g, mode="bilinear", padding_mode="zeros",
                          align_corners=True)[0, 0]
        out[i] = torch.where(_inside(q, grid), v, torch.zeros_like(v))
        del q, g, v
    return out


def warp_nearest(labels, fwd_mm, grid):
    """Nearest-neighbour pull of labels [N, X, Y, Z] (dtype kept): voxel floor(q + 0.5), 0 where
    q lies outside [0, n - 1] (evaluator warp, order 0)."""
    grid = _grid(grid)
    _check(labels, fwd_mm, grid)
    sx, sy, sz = grid.shape
    out = torch.empty_like(labels)
    for i in range(labels.shape[0]):
        q = _voxel_coords(fwd_mm[i].float(), grid)
        inside = _inside(q, grid)
        r = torch.floor(q + 0.5).long()
        r = torch.minimum(torch.maximum(r, torch.zeros_like(r)),
                          torch.tensor([sx - 1, sy - 1, sz - 1], device=r.device))
        flat = (r[..., 0] * sy + r[..., 1]) * sz + r[..., 2]
        v = labels[i].reshape(-1)[flat.reshape(-1)].reshape(grid.shape)
        out[i] = torch.where(inside, v, torch.zeros_like(v))
        del q, inside, r, flat, v
    return out


# ------------------------------------------------------------------ composition / inverse
def _sample_border(f_vox, q):
    """Trilinear samples of a voxel field f_vox [X, Y, Z, 3] at voxel coordinates q [X, Y, Z, 3],
    coordinates clamped to the grid (scipy map_coordinates order 1, mode='nearest')."""
    shape = tuple(f_vox.shape[:3])
    half = torch.tensor([(n - 1) / 2.0 if n > 1 else 1.0 for n in shape], dtype=q.dtype, device=q.device)
    g = (q / half - 1.0).flip(-1)[None]
    v = F.grid_sample(f_vox.permute(3, 0, 1, 2)[None], g, mode="bilinear", padding_mode="border",
                      align_corners=True)[0]
    return v.permute(1, 2, 3, 0)


def _identity_vox(shape, ref):
    axes = [torch.arange(n, device=ref.device, dtype=ref.dtype) for n in shape]
    return torch.stack(torch.meshgrid(*axes, indexing="ij"), dim=-1)


def compose_grid(a_vox, b_vox):
    """Voxel displacement of (p -> p + a(p)) followed by b: u(p) = a(p) + b(p + a(p)), on a's
    grid [X, Y, Z, 3]; b is sampled trilinearly with border clamping (evaluation/fields.py compose)."""
    a = a_vox.float()
    b = b_vox.float()
    return a + _sample_border(b, _identity_vox(tuple(a.shape[:3]), a) + a)


def invert_fixed_point(fwd_mm, grid, iters=50, tol=1e-4, mask=None):
    """Inverse of a forward field by fixed-point iteration (design 8, step 4).

    ``fwd_mm`` [X, Y, Z, 3] mm on ``grid``; with f = fwd / s, e_0 = -f and
    e_{k+1}(p) = -f(p + e_k(p)) (trilinear, border clamping) until max |e_{k+1} - e_k| < ``tol``
    voxels or ``iters`` iterations. Returns (inv_mm [X, Y, Z, 3] float32, stats) with stats
    {iters, max_step (voxels, last iteration), converged, residual_mean_mm, residual_max_mm,
    nonconverged_frac}: the residual |e(p) + f(p + e(p))| in mm (the evaluator's inv_err_inv
    term) over ``mask`` (bool [X, Y, Z], e.g. subject image > 0; all voxels if None), and the
    fraction of those voxels with residual > 0.1 mm."""
    grid = _grid(grid)
    if tuple(fwd_mm.shape) != grid.shape + (3,):
        raise ValueError("field {} does not match the grid {}".format(tuple(fwd_mm.shape), grid.shape))
    s = _spacing(grid, fwd_mm.float())
    f = fwd_mm.float() / s
    p = _identity_vox(grid.shape, f)
    e = -f
    used, step = 0, float("nan")
    with torch.no_grad():
        for k in range(int(iters)):
            e_new = -_sample_border(f, p + e)
            step = float((e_new - e).abs().max())
            e = e_new
            used = k + 1
            if step < tol:
                break
        res = torch.linalg.vector_norm((e + _sample_border(f, p + e)) * s, dim=-1)
        m = torch.ones(grid.shape, dtype=torch.bool, device=f.device) if mask is None else mask.bool()
        r = res[m]
        if r.numel():
            stats = {"residual_mean_mm": float(r.mean()), "residual_max_mm": float(r.max()),
                     "nonconverged_frac": float((r > 0.1).float().mean())}
        else:
            stats = {"residual_mean_mm": float("nan"), "residual_max_mm": float("nan"),
                     "nonconverged_frac": float("nan")}
    stats.update(iters=used, max_step=step, converged=bool(step < tol))
    return e * s, stats


# ------------------------------------------------------------------ Jacobian / folding
def jacobian_det_grid(d_vox):
    """det(I + grad u) of a voxel displacement [..., X, Y, Z, 3] by the np.gradient rule
    (central differences inside, one-sided at the borders) -> [..., X, Y, Z] float32."""
    if d_vox.shape[-1] != 3 or d_vox.dim() < 4:
        raise ValueError("expected [..., X, Y, Z, 3], got {}".format(tuple(d_vox.shape)))
    u = d_vox.float()
    off = u.dim() - 4
    g = [[torch.gradient(u[..., c], dim=off + a)[0] for a in range(3)] for c in range(3)]
    for c in range(3):
        g[c][c] = g[c][c] + 1.0
    return (g[0][0] * (g[1][1] * g[2][2] - g[1][2] * g[2][1])
            - g[0][1] * (g[1][0] * g[2][2] - g[1][2] * g[2][0])
            + g[0][2] * (g[1][0] * g[2][1] - g[1][1] * g[2][0]))


def folding_pct(det, mask):
    """Percent of mask voxels with det J <= 0 (NaN for an empty mask)."""
    m = mask.bool()
    count = int(m.sum())
    if count == 0:
        return float("nan")
    return 100.0 * float((det[m] <= 0).sum()) / count


# ------------------------------------------------------------------ labels
def majority_vote(labels, loo_index=None):
    """Per-voxel majority label of labels [N, X, Y, Z] (all subjects, or all but ``loo_index``);
    ties go to the smaller label (evaluation/metrics.py MajorityVote). Dtype kept."""
    n = labels.shape[0]
    keep = [i for i in range(n) if loo_index is None or i != int(loo_index)]
    if not keep:
        raise ValueError("majority vote of no subject")
    sub = labels[keep]
    values = torch.unique(labels)                    # ascending: ties keep the smaller label
    best_count = torch.full(labels.shape[1:], -1, dtype=torch.int32, device=labels.device)
    best = torch.zeros(labels.shape[1:], dtype=labels.dtype, device=labels.device)
    for v in values.tolist():
        c = (sub == v).sum(0, dtype=torch.int32)
        better = c > best_count
        best = torch.where(better, torch.full_like(best, v), best)
        best_count = torch.where(better, c, best_count)
    return best


def hard_dice_per_label(a, b, labels):
    """Hard Dice [len(labels)] float64 of label maps a, b; NaN where a label is absent in both."""
    if a.shape != b.shape:
        raise ValueError("label maps differ in shape: {} vs {}".format(tuple(a.shape), tuple(b.shape)))
    lab = torch.as_tensor(labels, dtype=torch.long, device=a.device)
    a = a.reshape(-1).long()
    b = b.reshape(-1).long()
    m = int(max(int(a.max()), int(b.max()), int(lab.max()))) + 1
    ca = torch.bincount(a, minlength=m).double()
    cb = torch.bincount(b, minlength=m).double()
    inter = torch.bincount(a[a == b], minlength=m).double()
    tot = ca[lab] + cb[lab]
    dice = 2.0 * inter[lab] / torch.where(tot > 0, tot, torch.ones_like(tot))
    return torch.where(tot > 0, dice, torch.full_like(dice, math.nan))


def nanmean(x):
    """Mean of the finite entries (NaN if none) as a Python float."""
    x = x[torch.isfinite(x)]
    return float(x.mean()) if x.numel() else float("nan")
