"""Losses and regularisers at sampled template-space points (design 6).

Inputs (one group of N subjects, K = P k^3 points shared by all subjects, ordered [P, k, k, k]):
w [N, K] sampled intensities, s [N, K, C] sampled one-hot labels, d [N, K, 3] centered
displacements in mm, patch_shape (P, k, k, k), h = lattice spacing (mm).

* Soft Dice per subject (or pair) and class: (2 sum a b + eps) / (sum a + sum b + eps) over the
  points, background excluded, then the mean over the present classes (sum a + sum b > 1e-3);
  no present class gives 1 (the sibling's `soft_dice` rule with sums over points).
  Template: leave-one-out P_-i = (sum_j s_j - s_i) / (N - 1), gradients through the template.
  Pairs: unordered i < j (all, or a random subset), intersections from one einsum.
* Patch LNCC (squared): box means over a w^3 window (avg_pool3d, stride 1, no padding) of
  [a, b, a^2, b^2, ab] on each patch; cc = cov^2 / (var_a var_b + eps). ROI per window: the
  window sum of the foreground probability > 1e-3 (no gradient); masked mean per subject/pair.
  Template: a = w_i, b = LOO template, ROI from the inclusive template foreground. Pairs: the
  Dice pairs, ROI from max(fg_i, fg_j).
* Smoothness: (1/3) sum_a mean(((d[p + e_a] - d[p]) / h)^2) over points and components.
* Jacobian: J = I + grad d by central differences on the (k - 2)^3 interior lattice points;
  folding penalty (``fold_form``): "hinge" (default) mean(relu(tau - det J)), or "barrier"
  (design 5.3) the mean of the margin log-barrier B(z) = 0 for z >= tau, log(tau / z) for
  delta <= z < tau, log(tau / delta) + (delta - z) / delta below delta (linear, C^1 at delta);
  fold_frac = mean(det J <= 0), neardet_frac = mean(det J <= tau) (no gradient).
* Parts-aware regularisers (design 5.4): with ``reg`` (a `deformation.DeformationParts`) the
  lattice smoothness and the fold penalty act on ``reg.reg_disp`` (the svf_coarse residual r;
  skipped when it is None), ``fold_frac`` stays on the full d. ``loss_smooth_coarse`` is
  `smoothness_grid` of the coarse displacement grid ``reg.coarse_disp`` (forward differences
  divided by the coarse spacing); ``smooth_coarse_fg`` the same over the foreground coarse mask
  (no gradient). ``reg=None`` is the original code path.
* Pair-map fold term (``lambda_pair_fold``, default 0 = off; pair-fold design 4): the fold form
  (hinge / barrier, its own ``pair_fold_form`` / ``pair_fold_tau`` / ``pair_fold_delta``) of det J
  of the subject-space pair maps T_i o T_j^-1 at voxel-aligned lattices of sampled pairs; computed
  by `inrgroup.pairfold`, not by `compute_losses`. `fold_elementwise` is its unreduced fold form.
* Inverse stage fold term (``lambda_stage_inv_fold``, default 0 = off; implicit stage only,
  stage-inverse-fold design 3.1): `stage_inverse_fold`, the fold form (its own
  ``stage_inv_fold_form`` / ``stage_inv_fold_tau`` / ``stage_inv_fold_delta``, `fold_term`) of
  det J of the inverse stage map exp(-w) at the interior lattice points, the points and the mean
  of the forward fold term; computed by the Trainer after `compute_losses`, not by it.
* Composed stage fold term (``lambda_stage_composed_fold``, default 0 = off; implicit stage only,
  stage-composed-fold design 4): the fold form (its own ``stage_composed_fold_form`` / ``_tau`` /
  ``_delta``) of det J of the composed maps of the stage (pair maps T_i o T_j^-1 or the final inverse
  T_j^-1, ``stage_composed_fold_map``) at voxel-aligned lattices in the target subjects' spaces;
  computed by `inrgroup.stagefold` after `compute_losses`, not by it.
"""
import math
from dataclasses import asdict, dataclass, fields

import torch
import torch.nn.functional as F

from . import compat

PRESENT_THRESHOLD = 1e-3
NCC_ROI_THRESHOLD = 1e-3


# ------------------------------------------------------------------ soft Dice
def _dice_from_sums(inter, total, eps, exclude_background):
    """Present-class mean Dice [B] from per-class sums [B, C]."""
    if exclude_background:
        inter, total = inter[..., 1:], total[..., 1:]
    dice = (2.0 * inter + eps) / (total + eps)
    present = (total > PRESENT_THRESHOLD).to(dice.dtype)
    count = present.sum(-1)
    mean = (dice * present).sum(-1) / count.clamp(min=1.0)
    return torch.where(count > 0, mean, torch.ones_like(mean))


def soft_dice_points(a, b, eps=1e-5, exclude_background=True):
    """Soft Dice [B] of point one-hots a [B, K, C] and b [B | 1, K, C]."""
    inter = (a * b).sum(1)
    total = a.sum(1) + b.sum(1)
    return _dice_from_sums(inter, total, eps, exclude_background)


def template_dice_loo(s, eps=1e-5):
    """(loss, dice [N]): soft Dice of s_i vs the leave-one-out template (sum_j s_j - s_i) / (N - 1)."""
    n = s.shape[0]
    if n < 2:
        raise ValueError("the leave-one-out template needs N >= 2")
    tmpl = (s.sum(0, keepdim=True) - s) / (n - 1)
    dice = soft_dice_points(s, tmpl, eps)
    return (1.0 - dice).mean(), dice


def pair_index(n, max_pairs=0, generator=None):
    """(i, j) long tensors of unordered pairs i < j: all of them, or ``max_pairs`` random ones."""
    ij = torch.triu_indices(int(n), int(n), offset=1)
    count = ij.shape[1]
    if count == 0:
        raise ValueError("pairs need N >= 2")
    if 0 < int(max_pairs) < count:
        keep = torch.randperm(count, generator=generator)[:int(max_pairs)].sort().values
        ij = ij[:, keep]
    return ij[0], ij[1]


def pair_dice(s, pairs, eps=1e-5):
    """(loss, dice [P]) of soft Dice between s_i and s_j over the pairs (i, j).

    The intersections of all subject pairs come from one einsum over [N, K, C]."""
    i, j = pairs
    i, j = i.to(s.device), j.to(s.device)
    inter = torch.einsum("akc,bkc->abc", s, s)[i, j]
    sums = s.sum(1)
    dice = _dice_from_sums(inter, sums[i] + sums[j], eps, True)
    return (1.0 - dice).mean(), dice


# ------------------------------------------------------------------ patch LNCC
def check_window(window, patch_size):
    if isinstance(window, bool) or int(window) != window:
        raise ValueError("LNCC window must be an integer, got {!r}".format(window))
    window = int(window)
    if window < 3 or window % 2 == 0 or window > int(patch_size):
        raise ValueError("LNCC window must be odd, >= 3 and <= the patch size {}, got {}".format(
            patch_size, window))
    return window


def patch_lncc(a, b, roi_fg, window=9, eps=1e-7):
    """Masked mean squared LNCC [B] of patches a, b [B, P, k, k, k] (b and ``roi_fg`` may have
    B = 1). Box means over window^3 (no padding: (k - w + 1)^3 windows per patch); ROI =
    windows whose foreground sum is > 1e-3 (no gradient)."""
    k = a.shape[-1]
    window = check_window(window, k)
    a, b = torch.broadcast_tensors(a, b)
    bsz, p = a.shape[0], a.shape[1]
    stack = torch.stack([a, b, a * a, b * b, a * b], dim=2).reshape(bsz * p, 5, k, k, k)
    m = F.avg_pool3d(stack, window, stride=1)
    mu_a, mu_b, m_aa, m_bb, m_ab = m.unbind(1)
    cov = m_ab - mu_a * mu_b
    var_a = (m_aa - mu_a * mu_a).clamp(min=0.0)
    var_b = (m_bb - mu_b * mu_b).clamp(min=0.0)
    cc = (cov * cov / (var_a * var_b + eps)).reshape(bsz, -1)
    with torch.no_grad():
        fg = roi_fg.to(a.dtype).expand(bsz, -1, -1, -1, -1).reshape(bsz * p, 1, k, k, k)
        roi = (F.avg_pool3d(fg, window, stride=1) * float(window ** 3) > NCC_ROI_THRESHOLD)
        roi = roi.to(a.dtype).reshape(bsz, -1)
    return (cc * roi).sum(-1) / roi.sum(-1).clamp(min=1.0)


def _patches(v, patch_shape):
    return v.reshape((v.shape[0],) + tuple(patch_shape))


def template_lncc_loo(w, fg_tmpl, patch_shape, window=9, eps=1e-7):
    """(loss, ncc [N]): LNCC of w_i [N, K] vs the leave-one-out template (sum_j w_j - w_i) / (N - 1),
    ROI from the inclusive template foreground ``fg_tmpl`` [K]."""
    n = w.shape[0]
    if n < 2:
        raise ValueError("the leave-one-out template needs N >= 2")
    tmpl = (w.sum(0, keepdim=True) - w) / (n - 1)
    ncc = patch_lncc(_patches(w, patch_shape), _patches(tmpl, patch_shape),
                     _patches(fg_tmpl.reshape(1, -1), patch_shape), window, eps)
    return (1.0 - ncc).mean(), ncc


def pair_lncc(w, fg, pairs, patch_shape, window=9, eps=1e-7):
    """(loss, ncc [P]): LNCC of w_i vs w_j over the pairs, ROI from max(fg_i, fg_j) (fg [N, K])."""
    i, j = pairs
    i, j = i.to(w.device), j.to(w.device)
    roi_fg = torch.maximum(fg[i], fg[j])
    ncc = patch_lncc(_patches(w[i], patch_shape), _patches(w[j], patch_shape),
                     _patches(roi_fg, patch_shape), window, eps)
    return (1.0 - ncc).mean(), ncc


# ------------------------------------------------------------------ regularisers
def _lattice(d, patch_shape):
    return d.reshape((d.shape[0],) + tuple(patch_shape) + (3,))       # [N, P, k, k, k, 3]


def smoothness_patches(d, patch_shape, h):
    """(1/3) sum_a mean(((d[p + e_a] - d[p]) / h)^2) over the patch lattices (mm / mm)."""
    v = _lattice(d, patch_shape)
    k = v.shape[2]
    total = 0.0
    for axis in (2, 3, 4):
        diff = (v.narrow(axis, 1, k - 1) - v.narrow(axis, 0, k - 1)) / float(h)
        total = total + diff.square().mean()
    return total / 3.0


def smoothness_grid(u, spacing, mask=None):
    """(1/3) sum_a mean(((u[p + e_a] - u[p]) / s_a)^2) of a dense field u [N, 3, X', Y', Z'] (mm)
    with grid spacing s (mm, scalar or per axis), over all difference pairs, components and N.
    ``mask`` (bool, [X', Y', Z'] or [1, 1, X', Y', Z']): the mean over the difference pairs whose
    first voxel is in the mask (denominator clamped to >= 1)."""
    s = (float(spacing),) * 3 if isinstance(spacing, (int, float)) else tuple(float(v) for v in spacing)
    if mask is not None:
        mask = mask.reshape((1, 1) + tuple(u.shape[2:])).to(device=u.device, dtype=u.dtype)
    total = 0.0
    for a, axis in enumerate((2, 3, 4)):
        m = u.shape[axis]
        if m < 2:
            continue
        sq = ((u.narrow(axis, 1, m - 1) - u.narrow(axis, 0, m - 1)) / s[a]).square()
        if mask is None:
            total = total + sq.mean()
        else:
            w = mask.narrow(axis, 0, m - 1)
            count = w.sum() * float(u.shape[0] * u.shape[1])
            total = total + (sq * w).sum() / count.clamp(min=1.0)
    return total / 3.0


def jacobian_det_patches(d, patch_shape, h):
    """det(I + grad d) [N, P, k - 2, k - 2, k - 2] by central differences on the interior points."""
    v = _lattice(d, patch_shape)
    inner = slice(1, -1)
    cols = []
    for axis in (2, 3, 4):
        hi = [slice(None), slice(None), inner, inner, inner, slice(None)]
        lo = list(hi)
        hi[axis] = slice(2, None)
        lo[axis] = slice(None, -2)
        cols.append((v[tuple(hi)] - v[tuple(lo)]) / (2.0 * float(h)))   # d d / d x_axis, [..., 3]
    # J[c][a] = delta_ca + d d_c / d x_a
    j = [[cols[a][..., c] + (1.0 if a == c else 0.0) for a in range(3)] for c in range(3)]
    return (j[0][0] * (j[1][1] * j[2][2] - j[1][2] * j[2][1])
            - j[0][1] * (j[1][0] * j[2][2] - j[1][2] * j[2][0])
            + j[0][2] * (j[1][0] * j[2][1] - j[1][1] * j[2][0]))


def fold_penalty(det, tau=0.05):
    """mean(relu(tau - det J)): penalizes folds and extreme compression."""
    return F.relu(tau - det).mean()


FOLD_FORMS = ("hinge", "barrier")


def fold_barrier(det, tau=0.3, delta=0.02):
    """Mean margin log-barrier B(det J) (design 5.3): 0 for det >= tau, log(tau / det) for
    delta <= det < tau, log(tau / delta) + (delta - det) / delta below delta. The log reads the
    clamped det, so the unused branch stays finite (no NaN gradients at det <= 0)."""
    tau, delta = float(tau), float(delta)
    zc = det.clamp(min=delta)
    zero = torch.zeros_like(det)
    inner = torch.log(tau / zc)
    outer = math.log(tau / delta) + (delta - det) / delta
    return torch.where(det >= tau, zero, torch.where(det >= delta, inner, outer)).mean()


def fold_elementwise(det, form, tau, delta):
    """The fold form per element, without the mean: "hinge" relu(tau - det) (`fold_penalty`),
    "barrier" the margin log-barrier of `fold_barrier`; ``delta`` is unused for the hinge."""
    if form == "hinge":
        return F.relu(float(tau) - det)
    if form == "barrier":
        tau, delta = float(tau), float(delta)
        zc = det.clamp(min=delta)
        zero = torch.zeros_like(det)
        inner = torch.log(tau / zc)
        outer = math.log(tau / delta) + (delta - det) / delta
        return torch.where(det >= tau, zero, torch.where(det >= delta, inner, outer))
    raise ValueError("fold form must be one of {}, got {!r}".format(FOLD_FORMS, form))


def fold_term(det, form, tau, delta):
    """The mean fold form of det J: "hinge" `fold_penalty(det, tau)`, "barrier"
    `fold_barrier(det, tau, delta)` (the dispatch of `compute_losses`' forward fold term)."""
    if form == "barrier":
        return fold_barrier(det, tau, delta)
    if form == "hinge":
        return fold_penalty(det, tau)
    raise ValueError("fold form must be one of {}, got {!r}".format(FOLD_FORMS, form))


STAGE_INV_KEYS = ("loss_stage_inv_fold", "stage_inv_fold_frac", "stage_inv_neardet_frac")
STAGE_COMPOSED_MAPS = ("pair", "inverse")   # maps of the composed stage fold term (= inrgroup.stagefold.MAPS)


def stage_inverse_fold(e, patch_shape, h, cfg):
    """Inverse stage fold term (stage-inverse-fold design 3.1): e = exp(-w) - id [N, P k^3, 3] mm at the
    inner lattice points (`stage.inner_lattice_maps`), det J by `jacobian_det_patches` on the (k - 2)^3
    interior points of every lattice (the forward fold term's points), the fold form of ``cfg``
    (``stage_inv_fold_form`` / ``_tau`` / ``_delta``, `fold_term`), unmasked mean. Returns 0-dim tensors
    under STAGE_INV_KEYS: the unweighted loss (with gradient), the shares of points with det J <= 0 and
    det J <= ``stage_inv_fold_tau`` (no gradient)."""
    det = jacobian_det_patches(e, patch_shape, h)
    loss = fold_term(det, cfg.stage_inv_fold_form, cfg.stage_inv_fold_tau, cfg.stage_inv_fold_delta)
    with torch.no_grad():
        frac = (det <= 0).to(e.dtype).mean()
        near = (det <= cfg.stage_inv_fold_tau).to(e.dtype).mean()
    return dict(zip(STAGE_INV_KEYS, (loss, frac, near)))


# ------------------------------------------------------------------ total
@dataclass
class LossConfig:
    lambda_dice_tmpl: float = 1.0
    lambda_dice_pair: float = 1.0
    lambda_ncc_tmpl: float = 1.0
    lambda_ncc_pair: float = 1.0
    lambda_smooth: float = 1.0
    lambda_fold: float = 1.0
    fold_tau: float = 0.05
    ncc_window: int = 9
    max_pairs: int = 0                 # 0 = all unordered pairs
    dice_eps: float = 1e-5
    ncc_eps: float = 1e-7
    fold_form: str = "hinge"           # "hinge" | "barrier" (design 5.3)
    fold_delta: float = 0.02           # barrier: linear below delta (0 < delta < fold_tau)
    # inverse stage fold term (implicit stage; stage-inverse-fold design 3.2); weight 0 = off
    lambda_stage_inv_fold: float = 0.0
    stage_inv_fold_form: str = "hinge"   # "hinge" | "barrier"
    stage_inv_fold_tau: float = 0.05     # hinge threshold / barrier margin
    stage_inv_fold_delta: float = 0.02   # barrier: linear below delta (0 < delta < stage_inv_fold_tau)
    # composed stage fold term (implicit stage; inrgroup.stagefold, stage-composed-fold design 4.6); weight 0 = off
    lambda_stage_composed_fold: float = 0.0
    stage_composed_fold_map: str = "pair"        # "pair" (T_i o T_j^-1) | "inverse" (T_j^-1)
    stage_composed_fold_form: str = "hinge"      # "hinge" | "barrier"
    stage_composed_fold_tau: float = 0.05        # hinge threshold / barrier margin
    stage_composed_fold_delta: float = 0.02      # barrier: linear below delta (0 < delta < stage_composed_fold_tau)
    stage_composed_fold_pairs: int = 16          # sampled pairs (distinct targets j) per step
    stage_composed_fold_patch_size: int = 5      # k_s of the target-space lattices (>= 3)
    stage_composed_fold_guard: int = 3           # corner nodes >= guard nodes inside the enlarged lattice (>= 2)
    stage_composed_fold_chunk: int = 4           # pairs per checkpointed chunk (memory knob)
    lambda_smooth_coarse: float = 0.0  # smoothness of the coarse displacement grid (svf_coarse, design 5.4)
    # pair-map fold term (inrgroup.pairfold, pair-fold design 4.1); weight 0 = off
    lambda_pair_fold: float = 0.0
    pair_fold_form: str = "hinge"      # "hinge" | "barrier"
    pair_fold_tau: float = 0.05
    pair_fold_delta: float = 0.02      # barrier: linear below delta (0 < delta < pair_fold_tau)
    pair_fold_pairs: int = 16          # sampled pairs (i, j) per step
    pair_fold_patches: int = 16        # voxel-aligned patches per pair
    pair_fold_patch_size: int = 9      # k (>= 3: the det needs interior points)
    pair_fold_chunk: int = 4           # pairs per checkpointed chunk (memory knob)

    def __post_init__(self):
        weights = [self.lambda_dice_tmpl, self.lambda_dice_pair, self.lambda_ncc_tmpl, self.lambda_ncc_pair,
                   self.lambda_smooth, self.lambda_fold, self.lambda_smooth_coarse, self.lambda_pair_fold,
                   self.lambda_stage_inv_fold, self.lambda_stage_composed_fold]
        if any(float(v) < 0 for v in weights):
            raise ValueError("loss weights must be >= 0")
        if not any(float(v) > 0 for v in weights[:4]):
            raise ValueError("at least one similarity weight (Dice / LNCC, template / pair) must be > 0")
        if int(self.max_pairs) < 0:
            raise ValueError("max_pairs must be >= 0")
        if self.fold_form not in FOLD_FORMS:
            raise ValueError("fold_form must be one of {}, got {!r}".format(FOLD_FORMS, self.fold_form))
        if self.fold_form == "barrier":
            if not float(self.fold_tau) > 0:
                raise ValueError("the barrier fold penalty needs fold_tau > 0, got {}".format(self.fold_tau))
            if not 0 < float(self.fold_delta) < float(self.fold_tau):
                raise ValueError("the barrier fold penalty needs 0 < fold_delta < fold_tau, got {} / {}".format(
                    self.fold_delta, self.fold_tau))
        self._check_pair_fold()
        self._check_stage_inv_fold()
        self._check_stage_composed_fold()

    def _check_stage_composed_fold(self):
        if not math.isfinite(float(self.lambda_stage_composed_fold)):
            raise ValueError("lambda_stage_composed_fold must be finite, got {}".format(self.lambda_stage_composed_fold))
        if self.stage_composed_fold_map not in STAGE_COMPOSED_MAPS:
            raise ValueError("stage_composed_fold_map must be one of {}, got {!r}".format(STAGE_COMPOSED_MAPS,
                                                                                         self.stage_composed_fold_map))
        if self.stage_composed_fold_form not in FOLD_FORMS:
            raise ValueError("stage_composed_fold_form must be one of {}, got {!r}".format(
                FOLD_FORMS, self.stage_composed_fold_form))
        if not math.isfinite(float(self.stage_composed_fold_tau)):
            raise ValueError("stage_composed_fold_tau must be finite, got {}".format(self.stage_composed_fold_tau))
        if self.stage_composed_fold_form == "barrier":
            if not float(self.stage_composed_fold_tau) > 0:
                raise ValueError("the barrier composed stage fold penalty needs stage_composed_fold_tau > 0, got "
                                 "{}".format(self.stage_composed_fold_tau))
            if not 0 < float(self.stage_composed_fold_delta) < float(self.stage_composed_fold_tau):
                raise ValueError("the barrier composed stage fold penalty needs 0 < stage_composed_fold_delta < "
                                 "stage_composed_fold_tau, got {} / {}".format(self.stage_composed_fold_delta,
                                                                              self.stage_composed_fold_tau))
        for name, low in (("stage_composed_fold_pairs", 1), ("stage_composed_fold_patch_size", 3),
                          ("stage_composed_fold_guard", 2), ("stage_composed_fold_chunk", 1)):
            v = getattr(self, name)
            ok = not isinstance(v, bool) and isinstance(v, (int, float)) and math.isfinite(v) and int(v) == v
            if not ok or int(v) < low:
                raise ValueError("{} must be an int >= {}, got {!r}".format(name, low, v))

    def _check_stage_inv_fold(self):
        if not math.isfinite(float(self.lambda_stage_inv_fold)):
            raise ValueError("lambda_stage_inv_fold must be finite, got {}".format(self.lambda_stage_inv_fold))
        if self.stage_inv_fold_form not in FOLD_FORMS:
            raise ValueError("stage_inv_fold_form must be one of {}, got {!r}".format(FOLD_FORMS,
                                                                                      self.stage_inv_fold_form))
        if not math.isfinite(float(self.stage_inv_fold_tau)):
            raise ValueError("stage_inv_fold_tau must be finite, got {}".format(self.stage_inv_fold_tau))
        if self.stage_inv_fold_form == "barrier":
            if not float(self.stage_inv_fold_tau) > 0:
                raise ValueError("the barrier stage inverse fold penalty needs stage_inv_fold_tau > 0, got {}".format(
                    self.stage_inv_fold_tau))
            if not 0 < float(self.stage_inv_fold_delta) < float(self.stage_inv_fold_tau):
                raise ValueError("the barrier stage inverse fold penalty needs 0 < stage_inv_fold_delta < "
                                 "stage_inv_fold_tau, got {} / {}".format(self.stage_inv_fold_delta,
                                                                          self.stage_inv_fold_tau))

    def _check_pair_fold(self):
        if not math.isfinite(float(self.lambda_pair_fold)):
            raise ValueError("lambda_pair_fold must be finite, got {}".format(self.lambda_pair_fold))
        if self.pair_fold_form not in FOLD_FORMS:
            raise ValueError("pair_fold_form must be one of {}, got {!r}".format(FOLD_FORMS, self.pair_fold_form))
        if not math.isfinite(float(self.pair_fold_tau)):
            raise ValueError("pair_fold_tau must be finite, got {}".format(self.pair_fold_tau))
        if self.pair_fold_form == "barrier":
            if not float(self.pair_fold_tau) > 0:
                raise ValueError("the barrier pair fold penalty needs pair_fold_tau > 0, got {}".format(
                    self.pair_fold_tau))
            if not 0 < float(self.pair_fold_delta) < float(self.pair_fold_tau):
                raise ValueError("the barrier pair fold penalty needs 0 < pair_fold_delta < pair_fold_tau, got "
                                 "{} / {}".format(self.pair_fold_delta, self.pair_fold_tau))
        for name, low in (("pair_fold_pairs", 1), ("pair_fold_patches", 1), ("pair_fold_patch_size", 3),
                          ("pair_fold_chunk", 1)):
            v = getattr(self, name)
            ok = not isinstance(v, bool) and isinstance(v, (int, float)) and math.isfinite(v) and int(v) == v
            if not ok or int(v) < low:
                raise ValueError("{} must be an int >= {}, got {!r}".format(name, low, v))

    def to_dict(self):
        return asdict(self)

    @classmethod
    def from_dict(cls, d):
        known = {f.name for f in fields(cls)}
        unknown = set(d) - known
        if unknown:
            raise ValueError("unknown LossConfig keys: {}".format(sorted(unknown)))
        return cls(**d)


def compute_losses(w, s, d, patch_shape, h, cfg, generator=None, reg=None, coarse_mask=None):
    """All losses of one step (design 6.4). Returns a dict of scalar tensors:
    ``total`` (weighted sum, with gradient), the unweighted terms ``loss_<term>`` and the
    detached logging values ``dice_tmpl``, ``dice_pair``, ``ncc_tmpl``, ``ncc_pair`` (means) and
    ``fold_frac``, ``neardet_frac``. LNCC and smoothness terms with weight 0 are not computed (their keys are
    absent); the Dice values and the Jacobian (for ``fold_frac``) are always computed, without a
    graph when their weight is 0.

    ``reg``: optional `deformation.DeformationParts` of the same points (design 5.4). The lattice
    smoothness, the fold penalty and ``neardet_frac`` then use ``reg.reg_disp`` (all three are
    absent when it is None); ``fold_frac`` stays on the full d; when ``reg.reg_disp`` is not d,
    ``fold_frac_reg`` (on reg_disp, if any) and ``neardet_frac_full`` (on d) are logged too.
    ``loss_smooth_coarse`` (weight ``lambda_smooth_coarse``, checkpointed) needs
    ``reg.coarse_disp`` (ValueError otherwise); ``coarse_mask`` (bool coarse grid) adds the
    no-grad ``smooth_coarse_fg`` when a coarse field exists."""
    n = w.shape[0]
    if n < 2:
        raise ValueError("compute_losses needs a group of N >= 2")
    pairs = pair_index(n, cfg.max_pairs, generator)
    out = {}
    total = w.new_zeros(())

    def term(name, weight, fn):
        nonlocal total
        if float(weight) > 0:
            loss, values = fn()
            total = total + float(weight) * loss
        else:
            with torch.no_grad():
                loss, values = fn()
        out["loss_" + name] = loss
        return values

    out["dice_tmpl"] = term("dice_tmpl", cfg.lambda_dice_tmpl, lambda: template_dice_loo(s, cfg.dice_eps)).mean().detach()
    out["dice_pair"] = term("dice_pair", cfg.lambda_dice_pair, lambda: pair_dice(s, pairs, cfg.dice_eps)).mean().detach()
    if cfg.lambda_ncc_tmpl > 0 or cfg.lambda_ncc_pair > 0:
        fg = s[..., 1:].sum(-1)
    if cfg.lambda_ncc_tmpl > 0:
        ncc = term("ncc_tmpl", cfg.lambda_ncc_tmpl,
                   lambda: template_lncc_loo(w, fg.mean(0), patch_shape, cfg.ncc_window, cfg.ncc_eps))
        out["ncc_tmpl"] = ncc.mean().detach()
    if cfg.lambda_ncc_pair > 0:
        ncc = term("ncc_pair", cfg.lambda_ncc_pair,
                   lambda: pair_lncc(w, fg, pairs, patch_shape, cfg.ncc_window, cfg.ncc_eps))
        out["ncc_pair"] = ncc.mean().detach()
    rd = d if reg is None else reg.reg_disp
    if cfg.lambda_smooth > 0 and rd is not None:
        out["loss_smooth"] = smoothness_patches(rd, patch_shape, h)
        total = total + float(cfg.lambda_smooth) * out["loss_smooth"]
    coarse = None if reg is None else reg.coarse_disp
    if cfg.lambda_smooth_coarse > 0:
        if coarse is None:
            raise ValueError("lambda_smooth_coarse > 0 needs a deformation with a coarse field (svf_coarse)")
        out["loss_smooth_coarse"] = compat.checkpoint(smoothness_grid, coarse, reg.coarse_spacing)
        total = total + float(cfg.lambda_smooth_coarse) * out["loss_smooth_coarse"]
    if coarse_mask is not None and coarse is not None:
        with torch.no_grad():
            out["smooth_coarse_fg"] = smoothness_grid(coarse, reg.coarse_spacing, coarse_mask).detach()

    def fold():
        det = jacobian_det_patches(rd, patch_shape, h)
        if cfg.fold_form == "barrier":
            return fold_barrier(det, cfg.fold_tau, cfg.fold_delta), det
        return fold_penalty(det, cfg.fold_tau), det

    det = term("fold", cfg.lambda_fold, fold) if rd is not None else None
    if rd is d:
        det_full = det
    else:
        with torch.no_grad():
            det_full = jacobian_det_patches(d, patch_shape, h)
    out["fold_frac"] = (det_full <= 0).to(d.dtype).mean().detach()
    if det is not None:
        out["neardet_frac"] = (det <= cfg.fold_tau).to(d.dtype).mean().detach()
    if rd is not d:
        if det is not None:
            out["fold_frac_reg"] = (det <= 0).to(d.dtype).mean().detach()
        out["neardet_frac_full"] = (det_full <= cfg.fold_tau).to(d.dtype).mean().detach()
    out["total"] = total
    return out
