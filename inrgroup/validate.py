"""Dense validation on fixed val groups (design 5).

Per group: dense centered displacements on the template grid (`fields.dense_maps`, no grad),
then on the device: nearest-neighbour warped labels and trilinear warped images in template
space, and
* ``pair_dice``: hard Dice over labels 1 .. n_classes - 1 (present-masked mean per pair) over
  all ordered pairs (= the unordered pairs, Dice is symmetric), mean;
* ``tmpl_dice_loo``: warped labels of subject i vs the leave-one-out majority vote, mean;
* ``fold_pct``: % of atlas-mask voxels with det J <= 0 (np.gradient rule on fwd / s), mean over
  subjects; atlas mask = voxels where >= 50 % of the warped images are > 0;
* ``lncc_tmpl``: squared LNCC (window w, dense box means by avg_pool3d with stride 1 and
  count normalization at the borders, eps 1e-5 as the evaluator's lncc) of the warped image vs
  the leave-one-out mean of the other warped images, mean over the atlas mask, mean over
  subjects;
* ``lncc_tmpl_incl``: the evaluator's template LNCC (design 5.1): squared LNCC (zero padding at
  the borders = ``uniform_filter(mode="constant")``, eps 1e-5) of the warped image vs the
  inclusive mean of all N warped images, mean over the atlas mask, mean over subjects;
* ``lncc_tmpl_sib``: the sibling's training definition: LNCC (count normalization at the
  borders, eps 1e-7) vs the leave-one-out mean, over the ROI where the zero-padded window sum
  of the mean warped soft foreground (trilinear warp of labels > 0) is > 1e-3;
* ``neardet_pct`` / ``neardet02_pct``: % of atlas-mask voxels with det J <= 0.3 / <= 0.2 (the
  det of ``fold_pct``), mean over subjects;
* ``centrality_mm``: max over voxels of |mean_i d_i| (a numerics check of the centering).
The same metrics with zero fields (``<metric>_identity``) are computed once per group and
cached on the `ValGroup`. Values are averaged over the groups; keys ``val/<metric>``.
"""
import logging
import math

import torch
import torch.nn.functional as F

from . import fields as FL
from .dataio import GroupDataset, collate_group

log = logging.getLogger("inrgroup.validate")

METRICS = ("pair_dice", "tmpl_dice_loo", "fold_pct", "lncc_tmpl", "centrality_mm", "lncc_tmpl_incl", "lncc_tmpl_sib",
           "neardet_pct", "neardet02_pct")
NEARDET_TAUS = {"neardet_pct": 0.3, "neardet02_pct": 0.2}
SIB_ROI_THRESHOLD = 1e-3


class ValGroup:
    """One validation group: images [N, 1, X, Y, Z] float32 and labels [N, X, Y, Z] uint8 (CPU),
    and the cached identity metrics."""

    def __init__(self, images, labels, names=None):
        if images.shape[0] < 2:
            raise ValueError("a validation group needs N >= 2")
        self.images = images
        self.labels = labels
        self.names = list(names) if names is not None else None
        self.identity = None

    @property
    def n(self):
        return int(self.images.shape[0])


def build_val_groups(files, val_n=8, val_groups=2):
    """Fixed groups from the val cases (`dataio.case_files`, manifest order): the first
    val_n x val_groups cases in groups of val_n. With fewer cases, as many full groups as
    possible; fewer than val_n (>= 2) cases give one smaller group. [] without val cases."""
    files = list(files)
    val_n, val_groups = int(val_n), int(val_groups)
    if len(files) < 2 or val_groups < 1:
        return []
    if len(files) < val_n:
        log.warning("only %d val cases (< --val-n %d): one group of %d", len(files), val_n, len(files))
        chunks = [files]
    else:
        count = min(val_groups, len(files) // val_n)
        chunks = [files[g * val_n:(g + 1) * val_n] for g in range(count)]
    ds = GroupDataset([f for c in chunks for f in c])
    groups, k = [], 0
    for c in chunks:
        images, labels = collate_group([ds[k + j] for j in range(len(c))])
        groups.append(ValGroup(images, labels, [f[0] for f in c]))
        k += len(c)
    return groups


def _box_mean(x, window, zero_pad=False):
    """Dense local mean over a window^3 box, x [B, C, ...]: normalized by the in-grid voxel count,
    or with ``zero_pad`` by window^3 (zeros outside the grid, ``uniform_filter(mode="constant")``)."""
    return F.avg_pool3d(x, window, stride=1, padding=window // 2, count_include_pad=bool(zero_pad))


def lncc_dense(a, b, mask, window=9, eps=1e-5, zero_pad=False):
    """Mean squared local NCC of volumes a, b [X, Y, Z] over ``mask`` (float); box means with
    count normalization at the borders, or zero padding with ``zero_pad``."""
    window = int(window)
    if window < 1 or window % 2 == 0:
        raise ValueError("LNCC window must be odd and >= 1, got {}".format(window))
    a, b = a.float(), b.float()
    st = torch.stack([a, b, a * a, b * b, a * b])[None]
    m = _box_mean(st, window, zero_pad)[0]
    mu_a, mu_b, m_aa, m_bb, m_ab = m.unbind(0)
    cov = m_ab - mu_a * mu_b
    var_a = (m_aa - mu_a * mu_a).clamp(min=0.0)
    var_b = (m_bb - mu_b * mu_b).clamp(min=0.0)
    cc = cov * cov / (var_a * var_b + eps)
    mk = mask.bool()
    return float(cc[mk].mean()) if bool(mk.any()) else float("nan")


def _pct_below(det, mask, tau):
    """Percent of mask voxels with det <= tau (NaN for an empty mask)."""
    m = mask.bool()
    count = int(m.sum())
    if count == 0:
        return float("nan")
    return 100.0 * float((det[m] <= tau).sum()) / count


def group_metrics(images, labels, fwd_mm, grid, n_classes=19, ncc_window=9):
    """Metrics of one group from dense fields fwd_mm [N, X, Y, Z, 3] (all on one device)."""
    n = images.shape[0]
    imgs = images[:, 0] if images.dim() == 5 else images
    wl = FL.warp_nearest(labels, fwd_mm, grid)
    wi = FL.warp_linear(imgs, fwd_mm, grid)
    present = list(range(1, int(n_classes)))
    pair = []
    for i in range(n):
        for j in range(i + 1, n):
            pair.append(FL.nanmean(FL.hard_dice_per_label(wl[i], wl[j], present)))
    tmpl = [FL.nanmean(FL.hard_dice_per_label(wl[i], FL.majority_vote(wl, loo_index=i), present))
            for i in range(n)]
    atlas_mask = (wi > 0).sum(0) * 2 >= n
    s = torch.tensor(grid.spacing, dtype=torch.float32, device=fwd_mm.device)
    fold = []
    near = {k: [] for k in NEARDET_TAUS}
    for i in range(n):
        det = FL.jacobian_det_grid(fwd_mm[i] / s)
        fold.append(FL.folding_pct(det, atlas_mask))
        for k, tau in NEARDET_TAUS.items():
            near[k].append(_pct_below(det, atlas_mask, tau))
        del det
    total = wi.sum(0)
    lncc = [lncc_dense(wi[i], (total - wi[i]) / (n - 1), atlas_mask, ncc_window) for i in range(n)]
    incl = [lncc_dense(wi[i], total / n, atlas_mask, ncc_window, 1e-5, zero_pad=True) for i in range(n)]
    w = int(ncc_window)
    fg = FL.warp_linear((labels > 0).float(), fwd_mm, grid)
    roi = (_box_mean(fg.mean(0)[None, None], w, zero_pad=True)[0, 0] * float(w ** 3)) > SIB_ROI_THRESHOLD
    del fg
    sib = [lncc_dense(wi[i], (total - wi[i]) / (n - 1), roi, w, 1e-7) for i in range(n)]
    cent = float(torch.linalg.vector_norm(fwd_mm.mean(0), dim=-1).max())

    def mean(v):
        v = [x for x in v if not math.isnan(x)]
        return sum(v) / len(v) if v else float("nan")

    return {"pair_dice": mean(pair), "tmpl_dice_loo": mean(tmpl), "fold_pct": mean(fold),
            "lncc_tmpl": mean(lncc), "centrality_mm": cent, "lncc_tmpl_incl": mean(incl), "lncc_tmpl_sib": mean(sib),
            "neardet_pct": mean(near["neardet_pct"]), "neardet02_pct": mean(near["neardet02_pct"])}


def validate(model, groups, grid=None, device=None, ncc_window=9, n_classes=19, point_chunk=131072,
             subject_chunk=None, encoder_chunk=None):
    """Dense validation metrics averaged over ``groups`` (list of `ValGroup`): {'val/<m>': v,
    'val/<m>_identity': v}. The model is put in eval mode and restored afterwards."""
    grid = grid if grid is not None else model.grid
    if device is None:
        device = next(model.parameters()).device
    device = torch.device(device)
    was_training = model.training
    model.eval()
    per = {m: [] for m in METRICS}
    ident = {m: [] for m in METRICS}
    try:
        for g in groups:
            images = g.images.to(device)
            labels = g.labels.to(device)
            if g.identity is None:
                zero = torch.zeros((g.n,) + tuple(grid.shape) + (3,), dtype=torch.float32, device=device)
                g.identity = group_metrics(images, labels, zero, grid, n_classes, ncc_window)
                del zero
            with torch.no_grad():
                feats = model.encode(images, chunk=encoder_chunk)
                fwd = FL.dense_maps(model, feats, grid, point_chunk, subject_chunk, device=device)
                del feats
                res = group_metrics(images, labels, fwd, grid, n_classes, ncc_window)
            del fwd, images, labels
            for m in METRICS:
                per[m].append(res[m])
                ident[m].append(g.identity[m])
    finally:
        model.train(was_training)
    out = {}
    for m in METRICS:
        out["val/" + m] = sum(per[m]) / len(per[m]) if per[m] else float("nan")
        out["val/%s_identity" % m] = sum(ident[m]) / len(ident[m]) if ident[m] else float("nan")
    return out
