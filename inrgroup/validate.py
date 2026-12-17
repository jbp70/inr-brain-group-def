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

Opt-in keys (cascade design 8; `validate` with its default arguments runs only the keys above):
* ``subject_pairs``: the subject-space pair keys of `subject_pair_metrics` (``spair_dice``,
  ``spair_fold_pct``, ``inv_residual_mm``) through u_ij = compose_mm(inv_j, fwd_i);
* ``parcels`` (a `parcels.read_label_table` table, parcel maps attached by `attach_parcels`): the
  template-space parcel keys of `parcel_template_metrics` and, with ``subject_pairs``, the
  subject-space ``parcel_spair_dice`` / ``parcel_spair_dice_cortical``;
* ``cascade`` (a `cascade.CascadeRuntime`): every key of the composed fields of
  `CascadeRuntime.dense_fields` and ``<key>_pass1`` of the pass-1 / stage-1 field alone (cached on
  the `ValGroup` for a frozen stage 1, recomputed for a recursive model).
New keys get ``_identity`` versions from zero fields (cached on the `ValGroup` next to today's).
"""
import logging
import math

import numpy as np
import torch
import torch.nn.functional as F

from . import fields as FL
from . import parcels as PA
from . import recenter as RC
from .dataio import GroupDataset, collate_group, load_case

log = logging.getLogger("inrgroup.validate")

METRICS = ("pair_dice", "tmpl_dice_loo", "fold_pct", "lncc_tmpl", "centrality_mm", "lncc_tmpl_incl", "lncc_tmpl_sib",
           "neardet_pct", "neardet02_pct")
SPAIR_METRICS = ("spair_dice", "spair_fold_pct", "inv_residual_mm")
PARCEL_METRICS = ("parcel_pair_dice", "parcel_pair_dice_cortical", "parcel_tmpl_dice_loo",
                  "parcel_tmpl_dice_loo_cortical")
PARCEL_SPAIR_METRICS = ("parcel_spair_dice", "parcel_spair_dice_cortical")
NEARDET_TAUS = {"neardet_pct": 0.3, "neardet02_pct": 0.2}
SIB_ROI_THRESHOLD = 1e-3
INVERT_ITERS, INVERT_TOL = 50, 1e-4


class ValGroup:
    """One validation group: images [N, 1, X, Y, Z] float32 and labels [N, X, Y, Z] uint8 (CPU),
    and the cached identity metrics. ``parcels``: optional parcel maps [N, X, Y, Z] uint8 (CPU,
    `attach_parcels`); ``pass1``: the cached stage-1 metrics of a frozen cascade (`validate`)."""

    parcels = None
    pass1 = None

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


def attach_parcels(groups, parcel_files):
    """Set ``g.parcels`` (uint8 [N, X, Y, Z] CPU) of the groups of `build_val_groups` from
    ``parcel_files`` (`dataio.case_files` of the same split with the parcel label set): the label
    maps of the same cases in the same order. ValueError if the case ids or shapes differ."""
    files = list(parcel_files)
    names = [name for g in groups for name in (g.names or [None] * g.n)]
    have = [f[0] for f in files[:len(names)]]
    if have != names:
        raise ValueError("parcel label cases %s do not match the validation groups %s" % (have[:4], names[:4]))
    k = 0
    for g in groups:
        maps = torch.stack([load_case(files[k + j][1], files[k + j][2])[1] for j in range(g.n)])
        if tuple(maps.shape) != tuple(g.labels.shape):
            raise ValueError("parcel maps %s differ in shape from the validation labels %s" % (
                tuple(maps.shape), tuple(g.labels.shape)))
        g.parcels = maps
        k += g.n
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


def _mean_finite(v):
    v = [x for x in v if not math.isnan(x)]
    return sum(v) / len(v) if v else float("nan")


def subject_pair_metrics(images, labels, fwd, inv, grid, n_classes=19, parcels=None, parcel_table=None):
    """Subject-space pair metrics of one group (cascade design 8.2; the evaluator's full-pairs
    definitions with our label set) from dense fwd / inv [N, X, Y, Z, 3] mm (one device): for all
    ordered pairs i != j the pair map j -> i u_ij = compose_mm(inv_j, fwd_i);
    * ``spair_dice``: present-masked mean hard Dice over labels 1 .. n_classes - 1 of
      warp_nearest(labels_i, u_ij) vs labels_j, mean over pairs;
    * ``spair_fold_pct``: % of voxels of image_j > 0 with det J(u_ij) <= 0, mean over pairs;
    * ``inv_residual_mm``: mean over subjects of the inverse residual mean
      |inv(p) + fwd(p + inv(p))| over image_i > 0 (`recenter.pair_residual_stats`);
    * with ``parcels`` [N, X, Y, Z] and ``parcel_table`` (`parcels.read_label_table`):
      ``parcel_spair_dice`` / ``parcel_spair_dice_cortical``, the parcel maps of i through u_ij
      vs those of j (the NaN-aware mean over all / the cortical table ids per pair, then over
      pairs).
    Means skip NaN entries (as `group_metrics`)."""
    grid = FL._grid(grid)
    n = int(images.shape[0])
    imgs = images[:, 0] if images.dim() == 5 else images
    s = torch.tensor(grid.spacing, dtype=torch.float32, device=fwd.device)
    present = list(range(1, int(n_classes)))
    use_parc = parcels is not None and parcel_table is not None
    if use_parc:
        ids = [int(v) for v in parcel_table["ids"]]
        cort = np.asarray(parcel_table["cortical"], bool)
        every = np.ones_like(cort)
    dice, fold, pdice, pcort = [], [], [], []
    for i in range(n):
        for j in range(n):
            if i == j:
                continue
            u = RC.compose_mm(inv[j], fwd[i], grid)
            wl = FL.warp_nearest(labels[i:i + 1], u[None], grid)[0]
            dice.append(FL.nanmean(FL.hard_dice_per_label(wl, labels[j], present)))
            fold.append(FL.folding_pct(FL.jacobian_det_grid(u / s), imgs[j] > 0))
            if use_parc:
                wp = FL.warp_nearest(parcels[i:i + 1], u[None], grid)[0]
                row = FL.hard_dice_per_label(wp, parcels[j], ids).cpu().numpy()[None]
                pdice.append(float(PA._row_means(row, every)[0]))
                pcort.append(float(PA._row_means(row, cort)[0]))
                del wp
            del u, wl
    resid = [RC.pair_residual_stats(fwd[i], inv[i], grid, mask=imgs[i] > 0)["residual_mean_mm"] for i in range(n)]
    out = {"spair_dice": _mean_finite(dice), "spair_fold_pct": _mean_finite(fold),
           "inv_residual_mm": _mean_finite(resid)}
    if use_parc:
        out.update(parcel_spair_dice=_mean_finite(pdice), parcel_spair_dice_cortical=_mean_finite(pcort))
    return out


def parcel_template_metrics(parcels, fwd, grid, table):
    """Template-space parcel keys of one group (cascade design 8.3, the T2 tool's definitions):
    parcel maps [N, X, Y, Z] pulled by nearest neighbour through fwd, then `parcels.dice_arrays`
    + `parcels.group_summary` for the table ids (other ids are ignored)."""
    wl = FL.warp_nearest(parcels, fwd, grid)
    summ = PA.group_summary(PA.dice_arrays(wl, table["ids"]), table["cortical"])
    return {"parcel_" + k: summ[k] for k in ("pair_dice", "pair_dice_cortical", "tmpl_dice_loo",
                                              "tmpl_dice_loo_cortical")}


def metric_names(subject_pairs=False, parcels=False):
    """The metric names of `validate` with these options (keys val/<name>)."""
    names = list(METRICS)
    if parcels:
        names += PARCEL_METRICS
    if subject_pairs:
        names += SPAIR_METRICS
        if parcels:
            names += PARCEL_SPAIR_METRICS
    return tuple(names)


def _field_metrics(images, labels, parcels, fwd, inv, grid, n_classes, ncc_window, subject_pairs, table):
    """`group_metrics` on fwd plus the opt-in keys."""
    res = group_metrics(images, labels, fwd, grid, n_classes, ncc_window)
    if table is not None:
        res.update(parcel_template_metrics(parcels, fwd, grid, table))
    if subject_pairs:
        res.update(subject_pair_metrics(images, labels, fwd, inv, grid, n_classes, parcels, table))
    return res


def _identity_extra(g, images, labels, parcels, grid, n_classes, subject_pairs, table):
    """Add the missing opt-in identity keys (zero fields) to ``g.identity``; returns the parcel
    ids outside the table found while computing them."""
    unknown = set()
    need_parc = table is not None and any(m not in g.identity for m in PARCEL_METRICS)
    spair = SPAIR_METRICS + (PARCEL_SPAIR_METRICS if table is not None else ())
    need_spair = subject_pairs and any(m not in g.identity for m in spair)
    if not (need_parc or need_spair):
        return unknown
    zero = torch.zeros((g.n,) + tuple(grid.shape) + (3,), dtype=torch.float32, device=images.device)
    if need_parc:
        unknown = set(torch.unique(parcels).tolist()) - set(int(v) for v in table["ids"]) - {0}
        g.identity.update(parcel_template_metrics(parcels, zero, grid, table))
    if need_spair:
        g.identity.update(subject_pair_metrics(images, labels, zero, zero, grid, n_classes, parcels, table))
    del zero
    return unknown


def _validate_extended(model, groups, grid, device, ncc_window, n_classes, point_chunk, subject_chunk, encoder_chunk,
                       cascade, subject_pairs, table):
    """`validate` with a cascade, subject-space pair keys and / or parcel keys (module docstring)."""
    grid = grid if grid is not None else model.grid
    if device is None:
        device = next(model.parameters()).device
    device = torch.device(device)
    subject_pairs = bool(subject_pairs)
    if table is not None:
        missing = [k for k, g in enumerate(groups) if g.parcels is None]
        if missing:
            raise ValueError("parcel validation keys need parcel maps on every group (attach_parcels); "
                             "groups without: %s" % missing)
    names = metric_names(subject_pairs, table is not None)
    frozen = cascade is not None and cascade.mode == "frozen"
    per = {m: [] for m in names}
    ident = {m: [] for m in names}
    first = {m: [] for m in names}
    unknown = set()
    was_training = model.training
    model.eval()
    try:
        for g in groups:
            images = g.images.to(device)
            labels = g.labels.to(device)
            parc = g.parcels.to(device) if table is not None else None
            if g.identity is None:
                zero = torch.zeros((g.n,) + tuple(grid.shape) + (3,), dtype=torch.float32, device=device)
                g.identity = group_metrics(images, labels, zero, grid, n_classes, ncc_window)
                del zero
            unknown |= _identity_extra(g, images, labels, parc, grid, n_classes, subject_pairs, table)
            with torch.no_grad():
                cf = None
                if cascade is not None:
                    cf = cascade.dense_fields(images, encoder_chunk=encoder_chunk, point_chunk=point_chunk,
                                              subject_chunk=subject_chunk, inverses=subject_pairs, device=device)
                    fwd, inv = cf.fwd, cf.inv
                else:
                    feats = model.encode(images, chunk=encoder_chunk)
                    fwd, reg = FL.dense_maps(model, feats, grid, point_chunk, subject_chunk, device=device,
                                             with_parts=True)
                    inv = None
                    if subject_pairs:
                        inv = torch.empty_like(fwd)
                        for i in range(g.n):
                            inv[i], _ = model.deformation.invert(feats, i, fwd[i], None if reg is None else reg[i],
                                                                 grid, INVERT_ITERS, INVERT_TOL,
                                                                 mask=images[i, 0] > 0)
                    del feats, reg
                res = _field_metrics(images, labels, parc, fwd, inv, grid, n_classes, ncc_window, subject_pairs,
                                     table)
                if cf is not None:
                    cached = g.pass1 if frozen else None
                    if (cached is not None and cached["stage"] is cascade.frozen
                            and all(m in cached["metrics"] for m in names)):
                        r1 = cached["metrics"]
                    else:
                        r1 = _field_metrics(images, labels, parc, cf.pass1_fwd, cf.pass1_inv, grid, n_classes,
                                            ncc_window, subject_pairs, table)
                        if frozen:
                            g.pass1 = {"stage": cascade.frozen, "metrics": r1}
                    for m in names:
                        first[m].append(r1[m])
                del cf, fwd, inv
            del images, labels, parc
            for m in names:
                per[m].append(res[m])
                ident[m].append(g.identity[m])
    finally:
        model.train(was_training)
    if unknown:
        log.warning("validation parcel label ids not in the label table (ignored): %s", sorted(unknown)[:20])
    out = {}
    for m in names:
        out["val/" + m] = sum(per[m]) / len(per[m]) if per[m] else float("nan")
        out["val/%s_identity" % m] = sum(ident[m]) / len(ident[m]) if ident[m] else float("nan")
        if cascade is not None:
            out["val/%s_pass1" % m] = sum(first[m]) / len(first[m]) if first[m] else float("nan")
    return out


def validate(model, groups, grid=None, device=None, ncc_window=9, n_classes=19, point_chunk=131072,
             subject_chunk=None, encoder_chunk=None, cascade=None, subject_pairs=False, parcels=None):
    """Dense validation metrics averaged over ``groups`` (list of `ValGroup`): {'val/<m>': v,
    'val/<m>_identity': v}. The model is put in eval mode and restored afterwards.
    ``cascade`` (`cascade.CascadeRuntime` of ``model``), ``subject_pairs`` and ``parcels`` (a
    `parcels.read_label_table` table; the groups need `attach_parcels`) add the opt-in keys of
    the module docstring; with the defaults only today's keys are computed, by today's code."""
    if cascade is not None or subject_pairs or parcels is not None:
        return _validate_extended(model, groups, grid, device, ncc_window, n_classes, point_chunk, subject_chunk,
                                  encoder_chunk, cascade, subject_pairs, parcels)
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
