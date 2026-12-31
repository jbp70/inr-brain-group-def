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

Implicit-stage models (``model.stage`` not None; implicit-group-stage design 5.2) always take the
extended path: every key above on the final fields of `stage_dense_fields` (T_i = phi_i o exp(w_i),
T_i^-1 = exp(-w_i) o phi_i^-1; the stage reads the features of its feature pass, pass 1 or with
ModelConfig ``stage_features`` "pass2" pass 2 of the recursive cascade, at T_p o ... o T_K (x);
stage-pass2-features design 5.2), ``<key>_coarse`` on the coarse fields phi_i alone (cached on the
`ValGroup` while the coarse model is frozen, ``model.coarse_frozen``), ``_pass1`` / ``_identity`` as
above, and the stage keys (no ``_identity`` / ``_coarse`` versions) on STAGE_VAL_PATCHES fixed
voxel-aligned lattices per group: ``stage_disp_mm`` (mean |s_i| at the inner points, mean over the
groups) and ``stage_lattice_err_mm`` (max over subjects and inner points of |lattice_exp(w_i) - s_i|,
the train / inference integration mismatch; max over the groups).
Opt-in for implicit-stage models (``stage_folds``; stage-inverse-fold design 3.4), no ``_identity`` /
``_coarse`` versions: ``stage_fold_pct`` / ``stage_neardet_pct`` (% of atlas-mask voxels with
det J(id + s_i) <= 0 / <= 0.3) and ``stage_inv_fold_pct`` / ``stage_inv_neardet_pct`` (the same for the
inverse stage map id + e_i = exp(-w_i)), with (s_i, e_i) the dense pair of `stage.StageFields.pair`, the
det of ``fold_pct`` and the atlas mask of the final forward fields; mean over subjects, then groups.
"""
import logging
import math
from dataclasses import dataclass
from typing import Any, Optional

import numpy as np
import torch
import torch.nn.functional as F

from . import fields as FL
from . import parcels as PA
from . import recenter as RC
from . import stage as STG
from .coords import mm_to_vox
from .dataio import GroupDataset, collate_group, load_case
from .sampling import PatchSampler

log = logging.getLogger("inrgroup.validate")

METRICS = ("pair_dice", "tmpl_dice_loo", "fold_pct", "lncc_tmpl", "centrality_mm", "lncc_tmpl_incl", "lncc_tmpl_sib",
           "neardet_pct", "neardet02_pct")
SPAIR_METRICS = ("spair_dice", "spair_fold_pct", "inv_residual_mm")
PARCEL_METRICS = ("parcel_pair_dice", "parcel_pair_dice_cortical", "parcel_tmpl_dice_loo",
                  "parcel_tmpl_dice_loo_cortical")
PARCEL_SPAIR_METRICS = ("parcel_spair_dice", "parcel_spair_dice_cortical")
STAGE_FOLD_METRICS = ("stage_fold_pct", "stage_neardet_pct", "stage_inv_fold_pct", "stage_inv_neardet_pct")
NEARDET_TAUS = {"neardet_pct": 0.3, "neardet02_pct": 0.2}
SIB_ROI_THRESHOLD = 1e-3
INVERT_ITERS, INVERT_TOL = 50, 1e-4


class ValGroup:
    """One validation group: images [N, 1, X, Y, Z] float32 and labels [N, X, Y, Z] uint8 (CPU),
    and the cached identity metrics. ``parcels``: optional parcel maps [N, X, Y, Z] uint8 (CPU,
    `attach_parcels`); ``pass1``: the cached stage-1 metrics of a frozen cascade (`validate`);
    ``coarse``: the cached coarse metrics of a frozen-coarse implicit-stage model."""

    parcels = None
    pass1 = None
    coarse = None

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


@dataclass
class StageDense:
    """`stage_dense_fields` output (all [N, X, Y, Z, 3] float32 mm on the device): ``fwd`` / ``inv``
    the final fields (``inv`` None without inverses), ``fwd_coarse`` / ``inv_coarse`` the coarse
    fields phi_i / phi_i^-1, ``pass1_fwd`` / ``pass1_inv`` the pass-1 fields of a cascade (None for a
    single pass), ``parts`` the per-pass dense coarse fields [d_1, ..., d_K] (single pass [fwd_coarse]),
    ``fields`` the `stage.StageFields`, ``stage_metrics`` {stage_disp_mm, stage_lattice_err_mm} when
    `stage_dense_fields` got a ``lattice`` (else None), ``det_s`` / ``det_e`` [N, X, Y, Z] float32 the dense
    det J of id + s_i / id + e_i (`fields.jacobian_det_grid`) with ``stage_dets`` (else None)."""
    fwd: torch.Tensor
    inv: Optional[torch.Tensor]
    fwd_coarse: torch.Tensor
    inv_coarse: Optional[torch.Tensor]
    pass1_fwd: Optional[torch.Tensor]
    pass1_inv: Optional[torch.Tensor]
    parts: list
    fields: Any
    stage_metrics: Optional[dict] = None
    det_s: Optional[torch.Tensor] = None
    det_e: Optional[torch.Tensor] = None


def stage_val_lattice(images, grid, patch_size, margin, n_patches=STG.STAGE_VAL_PATCHES):
    """The fixed validation lattices of the stage keys (design 5.2) as voxel indices:
    (inner [P k^3, 3] long, enlarged [P k'^3, 3] long, patch_shape, enl_shape) from
    `PatchSampler(grid, n_patches, k, h, fg_mask, 1.0, seed 0, align "voxel", margin).sample_stage(0)`,
    fg_mask = voxels where >= 50 % of the group's images are > 0 (uniform centres if there is none)."""
    imgs = images[:, 0] if images.dim() == 5 else images
    n = int(imgs.shape[0])
    mask = ((imgs > 0).sum(0) * 2 >= n).cpu()
    sampler = PatchSampler(grid, n_patches, int(patch_size), float(grid.spacing[0]),
                           mask if bool(mask.any()) else None, 1.0, 0, align="voxel", margin=int(margin))
    x, ps, x_enl, es = sampler.sample_stage(0)

    def vox(p):
        return torch.round(mm_to_vox(p.double(), grid)).long()
    return vox(x), vox(x_enl), ps, es


def _stage_lattice_metrics(sf, s_all, lattice):
    """stage_disp_mm / stage_lattice_err_mm of one group: s_all [N, P k^3, 3] the dense s_i at the
    inner nodes, the lattice integration of the dense w_i at the enlarged nodes."""
    inner, enl, ps, es = lattice
    p, k, k2 = int(ps[0]), int(ps[1]), int(es[1])
    e_m = (k2 - k) // 2
    h = float(sf.grid.spacing[0])
    err = 0.0
    for i in range(sf.n):
        w = sf.velocity(i)
        wl = w[enl[:, 0], enl[:, 1], enl[:, 2]].reshape(p, k2, k2, k2, 3).permute(0, 4, 1, 2, 3)
        s_lat, _ = STG.lattice_exp(wl, h, sf.steps)
        s_in = s_lat[:, :, e_m:e_m + k, e_m:e_m + k, e_m:e_m + k].permute(0, 2, 3, 4, 1).reshape(p * k ** 3, 3)
        err = max(err, float((s_in.float() - s_all[i]).abs().max()))
    disp = float(torch.linalg.vector_norm(s_all, dim=-1).mean())
    return {"stage_disp_mm": disp, "stage_lattice_err_mm": err}


def stage_dense_fields(model, images, grid, device, point_chunk=131072, subject_chunk=None, encoder_chunk=None,
                       cascade=None, inverses=False, lattice=None, stage_dets=False):
    """Dense fields of an implicit-stage model for a group images [N, 1, X, Y, Z] on ``device``
    (no grad; the caller sets eval mode) as a `StageDense` (design 5.2):

    * coarse: single pass ``feats1 = model.encode(images, chunk=encoder_chunk)``, fwd_c from
      `fields.dense_maps`, inv_c = exp(-v_i) by ``deformation.invert``; cascade
      `CascadeRuntime.dense_fields(..., keep_feats1=True)` (composed fwd / inv, per-pass parts, and the
      features of the stage's feature pass: pass 1, or pass 2 with ``stage_features`` "pass2");
    * stage: ``model.stage.dense_fields(feats1, lookup, ...)`` with lookup =
      ``model.stage.lookup_displacements(fwd_c, parts)`` (fwd_c itself for pass 1, d_2 for pass 2 of a K 2
      cascade; stage-pass2-features design 5.2), per subject (s_i, e_i) = ``StageFields.pair(i)``,
      fwd_i = `stage.compose_forward(s_i, parts_i)` (training's association), inv_i = compose_mm(inv_c_i, e_i).
    ``lattice`` (`stage_val_lattice`): also compute ``stage_metrics`` from the same pairs.
    ``stage_dets`` (stage-inverse-fold design 3.4): also keep det_s / det_e, the dense det J of the
    same pairs (`fields.jacobian_det_grid` of s_i / e_i in voxels, the ``fold_pct`` rule).
    ValueError for pass-2 features without a recursive ``cascade``."""
    grid = grid if grid is not None else model.grid
    device = torch.device(device)
    if cascade is None and model.stage.feature_pass > 1:
        raise ValueError("stage_features pass%d needs a recursive cascade (cascade=CascadeRuntime('recursive', ...))"
                         % model.stage.feature_pass)
    with torch.no_grad():
        p1f = p1i = None
        if cascade is not None:
            cf = cascade.dense_fields(images, encoder_chunk=encoder_chunk, point_chunk=point_chunk,
                                      subject_chunk=subject_chunk, inverses=inverses, device=device, keep_feats1=True)
            feats1, fwd_c, inv_c, parts = cf.feats1, cf.fwd, cf.inv, cf.parts
            p1f, p1i = cf.pass1_fwd, cf.pass1_inv
            del cf
        else:
            feats1 = model.encode(images, chunk=encoder_chunk)
            fwd_c, reg = FL.dense_maps(model, feats1, grid, point_chunk, subject_chunk, device=device, with_parts=True)
            inv_c = None
            if inverses:
                inv_c = torch.empty_like(fwd_c)
                for i in range(int(fwd_c.shape[0])):
                    inv_c[i], _ = model.deformation.invert(feats1, i, fwd_c[i], None if reg is None else reg[i],
                                                           grid, INVERT_ITERS, INVERT_TOL, mask=images[i, 0] > 0)
            del reg
            parts = [fwd_c]
        lookup = model.stage.lookup_displacements(fwd_c, parts, device)
        sf = model.stage.dense_fields(feats1, lookup, device, subject_chunk=subject_chunk, point_chunk=point_chunk)
        del feats1, lookup
        n = int(fwd_c.shape[0])
        fwd = torch.empty_like(fwd_c)
        inv = torch.empty_like(fwd_c) if inverses else None
        s_lat = None
        if lattice is not None:
            inner = lattice[0].to(device)
            s_lat = torch.empty((n, int(inner.shape[0]), 3), dtype=torch.float32, device=device)
        det_s = det_e = None
        if stage_dets:
            sp = torch.tensor(grid.spacing, dtype=torch.float32, device=device)
            det_s = torch.empty((n,) + tuple(grid.shape), dtype=torch.float32, device=device)
            det_e = torch.empty_like(det_s)
        for i in range(n):
            s_i, e_i = sf.pair(i)
            fwd[i] = STG.compose_forward(s_i, [d[i] for d in parts], grid)
            if inverses:
                inv[i] = RC.compose_mm(inv_c[i], e_i, grid)
            if s_lat is not None:
                s_lat[i] = s_i[inner[:, 0], inner[:, 1], inner[:, 2]]
            if stage_dets:
                det_s[i] = FL.jacobian_det_grid(s_i / sp)
                det_e[i] = FL.jacobian_det_grid(e_i / sp)
            del s_i, e_i
        metrics = None
        if lattice is not None:
            metrics = _stage_lattice_metrics(sf, s_lat, (inner, lattice[1].to(device), lattice[2], lattice[3]))
    return StageDense(fwd, inv, fwd_c, inv_c, p1f, p1i, parts, sf, metrics, det_s, det_e)


def stage_fold_metrics(images, fwd, det_s, det_e, grid):
    """The opt-in stage fold keys of one group (stage-inverse-fold design 3.4): from det_s / det_e [N, X, Y, Z]
    (`StageDense`, det J of id + s_i and id + e_i), over the atlas mask of the final forward fields fwd
    [N, X, Y, Z, 3] mm (the `group_metrics` expression: voxels where >= 50 % of the warped images are > 0):
    stage_fold_pct / stage_inv_fold_pct (`fields.folding_pct`) and stage_neardet_pct / stage_inv_neardet_pct
    (det <= the ``neardet_pct`` threshold 0.3), each the NaN-skipping mean over subjects."""
    n = int(images.shape[0])
    imgs = images[:, 0] if images.dim() == 5 else images
    atlas_mask = (FL.warp_linear(imgs, fwd, grid) > 0).sum(0) * 2 >= n
    tau = NEARDET_TAUS["neardet_pct"]
    out = {}
    for key, det in (("stage", det_s), ("stage_inv", det_e)):
        out[key + "_fold_pct"] = _mean_finite([FL.folding_pct(det[i], atlas_mask) for i in range(n)])
        out[key + "_neardet_pct"] = _mean_finite([_pct_below(det[i], atlas_mask, tau) for i in range(n)])
    return out


def _validate_extended(model, groups, grid, device, ncc_window, n_classes, point_chunk, subject_chunk, encoder_chunk,
                       cascade, subject_pairs, table, stage_lattice_cfg=None, stage_folds=False):
    """`validate` with a cascade, subject-space pair keys, parcel keys and / or an implicit stage
    (module docstring)."""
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
    has_stage = getattr(model, "stage", None) is not None
    if has_stage:
        k_lat, e_lat = stage_lattice_cfg if stage_lattice_cfg is not None else (STG.STAGE_VAL_PATCH_SIZE,
                                                                                STG.DEFAULT_MARGIN)
        cache_coarse = bool(model.coarse_frozen)
        coarse = {m: [] for m in names}
        skeys = {"stage_disp_mm": [], "stage_lattice_err_mm": []}
        fkeys = {m: [] for m in STAGE_FOLD_METRICS}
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
            if has_stage:       # implicit stage (design 5.2): final, coarse and stage keys
                with torch.no_grad():
                    sd = stage_dense_fields(model, images, grid, device, point_chunk, subject_chunk, encoder_chunk,
                                            cascade, subject_pairs, lattice=stage_val_lattice(images, grid, k_lat,
                                                                                              e_lat),
                                            stage_dets=stage_folds)
                    res = _field_metrics(images, labels, parc, sd.fwd, sd.inv, grid, n_classes, ncc_window,
                                         subject_pairs, table)
                    cached = g.coarse if cache_coarse else None
                    if (cached is not None and cached["model"] is model
                            and all(m in cached["metrics"] for m in names)):
                        rc = cached["metrics"]
                    else:
                        rc = _field_metrics(images, labels, parc, sd.fwd_coarse, sd.inv_coarse, grid, n_classes,
                                            ncc_window, subject_pairs, table)
                        g.coarse = {"model": model, "metrics": rc} if cache_coarse else None
                    for m in names:
                        coarse[m].append(rc[m])
                    for key in skeys:
                        skeys[key].append(sd.stage_metrics[key])
                    if stage_folds:     # stage-inverse-fold design 3.4
                        sfm = stage_fold_metrics(images, sd.fwd, sd.det_s, sd.det_e, grid)
                        for key in STAGE_FOLD_METRICS:
                            fkeys[key].append(sfm[key])
                    if cascade is not None:
                        r1 = _field_metrics(images, labels, parc, sd.pass1_fwd, sd.pass1_inv, grid, n_classes,
                                            ncc_window, subject_pairs, table)
                        for m in names:
                            first[m].append(r1[m])
                    del sd
                del images, labels, parc
                for m in names:
                    per[m].append(res[m])
                    ident[m].append(g.identity[m])
                continue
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
        if has_stage:
            out["val/%s_coarse" % m] = sum(coarse[m]) / len(coarse[m]) if coarse[m] else float("nan")
    if has_stage:
        d, e = skeys["stage_disp_mm"], skeys["stage_lattice_err_mm"]
        out["val/stage_disp_mm"] = sum(d) / len(d) if d else float("nan")
        out["val/stage_lattice_err_mm"] = max(e) if e else float("nan")
        if stage_folds:
            for key in STAGE_FOLD_METRICS:
                v = fkeys[key]
                out["val/" + key] = sum(v) / len(v) if v else float("nan")
    return out


def validate(model, groups, grid=None, device=None, ncc_window=9, n_classes=19, point_chunk=131072,
             subject_chunk=None, encoder_chunk=None, cascade=None, subject_pairs=False, parcels=None,
             stage_lattice=None, stage_folds=False):
    """Dense validation metrics averaged over ``groups`` (list of `ValGroup`): {'val/<m>': v,
    'val/<m>_identity': v}. The model is put in eval mode and restored afterwards.
    ``cascade`` (`cascade.CascadeRuntime` of ``model``), ``subject_pairs`` and ``parcels`` (a
    `parcels.read_label_table` table; the groups need `attach_parcels`) add the opt-in keys of
    the module docstring; with the defaults only today's keys are computed, by today's code.
    Implicit-stage models always take the extended path (``_coarse`` and stage keys); ``stage_lattice``
    (k, E) sets the patch size and margin of the stage keys' lattices (None: STAGE_VAL_PATCH_SIZE,
    DEFAULT_MARGIN; ValueError for a model without a stage); ``stage_folds`` adds the STAGE_FOLD_METRICS
    keys (ValueError for a model without a stage)."""
    has_stage = getattr(model, "stage", None) is not None
    if stage_lattice is not None and not has_stage:
        raise ValueError("stage_lattice is only for models with an implicit stage")
    if stage_folds and not has_stage:
        raise ValueError("stage_folds is only for models with an implicit stage")
    if has_stage or cascade is not None or subject_pairs or parcels is not None:
        return _validate_extended(model, groups, grid, device, ncc_window, n_classes, point_chunk, subject_chunk,
                                  encoder_chunk, cascade, subject_pairs, parcels, stage_lattice, bool(stage_folds))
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
