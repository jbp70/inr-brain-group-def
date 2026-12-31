"""Group export in the MultiMorph layout (design 8): python -m inrgroup.predict --checkpoint CKPT
--processed-dir P --out O [options].

1. subjects by the evaluator's rules (dataio.find_subjects), images and labels from NIfTI; all
   subjects must share shape and affine (1e-3), the shape must equal the checkpoint's grid_shape
   and the spacing must be 1 mm, else exit 2;
2. feats = model.encode(images, chunk=--encoder-chunk, store_device=--store-device) (exact
   streaming over the whole group);
3. fwd = fields.dense_maps(..., with_parts=True) over chunks of template voxel centers, kept in
   host RAM (plus the dense residual r for svf_coarse); for svf_coarse,
   --svf-integration-grid / --svf-integration-steps choose where and with how many squarings the
   velocities are integrated (default: the coarse grid and the checkpoint's steps, as trained)
   and --svf-velocity-scale alpha multiplies the centred velocity before integration (svf_coarse
   without a residual only; default 1 = as trained);
   with --two-pass the group is registered once (`first_pass`: fwd1, inv1, trilinear moved
   images), the moved images are encoded again and the second pass is composed with the first
   (`TWO_PASS_CONVENTION`: fwd = T1_i o T2_i, inv = T2_i^-1 o T1_i^-1);
   with --recenter K > 0 the group mean m_0 of fwd (the composed fwd with --two-pass) and K
   re-centring rounds give one common psi = exp(-w) (`recenter`);
4. per subject on the device: inverse (DeformationModel.invert: the fixed point of the full field
   for centered_disp, (id + r)^-1 o exp(-v_i) for svf_coarse); with --recenter the written pair is
   fwd' = T_i o psi, inv' = psi^-1 o T_i^-1; moved image (trilinear) and moved labels (nearest,
   int32) of the written fwd by the evaluator's warp rules; atlas = mean of the moved images
   (float64 sum), atlas_seg = majority vote of the moved labels (ties to the smaller label);
5. files <out>/<subject_dir>_{fwd,inv,moved,moved_seg}.nii.gz, atlas.nii.gz, atlas_seg.nii.gz
   (subject affine, atomic writes) and predict.json last (the done marker; ``recenter``,
   ``svf_integration``, ``svf_velocity_scale`` and ``two_pass`` record the settings and the
   centrality before / after). A rerun with an
   existing predict.json exits 0 without work unless --overwrite.

Cascade checkpoints (``cascade`` key, inrgroup.cascade) are detected from the checkpoint: stage 1
(the embedded frozen stage, or the shared model) runs through `first_pass`, stages 2..K-1 through
`next_pass` and stage K through `export_group(..., prior=...)`, so --recenter acts once on the
composed fields and the svf integration flags apply to every stage; --two-pass,
--svf-velocity-scale != 1 and --svf-integration-steps 0 exit 2, as does a missing or corrupt
embedded frozen stage. predict.json then also holds ``cascade`` (absent for plain checkpoints).

Implicit-stage checkpoints (``model_config.implicit_stage``, inrgroup.stage; single pass or a
recursive cascade, also with --cascade-passes K) keep the features of the stage's feature pass with
the feature heads (``model_config.stage_features``: pass 1 by default, pass 2 for "pass2"; every
other pass is encoded without them), form the coarse fields as above and refine them in
`export_group(..., stage=stage.StageExport(...))`: T_i = phi_i o exp(w_i), inverse
exp(-w_i) o phi_i^-1, with --recenter planned from the final fields. --two-pass,
--svf-velocity-scale != 1, --svf-integration-steps 0 and --stream-export exit 2 before anything
is written, and so does a "pass2" checkpoint without its recursive cascade record. predict.json
``stage`` holds the stage record (null for every other checkpoint).

--stream-export (svf_coarse without a residual: plain, --two-pass, cascades) runs
`inrgroup.stream_export.export_streamed` instead of steps 2-5: the same files and statistics at
the same settings, with memory bounded per subject chunk (--field-chunk) and background NIfTI
writes (--write-workers); predict.json then also holds ``stream``. With --store-device cpu the
GPU peak does not depend on N; --spill-dir DIR (cpu store) also keeps the images, velocities and
encoder store in memory-mapped files under DIR, so the anonymous host memory does not either.

Fields are [X, Y, Z, 3] float32 displacements in mm, convention
'--components xyz --signs +++ --units mm' of the sibling evaluator (python -m evaluation).
"""
import argparse
import json
import logging
import math
import os
import sys
import time
import types
from dataclasses import asdict, dataclass, field
from typing import Any, Optional

import numpy as np
import torch

from . import cascade as CC
from . import compat
from . import fields as FL
from . import recenter as RC
from . import stage as STG
from .coords import Grid
from .dataio import find_subjects
from .encoder import GroupFeatures
from .model import ModelConfig, build_model
from .train import git_sha

log = logging.getLogger("inrgroup.predict")

CONVENTION = "--components xyz --signs +++ --units mm"
DONE_NAME = "predict.json"
EXIT_BAD_INPUT = 2
GRID_ATOL = 1e-3
TWO_PASS_CONVENTION = (
    "pass 2 registers the pass-1 moved images (trilinear, pass-1 template space) with the same model; "
    "fwd_i = T1_i o T2_i, u(x) = u2(x) + u1(x + u2(x)); inv_i = T2_i^-1 o T1_i^-1, e(y) = e1(y) + e2(y + e1(y)) "
    "(e1, e2 the per-pass inverses of the deformation model); compositions trilinear with border clamping on the "
    "template grid; --recenter acts once on the composed fields (pass 1 is not re-centred); the svf integration "
    "settings apply to both passes; moved images / labels and the atlas come from one warp of the original "
    "image / labels through the composed fwd")


@dataclass
class ExportOptions:
    """Settings of `export_group` (the CLI flags of the same names)."""
    point_chunk: int = 131072
    subject_chunk: int = 32
    inverse_iters: int = 50
    inverse_tol: float = 1e-4
    device: str = "cuda"
    vote_slab: int = 8          # x-slices per majority-vote slab on the device
    recenter: int = 0           # post-hoc group re-centring rounds (0 = off)


class GridError(ValueError):
    """The input subjects are not on the model's template grid."""


# ------------------------------------------------------------------ I/O
def write_nifti(path, array, affine):
    """Atomic NIfTI write: a temporary name in the same directory, then os.replace."""
    import nibabel as nib
    path = str(path)
    d, base = os.path.split(path)
    stem = base[:-7] if base.endswith(".nii.gz") else os.path.splitext(base)[0]
    ext = ".nii.gz" if base.endswith(".nii.gz") else os.path.splitext(base)[1]
    tmp = os.path.join(d, ".%s.tmp%d%s" % (stem, os.getpid(), ext))
    try:
        nib.save(nib.Nifti1Image(np.asarray(array), np.asarray(affine, np.float64)), tmp)
        os.replace(tmp, path)
    finally:
        if os.path.exists(tmp):
            os.remove(tmp)
    return path


def _write_json(obj, path):
    tmp = path + ".tmp%d" % os.getpid()
    with open(tmp, "w") as f:
        json.dump(obj, f, indent=1, sort_keys=True)
    os.replace(tmp, path)


def spacing_of(affine):
    """Voxel spacing (column norms of the affine's 3x3 part)."""
    a = np.asarray(affine, np.float64)[:3, :3]
    return tuple(float(v) for v in np.sqrt((a ** 2).sum(axis=0)))


def load_group(subjects, grid_shape=None, spacing=1.0):
    """images float32 [N, X, Y, Z], labels int32 [N, X, Y, Z], affine (4x4) of the subjects.

    Raises GridError if a volume is off the first image's grid (shape, affine within 1e-3), the
    shape differs from ``grid_shape`` or the spacing from ``spacing`` (1e-3)."""
    import nibabel as nib
    ref = nib.load(subjects[0]["image"])
    shape = tuple(int(v) for v in ref.shape[:3])
    aff = np.asarray(ref.affine, np.float64)
    if grid_shape is not None and shape != tuple(int(v) for v in grid_shape):
        raise GridError("image grid %s differs from the checkpoint's grid_shape %s" % (shape, tuple(grid_shape)))
    sp = spacing_of(aff)
    want = (float(spacing),) * 3 if isinstance(spacing, (int, float)) else tuple(float(v) for v in spacing)
    if not np.allclose(sp, want, atol=GRID_ATOL):
        raise GridError("image spacing %s differs from %s mm" % (sp, want))
    n = len(subjects)
    images = np.empty((n,) + shape, np.float32)
    labels = np.empty((n,) + shape, np.int32)
    for k, s in enumerate(subjects):
        for what, key in (("image", "image"), ("labels", "labels")):
            x = nib.load(s[key])
            if tuple(x.shape[:3]) != shape or not np.allclose(x.affine, aff, atol=GRID_ATOL):
                raise GridError("%s of %s is not on the common grid %s" % (what, s["subject"], shape))
            arr = np.asanyarray(x.dataobj).reshape(shape)
            if key == "image":
                images[k] = arr.astype(np.float32)
            else:
                if arr.size and (float(arr.min()) < np.iinfo(np.int32).min or float(arr.max()) > np.iinfo(np.int32).max):
                    raise GridError("labels of %s do not fit int32" % s["subject"])
                labels[k] = np.rint(arr).astype(np.int32)
    return images, labels, aff


def load_images_checked(subjects, grid_shape=None, spacing=1.0, alloc=None):
    """images float32 [N, X, Y, Z] and the affine of the subjects, with `load_group`'s grid rules
    for the images (the first image defines shape and affine; ``grid_shape`` / ``spacing``
    checks); the label files are only checked from their headers (shape, affine within 1e-3,
    no data read; `read_labels` reads them later). ``alloc(shape)`` (optional) returns the float32
    array to fill (e.g. `stream.SpillDir.array`; default np.empty). Raises GridError."""
    import nibabel as nib
    ref = nib.load(subjects[0]["image"])
    shape = tuple(int(v) for v in ref.shape[:3])
    aff = np.asarray(ref.affine, np.float64)
    if grid_shape is not None and shape != tuple(int(v) for v in grid_shape):
        raise GridError("image grid %s differs from the checkpoint's grid_shape %s" % (shape, tuple(grid_shape)))
    sp = spacing_of(aff)
    want = (float(spacing),) * 3 if isinstance(spacing, (int, float)) else tuple(float(v) for v in spacing)
    if not np.allclose(sp, want, atol=GRID_ATOL):
        raise GridError("image spacing %s differs from %s mm" % (sp, want))
    full = (len(subjects),) + shape
    images = np.empty(full, np.float32) if alloc is None else alloc(full)
    for k, s in enumerate(subjects):
        for what, key in (("image", "image"), ("labels", "labels")):
            x = nib.load(s[key])
            if tuple(x.shape[:3]) != shape or not np.allclose(x.affine, aff, atol=GRID_ATOL):
                raise GridError("%s of %s is not on the common grid %s" % (what, s["subject"], shape))
            if key == "image":
                images[k] = np.asanyarray(x.dataobj).reshape(shape).astype(np.float32)
    return images, aff


def read_labels(subject, shape, affine):
    """Labels int32 [X, Y, Z] of one subject (dict with 'labels' and 'subject') with `load_group`'s
    label rules (common grid ``shape`` / ``affine`` within 1e-3, int32 range, rounded). Raises
    GridError."""
    import nibabel as nib
    shape = tuple(int(v) for v in shape)
    x = nib.load(subject["labels"])
    if tuple(x.shape[:3]) != shape or not np.allclose(x.affine, affine, atol=GRID_ATOL):
        raise GridError("labels of %s is not on the common grid %s" % (subject["subject"], shape))
    arr = np.asanyarray(x.dataobj).reshape(shape)
    if arr.size and (float(arr.min()) < np.iinfo(np.int32).min or float(arr.max()) > np.iinfo(np.int32).max):
        raise GridError("labels of %s do not fit int32" % subject["subject"])
    return np.rint(arr).astype(np.int32)


# ------------------------------------------------------------------ export
def _majority_vote_slabs(labels, device, slab):
    """Majority vote of labels int32 [N, X, Y, Z] (CPU tensor) in x-slabs on ``device``."""
    out = torch.empty(labels.shape[1:], dtype=labels.dtype)
    step = max(1, int(slab))
    for x0 in range(0, labels.shape[1], step):
        sub = labels[:, x0:x0 + step].to(device)
        out[x0:x0 + step] = FL.majority_vote(sub).cpu()
        del sub
    return out


def _nonfinite(t):
    return int((~torch.isfinite(t)).sum())


def _plan_recenter(deformation, fwd, grid, device, rounds):
    """(plan or None, partial ``recenter`` record) for ``rounds`` >= 1 re-centring rounds of the
    dense forward fields fwd [N, X, Y, Z, 3] (host); None (and status skipped_nonfinite) if the
    group mean is not finite."""
    t = time.time()
    m0 = RC.group_mean(fwd, device)
    return _plan_from_mean(deformation, m0, grid, device, rounds, t)


def _plan_from_mean(deformation, m0, grid, device, rounds, t):
    """`_plan_recenter` from the group mean m0 [X, Y, Z, 3] float64 (``t``: the start time for
    the log and ``plan_s``)."""
    if not bool(torch.isfinite(m0).all()):
        log.warning("re-centring skipped: the group mean of the forward fields is not finite")
        return None, {"rounds": rounds, "status": "skipped_nonfinite"}
    if getattr(deformation, "exact_center", False):
        log.info("deformation %s is centred exactly: re-centring only resamples the fields",
                 getattr(deformation, "name", None))
    plan = RC.plan_recentering(m0.float(), grid, rounds)
    del m0
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    cen = [RC.centrality(m) for m in plan.means]
    log.info("re-centring %d rounds: centrality (all voxels) mean %.4g / max %.4g mm before, predicted %.4g / %.4g mm "
             "after (%.1f s)", rounds, cen[0]["mean_mm"], cen[0]["max_mm"], cen[-1]["mean_mm"], cen[-1]["max_mm"],
             time.time() - t)
    return plan, {"rounds": rounds, "plan_s": time.time() - t}


def _inverse_summary(per_subject):
    """Summary of per-subject inverse stats (residual_*, nonconverged_frac, iters, converged)."""
    def _agg(key, fn):
        v = [p[key] for p in per_subject if p[key] is not None and math.isfinite(p[key])]
        return fn(v) if v else float("nan")

    return {"residual_mean_mm": _agg("residual_mean_mm", lambda v: float(np.mean(v))),
            "residual_max_mm": _agg("residual_max_mm", max),
            "nonconverged_frac_max": _agg("nonconverged_frac", max),
            "nonconverged_frac_mean": _agg("nonconverged_frac", lambda v: float(np.mean(v))),
            "iters_max": max(p["iters"] for p in per_subject),
            "n_not_converged": int(sum(not p["converged"] for p in per_subject))}


def _export_device(opt):
    device = torch.device(opt.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        log.warning("CUDA is not available: export runs on cpu")
        device = torch.device("cpu")
    return device


@dataclass
class FirstPass:
    """Pass 1 of --two-pass (`first_pass`), host tensors: ``fwd`` / ``inv`` [N, X, Y, Z, 3]
    float32 mm (fwd1_i on the template grid, inv1_i on subject i's grid), ``moved`` [N, X, Y, Z]
    float32 (image i pulled through fwd1_i, trilinear: the pass-2 input) and ``record`` (the
    ``two_pass`` record: pass-1 inverse stats, non-finite counts, timing, GPU peak).
    `export_group(..., prior=...)` overwrites ``fwd`` with the composed fields.

    Cascades with K >= 3 passes fold passes 2..K-1 in with `next_pass`: ``fwd`` / ``inv`` /
    ``moved`` then hold the composition of passes 1..k and ``passes`` the records of passes
    2..k (same layout as ``record``); empty for --two-pass and K = 2. ``parts`` (K >= 3 only,
    `first_pass(keep_parts=True)`): the per-pass dense forward fields d_1..d_k [N, X, Y, Z, 3]
    (host), so that the forward composition uses the exact association of training and
    validation (`compose_exact`, cascade.py module docstring) instead of resampling the composed
    field; empty for --two-pass and K = 2, where both associations are the same compose_mm(d2, d1).
    ``stage_feats`` (`_cascade_passes` of an implicit-stage cascade with pass-2 features): the feature
    heads of pass 2 (`encoder.GroupFeatures` without the velocity) until the caller hands them to the
    `stage.StageExport`; None otherwise."""
    fwd: torch.Tensor
    inv: torch.Tensor
    moved: torch.Tensor
    record: dict
    passes: list = field(default_factory=list)
    parts: list = field(default_factory=list)
    stage_feats: Optional[Any] = None


def compose_exact(d_k, parts, i, grid, device):
    """fwd_{1..k} of subject ``i`` = compose_mm(... compose_mm(compose_mm(d_k, d_{k-1}), d_{k-2}) ..., d_1)
    for the pass-k field ``d_k`` [X, Y, Z, 3] (on ``device``) and the per-pass fields ``parts`` =
    [d_1, ..., d_{k-1}] (each [N, X, Y, Z, 3], host): only per-pass fields are sampled, as in
    `cascade.CascadeRuntime.dense_fields`."""
    c = d_k
    for j in range(len(parts) - 1, -1, -1):
        c = RC.compose_mm(c, parts[j][i].to(device), grid)
    return c


def first_pass(deformation, feats, images, grid, options=None, keep_parts=False):
    """Pass 1 of a two-pass prediction: dense fields, per-subject inverses (the deformation's
    ``invert``, mask image > 0) and trilinear moved images of one group, kept in host RAM; no
    re-centring, nothing written. ``keep_parts`` (cascades with K >= 3): also keep a copy of the
    pass-1 forward fields in ``parts`` (`FirstPass`). Returns a `FirstPass`."""
    opt = options or ExportOptions()
    grid = grid if isinstance(grid, Grid) else Grid(tuple(grid))
    device = _export_device(opt)
    images = torch.as_tensor(np.asarray(images, np.float32))
    n = int(feats.n_subjects)
    if tuple(images.shape) != (n,) + grid.shape:
        raise ValueError("images %s do not match %d subjects on %s" % (tuple(images.shape), n, grid.shape))
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    timing = {}
    t0 = time.time()
    fwd, reg = FL.dense_maps(types.SimpleNamespace(deformation=deformation), feats, grid,
                             point_chunk=opt.point_chunk, subject_chunk=opt.subject_chunk, device=device,
                             out_device="cpu", with_parts=True)
    timing["dense_maps_s"] = time.time() - t0
    inv_all = torch.empty_like(fwd)
    moved_all = torch.empty(images.shape, dtype=torch.float32)
    per = []
    nonfinite = {"fwd": 0, "inv": 0, "moved": 0}
    t_inv = t_warp = 0.0
    for i in range(n):
        t = time.time()
        f = fwd[i].to(device)
        img = images[i].to(device)
        reg_i = None if reg is None else reg[i].to(device)
        inv, st = deformation.invert(feats, i, f, reg_i, grid, opt.inverse_iters, opt.inverse_tol, mask=img > 0)
        inv_all[i] = inv.float().cpu()
        del reg_i
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        t_inv += time.time() - t
        t = time.time()
        moved = FL.warp_linear(img[None], f[None], grid)[0]
        moved_all[i] = moved.cpu()
        t_warp += time.time() - t
        nonfinite["fwd"] += _nonfinite(f)
        nonfinite["inv"] += _nonfinite(inv)
        nonfinite["moved"] += _nonfinite(moved)
        per.append(dict(st, index=i))
        log.info("pass 1, subject %d: inverse %d iters, residual mean %.4f / max %.4f mm", i, st["iters"],
                 st["residual_mean_mm"], st["residual_max_mm"])
        del f, img, inv, moved
    del reg
    timing.update(inverse_s=t_inv, warp_s=t_warp)
    record = {"inverse": {"per_subject": per, "summary": _inverse_summary(per)}, "nonfinite": nonfinite,
              "timing_s": timing, "gpu_peak": compat.gpu_memory_stats(device)}
    log.info("pass 1 of %d subjects: dense maps %.1f s, inverse %.1f s, warp %.1f s", n, timing["dense_maps_s"],
             t_inv, t_warp)
    return FirstPass(fwd, inv_all, moved_all, record, parts=[fwd.clone()] if keep_parts else [])


def next_pass(deformation, feats, prior, images, grid, options=None, encode_s=None):
    """Pass k (2 <= k <= K - 1) of a cascade prediction, folded into ``prior`` (a `FirstPass`
    of passes 1..k-1, host tensors, updated in place): ``feats`` encode ``prior.moved``; dense
    fields d_k and per-subject inverses e_k (the deformation's ``invert``, mask: the pass-(k-1)
    moved image > 0); then fwd = `compose_exact`(d_k, prior.parts) (with ``prior.parts``, which
    then gains d_k; else compose_mm(d_k, fwd)), inv = compose_mm(inv, e_k) and moved =
    warp_linear(original image, composed fwd). The pass-k record (layout of `first_pass`'s:
    inverse stats of e_k, non-finite counts of d_k / e_k / the new moved image, timing with
    ``encode_s`` as given by the caller, GPU peak) is appended to ``prior.passes`` and returned.
    No re-centring, nothing written."""
    opt = options or ExportOptions()
    grid = grid if isinstance(grid, Grid) else Grid(tuple(grid))
    device = _export_device(opt)
    images = torch.as_tensor(np.asarray(images, np.float32))
    n = int(feats.n_subjects)
    k = len(prior.passes) + 2
    if tuple(images.shape) != (n,) + grid.shape:
        raise ValueError("images %s do not match %d subjects on %s" % (tuple(images.shape), n, grid.shape))
    if tuple(prior.fwd.shape) != (n,) + grid.shape + (3,) or tuple(prior.inv.shape) != tuple(prior.fwd.shape) \
            or tuple(prior.moved.shape) != tuple(images.shape):
        raise ValueError("passes 1..%d %s / %s / %s do not match the group %s" % (
            k - 1, tuple(prior.fwd.shape), tuple(prior.inv.shape), tuple(prior.moved.shape), tuple(images.shape)))
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    timing = {"encode_s": encode_s}
    t0 = time.time()
    fwd, reg = FL.dense_maps(types.SimpleNamespace(deformation=deformation), feats, grid,
                             point_chunk=opt.point_chunk, subject_chunk=opt.subject_chunk, device=device,
                             out_device="cpu", with_parts=True)
    timing["dense_maps_s"] = time.time() - t0
    per = []
    nonfinite = {"fwd": 0, "inv": 0, "moved": 0}
    t_inv = t_comp = t_warp = 0.0
    for i in range(n):
        t = time.time()
        f = fwd[i].to(device)
        reg_i = None if reg is None else reg[i].to(device)
        inv, st = deformation.invert(feats, i, f, reg_i, grid, opt.inverse_iters, opt.inverse_tol,
                                     mask=prior.moved[i].to(device) > 0)
        del reg_i
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        t_inv += time.time() - t
        t = time.time()
        if prior.parts:
            comp = compose_exact(f, prior.parts, i, grid, device)
        else:
            comp = RC.compose_mm(f, prior.fwd[i].to(device), grid)
        prior.fwd[i] = comp.cpu()
        prior.inv[i] = RC.compose_mm(prior.inv[i].to(device), inv, grid).cpu()
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        t_comp += time.time() - t
        t = time.time()
        moved = FL.warp_linear(images[i].to(device)[None], comp[None], grid)[0]
        prior.moved[i] = moved.cpu()
        t_warp += time.time() - t
        nonfinite["fwd"] += _nonfinite(f)
        nonfinite["inv"] += _nonfinite(inv)
        nonfinite["moved"] += _nonfinite(moved)
        per.append(dict(st, index=i))
        log.info("pass %d, subject %d: inverse %d iters, residual mean %.4f / max %.4f mm", k, i, st["iters"],
                 st["residual_mean_mm"], st["residual_max_mm"])
        del f, inv, comp, moved
    if prior.parts:
        prior.parts.append(fwd)         # d_k for the exact association of the later passes
    del fwd, reg
    timing.update(compose_s=t_comp, inverse_s=t_inv, warp_s=t_warp)
    record = {"inverse": {"per_subject": per, "summary": _inverse_summary(per)}, "nonfinite": nonfinite,
              "timing_s": timing, "gpu_peak": compat.gpu_memory_stats(device)}
    prior.passes.append(record)
    log.info("pass %d of %d subjects: dense maps %.1f s, inverse %.1f s, compose %.1f s, warp %.1f s", k, n,
             timing["dense_maps_s"], t_inv, t_comp, t_warp)
    return record


def export_group(deformation, feats, subjects, images, labels, affine, grid, out, options=None, meta=None,
                 prior=None, stage=None):
    """Dense fields, inverses, moved images / labels and the group atlas of one group, written to
    ``out`` in the MultiMorph layout; predict.json (``meta`` + export record) is written last.

    ``deformation``: a `deformation.DeformationModel` (``displacements`` / ``forward_parts`` and
    ``invert``) evaluated with ``feats`` (its `encoder.GroupFeatures`); ``subjects``: dicts with 'dir' (and 'subject');
    ``images`` float32 / ``labels`` int [N, X, Y, Z] (numpy or CPU tensors) on ``grid``;
    ``affine``: the subjects' affine. ``prior``: a `FirstPass` of the same subjects; then
    ``feats`` encode its moved images (pass 2) and the written pair is the composition
    (`TWO_PASS_CONVENTION`; ``prior.fwd`` is overwritten with the composed forward fields).
    For a cascade ``prior`` holds passes 1..K-1 (`next_pass`) and ``feats`` encode pass K; the
    per-subject keys pass<k>_residual_mean_mm / _max_mm / _nonconverged_frac cover k = 1..K.

    ``stage``: a `stage.StageExport` of an implicit-stage model (implicit-group-stage design 5.3;
    None = no stage). Its dense fields are prepared from the coarse forward fields (``fwd``, or
    the composed ``prior.fwd`` of a cascade, whose ``prior.parts`` then hold d_1..d_K-1) and the
    per-pass fields [d_1, ..., d_K] (the lookup positions of pass-2 features); the
    written pair is T_i = phi_i o exp(w_i), fwd_i = `stage.compose_forward`(s_i, [d_1, ..., d_K])
    (training's association), inv_i = compose_mm(coarse inv_i, e_i); --recenter plans from the group
    mean of these final forward fields. Per-subject keys coarse_residual_* (coarse pair),
    stage_residual_* (stage pair over the coarsely moved image > 0) and residual_* (final pair).
    Returns the predict.json record."""
    opt = options or ExportOptions()
    grid = grid if isinstance(grid, Grid) else Grid(tuple(grid))
    device = _export_device(opt)
    n = len(subjects)
    images = torch.as_tensor(np.asarray(images, np.float32))
    labels = torch.as_tensor(np.asarray(labels).astype(np.int32, copy=False))
    if tuple(images.shape) != (n,) + grid.shape or tuple(labels.shape) != (n,) + grid.shape:
        raise ValueError("images %s / labels %s do not match %d subjects on %s" % (
            tuple(images.shape), tuple(labels.shape), n, grid.shape))
    os.makedirs(out, exist_ok=True)
    done = os.path.join(out, DONE_NAME)
    if os.path.exists(done):
        os.remove(done)                 # the done marker is rewritten last
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    timing = {}
    t0 = time.time()
    fwd, reg = FL.dense_maps(types.SimpleNamespace(deformation=deformation), feats, grid,
                             point_chunk=opt.point_chunk, subject_chunk=opt.subject_chunk, device=device,
                             out_device="cpu", with_parts=True)
    timing["dense_maps_s"] = time.time() - t0
    log.info("dense maps of %d subjects on %s: %.1f s", n, grid.shape, timing["dense_maps_s"])

    comp = fwd
    compose_s = None
    if prior is not None:  # T_i = T1_i o T2_i: u = u2 + u1 o (id + u2), stored in prior.fwd
        if tuple(prior.fwd.shape) != tuple(fwd.shape) or tuple(prior.inv.shape) != tuple(fwd.shape) \
                or tuple(prior.moved.shape) != tuple(images.shape):
            raise ValueError("first pass %s / %s / %s does not match the group %s" % (
                tuple(prior.fwd.shape), tuple(prior.inv.shape), tuple(prior.moved.shape), tuple(fwd.shape)))
        t = time.time()
        for i in range(n):
            if prior.parts:     # K >= 3: exact association over the per-pass fields (training / validation rule)
                prior.fwd[i] = compose_exact(fwd[i].to(device), prior.parts, i, grid, device).cpu()
            else:
                prior.fwd[i] = RC.compose_mm(fwd[i].to(device), prior.fwd[i].to(device), grid).cpu()
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        compose_s = time.time() - t
        comp = prior.fwd
        log.info("two-pass: composed %d forward fields (%.1f s)", n, compose_s)

    if stage is not None:
        if prior is not None and not prior.parts:
            raise ValueError("the implicit stage needs the per-pass fields of the prior passes "
                             "(first_pass(keep_parts=True))")
        # [d_1, ..., d_K] (host): the lookup positions of the stage's feature pass (stage-pass2-features design 5.3)
        stage.prepare(comp, ([] if prior is None else list(prior.parts)) + [fwd])

    def stage_parts(i):     # [d_1, ..., d_K] of subject i on the device (single pass [d])
        head = [] if prior is None else [p[i].to(device) for p in prior.parts]
        return head + [fwd[i].to(device)]

    rc, rc_rec = None, {"rounds": 0}
    if int(opt.recenter) > 0:
        if stage is None:
            rc, rc_rec = _plan_recenter(deformation, comp, grid, device, int(opt.recenter))
        else:   # m0 = group mean of the FINAL forward fields (float64 sum, subject by subject)
            t = time.time()
            m0 = torch.zeros(grid.shape + (3,), dtype=torch.float64, device=device)
            for i in range(n):
                s_i, _ = stage.pair(i)
                m0 += STG.compose_forward(s_i, stage_parts(i), grid).to(dtype=torch.float64)
                del s_i
            rc, rc_rec = _plan_from_mean(deformation, m0 / n, grid, device, int(opt.recenter), t)
            del m0
        if rc is not None:
            written_sum = torch.zeros(grid.shape + (3,), dtype=torch.float64, device=device)
            count = torch.zeros(grid.shape, dtype=torch.int32, device=device)
    t_inv = t_warp = t_write = t_rc = 0.0
    atlas_sum = torch.zeros(grid.shape, dtype=torch.float64, device=device)
    moved_seg_all = torch.empty(labels.shape, dtype=torch.int32)
    per_subject = []
    nonfinite = {"fwd": 0, "inv": 0}
    for i, s in enumerate(subjects):
        t = time.time()
        f = fwd[i].to(device)
        img = images[i].to(device)
        lab = labels[i].to(device)
        reg_i = None if reg is None else reg[i].to(device)
        if prior is None:
            inv, st = deformation.invert(feats, i, f, reg_i, grid, opt.inverse_iters, opt.inverse_tol, mask=img > 0)
        else:  # e2 on the pass-1 template grid (mask: pass-1 moved image > 0), then e = e1 + e2 o (id + e1)
            inv, st = deformation.invert(feats, i, f, reg_i, grid, opt.inverse_iters, opt.inverse_tol,
                                         mask=prior.moved[i].to(device) > 0)
            pk = [(k, r["inverse"]["per_subject"][i]) for k, r in enumerate([prior.record] + prior.passes, 1)]
            f = comp[i].to(device)
            inv = RC.compose_mm(prior.inv[i].to(device), inv, grid)
            st = dict(st, **{"pass%d_%s" % (k, key): src[key] for k, src in pk + [(len(pk) + 1, st)]
                             for key in ("residual_mean_mm", "residual_max_mm", "nonconverged_frac")})
            st.update(RC.pair_residual_stats(f, inv, grid, mask=img > 0))
        del reg_i
        if stage is not None:   # T_i = phi_i o exp(w_i), T_i^-1 = exp(-w_i) o phi_i^-1 (f, inv: the coarse pair)
            st = dict(st, coarse_residual_mean_mm=st["residual_mean_mm"], coarse_residual_max_mm=st["residual_max_mm"])
            s_i, e_i = stage.pair(i)
            sres = RC.pair_residual_stats(s_i, e_i, grid, mask=FL.warp_linear(img[None], f[None], grid)[0] > 0)
            st.update(stage_residual_mean_mm=sres["residual_mean_mm"], stage_residual_max_mm=sres["residual_max_mm"])
            f = STG.compose_forward(s_i, stage_parts(i), grid)
            inv = RC.compose_mm(inv, e_i, grid)
            st.update(RC.pair_residual_stats(f, inv, grid, mask=img > 0))
            del s_i, e_i
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        t_inv += time.time() - t
        if rc is not None:  # written pair fwd' = T_i o psi, inv' = psi^-1 o T_i^-1 (from the original pair)
            t = time.time()
            f = RC.compose_mm(rc.p_mm, f, grid)
            inv = RC.compose_mm(inv, rc.q_mm, grid)
            st = dict(st, pre_recenter_residual_mean_mm=st["residual_mean_mm"],
                      pre_recenter_residual_max_mm=st["residual_max_mm"])
            st.update(RC.pair_residual_stats(f, inv, grid, mask=img > 0))
            written_sum += f.double()
            if device.type == "cuda":
                torch.cuda.synchronize(device)
            t_rc += time.time() - t
        t = time.time()
        moved = FL.warp_linear(img[None], f[None], grid)[0]
        moved_seg = FL.warp_nearest(lab[None], f[None], grid)[0]
        atlas_sum += moved.double()
        if rc is not None:
            count += (moved > 0).int()
        moved_seg_all[i] = moved_seg.cpu()
        t_warp += time.time() - t
        nf = {"fwd": _nonfinite(f), "inv": _nonfinite(inv)}
        nonfinite["fwd"] += nf["fwd"]
        nonfinite["inv"] += nf["inv"]
        t = time.time()
        stem = os.path.join(out, s["dir"])
        write_nifti(stem + "_fwd.nii.gz",
                    fwd[i].numpy() if (rc is None and prior is None and stage is None) else f.cpu().numpy(), affine)
        write_nifti(stem + "_inv.nii.gz", inv.cpu().numpy().astype(np.float32), affine)
        write_nifti(stem + "_moved.nii.gz", moved.cpu().numpy().astype(np.float32), affine)
        write_nifti(stem + "_moved_seg.nii.gz", moved_seg_all[i].numpy(), affine)
        t_write += time.time() - t
        per_subject.append(dict(st, subject=s.get("subject", s["dir"]), dir=s["dir"], nonfinite_fwd=nf["fwd"],
                                nonfinite_inv=nf["inv"]))
        log.info("%s: inverse %d iters (step %.2e vox), residual mean %.4f / max %.4f mm", s["dir"], st["iters"],
                 st["max_step"], st["residual_mean_mm"], st["residual_max_mm"])
        del f, img, lab, inv, moved, moved_seg
    timing.update(inverse_s=t_inv, warp_s=t_warp)
    if rc is not None:
        rc_rec = _recenter_record(rc, rc_rec, written_sum, count, n, t_rc)
        del written_sum, count, rc
    t = time.time()
    atlas = (atlas_sum / n).float().cpu().numpy()
    del atlas_sum
    atlas_seg = _majority_vote_slabs(moved_seg_all, device, opt.vote_slab).numpy()
    timing["atlas_s"] = time.time() - t
    t = time.time()
    write_nifti(os.path.join(out, "atlas.nii.gz"), atlas.astype(np.float32), affine)
    write_nifti(os.path.join(out, "atlas_seg.nii.gz"), atlas_seg.astype(np.int32), affine)
    timing["write_s"] = t_write + time.time() - t

    two_pass = None
    if prior is not None:
        two_pass = dict(prior.record, convention=TWO_PASS_CONVENTION, compose_s=compose_s)
    record = _export_record(meta, deformation, subjects, per_subject, grid, opt, device, timing, nonfinite, rc_rec,
                            two_pass, stage_rec=None if stage is None else stage.record(per_subject))
    _write_json(record, done)
    return record


def _recenter_record(rc, rc_rec, written_sum, count, n, t_rc):
    """The ``recenter`` record (status ok) of a `RecenterPlan` ``rc`` after the export loop:
    ``written_sum`` float64 sum of the written forward fields, ``count`` int32 number of moved
    images > 0 per voxel (the evaluator's atlas mask is 2 count >= n), ``rc_rec`` the partial record
    of `_plan_recenter` (rounds, plan_s), ``t_rc`` the seconds spent applying the plan."""
    amask = 2 * count >= n      # the evaluator's atlas mask: >= 50 % of the moved images > 0
    by_round = [RC.centrality(m, amask) for m in rc.means]
    written = RC.centrality(written_sum / n, amask)
    out = {"rounds": rc_rec["rounds"], "status": "ok", "method": RC.METHOD,
           "integration_steps": RC.RECENTER_STEPS, "centrality_by_round": by_round,
           "centrality_written": written, "atlas_mask_voxels": int(amask.sum()),
           "max_abs_w_mm": rc.max_abs_w_mm, "timing_s": {"plan_s": rc_rec["plan_s"], "apply_s": t_rc}}
    log.info("re-centred fields: centrality (atlas mask) mean %.4g / max %.4g mm (before %.4g / %.4g mm)",
             written["mean_mm"], written["max_mm"], by_round[0]["mean_mm"], by_round[0]["max_mm"])
    return out


def _export_record(meta, deformation, subjects, per_subject, grid, opt, device, timing, nonfinite, rc_rec, two_pass,
                   stage_rec=None):
    """The predict.json record: ``meta`` + the export keys (GPU peak read now); ``stage`` is
    ``stage_rec`` (`stage.StageExport.record`; null without an implicit stage)."""
    summary = _inverse_summary(per_subject)
    mem = compat.gpu_memory_stats(device)
    record = dict(meta or {})
    record.update(convention=CONVENTION, deformation=getattr(deformation, "name", None), n=len(subjects),
                  subjects=[p["subject"] for p in per_subject],
                  subject_dirs=[s["dir"] for s in subjects], grid_shape=list(grid.shape),
                  spacing=list(grid.spacing), options=asdict(opt), device=str(device),
                  timing_s=dict(record.get("timing_s", {}), **timing), gpu_peak=mem,
                  inverse={"per_subject": per_subject, "summary": summary}, nonfinite=nonfinite,
                  recenter=rc_rec,
                  svf_integration=deformation.integration_info() if hasattr(deformation, "integration_info") else None,
                  svf_velocity_scale=getattr(deformation, "velocity_scale", None), two_pass=two_pass,
                  stage=stage_rec, git_sha=git_sha(), torch=torch.__version__)
    return record


# ------------------------------------------------------------------ CLI
def build_parser():
    p = argparse.ArgumentParser(prog="python -m inrgroup.predict", description=__doc__.split("\n")[0])
    a = p.add_argument
    a("--checkpoint", required=True, help="checkpoint of inrgroup.train (ckpt/best.pt or ckpt/last.pt)")
    a("--processed-dir", required=True, help="processed subjects (<S>_T1w/image.nii.gz + labels)")
    a("--label-name", default="dkt31aseg", help="labels_<name>.nii.gz (default %(default)s)")
    a("--subjects-file", default=None, help="optional subject list (names or <subject>_T1w folders)")
    a("--out", required=True, help="output folder (MultiMorph layout)")
    a("--encoder-chunk", type=int, default=8, help="subjects per encoder chunk (0 = whole group at once)")
    a("--store-device", default="cuda", help="where encoder activations / features are kept (cuda or cpu)")
    a("--point-chunk", type=int, default=131072, help="template points per decoder chunk")
    a("--subject-chunk", type=int, default=32, help="subjects per decoder chunk")
    a("--inverse-iters", type=int, default=50)
    a("--inverse-tol", type=float, default=1e-4, help="fixed-point stop: max update in voxels")
    a("--device", default="cuda")
    a("--overwrite", action="store_true", help="recompute even if <out>/predict.json exists")
    a("--recenter", type=int, default=0,
      help="rounds of post-hoc group re-centring: fwd' = T_i o psi, inv' = psi^-1 o T_i^-1 (0 = off)")
    a("--svf-integration-grid", choices=("coarse", "fine"), default="coarse",
      help="svf_coarse: integrate the velocities on the velocity grid (coarse, as trained) or upsampled to the "
           "template grid (fine)")
    a("--svf-integration-steps", type=int, default=None,
      help="svf_coarse: scaling-and-squaring steps at inference (default: the checkpoint's svf_steps)")
    a("--svf-velocity-scale", type=float, default=1.0,
      help="svf_coarse without a residual: integrate alpha x the centred velocity (default 1 = as trained)")
    a("--two-pass", action="store_true",
      help="register the group, rerun the model on the pass-1 moved images and compose: fwd = T1 o T2, "
           "inv = T2^-1 o T1^-1 (re-centring, if any, on the composed fields)")
    a("--cascade-passes", type=int, default=None,
      help="recursive cascade checkpoints: run K passes of the shared model at inference (2..%d; default: the "
           "trained passes), e.g. a third, untrained pass of a K 2 model" % CC.MAX_PASSES)
    a("--stream-export", action="store_true",
      help="bounded-memory export (inrgroup/stream_export.py) for svf_coarse without a residual: plain, --two-pass "
           "and cascades; the same files and statistics as the default export at the same settings")
    a("--field-chunk", type=int, default=4, help="subjects per streamed chunk (--stream-export only)")
    a("--write-workers", type=int, default=2,
      help="background NIfTI writer threads, 0 = synchronous writes (--stream-export only)")
    a("--no-pin-store", action="store_true",
      help="--stream-export with --store-device cpu: plain pageable copies instead of the 128 MiB pinned staging ring")
    a("--spill-dir", default=None,
      help="--stream-export with --store-device cpu: keep the images, velocities and encoder store in memory-mapped "
           "files in a new directory under this one (node-local disk, e.g. $TMPDIR), so host memory does not grow "
           "with N (~110 MB of disk per subject at 1 mm)")
    return p


def _encode(model, images, encoder_chunk, device, store, heads=True):
    """GroupFeatures of images float32 numpy [N, X, Y, Z] (no grad; encoder chunks of
    ``encoder_chunk`` subjects, 0 / None = the whole group on ``device``); ``heads`` False skips
    the feature heads (passes >= 2 of an implicit-stage cascade)."""
    with torch.no_grad():
        x = torch.from_numpy(images)[:, None]
        chunk = encoder_chunk if encoder_chunk and encoder_chunk > 0 else None
        if chunk is None:
            x = x.to(device)
        if heads:
            feats = model.encode(x, chunk=chunk, store_device=store)
        else:
            feats = model.encode(x, chunk=chunk, store_device=store, heads=False)
        del x
    return feats


def _cascade_rejection(args, scale):
    """The message for a flag combination a cascade checkpoint does not accept, else None."""
    if args.two_pass:
        return "--two-pass is not supported (the cascade already composes its passes)"
    if scale != 1.0:
        return "--svf-velocity-scale %g is not defined for cascades (use 1)" % scale
    if args.svf_integration_steps == 0:
        return "--svf-integration-steps 0 has no exp and no factorised inverse (use >= 1)"
    return None


def _stage_rejection(args, scale):
    """The message for a flag combination a single-pass implicit-stage checkpoint does not accept
    (implicit-group-stage design 5.3), else None; cascades use `_cascade_rejection`."""
    if args.two_pass:
        return "--two-pass is not supported (a stage model is not defined on its own moved images)"
    if scale != 1.0:
        return "--svf-velocity-scale %g is not defined for implicit-stage models (the stage was trained on the " \
               "unscaled coarse map; use 1)" % scale
    if args.svf_integration_steps == 0:
        return "--svf-integration-steps 0 has no exp and no factorised inverse (use >= 1)"
    return None


def _cascade_passes(stages, feats, images, grid, opt, encoder_chunk, device, store, stage=False, feature_pass=1):
    """Passes 1..K-1 of a cascade (stage models ``stages``; ``feats`` encode the original
    images with stage 1): `first_pass`, then `next_pass` for k = 2..K-1, each on the moved images
    of the passes before. Returns (the `FirstPass`, the GroupFeatures of pass K). The pass-K
    encode time goes to the last prior record as ``pass<K>_encode_s`` (K = 2: --two-pass's key).
    ``stage`` (implicit-stage cascades): keep the per-pass fields for every K, clear the pass-1
    features' cache after `first_pass` (with pass-1 features the caller keeps them for the stage) and
    encode every pass k >= 2 without the feature heads except the stage's ``feature_pass`` (pass 2 for
    ``stage_features`` "pass2", stage-pass2-features design 5.3): its encode runs the heads and is split
    right away, the heads into ``FirstPass.stage_feats`` (for the stage only), the velocity into the
    GroupFeatures the passes and the export use."""
    k_last = len(stages)
    fp = first_pass(stages[0].deformation, feats, images, grid, opt, keep_parts=stage or k_last >= 3)
    if stage:
        feats.cache.clear()
    del feats
    for k in range(2, k_last + 1):
        if device.type == "cuda":
            torch.cuda.empty_cache()
        t = time.time()
        feats = _encode(stages[k - 1], fp.moved.numpy(), encoder_chunk, device, store,
                        heads=(not stage) or k == feature_pass)
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        enc_s = time.time() - t
        if stage and k == feature_pass:     # the heads go to the stage, the velocity to the passes / export
            fp.stage_feats = GroupFeatures(feats.grids, feats.means, feats.factors)
            feats = GroupFeatures([], [], (), velocity=feats.velocity, velocity_factor=feats.velocity_factor)
        if k == k_last:
            (fp.passes[-1] if fp.passes else fp.record)["timing_s"]["pass%d_encode_s" % k] = enc_s
            log.info("cascade: encoded the pass-%d moved images for pass %d: %.1f s", k - 1, k, enc_s)
            return fp, feats
        next_pass(stages[k - 1].deformation, feats, fp, images, grid, opt, encode_s=enc_s)
        del feats


def _cascade_record(runtime, stages, fp):
    """predict.json ``cascade`` (cascade checkpoints only, design 10)."""
    stage1 = None
    if runtime.mode == "frozen":
        fr = runtime.frozen
        stage1 = {"fingerprint": fr.fingerprint, "source": fr.source, "step": fr.step,
                  "model_config": fr.model.cfg.to_dict()}
    return {"mode": runtime.mode, "passes": len(stages), "trained_passes": getattr(runtime, "trained_passes", len(stages)),
            "recursive_grad": runtime.recursive_grad, "stage1": stage1,
            "svf_integration": [s.deformation.integration_info() for s in stages],
            "diffeomorphic_by_construction": CC.diffeomorphic_by_construction([s.cfg for s in stages]),
            "pass_records": [fp.record] + list(fp.passes)}


def _run_streamed(args, cfg, model, runtime, stages, step, device, store, out, timing, t):
    """The --stream-export branch of `run` (after the checkpoint, cascade and integration
    handling): rejections exit 2 before anything is written; same ``meta`` as the default path."""
    from . import stream_export as SE
    mode = "cascade" if stages is not None else ("two_pass" if args.two_pass else "single")
    st_list = list(stages) if stages is not None else ([model, model] if args.two_pass else [model])
    msg = SE.streamable_message(st_list)
    if msg is None and args.encoder_chunk < 1:
        msg = "--stream-export needs --encoder-chunk >= 1, got %d" % args.encoder_chunk
    if msg is None and args.spill_dir and store.type != "cpu":
        msg = "--spill-dir needs --store-device cpu (the store is %s)" % store
    if msg:
        print("error: " + msg, file=sys.stderr)
        return EXIT_BAD_INPUT
    spill = None
    try:
        subjects = find_subjects(args.processed_dir, args.label_name, args.subjects_file)
        if args.spill_dir:
            from . import stream as ST
            spill = ST.SpillDir(args.spill_dir)
        images, affine = load_images_checked(subjects, cfg.grid_shape, cfg.spacing,
                                             alloc=None if spill is None else lambda s: spill.array(s, np.float32))
    except (GridError, ValueError, FileNotFoundError) as e:
        if spill is not None:
            spill.close()
        print("error: %s" % e, file=sys.stderr)
        return EXIT_BAD_INPUT
    try:
        return _export_streamed_cli(args, cfg, model, runtime, st_list, mode, step, device, store, out, timing, t,
                                    subjects, images, affine, SE)
    finally:
        del images
        if spill is not None:
            spill.close()


def _gpu_store_warning(stages, n, store):
    """Warn when the encoder store and velocities of a streamed export on a cuda store are
    estimated above half of the GPU memory (the encode would likely run out of memory)."""
    if store.type != "cuda" or not torch.cuda.is_available():
        return None
    from . import stream as ST
    d = stages[0].deformation
    per = ST.store_bytes_per_subject(stages[0])["streamed_peak"] + \
        len(stages) * 3 * 4 * int(np.prod(d.coarse_grid_shape))
    need = n * per
    total = torch.cuda.get_device_properties(store).total_memory
    if need <= 0.5 * total:
        return None
    msg = ("the encoder store and velocities of %d subjects (~%.1f GB) are on the GPU (--store-device %s, %.1f GB); "
           "the encode will likely run out of GPU memory: use --store-device cpu (and --spill-dir on node-local "
           "disk for bounded host memory)" % (n, need / 1e9, store, total / 1e9))
    log.warning(msg)
    return msg


def _export_streamed_cli(args, cfg, model, runtime, st_list, mode, step, device, store, out, timing, t, subjects,
                         images, affine, SE):
    lo, hi = float(images.min()), float(images.max())
    if lo < 0.0 or hi > 1.5:
        log.warning("image intensities in [%.3f, %.3f], outside [0, 1.5] (training used [0, 1])", lo, hi)
    timing["load_s"] = time.time() - t
    log.info("%d subjects on %s, checkpoint step %s, device %s (streamed export, %s)", len(subjects), cfg.grid_shape,
             step, device, mode)
    opt = ExportOptions(point_chunk=args.point_chunk, subject_chunk=args.subject_chunk,
                        inverse_iters=args.inverse_iters, inverse_tol=args.inverse_tol, device=str(device),
                        recenter=args.recenter)
    meta = {"checkpoint": os.path.abspath(args.checkpoint), "checkpoint_step": step,
            "model_config": cfg.to_dict(), "processed_dir": os.path.abspath(args.processed_dir),
            "label_name": args.label_name, "subjects_file": args.subjects_file, "encoder_chunk": args.encoder_chunk,
            "store_device": str(store), "gpu_peak_encode": None, "timing_s": timing}
    sopt = SE.StreamOptions(field_chunk=args.field_chunk, write_workers=args.write_workers,
                            pin_store=not args.no_pin_store, spill_dir=args.spill_dir)
    _gpu_store_warning(st_list, len(subjects), store)
    shape = images.shape[1:]
    try:
        rec = SE.export_streamed(st_list, images, lambda i: read_labels(subjects[i], shape, affine), subjects, affine,
                                 model.grid, out, opt, sopt, meta, args.encoder_chunk, store, mode, runtime=runtime)
    except GridError as e:
        print("error: %s" % e, file=sys.stderr)
        return EXIT_BAD_INPUT
    log.info("wrote %s (%d subjects, streamed); inverse residual mean %.4f mm, max %.4f mm", out, rec["n"],
             rec["inverse"]["summary"]["residual_mean_mm"], rec["inverse"]["summary"]["residual_max_mm"])
    return 0


def run(argv=None):
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.recenter < 0:
        parser.error("--recenter must be >= 0, got %d" % args.recenter)
    if args.field_chunk < 1:
        parser.error("--field-chunk (--stream-export) must be >= 1, got %d" % args.field_chunk)
    if args.write_workers < 0:
        parser.error("--write-workers (--stream-export) must be >= 0, got %d" % args.write_workers)
    if args.spill_dir and not args.stream_export:
        parser.error("--spill-dir needs --stream-export")
    if args.svf_integration_steps is not None and args.svf_integration_steps < 0:
        parser.error("--svf-integration-steps must be >= 0, got %d" % args.svf_integration_steps)
    if not math.isfinite(args.svf_velocity_scale) or args.svf_velocity_scale <= 0:
        parser.error("--svf-velocity-scale must be a finite number > 0, got %r" % args.svf_velocity_scale)
    out = os.path.abspath(args.out)
    if os.path.isfile(os.path.join(out, DONE_NAME)) and not args.overwrite:
        log.info("%s exists: nothing to do (use --overwrite to recompute)", os.path.join(out, DONE_NAME))
        return 0
    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        log.warning("CUDA is not available: falling back to cpu")
        device = torch.device("cpu")
    store = torch.device(args.store_device)
    if store.type == "cuda" and device.type != "cuda":
        store = device
    timing = {}
    t = time.time()
    ck = compat.torch_load(args.checkpoint)
    try:
        cfg = ModelConfig.from_dict(ck["model_config"])
    except (KeyError, ValueError) as e:
        print("error: checkpoint %s has no valid model_config: %s" % (args.checkpoint, e), file=sys.stderr)
        return EXIT_BAD_INPUT
    model = build_model(cfg).to(device).eval()
    model.load_state_dict(ck["model"])
    step = ck.get("step")
    stage_ck = ck.get("stage")
    try:
        runtime = CC.load_runtime(ck, model, device)
    except CC.CascadeError as e:
        print("error: checkpoint %s: %s" % (args.checkpoint, e), file=sys.stderr)
        return EXIT_BAD_INPUT
    del ck
    if args.cascade_passes is not None:
        if runtime is None or runtime.mode != "recursive":
            print("error: --cascade-passes needs a recursive cascade checkpoint (%s is %s)" % (
                args.checkpoint, "a plain checkpoint" if runtime is None else "a %s cascade" % runtime.mode),
                file=sys.stderr)
            return EXIT_BAD_INPUT
        if not 2 <= args.cascade_passes <= CC.MAX_PASSES:
            print("error: --cascade-passes must be in [2, %d], got %d" % (CC.MAX_PASSES, args.cascade_passes),
                  file=sys.stderr)
            return EXIT_BAD_INPUT
        runtime.trained_passes = runtime.passes
        runtime.passes = int(args.cascade_passes)
        log.info("--cascade-passes: %d passes at inference (trained with %d)", runtime.passes, runtime.trained_passes)
    scale = float(args.svf_velocity_scale)
    stages = None
    has_stage = getattr(model, "stage", None) is not None
    feature_pass = model.stage.feature_pass if has_stage else 1   # stage-pass2-features design 5.3
    if runtime is None:
        if feature_pass > 1:
            print("error: implicit-stage checkpoint %s: stage_features %s needs a recursive cascade checkpoint (it has "
                  "no 'cascade' record)" % (args.checkpoint, cfg.stage_features), file=sys.stderr)
            return EXIT_BAD_INPUT
        bad = _stage_rejection(args, scale) if has_stage else None
        if bad:
            print("error: implicit-stage checkpoint %s: %s" % (args.checkpoint, bad), file=sys.stderr)
            return EXIT_BAD_INPUT
        if scale != 1.0 and not hasattr(model.deformation, "set_integration"):
            print("error: --svf-velocity-scale needs an svf_coarse deformation (got %s)" % cfg.deformation,
                  file=sys.stderr)
            return EXIT_BAD_INPUT
        if args.svf_integration_grid != "coarse" or args.svf_integration_steps is not None or scale != 1.0:
            if hasattr(model.deformation, "set_integration"):
                try:
                    model.deformation.set_integration(args.svf_integration_grid, args.svf_integration_steps,
                                                      velocity_scale=scale)
                except ValueError as e:
                    print("error: %s" % e, file=sys.stderr)
                    return EXIT_BAD_INPUT
                log.info("svf integration at inference: %s, velocity scale %g", model.deformation.integration_info(),
                         model.deformation.velocity_scale)
            else:
                log.warning("--svf-integration-grid / --svf-integration-steps ignored: deformation %s has no svf "
                            "integration", cfg.deformation)
    else:  # cascade checkpoint (design 10, 11.3): every rejection before anything is written
        bad = _cascade_rejection(args, scale)
        if bad:
            print("error: cascade checkpoint %s: %s" % (args.checkpoint, bad), file=sys.stderr)
            return EXIT_BAD_INPUT
        stages = runtime.stages()
        if args.svf_integration_grid != "coarse" or args.svf_integration_steps is not None:
            for dfm in {id(s.deformation): s.deformation for s in stages}.values():
                try:
                    dfm.set_integration(args.svf_integration_grid, args.svf_integration_steps)
                except ValueError as e:
                    print("error: %s" % e, file=sys.stderr)
                    return EXIT_BAD_INPUT
        log.info("cascade %s: %d passes%s; diffeomorphic_by_construction %s; svf integration per stage %s",
                 runtime.mode, len(stages),
                 "" if runtime.mode == "frozen" else ", gradients %s" % runtime.recursive_grad,
                 CC.diffeomorphic_by_construction([s.cfg for s in stages]),
                 [s.deformation.integration_info() for s in stages])
    if args.stream_export:
        return _run_streamed(args, cfg, model, runtime, stages, step, device, store, out, timing, t)
    try:
        subjects = find_subjects(args.processed_dir, args.label_name, args.subjects_file)
        images, labels, affine = load_group(subjects, cfg.grid_shape, cfg.spacing)
    except (GridError, ValueError, FileNotFoundError) as e:
        print("error: %s" % e, file=sys.stderr)
        return EXIT_BAD_INPUT
    lo, hi = float(images.min()), float(images.max())
    if lo < 0.0 or hi > 1.5:
        log.warning("image intensities in [%.3f, %.3f], outside [0, 1.5] (training used [0, 1])", lo, hi)
    timing["load_s"] = time.time() - t
    log.info("%d subjects on %s, checkpoint step %s, device %s", len(subjects), cfg.grid_shape, step, device)

    t = time.time()
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    feats = _encode(model if stages is None else stages[0], images, args.encoder_chunk, device, store,
                    heads=feature_pass == 1)    # pass-2 features: pass 1 runs without the feature heads
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    timing["encode_s"] = time.time() - t
    enc_mem = compat.gpu_memory_stats(device)
    log.info("encoded %d subjects: %.1f s", len(subjects), timing["encode_s"])

    opt = ExportOptions(point_chunk=args.point_chunk, subject_chunk=args.subject_chunk,
                        inverse_iters=args.inverse_iters, inverse_tol=args.inverse_tol, device=str(device),
                        recenter=args.recenter)
    meta = {"checkpoint": os.path.abspath(args.checkpoint), "checkpoint_step": step,
            "model_config": cfg.to_dict(), "processed_dir": os.path.abspath(args.processed_dir),
            "label_name": args.label_name, "subjects_file": args.subjects_file, "encoder_chunk": args.encoder_chunk,
            "store_device": str(store), "gpu_peak_encode": enc_mem, "timing_s": timing}
    fp = None
    stage = None
    if has_stage:
        if feature_pass == 1:      # keeps the pass-1 features (with heads) for the implicit stage
            stage = STG.StageExport(model.stage, feats, opt, device, train_record=stage_ck)
        log.info("implicit stage: context %s, steps %d, features %s, train %s", model.stage.context,
                 model.stage.steps, cfg.stage_features, None if stage_ck is None else stage_ck.get("train"))
    if args.two_pass:
        fp = first_pass(model.deformation, feats, images, model.grid, opt)
        del feats
        if device.type == "cuda":
            torch.cuda.empty_cache()
        t = time.time()
        feats = _encode(model, fp.moved.numpy(), args.encoder_chunk, device, store)
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        fp.record["timing_s"]["pass2_encode_s"] = time.time() - t
        log.info("two-pass: encoded the pass-1 moved images: %.1f s", fp.record["timing_s"]["pass2_encode_s"])
    elif stages is not None:
        fp, feats = _cascade_passes(stages, feats, images, model.grid, opt, args.encoder_chunk, device, store,
                                    stage=has_stage, feature_pass=feature_pass)
        if has_stage and feature_pass > 1:     # the pass-2 feature heads, held only by the StageExport
            stage = STG.StageExport(model.stage, fp.stage_feats, opt, device, train_record=stage_ck)
            fp.stage_feats = None
        meta["cascade"] = _cascade_record(runtime, stages, fp)
    rec = export_group(model.deformation, feats, subjects, images, labels, affine, model.grid, out, opt, meta,
                       prior=fp, stage=stage)
    log.info("wrote %s (%d subjects); inverse residual mean %.4f mm, max %.4f mm", out, rec["n"],
             rec["inverse"]["summary"]["residual_mean_mm"], rec["inverse"]["summary"]["residual_max_mm"])
    return 0


def main(argv=None):
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(levelname)s %(message)s")
    sys.exit(run(argv))


if __name__ == "__main__":
    main()
