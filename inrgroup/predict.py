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
   velocities are integrated (default: the coarse grid and the checkpoint's steps, as trained);
   with --recenter K > 0 the group mean m_0 of fwd and K re-centring rounds give one common
   psi = exp(-w) (`recenter`);
4. per subject on the device: inverse (DeformationModel.invert: the fixed point of the full field
   for centered_disp, (id + r)^-1 o exp(-v_i) for svf_coarse); with --recenter the written pair is
   fwd' = T_i o psi, inv' = psi^-1 o T_i^-1; moved image (trilinear) and moved labels (nearest,
   int32) of the written fwd by the evaluator's warp rules; atlas = mean of the moved images
   (float64 sum), atlas_seg = majority vote of the moved labels (ties to the smaller label);
5. files <out>/<subject_dir>_{fwd,inv,moved,moved_seg}.nii.gz, atlas.nii.gz, atlas_seg.nii.gz
   (subject affine, atomic writes) and predict.json last (the done marker; ``recenter`` and
   ``svf_integration`` record the settings and the centrality before / after). A rerun with an
   existing predict.json exits 0 without work unless --overwrite.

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
from dataclasses import asdict, dataclass

import numpy as np
import torch

from . import compat
from . import fields as FL
from . import recenter as RC
from .coords import Grid
from .dataio import find_subjects
from .model import ModelConfig, build_model
from .train import git_sha

log = logging.getLogger("inrgroup.predict")

CONVENTION = "--components xyz --signs +++ --units mm"
DONE_NAME = "predict.json"
EXIT_BAD_INPUT = 2
GRID_ATOL = 1e-3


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


def export_group(deformation, feats, subjects, images, labels, affine, grid, out, options=None, meta=None):
    """Dense fields, inverses, moved images / labels and the group atlas of one group, written to
    ``out`` in the MultiMorph layout; predict.json (``meta`` + export record) is written last.

    ``deformation``: a `deformation.DeformationModel` (``displacements`` / ``forward_parts`` and
    ``invert``) evaluated with ``feats`` (its `encoder.GroupFeatures`); ``subjects``: dicts with 'dir' (and 'subject');
    ``images`` float32 / ``labels`` int [N, X, Y, Z] (numpy or CPU tensors) on ``grid``;
    ``affine``: the subjects' affine. Returns the predict.json record."""
    opt = options or ExportOptions()
    grid = grid if isinstance(grid, Grid) else Grid(tuple(grid))
    device = torch.device(opt.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        log.warning("CUDA is not available: export runs on cpu")
        device = torch.device("cpu")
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

    rc, rc_rec = None, {"rounds": 0}
    if int(opt.recenter) > 0:
        rc, rc_rec = _plan_recenter(deformation, fwd, grid, device, int(opt.recenter))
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
        inv, st = deformation.invert(feats, i, f, reg_i, grid, opt.inverse_iters, opt.inverse_tol, mask=img > 0)
        del reg_i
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
        write_nifti(stem + "_fwd.nii.gz", fwd[i].numpy() if rc is None else f.cpu().numpy(), affine)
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
        amask = 2 * count >= n      # the evaluator's atlas mask: >= 50 % of the moved images > 0
        by_round = [RC.centrality(m, amask) for m in rc.means]
        written = RC.centrality(written_sum / n, amask)
        rc_rec = {"rounds": rc_rec["rounds"], "status": "ok", "method": RC.METHOD,
                  "integration_steps": RC.RECENTER_STEPS, "centrality_by_round": by_round,
                  "centrality_written": written, "atlas_mask_voxels": int(amask.sum()),
                  "max_abs_w_mm": rc.max_abs_w_mm, "timing_s": {"plan_s": rc_rec["plan_s"], "apply_s": t_rc}}
        log.info("re-centred fields: centrality (atlas mask) mean %.4g / max %.4g mm (before %.4g / %.4g mm)",
                 written["mean_mm"], written["max_mm"], by_round[0]["mean_mm"], by_round[0]["max_mm"])
        del written_sum, count, amask, rc
    t = time.time()
    atlas = (atlas_sum / n).float().cpu().numpy()
    del atlas_sum
    atlas_seg = _majority_vote_slabs(moved_seg_all, device, opt.vote_slab).numpy()
    timing["atlas_s"] = time.time() - t
    t = time.time()
    write_nifti(os.path.join(out, "atlas.nii.gz"), atlas.astype(np.float32), affine)
    write_nifti(os.path.join(out, "atlas_seg.nii.gz"), atlas_seg.astype(np.int32), affine)
    timing["write_s"] = t_write + time.time() - t

    def _agg(key, fn):
        v = [p[key] for p in per_subject if p[key] is not None and math.isfinite(p[key])]
        return fn(v) if v else float("nan")

    summary = {"residual_mean_mm": _agg("residual_mean_mm", lambda v: float(np.mean(v))),
               "residual_max_mm": _agg("residual_max_mm", max),
               "nonconverged_frac_max": _agg("nonconverged_frac", max),
               "nonconverged_frac_mean": _agg("nonconverged_frac", lambda v: float(np.mean(v))),
               "iters_max": max(p["iters"] for p in per_subject),
               "n_not_converged": int(sum(not p["converged"] for p in per_subject))}
    mem = compat.gpu_memory_stats(device)
    record = dict(meta or {})
    record.update(convention=CONVENTION, deformation=getattr(deformation, "name", None), n=n, subjects=[p["subject"] for p in per_subject],
                  subject_dirs=[s["dir"] for s in subjects], grid_shape=list(grid.shape),
                  spacing=list(grid.spacing), options=asdict(opt), device=str(device),
                  timing_s=dict(record.get("timing_s", {}), **timing), gpu_peak=mem,
                  inverse={"per_subject": per_subject, "summary": summary}, nonfinite=nonfinite,
                  recenter=rc_rec,
                  svf_integration=deformation.integration_info() if hasattr(deformation, "integration_info") else None,
                  git_sha=git_sha(), torch=torch.__version__)
    _write_json(record, done)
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
    return p


def run(argv=None):
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.recenter < 0:
        parser.error("--recenter must be >= 0, got %d" % args.recenter)
    if args.svf_integration_steps is not None and args.svf_integration_steps < 0:
        parser.error("--svf-integration-steps must be >= 0, got %d" % args.svf_integration_steps)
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
    del ck
    if args.svf_integration_grid != "coarse" or args.svf_integration_steps is not None:
        if hasattr(model.deformation, "set_integration"):
            model.deformation.set_integration(args.svf_integration_grid, args.svf_integration_steps)
            log.info("svf integration at inference: %s", model.deformation.integration_info())
        else:
            log.warning("--svf-integration-grid / --svf-integration-steps ignored: deformation %s has no svf "
                        "integration", cfg.deformation)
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
    with torch.no_grad():
        x = torch.from_numpy(images)[:, None]
        chunk = args.encoder_chunk if args.encoder_chunk and args.encoder_chunk > 0 else None
        if chunk is None:
            x = x.to(device)
        feats = model.encode(x, chunk=chunk, store_device=store)
        del x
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
    rec = export_group(model.deformation, feats, subjects, images, labels, affine, model.grid, out, opt, meta)
    log.info("wrote %s (%d subjects); inverse residual mean %.4f mm, max %.4f mm", out, rec["n"],
             rec["inverse"]["summary"]["residual_mean_mm"], rec["inverse"]["summary"]["residual_max_mm"])
    return 0


def main(argv=None):
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(levelname)s %(message)s")
    sys.exit(run(argv))


if __name__ == "__main__":
    main()
