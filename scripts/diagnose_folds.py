"""Where do the folds sit, and why are validation folds higher than training folds? (design 5.2, WP1)

    python scripts/diagnose_folds.py --checkpoint CKPT --export-root R [--label-set train18] \
        [--n-classes 19] [--val-n 8] [--val-groups 2] [--train-groups 2] [--train-group-size 32] \
        [--patches 48] [--patch-size 11] [--estimator-draws 64] [--point-chunk 131072] \
        [--subject-chunk 8] [--device cuda] --out JSON

Groups (G = --train-group-size, the training N; G >= val_n x train_groups is required):
* V8: the validation groups of `inrgroup.validate.build_val_groups` (val_groups groups of val_n);
* T8: the first val_n x train_groups training cases (manifest order), in groups of val_n (the
  same rule on the train files);
* T32: the first G training cases as one group (it contains the T8 subjects);
* V32: the first G val cases as one group, only if the val set has >= G cases (WARNING and
  skipped otherwise).
The names are the roles at the default sizes; every record carries its actual ``size``.

Per group: no-grad chunked encode, dense fields (`fields.dense_maps`, stored on the host), then
per subject on the device: det J (`fields.jacobian_det_grid`, as validation), the atlas mask
(>= 50 % of the warped images > 0, as validation) and the majority-vote template labels. Records
(tagged with group name, size, subject ids and the checkpoint step): fold_pct, near-det % at
0.2 / 0.3 / 0.5, det quantiles in the mask, fold share and enrichment per template label (0 =
background inside the mask) and per distance-to-mask-edge bin, folded clusters (26-connectivity),
median |d| and |grad d| (Frobenius, mm / mm) at folded vs all mask voxels, and the patch
estimator on the same fields (`PatchSampler` draws 0 .. draws - 1 with the training settings, no
flips, the export's template mask, fg_fraction 0.9; mean fold_frac of `jacobian_det_patches`).
The JSON also holds four comparisons: T8 vs T32 on the same subjects (group size), T32 patch vs
dense (sampling bias), V8 vs T8 (generalisation), V8 vs V32 on the same subjects.

Exit 0 ok; 2 for a missing checkpoint / export, an invalid model_config, a grid mismatch or
invalid group sizes (message on stderr); 1 for runtime errors (CUDA OOM: lower --point-chunk).
"""
import argparse
import json
import logging
import math
import os
import sys
import time

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO not in sys.path:
    sys.path.insert(0, REPO)

import numpy as np  # noqa: E402
import torch  # noqa: E402

log = logging.getLogger("diagnose_folds")

EXIT_BAD_INPUT = 2
NEARDET_TAUS = (0.2, 0.3, 0.5)
DET_QUANTILES = (1e-4, 1e-3, 1e-2)
DIST_EDGES = (0.0, 2.0, 5.0, 10.0, math.inf)
FG_FRACTION = 0.9


def _bin_names():
    return ["[%g,%g)" % (DIST_EDGES[b], DIST_EDGES[b + 1]) if math.isfinite(DIST_EDGES[b + 1])
            else ">=%g" % DIST_EDGES[b] for b in range(len(DIST_EDGES) - 1)]


def build_parser():
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    a = p.add_argument
    a("--checkpoint", required=True, help="checkpoint of inrgroup.train (ckpt/last.pt or ckpt/best.pt)")
    a("--export-root", required=True, help="npy_v3 export (export_manifest.csv, template/template_mask.npy)")
    a("--label-set", default="train18")
    a("--n-classes", type=int, default=19)
    a("--val-n", type=int, default=8)
    a("--val-groups", type=int, default=2)
    a("--train-groups", type=int, default=2)
    a("--train-group-size", type=int, default=32)
    a("--patches", type=int, default=48)
    a("--patch-size", type=int, default=11)
    a("--patch-align", default=None, choices=("off", "voxel"),  # = inrgroup.sampling.PatchSampler.ALIGNS
      help="patch estimator lattice alignment (default: the checkpoint's training --patch-align, off for older runs)")
    a("--estimator-draws", type=int, default=64)
    a("--point-chunk", type=int, default=131072)
    a("--subject-chunk", type=int, default=8)
    a("--device", default="cuda")
    a("--out", required=True, help="JSON output")
    return p


# ------------------------------------------------------------------ groups
def _chunks(files, size, count):
    """The rule of `validate.build_val_groups`: the first size x count files in groups of
    ``size``; fewer files than ``size`` (>= 2) give one smaller group; [] below 2 files."""
    files = list(files)
    if len(files) < 2 or count < 1:
        return []
    if len(files) < size:
        return [files]
    return [files[g * size:(g + 1) * size] for g in range(min(count, len(files) // size))]


def build_groups(train_files, val_files, val_n=8, val_groups=2, train_groups=2, group_size=32):
    """Group specs [{group, index, files}] (files: `dataio.case_files` tuples) and the list of
    skipped groups [{group, reason}]. Raises ValueError for G < val_n x train_groups or fewer
    than G training cases."""
    val_n, val_groups, train_groups, g = int(val_n), int(val_groups), int(train_groups), int(group_size)
    if val_n < 2 or train_groups < 1 or g < 2:
        raise ValueError("need --val-n >= 2, --train-groups >= 1 and --train-group-size >= 2")
    if g < val_n * train_groups:
        raise ValueError("--train-group-size %d < --val-n %d x --train-groups %d: the T%d subjects must lie "
                         "inside the T%d group" % (g, val_n, train_groups, val_n, g))
    if len(train_files) < g:
        raise ValueError("only %d training cases (< --train-group-size %d)" % (len(train_files), g))
    specs, skipped = [], []
    v = _chunks(val_files, val_n, val_groups)
    if not v:
        log.warning("fewer than 2 val cases: V8 skipped")
        skipped.append({"group": "V8", "reason": "fewer than 2 val cases"})
    elif len(val_files) < val_n:
        log.warning("only %d val cases (< --val-n %d): one V8 group of %d", len(val_files), val_n, len(val_files))
    specs += [{"group": "V8", "index": i, "files": c} for i, c in enumerate(v)]
    t = [train_files[k * val_n:(k + 1) * val_n] for k in range(train_groups)]
    specs += [{"group": "T8", "index": i, "files": c} for i, c in enumerate(t)]
    specs.append({"group": "T32", "index": 0, "files": list(train_files[:g])})
    if len(val_files) >= g:
        specs.append({"group": "V32", "index": 0, "files": list(val_files[:g])})
    else:
        log.warning("only %d val cases (< --train-group-size %d): V32 skipped", len(val_files), g)
        skipped.append({"group": "V32", "reason": "only %d val cases < %d" % (len(val_files), g)})
    return specs, skipped


# ------------------------------------------------------------------ statistics
def _median(t):
    return float(t.float().median()) if t.numel() else None


def _grad_frobenius(disp, spacing):
    """|grad d|_F (mm / mm) of disp [X, Y, Z, 3] mm, np.gradient rule per component and axis."""
    total = torch.zeros(disp.shape[:3], dtype=torch.float32, device=disp.device)
    for c in range(3):
        for a, g in enumerate(torch.gradient(disp[..., c].float(), spacing=list(spacing), dim=[0, 1, 2])):
            total += g.square()
    return total.sqrt()


def distance_to_edge(mask, spacing):
    """Euclidean distance (mm) of every mask voxel to the nearest voxel outside the mask
    (`scipy.ndimage.distance_transform_edt`); numpy float32 [X, Y, Z], 0 outside."""
    from scipy import ndimage
    m = mask.detach().cpu().numpy().astype(bool) if torch.is_tensor(mask) else np.asarray(mask, bool)
    return ndimage.distance_transform_edt(m, sampling=tuple(float(s) for s in spacing)).astype(np.float32)


def fold_stats(det, mask, tmpl_labels, disp, spacing, dist_mm=None, n_labels=None):
    """Raw fold statistics of one subject (merge several with `summarize`).

    det [X, Y, Z] (det J of the full forward field), mask bool [X, Y, Z] (the atlas mask),
    tmpl_labels int [X, Y, Z] (template labels), disp [X, Y, Z, 3] mm, spacing (3 floats, mm);
    ``dist_mm``: distance to the mask edge (computed if None); ``n_labels``: label count."""
    from scipy import ndimage
    dev = det.device
    m = mask.to(dev).bool()
    n_mask = int(m.sum())
    folded = (det <= 0) & m
    n_fold = int(folded.sum())
    d_in = det[m]
    out = {"n_mask": n_mask, "n_fold": n_fold,
           "fold_pct": 100.0 * n_fold / n_mask if n_mask else float("nan"),
           "neardet_pct": {"%g" % t: (100.0 * float((d_in <= t).sum()) / n_mask if n_mask else float("nan"))
                           for t in NEARDET_TAUS}}
    if n_mask:
        q = np.quantile(d_in.double().cpu().numpy(), DET_QUANTILES)
        out["det_quantiles"] = {"%g" % k: float(v) for k, v in zip(DET_QUANTILES, q)}
    else:
        out["det_quantiles"] = {"%g" % k: float("nan") for k in DET_QUANTILES}
    lab = tmpl_labels.to(dev).long()
    n_lab = max(int(n_labels or 0), int(lab.max()) + 1 if lab.numel() else 1)
    out["label_voxels"] = torch.bincount(lab[m], minlength=n_lab).tolist()
    out["label_folds"] = torch.bincount(lab[folded], minlength=n_lab).tolist()
    if dist_mm is None:
        dist_mm = distance_to_edge(m, spacing)
    dist = torch.as_tensor(dist_mm, device=dev, dtype=torch.float32)
    edges = torch.tensor(DIST_EDGES[1:-1], device=dev, dtype=torch.float32)
    b = torch.bucketize(dist, edges, right=True)        # [e_b, e_{b+1}) -> b
    nb = len(DIST_EDGES) - 1
    out["dist_voxels"] = torch.bincount(b[m], minlength=nb).tolist()
    out["dist_folds"] = torch.bincount(b[folded], minlength=nb).tolist()
    if n_fold:
        cl, count = ndimage.label(folded.cpu().numpy(), structure=np.ones((3, 3, 3), bool))
        sizes = np.bincount(cl.ravel())[1:]
        out["cluster_sizes"] = [int(s) for s in sizes]
    else:
        out["cluster_sizes"] = []
    dn = torch.linalg.vector_norm(disp.to(dev).float(), dim=-1)
    gf = _grad_frobenius(disp.to(dev), spacing)
    out["median_abs_disp_mm"] = {"folded": _median(dn[folded]), "all": _median(dn[m])}
    out["median_grad_frob"] = {"folded": _median(gf[folded]), "all": _median(gf[m])}
    return out


def _mean(values):
    v = [x for x in values if x is not None and not (isinstance(x, float) and math.isnan(x))]
    return sum(v) / len(v) if v else None


def _shares(voxels, folds, names):
    tv, tf = float(sum(voxels)), float(sum(folds))
    res = {}
    for name, nv, nf in zip(names, voxels, folds):
        vs = nv / tv if tv else None
        fs = nf / tf if tf else None
        res[name] = {"voxels": int(nv), "folds": int(nf), "voxel_share": vs, "fold_share": fs,
                     "enrichment": (fs / vs) if (fs is not None and vs) else None}
    return res


def summarize(stats):
    """Group summary of per-subject `fold_stats`: fold_pct, near-det %, det quantiles and the
    medians are means over the subjects (fold_pct as validation); label / distance shares and
    clusters pool the counts of all subjects."""
    n_lab = max(len(s["label_voxels"]) for s in stats)
    lv = [sum(s["label_voxels"][k] if k < len(s["label_voxels"]) else 0 for s in stats) for k in range(n_lab)]
    lf = [sum(s["label_folds"][k] if k < len(s["label_folds"]) else 0 for s in stats) for k in range(n_lab)]
    nb = len(DIST_EDGES) - 1
    dv = [sum(s["dist_voxels"][k] for s in stats) for k in range(nb)]
    df = [sum(s["dist_folds"][k] for s in stats) for k in range(nb)]
    sizes = sorted(c for s in stats for c in s["cluster_sizes"])
    return {
        "fold_pct": _mean([s["fold_pct"] for s in stats]),
        "neardet_pct": {k: _mean([s["neardet_pct"][k] for s in stats]) for k in stats[0]["neardet_pct"]},
        "det_quantiles": {k: _mean([s["det_quantiles"][k] for s in stats]) for k in stats[0]["det_quantiles"]},
        "labels": _shares(lv, lf, [str(k) for k in range(n_lab)]),
        "distance_bins": _shares(dv, df, _bin_names()),
        "clusters": {"count": len(sizes), "per_subject_mean": len(sizes) / float(len(stats)),
                     "median_size": float(np.median(sizes)) if sizes else None,
                     "max_size": int(sizes[-1]) if sizes else None},
        "median_abs_disp_mm": {k: _mean([s["median_abs_disp_mm"][k] for s in stats]) for k in ("folded", "all")},
        "median_grad_frob": {k: _mean([s["median_grad_frob"][k] for s in stats]) for k in ("folded", "all")},
    }


def patch_estimate(disp_fn, sampler, draws, patch_shape=None, h=None):
    """The training fold estimate on the same fields: for draws 0 .. draws - 1, the points of
    ``sampler.sample(draw)`` (no flips), d = disp_fn(x) [N, K, 3] mm and the mean of
    det(`jacobian_det_patches`) <= 0. ``patch_shape`` / ``h`` default to the sampler's.
    Returns {draws, fold_frac_mean, fold_frac_std (over draws), fold_pct}."""
    from inrgroup.losses import jacobian_det_patches
    h = sampler.patch_spacing if h is None else float(h)
    fracs = []
    with torch.no_grad():
        for k in range(int(draws)):
            x, shape = sampler.sample(k)
            d = disp_fn(x)
            det = jacobian_det_patches(d, shape if patch_shape is None else patch_shape, h)
            fracs.append(float((det <= 0).float().mean()))
            del d, det
    mean = float(np.mean(fracs)) if fracs else float("nan")
    return {"draws": len(fracs), "fold_frac_mean": mean,
            "fold_frac_std": float(np.std(fracs)) if fracs else float("nan"), "fold_pct": 100.0 * mean}


# ------------------------------------------------------------------ one group
def diagnose_group(model, spec, sampler, device, args, fg_mask=None, step=None):
    """The record of one group spec (see the module docstring)."""
    from inrgroup import fields as FL
    from inrgroup.dataio import GroupDataset, collate_group
    t0 = time.time()
    grid = model.grid
    files = spec["files"]
    ds = GroupDataset(files)
    images, labels = collate_group([ds[j] for j in range(len(files))])
    n = int(images.shape[0])
    sc = int(args.subject_chunk) if args.subject_chunk else None      # 0 = whole group at once
    with torch.no_grad():
        if sc:
            feats = model.encode(images, chunk=sc, store_device=device)
        else:
            feats = model.encode(images.to(device))
        fwd = FL.dense_maps(model, feats, grid, args.point_chunk, sc, device=device, out_device="cpu")

        def disp_fn(x):
            x = x.to(device)
            return model.maps(feats, x, sc) - x

        pe = patch_estimate(disp_fn, sampler, args.estimator_draws)
    del feats
    s = torch.tensor(grid.spacing, dtype=torch.float32, device=device)
    count = torch.zeros(grid.shape, dtype=torch.int32, device=device)
    wl = torch.empty((n,) + grid.shape, dtype=labels.dtype, device=device)
    with torch.no_grad():
        for i in range(n):
            f = fwd[i:i + 1].to(device)
            count += (FL.warp_linear(images[i:i + 1, 0].to(device), f, grid)[0] > 0).int()
            wl[i] = FL.warp_nearest(labels[i:i + 1].to(device), f, grid)[0]
            del f
        atlas_mask = count * 2 >= n
        tmpl = FL.majority_vote(wl)
        del wl, count
        dist = distance_to_edge(atlas_mask, grid.spacing)
        fg = None if fg_mask is None else torch.as_tensor(np.asarray(fg_mask, bool), device=device)
        per, stats = {}, []
        for i in range(n):
            f = fwd[i].to(device)
            det = FL.jacobian_det_grid(f / s)
            st = fold_stats(det, atlas_mask, tmpl, f, grid.spacing, dist_mm=dist, n_labels=args.n_classes)
            stats.append(st)
            per[files[i][0]] = {"fold_pct": st["fold_pct"], "neardet_pct": st["neardet_pct"],
                                "n_clusters": len(st["cluster_sizes"]),
                                "fold_pct_template_mask": None if fg is None else FL.folding_pct(det, fg)}
            del f, det
    rec = {"group": spec["group"], "index": spec["index"], "size": n, "subjects": [f[0] for f in files],
           "step": step, "atlas_mask_voxels": int(atlas_mask.sum())}
    rec.update(summarize(stats))
    rec["fold_pct_template_mask"] = _mean([p["fold_pct_template_mask"] for p in per.values()])
    pe["ratio_to_dense"] = (pe["fold_pct"] / rec["fold_pct"]) if rec["fold_pct"] else None
    rec["patch_estimate"] = pe
    rec["per_subject"] = per
    rec["time_s"] = time.time() - t0
    log.info("%s[%d] (%d subjects): fold %.4f %%, near-det(0.3) %.3f %%, patch estimate %.4f %%, %d clusters, %.1f s",
             spec["group"], spec["index"], n, rec["fold_pct"] or 0.0, rec["neardet_pct"]["0.3"] or 0.0,
             pe["fold_pct"], rec["clusters"]["count"], rec["time_s"])
    return rec


# ------------------------------------------------------------------ comparisons / output
def _ratio(a, b):
    return a / b if (a is not None and b) else None


def _subject_values(records, group):
    vals = {}
    for r in records:
        if r["group"] == group:
            vals.update({k: v["fold_pct"] for k, v in r["per_subject"].items()})
    return vals


def _same_subjects(records, small, large):
    a, b = _subject_values(records, small), _subject_values(records, large)
    common = [k for k in a if k in b]
    if not common:
        return None
    x, y = _mean([a[k] for k in common]), _mean([b[k] for k in common])
    return {"subjects": len(common), small: x, large: y, "ratio": _ratio(x, y)}


def comparisons(records):
    """The four comparisons of design 5.2 (None where a group is missing)."""
    t32 = [r for r in records if r["group"] == "T32"]
    sampling = None
    if t32:
        r = t32[0]
        sampling = {"patch_fold_pct": r["patch_estimate"]["fold_pct"], "dense_fold_pct": r["fold_pct"],
                    "ratio": r["patch_estimate"]["ratio_to_dense"]}
    v8, t8 = _subject_values(records, "V8"), _subject_values(records, "T8")
    gen = None
    if v8 and t8:
        x, y = _mean(list(v8.values())), _mean(list(t8.values()))
        gen = {"V8_fold_pct": x, "T8_fold_pct": y, "ratio": _ratio(x, y)}
    return {"group_size_T8_vs_T32": _same_subjects(records, "T8", "T32"),
            "sampling_bias_T32_patch_vs_dense": sampling,
            "generalisation_V8_vs_T8": gen,
            "group_size_V8_vs_V32": _same_subjects(records, "V8", "V32")}


def _clean(o):
    """JSON-safe copy: non-finite floats -> None."""
    if isinstance(o, dict):
        return {k: _clean(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_clean(v) for v in o]
    if isinstance(o, float) and not math.isfinite(o):
        return None
    return o


def _f(v, fmt="%.4f"):
    return "-" if v is None else fmt % v


def table(records):
    head = "%-5s %3s %4s %9s %8s %8s %8s %9s %7s %6s %6s %8s %8s" % (
        "group", "idx", "n", "fold%", "nd0.2%", "nd0.3%", "nd0.5%", "patch%", "p/dense", "clust", "maxcl",
        "|d|fold", "|d|all")
    rows = [head, "-" * len(head)]
    for r in records:
        nd = r["neardet_pct"]
        rows.append("%-5s %3d %4d %9s %8s %8s %8s %9s %7s %6d %6s %8s %8s" % (
            r["group"], r["index"], r["size"], _f(r["fold_pct"]), _f(nd["0.2"], "%.3f"), _f(nd["0.3"], "%.3f"),
            _f(nd["0.5"], "%.3f"), _f(r["patch_estimate"]["fold_pct"]), _f(r["patch_estimate"]["ratio_to_dense"], "%.3f"),
            r["clusters"]["count"], _f(r["clusters"]["max_size"], "%d"), _f(r["median_abs_disp_mm"]["folded"], "%.2f"),
            _f(r["median_abs_disp_mm"]["all"], "%.2f")))
    return "\n".join(rows)


def _bad(msg):
    print("error: %s" % msg, file=sys.stderr)
    return EXIT_BAD_INPUT


def run(args):
    from inrgroup import compat
    from inrgroup.dataio import MANIFEST_NAME, TEMPLATE_MASK, case_files, load_fg_mask, read_manifest
    from inrgroup.model import ModelConfig, build_model
    from inrgroup.sampling import PatchSampler
    from inrgroup.stage import unsupported_message
    from inrgroup.train import git_sha

    if not os.path.isfile(args.checkpoint):
        return _bad("checkpoint %s not found" % args.checkpoint)
    manifest = os.path.join(args.export_root, MANIFEST_NAME)
    if not os.path.isfile(manifest):
        return _bad("export manifest %s not found" % manifest)
    ck = compat.torch_load(args.checkpoint)
    casc = ck.get("cascade") if isinstance(ck, dict) else None
    if casc is not None and not (isinstance(casc, dict) and casc.get("mode", "none") == "none"):
        return _bad("cascade checkpoints are not supported (%s): the patch estimates assume a single model"
                    % args.checkpoint)
    try:
        cfg = ModelConfig.from_dict(ck["model_config"])
    except (KeyError, TypeError, ValueError) as e:
        return _bad("checkpoint %s has no valid model_config: %s" % (args.checkpoint, e))
    msg = unsupported_message(cfg, "scripts/diagnose_folds.py")
    if msg:
        return _bad("%s: %s" % (args.checkpoint, msg))
    rows = read_manifest(manifest)
    try:
        train_files = case_files(rows, args.export_root, "train", args.label_set, shape=cfg.grid_shape)
        val_files = case_files(rows, args.export_root, "val", args.label_set, shape=cfg.grid_shape)
        specs, skipped = build_groups(train_files, val_files, args.val_n, args.val_groups, args.train_groups,
                                      args.train_group_size)
    except ValueError as e:
        return _bad(e)
    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        log.warning("CUDA is not available: falling back to cpu")
        device = torch.device("cpu")
    model = build_model(cfg).to(device).eval()
    try:
        model.load_state_dict(ck["model"])
    except (KeyError, RuntimeError) as e:
        return _bad("checkpoint weights do not match its model_config: %s" % str(e).splitlines()[0])
    step = ck.get("step")
    train_args = ck.get("args") or {}
    del ck
    fg_path = os.path.join(args.export_root, TEMPLATE_MASK)
    fg_mask = None
    if os.path.isfile(fg_path):
        fg_mask = load_fg_mask(fg_path)
        if tuple(fg_mask.shape) != model.grid.shape:
            return _bad("template mask %s does not match the grid %s" % (fg_mask.shape, model.grid.shape))
    else:
        log.warning("no %s: patch centers are drawn uniformly", fg_path)
    align = args.patch_align if args.patch_align is not None else str(train_args.get("patch_align", "off"))
    try:
        sampler = PatchSampler(model.grid, args.patches, args.patch_size, float(train_args.get("patch_spacing", 1.0)),
                               fg_mask, FG_FRACTION, int(train_args.get("seed", 0)), align=align)
    except ValueError as e:
        return _bad(e)
    log.info("checkpoint %s (step %s, %s), %d groups, device %s", args.checkpoint, step, cfg.deformation,
             len(specs), device)
    records = []
    for spec in specs:
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(device)
        rec = diagnose_group(model, spec, sampler, device, args, fg_mask, step)
        rec["gpu_peak"] = compat.gpu_memory_stats(device)
        records.append(rec)
    out = {"checkpoint": os.path.abspath(args.checkpoint), "step": step, "model_config": cfg.to_dict(),
           "args": vars(args), "patch_sampler": {"patches": args.patches, "patch_size": args.patch_size,
                                                 "patch_spacing": sampler.patch_spacing, "fg_fraction": FG_FRACTION, "align": sampler.align,
                                                 "seed": sampler.seed, "template_mask": fg_mask is not None},
           "records": records, "skipped": skipped, "comparisons": comparisons(records),
           "git_sha": git_sha(), "torch": torch.__version__, "device": str(device)}
    path = os.path.abspath(args.out)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = path + ".tmp%d" % os.getpid()
    with open(tmp, "w") as f:
        json.dump(_clean(out), f, indent=1, sort_keys=True)
    os.replace(tmp, path)
    print(table(records), flush=True)
    print(json.dumps(_clean(out["comparisons"]), sort_keys=True), flush=True)
    log.info("wrote %s", path)
    return 0


def main(argv=None):
    args = build_parser().parse_args(argv)
    try:
        return run(args)
    except Exception as e:  # noqa: BLE001 - exit 1 with a hint
        from inrgroup import compat
        log.exception("diagnostic failed")
        if compat.is_oom(e):
            print("error: out of memory: lower --point-chunk (and --subject-chunk)", file=sys.stderr)
        return 1


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(levelname)s %(message)s")
    sys.exit(main())
