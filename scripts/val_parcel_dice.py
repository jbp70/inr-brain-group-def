"""LUMIR-val parcel Dice in template space (test T2): pair and leave-one-out template Dice of the
validation groups on a fine label set (default the SynthSeg parcels ``synthfine`` of the npy_v3
export), overall, for the cortical parcels and for the rest, and per label.

    python scripts/val_parcel_dice.py --checkpoint CKPT --export-root R [--label-set synthfine] \
        [--lut R/label_luts.json] [--val-n 8] [--val-groups 2] [--point-chunk 131072] \
        [--subject-chunk 8] [--device cuda] --out JSON

Groups: `inrgroup.validate.build_val_groups` on the val cases of the export (manifest order), as
the trainer's validation. Fields: dense centred displacements at the voxel centres
(`fields.dense_maps`, default inference settings, no re-centring, as validation); labels pulled
into template space by nearest neighbour (`fields.warp_nearest`).

Labels: the contiguous ids 1 .. n - 1 of ``luts.<label set>.map`` (raw id -> contiguous id) in
the export's label_luts.json (the map must be one to one). Cortical: raw id in [1000, 3000) (the
sibling evaluator's ``metrics.is_cortical``: the DK parcels 1001-1035 / 2001-2035); non-cortical:
every other label (subcortical structures, unparcellated cortex, white matter, CSF).

Dice (`fields.hard_dice_per_label`, NaN where a label is absent in both maps):
* ``pair_dice``: every unordered pair (i, j) of a group; ``tmpl_dice_loo``: subject i vs the
  majority vote of the other subjects (`fields.majority_vote`, ties to the smaller label);
* per pair / subject the NaN-aware mean over the label subset (all, cortical, non-cortical), then
  the mean over the group's pairs / subjects, then the mean over the groups (NaNs skipped);
* per label: the NaN-aware mean over all pairs / subjects of all groups, with the counts.
Every metric also comes for the unwarped labels (``<metric>_identity``).

Exit 0 ok; 2 for a missing checkpoint / export / LUT, an unknown label set, a many-to-one LUT, an
invalid model_config, a grid mismatch or no val group (message on stderr); 1 for runtime errors
(CUDA OOM: lower --point-chunk / --subject-chunk).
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

log = logging.getLogger("val_parcel_dice")

EXIT_BAD_INPUT = 2
CORTICAL_RANGE = (1000, 3000)
LUT_NAME = "label_luts.json"
KINDS = ("pair_dice", "tmpl_dice_loo")
SUBSETS = ("", "_cortical", "_noncortical")


def build_parser():
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    a = p.add_argument
    a("--checkpoint", required=True, help="checkpoint of inrgroup.train (ckpt/best.pt or ckpt/last.pt)")
    a("--export-root", required=True, help="npy_v3 export (export_manifest.csv, label_luts.json)")
    a("--label-set", default="synthfine", help="labels_<set>.npy and the LUT of that set (default %(default)s)")
    a("--lut", default=None, help="label LUT JSON (default <export-root>/label_luts.json)")
    a("--val-n", type=int, default=8)
    a("--val-groups", type=int, default=2)
    a("--point-chunk", type=int, default=131072)
    a("--subject-chunk", type=int, default=8, help="subjects per encoder / decoder chunk (0 = whole group)")
    a("--device", default="cuda")
    a("--out", required=True, help="JSON output")
    return p


# ------------------------------------------------------------------ labels
def read_label_table(path, label_set="synthfine"):
    """{ids, raw_ids, names, cortical, n_labels} of ``label_set`` in a label_luts.json: the
    contiguous ids (0 excluded) in ascending order with their raw ids, names and the cortical
    flag (raw id in [1000, 3000)). ValueError for a missing file / set or a map that is not one
    to one."""
    if not os.path.isfile(path):
        raise ValueError("label LUT %s not found" % path)
    with open(path) as f:
        data = json.load(f)
    if data.get("remap_labels") is False:
        raise ValueError("%s: labels are not remapped (remap_labels false)" % path)
    luts = data.get("luts") or {}
    if label_set not in luts:
        raise ValueError("label set %r not in %s (sets: %s)" % (label_set, path, sorted(luts)))
    lut = luts[label_set]
    mp = {int(k): int(v) for k, v in (lut.get("map") or {}).items()}
    if not mp:
        raise ValueError("label set %r in %s has an empty map" % (label_set, path))
    if len(set(mp.values())) != len(mp):
        raise ValueError("label set %r in %s maps several raw ids to one id; the cortical grouping needs a "
                         "one-to-one LUT" % (label_set, path))
    inv = {v: k for k, v in mp.items()}
    names = lut.get("names") or {}
    ids = sorted(v for v in inv if v != 0)
    raw = [inv[j] for j in ids]
    return {"ids": ids, "raw_ids": raw, "names": [str(names.get(str(r), r)) for r in raw],
            "cortical": [CORTICAL_RANGE[0] <= r < CORTICAL_RANGE[1] for r in raw],
            "n_labels": lut.get("n_labels")}


# ------------------------------------------------------------------ Dice
def dice_arrays(wl, ids):
    """(pair [n_pairs, L], tmpl [N, L]) float64 numpy Dice of label maps wl [N, X, Y, Z] (one
    device) for the label ids ``ids``: all unordered pairs i < j, and each subject vs the
    leave-one-out majority vote."""
    from inrgroup import fields as FL
    n = int(wl.shape[0])
    ids = [int(v) for v in ids]
    pair = [FL.hard_dice_per_label(wl[i], wl[j], ids).cpu().numpy() for i in range(n) for j in range(i + 1, n)]
    tmpl = [FL.hard_dice_per_label(wl[i], FL.majority_vote(wl, loo_index=i), ids).cpu().numpy() for i in range(n)]
    empty = np.zeros((0, len(ids)), np.float64)
    return (np.stack(pair) if pair else empty), (np.stack(tmpl) if tmpl else empty)


def _row_means(a, sel):
    """NaN-aware mean over the selected label columns per row of a [R, L] (NaN if none finite)."""
    sub = a[:, sel]
    fin = np.isfinite(sub)
    cnt = fin.sum(1)
    tot = np.where(fin, sub, 0.0).sum(1)
    return np.where(cnt > 0, tot / np.maximum(cnt, 1), np.nan)


def _nanmean(v):
    v = np.asarray(v, np.float64)
    v = v[np.isfinite(v)]
    return float(v.mean()) if v.size else float("nan")


def group_summary(arrays, cortical):
    """Metrics of one group from `dice_arrays` output (pair, tmpl) and the cortical flags [L]."""
    cort = np.asarray(cortical, bool)
    sel = {"": np.ones_like(cort), "_cortical": cort, "_noncortical": ~cort}
    out = {}
    for kind, a in zip(KINDS, arrays):
        for suffix in SUBSETS:
            out[kind + suffix] = _nanmean(_row_means(a, sel[suffix])) if a.shape[0] else float("nan")
    return out


def summarize(groups_arrays, table):
    """(metrics, per_label, per_group): per_group = `group_summary` of every group; metrics = their
    NaN-aware mean over the groups; per_label = one
    dict per label (id, raw_id, name, cortical, pair_dice, tmpl_dice_loo, n_pairs, n_subjects)
    over all pairs / subjects of all groups. ``table``: `read_label_table` output (or a dict with
    ids, raw_ids, names, cortical)."""
    per_group = [group_summary(a, table["cortical"]) for a in groups_arrays]
    metrics = {k + s: _nanmean([g[k + s] for g in per_group]) for k in KINDS for s in SUBSETS}
    allp = np.concatenate([a[0] for a in groups_arrays], 0)
    allt = np.concatenate([a[1] for a in groups_arrays], 0)
    per_label = []
    for c, lid in enumerate(table["ids"]):
        p, t = allp[:, c], allt[:, c]
        per_label.append({"id": int(lid), "raw_id": int(table["raw_ids"][c]), "name": table["names"][c],
                          "cortical": bool(table["cortical"][c]), "pair_dice": _nanmean(p),
                          "tmpl_dice_loo": _nanmean(t), "n_pairs": int(np.isfinite(p).sum()),
                          "n_subjects": int(np.isfinite(t).sum())})
    return metrics, per_label, per_group


# ------------------------------------------------------------------ CLI
def _clean(o):
    """JSON-safe copy: non-finite floats -> None."""
    if isinstance(o, dict):
        return {k: _clean(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_clean(v) for v in o]
    if isinstance(o, float) and not math.isfinite(o):
        return None
    return o


def _bad(msg):
    print("error: %s" % msg, file=sys.stderr)
    return EXIT_BAD_INPUT


def run(args):
    from inrgroup import compat
    from inrgroup import fields as FL
    from inrgroup.dataio import MANIFEST_NAME, case_files, read_manifest
    from inrgroup.model import ModelConfig, build_model
    from inrgroup.train import git_sha
    from inrgroup.validate import build_val_groups

    if not os.path.isfile(args.checkpoint):
        return _bad("checkpoint %s not found" % args.checkpoint)
    manifest = os.path.join(args.export_root, MANIFEST_NAME)
    if not os.path.isfile(manifest):
        return _bad("export manifest %s not found" % manifest)
    lut_path = args.lut or os.path.join(args.export_root, LUT_NAME)
    try:
        table = read_label_table(lut_path, args.label_set)
    except ValueError as e:
        return _bad(e)
    ck = compat.torch_load(args.checkpoint)
    try:
        cfg = ModelConfig.from_dict(ck["model_config"])
    except (KeyError, TypeError, ValueError) as e:
        return _bad("checkpoint %s has no valid model_config: %s" % (args.checkpoint, e))
    try:
        files = case_files(read_manifest(manifest), args.export_root, "val", args.label_set, shape=cfg.grid_shape)
    except ValueError as e:
        return _bad(e)
    groups = build_val_groups(files, args.val_n, args.val_groups)
    if not groups:
        return _bad("no val group (%d val cases, --val-n %d, --val-groups %d)" % (len(files), args.val_n,
                                                                                  args.val_groups))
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
    del ck
    grid = model.grid
    ids = table["ids"]
    sc = int(args.subject_chunk) if args.subject_chunk else None      # 0 = whole group at once
    log.info("checkpoint %s (step %s, %s), %d val groups of %s, %d labels (%d cortical), device %s",
             args.checkpoint, step, cfg.deformation, len(groups), [g.n for g in groups], len(ids),
             sum(table["cortical"]), device)
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    warped, ident, timing, unknown = [], [], [], set()
    for k, g in enumerate(groups):
        t0 = time.time()
        with torch.no_grad():
            if sc:
                feats = model.encode(g.images, chunk=sc, store_device=device)
            else:
                feats = model.encode(g.images.to(device))
            fwd = FL.dense_maps(model, feats, grid, args.point_chunk, sc, device=device)
            del feats
            labels = g.labels.to(device)
            unknown |= set(torch.unique(labels).tolist()) - set(ids) - {0}
            wl = FL.warp_nearest(labels, fwd, grid)
            del fwd
            t1 = time.time()
            warped.append(dice_arrays(wl, ids))
            ident.append(dice_arrays(labels, ids))
            del wl, labels
        timing.append({"fields_s": t1 - t0, "dice_s": time.time() - t1})
        log.info("group %d (%d subjects): fields %.1f s, Dice %.1f s", k, g.n, timing[-1]["fields_s"],
                 timing[-1]["dice_s"])
    if unknown:
        log.warning("label ids not in the %s table (ignored): %s", args.label_set, sorted(unknown)[:20])
    metrics, per_label, per_group = summarize(warped, table)
    m_id, pl_id, pg_id = summarize(ident, table)
    metrics.update({k + "_identity": v for k, v in m_id.items()})
    for a, b in zip(per_label, pl_id):
        a["pair_dice_identity"] = b["pair_dice"]
        a["tmpl_dice_loo_identity"] = b["tmpl_dice_loo"]
    out = {"checkpoint": os.path.abspath(args.checkpoint), "step": step, "model_config": cfg.to_dict(),
           "label_set": args.label_set, "lut": os.path.abspath(lut_path),
           "labels": {"count": len(ids), "cortical": int(sum(table["cortical"])), "n_labels": table["n_labels"],
                      "unknown_ids": sorted(int(v) for v in unknown)},
           "groups": [{"index": k, "size": g.n, "cases": g.names} for k, g in enumerate(groups)],
           "metrics": metrics, "per_label": per_label,
           "per_group": [dict(index=k, metrics=pg, metrics_identity=pi, timing_s=timing[k])
                         for k, (pg, pi) in enumerate(zip(per_group, pg_id))],
           "gpu_peak": compat.gpu_memory_stats(device), "args": vars(args), "git_sha": git_sha(),
           "torch": torch.__version__, "device": str(device)}
    path = os.path.abspath(args.out)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = path + ".tmp%d" % os.getpid()
    with open(tmp, "w") as f:
        json.dump(_clean(out), f, indent=1, sort_keys=True)
    os.replace(tmp, path)
    print("%s step %s: pair Dice %.4f (cortical %.4f, non-cortical %.4f), LOO template Dice %.4f (cortical %.4f, "
          "non-cortical %.4f); identity pair %.4f / LOO %.4f" % (
              args.checkpoint, step,
              metrics["pair_dice"], metrics["pair_dice_cortical"], metrics["pair_dice_noncortical"],
              metrics["tmpl_dice_loo"], metrics["tmpl_dice_loo_cortical"], metrics["tmpl_dice_loo_noncortical"],
              metrics["pair_dice_identity"], metrics["tmpl_dice_loo_identity"]), flush=True)
    log.info("wrote %s", path)
    return 0


def main(argv=None):
    args = build_parser().parse_args(argv)
    try:
        return run(args)
    except Exception as e:  # noqa: BLE001 - exit 1 with a hint
        from inrgroup import compat
        log.exception("val parcel Dice failed")
        if compat.is_oom(e):
            print("error: out of memory: lower --point-chunk (and --subject-chunk)", file=sys.stderr)
        return 1


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(levelname)s %(message)s")
    sys.exit(main())
