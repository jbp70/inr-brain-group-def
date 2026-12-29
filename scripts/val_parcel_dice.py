"""LUMIR-val parcel Dice in template space (test T2): pair and leave-one-out template Dice of the
validation groups on a fine label set (default the SynthSeg parcels ``synthfine`` of the npy_v3
export), overall, for the cortical parcels and for the rest, and per label.

    python scripts/val_parcel_dice.py --checkpoint CKPT --export-root R [--label-set synthfine] \
        [--lut R/label_luts.json] [--val-n 8] [--val-groups 2] [--point-chunk 131072] \
        [--subject-chunk 8] [--device cuda] --out JSON

Groups: `inrgroup.validate.build_val_groups` on the val cases of the export (manifest order), as
the trainer's validation. Fields: dense centred displacements at the voxel centres
(`fields.dense_maps`, default inference settings, no re-centring, as validation; for a cascade
checkpoint the composed fwd of `cascade.CascadeRuntime.dense_fields`); labels pulled into
template space by nearest neighbour (`fields.warp_nearest`). The label table and Dice functions
are those of `inrgroup.parcels` (re-exported here).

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
invalid model_config, an invalid / corrupt cascade record, a grid mismatch or no val group
(message on stderr); 1 for runtime errors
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

import torch  # noqa: E402

# The label table and Dice core live in inrgroup.parcels (shared with the validation parcel keys);
# re-exported here so the script's API is unchanged.
from inrgroup.parcels import (CORTICAL_RANGE, KINDS, LUT_NAME, SUBSETS, _nanmean, _row_means,  # noqa: E402,F401
                              dice_arrays, group_summary, read_label_table, summarize)

log = logging.getLogger("val_parcel_dice")

EXIT_BAD_INPUT = 2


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
    from inrgroup.cascade import CascadeError, load_runtime
    from inrgroup.dataio import MANIFEST_NAME, case_files, read_manifest
    from inrgroup.model import ModelConfig, build_model
    from inrgroup.stage import unsupported_message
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
    msg = unsupported_message(cfg, "scripts/val_parcel_dice.py")
    if msg:
        return _bad("%s: %s; the training run's --val-parcels gives the parcel keys" % (args.checkpoint, msg))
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
    try:
        runtime = load_runtime(ck, model, device)
    except CascadeError as e:
        return _bad("checkpoint %s: %s" % (args.checkpoint, e))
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
            if runtime is not None:      # cascade: the composed fwd of all passes
                fwd = runtime.dense_fields(g.images.to(device), encoder_chunk=sc, point_chunk=args.point_chunk,
                                           subject_chunk=sc).fwd
            else:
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
