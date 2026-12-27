"""Inference time and memory of MultiMorph (Abulnaga et al., CVPR 2025) against group size N.

The baseline for the scaling figure. Imports Jay's MultiMorph clone read-only (``<dir>/src``:
build_atlas_inference.load_model, dataloader.SubGroupLoader3D, layers.group.Warp3d; the import
pattern of brain-group-rad's baselines/multimorph/run_multimorph_group.py) and times, for one group
of the first N subjects of ``--subjects-file``, the region that MultiMorph's own build_atlas times:
the forward pass (forward and inverse fields), warping the group and averaging it into the atlas.
Images and segmentation handling outside that region are not timed. Rep 0 is cold, later reps warm.

One process per N (``run``); an out-of-memory N is a result (status "oom", exit 0) so that the
SLURM loop stops at the first failing N. ``summarize`` prints a markdown table of a folder.

    python scripts/multimorph_scaling_bench.py run --multimorph-dir MM --processed-dir P \
        --subjects-file LIST --n 16 --out R/multimorph_N16.json [--device cuda] [--reps 2]
    python scripts/multimorph_scaling_bench.py summarize --dir R
"""
import argparse
import glob
import importlib
import json
import os
import resource
import sys
import time


def import_multimorph(mm_dir):
    """MultiMorph modules from ``<mm_dir>/src`` (read-only): (load_model, SubGroupLoader3D, Warp3d)."""
    src = os.path.join(mm_dir, "src")
    if not os.path.isdir(src):
        raise FileNotFoundError("no MultiMorph src/ in %s" % mm_dir)
    os.environ.setdefault("NEURITE_BACKEND", "pytorch")
    os.environ.setdefault("VXM_BACKEND", "pytorch")
    sys.path.insert(0, src)
    bai = importlib.import_module("build_atlas_inference")
    dl = importlib.import_module("dataloader")
    group = importlib.import_module("layers.group")
    return bai.load_model, dl.SubGroupLoader3D, group.Warp3d


def read_subjects(path, n):
    with open(path) as f:
        names = [line.strip() for line in f if line.strip()]
    if len(names) < n:
        raise ValueError("%s lists %d subjects, need %d" % (path, len(names), n))
    return names[:n]


def image_paths(processed_dir, names):
    out = []
    for s in names:
        d = s if s.endswith("_T1w") else s + "_T1w"
        p = os.path.join(processed_dir, d, "image.nii.gz")
        if not os.path.isfile(p):
            raise FileNotFoundError(p)
        out.append(p)
    return out


def timed_region(model, warp, image, sync):
    """MultiMorph's build_atlas timed region: fields (forward + inverse), warped group, atlas."""
    sync()
    t0 = time.perf_counter()
    fwd, inv = model(image)
    moved = warp(image, fwd)
    atlas = moved.mean(dim=1, keepdim=True)
    sync()
    dt = time.perf_counter() - t0
    del fwd, inv, moved, atlas
    return dt


def cmd_run(args, modules=None):
    import torch
    load_model, loader_cls, warp_cls = modules or import_multimorph(args.multimorph_dir)
    rec = {"tool": "multimorph", "n": args.n, "device": args.device, "reps": args.reps,
           "subjects_file": os.path.abspath(args.subjects_file), "model": args.model, "status": "error"}
    os.makedirs(os.path.dirname(os.path.abspath(args.out)) or ".", exist_ok=True)
    device = torch.device(args.device)
    cuda = device.type == "cuda"
    sync = torch.cuda.synchronize if cuda else (lambda: None)
    if args.threads:
        torch.set_num_threads(args.threads)
    rec["threads"] = torch.get_num_threads()
    if cuda:
        rec["gpu"] = torch.cuda.get_device_name(device)
    try:
        t = time.perf_counter()
        names = read_subjects(args.subjects_file, args.n)
        imgs = image_paths(args.processed_dir, names)
        segs = [os.path.join(os.path.dirname(p), "labels_%s.nii.gz" % args.label_name) for p in imgs]
        ds = loader_cls(data=imgs, labels=None, segmentations=segs, file_names=None, segmentation_to_one_hot=False)
        img_size = list(ds._get_img_size())
        image = ds[0]["image"].unsqueeze(0)            # [1, N, 1, *grid], as build_atlas's DataLoader batch
        rec.update(img_size=img_size, load_s=time.perf_counter() - t, input_shape=list(image.shape))
        model = load_model(args.model, img_size).to(device).eval()
        warp = warp_cls(img_size)
        warp = warp.to(device) if hasattr(warp, "to") else warp
        if cuda:
            torch.cuda.reset_peak_memory_stats(device)
        times = []
        with torch.no_grad():
            image = image.to(device)
            for _ in range(args.reps):
                times.append(timed_region(model, warp, image, sync))
        rec.update(status="ok", times_s=times, cold_s=times[0], warm_s=min(times[1:]) if len(times) > 1 else None)
    except Exception as e:  # out of memory is a result; anything else is reported as an error
        oom = isinstance(e, MemoryError) or "out of memory" in str(e).lower() \
            or type(e).__name__ == "OutOfMemoryError"
        rec.update(status="oom" if oom else "error", error="%s: %s" % (type(e).__name__, str(e)[:500]))
    if cuda:
        rec.update(gpu_peak_alloc_gib=torch.cuda.max_memory_allocated(device) / 2 ** 30,
                   gpu_peak_reserved_gib=torch.cuda.max_memory_reserved(device) / 2 ** 30)
    rec["host_maxrss_gib"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2 ** 20
    with open(args.out, "w") as f:
        json.dump(rec, f, indent=1)
    print(json.dumps({k: rec.get(k) for k in ("n", "status", "cold_s", "warm_s", "gpu_peak_alloc_gib",
                                              "host_maxrss_gib", "error")}))
    return 0 if rec["status"] in ("ok", "oom") else 1


def cmd_summarize(args):
    recs = []
    for p in sorted(glob.glob(os.path.join(args.dir, "multimorph_*.json"))):
        with open(p) as f:
            recs.append(json.load(f))
    recs.sort(key=lambda r: (r.get("device", ""), r.get("n", 0)))
    print("| tool | device | N | status | warm s | s / subject | cold s | GPU peak alloc / reserved GiB | "
          "host max RSS GiB |")
    print("|---|---|---|---|---|---|---|---|---|")
    for r in recs:
        w = r.get("warm_s")
        gpu = ("%.1f / %.1f" % (r["gpu_peak_alloc_gib"], r["gpu_peak_reserved_gib"])
               if "gpu_peak_alloc_gib" in r else "-")
        print("| multimorph | %s | %d | %s | %s | %s | %s | %s | %.1f |" % (
            r.get("device"), r.get("n", 0), r.get("status"), "-" if w is None else "%.2f" % w,
            "-" if w is None else "%.3f" % (w / r["n"]), "-" if r.get("cold_s") is None else "%.2f" % r["cold_s"],
            gpu, r.get("host_maxrss_gib", 0.0)))
    return 0


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run", help="time one group of N")
    r.add_argument("--multimorph-dir", required=True, help="MultiMorph clone with src/ and trained_models/")
    r.add_argument("--model", default=None, help="default <multimorph-dir>/trained_models/model_cvpr.pt")
    r.add_argument("--processed-dir", required=True, help="<subject>_T1w/image.nii.gz, one common grid")
    r.add_argument("--subjects-file", required=True, help="subject names or folders, one per line (first N used)")
    r.add_argument("--label-name", default="dkt31aseg",
                   help="labels_<name>.nii.gz next to each image (loaded as MultiMorph's loader expects; not timed)")
    r.add_argument("--n", type=int, required=True)
    r.add_argument("--device", default="cuda")
    r.add_argument("--reps", type=int, default=2, help="timed runs (rep 0 cold, later reps warm)")
    r.add_argument("--threads", type=int, default=0, help="torch CPU threads (0 = torch default)")
    r.add_argument("--out", required=True, help="JSON record")
    s = sub.add_parser("summarize", help="markdown table of the multimorph_*.json records of a folder")
    s.add_argument("--dir", required=True)
    args = ap.parse_args(argv)
    if args.cmd == "run":
        if args.model is None:
            args.model = os.path.join(args.multimorph_dir, "trained_models", "model_cvpr.pt")
        if args.n < 1 or args.reps < 1:
            ap.error("--n and --reps must be >= 1")
        return cmd_run(args)
    return cmd_summarize(args)


if __name__ == "__main__":
    sys.exit(main())
