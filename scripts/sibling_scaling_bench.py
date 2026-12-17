"""Scaling benchmark of the sibling model (brain-group-rad, TF 2.10, tf10_nv.sif, Python 3.8) on
npy_v3 groups: the same records as scripts/scaling_bench.py, for one group per process.

    PYTHONDONTWRITEBYTECODE=1 python scripts/sibling_scaling_bench.py --sibling-repo BGR \
        --checkpoint BGR_RESULTS/r1_v3_gB/ckpt/last --export-root R --subjects-file D/group_N101.txt \
        --config r1_v3_gB_rc2 [--recenter 2] [--reps 2] [--field-store auto|ram|disk] --out D/sibling_..._N101.json

Run from OUR repository (the working directory is never the sibling clone). The sibling code is
imported read-only from --sibling-repo (sys.path; bytecode writing is switched off before the
first import), the same internals as its own timing harness (scripts/timing/time_ours.py
--fields-only, paper Table 2): `inference.cli.parse_args` (deform branch, TTA none, internal
check off), `inference.predict` (setup_device, _setup_levels, _setup_tta, _load), the host store
of `inference.store` (estimate_store_gb / choose_store), `inference.runner.StreamedRunner`,
`inference.canonical.to_canonical` and `inference.recenter.Recenterer`. Nothing is written into
the sibling repository; temporary files go to --tmp-dir (default $TMPDIR).

Differences to time_ours.py --fields-only, all for scale (N up to 708):
* the images are the npy_v3 image.npy arrays of the subject list (the arrays the sibling model
  was trained on, 160 x 224 x 192 at 1 mm), read before the clock starts, instead of processed
  NIfTI folders (no labels, no grid-reference check);
* without re-centring every canonical (fwd, inv) pair is checked for non-finite values and
  dropped in the sink (time_ours.py keeps all of them in a dict, 165 MB per subject);
* with --recenter K the original fields go to the RAM recenterer of time_ours.py
  (``--field-store ram``) or to the sibling's own Recenterer, which writes them as .npy files in
  --tmp-dir as its predict.py does (``disk``); ``auto`` picks ram iff images + fields fit in
  `FIELD_RAM_FRACTION` of the memory budget. The corrected fields of the last round are checked
  and dropped (time_ours.py keeps them);
* the host store is the sibling's rule (RAM iff its estimate <= 0.7 x budget, else a disk store
  in --tmp-dir) with the budget reduced by the RAM the field store needs;
* a disk-space check before the run: if the disk store + field files exceed the free space of
  --tmp-dir the configuration is skipped (status skipped, exit 4).

Timed (per rep, rep 0 cold incl. TF tracing for a new group size, reps >= 1 warm): runner.run
with the sink (network levels, integration, fields to host numpy), then the re-centring rounds.
Phases: ``runner_levels_s`` / ``runner_gpu_peak_mib`` (the runner's own per-stage timing and TF
GPU peak), ``sink_s``, ``model_and_fields_s``, ``recenter_s`` (+ its per-round record).
Out-of-memory (TF ResourceExhaustedError, MemoryError) is a result: status oom_gpu / oom_host,
exit 3.
"""
import argparse
import os
import shutil
import sys
import tempfile
import time
import traceback

sys.dont_write_bytecode = True
os.environ["PYTHONDONTWRITEBYTECODE"] = "1"

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

import numpy as np  # noqa: E402

import bench_common as BC  # noqa: E402

FIELD_RAM_FRACTION = 0.35
DISK_MARGIN = 1.1
DEFINITION = ("warm run (rep >= 1), images in host memory, model loaded once; timed: sibling StreamedRunner deform "
              "(full-resolution fwd + inv fields to host numpy via canonical.to_canonical) + re-centring rounds "
              "(inference.recenter); fields checked for non-finite values and dropped; no warping, no atlas, no "
              "NIfTI writes (brain-group-rad scripts/timing/time_ours.py --fields-only, at scale)")


def build_parser():
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    a = p.add_argument
    a("--sibling-repo", required=True, help="brain-group-rad clone (read only)")
    a("--checkpoint", required=True, help="sibling checkpoint (e.g. results/r1_v3_gB/ckpt/last)")
    a("--export-root", required=True)
    a("--subjects-file", required=True)
    a("--config", required=True)
    a("--recenter", type=int, default=2)
    a("--reps", type=int, default=2)
    a("--field-store", choices=("auto", "ram", "disk"), default="auto")
    a("--store", choices=("auto", "ram", "disk"), default="auto", help="the sibling's activation store")
    a("--tmp-dir", default=None, help="temporary files (default $TMPDIR)")
    a("--chunk-l1", type=int, default=None)
    a("--chunk-l2", type=int, default=None)
    a("--chunk-l4", type=int, default=None)
    a("--precision", choices=("checkpoint", "float32"), default="checkpoint")
    a("--gpu-sample-interval", type=float, default=1.0)
    a("--out", required=True)
    return p


def _first_line(e):
    s = str(e).strip()
    return s.splitlines()[0] if s else type(e).__name__


def classify_oom(exc):
    tf = sys.modules.get("tensorflow")
    if tf is not None and isinstance(exc, tf.errors.ResourceExhaustedError):
        return BC.STATUS_OOM_GPU
    if isinstance(exc, MemoryError) or "Unable to allocate" in str(exc):
        return BC.STATUS_OOM_HOST
    return None


def plan_memory(n, shape, store_est_gb, recenter, field_store, store, budget_gb, free_gb):
    """Field store and activation store kinds plus the disk need (GB) of one configuration."""
    vox = int(np.prod(shape))
    images_gb = n * 4 * vox / BC.BYTES_PER_GB
    fields_gb = (n * 2 * 3 * 4 * vox / BC.BYTES_PER_GB) if recenter else 0.0
    fs = field_store
    if fs == "auto":
        fs = "ram" if (not recenter or budget_gb is None
                       or images_gb + fields_gb <= FIELD_RAM_FRACTION * budget_gb) else "disk"
    ram_fields = fields_gb if (recenter and fs == "ram") else 0.0
    st = store
    if st == "auto":
        st = "ram" if (budget_gb is None or store_est_gb <= 0.7 * max(budget_gb - ram_fields, 0.0)) else "disk"
    disk = (store_est_gb if st == "disk" else 0.0) + (fields_gb if (recenter and fs == "disk") else 0.0)
    ok = free_gb is None or disk * DISK_MARGIN <= free_gb
    return {"images_gb": images_gb, "fields_gb": fields_gb, "field_store": fs if recenter else "none (dropped)",
            "store": st, "store_estimate_gb": store_est_gb, "budget_gb": budget_gb, "disk_need_gb": disk,
            "disk_free_gb": free_gb, "disk_ok": ok}


def fields_rep(PR, CN, RC, runner, images, shape, spacing, recenter, field_store, tmp):
    """One timed run (module docstring); returns the rep entry."""
    import tensorflow as tf

    class RamRecenterer(RC.Recenterer):     # scripts/timing/time_ours.py: originals in RAM
        def __init__(self, *x, **k):
            super(RamRecenterer, self).__init__(*x, **k)
            self.mem = {}

        def add(self, i, fwd, inv, moved):
            t = time.time()
            self.mem[(int(i), "fwd")] = np.asarray(fwd, np.float32)
            self.mem[(int(i), "inv")] = np.asarray(inv, np.float32)
            self.sum += fwd
            self.count += np.asarray(moved) > 0
            self.seen[int(i)] = True
            self.t_add += time.time() - t

        def load(self, i, kind):
            return self.mem[(int(i), kind)]

    n = int(images.shape[0])
    rc = None
    if recenter:
        cls = RamRecenterer if field_store == "ram" else RC.Recenterer
        rc = cls(recenter, n, shape, spacing, tmp)
    nf = {"fwd": 0, "inv": 0}
    t_sink = [0.0]

    def sink(i0, i1, res):
        t = time.time()
        for k in range(i1 - i0):
            i = i0 + k
            fwd_t, inv_t = CN.to_canonical("deform", PR._slice(res["A"], k), PR._slice(res["U1"], k),
                                           PR._slice(res["U1_inv"], k), tuple(shape), tuple(spacing))
            fwd, inv = fwd_t.numpy()[0], inv_t.numpy()[0]
            del fwd_t, inv_t
            if rc is not None:
                rc.add(i, fwd, inv, images[i])   # the subject image stands in for its moved image (time_ours.py)
            else:
                nf["fwd"] += int(np.count_nonzero(~np.isfinite(fwd)))
                nf["inv"] += int(np.count_nonzero(~np.isfinite(inv)))
            del fwd, inv
        t_sink[0] += time.time() - t

    t0 = time.time()
    summary = runner.run(images, "deform", sink)
    t_model = time.time() - t0
    t1 = time.time()
    rc_rec = None
    if rc is not None:
        def emit(i, fwd_c, inv_c):
            nf["fwd"] += int(np.count_nonzero(~np.isfinite(fwd_c)))
            nf["inv"] += int(np.count_nonzero(~np.isfinite(inv_c)))
            return images[i]
        try:
            rc_rec = rc.run(emit, images)
        finally:
            rc.close()
    t_rc = time.time() - t1
    total = time.time() - t0
    gpu = summary.get("gpu_peak_mb") or {}
    entry = {"total_s": total, "per_subject_s": total / n, "nonfinite": nf,
             "phases": {"model_and_fields": {"s": t_model}, "sink_host": {"s": t_sink[0]},
                        "recenter": {"s": t_rc}},
             "runner_levels_s": {k: float(v) for k, v in (summary.get("timing_s") or {}).items()},
             "runner_gpu_peak_mib": {k: float(v) for k, v in gpu.items()},
             "gpu_peak_alloc_mib": max([float(v) for v in gpu.values()] + [0.0]) if gpu else None,
             "rss_gb": BC.rss_gb(), "rss_peak_gb": BC.peak_rss_gb()}
    if rc_rec is not None:
        entry["recenter"] = {k: rc_rec.get(k) for k in ("rounds", "status", "centrality_by_round", "timing_s",
                                                         "tmp_gb", "inv_err")}
    del tf
    return entry


def main(argv=None):
    args = build_parser().parse_args(argv)
    try:
        keys = BC.read_group_list(args.subjects_file)
    except OSError as e:
        print("error: %s" % e, file=sys.stderr)
        return BC.EXIT_BAD_INPUT
    settings = dict(vars(args))
    rec = BC.Record(args.out, "sibling", args.config, len(keys), settings)
    repo = os.path.abspath(args.sibling_repo)
    rec.update(definition=DEFINITION, subjects_sha256=BC.list_sha256(args.subjects_file),
               repo=BC.git_head(HERE), repo_path=os.path.dirname(HERE), sibling_repo=repo, sibling_commit=BC.git_head(repo),
               python=sys.version.split()[0])
    rec.save()
    if not os.path.isfile(os.path.join(repo, "inference", "runner.py")):
        rec.finish(BC.STATUS_ERROR, message="bad input: %s is not a brain-group-rad clone" % repo)
        print("error: %s is not a brain-group-rad clone" % repo, file=sys.stderr)
        return BC.EXIT_BAD_INPUT
    if os.path.abspath(os.getcwd()).startswith(repo + os.sep) or os.path.abspath(os.getcwd()) == repo:
        rec.finish(BC.STATUS_ERROR, message="bad input: run from our repository, not inside the sibling clone")
        print("error: do not run inside the sibling clone", file=sys.stderr)
        return BC.EXIT_BAD_INPUT
    if repo not in sys.path:
        sys.path.insert(0, repo)
    tmp_root = args.tmp_dir or os.environ.get("TMPDIR") or tempfile.gettempdir()
    os.makedirs(tmp_root, exist_ok=True)
    sampler = BC.GpuSampler(args.gpu_sample_interval).start()
    try:
        rec.update(phase="load_model")
        from inference import cli
        from inference import predict as PR
        tmp_out = tempfile.mkdtemp(prefix="sib_bench_", dir=tmp_root)
        argv_s = ["run", "--checkpoint", args.checkpoint, "--processed-dir", args.export_root,
                  "--branches", "deform", "--out", tmp_out, "--overwrite", "--tta", "none", "--check-internal", "0",
                  "--subjects-file", args.subjects_file, "--precision", args.precision]
        for key in ("l1", "l2", "l4"):
            v = getattr(args, "chunk_" + key)
            if v is not None:
                argv_s += ["--chunk-" + key, str(v)]
        if args.recenter:
            argv_s += ["--recenter", str(args.recenter)]
        sargs = cli.parse_args(argv_s)
        PR.setup_device(sargs)
        import tensorflow as tf
        from inference import canonical as CN
        from inference import recenter as RC
        from inference import runner as RN
        from inference import store as SToR
        CN.write_nifti = lambda *x, **k: None
        srec = PR._new_record(sargs, True)
        peek = PR._peek_config(sargs.checkpoint)
        plan = PR._setup_levels(sargs, srec, peek[0])
        tta_cfg = PR._setup_tta(sargs, srec, plan, peek[0])
        t = time.time()
        loaded = PR._load(sargs)
        rec.update(model_load_s=time.time() - t, tf=tf.__version__, level=loaded.level,
                   precision=loaded.precision, gpus=[d.name for d in tf.config.list_logical_devices("GPU")],
                   gpu_name=(BC.gpu_info() or [{}])[0].get("name"),
                   chunks={"l1": sargs.chunk_l1, "l2": sargs.chunk_l2, "l4": sargs.chunk_l4})
        rec.update(phase="load_images")
        t = time.time()
        shape = tuple(int(s) for s in CN.GRID_SHAPE)
        spacing = tuple(float(s) for s in CN.GRID_SPACING)
        try:
            images = BC.load_images(BC.resolve_cases(args.export_root, keys), shape)
        except (OSError, ValueError) as e:
            rec.finish(BC.STATUS_ERROR, message="bad input: %s" % e, gpu_sampler=sampler)
            print("error: %s" % e, file=sys.stderr)
            return BC.EXIT_BAD_INPUT
        n = int(images.shape[0])
        rec.update(load_images_s=time.time() - t, images_gb=images.nbytes / BC.BYTES_PER_GB,
                   input_range=[float(images.min()), float(images.max())])
        tdt = "float16" if loaded.precision["trainable"] == "mixed_float16" else "float32"
        est = SToR.estimate_store_gb(loaded.level, loaded.model_cfg, n, sargs.branches, tdt)
        budget = BC.mem_budget_gb()[0]
        mem = plan_memory(n, shape, est, args.recenter, args.field_store, args.store, budget, BC.free_disk_gb(tmp_root))
        rec.update(memory_plan=mem, tmp_dir=tmp_root)
        rec.save()
        if not mem["disk_ok"]:
            msg = "disk store + field files need %.0f GB x %.1f, %s has %.0f GB free" % (
                mem["disk_need_gb"], DISK_MARGIN, tmp_root, mem["disk_free_gb"])
            rec.finish(BC.STATUS_SKIPPED, message=msg, gpu_sampler=sampler)
            print("skipped: " + msg, file=sys.stderr)
            return BC.EXIT_SKIPPED
        store = SToR.choose_store(mem["store"], est, tmp_root)
        rec.update(store=getattr(store, "choice", {"kind": store.kind}))
        runner = RN.StreamedRunner(loaded, store, chunks={"l1": sargs.chunk_l1, "l2": sargs.chunk_l2,
                                                          "l4": sargs.chunk_l4}, plan=plan, tta=tta_cfg)
        rec.update(sibling_tmp_out=tmp_out)
        try:
            for r in range(args.reps):
                rec.update(phase="rep %d" % r)
                entry = fields_rep(PR, CN, RC, runner, images, shape, spacing, args.recenter,
                                   mem["field_store"], tmp_root)
                entry.update(rep=r, warm=r >= 1)
                rec.data["reps"].append(entry)
                rec.save()
                print("%s N %d rep %d: %.1f s (model + fields %.1f, recenter %.1f), non-finite %s" % (
                    args.config, n, r, entry["total_s"], entry["phases"]["model_and_fields"]["s"],
                    entry["phases"]["recenter"]["s"], entry["nonfinite"]), flush=True)
        finally:
            store.close()
            shutil.rmtree(tmp_out, ignore_errors=True)
        warm = BC.warm_reps(rec.data)
        peaks = [w.get("gpu_peak_alloc_mib") for w in rec.data["reps"] if w.get("gpu_peak_alloc_mib") is not None]
        rec.finish(BC.STATUS_OK, gpu_sampler=sampler, phase=None,
                   warm_total_s=float(np.mean([w["total_s"] for w in warm])),
                   gpu_peak_alloc_mib=max(peaks) if peaks else None)
        return BC.EXIT_OK
    except SystemExit as e:              # cli.parse_args -> parser.error
        rec.finish(BC.STATUS_ERROR, message="bad input: sibling argument parsing exited %s" % e.code,
                   gpu_sampler=sampler)
        return BC.EXIT_BAD_INPUT
    except Exception as e:  # noqa: BLE001
        status = classify_oom(e)
        if status is None and type(e).__name__ in ("PredictError", "LoaderError", "GridError"):
            rec.finish(BC.STATUS_ERROR, message="bad input: %s" % e, gpu_sampler=sampler)
            print("error: %s" % e, file=sys.stderr)
            return BC.EXIT_BAD_INPUT
        failed = {"phase_failed": rec.data.get("phase"), "failed_rep": len(rec.data["reps"])}
        if status is not None:
            rec.finish(status, message=_first_line(e), gpu_sampler=sampler, **failed)
            print("%s in %s: %s" % (status, failed["phase_failed"], _first_line(e)), file=sys.stderr)
            return BC.EXIT_OOM
        rec.finish(BC.STATUS_ERROR, message="%s: %s" % (type(e).__name__, e), traceback=traceback.format_exc(),
                   gpu_sampler=sampler, **failed)
        traceback.print_exc()
        return BC.EXIT_ERROR


if __name__ == "__main__":
    sys.exit(main())
