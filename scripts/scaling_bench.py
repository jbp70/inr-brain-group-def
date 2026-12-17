"""Scaling benchmark: inference time and memory of one groupwise registration against group size N
(paper framing B: can one model register groups of hundreds of subjects on one GPU?).

    python scripts/scaling_bench.py lists --export-root R --out-dir D [--sizes 101 202 404 708] [--seed 0]
    python scripts/scaling_bench.py run --checkpoint CKPT --export-root R --subjects-file D/group_N101.txt \
        --config NAME [--path stream|predict] [--two-pass] [--recenter K] [--svf-integration-grid coarse|fine] \
        [--reps 2] --out D/ours_NAME_N101.json
    python scripts/scaling_bench.py estimate [--checkpoint CKPT] [--sizes ...]
    python scripts/scaling_bench.py summarize --dir D

Timing definition (the sibling's paper Table 2, brain-group-rad scripts/timing/time_ours.py
--fields-only): warm run (rep 0 is cold, reps >= 1 warm), images already in host memory, model
loaded once, timed = generation of the full-resolution forward and inverse fields of the whole
group (fwd_i on the template grid, inv_i on subject i's grid, [X, Y, Z, 3] float32 mm), plus the
re-centring rounds with --recenter K; no image warping, no atlas, no NIfTI writes. Every field is
produced on the GPU, checked for non-finite values and dropped (nothing is kept beyond what the
next step needs). Per phase: wall time (CUDA synchronised), GPU peak allocated / reserved (torch,
reset per phase), host RSS; per process: host peak RSS and the nvidia-smi peak of this process
(CUDA context included). Each configuration runs in its own process; an out-of-memory error is a
result (status oom_gpu / oom_host, the phase that failed, exit 3).

Paths (``--path``):
* ``predict``: the code of `inrgroup.predict` (`_encode`, `fields.dense_maps` into host RAM,
  `DeformationModel.invert` per subject, `first_pass` for --two-pass, `recenter` plan / apply), the
  NIfTI writes, warps and atlas left out. Any deformation. Keeps the whole group's dense fields in
  host RAM and, for svf_coarse, the integrated u of every subject on the GPU (82.6 MB per subject
  with --svf-integration-grid fine), so it stops scaling at a few hundred subjects.
* ``stream`` (svf_coarse without a residual): `inrgroup.stream` (`encode_streamed` releases
  activations after use; `SVFFieldStream` integrates fwd / inv per subject chunk from the centred
  velocities). Nothing of size N x field is kept: with --recenter K the forward fields are
  integrated twice (once for the group mean, once for the corrected output) instead of being
  stored; with --two-pass the pass-1 moved images (host) and the pass-1 / pass-2 velocities are
  kept and every field is re-integrated where it is needed. Same fields as ``predict`` up to float
  rounding (tests).
"""
import argparse
import contextlib
import gc
import logging
import math
import os
import sys
import time
import traceback
import types

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
for p in (REPO, HERE):
    if p not in sys.path:
        sys.path.insert(0, p)

import numpy as np  # noqa: E402
import torch  # noqa: E402

import bench_common as BC  # noqa: E402
from inrgroup import compat  # noqa: E402
from inrgroup import fields as FL  # noqa: E402
from inrgroup import predict as PR  # noqa: E402
from inrgroup import recenter as RC  # noqa: E402
from inrgroup import stream as ST  # noqa: E402
from inrgroup.coords import Grid  # noqa: E402
from inrgroup.model import ModelConfig, build_model  # noqa: E402

log = logging.getLogger("scaling_bench")

PATHS = ("stream", "predict")
STORE_CHOICES = ("auto", "cuda", "cpu")
SAVE_EVERY_S = 30.0
DEFINITION = ("warm run (rep >= 1), images in host memory, model loaded once; timed: full-resolution fwd + inv "
              "fields of the whole group on the GPU (+ re-centring rounds with --recenter K), each field checked "
              "for non-finite values and dropped; no image warping, no atlas, no NIfTI writes")
PATH_NOTES = {
    "predict": "inrgroup.predict code path (dense maps of all N in host RAM, svf u cache of all N on the GPU)",
    "stream": "inrgroup.stream (activations released after use, fields integrated per subject chunk and dropped; "
              "with --recenter the forward fields are integrated twice instead of stored)"}


# ------------------------------------------------------------------ phases
class Phases(object):
    """Per-phase wall time (CUDA synchronised), torch GPU peaks (reset per phase) and host RSS;
    ``record`` (a `bench_common.Record`) gets the running phase name and is saved every
    `SAVE_EVERY_S` seconds."""

    def __init__(self, device, record=None):
        self.device = torch.device(device)
        self.cuda = self.device.type == "cuda"
        self.data = {}
        self.record = record
        self._saved = time.time()

    @contextlib.contextmanager
    def __call__(self, name):
        if self.record is not None:
            self.record.update(phase=name)
        if self.cuda:
            torch.cuda.synchronize(self.device)
            torch.cuda.reset_peak_memory_stats(self.device)
        t = time.time()
        yield
        if self.cuda:
            torch.cuda.synchronize(self.device)
        dt = time.time() - t
        e = self.data.setdefault(name, {"s": 0.0, "calls": 0})
        e["s"] += dt
        e["calls"] += 1
        if self.cuda:
            e["gpu_peak_alloc_mib"] = max(e.get("gpu_peak_alloc_mib", 0.0),
                                          torch.cuda.max_memory_allocated(self.device) / BC.MIB)
            e["gpu_peak_reserved_mib"] = max(e.get("gpu_peak_reserved_mib", 0.0),
                                             torch.cuda.max_memory_reserved(self.device) / BC.MIB)
        e["rss_gb"] = BC.rss_gb()
        e["rss_peak_gb"] = BC.peak_rss_gb()
        if self.record is not None and time.time() - self._saved > SAVE_EVERY_S:
            self.record.update(current_rep_phases=self.data)
            self.record.save()
            self._saved = time.time()


def _bounds(n, chunk):
    chunk = max(1, int(chunk))
    return [(s, min(s + chunk, n)) for s in range(0, n, chunk)]


def _nonfinite(t):
    return int((~torch.isfinite(t)).sum())


# ------------------------------------------------------------------ the two paths
def bench_stream(model, images, opt, ph):
    """One timed run of the streamed path (module docstring). Returns {nonfinite, ...}."""
    dev, grid = opt.device, model.grid
    n = int(images.shape[0])
    x = torch.from_numpy(images)[:, None]
    bounds = _bounds(n, opt.field_chunk)
    with ph("encode"):
        s1 = ST.SVFFieldStream(model.deformation, ST.encode_streamed(model, x, opt.encoder_chunk, opt.store), dev)
    s2 = None
    if opt.two_pass:
        moved = torch.empty(tuple(images.shape), dtype=torch.float32)
        for i0, i1 in bounds:
            with ph("pass1_fwd_fields"):
                f = s1.forward(i0, i1)
            with ph("pass1_warp"):
                moved[i0:i1] = FL.warp_linear(x[i0:i1, 0].to(dev), f, grid).cpu()
            del f
        with ph("encode_pass2"):
            s2 = ST.SVFFieldStream(model.deformation, ST.encode_streamed(model, moved[:, None], opt.encoder_chunk,
                                                                         opt.store), dev)
        del moved

    def fwd(i0, i1, tag):
        if s2 is None:
            with ph("fwd_fields" + tag):
                return s1.forward(i0, i1)
        with ph("fwd_fields" + tag):
            a, b = s2.forward(i0, i1), s1.forward(i0, i1)
        with ph("compose_fwd" + tag):       # T1 o T2: u = u2 + u1 o (id + u2) (predict.TWO_PASS_CONVENTION)
            return torch.stack([RC.compose_mm(a[k], b[k], grid) for k in range(i1 - i0)])

    def inv(i0, i1, tag):
        if s2 is None:
            with ph("inv_fields" + tag):
                return s1.inverse(i0, i1)
        with ph("inv_fields" + tag):
            e1, e2 = s1.inverse(i0, i1), s2.inverse(i0, i1)
        with ph("compose_inv" + tag):       # T2^-1 o T1^-1: e = e1 + e2 o (id + e1)
            return torch.stack([RC.compose_mm(e1[k], e2[k], grid) for k in range(i1 - i0)])

    nf = {"fwd": 0, "inv": 0}
    out = {}
    if opt.recenter <= 0:
        for i0, i1 in bounds:
            f = fwd(i0, i1, "")
            with ph("nonfinite_check"):
                nf["fwd"] += _nonfinite(f)
            if opt.on_fields is None:
                del f
            e = inv(i0, i1, "")
            with ph("nonfinite_check"):
                nf["inv"] += _nonfinite(e)
            if opt.on_fields is not None:   # tests: the final fields of subjects [i0, i1)
                opt.on_fields(i0, f, e)
                del f
            del e
    else:
        acc = torch.zeros(grid.shape + (3,), dtype=torch.float64, device=dev)
        for i0, i1 in bounds:
            f = fwd(i0, i1, "")
            with ph("recenter_mean"):
                acc += f.sum(0, dtype=torch.float64)
            del f
        with ph("recenter_plan"):
            plan = RC.plan_recentering((acc / n).float(), grid, opt.recenter)
        del acc
        for i0, i1 in bounds:
            f = fwd(i0, i1, "_final")
            e = inv(i0, i1, "_final")
            with ph("recenter_apply"):
                f = torch.stack([RC.compose_mm(plan.p_mm, f[k], grid) for k in range(i1 - i0)])
                e = torch.stack([RC.compose_mm(e[k], plan.q_mm, grid) for k in range(i1 - i0)])
            with ph("nonfinite_check"):
                nf["fwd"] += _nonfinite(f)
                nf["inv"] += _nonfinite(e)
            if opt.on_fields is not None:
                opt.on_fields(i0, f, e)
            del f, e
        out["centrality"] = {"before": RC.centrality(plan.means[0]), "predicted_after": RC.centrality(plan.means[-1])}
        del plan
    out["nonfinite"] = nf
    return out


def bench_predict(model, images, opt, ph):
    """One timed run of the predict code path without writes / warps / atlas (module docstring)."""
    dev, grid = opt.device, model.grid
    n = int(images.shape[0])
    deformation = model.deformation
    eopt = PR.ExportOptions(point_chunk=opt.point_chunk, subject_chunk=opt.subject_chunk,
                            inverse_iters=opt.inverse_iters, inverse_tol=opt.inverse_tol, device=str(dev),
                            recenter=opt.recenter)
    with ph("encode"):
        feats = PR._encode(model, images, opt.encoder_chunk, dev, opt.store)
    fp = None
    if opt.two_pass:
        with ph("pass1"):                  # dense maps + inverses + trilinear moved images, host RAM
            fp = PR.first_pass(deformation, feats, images, grid, eopt)
        del feats
        if dev.type == "cuda":
            torch.cuda.empty_cache()
        with ph("encode_pass2"):
            feats = PR._encode(model, fp.moved.numpy(), opt.encoder_chunk, dev, opt.store)
    with ph("dense_maps"):
        fwd, reg = FL.dense_maps(types.SimpleNamespace(deformation=deformation), feats, grid,
                                 point_chunk=opt.point_chunk, subject_chunk=opt.subject_chunk, device=dev,
                                 out_device="cpu", with_parts=True)
    comp = fwd
    if fp is not None:
        with ph("compose_fwd"):
            for i in range(n):
                fp.fwd[i] = RC.compose_mm(fwd[i].to(dev), fp.fwd[i].to(dev), grid).cpu()
        comp = fp.fwd
    plan = None
    out = {}
    if opt.recenter > 0:
        with ph("recenter_plan"):
            m0 = RC.group_mean(comp, dev)
            plan = RC.plan_recentering(m0.float(), grid, opt.recenter)
            del m0
        out["centrality"] = {"before": RC.centrality(plan.means[0]), "predicted_after": RC.centrality(plan.means[-1])}
    imgs = torch.from_numpy(images)
    nf = {"fwd": 0, "inv": 0}
    iters = []
    for i in range(n):
        with ph("inverse"):
            f = fwd[i].to(dev)
            reg_i = None if reg is None else reg[i].to(dev)
            mask = (fp.moved[i] if fp is not None else imgs[i]).to(dev) > 0
            e, st = deformation.invert(feats, i, f, reg_i, grid, opt.inverse_iters, opt.inverse_tol, mask=mask)
            iters.append(int(st["iters"]))
            del reg_i, mask
        if fp is not None:
            with ph("compose_inv"):
                f = comp[i].to(dev)
                e = RC.compose_mm(fp.inv[i].to(dev), e, grid)
        if plan is not None:
            with ph("recenter_apply"):
                f = RC.compose_mm(plan.p_mm, f, grid)
                e = RC.compose_mm(e, plan.q_mm, grid)
        with ph("nonfinite_check"):
            nf["fwd"] += _nonfinite(f)
            nf["inv"] += _nonfinite(e)
        if opt.on_fields is not None:
            opt.on_fields(i, f[None], e[None])
        del f, e
    out["nonfinite"] = nf
    out["inverse_iters_max"] = max(iters) if iters else 0
    return out


BENCH = {"stream": bench_stream, "predict": bench_predict}


# ------------------------------------------------------------------ estimates
def estimate(model, n, path, two_pass=False, store="cpu"):
    """Approximate memory (GB, 1e9 bytes) of one configuration: host (images, encoder store on
    the host, fields / moved images the path keeps) and GPU (encoder store on the GPU, the svf u
    cache of the predict path, chunk working memory not included)."""
    grid = model.grid
    img = 4 * int(np.prod(grid.shape))
    fld = ST.field_bytes(grid)
    sb = ST.store_bytes_per_subject(model)
    d = model.deformation
    svf = getattr(d, "name", None) == "svf_coarse"
    fine = svf and getattr(d, "integration_grid", "coarse") == "fine"
    store_b = sb["streamed_peak"] if path == "stream" else sb["full"]
    host = {"images": n * img}
    gpu = {}
    (host if store == "cpu" else gpu)["encoder_store"] = n * store_b
    if path == "stream":
        if two_pass:
            host["pass1_moved_images"] = n * img
            (host if store == "cpu" else gpu)["pass1_outputs"] = n * sb["outputs"]
    else:
        host["dense_fwd"] = n * fld
        if svf and d.residual:
            host["dense_residual"] = n * fld
        if two_pass:
            host["pass1_fwd_inv_moved"] = n * (2 * fld + img)
        if svf:
            gpu["svf_u_cache"] = n * (fld if fine else 3 * 4 * int(np.prod(d.coarse_grid_shape)))
    gb = lambda dd: {k: v / BC.BYTES_PER_GB for k, v in dd.items()}  # noqa: E731
    return {"host_gb": gb(host), "gpu_gb": gb(gpu), "host_total_gb": sum(host.values()) / BC.BYTES_PER_GB,
            "gpu_total_gb": sum(gpu.values()) / BC.BYTES_PER_GB,
            "per_subject_mb": {"image": img / 1e6, "field": fld / 1e6, "store_full": sb["full"] / 1e6,
                               "store_streamed_peak": sb["streamed_peak"] / 1e6, "outputs": sb["outputs"] / 1e6}}


def choose_store(requested, model, n, path, device, fraction, limit_gb=None):
    """'cuda' / 'cpu' for the encoder store: auto = cuda iff the estimated store fits in
    ``fraction`` of the GPU memory (of ``limit_gb`` if smaller)."""
    if device.type != "cuda":
        return torch.device("cpu"), {"requested": requested, "chosen": "cpu", "reason": "no cuda"}
    sb = ST.store_bytes_per_subject(model)
    need = n * (sb["streamed_peak"] if path == "stream" else sb["full"]) / BC.BYTES_PER_GB
    total = torch.cuda.get_device_properties(device).total_memory / BC.BYTES_PER_GB
    if limit_gb:
        total = min(total, float(limit_gb))
    if requested == "auto":
        chosen = "cuda" if need <= fraction * total else "cpu"
    else:
        chosen = requested
    return torch.device("cuda" if chosen == "cuda" else "cpu"), {
        "requested": requested, "chosen": chosen, "estimate_gb": need, "gpu_total_gb": total, "fraction": fraction}


# ------------------------------------------------------------------ run
def classify_oom(exc):
    """oom_gpu / oom_host for out-of-memory exceptions, else None."""
    if isinstance(exc, torch.cuda.OutOfMemoryError):
        return BC.STATUS_OOM_GPU
    msg = str(exc)
    if isinstance(exc, MemoryError) or "DefaultCPUAllocator" in msg or "can't allocate memory" in msg:
        return BC.STATUS_OOM_HOST
    if compat.is_oom(exc):
        return BC.STATUS_OOM_GPU if "cuda" in msg.lower() else BC.STATUS_OOM_HOST
    return None


def _load_model(path, device, args):
    ck = compat.torch_load(path)
    cfg = ModelConfig.from_dict(ck["model_config"])
    model = build_model(cfg).to(device).eval()
    model.load_state_dict(ck["model"])
    step = ck.get("step")
    del ck
    d = model.deformation
    if hasattr(d, "set_integration"):
        d.set_integration(args.svf_integration_grid, args.svf_integration_steps)
    elif args.svf_integration_grid != "coarse" or args.svf_integration_steps is not None:
        raise ValueError("--svf-integration-grid / --svf-integration-steps need an svf_coarse checkpoint (got %s)"
                         % cfg.deformation)
    return model, cfg, step


def cmd_run(args):
    if args.recenter < 0 or args.reps < 1 or args.encoder_chunk < 1 or args.field_chunk < 1:
        print("error: --recenter >= 0, --reps / --encoder-chunk / --field-chunk >= 1", file=sys.stderr)
        return BC.EXIT_BAD_INPUT
    try:
        keys = BC.read_group_list(args.subjects_file)
    except OSError as e:
        print("error: %s" % e, file=sys.stderr)
        return BC.EXIT_BAD_INPUT
    settings = {k: v for k, v in vars(args).items() if k != "func"}
    rec = BC.Record(args.out, "ours", args.config, len(keys), settings)
    rec.update(definition=DEFINITION, path_note=PATH_NOTES[args.path], subjects_sha256=BC.list_sha256(args.subjects_file),
               repo=BC.git_head(REPO), repo_path=REPO, torch=torch.__version__,
               pytorch_cuda_alloc_conf=os.environ.get("PYTORCH_CUDA_ALLOC_CONF"))
    rec.save()
    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        rec.finish(BC.STATUS_ERROR, message="CUDA is not available")
        print("error: CUDA is not available", file=sys.stderr)
        return BC.EXIT_BAD_INPUT
    if device.type == "cuda":
        if device.index is None:
            device = torch.device("cuda", torch.cuda.current_device())
        props = torch.cuda.get_device_properties(device)
        rec.update(gpu_name=props.name, gpu_total_mib=props.total_memory / BC.MIB)
        if args.gpu_mem_limit_gb:
            frac = min(1.0, args.gpu_mem_limit_gb * BC.BYTES_PER_GB / props.total_memory)
            torch.cuda.set_per_process_memory_fraction(frac, device)
            rec.update(gpu_mem_fraction=frac)
    sampler = BC.GpuSampler(args.gpu_sample_interval).start() if device.type == "cuda" else None
    phases = None
    try:
        rec.update(phase="load_model")
        t = time.time()
        try:
            model, cfg, step = _load_model(args.checkpoint, device, args)
            cases = BC.resolve_cases(args.export_root, keys)
        except (OSError, KeyError, ValueError) as e:
            rec.finish(BC.STATUS_ERROR, message="bad input: %s" % e, gpu_sampler=sampler)
            print("error: %s" % e, file=sys.stderr)
            return BC.EXIT_BAD_INPUT
        d = model.deformation
        if args.path == "stream" and (getattr(d, "name", None) != "svf_coarse" or d.residual):
            msg = "--path stream needs an svf_coarse checkpoint without a residual (got %s%s); use --path predict" % (
                cfg.deformation, " with a residual" if getattr(d, "residual", False) else "")
            rec.finish(BC.STATUS_ERROR, message="bad input: %s" % msg, gpu_sampler=sampler)
            print("error: %s" % msg, file=sys.stderr)
            return BC.EXIT_BAD_INPUT
        rec.update(model_load_s=time.time() - t, checkpoint_step=step, deformation=cfg.deformation,
                   svf_integration=model.deformation.integration_info()
                   if hasattr(model.deformation, "integration_info") else None,
                   n_parameters=model.n_parameters())
        rec.update(phase="load_images")
        t = time.time()
        try:
            images = BC.load_images(cases, cfg.grid_shape)
        except ValueError as e:
            rec.finish(BC.STATUS_ERROR, message="bad input: %s" % e, gpu_sampler=sampler)
            print("error: %s" % e, file=sys.stderr)
            return BC.EXIT_BAD_INPUT
        n = int(images.shape[0])
        rec.update(load_images_s=time.time() - t, images_gb=images.nbytes / BC.BYTES_PER_GB,
                   input_range=[float(images.min()), float(images.max())])
        store, store_rec = choose_store(args.store_device, model, n, args.path, device, args.store_fraction,
                                        args.gpu_mem_limit_gb)
        rec.update(store=store_rec, estimate=estimate(model, n, args.path, args.two_pass, store_rec["chosen"]))
        rec.save()
        opt = types.SimpleNamespace(device=device, store=store, encoder_chunk=args.encoder_chunk,
                                    field_chunk=args.field_chunk, point_chunk=args.point_chunk,
                                    subject_chunk=args.subject_chunk, inverse_iters=args.inverse_iters,
                                    inverse_tol=args.inverse_tol, recenter=args.recenter, two_pass=args.two_pass,
                                    on_fields=None)
        fn = BENCH[args.path]
        for r in range(args.reps):
            phases = Phases(device, rec)
            if device.type == "cuda":
                torch.cuda.reset_peak_memory_stats(device)
            t0 = time.time()
            res = fn(model, images, opt, phases)
            if device.type == "cuda":
                torch.cuda.synchronize(device)
            total = time.time() - t0
            entry = {"rep": r, "warm": r >= 1, "total_s": total, "per_subject_s": total / n, "phases": phases.data}
            entry.update(res)
            if device.type == "cuda":
                entry["gpu_peak_alloc_mib"] = max([p.get("gpu_peak_alloc_mib", 0.0) for p in phases.data.values()] + [0.0])
                entry["gpu_peak_reserved_mib"] = max([p.get("gpu_peak_reserved_mib", 0.0)
                                                      for p in phases.data.values()] + [0.0])
            rec.data["reps"].append(entry)
            rec.data.pop("current_rep_phases", None)
            phases = None
            rec.save()
            log.info("%s N %d rep %d: %.1f s (%.3f s / subject), non-finite %s", args.config, n, r, total, total / n,
                     res["nonfinite"])
            del res
            gc.collect()
            if device.type == "cuda":
                torch.cuda.empty_cache()
        warm = BC.warm_reps(rec.data)
        rec.finish(BC.STATUS_OK, gpu_sampler=sampler, phase=None,
                   warm_total_s=float(np.mean([w["total_s"] for w in warm])),
                   gpu_peak_alloc_mib=max([w.get("gpu_peak_alloc_mib", 0.0) for w in rec.data["reps"]] + [0.0]),
                   gpu_peak_reserved_mib=max([w.get("gpu_peak_reserved_mib", 0.0) for w in rec.data["reps"]] + [0.0]))
        return BC.EXIT_OK
    except Exception as e:  # noqa: BLE001  (OOM is a result; anything else exits 1 with the traceback)
        status = classify_oom(e)
        failed = {"phase_failed": rec.data.get("phase"), "failed_rep": len(rec.data["reps"]),
                  "failed_rep_phases": None if phases is None else phases.data}
        if status is not None:
            first = str(e).strip().splitlines()[0] if str(e).strip() else type(e).__name__
            rec.finish(status, message=first, gpu_sampler=sampler, **failed)
            log.error("%s N %d: %s in phase %s: %s", args.config, rec.data["n"], status, failed["phase_failed"], first)
            return BC.EXIT_OOM
        rec.finish(BC.STATUS_ERROR, message="%s: %s" % (type(e).__name__, e), traceback=traceback.format_exc(),
                   gpu_sampler=sampler, **failed)
        log.error("unexpected error:\n%s", traceback.format_exc())
        return BC.EXIT_ERROR


# ------------------------------------------------------------------ lists / estimate / summarize
def cmd_lists(args):
    try:
        meta = BC.write_group_lists(args.export_root, args.out_dir, args.sizes, args.seed, args.split, args.dataset)
    except (OSError, ValueError, KeyError) as e:
        print("error: %s" % e, file=sys.stderr)
        return BC.EXIT_BAD_INPUT
    for n in meta["sizes"]:
        print("N %d: %s (sha256 %s)" % (n, meta["lists"][str(n)]["file"], meta["lists"][str(n)]["sha256"][:16]))
    print("%d candidates (%s split%s), seed %d -> %s" % (meta["n_candidates"], args.split,
                                                         "" if args.dataset is None else ", " + args.dataset,
                                                         args.seed, args.out_dir))
    return BC.EXIT_OK


def cmd_estimate(args):
    if args.checkpoint:
        cfg = ModelConfig.from_dict(compat.torch_load(args.checkpoint)["model_config"])
    else:  # x2_svf2_nores: default widths, svf_coarse factor 2, no residual
        cfg = ModelConfig(deformation="svf_coarse", svf_factor=2, svf_steps=7, svf_residual=bool(args.residual))
    model = build_model(cfg).eval()
    if hasattr(model.deformation, "set_integration"):
        model.deformation.set_integration(args.svf_integration_grid)
    rows = []
    for n in args.sizes:
        for path in PATHS:
            if path == "stream" and (cfg.deformation != "svf_coarse" or cfg.svf_residual):
                continue
            for two in (False, True):
                for store in ("cuda", "cpu"):
                    e = estimate(model, n, path, two, store)
                    rows.append((n, path, two, store, e["host_total_gb"], e["gpu_total_gb"]))
    e = estimate(model, 1, "predict")
    print("per subject (MB): %s" % ", ".join("%s %.1f" % kv for kv in sorted(e["per_subject_mb"].items())))
    print("%5s %8s %8s %6s %10s %10s" % ("N", "path", "two_pass", "store", "host_GB", "gpu_GB"))
    for r in rows:
        print("%5d %8s %8s %6s %10.1f %10.1f" % r)
    return BC.EXIT_OK


def _status_of(rec, rc):
    st = rec.get("status") if rec else None
    if st in (None, BC.STATUS_RUNNING):
        if rc is None:
            return "not finished" if rec else "not run"
        if rc in (137, -9):
            return "killed (SIGKILL, rc %s: likely host OOM)" % rc
        return "died (rc %s)" % rc
    return st


def cmd_summarize(args):
    import json
    recs = []
    for name in sorted(os.listdir(args.dir)):
        if not name.endswith(".json") or name in (BC.LISTS_JSON, "summary.json"):
            continue
        path = os.path.join(args.dir, name)
        try:
            with open(path) as f:
                rec = json.load(f)
        except ValueError:
            continue
        if not isinstance(rec, dict) or "tool" not in rec:
            continue
        rc_path = path[:-5] + ".rc"
        rc = None
        if os.path.isfile(rc_path):
            try:
                with open(rc_path) as f:
                    rc = int(f.read().strip() or "0")
            except ValueError:
                rc = None
        warm = BC.warm_reps(rec)
        total = float(np.mean([w["total_s"] for w in warm])) if warm else None
        phases = {}
        for w in warm:
            for k, v in (w.get("phases") or {}).items():
                phases[k] = phases.get(k, 0.0) + float(v.get("s", v) if isinstance(v, dict) else v) / len(warm)
        n = rec.get("n")
        recs.append({"file": name, "tool": rec.get("tool"), "config": rec.get("config"), "n": n,
                     "status": _status_of(rec, rc), "rc": rc, "phase_failed": rec.get("phase_failed") or
                     (rec.get("phase") if rec.get("status") == BC.STATUS_RUNNING else None),
                     "message": rec.get("message"), "reps": len(rec.get("reps") or []),
                     "warm_total_s": total, "per_subject_s": None if total is None or not n else total / n,
                     "warm_phases_s": phases,
                     "gpu_peak_alloc_gib": _gib(rec.get("gpu_peak_alloc_mib")),
                     "gpu_peak_reserved_gib": _gib(rec.get("gpu_peak_reserved_mib")),
                     "gpu_nvidia_smi_gib": _gib(rec.get("gpu_used_max_mib_nvidia_smi")),
                     "host_peak_rss_gb": rec.get("host_peak_rss_gb"), "gpu_name": rec.get("gpu_name")})
    recs.sort(key=lambda r: (str(r["tool"]), str(r["config"]), r["n"] or 0))
    BC.write_json({"rows": recs, "definition": DEFINITION}, os.path.join(args.dir, "summary.json"))
    lines = ["| tool | config | N | status | warm total s | s / subject | GPU peak alloc / reserved GiB | "
             "GPU nvidia-smi GiB | host peak RSS GB | top phases (s) |", "|" + "---|" * 10]
    for r in recs:
        top = sorted(r["warm_phases_s"].items(), key=lambda kv: -kv[1])[:4]
        lines.append("| %s | %s | %s | %s%s | %s | %s | %s / %s | %s | %s | %s |" % (
            r["tool"], r["config"], r["n"], r["status"],
            "" if not r["phase_failed"] or r["status"] == BC.STATUS_OK else " (%s)" % r["phase_failed"],
            _f(r["warm_total_s"], 1), _f(r["per_subject_s"], 3), _f(r["gpu_peak_alloc_gib"], 1),
            _f(r["gpu_peak_reserved_gib"], 1), _f(r["gpu_nvidia_smi_gib"], 1), _f(r["host_peak_rss_gb"], 1),
            ", ".join("%s %.1f" % kv for kv in top)))
    text = "\n".join(lines) + "\n"
    with open(os.path.join(args.dir, "summary.md"), "w") as f:
        f.write(text)
    print(text)
    return BC.EXIT_OK


def _gib(mib):
    return None if mib is None else float(mib) / 1024.0


def _f(v, digits):
    if v is None or (isinstance(v, float) and math.isnan(v)):
        return "-"
    return "%.*f" % (digits, v)


# ------------------------------------------------------------------ CLI
def build_parser():
    p = argparse.ArgumentParser(prog="scripts/scaling_bench.py", description=__doc__.split("\n")[0])
    sub = p.add_subparsers(dest="command", required=True)

    s = sub.add_parser("lists", help="deterministic nested subject lists from the npy_v3 manifest")
    s.add_argument("--export-root", required=True)
    s.add_argument("--out-dir", required=True)
    s.add_argument("--sizes", type=int, nargs="+", default=list(BC.DEFAULT_SIZES))
    s.add_argument("--seed", type=int, default=0)
    s.add_argument("--split", default="train")
    s.add_argument("--dataset", default=None, help="only rows of this dataset (default: every dataset of the split)")
    s.set_defaults(func=cmd_lists)

    r = sub.add_parser("run", help="time one configuration on one group (own process per configuration)")
    a = r.add_argument
    a("--checkpoint", required=True)
    a("--export-root", required=True)
    a("--subjects-file", required=True, help="group list of the lists command (dataset/subject_dir per line)")
    a("--config", required=True, help="configuration name stored in the record")
    a("--path", choices=PATHS, default="stream")
    a("--two-pass", action="store_true")
    a("--recenter", type=int, default=0)
    a("--svf-integration-grid", choices=("coarse", "fine"), default="coarse")
    a("--svf-integration-steps", type=int, default=None)
    a("--encoder-chunk", type=int, default=8, help="subjects per encoder chunk")
    a("--store-device", choices=STORE_CHOICES, default="auto",
      help="encoder activation store: auto = cuda iff the estimate fits in --store-fraction of the GPU")
    a("--store-fraction", type=float, default=0.6)
    a("--field-chunk", type=int, default=4, help="stream: subjects per integration chunk")
    a("--point-chunk", type=int, default=131072, help="predict: template points per decoder chunk")
    a("--subject-chunk", type=int, default=32, help="predict: subjects per decoder chunk")
    a("--inverse-iters", type=int, default=50)
    a("--inverse-tol", type=float, default=1e-4)
    a("--reps", type=int, default=2, help="timed runs in a row (rep 0 cold, later reps warm)")
    a("--device", default="cuda")
    a("--gpu-mem-limit-gb", type=float, default=None, help="cap this process' CUDA allocator (local tests)")
    a("--gpu-sample-interval", type=float, default=1.0, help="nvidia-smi polling interval (s)")
    a("--out", required=True, help="JSON record")
    r.set_defaults(func=cmd_run)

    e = sub.add_parser("estimate", help="memory estimates per N (no data needed)")
    e.add_argument("--checkpoint", default=None, help="default: an x2-like config (svf_coarse factor 2)")
    e.add_argument("--residual", action="store_true", help="without --checkpoint: with an INR residual (x3b-like)")
    e.add_argument("--svf-integration-grid", choices=("coarse", "fine"), default="fine")
    e.add_argument("--sizes", type=int, nargs="+", default=list(BC.DEFAULT_SIZES))
    e.set_defaults(func=cmd_estimate)

    m = sub.add_parser("summarize", help="table of all records (*.json + *.rc) in a folder")
    m.add_argument("--dir", required=True)
    m.set_defaults(func=cmd_summarize)
    return p


def main(argv=None):
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(levelname)s %(message)s")
    args = build_parser().parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
