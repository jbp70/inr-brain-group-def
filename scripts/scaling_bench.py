"""Scaling benchmark: inference time and memory of one groupwise registration against group size N
(paper framing B: can one model register groups of hundreds of subjects on one GPU?).

    python scripts/scaling_bench.py lists --export-root R --out-dir D [--sizes 101 202 404 708] [--seed 0]
    python scripts/scaling_bench.py run --checkpoint CKPT --export-root R --subjects-file D/group_N101.txt \
        --config NAME [--path stream|predict|export] [--fields-only] [--two-pass] [--recenter K] \
        [--svf-integration-grid coarse|fine] [--reps 2] [--export-dir DIR] [--keep-export] [--label-set train18] \
        [--write-workers 2] [--no-pin-store] [--spill-dir DIR] --out D/ours_NAME_N101.json
    python scripts/scaling_bench.py estimate [--checkpoint CKPT] [--sizes ...] [--n-labels 19]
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
* ``export``: `inrgroup.stream_export.export_streamed`, the code of ``predict --stream-export``
  (svf_coarse without a residual: plain, --two-pass, and recursive / frozen cascade checkpoints,
  which the other two paths refuse). Per pass only the velocities are kept; dense fields are
  recomputed per chunk of --field-chunk subjects. With ``--fields-only`` the timing definition
  above (final fwd + inv per subject, checked and dropped; bit-identical to ``predict``'s fields,
  tests). Without it the full export (fwd, inv, moved, moved_seg per subject, atlas, atlas_seg,
  predict.json) is written to <--export-dir>/<config>_N<n>_rep<r> on node-local disk: images in host
  memory, model loaded once, labels (labels_<--label-set>.npy) read per subject during the export,
  timed = encode(s) + sweeps + warps + vote + writes until the last file is closed; its size on disk
  is recorded (export_bytes, export_mb_per_subject) and the folder deleted unless --keep-export
  (sizing and deletion not timed). The record keeps the exporter's ``stream`` info per rep (pinned
  staging, spill, phase timings, writer busy seconds, sampled anonymous / resident host peaks).
  ``--spill-dir DIR`` (export, cpu store): the images, velocities and encoder store live in
  scratch files under DIR (node-local disk) instead of host memory.

The cpu store of ``stream`` / ``export`` copies through a ring of 4 pinned 32 MiB staging buffers
(`stream.StagedCopier`) and reuses released host chunks; ``--no-pin-store`` uses plain blocking
pageable copies instead (both bit-identical).
"""
import argparse
import contextlib
import gc
import logging
import math
import os
import shutil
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
from inrgroup import cascade as CC  # noqa: E402
from inrgroup import compat  # noqa: E402
from inrgroup import fields as FL  # noqa: E402
from inrgroup import predict as PR  # noqa: E402
from inrgroup import recenter as RC  # noqa: E402
from inrgroup import stage as STG  # noqa: E402
from inrgroup import stream as ST  # noqa: E402
from inrgroup import stream_export as SE  # noqa: E402
from inrgroup.coords import Grid  # noqa: E402
from inrgroup.model import ModelConfig, build_model  # noqa: E402

log = logging.getLogger("scaling_bench")

PATHS = ("stream", "predict", "export")
STORE_CHOICES = ("auto", "cuda", "cpu")
SAVE_EVERY_S = 30.0
DEFAULT_N_LABELS = 19       # train18: 18 structures + background (vote planes of the export estimate)
DEFINITION = ("warm run (rep >= 1), images in host memory, model loaded once; timed: full-resolution fwd + inv "
              "fields of the whole group on the GPU (+ re-centring rounds with --recenter K), each field checked "
              "for non-finite values and dropped; no image warping, no atlas, no NIfTI writes")
EXPORT_DEFINITION = ("warm run (rep >= 1), images in host memory, model loaded once; timed: the full streamed export "
                     "(encode(s), field sweeps, inverses, re-centring, warps, label reads per subject, majority vote, "
                     "atlas, NIfTI writes until the last file is closed) into --export-dir; sizing and deleting the "
                     "folder not timed")
PATH_NOTES = {
    "predict": "inrgroup.predict code path (dense maps of all N in host RAM, svf u cache of all N on the GPU)",
    "stream": "inrgroup.stream (activations released after use, fields integrated per subject chunk and dropped; "
              "with --recenter the forward fields are integrated twice instead of stored)",
    "export": "inrgroup.stream_export.export_streamed (predict --stream-export: per pass only the velocities are "
              "kept, dense fields recomputed per chunk of --field-chunk subjects; cascades supported)"}
CASCADE_PATH_MSG = "use --path export --fields-only for cascade checkpoints"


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
        s1 = ST.SVFFieldStream(model.deformation, ST.encode_streamed(model, x, opt.encoder_chunk, opt.store,
                                                                     pin_memory=opt.pin_store), dev)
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
                                                                         opt.store, pin_memory=opt.pin_store), dev)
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


def _dir_bytes(path):
    total = 0
    for root, _, files in os.walk(path):
        for f in files:
            total += os.path.getsize(os.path.join(root, f))
    return total


def bench_export(stages, images, opt, ph):
    """One timed run of the streamed exporter (module docstring): ``stages`` = the models of passes
    1..K, ``opt.mode`` "single" / "two_pass" / "cascade". ``opt.fields_only``: fields only; else a
    full export into <opt.export_dir>/<opt.config>_N<n>_rep<opt.rep>, sized and deleted (unless
    ``opt.keep_export``). The returned ``untimed_s`` (sizing, deletion) is subtracted by `cmd_run`."""
    dev = opt.device
    n = int(images.shape[0])
    grid = stages[-1].grid
    eopt = PR.ExportOptions(point_chunk=opt.point_chunk, subject_chunk=opt.subject_chunk,
                            inverse_iters=opt.inverse_iters, inverse_tol=opt.inverse_tol, device=str(dev),
                            recenter=opt.recenter)
    sopt = SE.StreamOptions(field_chunk=opt.field_chunk, write_workers=opt.write_workers, pin_store=opt.pin_store,
                            spill_dir=getattr(opt, "spill_dir", None))
    out = {}
    if opt.fields_only:
        hook = None
        if opt.on_fields is not None:      # tests: the final pair of subject i
            def hook(i, f, e):
                opt.on_fields(i, f[None], e[None])
        res = SE.export_streamed(stages, images, None, None, None, grid, None, eopt, sopt, None, opt.encoder_chunk,
                                 opt.store, opt.mode, runtime=opt.runtime, ph=ph, fields_only=True, on_fields=hook)
        out["nonfinite"] = res["nonfinite"]
        if res["centrality"] is not None:
            out["centrality"] = res["centrality"]
        out["stream"] = {"pinned": res["pinned"], "store_device": res["store_device"], "passes": res["passes"],
                         "field_chunk": int(opt.field_chunk), "pin_store": bool(opt.pin_store),
                         "timing_s": res["timing_s"], "gpu_peak_by_phase": res["gpu_peak_by_phase"],
                         **{k: res[k] for k in ("spill", "spill_bytes", "pinned_bytes", "host_peak_anon_gb",
                                                "host_peak_rss_sampled_gb")}}
        return out
    folder = os.path.join(opt.export_dir, "%s_N%d_rep%d" % (opt.config, n, opt.rep))
    if os.path.exists(folder):
        shutil.rmtree(folder)
    subjects = [{"subject": key, "dir": key.replace("/", "_")} for key in opt.case_keys]
    labels = opt.label_paths
    meta = {"checkpoint": opt.checkpoint, "config": opt.config, "encoder_chunk": opt.encoder_chunk,
            "store_device": str(opt.store), "gpu_peak_encode": None, "timing_s": {}}
    os.makedirs(opt.export_dir, exist_ok=True)
    free = BC.free_disk_gb(opt.export_dir)
    t = None
    try:
        rec = SE.export_streamed(stages, images, lambda i: np.load(labels[i]).astype(np.int32), subjects, np.eye(4),
                                 grid, folder, eopt, sopt, meta, opt.encoder_chunk, opt.store, opt.mode,
                                 runtime=opt.runtime, ph=ph)
        t = time.time()
        nbytes = _dir_bytes(folder)
        out.update(nonfinite=rec["nonfinite"], stream=rec["stream"], export_timing_s=rec["timing_s"],
                   inverse_summary=rec["inverse"]["summary"], recenter=rec.get("recenter"),
                   export_dir=folder, export_files=len(os.listdir(folder)), export_bytes=nbytes,
                   export_mb_per_subject=nbytes / 1e6 / n, export_disk_free_gb_before=free,
                   gpu_peak_encode=rec.get("gpu_peak_encode"), export_gpu_peak=rec.get("gpu_peak"))
    finally:
        t = time.time() if t is None else t
        if not opt.keep_export:
            shutil.rmtree(folder, ignore_errors=True)
    out["kept"] = bool(opt.keep_export)
    out["untimed_s"] = time.time() - t
    return out


BENCH = {"stream": bench_stream, "predict": bench_predict, "export": bench_export}


# ------------------------------------------------------------------ estimates
def estimate(model, n, path, two_pass=False, store="cpu", passes=1, n_labels=DEFAULT_N_LABELS, field_chunk=4,
             write_workers=2, fields_only=False, spill=False):
    """Approximate memory (GB, 1e9 bytes) of one configuration: host (images, encoder store on
    the host, fields / moved images the path keeps) and GPU (encoder store on the GPU, the svf u
    cache of the predict path; chunk working memory not included for stream / predict).

    ``path`` "export" (``passes`` K, 2 with ``two_pass``): host = images + K velocities per subject
    + the streamed encoder store with ``store`` cpu (transient during each encode) + the pinned
    staging ring of the cpu store (128 MiB) + the writer queue (2 x ``write_workers`` subjects of
    fwd, inv, moved, moved_seg) + the label prefetch; GPU = chunk working set (``field_chunk`` x K
    x field x ~3) + ``n_labels`` int16 vote planes + the float64 atlas / written-field sums + the
    int32 count (none of these with ``fields_only``, which keeps only the float64 re-centring sum),
    + store and velocities with ``store`` cuda. ``spill`` (cpu store): images, velocities and
    encoder store go to ``disk_gb`` (memory-mapped spill files) instead of the host."""
    grid = model.grid
    img = 4 * int(np.prod(grid.shape))
    vox = int(np.prod(grid.shape))
    fld = ST.field_bytes(grid)
    sb = ST.store_bytes_per_subject(model)
    d = model.deformation
    svf = getattr(d, "name", None) == "svf_coarse"
    fine = svf and getattr(d, "integration_grid", "coarse") == "fine"
    vel = 3 * 4 * int(np.prod(d.coarse_grid_shape)) if svf else 0
    per_mb = {"image": img / 1e6, "field": fld / 1e6, "store_full": sb["full"] / 1e6,
              "store_streamed_peak": sb["streamed_peak"] / 1e6, "outputs": sb["outputs"] / 1e6, "velocity": vel / 1e6}
    gb = lambda dd: {k: v / BC.BYTES_PER_GB for k, v in dd.items()}  # noqa: E731
    if path == "export":
        k = max(int(passes), 2 if two_pass else 1)
        host = {"images": n * img}
        gpu = {"chunk_working_set": field_chunk * k * fld * 3}
        side = host if store == "cpu" else gpu
        side["velocities"] = n * k * vel
        side["encoder_store"] = n * sb["streamed_peak"]
        if fields_only:
            gpu["recenter_sum"] = vox * 8 * 3
        else:
            host["writer_queue"] = (2 * write_workers if write_workers > 0 else 1) * (2 * fld + 2 * img)
            host["label_prefetch"] = 2 * field_chunk * img
            gpu["vote_planes"] = n_labels * vox * 2
            gpu["atlas_written_sums"] = vox * 8 * 4
            gpu["count"] = vox * 4
        notes = ["the encoder store is transient (one pass at a time)"]
        disk = {}
        if store == "cpu":
            host["pinned_staging"] = ST.STAGE_SLOTS * ST.STAGE_SLOT_BYTES
            if spill:
                for key in ("images", "velocities", "encoder_store"):
                    disk[key] = host.pop(key)
                notes.append("spill: images, velocities and encoder store in memory-mapped files (page cache)")
        out = {"host_gb": gb(host), "gpu_gb": gb(gpu), "host_total_gb": sum(host.values()) / BC.BYTES_PER_GB,
               "gpu_total_gb": sum(gpu.values()) / BC.BYTES_PER_GB, "per_subject_mb": per_mb, "passes": k,
               "notes": notes}
        if disk:
            out.update(disk_gb=gb(disk), disk_total_gb=sum(disk.values()) / BC.BYTES_PER_GB)
        return out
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
    return {"host_gb": gb(host), "gpu_gb": gb(gpu), "host_total_gb": sum(host.values()) / BC.BYTES_PER_GB,
            "gpu_total_gb": sum(gpu.values()) / BC.BYTES_PER_GB, "per_subject_mb": per_mb}


def choose_store(requested, model, n, path, device, fraction, limit_gb=None):
    """'cuda' / 'cpu' for the encoder store: auto = cuda iff the estimated store fits in
    ``fraction`` of the GPU memory (of ``limit_gb`` if smaller)."""
    if device.type != "cuda":
        return torch.device("cpu"), {"requested": requested, "chosen": "cpu", "reason": "no cuda"}
    sb = ST.store_bytes_per_subject(model)
    need = n * (sb["streamed_peak"] if path in ("stream", "export") else sb["full"]) / BC.BYTES_PER_GB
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
    """(model, cfg, step, stages, runtime): ``runtime`` = the `cascade.CascadeRuntime` of a cascade
    checkpoint (None for a plain one; a corrupt cascade record raises CascadeError, a ValueError),
    ``stages`` = runtime.stages() or [model]; the integration settings are applied to every
    distinct deformation (as inrgroup.predict.run). Implicit-stage checkpoints raise ValueError (not
    benchmarked yet)."""
    ck = compat.torch_load(path)
    cfg = ModelConfig.from_dict(ck["model_config"])
    msg = STG.unsupported_message(cfg, "scripts/scaling_bench.py")
    if msg:
        raise ValueError(msg)
    model = build_model(cfg).to(device).eval()
    model.load_state_dict(ck["model"])
    step = ck.get("step")
    runtime = CC.load_runtime(ck, model, device)
    del ck
    stages = runtime.stages() if runtime is not None else [model]
    for s in stages:
        s.eval()
    for d in {id(s.deformation): s.deformation for s in stages}.values():
        if hasattr(d, "set_integration"):
            d.set_integration(args.svf_integration_grid, args.svf_integration_steps)
        elif args.svf_integration_grid != "coarse" or args.svf_integration_steps is not None:
            raise ValueError("--svf-integration-grid / --svf-integration-steps need an svf_coarse checkpoint (got %s)"
                             % getattr(d, "name", cfg.deformation))
    return model, cfg, step, stages, runtime


def cmd_run(args):
    if args.recenter < 0 or args.reps < 1 or args.encoder_chunk < 1 or args.field_chunk < 1:
        print("error: --recenter >= 0, --reps / --encoder-chunk / --field-chunk >= 1", file=sys.stderr)
        return BC.EXIT_BAD_INPUT
    try:
        keys = BC.read_group_list(args.subjects_file)
    except OSError as e:
        print("error: %s" % e, file=sys.stderr)
        return BC.EXIT_BAD_INPUT
    if args.fields_only and args.path != "export":
        print("error: --fields-only needs --path export (the other paths always time fields only)", file=sys.stderr)
        return BC.EXIT_BAD_INPUT
    if args.write_workers < 0:
        print("error: --write-workers must be >= 0", file=sys.stderr)
        return BC.EXIT_BAD_INPUT
    if args.spill_dir and (args.path != "export" or args.store_device == "cuda"):
        print("error: --spill-dir needs --path export and a cpu store (--store-device auto or cpu)", file=sys.stderr)
        return BC.EXIT_BAD_INPUT
    full_export = args.path == "export" and not args.fields_only
    settings = {k: v for k, v in vars(args).items() if k != "func"}
    rec = BC.Record(args.out, "ours", args.config, len(keys), settings)
    rec.update(definition=EXPORT_DEFINITION if full_export else DEFINITION, path_note=PATH_NOTES[args.path],
               subjects_sha256=BC.list_sha256(args.subjects_file),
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
    spill = None
    try:
        rec.update(phase="load_model")
        t = time.time()
        try:
            model, cfg, step, stages, runtime = _load_model(args.checkpoint, device, args)
            cases = BC.resolve_cases(args.export_root, keys, label_set=args.label_set if full_export else None)
        except (OSError, KeyError, ValueError) as e:
            rec.finish(BC.STATUS_ERROR, message="bad input: %s" % e, gpu_sampler=sampler)
            print("error: %s" % e, file=sys.stderr)
            return BC.EXIT_BAD_INPUT
        d = model.deformation
        msg = None
        if runtime is not None and args.path != "export":
            msg = "--path %s does not run cascade checkpoints (%s, %d passes); %s" % (
                args.path, runtime.mode, len(stages), CASCADE_PATH_MSG)
        elif runtime is not None and args.two_pass:
            msg = "--two-pass is not available for cascade checkpoints (the cascade's passes are run)"
        elif args.path == "stream" and (getattr(d, "name", None) != "svf_coarse" or d.residual):
            msg = "--path stream needs an svf_coarse checkpoint without a residual (got %s%s); use --path predict" % (
                cfg.deformation, " with a residual" if getattr(d, "residual", False) else "")
        elif args.path == "export":
            if runtime is None and args.two_pass:
                stages = [model, model]
            msg = SE.streamable_message(stages)
            if msg:
                msg = "--path export runs the streamed exporter: %s (use --path predict)" % msg
        if msg:
            rec.finish(BC.STATUS_ERROR, message="bad input: %s" % msg, gpu_sampler=sampler)
            print("error: %s" % msg, file=sys.stderr)
            return BC.EXIT_BAD_INPUT
        mode = "cascade" if runtime is not None else ("two_pass" if args.two_pass else "single")
        rec.update(model_load_s=time.time() - t, checkpoint_step=step, deformation=cfg.deformation,
                   svf_integration=model.deformation.integration_info()
                   if hasattr(model.deformation, "integration_info") else None,
                   n_parameters=model.n_parameters(),
                   cascade=None if runtime is None else {
                       "mode": runtime.mode, "passes": len(stages),
                       "svf_integration": [s.deformation.integration_info() for s in stages]},
                   export_mode=mode if args.path == "export" else None)
        # the store is chosen from the group size before the images are loaded: with --spill-dir and a cpu store
        # (auto picks cpu when the store does not fit on the GPU) the images go to a spill file too
        store, store_rec = choose_store(args.store_device, model, len(keys), args.path, device, args.store_fraction,
                                        args.gpu_mem_limit_gb)
        rec.update(phase="load_images")
        t = time.time()
        spill = ST.SpillDir(args.spill_dir) if args.spill_dir and store.type == "cpu" else None
        try:
            images = BC.load_images(cases, cfg.grid_shape,
                                    alloc=None if spill is None else lambda s: spill.array(s, np.float32))
        except ValueError as e:
            rec.finish(BC.STATUS_ERROR, message="bad input: %s" % e, gpu_sampler=sampler)
            print("error: %s" % e, file=sys.stderr)
            return BC.EXIT_BAD_INPUT
        n = int(images.shape[0])
        rec.update(load_images_s=time.time() - t, images_gb=images.nbytes / BC.BYTES_PER_GB,
                   input_range=[float(images.min()), float(images.max())])
        rec.update(store=store_rec, estimate=estimate(model, n, args.path, args.two_pass, store_rec["chosen"],
                                                      passes=len(stages), field_chunk=args.field_chunk,
                                                      write_workers=args.write_workers,
                                                      fields_only=not full_export, spill=spill is not None),
                   spill_requested=bool(args.spill_dir), spill_applied=spill is not None,
                   spill_dir=None if spill is None else spill.path)
        export_dir = None
        if full_export:
            export_dir = os.path.abspath(args.export_dir or os.environ.get("TMPDIR")
                                         or os.path.dirname(os.path.abspath(args.out)))
            rec.update(export_dir=export_dir, label_set=args.label_set)
        rec.save()
        opt = types.SimpleNamespace(device=device, store=store, encoder_chunk=args.encoder_chunk,
                                    field_chunk=args.field_chunk, point_chunk=args.point_chunk,
                                    subject_chunk=args.subject_chunk, inverse_iters=args.inverse_iters,
                                    inverse_tol=args.inverse_tol, recenter=args.recenter, two_pass=args.two_pass,
                                    on_fields=None, pin_store=not args.no_pin_store, fields_only=args.fields_only,
                                    mode=mode, runtime=runtime, write_workers=args.write_workers,
                                    export_dir=export_dir, keep_export=args.keep_export, config=args.config,
                                    checkpoint=os.path.abspath(args.checkpoint), rep=0,
                                    case_keys=[c[0] for c in cases],
                                    label_paths=[c[3] for c in cases] if full_export else None,
                                    # the spill applies only where the store went to the host (auto may pick cuda)
                                    spill_dir=args.spill_dir if store.type == "cpu" else None)
        fn = BENCH[args.path]
        target = stages if args.path == "export" else model
        for r in range(args.reps):
            phases = Phases(device, rec)
            opt.rep = r
            if device.type == "cuda":
                torch.cuda.reset_peak_memory_stats(device)
            t0 = time.time()
            res = fn(target, images, opt, phases)
            if device.type == "cuda":
                torch.cuda.synchronize(device)
            untimed = float(res.pop("untimed_s", 0.0))
            total = time.time() - t0 - untimed
            entry = {"rep": r, "warm": r >= 1, "total_s": total, "per_subject_s": total / n, "phases": phases.data}
            if untimed:
                entry["untimed_s"] = untimed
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
    finally:
        if spill is not None:
            spill.close()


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
        msg = STG.unsupported_message(cfg, "scripts/scaling_bench.py estimate")
        if msg:
            print("error: %s: %s" % (args.checkpoint, msg), file=sys.stderr)
            return BC.EXIT_BAD_INPUT
    else:  # x2_svf2_nores: default widths, svf_coarse factor 2, no residual
        cfg = ModelConfig(deformation="svf_coarse", svf_factor=2, svf_steps=7, svf_residual=bool(args.residual))
    model = build_model(cfg).eval()
    if hasattr(model.deformation, "set_integration"):
        model.deformation.set_integration(args.svf_integration_grid)
    rows = []
    streamable = cfg.deformation == "svf_coarse" and not cfg.svf_residual
    for n in args.sizes:
        for path in PATHS:
            if path in ("stream", "export") and not streamable:
                continue
            for two in (False, True):
                for store in ("cuda", "cpu"):
                    if path == "export":    # passes 1 / 2 (two-pass or a K 2 cascade), full export / fields only
                        for fo in (False, True):
                            for sp in ((False, True) if store == "cpu" and not fo else (False,)):
                                e = estimate(model, n, path, store=store, passes=2 if two else 1,
                                             n_labels=args.n_labels, field_chunk=args.field_chunk,
                                             write_workers=args.write_workers, fields_only=fo, spill=sp)
                                rows.append((n, "export_f" if fo else ("export_s" if sp else "export"),
                                             "K=%d" % (2 if two else 1), store, e["host_total_gb"],
                                             e["gpu_total_gb"]))
                        continue
                    e = estimate(model, n, path, two, store)
                    rows.append((n, path, str(two), store, e["host_total_gb"], e["gpu_total_gb"]))
    e = estimate(model, 1, "predict")
    print("per subject (MB): %s" % ", ".join("%s %.1f" % kv for kv in sorted(e["per_subject_mb"].items())))
    print("%5s %8s %8s %6s %10s %10s" % ("N", "path", "two_pass", "store", "host_GB", "gpu_GB"))
    for r in rows:
        print("%5d %8s %8s %6s %10.1f %10.1f" % r)
    if streamable:
        print("export = full streamed export, export_s = the same with --spill-dir (images, velocities and encoder "
              "store in memory-mapped files on disk, not in host_GB), export_f = --fields-only; K = passes (two-pass "
              "or a K 2 cascade); export GPU includes the chunk working set (--field-chunk %d), export host the "
              "writer queue (--write-workers %d) and, with the cpu store, the 128 MiB pinned staging ring"
              % (args.field_chunk, args.write_workers))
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
                     "host_peak_rss_gb": rec.get("host_peak_rss_gb"), "gpu_name": rec.get("gpu_name"),
                     "export_mb_per_subject": next((w["export_mb_per_subject"] for w in warm
                                                    if w.get("export_mb_per_subject") is not None), None)})
    recs.sort(key=lambda r: (str(r["tool"]), str(r["config"]), r["n"] or 0))
    BC.write_json({"rows": recs, "definition": DEFINITION}, os.path.join(args.dir, "summary.json"))
    lines = ["| tool | config | N | status | warm total s | s / subject | GPU peak alloc / reserved GiB | "
             "GPU nvidia-smi GiB | host peak RSS GB | export MB / subject | top phases (s) |", "|" + "---|" * 11]
    for r in recs:
        top = sorted(r["warm_phases_s"].items(), key=lambda kv: -kv[1])[:4]
        lines.append("| %s | %s | %s | %s%s | %s | %s | %s / %s | %s | %s | %s | %s |" % (
            r["tool"], r["config"], r["n"], r["status"],
            "" if not r["phase_failed"] or r["status"] == BC.STATUS_OK else " (%s)" % r["phase_failed"],
            _f(r["warm_total_s"], 1), _f(r["per_subject_s"], 3), _f(r["gpu_peak_alloc_gib"], 1),
            _f(r["gpu_peak_reserved_gib"], 1), _f(r["gpu_nvidia_smi_gib"], 1), _f(r["host_peak_rss_gb"], 1),
            _f(r["export_mb_per_subject"], 1), ", ".join("%s %.1f" % kv for kv in top)))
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
    a("--field-chunk", type=int, default=4, help="stream / export: subjects per integration chunk")
    a("--fields-only", action="store_true",
      help="export: final fwd + inv fields only (the timing definition), no warps / labels / writes")
    a("--export-dir", default=None,
      help="export without --fields-only: parent folder of the written export (default: $TMPDIR, else the --out "
           "folder); <config>_N<n>_rep<r> is deleted after sizing unless --keep-export")
    a("--keep-export", action="store_true", help="export: keep the written folder")
    a("--label-set", default="train18", help="export: labels_<set>.npy of the npy_v3 cases (moved_seg, atlas_seg)")
    a("--write-workers", type=int, default=2, help="export: background NIfTI writer threads (0 = synchronous)")
    a("--no-pin-store", action="store_true",
      help="stream / export with a cpu store from cuda: plain pageable copies instead of the pinned staging ring")
    a("--spill-dir", default=None,
      help="export: when the store is cpu (--store-device cpu, or auto when the store does not fit on the GPU), keep "
           "the images, velocities and encoder store in scratch files under this folder (node-local disk) instead of "
           "host memory")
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
    e.add_argument("--n-labels", type=int, default=DEFAULT_N_LABELS, help="export: labels voted (incl. background)")
    e.add_argument("--field-chunk", type=int, default=4, help="export: subjects per field chunk")
    e.add_argument("--write-workers", type=int, default=2, help="export: writer threads")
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
