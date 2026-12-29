"""Streamed group export with bounded memory (``python -m inrgroup.predict ... --stream-export``).

Same MultiMorph layout and predict.json as `inrgroup.predict.export_group` (fwd, inv, moved,
moved_seg per subject, atlas = mean of the moved images, atlas_seg = majority vote, ties to the
smaller label) and the same bits at matched settings (device, store device, encoder / point /
subject chunk), for ``svf_coarse`` without a residual: a plain model, ``--two-pass``, recursive
cascades (2-4 passes) and frozen cascades whose stages both qualify, with ``--recenter K``,
``--svf-integration-grid fine`` and ``--svf-velocity-scale``.

Nothing of size N x dense field is kept. Per pass only the encoder output (velocities v_k on the
store device) and its group mean are kept; the dense fields are recomputed per chunk of
``field_chunk`` subjects (`stream.subset_features`: the chunk's velocities with the full-group
mean, so `fields.dense_maps` / `SVFCoarse.invert` give the whole-group bits) in sweeps: one per
later-pass encode (the encoder input of pass k, the moved images of passes 1..k-1, is generated
per encoder chunk by an image provider of `stream.encode_streamed`), one for the re-centring
group mean (``--recenter`` > 0) and the final one. Labels are read per subject (one-chunk
prefetch thread); the atlas is a float64 running sum, atlas_seg comes from per-label count planes
(`LabelVote`); NIfTI writes run on a bounded thread pool (`NiftiWriterPool`). With
``--store-device cpu`` the GPU peak does not depend on N; the host keeps the images (N x 4 B per
voxel), the velocities of every pass and, during an encode, the streamed encoder store. With
``--spill-dir`` (`StreamOptions.spill_dir`, cpu store) the velocities are memory-mapped files
and the stored encoder chunks scratch files with explicit I/O (`stream.SpillDir`,
`stream.SpillChunk`; the caller can put the images in a spill file too, as predict does), so the
anonymous host memory does not depend on N either (the data sits in the page cache, which the
kernel writes back and evicts under memory pressure).

The same primitives run on the same values in the same order as the default path
(`fields.dense_maps`, `SVFCoarse.invert`, `recenter.compose_mm`, `fields.warp_linear` /
`warp_nearest`, float64 sums in subject order, the `fields.majority_vote` rule), which is what
makes the outputs bit-identical.
"""
import contextlib
import os
import threading
import time
import types
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from typing import Optional

import numpy as np
import torch

from . import compat
from . import fields as FL
from . import predict as PR
from . import recenter as RC
from . import stage as STG
from . import stream as ST
from .coords import Grid
from .deformation import SVFCoarse

try:
    import resource
except ImportError:     # not on Windows
    resource = None

MODES = ("single", "two_pass", "cascade")
MIB = 1024.0 ** 2


@dataclass
class StreamOptions:
    """Settings of `export_streamed` (the predict flags --field-chunk, --write-workers,
    --no-pin-store, --spill-dir)."""
    field_chunk: int = 4        # subjects per streamed chunk of dense fields
    write_workers: int = 2      # background NIfTI writer threads (0 = synchronous)
    pin_store: bool = True      # staged pinned copies of encode_streamed (cpu store, cuda device; 128 MiB ring)
    spill_dir: Optional[str] = None     # encoder store / velocities in scratch files under this directory (cpu store)


def streamable_message(stages):
    """None if every stage model can be streamed (svf_coarse without a residual and >= 1
    integration step), else the error message naming the first offending stage. Implicit-stage
    models are not streamable yet (`stage.unsupported_message`, implicit-group-stage design 5.4)."""
    for m in stages:
        msg = STG.unsupported_message(getattr(m, "cfg", None), "--stream-export")
        if msg:
            return msg + "; run without --stream-export"
    for k, m in enumerate(stages, 1):
        d = getattr(m, "deformation", None)
        if not isinstance(d, SVFCoarse):
            why = getattr(d, "name", type(d).__name__)
        elif d.residual:
            why = "svf_coarse with a residual"
        elif d._int_steps() < 1:
            why = "integration steps 0 (no exp, the inverse is a fixed point of the whole field)"
        else:
            continue
        return ("--stream-export needs svf_coarse without a residual and >= 1 integration step in every stage "
                "(stage %d: %s); run without --stream-export" % (k, why))
    return None


def _peak_rss_gb():
    if resource is None:
        return None
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0 ** 2   # KiB on Linux


def _proc_status_kib(keys):
    """{key: KiB} from /proc/self/status (Linux), {} if unavailable."""
    out = {}
    try:
        with open("/proc/self/status") as f:
            for line in f:
                k = line.split(":", 1)[0]
                if k in keys:
                    out[k] = int(line.split()[1])
    except (OSError, ValueError, IndexError):
        return {}
    return out


class HostMemSampler(object):
    """Background sampler (every ``interval`` s) of this process's resident memory from
    /proc/self/status: peak RssAnon (anonymous memory: what the spill files do not hold) and peak
    VmRSS (which also counts the resident pages of memory-mapped spill files, reclaimable page
    cache). ``peaks_gib()`` -> {anon, rss} in GiB (None without /proc)."""

    KEYS = ("RssAnon", "VmRSS")

    def __init__(self, interval=0.2):
        self.interval = float(interval)
        self.peak = {}
        self._stop = threading.Event()
        self._thread = None

    def _sample(self):
        for k, v in _proc_status_kib(self.KEYS).items():
            self.peak[k] = max(self.peak.get(k, 0), v)

    def _loop(self):
        while not self._stop.wait(self.interval):
            self._sample()

    def start(self):
        self._sample()
        if self.peak:
            self._thread = threading.Thread(target=self._loop, name="host-mem-sampler", daemon=True)
            self._thread.start()
        return self

    def stop(self):
        self._stop.set()
        if self._thread is not None:
            self._thread.join()
        self._sample()
        return self.peaks_gib()

    def peaks_gib(self):
        g = lambda k: self.peak[k] / 1024.0 ** 2 if k in self.peak else None  # noqa: E731
        return {"anon": g("RssAnon"), "rss": g("VmRSS")}


class Timer(object):
    """Per-phase wall time with CUDA synchronisation and GPU peaks reset per phase (the interface
    of scripts/scaling_bench.Phases): ``with timer(name): ...``; ``data[name]`` = {s, calls,
    gpu_peak_alloc_mib, gpu_peak_reserved_mib (cuda only), rss_peak_gb}."""

    def __init__(self, device):
        self.device = torch.device(device)
        self.cuda = self.device.type == "cuda"
        self.data = {}

    @contextlib.contextmanager
    def __call__(self, name):
        if self.cuda:
            torch.cuda.synchronize(self.device)
            torch.cuda.reset_peak_memory_stats(self.device)
        t = time.time()
        yield
        if self.cuda:
            torch.cuda.synchronize(self.device)
        e = self.data.setdefault(name, {"s": 0.0, "calls": 0})
        e["s"] += time.time() - t
        e["calls"] += 1
        if self.cuda:
            e["gpu_peak_alloc_mib"] = max(e.get("gpu_peak_alloc_mib", 0.0),
                                          torch.cuda.max_memory_allocated(self.device) / MIB)
            e["gpu_peak_reserved_mib"] = max(e.get("gpu_peak_reserved_mib", 0.0),
                                             torch.cuda.max_memory_reserved(self.device) / MIB)
        e["rss_peak_gb"] = _peak_rss_gb()


class NiftiWriterPool(object):
    """Background NIfTI writes (`predict.write_nifti`, atomic), one job per subject: ``submit``
    takes [(path, ndarray, affine), ...] and blocks while ``max_pending`` (default 2 x workers)
    jobs are queued or running. ``workers`` 0 writes synchronously. The first failed write is
    re-raised by the next ``submit`` / ``check`` and by ``close`` (which waits for every job).
    ``busy_s``: summed seconds inside the jobs."""

    def __init__(self, workers, max_pending=None):
        self.workers = int(workers)
        if self.workers < 0:
            raise ValueError("workers must be >= 0, got %d" % self.workers)
        self.busy_s = 0.0
        self._lock = threading.Lock()
        self._futures = []
        self._error = None
        self._ex = None
        if self.workers > 0:
            self._ex = ThreadPoolExecutor(self.workers, thread_name_prefix="nifti-writer")
            self._sem = threading.BoundedSemaphore(int(max_pending or 2 * self.workers))

    def _job(self, files):
        t = time.time()
        try:
            for path, array, affine in files:
                PR.write_nifti(path, array, affine)
        finally:
            with self._lock:
                self.busy_s += time.time() - t

    def submit(self, files):
        self.check()
        if self._ex is None:
            self._job(files)
            return
        self._sem.acquire()
        try:
            fut = self._ex.submit(self._job, files)
        except BaseException:
            self._sem.release()
            raise
        fut.add_done_callback(lambda f: self._sem.release())
        self._futures.append(fut)

    def check(self):
        """Re-raise the first failed write (finished jobs are dropped)."""
        keep = []
        for f in self._futures:
            if not f.done():
                keep.append(f)
            elif f.exception() is not None and self._error is None:
                self._error = f.exception()
        self._futures = keep
        if self._error is not None:
            raise self._error

    def close(self):
        """Wait for every job, shut the threads down and re-raise the first failed write."""
        try:
            for f in self._futures:
                f.exception()       # waits
        finally:
            if self._ex is not None:
                self._ex.shutdown(wait=True)
        self.check()


class LabelVote(object):
    """Majority vote of label maps added one at a time: a count plane per label on ``device``
    (int16 for n <= 32767 subjects, else int32, created when the label is first seen).
    ``result()`` applies the `fields.majority_vote` rule (labels ascending, strict >, so ties go
    to the smaller label) and returns int32."""

    def __init__(self, shape, n, device):
        self.shape = tuple(int(v) for v in shape)
        self.device = torch.device(device)
        self.dtype = torch.int16 if int(n) <= 32767 else torch.int32
        self.planes = {}

    def add(self, seg):
        seg = seg.to(self.device)
        if tuple(seg.shape) != self.shape:
            raise ValueError("label map %s does not match %s" % (tuple(seg.shape), self.shape))
        for v in torch.unique(seg).tolist():
            p = self.planes.get(v)
            if p is None:
                p = self.planes[v] = torch.zeros(self.shape, dtype=self.dtype, device=self.device)
            p += (seg == v).to(self.dtype)

    @property
    def nbytes(self):
        return int(sum(p.numel() * p.element_size() for p in self.planes.values()))

    def result(self):
        if not self.planes:
            raise ValueError("majority vote of no label map")
        best_count = torch.full(self.shape, -1, dtype=torch.int32, device=self.device)
        best = torch.zeros(self.shape, dtype=torch.int32, device=self.device)
        for v in sorted(self.planes):
            c = self.planes[v].to(torch.int32)
            better = c > best_count
            best = torch.where(better, torch.full_like(best, v), best)
            best_count = torch.where(better, c, best_count)
            del c, better
        return best


def _bounds(n, chunk):
    return [(s, min(s + chunk, n)) for s in range(0, n, chunk)]


def _nonfinite(t):
    return int((~torch.isfinite(t)).sum())


def export_streamed(stages, images, read_labels, subjects, affine, grid, out, opt=None, sopt=None, meta=None,
                    encoder_chunk=8, store=None, mode="single", runtime=None, ph=None, fields_only=False,
                    on_fields=None):
    """Streamed export of one group (module docstring); returns the predict.json record.

    ``stages``: the models of passes 1..K (pass k encodes with ``stages[k-1]`` and uses its
    deformation; [model] for a plain export, [model, model] for --two-pass, `CascadeRuntime.stages`
    for cascades); ``images`` float32 [N, X, Y, Z] (numpy or CPU tensor) on ``grid``;
    ``read_labels(i)`` -> int32 numpy [X, Y, Z] of subject i; ``subjects``: dicts with 'dir' (and
    'subject'); ``opt``: `predict.ExportOptions`; ``sopt``: `StreamOptions`; ``meta``: the
    predict.json keys of the caller (``timing_s`` gains encode_s, ``gpu_peak_encode`` is set);
    ``store``: the store device of the encoder outputs; ``mode`` "single" | "two_pass" |
    "cascade" (``runtime``: the `cascade.CascadeRuntime` for the ``cascade`` record); ``ph``: a
    phase timer (`Timer` or scripts/scaling_bench.Phases; a new `Timer` if None).

    ``fields_only``: no labels, moved images, atlas, writes or predict.json; ``on_fields(i, fwd,
    inv)`` receives each final (re-centred) pair on the device; returns {nonfinite, centrality
    (before / predicted_after with --recenter, else None), timing_s, pinned, store_device, passes,
    gpu_peak_by_phase}."""
    opt = opt or PR.ExportOptions()
    sopt = sopt or StreamOptions()
    grid = grid if isinstance(grid, Grid) else Grid(tuple(grid))
    device = PR._export_device(opt)
    store = torch.device(store) if store is not None else device
    stages = list(stages)
    kk = len(stages)
    msg = streamable_message(stages)
    if msg:
        raise ValueError(msg)
    if mode not in MODES:
        raise ValueError("mode must be one of %s, got %r" % (MODES, mode))
    if (mode == "single") != (kk == 1) or kk > 4 or kk < 1:
        raise ValueError("mode %s with %d stages" % (mode, kk))
    if int(encoder_chunk) < 1 or int(sopt.field_chunk) < 1 or int(sopt.write_workers) < 0:
        raise ValueError("encoder_chunk / field_chunk must be >= 1 and write_workers >= 0")
    if sopt.spill_dir and store.type != "cpu":
        raise ValueError("spill_dir needs the cpu store (store device %s)" % store)
    images = torch.as_tensor(np.asarray(images, np.float32))
    n = int(images.shape[0])
    if tuple(images.shape) != (n,) + grid.shape:
        raise ValueError("images %s do not match the grid %s" % (tuple(images.shape), grid.shape))
    if not fields_only and (subjects is None or len(subjects) != n):
        raise ValueError("%s subjects for %d images" % (None if subjects is None else len(subjects), n))
    ph = ph or Timer(device)
    meta = dict(meta or {})
    meta_timing = meta.setdefault("timing_s", {})
    cuda = device.type == "cuda"
    rounds = int(opt.recenter)
    done = None
    if not fields_only:
        os.makedirs(out, exist_ok=True)
        done = os.path.join(out, PR.DONE_NAME)
        if os.path.exists(done):
            os.remove(done)             # the done marker is rewritten last

    phase_s, phase_peak, phase_order = {}, {}, []

    @contextlib.contextmanager
    def phase(name):
        t = time.time()
        with ph(name):
            yield
        phase_s[name] = phase_s.get(name, 0.0) + time.time() - t
        if cuda:
            phase_peak[name] = {"peak_allocated_mib": torch.cuda.max_memory_allocated(device) / MIB,
                                "peak_reserved_mib": torch.cuda.max_memory_reserved(device) / MIB}
        phase_order.append(name)

    def sync():
        if cuda:
            torch.cuda.synchronize(device)

    def dense(k, sub):
        """Dense fwd of pass k (1-based) for a subject view, on the device."""
        return FL.dense_maps(types.SimpleNamespace(deformation=stages[k - 1].deformation), sub, grid,
                             point_chunk=opt.point_chunk, subject_chunk=opt.subject_chunk, device=device,
                             out_device=device, with_parts=True)[0]

    feats = []

    def chunk_fields(i0, i1, upto):
        """(subset views, dense fields) of passes 1..upto for subjects [i0, i1)."""
        subs = [ST.subset_features(stages[m].deformation, feats[m], i0, i1) for m in range(upto)]
        dn = [dense(m + 1, subs[m]) for m in range(upto)]
        for sub in subs:    # keep only the group-mean velocity: the integrated u is not needed by invert
            for key in [key for key in sub.cache if key[0] != "vbar"]:
                del sub.cache[key]
        return subs, dn

    def composed(dn, j, upto):
        """fwd_{1..upto} of chunk subject j in the exact association of training / validation
        (`predict.compose_exact`): only the per-pass fields are sampled; upto 2 is compose_mm(d2, d1)."""
        f = dn[upto - 1][j]
        for m in range(upto - 2, -1, -1):
            f = RC.compose_mm(f, dn[m][j], grid)
        return f

    def provider(k):
        """Encoder input of pass k: the images pulled through F_{k-1} (passes 1..k-1)."""
        def make(i0, i1):
            dn = chunk_fields(i0, i1, k - 1)[1]
            out_ = []
            for j in range(i1 - i0):
                f = composed(dn, j, k - 1)
                out_.append(FL.warp_linear(images[i0 + j].to(device)[None], f[None], grid)[0])
                del f
            del dn
            return torch.stack(out_)[:, None]
        return make

    encode_info = []
    spill = ST.SpillDir(sopt.spill_dir) if sopt.spill_dir else None
    mem = HostMemSampler().start()

    def spill_info():
        peaks = mem.peaks_gib()
        return {"spill": spill is not None, "spill_dir": None if spill is None else spill.path,
                "spill_bytes": 0 if spill is None else int(spill.bytes),
                "pinned_bytes": max([int(e.get("pinned_bytes", 0)) for e in encode_info] + [0]),
                "host_peak_anon_gb": peaks["anon"], "host_peak_rss_sampled_gb": peaks["rss"]}

    def _run_sweeps():
        with torch.no_grad():
            # ---------------------------------------------------------------- encodes
            for k in range(1, kk + 1):
                if cuda and k > 1:
                    torch.cuda.empty_cache()
                info = {}
                with phase("encode_pass%d" % k):
                    if k == 1:
                        f = ST.encode_streamed(stages[0], images[:, None], encoder_chunk, store,
                                               pin_memory=sopt.pin_store, info=info, spill=spill)
                    else:
                        f = ST.encode_streamed(stages[k - 1], provider(k), encoder_chunk, store, n=n,
                                               pin_memory=sopt.pin_store, info=info, spill=spill)
                feats.append(f)
                encode_info.append(info)
            meta_timing["encode_s"] = phase_s["encode_pass1"]
            meta["gpu_peak_encode"] = phase_peak.get("encode_pass1")
            if cuda:
                torch.cuda.empty_cache()

            # ---------------------------------------------------------------- re-centring plan
            bounds = _bounds(n, int(sopt.field_chunk))
            rc, rc_rec = None, {"rounds": 0}
            centrality = None
            if rounds > 0:
                t_plan = time.time()
                with phase("recenter_mean"):
                    acc = torch.zeros(grid.shape + (3,), dtype=torch.float64, device=device)
                    for i0, i1 in bounds:
                        dn = chunk_fields(i0, i1, kk)[1]     # the views (and their u caches) are dropped here
                        for j in range(i1 - i0):
                            acc += composed(dn, j, kk).to(torch.float64)
                        del dn
                    m0 = acc / n
                    del acc
                with phase("recenter_plan"):
                    rc, rc_rec = PR._plan_from_mean(stages[-1].deformation, m0, grid, device, rounds, t_plan)
                if rc is not None:
                    centrality = {"before": RC.centrality(rc.means[0]), "predicted_after": RC.centrality(rc.means[-1])}
                    written_sum = torch.zeros(grid.shape + (3,), dtype=torch.float64, device=device)
                    if not fields_only:
                        count = torch.zeros(grid.shape, dtype=torch.int32, device=device)
                del m0

            # ---------------------------------------------------------------- final sweep
            pool = None if fields_only else NiftiWriterPool(sopt.write_workers)
            vote = None if fields_only else LabelVote(grid.shape, n, device)
            reader = None if fields_only else ThreadPoolExecutor(1, thread_name_prefix="label-reader")
            atlas_sum = None if fields_only else torch.zeros(grid.shape, dtype=torch.float64, device=device)
            pass_per = [[] for _ in range(kk - 1)]
            pass_nf = [{"fwd": 0, "inv": 0, "moved": 0} for _ in range(kk - 1)]
            per_subject = []
            nonfinite = {"fwd": 0, "inv": 0}
            sub_t = {"dense_maps_s": 0.0, "inverse_s": 0.0, "compose_s": 0.0, "recenter_apply_s": 0.0, "warp_s": 0.0,
                     "write_submit_s": 0.0}

            def read_chunk(i0, i1):
                return [read_labels(i) for i in range(i0, i1)]

            try:
                with phase("final"):
                    nxt = None if reader is None else reader.submit(read_chunk, *bounds[0])
                    for b, (i0, i1) in enumerate(bounds):
                        labs = None
                        if reader is not None:
                            labs = nxt.result()
                            nxt = reader.submit(read_chunk, *bounds[b + 1]) if b + 1 < len(bounds) else None
                        t = time.time()
                        subs, dn = chunk_fields(i0, i1, kk)
                        sync()
                        sub_t["dense_maps_s"] += time.time() - t
                        for j in range(i1 - i0):
                            i = i0 + j
                            img = images[i].to(device)
                            t = time.time()
                            d1 = stages[0].deformation
                            e, st = d1.invert(subs[0], j, dn[0][j], None, grid, opt.inverse_iters, opt.inverse_tol,
                                              mask=img > 0)
                            sts = [st]
                            f, inv = dn[0][j], e
                            if kk >= 2:
                                pass_per[0].append(dict(st, index=i))
                                pass_nf[0]["fwd"] += _nonfinite(dn[0][j])
                                pass_nf[0]["inv"] += _nonfinite(e)
                            for k in range(2, kk + 1):
                                moved_prev = FL.warp_linear(img[None], f[None], grid)[0]
                                pass_nf[k - 2]["moved"] += _nonfinite(moved_prev)
                                dk = stages[k - 1].deformation
                                e, st_k = dk.invert(subs[k - 1], j, dn[k - 1][j], None, grid, opt.inverse_iters,
                                                    opt.inverse_tol, mask=moved_prev > 0)
                                del moved_prev
                                tc = time.time()
                                f = composed(dn, j, k)      # exact association (K 2: compose_mm(d2, d1))
                                inv = RC.compose_mm(inv, e, grid)
                                sync()
                                sub_t["compose_s"] += time.time() - tc
                                if k < kk:
                                    pass_per[k - 1].append(dict(st_k, index=i))
                                    pass_nf[k - 1]["fwd"] += _nonfinite(dn[k - 1][j])
                                    pass_nf[k - 1]["inv"] += _nonfinite(e)
                                sts.append(st_k)
                            del e
                            if kk == 1:
                                st = sts[0]
                            else:
                                st = dict(sts[-1], **{"pass%d_%s" % (k, key): src[key] for k, src in enumerate(sts, 1)
                                                      for key in ("residual_mean_mm", "residual_max_mm",
                                                                  "nonconverged_frac")})
                                if not fields_only:
                                    st.update(RC.pair_residual_stats(f, inv, grid, mask=img > 0))
                            sync()
                            sub_t["inverse_s"] += time.time() - t
                            if rc is not None:
                                t = time.time()
                                f = RC.compose_mm(rc.p_mm, f, grid)
                                inv = RC.compose_mm(inv, rc.q_mm, grid)
                                if not fields_only:
                                    st = dict(st, pre_recenter_residual_mean_mm=st["residual_mean_mm"],
                                              pre_recenter_residual_max_mm=st["residual_max_mm"])
                                    st.update(RC.pair_residual_stats(f, inv, grid, mask=img > 0))
                                written_sum += f.double()
                                sync()
                                sub_t["recenter_apply_s"] += time.time() - t
                            nf = {"fwd": _nonfinite(f), "inv": _nonfinite(inv)}
                            nonfinite["fwd"] += nf["fwd"]
                            nonfinite["inv"] += nf["inv"]
                            if fields_only:
                                if on_fields is not None:
                                    on_fields(i, f, inv)
                                del f, inv, img
                                continue
                            t = time.time()
                            lab = torch.from_numpy(labs[j]).to(device)
                            moved = FL.warp_linear(img[None], f[None], grid)[0]
                            moved_seg = FL.warp_nearest(lab[None], f[None], grid)[0]
                            atlas_sum += moved.double()
                            if rc is not None:
                                count += (moved > 0).int()
                            vote.add(moved_seg)
                            sync()
                            sub_t["warp_s"] += time.time() - t
                            t = time.time()
                            stem = os.path.join(out, subjects[i]["dir"])
                            pool.submit([(stem + "_fwd.nii.gz", f.cpu().numpy(), affine),
                                         (stem + "_inv.nii.gz", inv.cpu().numpy().astype(np.float32), affine),
                                         (stem + "_moved.nii.gz", moved.cpu().numpy().astype(np.float32), affine),
                                         (stem + "_moved_seg.nii.gz", moved_seg.cpu().numpy(), affine)])
                            sub_t["write_submit_s"] += time.time() - t
                            s = subjects[i]
                            per_subject.append(dict(st, subject=s.get("subject", s["dir"]), dir=s["dir"],
                                                    nonfinite_fwd=nf["fwd"], nonfinite_inv=nf["inv"]))
                            PR.log.info("%s: inverse %d iters (step %.2e vox), residual mean %.4f / max %.4f mm (streamed)",
                                        s["dir"], st["iters"], st["max_step"], st["residual_mean_mm"],
                                        st["residual_max_mm"])
                            labs[j] = None
                            del f, inv, img, lab, moved, moved_seg
                        del subs, dn, labs
                if fields_only:
                    if cuda:
                        torch.cuda.empty_cache()
                    return {"nonfinite": nonfinite, "centrality": centrality,
                            "timing_s": dict({k + "_s": v for k, v in phase_s.items()}, **sub_t),
                            "pinned": bool(encode_info[0].get("pinned", False)), "store_device": str(store),
                            "passes": kk, "gpu_peak_by_phase": phase_peak if cuda else None, **spill_info()}
                with phase("atlas"):
                    rec_rc = rc_rec
                    if rc is not None:
                        rec_rc = PR._recenter_record(rc, rc_rec, written_sum, count, n, sub_t["recenter_apply_s"])
                        del written_sum, count
                    atlas = (atlas_sum / n).float().cpu().numpy()
                    del atlas_sum
                    atlas_seg = vote.result().cpu().numpy()
                    vote_labels, vote_bytes = len(vote.planes), vote.nbytes
                    vote = None
                    pool.submit([(os.path.join(out, "atlas.nii.gz"), atlas.astype(np.float32), affine),
                                 (os.path.join(out, "atlas_seg.nii.gz"), atlas_seg.astype(np.int32), affine)])
                with phase("write_wait"):
                    pool.close()
            finally:
                if reader is not None:
                    reader.shutdown(wait=True)
                if pool is not None and pool._ex is not None:
                    pool._ex.shutdown(wait=True)

        # -------------------------------------------------------------------- records
        def pass_record(k):
            """Record of pass k < K (the layout of predict.first_pass / next_pass)."""
            per = pass_per[k - 1]
            timing = {}
            if k + 1 <= kk:
                timing["pass%d_encode_s" % (k + 1)] = phase_s.get("encode_pass%d" % (k + 1))
            return {"inverse": {"per_subject": per, "summary": PR._inverse_summary(per)}, "nonfinite": pass_nf[k - 1],
                    "timing_s": timing, "gpu_peak": phase_peak.get("final")}

        records = [pass_record(k) for k in range(1, kk)]
        two_pass = None
        if kk >= 2:
            two_pass = dict(records[0], convention=PR.TWO_PASS_CONVENTION, compose_s=sub_t["compose_s"])
        if mode == "cascade":
            meta["cascade"] = PR._cascade_record(runtime, stages, types.SimpleNamespace(record=records[0],
                                                                                        passes=records[1:]))
        timing = dict({k + "_s": v for k, v in phase_s.items() if k != "encode_pass1"}, **sub_t)
        timing["write_s"] = pool.busy_s
        record = PR._export_record(meta, stages[-1].deformation, subjects, per_subject, grid, opt, device, timing,
                                   nonfinite, rec_rc, two_pass)
        after = [p for p in phase_order if p != "encode_pass1"]
        if cuda and after:      # the peak after the pass-1 encode (the default path's gpu_peak), over the phases
            record["gpu_peak"] = {key: max(phase_peak[p][key] for p in after)
                                  for key in ("peak_allocated_mib", "peak_reserved_mib")}
        record["stream"] = {
            "field_chunk": int(sopt.field_chunk), "write_workers": int(sopt.write_workers),
            "pin_store": bool(sopt.pin_store), "pinned": bool(encode_info[0].get("pinned", False)),
            "store_device": str(store), "passes": kk, "sweeps": (kk - 1) + (1 if rounds > 0 else 0) + 1,
            "vote_labels": vote_labels, "vote_bytes": vote_bytes,
            "timing_s": dict(phase_s), "writer_busy_s": pool.busy_s, "host_peak_rss_gb": _peak_rss_gb(),
            "gpu_peak_by_phase": phase_peak if cuda else None, **spill_info()}
        PR._write_json(record, done)
        if cuda:
            torch.cuda.empty_cache()
        return record

    try:
        return _run_sweeps()
    finally:
        mem.stop()
        if spill is not None:
            spill.close()
