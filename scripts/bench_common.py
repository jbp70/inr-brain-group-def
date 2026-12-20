"""Shared helpers of the scaling benchmark (scripts/scaling_bench.py, ours, and
scripts/sibling_scaling_bench.py, the sibling's model in tf10_nv.sif).

Python 3.8 and numpy 1.21 compatible, no torch / TensorFlow import: the sibling wrapper runs in
the TF 2.10 container (py3.8). Contents:

* group lists: `draw_groups` / `write_group_lists` / `read_group_list` / `resolve_cases`: the
  npy_v3 cases of one split (export_manifest.csv), sorted by (dataset, subject_dir), permuted
  once with numpy's default_rng(seed); group N = the first N cases of that order, so the groups
  are nested (N 101 is a subset of N 202, ...) and do not depend on the manifest's row order;
* `load_images`: image.npy of the listed cases into one float32 [N, X, Y, Z] array;
* host memory (`rss_gb`, `peak_rss_gb`, `mem_budget_gb`), `GpuSampler` (nvidia-smi polling of
  this process' GPU memory, CUDA context included), `write_json` (atomic), `Record` (the JSON
  record of one configuration, rewritten after every phase so a killed process leaves its last
  phase on disk).
"""
import csv
import hashlib
import json
import os
import socket
import subprocess
import threading
import time

import numpy as np

MANIFEST_NAME = "export_manifest.csv"
LIST_PATTERN = "group_N%d.txt"
LISTS_JSON = "groups.json"
DEFAULT_SIZES = (101, 202, 404, 708)
BYTES_PER_GB = 1e9
MIB = 1024.0 ** 2

# record status values
STATUS_RUNNING = "running"
STATUS_OK = "ok"
STATUS_OOM_GPU = "oom_gpu"
STATUS_OOM_HOST = "oom_host"
STATUS_ERROR = "error"
STATUS_SKIPPED = "skipped"
EXIT_OK, EXIT_ERROR, EXIT_BAD_INPUT, EXIT_OOM, EXIT_SKIPPED = 0, 1, 2, 3, 4


# ------------------------------------------------------------------ group lists
def read_manifest(path):
    with open(path, "r", newline="") as f:
        return list(csv.DictReader(f))


def case_key(row):
    return "%s/%s" % (row["dataset"], row["subject_dir"])


def candidate_cases(rows, split="train", dataset=None):
    """Sorted unique ``dataset/subject_dir`` keys of the rows of ``split`` (and ``dataset``)."""
    keys = sorted(set(case_key(r) for r in rows if r.get("split") == split
                      and (dataset is None or r.get("dataset") == dataset)))
    return keys


def draw_groups(rows, sizes, seed=0, split="train", dataset=None):
    """{N: [case keys]} for every N in ``sizes``: the first N cases of one seeded permutation of
    `candidate_cases` (nested groups). ValueError if a size exceeds the candidates."""
    cands = candidate_cases(rows, split, dataset)
    sizes = sorted(set(int(s) for s in sizes))
    if not sizes or sizes[0] < 2:
        raise ValueError("group sizes must be >= 2, got %s" % sizes)
    if sizes[-1] > len(cands):
        raise ValueError("group size %d exceeds the %d %s cases%s" % (
            sizes[-1], len(cands), split, "" if dataset is None else " of " + dataset))
    perm = np.random.default_rng(int(seed)).permutation(len(cands))
    order = [cands[int(k)] for k in perm]
    return {n: order[:n] for n in sizes}


def _sha256_lines(lines):
    h = hashlib.sha256()
    for ln in lines:
        h.update((ln + "\n").encode("utf-8"))
    return h.hexdigest()


def list_sha256(path):
    return _sha256_lines(read_group_list(path))


def write_group_lists(export_root, out_dir, sizes=DEFAULT_SIZES, seed=0, split="train", dataset=None):
    """Write <out_dir>/group_N<n>.txt (one ``dataset/subject_dir`` per line) and groups.json
    (settings, candidate count, sha256 per list). Returns the groups.json dict."""
    rows = read_manifest(os.path.join(export_root, MANIFEST_NAME))
    groups = draw_groups(rows, sizes, seed, split, dataset)
    os.makedirs(out_dir, exist_ok=True)
    files = {}
    for n, keys in groups.items():
        path = os.path.join(out_dir, LIST_PATTERN % n)
        tmp = path + ".tmp%d" % os.getpid()
        with open(tmp, "w") as f:
            f.write("".join(k + "\n" for k in keys))
        os.replace(tmp, path)
        files[str(n)] = {"file": os.path.basename(path), "sha256": _sha256_lines(keys)}
    meta = {"export_root": os.path.abspath(export_root), "split": split, "dataset": dataset, "seed": int(seed),
            "n_candidates": len(candidate_cases(rows, split, dataset)), "sizes": sorted(groups),
            "rule": "sort the split's cases by dataset/subject_dir, numpy default_rng(seed).permutation, "
                    "group N = the first N cases (nested)", "lists": files}
    write_json(meta, os.path.join(out_dir, LISTS_JSON))
    return meta


def read_group_list(path):
    """Case keys of a list file (blank lines and '#' comments skipped)."""
    with open(path) as f:
        keys = [ln.split("#", 1)[0].strip() for ln in f]
    return [k for k in keys if k]


def resolve_cases(export_root, keys, split=None, label_set=None):
    """[(key, image path, shape string)] of ``keys`` via the manifest (rows of ``split`` if given);
    with ``label_set`` the tuples gain the label path
    ``<export_root>/<dataset>/<subject_dir>/labels_<label_set>.npy``, which must be listed in the
    row's ``labels_l1`` (as inrgroup.dataio.case_files). ValueError for an unknown or duplicated
    key or a missing label set."""
    rows = read_manifest(os.path.join(export_root, MANIFEST_NAME))
    by = {}
    for r in rows:
        if split is None or r.get("split") == split:
            by.setdefault(case_key(r), r)
    if len(set(keys)) != len(keys):
        raise ValueError("the subject list has duplicated cases")
    missing = [k for k in keys if k not in by]
    if missing:
        raise ValueError("%d case(s) not in the manifest, e.g. %s" % (len(missing), missing[:3]))
    out = []
    for k in keys:
        r = by[k]
        image = (r.get("image_l1") or "").strip()
        if not image:
            raise ValueError("case %s has no image_l1" % k)
        d = os.path.join(export_root, r["dataset"], r["subject_dir"])
        case = (k, os.path.join(d, image), r.get("shape_l1"))
        if label_set is not None:
            want = "labels_%s.npy" % label_set
            names = [v.strip() for v in (r.get("labels_l1") or "").split(";") if v.strip()]
            if want not in names:
                raise ValueError("case %s has no %s (labels_l1 = %r)" % (k, want, r.get("labels_l1")))
            case = case + (os.path.join(d, want),)
        out.append(case)
    return out


def load_images(cases, shape=None, alloc=None):
    """float32 [N, X, Y, Z] array of the image.npy files of `resolve_cases` (all one shape, and
    ``shape`` if given; ValueError otherwise). ``alloc(shape)`` (optional) returns the float32
    array to fill (e.g. a memory-mapped spill file; default np.empty)."""
    first = np.load(cases[0][1], mmap_mode="r")
    shp = tuple(int(s) for s in first.shape)
    if shape is not None and shp != tuple(int(s) for s in shape):
        raise ValueError("images are %s, expected %s" % (shp, tuple(shape)))
    del first
    full = (len(cases),) + shp
    out = np.empty(full, np.float32) if alloc is None else alloc(full)
    for i, case in enumerate(cases):
        key, path = case[0], case[1]
        a = np.load(path)
        if tuple(a.shape) != shp:
            raise ValueError("image of %s is %s, expected %s" % (key, tuple(a.shape), shp))
        out[i] = a
        del a
    return out


# ------------------------------------------------------------------ host memory
def rss_gb():
    """Current resident set size (GB, 1e9 bytes) of this process, None if unknown."""
    try:
        with open("/proc/self/statm") as f:
            pages = int(f.read().split()[1])
        return pages * os.sysconf("SC_PAGE_SIZE") / BYTES_PER_GB
    except (OSError, ValueError, IndexError, AttributeError):
        return None


def peak_rss_gb():
    """Peak resident set size (GB) of this process since its start (ru_maxrss, KiB on Linux)."""
    try:
        import resource
        return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024.0 / BYTES_PER_GB
    except (ImportError, ValueError, AttributeError):
        return None


def mem_budget_gb(environ=None):
    """(GB, source): SLURM_MEM_PER_NODE (MB) when set, else MemAvailable of /proc/meminfo."""
    env = os.environ if environ is None else environ
    v = env.get("SLURM_MEM_PER_NODE")
    if v:
        try:
            return int(v) * 2 ** 20 / BYTES_PER_GB, "SLURM_MEM_PER_NODE"
        except ValueError:
            pass
    try:
        with open("/proc/meminfo") as f:
            for ln in f:
                if ln.startswith("MemAvailable:"):
                    return int(ln.split()[1]) * 1024 / BYTES_PER_GB, "MemAvailable"
    except (OSError, ValueError, IndexError):
        pass
    return None, None


def free_disk_gb(path):
    try:
        import shutil
        return shutil.disk_usage(path).free / BYTES_PER_GB
    except OSError:
        return None


# ------------------------------------------------------------------ GPU memory (nvidia-smi)
def _smi(args, timeout=10):
    return subprocess.check_output(["nvidia-smi"] + list(args), universal_newlines=True, timeout=timeout,
                                   stdin=subprocess.DEVNULL, stderr=subprocess.DEVNULL)


def gpu_info():
    """[{index, name, memory_total_mib}] of the visible GPUs (nvidia-smi), [] if unavailable."""
    try:
        out = _smi(["--query-gpu=index,name,memory.total", "--format=csv,noheader,nounits"])
    except (OSError, subprocess.SubprocessError):
        return []
    res = []
    for ln in out.strip().splitlines():
        p = [x.strip() for x in ln.split(",")]
        if len(p) >= 3:
            try:
                res.append({"index": int(p[0]), "name": p[1], "memory_total_mib": float(p[2])})
            except ValueError:
                pass
    return res


class GpuSampler(object):
    """Background thread polling nvidia-smi every ``interval`` s for the GPU memory used by this
    process (``--query-compute-apps``, pid match; CUDA context and framework caches included);
    ``max_mib`` is the maximum seen, None if nvidia-smi is unavailable or never listed the pid."""

    def __init__(self, interval=1.0, pid=None):
        self.interval = float(interval)
        self.pid = os.getpid() if pid is None else int(pid)
        self.max_mib = None
        self.samples = 0
        self._stop = threading.Event()
        self._thread = None

    def sample(self):
        try:
            out = _smi(["--query-compute-apps=pid,used_memory", "--format=csv,noheader,nounits"])
        except (OSError, subprocess.SubprocessError):
            return None
        used = None
        for ln in out.strip().splitlines():
            p = [x.strip() for x in ln.split(",")]
            if len(p) >= 2 and p[0] == str(self.pid):
                try:
                    used = (used or 0.0) + float(p[1])
                except ValueError:
                    pass
        if used is not None:
            self.max_mib = used if self.max_mib is None else max(self.max_mib, used)
        self.samples += 1
        return used

    def _loop(self):
        while not self._stop.is_set():
            self.sample()
            self._stop.wait(self.interval)

    def start(self):
        try:
            _smi(["-L"])
        except (OSError, subprocess.SubprocessError):
            return self
        self._thread = threading.Thread(target=self._loop, name="gpu-sampler", daemon=True)
        self._thread.start()
        return self

    def stop(self):
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=15)
        return self.max_mib


# ------------------------------------------------------------------ records
def write_json(obj, path):
    d = os.path.dirname(os.path.abspath(path))
    os.makedirs(d, exist_ok=True)
    tmp = path + ".tmp%d" % os.getpid()
    with open(tmp, "w") as f:
        json.dump(obj, f, indent=1, sort_keys=True, default=_jsonable)
    os.replace(tmp, path)


def _jsonable(x):
    if isinstance(x, (np.integer,)):
        return int(x)
    if isinstance(x, (np.floating,)):
        return float(x)
    if isinstance(x, np.ndarray):
        return x.tolist()
    return str(x)


def git_head(path):
    try:
        return subprocess.check_output(["git", "-C", path, "log", "--oneline", "-1"], universal_newlines=True,
                                       stderr=subprocess.DEVNULL, timeout=20).strip()
    except (OSError, subprocess.SubprocessError):
        return None


class Record(object):
    """The JSON record of one benchmark configuration (one process). ``data`` is written to
    ``path`` by `save` (atomic); `phase` keeps the name of the running phase so an exception or
    a kill leaves it in the record."""

    def __init__(self, path, tool, config, n, settings=None):
        self.path = path
        self.t0 = time.time()
        self.data = {"tool": tool, "config": config, "n": int(n), "status": STATUS_RUNNING, "phase": None,
                     "settings": dict(settings or {}), "reps": [], "hostname": socket.gethostname(),
                     "slurm_job": os.environ.get("SLURM_JOB_ID"), "started": time.strftime("%Y-%m-%d %H:%M:%S"),
                     "mem_budget_gb": mem_budget_gb()[0]}

    def update(self, **kw):
        self.data.update(kw)

    def save(self):
        self.data["elapsed_s"] = time.time() - self.t0
        self.data["host_rss_gb"] = rss_gb()
        self.data["host_peak_rss_gb"] = peak_rss_gb()
        write_json(self.data, self.path)

    def finish(self, status, message=None, gpu_sampler=None, **kw):
        self.data["status"] = status
        if message is not None:
            self.data["message"] = message
        if gpu_sampler is not None:
            self.data["gpu_used_max_mib_nvidia_smi"] = gpu_sampler.stop()
        self.data.update(kw)
        self.save()


def warm_reps(record):
    """The warm reps (rep >= 1) of a record, else all reps."""
    reps = record.get("reps") or []
    warm = [r for r in reps if r.get("rep", 0) >= 1]
    return warm or reps
