"""Compare two exports of inrgroup.predict (MultiMorph layout): python scripts/compare_exports.py A B
[--atol 0] [--out JSON] [--workers 4].

Both folders must hold the same set of *.nii.gz files and a predict.json (else exit 2). Per file:
shape and dtype, max |a - b| for float arrays (NaN at the same voxels counts as equal), the number
of differing voxels for integer arrays. predict.json: equality of the per-subject inverse stats,
the inverse summary, the non-finite counts, the recenter record (without timing), the two_pass and
cascade pass records (without timing / GPU peak), svf_integration, svf_velocity_scale and
subject_dirs. Exit 0 if every float difference is <= --atol, every integer array is identical and
the statistics are equal; else 1. ``max_rel_diff`` of each statistic is reported as well.
"""
import argparse
import glob
import json
import math
import os
import sys
from concurrent.futures import ThreadPoolExecutor

import numpy as np

DONE_NAME = "predict.json"
DROP = {"timing_s", "gpu_peak", "compose_s"}


class BadInput(ValueError):
    pass


def _niftis(folder):
    return sorted(os.path.basename(p) for p in glob.glob(os.path.join(folder, "*.nii.gz")))


def _load(path):
    import nibabel as nib
    return np.asanyarray(nib.load(path).dataobj)


def _strip(x):
    if isinstance(x, dict):
        return {k: _strip(v) for k, v in x.items() if k not in DROP}
    if isinstance(x, list):
        return [_strip(v) for v in x]
    return x


def _num(x):
    return isinstance(x, (int, float)) and not isinstance(x, bool)


def _diff(a, b):
    """(equal, max relative difference of the numbers) of two JSON values (NaN == NaN)."""
    if isinstance(a, dict) and isinstance(b, dict):
        if set(a) != set(b):
            return False, float("inf")
        res = [_diff(a[k], b[k]) for k in a]
        return all(r[0] for r in res), max([r[1] for r in res] + [0.0])
    if isinstance(a, list) and isinstance(b, list):
        if len(a) != len(b):
            return False, float("inf")
        res = [_diff(u, v) for u, v in zip(a, b)]
        return all(r[0] for r in res), max([r[1] for r in res] + [0.0])
    if _num(a) and _num(b):
        fa, fb = float(a), float(b)
        if math.isnan(fa) or math.isnan(fb):
            return math.isnan(fa) and math.isnan(fb), (0.0 if math.isnan(fa) and math.isnan(fb) else float("inf"))
        if fa == fb:
            return True, 0.0
        return False, abs(fa - fb) / max(abs(fa), abs(fb))
    return a == b, (0.0 if a == b else float("inf"))


def _stats(ra, rb):
    def pick(r):
        c = r.get("cascade") or {}
        return {"inverse.per_subject": r.get("inverse", {}).get("per_subject"),
                "inverse.summary": r.get("inverse", {}).get("summary"),
                "nonfinite": r.get("nonfinite"), "recenter": r.get("recenter"), "two_pass": r.get("two_pass"),
                "cascade.pass_records": c.get("pass_records"), "svf_integration": r.get("svf_integration"),
                "svf_velocity_scale": r.get("svf_velocity_scale"), "subject_dirs": r.get("subject_dirs")}
    pa, pb = pick(ra), pick(rb)
    out = {}
    for key in pa:
        eq, rel = _diff(_strip(pa[key]), _strip(pb[key]))
        out[key] = {"equal": bool(eq), "max_rel_diff": rel}
    return out


def _compare_file(a, b, name):
    x, y = _load(os.path.join(a, name)), _load(os.path.join(b, name))
    r = {"shape": list(x.shape), "dtype": str(x.dtype)}
    if x.shape != y.shape or x.dtype != y.dtype:
        r.update(same_layout=False, other_shape=list(y.shape), other_dtype=str(y.dtype))
        return r
    r["same_layout"] = True
    if np.issubdtype(x.dtype, np.floating):
        xn, yn = np.isnan(x), np.isnan(y)
        if not np.array_equal(xn, yn):
            r["max_abs_diff"] = float("inf")
        else:
            ok = ~xn
            r["max_abs_diff"] = float(np.max(np.abs(x[ok].astype(np.float64) - y[ok]))) if ok.any() else 0.0
    else:
        r["diff_voxels"] = int(np.count_nonzero(x != y))
    return r


def compare(a, b, atol=0.0, workers=4):
    """Comparison record of export folders ``a`` and ``b`` (module docstring); ``identical`` is the
    verdict. Raises BadInput if the file sets differ or a predict.json is missing."""
    for d in (a, b):
        if not os.path.isfile(os.path.join(d, DONE_NAME)):
            raise BadInput("%s has no %s" % (d, DONE_NAME))
    fa, fb = _niftis(a), _niftis(b)
    if fa != fb:
        raise BadInput("the NIfTI sets differ: only in A %s, only in B %s" % (
            sorted(set(fa) - set(fb))[:10], sorted(set(fb) - set(fa))[:10]))
    if not fa:
        raise BadInput("no *.nii.gz in %s" % a)
    with ThreadPoolExecutor(max(1, int(workers))) as ex:
        files = dict(zip(fa, ex.map(lambda f: _compare_file(a, b, f), fa)))
    with open(os.path.join(a, DONE_NAME)) as f:
        ra = json.load(f)
    with open(os.path.join(b, DONE_NAME)) as f:
        rb = json.load(f)
    stats = _stats(ra, rb)
    max_float = max([r.get("max_abs_diff", 0.0) for r in files.values()] + [0.0])
    int_voxels = sum(r.get("diff_voxels", 0) for r in files.values())
    layout_ok = all(r["same_layout"] for r in files.values())
    identical = (layout_ok and max_float <= float(atol) and int_voxels == 0
                 and all(s["equal"] for s in stats.values()))
    return {"a": os.path.abspath(a), "b": os.path.abspath(b), "atol": float(atol), "n_files": len(files),
            "identical": bool(identical), "same_layout": bool(layout_ok), "max_float_abs_diff": max_float,
            "int_diff_voxels": int(int_voxels), "files": files, "stats": stats}


def main(argv=None):
    p = argparse.ArgumentParser(prog="python scripts/compare_exports.py", description=__doc__.split("\n")[0])
    p.add_argument("a")
    p.add_argument("b")
    p.add_argument("--atol", type=float, default=0.0, help="max |a - b| allowed for float arrays (default 0)")
    p.add_argument("--out", default=None, help="write the comparison record (JSON)")
    p.add_argument("--workers", type=int, default=4, help="threads reading the NIfTI files")
    args = p.parse_args(argv)
    try:
        res = compare(args.a, args.b, args.atol, args.workers)
    except BadInput as e:
        print("error: %s" % e, file=sys.stderr)
        return 2
    if args.out:
        with open(args.out, "w") as f:
            json.dump(res, f, indent=1, sort_keys=True)
    bad_files = [k for k, r in sorted(res["files"].items())
                 if not r["same_layout"] or r.get("max_abs_diff", 0.0) > args.atol or r.get("diff_voxels", 0)]
    bad_stats = [k for k, s in sorted(res["stats"].items()) if not s["equal"]]
    print("compared %d files: max float |diff| %.3g (atol %g), differing label voxels %d, files over tolerance %d %s"
          % (res["n_files"], res["max_float_abs_diff"], args.atol, res["int_diff_voxels"], len(bad_files),
             bad_files[:5]))
    print("statistics: %s" % ", ".join("%s %s (rel %.3g)" % (k, "equal" if s["equal"] else "DIFFER", s["max_rel_diff"])
                                       for k, s in sorted(res["stats"].items())))
    print("RESULT: %s" % ("identical" if res["identical"] else "different (%s)" % ", ".join(bad_files[:3] + bad_stats)))
    return 0 if res["identical"] else 1


if __name__ == "__main__":
    sys.exit(main())
