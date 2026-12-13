"""Locate the sibling project's evaluator (brain-group-rad, package ``evaluation``) and run it in a
subprocess (design 8, open point 5).

The sibling clone is only read: the subprocess gets ``PYTHONDONTWRITEBYTECODE=1`` so no
``__pycache__`` is written into it. Its location is the environment variable ``BGR_REPO`` (if it
contains ``evaluation/evaluate.py``), else the first ``<ancestor>/brain-group-rad`` among the
ancestors of this repository (works from the main checkout, from ``.worktrees/<name>`` and on a
cluster where both clones share a parent folder).
"""
import os
import subprocess
import sys

CONVENTION_FLAGS = ["--components", "xyz", "--signs", "+++", "--units", "mm"]
SIBLING_NAME = "brain-group-rad"
_MARKER = os.path.join("evaluation", "evaluate.py")
_MAX_ANCESTORS = 6


def _has_evaluator(path):
    return bool(path) and os.path.isfile(os.path.join(path, _MARKER))


def find_bgr_repo(start=None):
    """Path of the sibling clone containing evaluation/evaluate.py, or None."""
    env = os.environ.get("BGR_REPO")
    if env and _has_evaluator(env):
        return os.path.abspath(env)
    cur = os.path.abspath(start) if start else os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    for _ in range(_MAX_ANCESTORS + 1):
        cand = os.path.join(cur, SIBLING_NAME)
        if _has_evaluator(cand):
            return cand
        parent = os.path.dirname(cur)
        if parent == cur:
            break
        cur = parent
    return None


def run_evaluator(argv, bgr_repo, cwd=None, timeout=None):
    """Run ``python -m evaluation <argv>`` with the sibling clone on PYTHONPATH.

    Returns the subprocess.CompletedProcess (returncode, stdout, stderr as text)."""
    env = dict(os.environ)
    env.update(PYTHONPATH=str(bgr_repo), PYTHONDONTWRITEBYTECODE="1", OMP_NUM_THREADS="1")
    cmd = [sys.executable, "-m", "evaluation"] + [str(a) for a in argv]
    return subprocess.run(cmd, cwd=cwd, env=env, capture_output=True, text=True, timeout=timeout)


def field_templates(out):
    """(fwd, inv, moved) path templates with {subject_dir} of a predict output folder."""
    return tuple(os.path.join(out, "{subject_dir}_%s.nii.gz" % k) for k in ("fwd", "inv", "moved"))
