"""Static checks of the shell scripts and of what the public repository may contain (design 10, 12)."""
import glob
import os
import re
import subprocess

import pytest

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SLURM = sorted(glob.glob(os.path.join(REPO, "slurm", "*.sh")))
SHELL_SCRIPTS = SLURM + [os.path.join(REPO, "tests", "run_tests_wsl.sh")]
EXPECTED_SLURM = {"smoke.sh", "probe_memory.sh", "train.sh", "predict_mindboggle.sh", "eval_mindboggle.sh",
                  "diagnose_folds.sh"}
# Per script: partition, --time, --mem, --cpus-per-task, GPU job.
HEADERS = {
    "smoke.sh": ("rtx8000", "01:00:00", "64G", "3", True),
    "probe_memory.sh": ("rtx8000", "03:00:00", "64G", "3", True),
    "train.sh": ("rtx8000", "48:00:00", "64G", "3", True),
    "predict_mindboggle.sh": ("rtx8000", "04:00:00", "96G", "3", True),
    "eval_mindboggle.sh": ("basic", "12:00:00", "96G", "8", False),
    "diagnose_folds.sh": ("rtx8000", "01:00:00", "64G", "3", True),
}
# Cluster host names, paths and the user name must not appear in tracked files outside slurm/.
# Built by concatenation so this file does not contain them literally.
NEEDLES = ["/auto" + "fs", "nmr" + ".mgh", "ml" + "sc", "gla" + "cier", "jn" + "85"]
FORBIDDEN_ACCOUNT = "en" + "tre"


def _sbatch_lines(path):
    with open(path) as f:
        return [ln.strip() for ln in f if ln.startswith("#SBATCH")]


def test_slurm_scripts_present():
    assert {os.path.basename(p) for p in SLURM} == EXPECTED_SLURM


@pytest.mark.parametrize("path", SHELL_SCRIPTS, ids=lambda p: os.path.basename(p))
def test_bash_syntax(path):
    res = subprocess.run(["bash", "-n", path], capture_output=True, text=True, timeout=60)
    assert res.returncode == 0, res.stderr


@pytest.mark.parametrize("name", sorted(EXPECTED_SLURM))
def test_sbatch_headers(name):
    path = os.path.join(REPO, "slurm", name)
    lines = _sbatch_lines(path)
    part, time_, mem, cpus, gpu = HEADERS[name]
    for want in ("#SBATCH -A qtim", "#SBATCH -p %s" % part, "#SBATCH -N 1", "#SBATCH --ntasks-per-node=1",
                 "#SBATCH --cpus-per-task=%s" % cpus, "#SBATCH --mem=%s" % mem, "#SBATCH --time=%s" % time_):
        assert want in lines, (name, want)
    assert ("#SBATCH --gpus=1" in lines) == gpu, name
    assert not any("--gpus" in ln for ln in lines) or gpu
    assert sum(ln.startswith("#SBATCH -A ") for ln in lines) == 1
    assert any(ln.startswith("#SBATCH --output=") and "inr_runs/logs/%x-%j.out" in ln for ln in lines)
    assert any(ln.startswith("#SBATCH --error=") and "inr_runs/logs/%x-%j.err" in ln for ln in lines)
    with open(path) as f:
        text = f.read()
    assert "DO NOT submit without Jay's approval" in text
    assert "PYTHONDONTWRITEBYTECODE=1" in text and "TMPDIR=/scratch/" in text
    assert "</dev/null" in text


def test_no_forbidden_account():
    for path in SLURM:
        with open(path) as f:
            assert FORBIDDEN_ACCOUNT not in f.read().lower(), path


def _posix_gitdir(gitdir):
    """Map a Windows gitdir ('E:/...') to its WSL mount ('/mnt/e/...') when running on Linux."""
    m = re.match(r"^([A-Za-z]):[\\/](.*)$", gitdir)
    if m is None or os.name == "nt":
        return gitdir
    return "/mnt/%s/%s" % (m.group(1).lower(), m.group(2).replace("\\", "/"))


def repo_files():
    """Files git would track (tracked + untracked, not ignored), relative to the repo."""
    cmd = ["ls-files", "-z", "--cached", "--others", "--exclude-standard"]
    res = subprocess.run(["git", "-C", REPO] + cmd, capture_output=True, timeout=60)
    if res.returncode != 0:
        # A worktree created on Windows points to its gitdir with a drive path; map it for WSL.
        dotgit = os.path.join(REPO, ".git")
        if not os.path.isfile(dotgit):
            pytest.fail("git ls-files failed: %s" % res.stderr.decode(errors="replace"))
        with open(dotgit) as f:
            gitdir = f.read().split("gitdir:", 1)[-1].strip()
        res = subprocess.run(["git", "--git-dir=" + _posix_gitdir(gitdir), "--work-tree=" + REPO] + cmd,
                             capture_output=True, timeout=60)
        assert res.returncode == 0, res.stderr.decode(errors="replace")
    files = sorted({f for f in res.stdout.decode().split("\0") if f})
    return [f for f in files if os.path.isfile(os.path.join(REPO, f))]


def test_line_endings_lf():
    files = [f for f in repo_files() if f.endswith((".sh", ".py"))]
    assert any(f.startswith("slurm/") for f in files) and "tests/run_tests_wsl.sh" in files
    bad = []
    for f in files:
        with open(os.path.join(REPO, f), "rb") as fh:
            if b"\r" in fh.read():
                bad.append(f)
    assert not bad, bad


def test_no_cluster_names_outside_slurm():
    files = repo_files()
    assert "README.md" in files and "inrgroup/predict.py" in files
    hits = []
    for f in files:
        if f.startswith("slurm/"):
            continue
        with open(os.path.join(REPO, f), "rb") as fh:
            text = fh.read().decode("utf-8", errors="replace").lower()
        hits += ["%s: %s" % (f, n) for n in NEEDLES if n in text]
    assert not hits, hits
