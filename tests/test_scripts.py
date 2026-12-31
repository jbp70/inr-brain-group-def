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
                  "diagnose_folds.sh", "val_parcel_dice.sh", "scaling_bench.sh", "scaling_bench_sibling.sh",
                  "multimorph_scaling_bench.sh"}
# Per script: partition, --time, --mem, --cpus-per-task, GPU job.
HEADERS = {
    "smoke.sh": ("rtx8000", "01:00:00", "64G", "3", True),
    "probe_memory.sh": ("rtx8000", "03:00:00", "64G", "3", True),
    "train.sh": ("rtx8000", "48:00:00", "64G", "3", True),
    "predict_mindboggle.sh": ("rtx8000", "04:00:00", "96G", "3", True),
    "eval_mindboggle.sh": ("basic", "12:00:00", "96G", "8", False),
    "diagnose_folds.sh": ("rtx8000", "01:00:00", "64G", "3", True),
    "val_parcel_dice.sh": ("rtx8000", "01:00:00", "64G", "3", True),
    "scaling_bench.sh": ("rtx8000", "12:00:00", "128G", "3", True),
    "scaling_bench_sibling.sh": ("rtx8000", "16:00:00", "128G", "3", True),
    "multimorph_scaling_bench.sh": ("rtx8000", "03:00:00", "128G", "3", True),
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


def _fake_tools(tmp_path):
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    for name, body in (("singularity", "printf '%s\\n' \"$*\" >> \"$LOG\"\nexit 0\n"), ("nvidia-smi", "exit 0\n")):
        p = bin_dir / name
        p.write_text("#!/usr/bin/env bash\n" + body)
        p.chmod(0o755)
    return str(bin_dir)


def test_predict_mindboggle_env_overrides(tmp_path):
    """RECENTER / SVF_INTEGRATION / SVF_INTEGRATION_STEPS add their flags to the predict call only
    when set; the rest of the call is unchanged (singularity and nvidia-smi faked)."""
    bin_dir = _fake_tools(tmp_path)
    (tmp_path / "ck.pt").write_bytes(b"")
    (tmp_path / "bgr" / "evaluation").mkdir(parents=True)
    (tmp_path / "bgr" / "evaluation" / "evaluate.py").write_text("")
    skip = {"RECENTER", "SVF_INTEGRATION", "SVF_INTEGRATION_STEPS", "SVF_VELOCITY_SCALE", "TWO_PASS", "EXTRA",
            "SLURM_JOB_ID", "OUT", "REPO", "STREAM_EXPORT", "FIELD_CHUNK", "WRITE_WORKERS", "COMPARE_TO", "SPILL_DIR"}
    base = {k: v for k, v in os.environ.items() if k not in skip}
    base.update(PATH=bin_dir + os.pathsep + os.environ.get("PATH", ""), CKPT=str(tmp_path / "ck.pt"),
                BGR_REPO=str(tmp_path / "bgr"), OUT=str(tmp_path / "out"), REPO=REPO, NAME="t")
    flags = ["--recenter 2", "--svf-integration-grid fine", "--svf-integration-steps 8", "--svf-velocity-scale 1.3",
             "--two-pass"]
    lines, all_calls = [], []
    for k, extra in enumerate(({}, {"RECENTER": "2", "SVF_INTEGRATION": "fine", "SVF_INTEGRATION_STEPS": "8",
                                    "SVF_VELOCITY_SCALE": "1.3", "TWO_PASS": "1"},
                               {"STREAM_EXPORT": "1", "FIELD_CHUNK": "2", "WRITE_WORKERS": "3",
                                "SPILL_DIR": str(tmp_path / "sp")},
                               {"COMPARE_TO": str(tmp_path / "ref")})):
        log = tmp_path / ("calls%d.log" % k)
        env = dict(base, LOG=str(log), **extra)
        res = subprocess.run(["bash", os.path.join(REPO, "slurm", "predict_mindboggle.sh")], env=env,
                             capture_output=True, text=True, timeout=120)
        assert res.returncode == 0, res.stdout[-2000:] + res.stderr[-2000:]
        calls = log.read_text().splitlines()
        assert len(calls) == (4 if "COMPARE_TO" in extra else 3) and "inrgroup.predict" in calls[0], calls
        lines.append(calls[0])
        all_calls.append(calls)
    assert not any(f.split()[0] in lines[0] for f in flags + ["--stream-export", "--field-chunk", "--write-workers",
                                                            "--spill-dir"])
    assert all(f in lines[1] for f in flags)
    assert lines[1].replace(" " + " ".join(flags), "") == lines[0]
    assert lines[2] == lines[0] + " --stream-export --field-chunk 2 --write-workers 3 --spill-dir %s" % (tmp_path / "sp")
    assert lines[3] == lines[0]
    cmp_call = all_calls[3][1]
    assert "scripts/compare_exports.py %s %s --out %s" % (tmp_path / "ref", tmp_path / "out",
                                                         tmp_path / "out" / "compare.json") in cmp_call
    assert "check-convention" in all_calls[3][2]


def test_scaling_bench_default_configs(tmp_path):
    """slurm/scaling_bench.sh with the default CONFIGS (singularity and nvidia-smi faked): one run
    call per configuration with the documented flags, EXPORT_REPS for the *_export ones, and
    EXPORT_DIR / SPILL_DIR removed after an export run."""
    bin_dir = _fake_tools(tmp_path)
    for name in ("x2.pt", "v2.pt"):
        (tmp_path / name).write_bytes(b"")
    lists = tmp_path / "lists"
    lists.mkdir()
    (lists / "group_N3.txt").write_text("a/1\na/2\na/3\n")
    (lists / "groups.json").write_text("{}")
    exp = tmp_path / "exp"
    exp.mkdir()
    skip = {"CONFIGS", "REPS", "EXPORT_REPS", "LABEL_SET", "WRITE_WORKERS", "EXTRA", "STORE", "SLURM_JOB_ID",
            "FIELD_CHUNK", "ENC_CHUNK", "X3B_CKPT", "SPILL_DIR"}
    env = {k: v for k, v in os.environ.items() if k not in skip}
    env.update(PATH=bin_dir + os.pathsep + os.environ.get("PATH", ""), LOG=str(tmp_path / "calls.log"), REPO=REPO,
               LISTS=str(lists), SIZES="3", X2_CKPT=str(tmp_path / "x2.pt"), V2_CKPT=str(tmp_path / "v2.pt"),
               OUT=str(tmp_path / "out"), EXPORT_DIR=str(exp), SPILL_DIR=str(tmp_path / "spill"))
    (tmp_path / "spill").mkdir()
    res = subprocess.run(["bash", os.path.join(REPO, "slurm", "scaling_bench.sh")], env=env, capture_output=True,
                         text=True, timeout=120)
    assert res.returncode == 0, res.stdout[-2000:] + res.stderr[-2000:]
    calls = (tmp_path / "calls.log").read_text().splitlines()
    runs = {c.split("--config ")[1].split()[0]: c for c in calls if " run --checkpoint " in c}
    assert sorted(runs) == sorted(["x2_coarse", "x2_fine_rc2", "x2_2pass_fine_rc2", "x2_fine_rc2_cpu",
                                   "x2_fine_rc2_cpu_pageable", "v2_fine_rc2", "x2_fine_rc2_export", "v2_fine_rc2_export"])
    for cfg in ("x2_fine_rc2_cpu", "x2_fine_rc2_cpu_pageable"):
        assert "--path stream --svf-integration-grid fine --recenter 2" in runs[cfg]
        assert "--store-device cpu " in runs[cfg] and ("--no-pin-store" in runs[cfg]) is cfg.endswith("pageable")
    assert all("--store-device auto " in runs[c] for c in runs if not c.endswith(("_cpu", "_pageable")))
    assert "summarize" in calls[-1]
    assert "--checkpoint %s" % (tmp_path / "v2.pt") in runs["v2_fine_rc2"]
    assert "--path export --fields-only --svf-integration-grid fine --recenter 2" in runs["v2_fine_rc2"]
    for cfg, ck in (("x2_fine_rc2_export", "x2.pt"), ("v2_fine_rc2_export", "v2.pt")):
        c = runs[cfg]
        assert "--checkpoint %s" % (tmp_path / ck) in c and "--fields-only" not in c
        assert ("--path export --svf-integration-grid fine --recenter 2 --export-dir %s --label-set train18 "
                "--write-workers 2 --spill-dir %s" % (exp, tmp_path / "spill")) in c
        assert "--reps 1 " in c
    assert all("--reps 2 " in runs[c] for c in ("x2_coarse", "x2_fine_rc2", "x2_2pass_fine_rc2", "v2_fine_rc2"))
    assert all("--spill-dir" not in runs[c] for c in runs if not c.endswith("_export"))
    assert not exp.exists() and not (tmp_path / "spill").exists()


def test_scaling_bench_spill_configs(tmp_path):
    """x2_fine_rc2_spill / v2_fine_rc2_spill (not default): fields-only export path with --spill-dir,
    REPS (not EXPORT_REPS), SPILL_DIR removed after every N, checkpoints X2_CKPT / V2_CKPT."""
    bin_dir = _fake_tools(tmp_path)
    for name in ("x2.pt", "v2.pt"):
        (tmp_path / name).write_bytes(b"")
    lists = tmp_path / "lists"
    lists.mkdir()
    for n in (2, 3):
        (lists / ("group_N%d.txt" % n)).write_text("".join("a/%d\n" % i for i in range(n)))
    (lists / "groups.json").write_text("{}")
    spill = tmp_path / "spill"
    spill.mkdir()
    skip = {"CONFIGS", "REPS", "EXPORT_REPS", "EXTRA", "STORE", "SLURM_JOB_ID", "SPILL_DIR", "EXPORT_DIR"}
    env = {k: v for k, v in os.environ.items() if k not in skip}
    env.update(PATH=bin_dir + os.pathsep + os.environ.get("PATH", ""), LOG=str(tmp_path / "calls.log"), REPO=REPO,
               LISTS=str(lists), SIZES="2 3", CONFIGS="x2_fine_rc2_spill v2_fine_rc2_spill",
               X2_CKPT=str(tmp_path / "x2.pt"), V2_CKPT=str(tmp_path / "v2.pt"), OUT=str(tmp_path / "out"),
               SPILL_DIR=str(spill), EXPORT_DIR=str(tmp_path / "exp"))
    res = subprocess.run(["bash", os.path.join(REPO, "slurm", "scaling_bench.sh")], env=env, capture_output=True,
                         text=True, timeout=120)
    assert res.returncode == 0, res.stdout[-2000:] + res.stderr[-2000:]
    calls = [c for c in (tmp_path / "calls.log").read_text().splitlines() if " run --checkpoint " in c]
    assert len(calls) == 4
    for c in calls:
        cfg = c.split("--config ")[1].split()[0]
        assert cfg in ("x2_fine_rc2_spill", "v2_fine_rc2_spill")
        assert "--checkpoint %s" % (tmp_path / (cfg[:2] + ".pt")) in c
        assert ("--path export --fields-only --svf-integration-grid fine --recenter 2 --spill-dir %s" % spill) in c
        assert "--reps 2 " in c and "--store-device auto " in c and "--export-dir" not in c
    assert not spill.exists()


_PROBE_SVF = "--ckpt-encoder --amp --deformation svf_coarse --svf-steps 7 --lambda-smooth-coarse 4"
PROBE_CASCADE_VARIANTS = {      # cascade design 7.1
    "v1_f2_nores": "--cascade frozen --svf-factor 2 --svf-residual 0",
    "v1s1res_f2_nores": "--cascade frozen --stage1-residual 1 --svf-factor 2 --svf-residual 0",
    "v1_f2_res": "--cascade frozen --svf-factor 2 --svf-residual 1",
    "v1_f1_nores": "--cascade frozen --svf-factor 1 --svf-residual 0 --fullres-chunk 4",
    "v1_f1_res": "--cascade frozen --svf-factor 1 --svf-residual 1 --fullres-chunk 4",
    "v2_full": "--cascade recursive --passes 2 --recursive-grad full --svf-factor 2 --svf-residual 0",
    "v2_detach": "--cascade recursive --passes 2 --recursive-grad detach --svf-factor 2 --svf-residual 0",
}


def test_probe_memory_cascade_variants():
    """slurm/probe_memory.sh's variant_flags (extracted and run in bash) gives exactly the design
    7.1 flags for every cascade variant, keeps the existing variants and rejects unknown names;
    the header documents each variant and the one-job submit line."""
    path = os.path.join(REPO, "slurm", "probe_memory.sh")
    names = ["ckpt", "svf2_nores"] + sorted(PROBE_CASCADE_VARIANTS) + ["nope"]
    script = ('eval "$(sed -n \'/^variant_flags() {/,/^}/p\' "$1")"; shift\n'
              'for v in "$@"; do if f=$(variant_flags "$v"); then echo "$v=$f"; else echo "$v=UNKNOWN"; fi; done\n')
    res = subprocess.run(["bash", "-c", script, "x", path] + names, capture_output=True, text=True, timeout=60)
    assert res.returncode == 0, res.stderr
    got = dict(ln.split("=", 1) for ln in res.stdout.splitlines())
    assert got["ckpt"] == "--ckpt-encoder" and got["nope"] == "UNKNOWN"
    assert got["svf2_nores"] == ("--ckpt-encoder --amp --deformation svf_coarse --svf-factor 2 --svf-steps 7 "
                                 "--svf-residual 0 --lambda-smooth-coarse 4")
    for v, flags in PROBE_CASCADE_VARIANTS.items():
        assert got[v] == _PROBE_SVF + " " + flags, v
    with open(path) as f:
        header = [ln for ln in f.read().splitlines() if ln.startswith("#")]
    for v in PROBE_CASCADE_VARIANTS:
        assert any(ln.split()[1:2] == [v] for ln in header), v
    assert any('VARIANTS="%s"' % " ".join(PROBE_CASCADE_VARIANTS) in ln and "N_LIST=4,8,16,24,32" in ln
               and "--time=02:00:00" in ln for ln in header)


PROBE_PAIR_FOLD_VARIANTS = {    # pair-fold design 7: variant -> (base variant, pairs M)
    "svf2_nores_pf16": ("svf2_nores", 16), "svf2_nores_pf32": ("svf2_nores", 32),
    "v2_full_pf8": ("v2_full", 8), "v2_full_pf16": ("v2_full", 16), "v2_full_pf32": ("v2_full", 32),
    "v2_detach_pf16": ("v2_detach", 16),
}


def test_probe_memory_pair_fold_variants():
    """Every pair-fold variant of slurm/probe_memory.sh is its base variant's flags plus
    ' --lambda-pair-fold 1 --pair-fold-pairs M'; the header documents each and has the one-job
    submit line."""
    path = os.path.join(REPO, "slurm", "probe_memory.sh")
    names = sorted(set(PROBE_PAIR_FOLD_VARIANTS) | {b for b, _ in PROBE_PAIR_FOLD_VARIANTS.values()})
    script = ('eval "$(sed -n \'/^variant_flags() {/,/^}/p\' "$1")"; shift\n'
              'for v in "$@"; do if f=$(variant_flags "$v"); then echo "$v=$f"; else echo "$v=UNKNOWN"; fi; done\n')
    res = subprocess.run(["bash", "-c", script, "x", path] + names, capture_output=True, text=True, timeout=60)
    assert res.returncode == 0, res.stderr
    got = dict(ln.split("=", 1) for ln in res.stdout.splitlines())
    for v, (base, m) in PROBE_PAIR_FOLD_VARIANTS.items():
        assert got[base] != "UNKNOWN", base
        assert got[v] == got[base] + " --lambda-pair-fold 1 --pair-fold-pairs %d" % m, v
    with open(path) as f:
        header = [ln for ln in f.read().splitlines() if ln.startswith("#")]
    for v in PROBE_PAIR_FOLD_VARIANTS:
        assert any(ln.split()[1:2] == [v] for ln in header), v
    submit = ('PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True VARIANTS="svf2_nores svf2_nores_pf16 svf2_nores_pf32 '
              'v2_full v2_full_pf8 v2_full_pf16 v2_full_pf32" N_LIST=16,24,32 P_LIST=48 MLPS=fourier '
              'sbatch --time=01:30:00 --mem=64G slurm/probe_memory.sh')
    assert any(submit in ln for ln in header)


PROBE_STAGE_VARIANTS = {    # implicit-group-stage design 7.2: variant -> (base variant, added flags)
    "stg_x2_aligned": ("svf2_nores", "--implicit-stage 1 --stage-context aligned --stage-train stage"),
    "stg_x2_same_voxel": ("svf2_nores", "--implicit-stage 1 --stage-context same_voxel --stage-train stage"),
    "stg_x2_none": ("svf2_nores", "--implicit-stage 1 --stage-context none --stage-train stage"),
    "stg_x2_aligned_m4": ("stg_x2_aligned", "--stage-margin 4"),
    "stg_x2_aligned_all": ("svf2_nores", "--implicit-stage 1 --stage-context aligned --stage-train all"),
    "stg_v2_aligned": ("v2_full", "--implicit-stage 1 --stage-context aligned --stage-train stage"),
    "stg_v2_aligned_all": ("v2_full", "--implicit-stage 1 --stage-context aligned --stage-train all"),
}


def test_probe_memory_stage_variants():
    """Every implicit-stage variant of slurm/probe_memory.sh is its base variant's flags plus the
    stage flags of design 7.2; the header documents each and has the one-job submit line."""
    path = os.path.join(REPO, "slurm", "probe_memory.sh")
    names = sorted(set(PROBE_STAGE_VARIANTS) | {b for b, _ in PROBE_STAGE_VARIANTS.values()})
    script = ('eval "$(sed -n \'/^variant_flags() {/,/^}/p\' "$1")"; shift\n'
              'for v in "$@"; do if f=$(variant_flags "$v"); then echo "$v=$f"; else echo "$v=UNKNOWN"; fi; done\n')
    res = subprocess.run(["bash", "-c", script, "x", path] + names, capture_output=True, text=True, timeout=60)
    assert res.returncode == 0, res.stderr
    got = dict(ln.split("=", 1) for ln in res.stdout.splitlines())
    for v, (base, extra) in PROBE_STAGE_VARIANTS.items():
        assert got[base] != "UNKNOWN", base
        assert got[v] == got[base] + " " + extra, v
    assert got["stg_x2_aligned_m4"] == ("--ckpt-encoder --amp --deformation svf_coarse --svf-factor 2 --svf-steps 7 "
                                        "--svf-residual 0 --lambda-smooth-coarse 4 --implicit-stage 1 "
                                        "--stage-context aligned --stage-train stage --stage-margin 4")
    with open(path) as f:
        header = [ln for ln in f.read().splitlines() if ln.startswith("#")]
    for v in PROBE_STAGE_VARIANTS:
        assert any(ln.split()[1:2] == [v] for ln in header), v
    submit = ('PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True VARIANTS="svf2_nores stg_x2_aligned stg_x2_same_voxel '
              'stg_x2_none stg_x2_aligned_m4 stg_x2_aligned_all v2_full stg_v2_aligned stg_v2_aligned_all" '
              'N_LIST=16,24,32,48,64 P_LIST=48 MLPS=fourier EXTRA_ARGS="--enc-widths 20,40,80,120,160" '
              'sbatch --time=01:00:00 --mem=64G slurm/probe_memory.sh')
    assert any(submit in ln for ln in header)


PROBE_STAGE_INV_VARIANTS = {    # stage-inverse-fold design 3.6: variant -> base variant (+ --lambda-stage-inv-fold 1)
    "stg_x2_aligned_inv": "stg_x2_aligned", "stg_v2_aligned_inv": "stg_v2_aligned",
}


def test_probe_memory_stage_inverse_variants():
    """T-I12: every inverse-term variant of slurm/probe_memory.sh is its base variant's flags plus
    ' --lambda-stage-inv-fold 1'; the header documents each and has the one-job submit line."""
    path = os.path.join(REPO, "slurm", "probe_memory.sh")
    names = sorted(set(PROBE_STAGE_INV_VARIANTS) | set(PROBE_STAGE_INV_VARIANTS.values()))
    script = ('eval "$(sed -n \'/^variant_flags() {/,/^}/p\' "$1")"; shift\n'
              'for v in "$@"; do if f=$(variant_flags "$v"); then echo "$v=$f"; else echo "$v=UNKNOWN"; fi; done\n')
    res = subprocess.run(["bash", "-c", script, "x", path] + names, capture_output=True, text=True, timeout=60)
    assert res.returncode == 0, res.stderr
    got = dict(ln.split("=", 1) for ln in res.stdout.splitlines())
    for v, base in PROBE_STAGE_INV_VARIANTS.items():
        assert got[base] != "UNKNOWN", base
        assert got[v] == got[base] + " --lambda-stage-inv-fold 1", v
    assert got["stg_v2_aligned_inv"] == ("--ckpt-encoder --amp --deformation svf_coarse --svf-steps 7 "
                                         "--lambda-smooth-coarse 4 --cascade recursive --passes 2 --recursive-grad full "
                                         "--svf-factor 2 --svf-residual 0 --implicit-stage 1 --stage-context aligned "
                                         "--stage-train stage --lambda-stage-inv-fold 1")
    with open(path) as f:
        header = [ln for ln in f.read().splitlines() if ln.startswith("#")]
    for v in PROBE_STAGE_INV_VARIANTS:
        assert any(ln.split()[1:2] == [v] for ln in header), v
    submit = ('PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True VARIANTS="stg_x2_aligned stg_x2_aligned_inv '
              'stg_v2_aligned stg_v2_aligned_inv" N_LIST=16,24,32,48 P_LIST=48 MLPS=fourier '
              'EXTRA_ARGS="--enc-widths 20,40,80,120,160" sbatch --time=01:00:00 --mem=64G slurm/probe_memory.sh')
    assert any(submit in ln for ln in header)


PROBE_STAGE_CF_VARIANTS = {    # stage-composed-fold design 6: variant -> (base variant, added flags)
    "stg_x2_aligned_cf16": ("stg_x2_aligned", "--lambda-stage-composed-fold 1 --stage-composed-fold-pairs 16"),
    "stg_v2_aligned_cf16": ("stg_v2_aligned", "--lambda-stage-composed-fold 1 --stage-composed-fold-pairs 16"),
    "stg_v2_aligned_cf32": ("stg_v2_aligned", "--lambda-stage-composed-fold 1 --stage-composed-fold-pairs 32"),
    "stg_v2_aligned_cfi16": ("stg_v2_aligned_cf16", "--stage-composed-fold-map inverse"),
}


def test_probe_memory_stage_composed_variants():
    """T-C12: every composed-term variant of slurm/probe_memory.sh is its base variant's flags plus the term's flags;
    the header documents each and has the one-job submit line (pinned to the RTX 8000)."""
    path = os.path.join(REPO, "slurm", "probe_memory.sh")
    names = sorted(set(PROBE_STAGE_CF_VARIANTS) | {b for b, _ in PROBE_STAGE_CF_VARIANTS.values()})
    script = ('eval "$(sed -n \'/^variant_flags() {/,/^}/p\' "$1")"; shift\n'
              'for v in "$@"; do if f=$(variant_flags "$v"); then echo "$v=$f"; else echo "$v=UNKNOWN"; fi; done\n')
    res = subprocess.run(["bash", "-c", script, "x", path] + names, capture_output=True, text=True, timeout=60)
    assert res.returncode == 0, res.stderr
    got = dict(ln.split("=", 1) for ln in res.stdout.splitlines())
    for v, (base, extra) in PROBE_STAGE_CF_VARIANTS.items():
        assert got[base] != "UNKNOWN", base
        assert got[v] == got[base] + " " + extra, v
    assert got["stg_v2_aligned_cfi16"] == ("--ckpt-encoder --amp --deformation svf_coarse --svf-steps 7 "
                                           "--lambda-smooth-coarse 4 --cascade recursive --passes 2 --recursive-grad full "
                                           "--svf-factor 2 --svf-residual 0 --implicit-stage 1 --stage-context aligned "
                                           "--stage-train stage --lambda-stage-composed-fold 1 "
                                           "--stage-composed-fold-pairs 16 --stage-composed-fold-map inverse")
    with open(path) as f:
        header = [ln for ln in f.read().splitlines() if ln.startswith("#")]
    for v in PROBE_STAGE_CF_VARIANTS:
        assert any(ln.split()[1:2] == [v] for ln in header), v
    submit = ('PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True VARIANTS="stg_x2_aligned stg_x2_aligned_cf16 '
              'stg_v2_aligned stg_v2_aligned_cf16 stg_v2_aligned_cf32 stg_v2_aligned_cfi16" N_LIST=16,24,32 P_LIST=48 '
              'MLPS=fourier EXTRA_ARGS="--enc-widths 20,40,80,120,160" sbatch --gpus=quadro_rtx_8000:1 '
              '--time=01:00:00 --mem=64G slurm/probe_memory.sh')
    assert any(submit in ln for ln in header)


def test_probe_memory_stage_pass2_variants():
    """stage-pass2-features AC 12: stg_v2_aligned_p2 of slurm/probe_memory.sh is stg_v2_aligned's flags plus
    ' --stage-features pass2'; the header documents it and has the one-job submit line (pinned to the RTX 8000)."""
    path = os.path.join(REPO, "slurm", "probe_memory.sh")
    names = ["stg_v2_aligned", "stg_v2_aligned_p2"]
    script = ('eval "$(sed -n \'/^variant_flags() {/,/^}/p\' "$1")"; shift\n'
              'for v in "$@"; do if f=$(variant_flags "$v"); then echo "$v=$f"; else echo "$v=UNKNOWN"; fi; done\n')
    res = subprocess.run(["bash", "-c", script, "x", path] + names, capture_output=True, text=True, timeout=60)
    assert res.returncode == 0, res.stderr
    got = dict(ln.split("=", 1) for ln in res.stdout.splitlines())
    assert got["stg_v2_aligned"] != "UNKNOWN"
    assert got["stg_v2_aligned_p2"] == got["stg_v2_aligned"] + " --stage-features pass2"
    assert got["stg_v2_aligned_p2"] == ("--ckpt-encoder --amp --deformation svf_coarse --svf-steps 7 "
                                        "--lambda-smooth-coarse 4 --cascade recursive --passes 2 --recursive-grad full "
                                        "--svf-factor 2 --svf-residual 0 --implicit-stage 1 --stage-context aligned "
                                        "--stage-train stage --stage-features pass2")
    with open(path) as f:
        header = [ln for ln in f.read().splitlines() if ln.startswith("#")]
    assert any(ln.split()[1:2] == ["stg_v2_aligned_p2"] for ln in header)
    submit = ('PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True VARIANTS="stg_v2_aligned stg_v2_aligned_p2" '
              'N_LIST=16,24,32 P_LIST=48 MLPS=fourier EXTRA_ARGS="--enc-widths 20,40,80,120,160" '
              'sbatch --gpus=quadro_rtx_8000:1 --time=01:00:00 --mem=64G slurm/probe_memory.sh')
    assert any(submit in ln for ln in header)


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
