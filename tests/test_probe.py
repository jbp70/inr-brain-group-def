import importlib.util
import json
import os
import subprocess
import sys

import pytest
import torch

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SCRIPT = os.path.join(REPO, "scripts", "probe_memory.py")


def test_probe_tiny(device, tmp_path):
    out = str(tmp_path / "probe.json")
    cmd = [sys.executable, SCRIPT, "--grid", "24,28,24", "--enc-widths", "8,16,16", "--feature-dim", "8",
           "--hidden", "16", "--layers", "2", "--n-list", "2,3", "--patches-list", "2", "--patch-size", "5",
           "--ncc-window", "5", "--mlp", "fourier,siren", "--steps", "3", "--device", device.type, "--out", out]
    if device.type == "cuda":
        cmd += ["--memory-fraction", "0.5"]
    res = subprocess.run(cmd, cwd=str(tmp_path), capture_output=True, text=True, timeout=600)
    assert res.returncode == 0, res.stdout[-3000:] + res.stderr[-3000:]
    with open(out) as f:
        recs = json.load(f)["records"]
    assert [(r["mlp"], r["n"]) for r in recs] == [("fourier", 2), ("fourier", 3), ("siren", 2), ("siren", 3)]
    for r in recs:
        assert r["status"] == "ok", r
        assert r["k_points"] == 2 * 5 ** 3 and r["patches"] == 2
        assert r["step_s"] is not None and r["step_s"] > 0
        assert r["amp"] is False and r["ckpt_encoder"] is False
        assert r["device"] == device.type
        if device.type == "cuda":
            assert r["peak_allocated_mib"] > 0 and r["peak_reserved_mib"] >= r["peak_allocated_mib"]
    assert "alloc_MiB" in res.stdout                      # the table
    assert all(r["deformation"] == "centered_disp" for r in recs)


def test_probe_tiny_svf(device, tmp_path):
    """--deformation svf_coarse (with and without the residual) reaches the child's ModelConfig / LossConfig."""
    for residual in (1, 0):
        out = str(tmp_path / ("probe_svf%d.json" % residual))
        cmd = [sys.executable, SCRIPT, "--grid", "24,28,24", "--enc-widths", "8,16,16", "--feature-dim", "8",
               "--hidden", "16", "--layers", "2", "--n-list", "2,3", "--patches-list", "2", "--patch-size", "5",
               "--ncc-window", "5", "--mlp", "fourier", "--steps", "3", "--device", device.type, "--out", out,
               "--deformation", "svf_coarse", "--svf-factor", "2", "--svf-steps", "7", "--svf-residual",
               str(residual), "--lambda-smooth-coarse", "4"]
        if device.type == "cuda":
            cmd += ["--memory-fraction", "0.5"]
        res = subprocess.run(cmd, cwd=str(tmp_path), capture_output=True, text=True, timeout=600)
        assert res.returncode == 0, res.stdout[-3000:] + res.stderr[-3000:]
        with open(out) as f:
            recs = json.load(f)["records"]
        assert [r["n"] for r in recs] == [2, 3]
        for r in recs:
            assert r["status"] == "ok" and r["nonfinite"] == 0, r
            assert r["deformation"] == "svf_coarse" and r["svf_factor"] == 2 and r["svf_steps"] == 7
            assert r["svf_residual"] is bool(residual) and r["lambda_smooth_coarse"] == 4.0
        assert ("svf2_res" if residual else "svf2_nores") in res.stdout
    # Without the residual there is no point decoder: fewer parameters.
    with open(str(tmp_path / "probe_svf1.json")) as f:
        n_res = json.load(f)["records"][0]["n_parameters"]
    assert recs[0]["n_parameters"] < n_res


# Cascade variants (cascade design 7.1 / slurm/probe_memory.sh), tiny: (flags, expected label).
_SVF = ["--ckpt-encoder", "--amp", "--deformation", "svf_coarse", "--svf-steps", "7", "--lambda-smooth-coarse", "4"]
CASCADE_VARIANTS = {
    "v1_f2_nores": ("--cascade frozen --svf-factor 2 --svf-residual 0", "V1:svf2_nores"),
    "v1s1res_f2_nores": ("--cascade frozen --stage1-residual 1 --svf-factor 2 --svf-residual 0", "V1s1res:svf2_nores"),
    "v1_f2_res": ("--cascade frozen --svf-factor 2 --svf-residual 1", "V1:svf2_res"),
    "v1_f1_nores": ("--cascade frozen --svf-factor 1 --svf-residual 0 --fullres-chunk 4", "V1:svf1_nores"),
    "v1_f1_res": ("--cascade frozen --svf-factor 1 --svf-residual 1 --fullres-chunk 4", "V1:svf1_res"),
    "v2_full": ("--cascade recursive --passes 2 --recursive-grad full --svf-factor 2 --svf-residual 0", "V2x2:full"),
    "v2_detach": ("--cascade recursive --passes 2 --recursive-grad detach --svf-factor 2 --svf-residual 0",
                  "V2x2:detach"),
}
_TINY = ["--grid", "24,28,24", "--enc-widths", "8,16,16", "--feature-dim", "8", "--hidden", "16", "--layers", "2",
         "--n-list", "2,3", "--patches-list", "2", "--patch-size", "5", "--ncc-window", "5", "--mlp", "fourier",
         "--steps", "3"]


def _probe(args, tmp_path, device=None):
    cmd = [sys.executable, SCRIPT] + _TINY + list(args)
    if device is not None:
        cmd += ["--device", device.type] + (["--memory-fraction", "0.5"] if device.type == "cuda" else [])
    return subprocess.run(cmd, cwd=str(tmp_path), capture_output=True, text=True, timeout=900)


@pytest.mark.parametrize("variant", sorted(CASCADE_VARIANTS))
def test_probe_tiny_cascade(device, tmp_path, variant):
    """Every cascade probe variant runs on the device: records with the cascade fields, the frozen
    phase split for V1, the V1: / V1s1res: / V2x2: labels and the frozen_s column."""
    flags, label = CASCADE_VARIANTS[variant]
    out = str(tmp_path / "probe.json")
    res = _probe(_SVF + flags.split() + ["--out", out], tmp_path, device)
    assert res.returncode == 0, res.stdout[-3000:] + res.stderr[-3000:]
    with open(out) as f:
        recs = json.load(f)["records"]
    assert [r["n"] for r in recs] == [2, 3]
    frozen = variant.startswith("v1")
    words = flags.split()
    factor = int(words[words.index("--svf-factor") + 1])
    for r in recs:
        assert r["status"] == "ok" and r["nonfinite"] == 0, r
        assert r["deformation"] == "svf_coarse" and r["svf_factor"] == factor and r["fullres_chunk"] == 4
        assert r["svf_residual"] is ("--svf-residual 1" in flags)
        assert r["cascade"] == ("frozen" if frozen else "recursive") and r["passes"] == 2
        assert r["step_s"] is not None and r["step_s"] > 0
        if frozen:
            assert r["recursive_grad"] is None
            assert r["stage1_residual"] is (variant == "v1s1res_f2_nores")
            assert r["frozen_s"] is not None and r["frozen_s"] > 0
            if device.type == "cuda":
                assert 0 < r["frozen_peak_mib"] <= r["peak_allocated_mib"]
            else:
                assert r["frozen_peak_mib"] is None
        else:
            assert r["recursive_grad"] == variant.split("_")[1] and r["stage1_residual"] is None
            assert "frozen_s" not in r and "frozen_peak_mib" not in r
        if device.type == "cuda":
            assert r["peak_allocated_mib"] > 0 and r["peak_reserved_mib"] >= r["peak_allocated_mib"]
    assert label in res.stdout
    assert ("frozen_s" in res.stdout) is frozen


@pytest.mark.parametrize("bad", [
    ["--cascade", "recursive", "--passes", "5", "--svf-residual", "0"],
    ["--cascade", "recursive", "--passes", "1", "--svf-residual", "0"],
    ["--cascade", "frozen", "--passes", "3"],
    ["--fullres-chunk", "0"],
    ["--cascade", "frozen", "--fullres-chunk", "0"],
    ["--cascade", "recursive", "--svf-residual", "1"],
    ["--cascade", "recursive", "--svf-residual", "0", "--svf-factor", "1"],
    ["--cascade", "frozen", "--svf-steps", "0"],
], ids=lambda b: "_".join(b).replace("-", ""))
def test_probe_bad_cascade_flags_exit_2(tmp_path, bad):
    """Out-of-range cascade flags exit 2 in the parent, before any child (no output written)."""
    out = tmp_path / "probe.json"
    res = _probe(["--deformation", "svf_coarse"] + bad + ["--out", str(out)], tmp_path)
    assert res.returncode == 2, res.stdout[-2000:] + res.stderr[-2000:]
    assert "error:" in res.stderr and not out.exists()
    assert "alloc_MiB" not in res.stdout


# Pair-map fold term (pair-fold design 7): (flags, expected label); tiny lattices.
_PF = "--lambda-pair-fold 1 --pair-fold-pairs 4 --pair-fold-patches 2 --pair-fold-patch-size 5"
PAIR_FOLD_VARIANTS = {
    "svf2_nores": ("--svf-factor 2 --svf-residual 0 " + _PF, "svf2_nores+pf4"),
    "v2_full": (CASCADE_VARIANTS["v2_full"][0] + " " + _PF, "V2x2:full+pf4"),
    "v2_detach": (CASCADE_VARIANTS["v2_detach"][0] + " " + _PF, "V2x2:detach+pf4"),
}


@pytest.mark.parametrize("variant", sorted(PAIR_FOLD_VARIANTS))
def test_probe_tiny_pair_fold(device, tmp_path, variant):
    """The pair-map fold term runs in the probe child for single-pass svf_coarse and V2 full /
    detach: records with the pair fields, pairs used = min(4, n), the +pf4 label."""
    flags, label = PAIR_FOLD_VARIANTS[variant]
    out = str(tmp_path / "probe.json")
    res = _probe(_SVF + flags.split() + ["--out", out], tmp_path, device)
    assert res.returncode == 0, res.stdout[-3000:] + res.stderr[-3000:]
    with open(out) as f:
        recs = json.load(f)["records"]
    assert [r["n"] for r in recs] == [2, 3]
    for r in recs:
        assert r["status"] == "ok" and r["nonfinite"] == 0, r
        assert r["lambda_pair_fold"] == 1.0 and r["pair_fold_pairs"] == 4
        assert r["pair_fold_pairs_used"] == min(4, r["n"])
        assert r["pair_fold_patches"] == 2 and r["pair_fold_patch_size"] == 5 and r["pair_fold_chunk"] == 4
        assert r["svf_residual"] is False
        assert r["cascade"] == ("none" if variant == "svf2_nores" else "recursive")
        assert r["step_s"] is not None and r["step_s"] > 0
        if device.type == "cuda":
            assert r["peak_allocated_mib"] > 0 and r["peak_reserved_mib"] >= r["peak_allocated_mib"]
    assert label in res.stdout


@pytest.mark.parametrize("bad", [
    ["--svf-residual", "0", "--lambda-pair-fold", "-1"],
    ["--svf-residual", "0", "--lambda-pair-fold", "nan"],
    ["--svf-residual", "0", "--lambda-pair-fold", "inf"],
    ["--svf-residual", "0", "--pair-fold-pairs", "0"],
    ["--svf-residual", "0", "--pair-fold-patches", "0"],
    ["--svf-residual", "0", "--pair-fold-chunk", "0"],
    ["--svf-residual", "0", "--pair-fold-patch-size", "2"],
    ["--deformation", "centered_disp", "--lambda-pair-fold", "1"],
    ["--lambda-pair-fold", "1"],                                        # probe default --svf-residual 1
    ["--svf-residual", "0", "--svf-steps", "0", "--lambda-pair-fold", "1"],
    ["--svf-residual", "0", "--svf-factor", "1", "--lambda-pair-fold", "1"],
    ["--svf-residual", "0", "--cascade", "frozen", "--lambda-pair-fold", "1"],
], ids=lambda b: "_".join(b).replace("-", ""))
def test_probe_bad_pair_fold_flags_exit_2(tmp_path, bad):
    """Pair-fold flags the child cannot build exit 2 in the parent, before any child."""
    out = tmp_path / "probe.json"
    res = _probe(["--deformation", "svf_coarse"] + bad + ["--out", str(out)], tmp_path)
    assert res.returncode == 2, res.stdout[-2000:] + res.stderr[-2000:]
    assert "error:" in res.stderr and not out.exists()
    assert "alloc_MiB" not in res.stdout


# Implicit group stage (implicit-group-stage design 7.2 / slurm/probe_memory.sh): (flags, label, context,
# train mode, margin, recursive).
_X2 = "--svf-factor 2 --svf-residual 0"
_STG = " --implicit-stage 1 --stage-context %s --stage-train %s"
STAGE_VARIANTS = {
    "stg_x2_aligned": (_X2 + _STG % ("aligned", "stage"), "svf2_nores+stg:aligned", "aligned", "stage", 3, False),
    "stg_x2_same_voxel": (_X2 + _STG % ("same_voxel", "stage"), "svf2_nores+stg:same_voxel", "same_voxel", "stage",
                          3, False),
    "stg_x2_none": (_X2 + _STG % ("none", "stage"), "svf2_nores+stg:none", "none", "stage", 3, False),
    "stg_x2_aligned_m4": (_X2 + _STG % ("aligned", "stage") + " --stage-margin 4", "svf2_nores+stg:aligned:m4",
                          "aligned", "stage", 4, False),
    "stg_x2_aligned_all": (_X2 + _STG % ("aligned", "all"), "svf2_nores+stg:aligned:all", "aligned", "all", 3,
                           False),
    "stg_v2_aligned": (CASCADE_VARIANTS["v2_full"][0] + _STG % ("aligned", "stage"), "V2x2:full+stg:aligned",
                       "aligned", "stage", 3, True),
    "stg_v2_aligned_all": (CASCADE_VARIANTS["v2_full"][0] + _STG % ("aligned", "all"), "V2x2:full+stg:aligned:all",
                           "aligned", "all", 3, True),
}


@pytest.mark.parametrize("variant", sorted(STAGE_VARIANTS))
def test_probe_tiny_stage(device, tmp_path, variant):
    """Every implicit-stage probe variant runs on the device: one record per configuration with
    the stage fields and the +stg label (in the records and the table)."""
    flags, label, context, mode, margin, recursive = STAGE_VARIANTS[variant]
    out = str(tmp_path / "probe.json")
    res = _probe(_SVF + flags.split() + ["--out", out], tmp_path, device)
    assert res.returncode == 0, res.stdout[-3000:] + res.stderr[-3000:]
    with open(out) as f:
        recs = json.load(f)["records"]
    assert [r["n"] for r in recs] == [2, 3]
    for r in recs:
        assert r["status"] == "ok" and r["nonfinite"] == 0, r
        assert r["implicit_stage"] is True and r["stage_context"] == context and r["stage_train"] == mode
        assert r["stage_margin"] == margin and r["stage_chunk"] == 1
        assert r["deformation"] == "svf_coarse" and r["svf_residual"] is False and r["svf_factor"] == 2
        assert r["cascade"] == ("recursive" if recursive else "none")
        assert r["step_s"] is not None and r["step_s"] > 0
        if device.type == "cuda":
            assert r["peak_allocated_mib"] > 0 and r["peak_reserved_mib"] >= r["peak_allocated_mib"]
    pm = _probe_module()
    assert all(pm._deform_label(r) == label for r in recs)
    assert label in res.stdout


def test_probe_stage_records_off_without_stage(tmp_path):
    """Without --implicit-stage the record's stage fields are off / None and the label has no +stg."""
    out = str(tmp_path / "probe.json")
    res = _probe(_SVF + _X2.split() + ["--n-list", "2", "--steps", "1", "--device", "cpu", "--out", out], tmp_path)
    assert res.returncode == 0, res.stdout[-3000:] + res.stderr[-3000:]
    with open(out) as f:
        (r,) = json.load(f)["records"]
    assert r["implicit_stage"] is False
    assert all(r[k] is None for k in ("stage_context", "stage_margin", "stage_train", "stage_chunk"))
    assert "+stg" not in res.stdout


@pytest.mark.parametrize("bad", [
    ["--implicit-stage", "1"],                                                      # probe default --svf-residual 1
    ["--deformation", "centered_disp", "--implicit-stage", "1", "--svf-residual", "0"],
    ["--implicit-stage", "1", "--svf-residual", "0", "--svf-factor", "1"],
    ["--implicit-stage", "1", "--svf-residual", "0", "--svf-steps", "0"],
    ["--implicit-stage", "1", "--svf-residual", "0", "--cascade", "frozen"],
    ["--implicit-stage", "1", "--svf-residual", "0", "--lambda-pair-fold", "1"],
    ["--implicit-stage", "1", "--svf-residual", "0", "--stage-margin", "0"],
    ["--implicit-stage", "1", "--svf-residual", "0", "--stage-margin", "9"],
    ["--implicit-stage", "1", "--svf-residual", "0", "--stage-chunk", "0"],
    ["--implicit-stage", "1", "--svf-residual", "0", "--stage-context", "group"],
    ["--implicit-stage", "1", "--svf-residual", "0", "--stage-train", "joint"],
    ["--implicit-stage", "1", "--svf-residual", "0", "--cascade", "recursive", "--recursive-grad", "detach",
     "--stage-train", "all"],
], ids=lambda b: "_".join(b).replace("-", ""))
def test_probe_bad_stage_flags_exit_2(tmp_path, bad):
    """Implicit-stage flags the child cannot build exit 2 in the parent, before any child."""
    out = tmp_path / "probe.json"
    args = bad if bad[:2] == ["--deformation", "centered_disp"] else ["--deformation", "svf_coarse"] + bad
    res = _probe(args + ["--out", str(out)], tmp_path)
    assert res.returncode == 2, res.stdout[-2000:] + res.stderr[-2000:]
    assert "error:" in res.stderr and not out.exists()
    assert "alloc_MiB" not in res.stdout


# Inverse stage fold term (stage-inverse-fold design 3.6 / slurm/probe_memory.sh): (flags, label, recursive).
STAGE_INV_VARIANTS = {
    "stg_x2_aligned_inv": (STAGE_VARIANTS["stg_x2_aligned"][0] + " --lambda-stage-inv-fold 1",
                           "svf2_nores+stg:aligned:inv", False),
    "stg_v2_aligned_inv": (STAGE_VARIANTS["stg_v2_aligned"][0] + " --lambda-stage-inv-fold 1",
                           "V2x2:full+stg:aligned:inv", True),
}


@pytest.mark.parametrize("variant", sorted(STAGE_INV_VARIANTS))
def test_probe_tiny_stage_inverse(device, tmp_path, variant):
    """T-I12: both inverse-term probe variants run on the device (AMP on cuda): status ok, the weight in the record,
    the ':inv' label in the records and the table."""
    flags, label, recursive = STAGE_INV_VARIANTS[variant]
    out = str(tmp_path / "probe.json")
    res = _probe(_SVF + flags.split() + ["--out", out], tmp_path, device)
    assert res.returncode == 0, res.stdout[-3000:] + res.stderr[-3000:]
    with open(out) as f:
        recs = json.load(f)["records"]
    assert [r["n"] for r in recs] == [2, 3]
    for r in recs:
        assert r["status"] == "ok" and r["nonfinite"] == 0, r
        assert r["lambda_stage_inv_fold"] == 1.0 and r["implicit_stage"] is True and r["stage_context"] == "aligned"
        assert r["stage_train"] == "stage" and r["cascade"] == ("recursive" if recursive else "none")
        assert r["step_s"] is not None and r["step_s"] > 0
        if device.type == "cuda":
            assert r["peak_allocated_mib"] > 0 and r["peak_reserved_mib"] >= r["peak_allocated_mib"]
    pm = _probe_module()
    assert all(pm._deform_label(r) == label for r in recs)
    assert label in res.stdout


def test_probe_stage_inverse_off(tmp_path):
    """T-I12: without the term the record has lambda_stage_inv_fold 0.0 and the label no ':inv'."""
    out = str(tmp_path / "probe.json")
    flags = STAGE_VARIANTS["stg_x2_aligned"][0].split()
    res = _probe(_SVF + flags + ["--n-list", "2", "--steps", "1", "--device", "cpu", "--out", out], tmp_path)
    assert res.returncode == 0, res.stdout[-3000:] + res.stderr[-3000:]
    with open(out) as f:
        (r,) = json.load(f)["records"]
    assert r["status"] == "ok" and r["lambda_stage_inv_fold"] == 0.0
    assert _probe_module()._deform_label(r) == "svf2_nores+stg:aligned" and ":inv" not in res.stdout


@pytest.mark.parametrize("bad", [
    ["--svf-residual", "0", "--lambda-stage-inv-fold", "1"],                       # no --implicit-stage 1
    ["--implicit-stage", "1", "--svf-residual", "0", "--lambda-stage-inv-fold", "-1"],
    ["--implicit-stage", "1", "--svf-residual", "0", "--lambda-stage-inv-fold", "nan"],
    ["--implicit-stage", "1", "--svf-residual", "0", "--lambda-stage-inv-fold", "inf"],
], ids=lambda b: "_".join(b).replace("-", ""))
def test_probe_bad_stage_inverse_flags_exit_2(tmp_path, bad):
    """T-I12: inverse-term flags the child cannot build exit 2 in the parent, before any child."""
    out = tmp_path / "probe.json"
    res = _probe(["--deformation", "svf_coarse"] + bad + ["--out", str(out)], tmp_path)
    assert res.returncode == 2, res.stdout[-2000:] + res.stderr[-2000:]
    assert "error:" in res.stderr and "--lambda-stage-inv-fold" in res.stderr and not out.exists()
    assert "alloc_MiB" not in res.stdout


def test_probe_stage_inverse_labels():
    """T-I12: ':inv' closes the '+stg:' suffix only with the term on; older records read as weight 0."""
    pm = _probe_module()
    stg = {"mlp": "fourier", "n": 32, "patches": 48, "k_points": 48 * 11 ** 3, "deformation": "svf_coarse",
           "svf_factor": 2, "svf_residual": False, "implicit_stage": True, "stage_context": "aligned",
           "stage_train": "stage", "stage_margin": 3}
    assert pm._deform_label(stg) == "svf2_nores+stg:aligned"
    assert pm._deform_label(dict(stg, lambda_stage_inv_fold=0.0)) == "svf2_nores+stg:aligned"
    assert pm._deform_label(dict(stg, lambda_stage_inv_fold=1.0)) == "svf2_nores+stg:aligned:inv"
    assert pm._deform_label(dict(stg, lambda_stage_inv_fold=1.0, stage_train="all", stage_margin=4)) == \
        "svf2_nores+stg:aligned:all:m4:inv"
    assert pm._deform_label(dict(stg, lambda_stage_inv_fold=1.0, cascade="recursive", passes=2,
                                 recursive_grad="full")) == "V2x2:full+stg:aligned:inv"
    assert pm._deform_label(dict(stg, implicit_stage=False, lambda_stage_inv_fold=1.0)) == "svf2_nores"


# Composed stage fold term (stage-composed-fold design 6 / slurm/probe_memory.sh): (flags, label, recursive, map). The
# tiny probe's 5^3 patches give a usable 5^3 block at margin 3 / guard 3, so the target lattices are 3^3 here.
_CF = " --lambda-stage-composed-fold 1 --stage-composed-fold-pairs 16 --stage-composed-fold-patch-size 3"
STAGE_CF_VARIANTS = {
    "stg_x2_aligned_cf16": (STAGE_VARIANTS["stg_x2_aligned"][0] + _CF, "svf2_nores+stg:aligned:cf16", False, "pair"),
    "stg_v2_aligned_cf16": (STAGE_VARIANTS["stg_v2_aligned"][0] + _CF, "V2x2:full+stg:aligned:cf16", True, "pair"),
    "stg_v2_aligned_cfi16": (STAGE_VARIANTS["stg_v2_aligned"][0] + _CF + " --stage-composed-fold-map inverse",
                             "V2x2:full+stg:aligned:cfi16", True, "inverse"),
}


@pytest.mark.parametrize("variant", sorted(STAGE_CF_VARIANTS))
def test_probe_tiny_stage_composed(device, tmp_path, variant):
    """T-C12: the composed-term probe variants run on the device (AMP on cuda): status ok, the term's record fields
    (pairs used = min(16, n)) and the ':cf16' / ':cfi16' labels in the records and the table."""
    flags, label, recursive, map_name = STAGE_CF_VARIANTS[variant]
    out = str(tmp_path / "probe.json")
    res = _probe(_SVF + flags.split() + ["--out", out], tmp_path, device)
    assert res.returncode == 0, res.stdout[-3000:] + res.stderr[-3000:]
    with open(out) as f:
        recs = json.load(f)["records"]
    assert [r["n"] for r in recs] == [2, 3]
    for r in recs:
        assert r["status"] == "ok" and r["nonfinite"] == 0, r
        assert r["lambda_stage_composed_fold"] == 1.0 and r["stage_composed_fold_map"] == map_name
        assert r["stage_composed_fold_pairs"] == 16 and r["stage_composed_fold_pairs_used"] == r["n"]
        assert r["stage_composed_fold_patch_size"] == 3 and r["stage_composed_fold_guard"] == 3
        assert r["stage_composed_fold_chunk"] == 4 and r["lambda_stage_inv_fold"] == 0.0
        assert r["implicit_stage"] is True and r["stage_train"] == "stage"
        assert r["cascade"] == ("recursive" if recursive else "none")
        assert r["step_s"] is not None and r["step_s"] > 0
        if device.type == "cuda":
            assert r["peak_allocated_mib"] > 0 and r["peak_reserved_mib"] >= r["peak_allocated_mib"]
    pm = _probe_module()
    assert all(pm._deform_label(r) == label for r in recs)
    assert label in res.stdout


def test_probe_stage_composed_off(tmp_path):
    """T-C12: without the term the record reads weight 0 (the settings at their defaults, no pairs used) and the label
    has no ':cf'."""
    out = str(tmp_path / "probe.json")
    flags = STAGE_VARIANTS["stg_x2_aligned"][0].split()
    res = _probe(_SVF + flags + ["--n-list", "2", "--steps", "1", "--device", "cpu", "--out", out], tmp_path)
    assert res.returncode == 0, res.stdout[-3000:] + res.stderr[-3000:]
    with open(out) as f:
        (r,) = json.load(f)["records"]
    assert r["status"] == "ok" and r["lambda_stage_composed_fold"] == 0.0 and "stage_composed_fold_pairs_used" not in r
    assert (r["stage_composed_fold_map"], r["stage_composed_fold_pairs"], r["stage_composed_fold_patch_size"],
            r["stage_composed_fold_guard"], r["stage_composed_fold_chunk"]) == ("pair", 16, 5, 3, 4)
    assert _probe_module()._deform_label(r) == "svf2_nores+stg:aligned" and ":cf" not in res.stdout


@pytest.mark.parametrize("bad", [
    ["--implicit-stage", "1", "--svf-residual", "0", "--lambda-stage-composed-fold", "-1"],
    ["--implicit-stage", "1", "--svf-residual", "0", "--lambda-stage-composed-fold", "nan"],
    ["--implicit-stage", "1", "--svf-residual", "0", "--lambda-stage-composed-fold", "inf"],
    ["--svf-residual", "0", "--lambda-stage-composed-fold", "1", "--stage-composed-fold-patch-size", "3"],
    ["--implicit-stage", "1", "--svf-residual", "0", "--stage-train", "all", "--lambda-stage-composed-fold", "1",
     "--stage-composed-fold-patch-size", "3"],
    ["--implicit-stage", "1", "--svf-residual", "0", "--stage-composed-fold-pairs", "0"],
    ["--implicit-stage", "1", "--svf-residual", "0", "--stage-composed-fold-patch-size", "2"],
    ["--implicit-stage", "1", "--svf-residual", "0", "--stage-composed-fold-guard", "1"],
    ["--implicit-stage", "1", "--svf-residual", "0", "--stage-composed-fold-chunk", "0"],
    ["--implicit-stage", "1", "--svf-residual", "0", "--lambda-stage-composed-fold", "1",
     "--stage-composed-fold-patch-size", "3", "--stage-composed-fold-guard", "4"],
    ["--implicit-stage", "1", "--svf-residual", "0", "--lambda-stage-composed-fold", "1"],   # k_s 5 in a 5^3 block
    ["--implicit-stage", "1", "--svf-residual", "0", "--stage-composed-fold-map", "both"],
], ids=lambda b: "_".join(b).replace("-", ""))
def test_probe_bad_stage_composed_flags_exit_2(tmp_path, bad):
    """T-C12: composed-term flags the child cannot build exit 2 in the parent, before any child."""
    out = tmp_path / "probe.json"
    res = _probe(["--deformation", "svf_coarse"] + bad + ["--out", str(out)], tmp_path)
    assert res.returncode == 2, res.stdout[-2000:] + res.stderr[-2000:]
    assert "error:" in res.stderr and "stage-composed-fold" in res.stderr and not out.exists()
    assert "alloc_MiB" not in res.stdout


def test_probe_stage_composed_labels():
    """T-C12: ':cf<M>' / ':cfi<M>' (M = the requested pairs) close the '+stg:' suffix only with the term on; older
    records read as weight 0."""
    pm = _probe_module()
    stg = {"mlp": "fourier", "n": 8, "patches": 48, "k_points": 48 * 11 ** 3, "deformation": "svf_coarse",
           "svf_factor": 2, "svf_residual": False, "implicit_stage": True, "stage_context": "aligned",
           "stage_train": "stage", "stage_margin": 3}
    on = dict(stg, lambda_stage_composed_fold=1.0, stage_composed_fold_map="pair", stage_composed_fold_pairs=16,
              stage_composed_fold_pairs_used=8)
    assert pm._deform_label(stg) == "svf2_nores+stg:aligned"
    assert pm._deform_label(dict(on, lambda_stage_composed_fold=0.0)) == "svf2_nores+stg:aligned"
    assert pm._deform_label(on) == "svf2_nores+stg:aligned:cf16"
    assert pm._deform_label(dict(on, stage_composed_fold_map="inverse")) == "svf2_nores+stg:aligned:cfi16"
    assert pm._deform_label(dict(on, lambda_stage_inv_fold=1.0, stage_train="all", stage_margin=4,
                                 stage_composed_fold_pairs=32)) == "svf2_nores+stg:aligned:all:m4:inv:cf32"
    assert pm._deform_label(dict(on, cascade="recursive", passes=2, recursive_grad="full")) == \
        "V2x2:full+stg:aligned:cf16"
    assert pm._deform_label(dict(on, implicit_stage=False)) == "svf2_nores"


def _probe_module():
    spec = importlib.util.spec_from_file_location("probe_memory_mod", SCRIPT)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_probe_constants_and_tables():
    """The parent's copies of the cascade constants match inrgroup.cascade; older records (no
    cascade keys) keep their labels and a table without frozen_s records keeps today's columns."""
    from inrgroup import cascade as CC
    pm = _probe_module()
    assert pm.CASCADE_MODES == CC.MODES and pm.MAX_PASSES == CC.MAX_PASSES
    from inrgroup import stage as STG
    assert (pm.STAGE_CONTEXTS, pm.STAGE_TRAIN_MODES, pm.DEFAULT_MARGIN, pm.MAX_MARGIN) == (
        STG.STAGE_CONTEXTS, STG.STAGE_TRAIN_MODES, STG.DEFAULT_MARGIN, STG.MAX_MARGIN)
    old = {"mlp": "fourier", "n": 32, "patches": 48, "k_points": 48 * 11 ** 3, "amp": True, "ckpt_encoder": True,
           "ckpt_decoder": None, "deformation": "svf_coarse", "svf_factor": 2, "svf_residual": False,
           "peak_allocated_mib": 28369.0, "peak_reserved_mib": 30000.0, "step_s": 1.8, "status": "ok"}
    assert pm._deform_label(old) == "svf2_nores"
    assert pm._deform_label(dict(old, deformation=None)) == "centered_disp"
    assert pm._deform_label(dict(old, lambda_pair_fold=0.0, pair_fold_pairs=16)) == "svf2_nores"
    assert pm._deform_label(dict(old, lambda_pair_fold=1.0, pair_fold_pairs=32, pair_fold_pairs_used=16)) == \
        "svf2_nores+pf32"
    assert pm._deform_label(dict(old, cascade="recursive", passes=2, recursive_grad="full", lambda_pair_fold=1.0,
                                 pair_fold_pairs=8)) == "V2x2:full+pf8"
    assert pm._deform_label(dict(old, implicit_stage=False, stage_context="none")) == "svf2_nores"
    stg = dict(old, implicit_stage=True, stage_context="same_voxel", stage_train="stage", stage_margin=3)
    assert pm._deform_label(stg) == "svf2_nores+stg:same_voxel"
    assert pm._deform_label(dict(stg, stage_train="all", stage_margin=2)) == "svf2_nores+stg:same_voxel:all:m2"
    assert pm._deform_label(dict(stg, cascade="recursive", passes=2, recursive_grad="full", stage_context="aligned",
                                 stage_train="all")) == "V2x2:full+stg:aligned:all"
    plain = pm.table([old])
    assert "frozen_s" not in plain and plain.splitlines()[0].startswith("deformation   mlp")
    v1 = dict(old, cascade="frozen", stage1_residual=True, passes=2, frozen_s=1.25, frozen_peak_mib=9000.0)
    v2 = dict(old, cascade="recursive", passes=3, recursive_grad="detach")
    assert pm._deform_label(v1) == "V1s1res:svf2_nores" and pm._deform_label(v2) == "V2x3:detach"
    lines = pm.table([old, v1, v2]).splitlines()
    assert lines[0].rstrip().endswith("frozen_s") and "1.250" in lines[3] and lines[4].split()[-2] == "-"


# Pass-2 stage features (stage-pass2-features design 6 / slurm/probe_memory.sh: stg_v2_aligned_p2).
STAGE_P2 = STAGE_VARIANTS["stg_v2_aligned"][0] + " --stage-features pass2"


def test_probe_tiny_stage_pass2(device, tmp_path):
    """AC 12: the pass-2 variant runs on the device (AMP on cuda): status ok, stage_features pass2 in the records and
    the ':p2' label in the records and the table."""
    out = str(tmp_path / "probe.json")
    res = _probe(_SVF + STAGE_P2.split() + ["--out", out], tmp_path, device)
    assert res.returncode == 0, res.stdout[-3000:] + res.stderr[-3000:]
    with open(out) as f:
        recs = json.load(f)["records"]
    assert [r["n"] for r in recs] == [2, 3]
    for r in recs:
        assert r["status"] == "ok" and r["nonfinite"] == 0, r
        assert r["stage_features"] == "pass2" and r["implicit_stage"] is True and r["stage_context"] == "aligned"
        assert r["stage_train"] == "stage" and r["cascade"] == "recursive" and r["passes"] == 2
        assert r["step_s"] is not None and r["step_s"] > 0
        if device.type == "cuda":
            assert r["peak_allocated_mib"] > 0 and r["peak_reserved_mib"] >= r["peak_allocated_mib"]
    pm = _probe_module()
    assert all(pm._deform_label(r) == "V2x2:full+stg:aligned:p2" for r in recs)
    assert "V2x2:full+stg:aligned:p2" in res.stdout


def test_probe_stage_features_records(tmp_path):
    """AC 12: with the stage and without the flag the record has stage_features pass1 (no ':p2'); without the stage it
    is None; the child's model has the same parameter count for both values."""
    flags = STAGE_VARIANTS["stg_v2_aligned"][0].split()
    counts = {}
    for name, extra in (("pass1", []), ("pass2", ["--stage-features", "pass2"])):
        out = str(tmp_path / ("probe_%s.json" % name))
        res = _probe(_SVF + flags + extra + ["--n-list", "2", "--steps", "1", "--device", "cpu", "--out", out], tmp_path)
        assert res.returncode == 0, res.stdout[-3000:] + res.stderr[-3000:]
        with open(out) as f:
            (r,) = json.load(f)["records"]
        assert r["status"] == "ok" and r["stage_features"] == name
        assert (":p2" in res.stdout) == (name == "pass2")
        counts[name] = r["n_parameters"]
    assert counts["pass1"] == counts["pass2"]
    out = str(tmp_path / "probe_nostage.json")
    res = _probe(_SVF + CASCADE_VARIANTS["v2_full"][0].split() + ["--n-list", "2", "--steps", "1", "--device", "cpu",
                                                                  "--out", out], tmp_path)
    assert res.returncode == 0, res.stdout[-3000:] + res.stderr[-3000:]
    with open(out) as f:
        (r,) = json.load(f)["records"]
    assert r["implicit_stage"] is False and r["stage_features"] is None and "+stg" not in res.stdout


@pytest.mark.parametrize("bad", [
    ["--svf-residual", "0", "--cascade", "recursive", "--stage-features", "pass2"],          # no --implicit-stage 1
    ["--implicit-stage", "1", "--svf-residual", "0", "--stage-features", "pass2"],           # --cascade none
    ["--implicit-stage", "1", "--svf-residual", "0", "--cascade", "frozen", "--stage-features", "pass2"],
    ["--implicit-stage", "1", "--svf-residual", "0", "--cascade", "recursive", "--stage-features", "pass3"],
    ["--implicit-stage", "1", "--svf-residual", "0", "--cascade", "recursive", "--recursive-grad", "detach",
     "--stage-train", "all", "--stage-features", "pass2"],
], ids=lambda b: "_".join(b).replace("-", ""))
def test_probe_bad_stage_features_flags_exit_2(tmp_path, bad):
    """AC 12: --stage-features combinations the child cannot build exit 2 in the parent, before any child."""
    out = tmp_path / "probe.json"
    res = _probe(["--deformation", "svf_coarse"] + bad + ["--out", str(out)], tmp_path)
    assert res.returncode == 2, res.stdout[-2000:] + res.stderr[-2000:]
    assert "error:" in res.stderr and not out.exists()
    assert "alloc_MiB" not in res.stdout
    if "pass3" not in bad and "detach" not in bad:
        assert "--stage-features pass2 needs" in res.stderr or "--cascade frozen" in res.stderr, res.stderr[-2000:]


def test_probe_stage_features_labels():
    """AC 12: ':p2' follows the context (before ':all', ':m<E>', ':inv', ':cf<M>') only for pass-2 records; records
    without the key read as pass1; the parent's copy of the constants matches inrgroup.stage."""
    from inrgroup import stage as STG
    pm = _probe_module()
    assert pm.STAGE_FEATURES == STG.STAGE_FEATURES
    stg = {"mlp": "fourier", "n": 32, "patches": 48, "k_points": 48 * 11 ** 3, "deformation": "svf_coarse",
           "svf_factor": 2, "svf_residual": False, "implicit_stage": True, "stage_context": "aligned",
           "stage_train": "stage", "stage_margin": 3, "cascade": "recursive", "passes": 2, "recursive_grad": "full"}
    assert pm._deform_label(stg) == "V2x2:full+stg:aligned"
    assert pm._deform_label(dict(stg, stage_features="pass1")) == "V2x2:full+stg:aligned"
    assert pm._deform_label(dict(stg, stage_features=None)) == "V2x2:full+stg:aligned"
    p2 = dict(stg, stage_features="pass2")
    assert pm._deform_label(p2) == "V2x2:full+stg:aligned:p2"
    assert pm._deform_label(dict(p2, stage_context="none", stage_train="all", stage_margin=4, lambda_stage_inv_fold=1.0,
                                 lambda_stage_composed_fold=1.0, stage_composed_fold_map="pair",
                                 stage_composed_fold_pairs=16)) == "V2x2:full+stg:none:p2:all:m4:inv:cf16"
    assert pm._deform_label(dict(p2, implicit_stage=False)) == "V2x2:full"
