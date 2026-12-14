import json
import os
import subprocess
import sys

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
