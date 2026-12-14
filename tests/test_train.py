import json
import os
import subprocess
import sys

import pytest
import torch

from inrgroup import compat
from inrgroup.synthetic import write_npy_export

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SHAPE = (24, 28, 24)
BASE = ["--grid", "24,28,24", "--enc-widths", "8,16,16", "--feature-dim", "8", "--hidden", "16", "--layers", "2",
        "--group-size", "3", "--patches", "4", "--patch-size", "5", "--ncc-window", "5", "--workers", "0",
        "--log-every", "1", "--warmup", "2", "--lr", "1e-3", "--val-n", "3", "--val-groups", "1",
        "--device", "cpu", "--seed", "0"]


@pytest.fixture(scope="module")
def export(tmp_path_factory):
    root = str(tmp_path_factory.mktemp("export"))
    write_npy_export(root, n_train=7, n_val=3, shape=SHAPE, seed=3)
    return root


def _train(export, run_dir, *extra):
    cmd = [sys.executable, "-m", "inrgroup.train", "--export-root", export, "--run-dir", str(run_dir)] + BASE + list(extra)
    return subprocess.run(cmd, cwd=REPO, capture_output=True, text=True, timeout=600)


def _records(run_dir, kind):
    with open(os.path.join(str(run_dir), "metrics.jsonl")) as f:
        recs = [json.loads(l) for l in f if l.strip()]
    return [r for r in recs if r["type"] == kind]


def _ok(res):
    assert res.returncode == 0, res.stdout[-3000:] + res.stderr[-3000:]


def test_train_cli_resume_and_mismatch(export, tmp_path):
    run = tmp_path / "run"
    _ok(_train(export, run, "--steps", "6", "--val-every", "3", "--ckpt-every", "3"))
    tr = _records(run, "train")
    assert [r["step"] for r in tr] == [1, 2, 3, 4, 5, 6]
    for key in ("total", "loss_dice_tmpl", "loss_dice_pair", "loss_ncc_tmpl", "loss_ncc_pair", "loss_smooth",
                "loss_fold", "lr", "step_s", "data_wait_s", "gpu_peak_allocated_mib", "gpu_peak_reserved_mib",
                "nonfinite", "k_points"):
        assert key in tr[0], key
    assert tr[0]["k_points"] == 4 * 5 ** 3 and all(r["nonfinite"] == 0 for r in tr)
    val = _records(run, "val")
    assert [r["step"] for r in val] == [3, 6]
    for m in ("pair_dice", "tmpl_dice_loo", "fold_pct", "lncc_tmpl", "centrality_mm"):
        assert "val/" + m in val[0] and "val/%s_identity" % m in val[0]
    assert val[0]["val/centrality_mm"] < 1e-4
    with open(os.path.join(str(run), "config.json")) as f:
        cfg = json.load(f)
    for key in ("args", "model_config", "loss_config", "git_sha", "torch"):
        assert key in cfg
    assert cfg["model_config"]["grid_shape"] == list(SHAPE) and cfg["model_config"]["hidden"] == 16
    ck = compat.torch_load(os.path.join(str(run), "ckpt", "last.pt"))
    assert ck["step"] == 6
    assert os.path.isfile(os.path.join(str(run), "ckpt", "best.pt"))

    # Same command with more steps: resumes at step 6, metrics continue.
    res = _train(export, run, "--steps", "10", "--val-every", "3", "--ckpt-every", "3")
    _ok(res)
    assert "resumed" in res.stderr + res.stdout
    assert [r["step"] for r in _records(run, "train")] == list(range(1, 11))
    assert [r["step"] for r in _records(run, "val")] == [3, 6, 9, 10]
    ck = compat.torch_load(os.path.join(str(run), "ckpt", "last.pt"))
    assert ck["step"] == 10
    steps = {int(s["step"]) for s in ck["optimizer"]["state"].values()}
    assert steps == {10}                                  # optimizer state restored and continued
    with open(os.path.join(str(run), "config.json")) as f:
        assert json.load(f)["resumed_at_step"] == 6

    # A different ModelConfig on resume of this run dir exits 2 and leaves the run untouched.
    res = _train(export, run, "--steps", "12", "--hidden", "24")
    assert res.returncode == 2, res.stderr[-2000:]
    assert "ModelConfig" in res.stderr
    assert compat.torch_load(os.path.join(str(run), "ckpt", "last.pt"))["step"] == 10


def test_train_cli_fold_form_and_new_keys(export, tmp_path):
    """--fold-form barrier trains; bogus forms exit 2; new train / val keys are logged; a checkpoint
    whose loss_config predates fold_form / fold_delta resumes without the LossConfig warning."""
    res = _train(export, tmp_path / "bad", "--steps", "2", "--fold-form", "bogus")
    assert res.returncode == 2 and "fold_form" in res.stderr
    res = _train(export, tmp_path / "bad2", "--steps", "2", "--fold-form", "barrier", "--fold-delta", "0.05")
    assert res.returncode == 2 and "fold_delta" in res.stderr

    run = tmp_path / "barrier"
    _ok(_train(export, run, "--steps", "2", "--val-every", "2", "--fold-form", "barrier", "--fold-tau", "0.3"))
    tr = _records(run, "train")
    assert all("neardet_frac" in r and "loss_fold" in r for r in tr)
    val = _records(run, "val")
    for m in ("lncc_tmpl_incl", "lncc_tmpl_sib", "neardet_pct", "neardet02_pct"):
        assert "val/" + m in val[0] and "val/%s_identity" % m in val[0]
    assert compat.torch_load(os.path.join(str(run), "ckpt", "last.pt"))["loss_config"]["fold_form"] == "barrier"

    run = tmp_path / "old"
    _ok(_train(export, run, "--steps", "2", "--val-every", "0"))
    path = os.path.join(str(run), "ckpt", "last.pt")
    ck = compat.torch_load(path)
    del ck["loss_config"]["fold_form"], ck["loss_config"]["fold_delta"]
    torch.save(ck, path)
    res = _train(export, run, "--steps", "3", "--val-every", "0")
    _ok(res)
    assert "resumed" in res.stderr + res.stdout and "LossConfig differs" not in res.stderr + res.stdout


SVF = ["--deformation", "svf_coarse", "--svf-factor", "2", "--svf-steps", "7"]


def test_train_cli_svf_coarse(export, tmp_path):
    """svf_coarse with the residual: trains, validates and resumes; the parts-aware keys are logged."""
    run = tmp_path / "svf"
    args = SVF + ["--lambda-smooth-coarse", "1", "--val-every", "2", "--ckpt-every", "2"]
    res = _train(export, run, "--steps", "2", *args)
    _ok(res)
    assert "svf_coarse: velocity grid (12, 14, 12) at factor 2" in res.stderr
    res = _train(export, run, "--steps", "4", *args)
    _ok(res)
    assert "resumed" in res.stderr + res.stdout
    tr = _records(run, "train")
    assert [r["step"] for r in tr] == [1, 2, 3, 4]
    for r in tr:
        for key in ("loss_smooth_coarse", "smooth_coarse_fg", "fold_frac", "fold_frac_reg", "neardet_frac",
                    "neardet_frac_full", "loss_smooth", "loss_fold"):
            assert key in r, key
        assert r["nonfinite"] == 0
    val = _records(run, "val")
    assert [r["step"] for r in val] == [2, 4]
    for m in ("lncc_tmpl_incl", "lncc_tmpl_sib", "neardet_pct", "neardet02_pct", "pair_dice", "fold_pct"):
        assert "val/" + m in val[0] and "val/%s_identity" % m in val[0], m
    ck = compat.torch_load(os.path.join(str(run), "ckpt", "last.pt"))
    assert ck["step"] == 4 and ck["model_config"]["deformation"] == "svf_coarse"
    assert ck["model_config"]["svf_residual"] is True and ck["loss_config"]["lambda_smooth_coarse"] == 1.0
    assert any(k.startswith("encoder.vel_head.") for k in ck["model"])


def test_train_cli_svf_coarse_without_residual(export, tmp_path):
    run = tmp_path / "nores"
    res = _train(export, run, "--steps", "2", "--val-every", "2", *SVF, "--svf-residual", "0",
                 "--lambda-smooth", "0", "--lambda-fold", "0", "--lambda-smooth-coarse", "1")
    _ok(res)
    assert "feature_scales (2, 4, 8) unused" in res.stderr and "ignored without a residual" not in res.stderr
    tr = _records(run, "train")
    for r in tr:
        for key in ("loss_smooth", "loss_fold", "neardet_frac", "fold_frac_reg"):
            assert key not in r, key
        for key in ("loss_smooth_coarse", "smooth_coarse_fg", "fold_frac", "neardet_frac_full"):
            assert key in r, key
    assert "val/fold_pct" in _records(run, "val")[0]
    ck = compat.torch_load(os.path.join(str(run), "ckpt", "last.pt"))
    assert ck["model_config"]["svf_residual"] is False
    assert not any(k.startswith(("deformation.decoder.", "encoder.heads.")) for k in ck["model"])
    # The lattice weights are ignored without a residual: one warning.
    res = _train(export, tmp_path / "nores_warn", "--steps", "1", "--val-every", "0", *SVF, "--svf-residual", "0")
    _ok(res)
    assert res.stderr.count("ignored without a residual") == 1


def test_train_cli_svf_config_errors_and_old_checkpoint(export, tmp_path):
    """--lambda-smooth-coarse needs a coarse field (exit 2); --svf-residual takes 0 / 1; a centered_disp
    last.pt whose model_config predates the svf keys resumes."""
    res = _train(export, tmp_path / "bad", "--steps", "1", "--lambda-smooth-coarse", "1")
    assert res.returncode == 2 and "lambda-smooth-coarse" in res.stderr
    assert not os.path.exists(os.path.join(str(tmp_path / "bad"), "ckpt"))
    res = _train(export, tmp_path / "bad2", "--steps", "1", *SVF, "--svf-residual", "2")
    assert res.returncode == 2 and "svf-residual" in res.stderr
    res = _train(export, tmp_path / "bad3", "--steps", "1", *SVF[:2], "--svf-factor", "3")
    assert res.returncode == 2 and "svf_factor" in res.stderr

    run = tmp_path / "old"
    _ok(_train(export, run, "--steps", "2", "--val-every", "0"))
    path = os.path.join(str(run), "ckpt", "last.pt")
    ck = compat.torch_load(path)
    for k in ("svf_factor", "svf_steps", "svf_residual"):
        del ck["model_config"][k]
    torch.save(ck, path)
    res = _train(export, run, "--steps", "3", "--val-every", "0")
    _ok(res)
    assert "resumed" in res.stderr + res.stdout
    assert compat.torch_load(path)["step"] == 3
    # A config that differs from the normalised checkpoint config still exits 2.
    res = _train(export, run, "--steps", "4", "--val-every", "0", *SVF)
    assert res.returncode == 2 and "ModelConfig" in res.stderr


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA not available")
def test_train_cli_amp_resume(export, tmp_path):
    """--amp on CUDA: finite steps, the GradScaler state goes into ckpt/last.pt and the resumed
    run continues from it."""
    run = tmp_path / "run"
    args = ["--device", "cuda", "--amp", "--steps", "6", "--val-every", "0", "--ckpt-every", "100"]
    _ok(_train(export, run, *args, "--max-steps-this-run", "3"))
    ck = compat.torch_load(os.path.join(str(run), "ckpt", "last.pt"))
    assert ck["step"] == 3 and ck["args"]["amp"] is True
    assert ck["scaler"]["scale"] == 65536.0 and ck["scaler"]["_growth_tracker"] == 3
    res = _train(export, run, *args)
    _ok(res)
    assert "resumed" in res.stderr + res.stdout
    tr = _records(run, "train")
    assert [r["step"] for r in tr] == list(range(1, 7))
    assert all(r["nonfinite"] == 0 and r["gpu_peak_allocated_mib"] > 0 for r in tr)
    assert all(r[k] == r[k] for r in tr for k in ("total", "loss_dice_pair", "grad_norm"))   # no NaN
    ck = compat.torch_load(os.path.join(str(run), "ckpt", "last.pt"))
    assert ck["step"] == 6 and ck["scaler"]["_growth_tracker"] == 6     # counted on from the resumed state
    assert {int(s["step"]) for s in ck["optimizer"]["state"].values()} == {6}
    assert [r["step"] for r in _records(run, "val")] == [6]


def test_train_resume_is_exact(export, tmp_path):
    """--max-steps-this-run 4 then the same command == one uninterrupted run (CPU, deterministic)."""
    args = ["--steps", "8", "--val-every", "0", "--ckpt-every", "100"]
    a, b = tmp_path / "a", tmp_path / "b"
    _ok(_train(export, a, *args, "--max-steps-this-run", "4"))
    assert compat.torch_load(os.path.join(str(a), "ckpt", "last.pt"))["step"] == 4
    assert [r["step"] for r in _records(a, "train")] == [1, 2, 3, 4]
    _ok(_train(export, a, *args))
    _ok(_train(export, b, *args))
    ra, rb = _records(a, "train"), _records(b, "train")
    assert [r["step"] for r in ra] == [r["step"] for r in rb] == list(range(1, 9))
    for x, y in zip(ra, rb):
        assert x["total"] == pytest.approx(y["total"], rel=1e-5, abs=1e-7)
        assert x["lr"] == pytest.approx(y["lr"], rel=1e-9)
    sa = compat.torch_load(os.path.join(str(a), "ckpt", "last.pt"))["model"]
    sb = compat.torch_load(os.path.join(str(b), "ckpt", "last.pt"))["model"]
    for k in sa:
        assert torch.allclose(sa[k], sb[k], rtol=1e-5, atol=1e-6), k
    assert [r["step"] for r in _records(a, "val")] == [8]   # validation at the end
