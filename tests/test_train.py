import json
import math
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


# ------------------------------------------------------------------ cascades (cascade design 9, 11.1, 12)
NORES = SVF + ["--svf-residual", "0", "--lambda-smooth", "0", "--lambda-fold", "0", "--lambda-smooth-coarse", "1"]
VAL = ["--val-every", "2", "--val-subject-pairs", "--val-parcels", "synthfine", "--val-at-start"]


@pytest.fixture(scope="module")
def fine_export(tmp_path_factory):
    root = str(tmp_path_factory.mktemp("export_fine"))
    write_npy_export(root, n_train=7, n_val=3, shape=SHAPE, seed=3, fine_labels=True)
    return root


@pytest.fixture(scope="module")
def stage1(fine_export, tmp_path_factory):
    """2-step svf stage-1 checkpoints: 'nores' (x2-like) and 'res' (with the INR residual)."""
    root = tmp_path_factory.mktemp("stage1")
    _ok(_train(fine_export, root / "nores", "--steps", "2", "--val-every", "0", *NORES))
    _ok(_train(fine_export, root / "res", "--steps", "2", "--val-every", "0", *SVF, "--lambda-smooth-coarse", "1"))
    return {k: os.path.join(str(root), k, "ckpt", "last.pt") for k in ("nores", "res")}


def _ck(run, name="last.pt"):
    return compat.torch_load(os.path.join(str(run), "ckpt", name))


def _config(run):
    with open(os.path.join(str(run), "config.json")) as f:
        return json.load(f)


def _cascade_args(name, stage1):
    return {
        "v1_f2_nores": ["--cascade", "frozen", "--stage1-checkpoint", stage1["nores"]] + NORES,
        "v1_f2_res": ["--cascade", "frozen", "--stage1-checkpoint", stage1["res"]] + SVF + ["--lambda-smooth-coarse", "1"],
        "v1_f1_nores": ["--cascade", "frozen", "--stage1-checkpoint", stage1["nores"]] + NORES
        + ["--svf-factor", "1", "--fullres-chunk", "1"],
        "v2_full": ["--cascade", "recursive"] + NORES,
        "v2_detach": ["--cascade", "recursive", "--recursive-grad", "detach", "--passes", "3"] + NORES,
    }[name]


@pytest.mark.parametrize("name", ["v1_f2_nores", "v1_f2_res", "v1_f1_nores", "v2_full", "v2_detach"])
def test_train_cli_cascade_variants(fine_export, stage1, tmp_path, name):
    """T11: every variant trains 2 steps, validates at step 0 and 2 with every new key, writes the
    cascade checkpoint keys; best.pt only from the step-2 validation."""
    from inrgroup.validate import metric_names
    run = tmp_path / name
    res = _train(fine_export, run, "--steps", "2", *VAL, *_cascade_args(name, stage1))
    _ok(res)
    passes = 3 if name == "v2_detach" else 2
    frozen = name.startswith("v1")
    assert ("cascade frozen: 2 passes" if frozen else "cascade recursive: %d passes" % passes) in res.stderr
    diffeo = name != "v1_f2_res"
    assert "cascade diffeomorphic_by_construction %s" % diffeo in res.stderr
    tr = _records(run, "train")
    assert [r["step"] for r in tr] == [1, 2]
    for r in tr:
        assert r["nonfinite"] == 0 and r["prewarp_nonfinite"] == 0
        for k in range(1, passes + 1):
            assert math.isfinite(r["pass%d_disp_mm" % k])
        for k in range(1, passes):
            # coarse smoothness of the earlier passes only where they are tracked (V2 full)
            assert (("loss_smooth_coarse_pass%d" % k) in r) == (name == "v2_full")
    val = _records(run, "val")
    assert [r["step"] for r in val] == [0, 2]
    for m in metric_names(subject_pairs=True, parcels=True):
        for suffix in ("", "_identity", "_pass1"):
            assert "val/%s%s" % (m, suffix) in val[0] and "val/%s%s" % (m, suffix) in val[1], m + suffix
    assert all(math.isfinite(val[1]["val/" + m]) for m in ("spair_dice", "parcel_pair_dice", "pair_dice"))
    ck, best = _ck(run), _ck(run, "best.pt")
    assert best["step"] == 2 and best["best"] == val[1]["val/pair_dice"]
    for c in (ck, best):
        assert c["cascade"]["mode"] == ("frozen" if frozen else "recursive")
        assert c["cascade"]["passes"] == passes
        assert ("frozen_stage" in c) == frozen
    cfg = _config(run)
    assert cfg["cascade"] == ck["cascade"] and cfg["diffeomorphic_by_construction"] is diffeo
    if frozen:
        src = compat.torch_load(stage1["res" if name == "v1_f2_res" else "nores"])
        from inrgroup.cascade import fingerprint
        assert ck["cascade"]["stage1_fingerprint"] == ck["frozen_stage"]["fingerprint"] == fingerprint(src["model"])
        assert ck["cascade"]["stage1_source"] == os.path.abspath(stage1["res" if name == "v1_f2_res" else "nores"])
        assert ck["cascade"]["stage1_step"] == 2 and ck["frozen_stage"]["model_config"] == src["model_config"]
        assert not any(k.startswith("frozen") for k in ck["model"])     # stage 1 is not part of the trained model
    else:
        assert ck["cascade"]["recursive_grad"] == ("detach" if name == "v2_detach" else "full")


@pytest.mark.parametrize("name", ["v1_f2_nores", "v2_full"])
def test_train_cascade_resume_is_exact(fine_export, stage1, tmp_path, name):
    """AC 10: --max-steps-this-run 2 then the same command == one uninterrupted 4-step run."""
    args = ["--steps", "4", "--val-every", "0", "--ckpt-every", "100"] + _cascade_args(name, stage1)
    a, b = tmp_path / "a", tmp_path / "b"
    _ok(_train(fine_export, a, *args, "--max-steps-this-run", "2"))
    assert _ck(a)["step"] == 2
    _ok(_train(fine_export, a, *args))
    _ok(_train(fine_export, b, *args))
    ra, rb = _records(a, "train"), _records(b, "train")
    assert [r["step"] for r in ra] == [r["step"] for r in rb] == [1, 2, 3, 4]
    for x, y in zip(ra, rb):
        for k in ("total", "pass1_disp_mm", "pass2_disp_mm"):
            assert x[k] == pytest.approx(y[k], rel=1e-5, abs=1e-7), k
        assert x["lr"] == pytest.approx(y["lr"], rel=1e-9)
    sa, sb = _ck(a), _ck(b)
    for k in sa["model"]:
        assert torch.allclose(sa["model"][k], sb["model"][k], rtol=1e-5, atol=1e-6), k
    assert sa["cascade"] == sb["cascade"]


def test_train_cli_cascade_resume_checks(fine_export, stage1, tmp_path):
    """AC 4 / AC 10 CLI part: changed cascade settings exit 2; a tampered embedded stage 1 exits 2
    ('corrupt'); a changed or unreadable --stage1-checkpoint warns and the embedded copy is used;
    a cascade checkpoint is no stage 1."""
    v1 = tmp_path / "v1"
    v1_args = _cascade_args("v1_f2_nores", stage1)
    _ok(_train(fine_export, v1, "--steps", "2", "--val-every", "0", *v1_args))
    fp = _ck(v1)["frozen_stage"]["fingerprint"]
    for extra in (["--cascade", "recursive"] + NORES, NORES):
        res = _train(fine_export, v1, "--steps", "3", "--val-every", "0", *extra)
        assert res.returncode == 2 and "cascade settings" in res.stderr, res.stderr[-2000:]
        assert '"mode": "frozen"' in res.stderr
    assert _ck(v1)["step"] == 2

    v2 = tmp_path / "v2"
    _ok(_train(fine_export, v2, "--steps", "2", "--val-every", "0", *_cascade_args("v2_full", stage1)))
    for extra in (["--passes", "3"], ["--recursive-grad", "detach"]):
        res = _train(fine_export, v2, "--steps", "3", "--val-every", "0", "--cascade", "recursive", *extra, *NORES)
        assert res.returncode == 2 and "cascade settings" in res.stderr, res.stderr[-2000:]
    res = _train(fine_export, v2, "--steps", "3", "--val-every", "0", "--cascade", "frozen",
                 "--stage1-checkpoint", stage1["nores"], *NORES)
    assert res.returncode == 2 and "cascade settings" in res.stderr
    assert _ck(v2)["step"] == 2

    # A cascade checkpoint as stage 1 of a fresh run.
    res = _train(fine_export, tmp_path / "nested", "--steps", "1", "--cascade", "frozen", "--stage1-checkpoint",
                 os.path.join(str(v1), "ckpt", "last.pt"), *NORES)
    assert res.returncode == 2 and "nested" in res.stderr
    assert not os.path.exists(os.path.join(str(tmp_path / "nested"), "ckpt"))

    # Changed source: one WARNING, the run continues with the embedded copy.
    other = list(v1_args)
    other[other.index("--stage1-checkpoint") + 1] = stage1["res"]
    res = _train(fine_export, v1, "--steps", "3", "--val-every", "0", *other)
    _ok(res)
    assert res.stderr.count("differs from the stage 1 embedded") == 1
    assert _ck(v1)["step"] == 3 and _ck(v1)["frozen_stage"]["fingerprint"] == fp
    other[other.index("--stage1-checkpoint") + 1] = str(tmp_path / "gone.pt")
    res = _train(fine_export, v1, "--steps", "4", "--val-every", "0", *other)
    _ok(res)
    assert res.stderr.count("cannot be read") == 1 and _ck(v1)["step"] == 4
    # The same source again: silent.
    res = _train(fine_export, v1, "--steps", "5", "--val-every", "0", *v1_args)
    _ok(res)
    assert "embedded" not in res.stderr

    # Tampered embedded stage 1 -> exit 2 'corrupt', checkpoint untouched.
    path = os.path.join(str(v1), "ckpt", "last.pt")
    ck = compat.torch_load(path)
    key = sorted(ck["frozen_stage"]["model"])[0]
    ck["frozen_stage"]["model"][key] = ck["frozen_stage"]["model"][key] + 1.0
    torch.save(ck, path)
    res = _train(fine_export, v1, "--steps", "6", "--val-every", "0", *v1_args)
    assert res.returncode == 2 and "corrupt" in res.stderr, res.stderr[-2000:]
    assert _ck(v1)["step"] == 5


def test_train_cli_cascade_startup_errors(export, fine_export, stage1, tmp_path):
    """Design 11.1: every startup error exits 2 before anything is written (no ckpt dir)."""
    cd = tmp_path / "cd"
    _ok(_train(fine_export, cd, "--steps", "1", "--val-every", "0"))
    steps0 = str(tmp_path / "steps0.pt")
    ck = compat.torch_load(stage1["nores"])
    ck["model_config"]["svf_steps"] = 0
    torch.save(ck, steps0)
    zero = str(tmp_path / "zero.pt")
    torch.save({"model": {"foo": torch.zeros(2)}}, zero)
    trunkless = _trunkless_ckpt(stage1["nores"], str(tmp_path / "trunkless.pt"))
    frozen = ["--cascade", "frozen", "--stage1-checkpoint"]
    cases = [
        (["--cascade", "frozen"] + NORES, "--stage1-checkpoint"),
        (frozen + [str(tmp_path / "missing.pt")] + NORES, "cannot load"),
        (frozen + [os.path.join(str(cd), "ckpt", "last.pt")] + NORES, "svf_coarse"),
        (frozen + [stage1["nores"], "--spacing", "1.5"] + NORES, "grid"),
        (frozen + [steps0] + NORES, "svf_steps"),
        (frozen + [stage1["nores"]], "svf_coarse"),                       # centered_disp stage 2
        (frozen + [stage1["nores"]] + NORES + ["--svf-steps", "0"], "svf-steps"),
        (["--cascade", "recursive"] + SVF, "residual"),
        (["--cascade", "recursive"] + NORES + ["--svf-factor", "1"], "svf_factor"),
        (["--cascade", "recursive"] + NORES + ["--svf-steps", "0"], "svf_steps"),
        (["--cascade", "recursive", "--passes", "5"] + NORES, "--passes"),
        (["--passes", "2"] + NORES, "--passes"),
        (["--recursive-grad", "full"] + NORES, "--recursive-grad"),
        (["--stage1-checkpoint", stage1["nores"]] + NORES, "--stage1-checkpoint"),
        (["--fullres-chunk", "0"], "--fullres-chunk"),
        (["--val-parcels", "nosuchset"], "nosuchset"),
        (["--init-from", str(tmp_path / "missing.pt")], "cannot load"),
        (["--init-from", zero], "no parameter"),
        (["--init-from", trunkless] + NORES, "--init-allow-fresh-trunk"),
    ]
    for k, (extra, msg) in enumerate(cases):
        run = tmp_path / ("bad%d" % k)
        res = _train(fine_export, run, "--steps", "1", *extra)
        assert res.returncode == 2 and msg in res.stderr, (extra, res.stderr[-2000:])
        assert "error:" in res.stderr
        assert not os.path.exists(str(run)), extra
    # --val-parcels on an export without label_luts.json
    run = tmp_path / "nolut"
    res = _train(export, run, "--steps", "1", "--val-parcels", "synthfine")
    assert res.returncode == 2 and "label_luts.json" in res.stderr and not os.path.exists(str(run))


def _trunkless_ckpt(src_path, out_path):
    """A copy of ``src_path`` whose ModelConfig differs only in an unused field (feature_dim of an
    svf_coarse model without residual: same shapes, so --init-from runs partial) and whose
    encoder.enc.* tensors are removed (they would stay fresh)."""
    ck = compat.torch_load(src_path)
    ck["model_config"]["feature_dim"] = int(ck["model_config"]["feature_dim"]) + 1
    ck["model"] = {k: v for k, v in ck["model"].items() if not k.startswith("encoder.enc.")}
    torch.save(ck, out_path)
    return out_path


def test_train_cli_init_from_fresh_trunk(fine_export, stage1, tmp_path):
    """A partial --init-from that leaves encoder trunk tensors fresh exits 2 (startup-errors test);
    with --init-allow-fresh-trunk it runs, keeps the WARNING and copies every other match."""
    trunkless = _trunkless_ckpt(stage1["nores"], str(tmp_path / "trunkless.pt"))
    run = tmp_path / "allowed"
    res = _train(fine_export, run, "--steps", "2", "--val-every", "0", "--max-steps-this-run", "0",
                 "--init-from", trunkless, "--init-allow-fresh-trunk", *NORES)
    _ok(res)
    assert "encoder trunk tensors keep their fresh initialisation" in res.stderr
    rec = _config(run)["init_from"]
    src = compat.torch_load(trunkless)["model"]
    p = _ck(run)["model"]
    fresh = [k for k in p if k not in src]
    assert fresh and all(k.startswith("encoder.enc.") for k in fresh)
    assert rec["mode"] == "partial" and rec["fresh"] == len(fresh) and rec["copied"] == len(p) - len(fresh)
    assert all(torch.equal(p[k], src[k]) for k in p if k not in fresh)


def test_train_cli_init_from(fine_export, stage1, tmp_path):
    """T10: strict (same config: the weights equal the source), partial (factor 1 from a factor-2
    source: the encoder trunk copied, vel_head / full_stem keep the seeded init), resume ignores it."""
    src = compat.torch_load(stage1["nores"])
    strict = tmp_path / "strict"
    res = _train(fine_export, strict, "--steps", "2", "--val-every", "0", "--max-steps-this-run", "0",
                 "--init-from", stage1["nores"], *NORES)
    _ok(res)
    ck = _ck(strict)
    assert ck["step"] == 0 and set(ck["model"]) == set(src["model"])
    assert all(torch.equal(ck["model"][k], src["model"][k]) for k in src["model"])
    rec = _config(strict)["init_from"]
    assert rec == {"path": os.path.abspath(stage1["nores"]), "mode": "strict", "copied": len(src["model"]),
                   "fresh": 0}
    assert "(strict): %d tensors copied, 0 fresh" % len(src["model"]) in res.stderr
    assert "encoder trunk" not in res.stderr
    res = _train(fine_export, strict, "--steps", "1", "--val-every", "0", "--init-from", stage1["nores"], *NORES)
    _ok(res)
    assert "ignored on resume" in res.stderr and _config(strict)["init_from"] == rec

    f1 = NORES + ["--svf-factor", "1", "--fullres-chunk", "1"]
    partial, plain = tmp_path / "partial", tmp_path / "plain"
    res = _train(fine_export, partial, "--steps", "2", "--val-every", "0", "--max-steps-this-run", "0",
                 "--init-from", stage1["nores"], *f1)
    _ok(res)
    assert "encoder trunk" not in res.stderr
    _ok(_train(fine_export, plain, "--steps", "2", "--val-every", "0", "--max-steps-this-run", "0", *f1))
    p, q = _ck(partial)["model"], _ck(plain)["model"]
    trunk = [k for k in p if k.startswith(("encoder.enc.", "encoder.down.", "encoder.stem."))]
    assert trunk and all(torch.equal(p[k], src["model"][k]) for k in trunk)
    s = src["model"]
    fresh = [k for k in p if k not in s or tuple(s[k].shape) != tuple(p[k].shape)]
    assert any(k.startswith("encoder.full_stem.") for k in fresh)
    assert any(k.startswith("encoder.vel_head.") for k in fresh)
    assert all(k.startswith(("encoder.vel_head.", "encoder.full_stem.")) for k in fresh)
    assert all(torch.equal(p[k], q[k]) for k in fresh)               # the seeded fresh init
    assert all(torch.equal(p[k], s[k]) for k in p if k not in fresh)  # every name-and-shape match copied
    rec = _config(partial)["init_from"]
    assert rec["mode"] == "partial" and rec["fresh"] == len(fresh) and rec["copied"] == len(p) - len(fresh)


# ------------------------------------------------------------------ pair-map fold term (pair-fold design 5.3, 8.1, 12)
PF_ARGS = ["--lambda-pair-fold", "10", "--pair-fold-pairs", "3", "--pair-fold-patches", "4", "--pair-fold-patch-size",
           "5"]
PF_KEYS = ("loss_pair_fold", "pair_fold_frac", "pair_neardet_frac", "pair_inv_fold_frac", "pair_logdet_std",
           "pair_det_points")
PF_LOSS_KEYS = ("lambda_pair_fold", "pair_fold_form", "pair_fold_tau", "pair_fold_delta", "pair_fold_pairs",
                "pair_fold_patches", "pair_fold_patch_size", "pair_fold_chunk")
PF_MODELS = {"single": NORES, "v2_full": ["--cascade", "recursive"] + NORES}


@pytest.mark.parametrize("name", ["single", "v2_full"])
def test_train_cli_pair_fold(fine_export, tmp_path, name):
    """T9: single-pass svf_coarse and V2 train with the term; the train records carry its keys,
    config.json / the checkpoint its 8 LossConfig keys; one INFO line; validation with subject pairs."""
    run = tmp_path / name
    res = _train(fine_export, run, "--steps", "2", "--val-every", "2", "--val-subject-pairs", *PF_MODELS[name],
                 *PF_ARGS)
    _ok(res)
    passes = 1 if name == "single" else 2
    line = ("pair-map fold term: weight 10, form hinge, tau 0.05; 3 pairs x 4 patches of 5^3 = 1500 points "
            "(324 det points) per step, chunk 4 pairs, passes %d" % passes)
    assert res.stderr.count(line) == 1, res.stderr[-3000:]
    assert "--pair-fold-form barrier" not in res.stderr
    tr = _records(run, "train")
    assert [r["step"] for r in tr] == [1, 2]
    for r in tr:
        assert r["nonfinite"] == 0
        for k in PF_KEYS:
            assert math.isfinite(r[k]), k
        assert r["pair_det_points"] > 0 and r["loss_pair_fold"] >= 0
        assert 0 <= r["pair_fold_frac"] <= r["pair_neardet_frac"] <= 1
    val = _records(run, "val")
    assert [r["step"] for r in val] == [2] and math.isfinite(val[0]["val/spair_fold_pct"])
    for c in (_config(run)["loss_config"], _ck(run)["loss_config"]):
        assert all(k in c for k in PF_LOSS_KEYS)
        assert c["lambda_pair_fold"] == 10.0 and c["pair_fold_pairs"] == 3 and c["pair_fold_patch_size"] == 5


@pytest.mark.parametrize("name", ["single", "v2_full"])
def test_train_pair_fold_resume_is_exact(fine_export, tmp_path, name):
    """T9: with the term, --max-steps-this-run 2 then the same command == one uninterrupted run."""
    args = ["--steps", "4", "--val-every", "0", "--ckpt-every", "100"] + PF_MODELS[name] + PF_ARGS
    a, b = tmp_path / "a", tmp_path / "b"
    _ok(_train(fine_export, a, *args, "--max-steps-this-run", "2"))
    assert _ck(a)["step"] == 2
    _ok(_train(fine_export, a, *args))
    _ok(_train(fine_export, b, *args))
    ra, rb = _records(a, "train"), _records(b, "train")
    assert [r["step"] for r in ra] == [r["step"] for r in rb] == [1, 2, 3, 4]
    for x, y in zip(ra, rb):
        for k in ("total",) + PF_KEYS:
            assert x[k] == pytest.approx(y[k], rel=1e-5, abs=1e-7), k
        assert x["lr"] == pytest.approx(y["lr"], rel=1e-9)
    sa, sb = _ck(a), _ck(b)
    for k in sa["model"]:
        assert torch.allclose(sa["model"][k], sb["model"][k], rtol=1e-5, atol=1e-6), k


def test_train_cli_pair_fold_startup_errors(fine_export, stage1, tmp_path):
    """Design 8.1: every rule exits 2 before anything is written; barrier with the hinge default
    tau warns and runs; at weight 0 the model rules do not apply."""
    on = ["--lambda-pair-fold", "1"]
    cases = [
        (on, "svf_coarse"),                                                    # centered_disp
        (on + SVF + ["--lambda-smooth-coarse", "1"], "without a residual"),    # --svf-residual 1
        (on + NORES + ["--svf-steps", "0"], "--svf-steps"),
        (on + NORES + ["--svf-factor", "1"], "--svf-factor"),
        (on + NORES + ["--cascade", "frozen", "--stage1-checkpoint", stage1["nores"]], "frozen"),
        (on + NORES + ["--pair-fold-pairs", "4"], "exceeds --group-size 3"),
        (on + NORES + ["--pair-fold-patch-size", "31"], "does not fit"),
        (on + NORES + ["--pair-fold-form", "bogus"], "pair_fold_form"),
        (on + NORES + ["--pair-fold-form", "barrier", "--pair-fold-delta", "0.05"], "pair_fold_delta"),
        (["--lambda-pair-fold", "-1"] + NORES, "loss weights must be >= 0"),
        (["--lambda-pair-fold", "nan"] + NORES, "lambda_pair_fold must be finite"),
        (on + NORES + ["--pair-fold-pairs", "0"], "pair_fold_pairs"),
        (on + NORES + ["--pair-fold-patches", "0"], "pair_fold_patches"),
        (on + NORES + ["--pair-fold-patch-size", "2"], "pair_fold_patch_size"),
        (on + NORES + ["--pair-fold-chunk", "0"], "pair_fold_chunk"),
    ]
    for k, (extra, msg) in enumerate(cases):
        run = tmp_path / ("bad%d" % k)
        res = _train(fine_export, run, "--steps", "1", *extra)
        assert res.returncode == 2 and msg in res.stderr, (extra, res.stderr[-2000:])
        assert "error:" in res.stderr
        assert not os.path.exists(str(run)), extra
    run = tmp_path / "barrier"
    res = _train(fine_export, run, "--steps", "1", "--val-every", "0", *NORES, *on, "--pair-fold-form", "barrier",
                 "--pair-fold-pairs", "3", "--pair-fold-patches", "2", "--pair-fold-patch-size", "5")
    _ok(res)
    assert res.stderr.count("--pair-fold-form barrier with the hinge default --pair-fold-tau 0.05") == 1
    assert "form barrier, tau 0.05, delta 0.02" in res.stderr
    assert "loss_pair_fold" in _records(run, "train")[0]
    # Weight 0: no model rule applies (centered_disp with out-of-range pair-fold sizes trains as before).
    run = tmp_path / "off"
    res = _train(fine_export, run, "--steps", "1", "--val-every", "0", "--pair-fold-pairs", "4",
                 "--pair-fold-patch-size", "31")
    _ok(res)
    assert "pair-map fold term" not in res.stderr
    assert not any(k in _records(run, "train")[0] for k in PF_KEYS)


def test_train_cli_val_at_start_plain(fine_export, tmp_path):
    """--val-at-start (any model): a step-0 val record without best.pt; ignored on resume."""
    run = tmp_path / "run"
    res = _train(fine_export, run, "--steps", "2", "--val-every", "2", "--val-at-start", "--max-steps-this-run", "0")
    _ok(res)
    assert [r["step"] for r in _records(run, "val")] == [0]
    assert not os.path.exists(os.path.join(str(run), "ckpt", "best.pt"))
    res = _train(fine_export, run, "--steps", "2", "--val-every", "2", "--val-at-start")
    _ok(res)
    assert "--val-at-start ignored on resume" in res.stderr
    assert [r["step"] for r in _records(run, "val")] == [0, 2]
    assert _ck(run, "best.pt")["step"] == 2
    assert "cascade" not in _ck(run) and "cascade" not in _config(run)
    assert "stage" not in _ck(run) and "stage" not in _config(run)


# ------------------------------------------------------------------ implicit group stage (T14 / AC 10, design 8.1)
STAGE = NORES + ["--implicit-stage", "1", "--patch-align", "voxel", "--n-freqs", "2", "--lambda-smooth", "1",
                 "--lambda-fold", "10"]
STAGE_VAL = ["--val-every", "2", "--val-subject-pairs", "--val-at-start"]
STAGE_TRAIN_KEYS = ("stage_disp_mm", "stage_w_max_mm", "stage_reach_mm", "stage_reach_over_frac", "stage_nonfinite")
STAGE_PREFIXES = ("encoder.heads.", "stage.")


def _stage_args(name, context="aligned", mode="stage", init=None):
    out = (["--cascade", "recursive"] if name == "v2" else []) + STAGE + ["--stage-context", context,
                                                                        "--stage-train", mode]
    if mode == "stage":
        out += ["--lambda-smooth-coarse", "0"]
    if init is not None:
        out += ["--init-from", init]
    return out


def _fresh_names(stderr):
    """The fresh tensor names of the --init-from INFO line."""
    line = [l for l in stderr.splitlines() if "tensors copied" in l][0]
    return line.split(" fresh: ", 1)[1].split(", ") if " fresh: " in line else []


@pytest.mark.parametrize("mode", ["stage", "all"])
@pytest.mark.parametrize("context", ["aligned", "same_voxel", "none"])
@pytest.mark.parametrize("name", ["single", "v2"])
def test_train_cli_implicit_stage(fine_export, stage1, tmp_path, name, context, mode):
    """T14: stage runs train, validate (stage, _coarse and subject-pair keys) and checkpoint; the init line
    lists only encoder.heads.* / stage.* as fresh; mode stage keeps every coarse tensor of the init source."""
    from inrgroup.validate import metric_names
    run = tmp_path / "run"
    res = _train(fine_export, run, "--steps", "2", *STAGE_VAL, *_stage_args(name, context, mode, stage1["nores"]))
    _ok(res)
    assert "implicit stage: context %s, steps 7" % context in res.stderr, res.stderr[-3000:]
    assert ("train %s;" % mode) in res.stderr
    fresh = _fresh_names(res.stderr)
    assert fresh and all(k.startswith(STAGE_PREFIXES) for k in fresh), fresh
    assert "--lambda-smooth 1 / --lambda-fold 10 are ignored" not in res.stderr
    assert ("--recursive-grad has no effect" in res.stderr) == (name == "v2" and mode == "stage")
    tr = _records(run, "train")
    assert [r["step"] for r in tr] == [1, 2]
    for r in tr:
        assert r["nonfinite"] == 0 and r["stage_nonfinite"] == 0
        assert all(math.isfinite(r[k]) for k in STAGE_TRAIN_KEYS + ("loss_smooth", "loss_fold", "total"))
        assert ("pass2_disp_mm" in r) == (name == "v2")
    val = _records(run, "val")
    assert [r["step"] for r in val] == [0, 2]
    names = metric_names(subject_pairs=True)
    suffixes = ("", "_identity", "_coarse") + (("_pass1",) if name == "v2" else ())
    for v in val:
        for m in names:
            for s in suffixes:
                assert math.isfinite(v["val/%s%s" % (m, s)]), m + s
        assert v["val/stage_lattice_err_mm"] <= 1e-3
    assert val[0]["val/stage_disp_mm"] == 0.0                          # zero output layer at step 0
    assert abs(val[0]["val/lncc_tmpl"] - val[0]["val/lncc_tmpl_coarse"]) <= 1e-5
    if mode == "stage":                                                 # frozen coarse model: same coarse keys
        assert all(val[0]["val/%s_coarse" % m] == val[1]["val/%s_coarse" % m] for m in names)
    ck, src = _ck(run), compat.torch_load(stage1["nores"])["model"]
    assert ck["stage"] == {"train": mode, "margin": 3, "chunk": 1} == _config(run)["stage"]
    assert _ck(run, "best.pt")["stage"] == ck["stage"]
    mc = ck["model_config"]
    assert mc["implicit_stage"] is True and mc["stage_context"] == context and mc["stage_steps"] == 7
    assert set(ck["model"]) == set(src) | set(fresh)
    coarse_same = [torch.equal(ck["model"][k], src[k]) for k in src]
    assert all(coarse_same) if mode == "stage" else not all(coarse_same)
    assert _config(run)["init_from"]["mode"] == "partial"


@pytest.mark.parametrize("name", ["single", "v2"])
def test_train_implicit_stage_resume_is_exact(fine_export, stage1, tmp_path, name):
    """T14: --max-steps-this-run 2 then the same command == one uninterrupted 4-step run; another
    --stage-train exits 2 (both printed); another margin / chunk resumes with the INFO line."""
    common = ["--val-every", "0", "--ckpt-every", "100"] + _stage_args(name, init=stage1["nores"])
    args = ["--steps", "4"] + common
    a, b = tmp_path / "a", tmp_path / "b"
    _ok(_train(fine_export, a, *args, "--max-steps-this-run", "2"))
    assert _ck(a)["step"] == 2
    res = _train(fine_export, a, "--steps", "4", "--val-every", "0", *_stage_args(name, mode="all"))
    assert res.returncode == 2 and "stage training mode" in res.stderr, res.stderr[-2000:]
    assert "--stage-train stage" in res.stderr and "--stage-train all" in res.stderr and _ck(a)["step"] == 2
    _ok(_train(fine_export, a, *args))
    _ok(_train(fine_export, b, *args))
    ra, rb = _records(a, "train"), _records(b, "train")
    assert [r["step"] for r in ra] == [r["step"] for r in rb] == [1, 2, 3, 4]
    for x, y in zip(ra, rb):
        for k in ("total", "stage_disp_mm", "loss_smooth"):
            assert x[k] == pytest.approx(y[k], rel=1e-5, abs=1e-7), k
        assert x["lr"] == pytest.approx(y["lr"], rel=1e-9)
    sa, sb = _ck(a), _ck(b)
    for k in sa["model"]:
        assert torch.allclose(sa["model"][k], sb["model"][k], rtol=1e-5, atol=1e-6), k
    assert sa["stage"] == sb["stage"]
    res = _train(fine_export, a, "--steps", "5", *common, "--stage-margin", "4", "--stage-chunk", "2")
    _ok(res)
    assert "stage margin / chunk differ from the checkpoint's (3 / 1): using this command's 4 / 2" in res.stderr
    assert _ck(a)["step"] == 5 and _ck(a)["stage"] == {"train": "stage", "margin": 4, "chunk": 2}


def test_train_cli_implicit_stage_startup_errors(fine_export, stage1, tmp_path):
    """Design 8.1 / 9: every stage startup error exits 2 with its message and leaves no run directory."""
    from inrgroup.model import ModelConfig, build_model
    nores = stage1["nores"]
    novel = str(tmp_path / "novel.pt")                                   # leaves encoder.vel_head.* fresh
    ck = compat.torch_load(nores)
    ck["model"] = {k: v for k, v in ck["model"].items() if not k.startswith("encoder.vel_head.")}
    torch.save(ck, novel)
    stage_ck = str(tmp_path / "stage_model.pt")                          # a stage model as stage 1
    cfg = ModelConfig.from_dict(dict(ck["model_config"], implicit_stage=True))
    torch.save({"model_config": cfg.to_dict(), "model": build_model(cfg).state_dict(), "step": 1}, stage_ck)
    st = _stage_args("single", init=nores)
    no_align = [a for a in st if a not in ("--patch-align", "voxel")]
    cases = [
        (NORES + ["--stage-context", "aligned"], "--stage-context is only for --implicit-stage 1"),
        (NORES + ["--stage-margin", "3", "--stage-chunk", "2"], "--stage-margin / --stage-chunk are only for"),
        (no_align, "--patch-align voxel"),
        (st + ["--patch-spacing", "2"], "--patch-spacing equal to the grid spacing"),
        (st + ["--patch-size", "9", "--stage-margin", "8"], "patch of 9 plus 2 x margin 8 does not fit the grid"),
        (st + ["--stage-margin", "9"], "--stage-margin must be in [1, 8]"),
        (st + ["--stage-margin", "0"], "--stage-margin must be in [1, 8]"),
        (st + ["--stage-chunk", "0"], "--stage-chunk must be >= 1"),
        (st + ["--stage-steps", "13"], "stage_steps must be an int in [1, 12]"),
        (st + ["--svf-residual", "1"], "implicit_stage needs svf_residual false"),
        (st + ["--deformation", "centered_disp"], "implicit_stage needs deformation 'svf_coarse'"),
        (st + ["--svf-factor", "1"], "implicit_stage needs svf_factor >= 2"),
        (st + ["--svf-steps", "0"], "implicit_stage needs svf_steps >= 1"),
        (st + ["--cascade", "frozen", "--stage1-checkpoint", nores],
         "--cascade frozen does not support implicit-stage"),
        (_stage_args("v2", mode="all", init=nores) + ["--recursive-grad", "detach"], "--recursive-grad full"),
        ([a for a in st if a not in ("--init-from", nores)], "--stage-train stage needs --init-from"),
        (_stage_args("single", init=novel), "encoder.vel_head."),
        (st + ["--lambda-pair-fold", "1"], "--lambda-pair-fold does not support implicit-stage"),
        (["--cascade", "frozen", "--stage1-checkpoint", stage_ck] + NORES,
         "--cascade frozen (stage 1) does not support implicit-stage"),
        (st + ["--stage-context", "mean"], "invalid choice"),
    ]
    for k, (extra, msg) in enumerate(cases):
        run = tmp_path / ("bad%d" % k)
        res = _train(fine_export, run, "--steps", "1", *extra)
        assert res.returncode == 2 and msg in res.stderr, (extra, res.stderr[-2000:])
        assert "error:" in res.stderr
        assert not os.path.exists(str(run)), extra


# ------------------------------------------------------------------ inverse stage fold term (stage-inverse-fold T-I11)
INV_TRAIN_KEYS = ("loss_stage_inv_fold", "stage_inv_fold_frac", "stage_inv_neardet_frac", "stage_inv_reach_mm",
                  "stage_inv_reach_over_frac")
INV_LOSS_KEYS = ("lambda_stage_inv_fold", "stage_inv_fold_form", "stage_inv_fold_tau", "stage_inv_fold_delta")
INV_VAL_KEYS = ("stage_fold_pct", "stage_neardet_pct", "stage_inv_fold_pct", "stage_inv_neardet_pct")
# tau 1.5: both forms are active at every point of the tiny runs (det J ~ 1), so the term trains
INV_FORMS = {
    "hinge": (["--lambda-stage-inv-fold", "10", "--stage-inv-fold-tau", "1.5"],
              {"lambda_stage_inv_fold": 10.0, "stage_inv_fold_form": "hinge", "stage_inv_fold_tau": 1.5,
               "stage_inv_fold_delta": 0.02}, "weight 10, form hinge, tau 1.5;"),
    "barrier": (["--lambda-stage-inv-fold", "20", "--stage-inv-fold-form", "barrier", "--stage-inv-fold-tau", "1.5",
                 "--stage-inv-fold-delta", "0.05"],
                {"lambda_stage_inv_fold": 20.0, "stage_inv_fold_form": "barrier", "stage_inv_fold_tau": 1.5,
                 "stage_inv_fold_delta": 0.05}, "weight 20, form barrier, tau 1.5, delta 0.05;"),
}
INV_INFO = ("inverse stage fold term: %s det J of exp(-w) at the (k-2)^3 interior points of each inner lattice "
            "(324 per step)")                                   # group 3 x 4 patches x (5 - 2)^3
INV_NO_EFFECT = ("--stage-inv-fold-form / --stage-inv-fold-tau / --stage-inv-fold-delta have no effect with "
                 "--lambda-stage-inv-fold 0")
INV_BARRIER_TAU = "--stage-inv-fold-form barrier with the hinge default --stage-inv-fold-tau 0.05"


@pytest.mark.parametrize("form", ["hinge", "barrier"])
@pytest.mark.parametrize("name", ["single", "v2"])
def test_train_cli_stage_inverse_fold(fine_export, stage1, tmp_path, name, form):
    """T-I11: stage runs with the term train, validate (with --val-stage-folds at steps 0 and 2) and checkpoint; the
    train records carry the 5 new keys, the val records the 4 new keys, config.json / last.pt / best.pt the 4
    LossConfig settings; one INFO line, no WARNING of the term."""
    flags, settings, info = INV_FORMS[form]
    run = tmp_path / "run"
    res = _train(fine_export, run, "--steps", "2", *STAGE_VAL, "--val-stage-folds",
                 *_stage_args(name, init=stage1["nores"]), *flags)
    _ok(res)
    assert res.stderr.count(INV_INFO % info) == 1, res.stderr[-3000:]
    assert INV_NO_EFFECT not in res.stderr and INV_BARRIER_TAU not in res.stderr
    tr = _records(run, "train")
    assert [r["step"] for r in tr] == [1, 2]
    for r in tr:
        assert r["nonfinite"] == 0 and r["stage_nonfinite"] == 0
        assert all(math.isfinite(r[k]) for k in INV_TRAIN_KEYS + ("loss_fold", "total"))
        assert r["loss_stage_inv_fold"] > 0 and r["stage_inv_neardet_frac"] == 1.0
        assert 0 <= r["stage_inv_fold_frac"] <= r["stage_inv_neardet_frac"] and r["stage_inv_reach_over_frac"] == 0.0
    val = _records(run, "val")
    assert [r["step"] for r in val] == [0, 2]
    for v in val:
        for m in INV_VAL_KEYS:
            assert math.isfinite(v["val/" + m]) and "val/%s_coarse" % m not in v and "val/%s_identity" % m not in v
        assert 0 <= v["val/stage_fold_pct"] <= v["val/stage_neardet_pct"] <= 100.0
        assert 0 <= v["val/stage_inv_fold_pct"] <= v["val/stage_inv_neardet_pct"] <= 100.0
    assert all(val[0]["val/" + m] == 0.0 for m in INV_VAL_KEYS)        # zero stage output layer at step 0
    for c in (_config(run)["loss_config"], _ck(run)["loss_config"], _ck(run, "best.pt")["loss_config"]):
        assert {k: c[k] for k in INV_LOSS_KEYS} == settings
    args = _config(run)["args"]
    assert args["val_stage_folds"] is True and args["lambda_stage_inv_fold"] == settings["lambda_stage_inv_fold"]


@pytest.mark.parametrize("name,form", [("single", "hinge"), ("v2", "barrier")])
def test_train_stage_inverse_resume_is_exact(fine_export, stage1, tmp_path, name, form):
    """T-I11: with the term, --max-steps-this-run 2 then the same command == one uninterrupted 4-step run."""
    args = ["--steps", "4", "--val-every", "0", "--ckpt-every", "100"] + _stage_args(name, init=stage1["nores"]) \
        + INV_FORMS[form][0]
    a, b = tmp_path / "a", tmp_path / "b"
    _ok(_train(fine_export, a, *args, "--max-steps-this-run", "2"))
    assert _ck(a)["step"] == 2
    _ok(_train(fine_export, a, *args))
    _ok(_train(fine_export, b, *args))
    ra, rb = _records(a, "train"), _records(b, "train")
    assert [r["step"] for r in ra] == [r["step"] for r in rb] == [1, 2, 3, 4]
    for x, y in zip(ra, rb):
        for k in ("total", "stage_disp_mm") + INV_TRAIN_KEYS:
            assert x[k] == pytest.approx(y[k], rel=1e-5, abs=1e-7), k
        assert x["lr"] == pytest.approx(y["lr"], rel=1e-9)
    sa, sb = _ck(a), _ck(b)
    for k in sa["model"]:
        assert torch.allclose(sa["model"][k], sb["model"][k], rtol=1e-5, atol=1e-6), k
    assert {k: sa["loss_config"][k] for k in INV_LOSS_KEYS} == INV_FORMS[form][1]


def test_train_cli_stage_inverse_startup_errors(fine_export, stage1, tmp_path):
    """T-I11 / design 5: every rule of the inverse term exits 2 with its message and leaves no run directory."""
    st = _stage_args("single", init=stage1["nores"])
    on = ["--lambda-stage-inv-fold", "1"]
    cases = [
        (NORES + on, "--lambda-stage-inv-fold is only for --implicit-stage 1"),
        (NORES + ["--stage-inv-fold-form", "barrier", "--stage-inv-fold-tau", "0.3"],
         "--stage-inv-fold-form / --stage-inv-fold-tau are only for --implicit-stage 1"),
        (NORES + ["--stage-inv-fold-delta", "0.1"], "--stage-inv-fold-delta is only for --implicit-stage 1"),
        (NORES + ["--val-stage-folds"], "--val-stage-folds is only for --implicit-stage 1"),
        (st + ["--lambda-stage-inv-fold", "-1"], "loss weights must be >= 0"),
        (st + ["--lambda-stage-inv-fold", "nan"], "lambda_stage_inv_fold must be finite"),
        (st + on + ["--stage-inv-fold-form", "bogus"], "stage_inv_fold_form must be one of"),
        (st + on + ["--stage-inv-fold-form", "barrier", "--stage-inv-fold-tau", "0.3", "--stage-inv-fold-delta", "0.3"],
         "needs 0 < stage_inv_fold_delta < stage_inv_fold_tau"),
        (st + on + ["--stage-inv-fold-form", "barrier", "--stage-inv-fold-tau", "0"], "needs stage_inv_fold_tau > 0"),
        (st + on + ["--stage-inv-fold-tau", "nan"], "stage_inv_fold_tau must be finite"),
        (st + on + ["--patch-size", "2"], "--lambda-stage-inv-fold > 0 needs --patch-size >= 3"),
    ]
    for k, (extra, msg) in enumerate(cases):
        run = tmp_path / ("bad%d" % k)
        res = _train(fine_export, run, "--steps", "1", *extra)
        assert res.returncode == 2 and msg in res.stderr, (extra, res.stderr[-2000:])
        assert "error:" in res.stderr
        assert not os.path.exists(str(run)), extra


def test_train_cli_stage_inverse_warnings(fine_export, stage1, tmp_path):
    """T-I11: form / tau / delta at weight 0 log one WARNING and train without the term; the barrier with the hinge
    default tau logs one WARNING and trains with it; the term alone silences the 'not regularised' WARNING."""
    st = _stage_args("single", init=stage1["nores"])
    run = tmp_path / "w0"
    res = _train(fine_export, run, "--steps", "1", "--val-every", "0", *st, "--stage-inv-fold-form", "barrier",
                 "--stage-inv-fold-tau", "0.3")
    _ok(res)
    assert res.stderr.count(INV_NO_EFFECT) == 1 and "inverse stage fold term:" not in res.stderr
    assert not any(k in _records(run, "train")[0] for k in INV_TRAIN_KEYS)
    run = tmp_path / "barrier"
    res = _train(fine_export, run, "--steps", "1", "--val-every", "0", *st, "--lambda-stage-inv-fold", "1",
                 "--stage-inv-fold-form", "barrier")
    _ok(res)
    assert res.stderr.count(INV_BARRIER_TAU) == 1 and INV_NO_EFFECT not in res.stderr
    assert res.stderr.count(INV_INFO % "weight 1, form barrier, tau 0.05, delta 0.02;") == 1
    assert all(k in _records(run, "train")[0] for k in INV_TRAIN_KEYS)
    run = tmp_path / "inv_only"
    res = _train(fine_export, run, "--steps", "1", "--val-every", "0", *st, "--lambda-smooth", "0", "--lambda-fold",
                 "0", "--lambda-stage-inv-fold", "1")
    _ok(res)
    assert "the stage displacement is not regularised" not in res.stderr
    rec = _records(run, "train")[0]
    assert "loss_smooth" not in rec and "loss_stage_inv_fold" in rec


def test_train_cli_stage_without_inverse_has_no_new_keys(fine_export, stage1, tmp_path):
    """T-I11: a stage run without the new flags logs none of the new train / val keys and no INFO line; its
    loss_config holds the 4 settings at their defaults."""
    run = tmp_path / "run"
    res = _train(fine_export, run, "--steps", "2", *STAGE_VAL, *_stage_args("single", init=stage1["nores"]))
    _ok(res)
    assert "inverse stage fold term" not in res.stderr and INV_NO_EFFECT not in res.stderr
    for r in _records(run, "train"):
        assert not any(k in r for k in INV_TRAIN_KEYS), sorted(r)
    for v in _records(run, "val"):
        assert not any(k.startswith("val/stage_fold") or k.startswith("val/stage_neardet")
                       or k.startswith("val/stage_inv") for k in v), sorted(v)
    c = _ck(run)["loss_config"]
    assert {k: c[k] for k in INV_LOSS_KEYS} == {"lambda_stage_inv_fold": 0.0, "stage_inv_fold_form": "hinge",
                                                 "stage_inv_fold_tau": 0.05, "stage_inv_fold_delta": 0.02}
    assert _config(run)["args"]["val_stage_folds"] is False


def test_train_cli_stage_diagnostic_validation(fine_export, stage1, tmp_path):
    """T-I11 / design 3.7 I0: a strict --init-from of a stage checkpoint with --val-at-start --max-steps-this-run 0
    --val-stage-folds exits 0 and writes one step-0 val record whose existing keys equal the source run's final
    val record (cpu, bitwise) plus the 4 stage fold keys."""
    src = tmp_path / "src"
    _ok(_train(fine_export, src, "--steps", "2", "--val-every", "2", "--val-subject-pairs",
               *_stage_args("single", init=stage1["nores"])))
    last = os.path.join(str(src), "ckpt", "last.pt")
    diag = tmp_path / "diag"
    res = _train(fine_export, diag, "--steps", "2", "--val-every", "2", "--val-subject-pairs", "--val-at-start",
                 "--max-steps-this-run", "0", "--val-stage-folds", *_stage_args("single", init=last))
    _ok(res)
    assert "(strict): " in res.stderr and " 0 fresh" in res.stderr, res.stderr[-3000:]
    (rec,) = _records(diag, "val")
    ref = _records(src, "val")[-1]
    assert rec["step"] == 0 and ref["step"] == 2
    keys = [k for k in ref if k.startswith("val/")]
    assert keys and set(rec) >= set(keys) | {"val/" + m for m in INV_VAL_KEYS}
    for k in keys:
        assert rec[k] == ref[k] or (math.isnan(rec[k]) and math.isnan(ref[k])), (k, rec[k], ref[k])
    assert not any("val/" + m in ref for m in INV_VAL_KEYS)
    assert _records(diag, "train") == [] and _ck(diag)["step"] == 0
    assert not os.path.exists(os.path.join(str(diag), "ckpt", "best.pt"))


# ------------------------------------------------------------------ composed stage fold term (stage-composed-fold T-C11)
CF_KEYS = ("loss_stage_composed_fold", "stage_composed_fold_frac", "stage_composed_neardet_frac",
           "stage_composed_inv_fold_frac", "stage_composed_coverage", "stage_composed_det_points")
CF_TRAIN_KEYS = CF_KEYS + ("stage_inv_reach_mm", "stage_inv_reach_over_frac")
CF_DEFAULTS = {"lambda_stage_composed_fold": 0.0, "stage_composed_fold_map": "pair", "stage_composed_fold_form": "hinge",
               "stage_composed_fold_tau": 0.05, "stage_composed_fold_delta": 0.02, "stage_composed_fold_pairs": 16,
               "stage_composed_fold_patch_size": 5, "stage_composed_fold_guard": 3, "stage_composed_fold_chunk": 4}
# tau 1.5: the hinge acts at (nearly) every counted point of the tiny runs, so the term trains; guard 2 gives a usable
# 7^3 block of the 5^3 patches (margin 3), so the default 5^3 target lattices fit
CF_BASE = ["--lambda-stage-composed-fold", "10", "--stage-composed-fold-tau", "1.5", "--stage-composed-fold-pairs", "3",
           "--stage-composed-fold-guard", "2", "--stage-composed-fold-chunk", "2"]
CF_FLAGS = {"pair": CF_BASE, "inverse": CF_BASE + ["--stage-composed-fold-map", "inverse"]}
CF_SETTINGS = dict(CF_DEFAULTS, lambda_stage_composed_fold=10.0, stage_composed_fold_tau=1.5, stage_composed_fold_pairs=3,
                   stage_composed_fold_guard=2, stage_composed_fold_chunk=2)
CF_INFO = ("composed stage fold term: map %s, weight 10, form hinge, tau 1.5; 3 pairs x 4 lattices of 5^3 in target "
           "space (1500 points, 324 det points per step), guard 2 (usable template block 7^3 of the 11^3 stage "
           "lattices), chunk 2")
CF_NO_EFFECT = ("--stage-composed-fold-map / -form / -tau / -delta / -pairs / -patch-size / -guard / -chunk have no "
                "effect with --lambda-stage-composed-fold 0")
CF_BARRIER_TAU = "--stage-composed-fold-form barrier with the hinge default --stage-composed-fold-tau 0.05"


@pytest.mark.parametrize("map_name", ["pair", "inverse"])
@pytest.mark.parametrize("name", ["single", "v2"])
def test_train_cli_stage_composed_fold(fine_export, stage1, tmp_path, name, map_name):
    """T-C11: stage runs with the term train, validate (with --val-subject-pairs at steps 0 and 2) and checkpoint; the
    train records carry the 6 term keys and the 2 inverse reach stats, config.json / last.pt / best.pt the 9
    LossConfig settings; one INFO line, no WARNING of the term."""
    run = tmp_path / "run"
    res = _train(fine_export, run, "--steps", "2", *STAGE_VAL, *_stage_args(name, init=stage1["nores"]),
                 *CF_FLAGS[map_name])
    _ok(res)
    assert res.stderr.count(CF_INFO % map_name) == 1, res.stderr[-3000:]
    assert CF_NO_EFFECT not in res.stderr and CF_BARRIER_TAU not in res.stderr
    assert "the stage displacement is not regularised" not in res.stderr
    tr = _records(run, "train")
    assert [r["step"] for r in tr] == [1, 2]
    for r in tr:
        assert r["nonfinite"] == 0 and r["stage_nonfinite"] == 0
        assert all(math.isfinite(r[k]) for k in CF_TRAIN_KEYS + ("loss_fold", "total")), r
        assert r["stage_composed_det_points"] >= 1 and 0 < r["stage_composed_coverage"] <= 1.0
        assert r["loss_stage_composed_fold"] > 0
        assert 0 <= r["stage_composed_fold_frac"] <= r["stage_composed_neardet_frac"] <= 1.0
        assert 0 <= r["stage_composed_inv_fold_frac"] <= 1.0
        if map_name == "inverse":
            assert r["stage_composed_inv_fold_frac"] == r["stage_composed_fold_frac"]
    val = _records(run, "val")
    assert [r["step"] for r in val] == [0, 2]
    for v in val:
        assert math.isfinite(v["val/spair_fold_pct"]) and math.isfinite(v["val/spair_fold_pct_coarse"])
        assert not any(k[4:] in CF_KEYS for k in v)
    for c in (_config(run)["loss_config"], _ck(run)["loss_config"], _ck(run, "best.pt")["loss_config"]):
        assert {k: c[k] for k in CF_DEFAULTS} == dict(CF_SETTINGS, stage_composed_fold_map=map_name)
    args = _config(run)["args"]
    assert args["lambda_stage_composed_fold"] == 10.0 and args["stage_composed_fold_map"] == map_name


@pytest.mark.parametrize("name", ["single", "v2"])
def test_train_stage_composed_resume_is_exact(fine_export, stage1, tmp_path, name):
    """T-C11: with the term (the default guard 3 and 3^3 lattices in the usable 5^3 block), --max-steps-this-run 2 then
    the same command == one uninterrupted 4-step run."""
    flags = ["--lambda-stage-composed-fold", "10", "--stage-composed-fold-tau", "1.5", "--stage-composed-fold-pairs", "3",
             "--stage-composed-fold-patch-size", "3"]
    args = ["--steps", "4", "--val-every", "0", "--ckpt-every", "100"] + _stage_args(name, init=stage1["nores"]) + flags
    a, b = tmp_path / "a", tmp_path / "b"
    _ok(_train(fine_export, a, *args, "--max-steps-this-run", "2"))
    assert _ck(a)["step"] == 2
    _ok(_train(fine_export, a, *args))
    _ok(_train(fine_export, b, *args))
    ra, rb = _records(a, "train"), _records(b, "train")
    assert [r["step"] for r in ra] == [r["step"] for r in rb] == [1, 2, 3, 4]
    for x, y in zip(ra, rb):
        for k in ("total", "stage_disp_mm") + CF_TRAIN_KEYS:
            assert x[k] == pytest.approx(y[k], rel=1e-5, abs=1e-7), k
        assert x["lr"] == pytest.approx(y["lr"], rel=1e-9)
    assert any(r["stage_composed_det_points"] > 0 for r in ra)
    sa, sb = _ck(a), _ck(b)
    for k in sa["model"]:
        assert torch.allclose(sa["model"][k], sb["model"][k], rtol=1e-5, atol=1e-6), k
    assert sa["loss_config"]["stage_composed_fold_patch_size"] == 3 and sa["loss_config"]["stage_composed_fold_guard"] == 3


def test_train_cli_stage_composed_startup_errors(fine_export, stage1, tmp_path):
    """T-C11 / design 7: every rule of the composed term exits 2 with its message and leaves no run directory."""
    st = _stage_args("single", init=stage1["nores"])
    on = ["--lambda-stage-composed-fold", "1", "--stage-composed-fold-pairs", "3", "--stage-composed-fold-patch-size", "3"]
    cases = [
        (NORES + on, "--lambda-stage-composed-fold / --stage-composed-fold-pairs / --stage-composed-fold-patch-size are "
                     "only for --implicit-stage 1"),
        (NORES + ["--stage-composed-fold-map", "inverse", "--stage-composed-fold-guard", "2"],
         "--stage-composed-fold-map / --stage-composed-fold-guard are only for --implicit-stage 1"),
        (NORES + ["--stage-composed-fold-chunk", "8"], "--stage-composed-fold-chunk is only for --implicit-stage 1"),
        (st + ["--lambda-stage-composed-fold", "-1"], "loss weights must be >= 0"),
        (st + ["--lambda-stage-composed-fold", "nan"], "lambda_stage_composed_fold must be finite"),
        (st + on + ["--stage-composed-fold-map", "both"], "stage_composed_fold_map must be one of"),
        (st + on + ["--stage-composed-fold-form", "bogus"], "stage_composed_fold_form must be one of"),
        (st + on + ["--stage-composed-fold-form", "barrier", "--stage-composed-fold-tau", "0.3",
                    "--stage-composed-fold-delta", "0.3"],
         "needs 0 < stage_composed_fold_delta < stage_composed_fold_tau"),
        (st + on + ["--stage-composed-fold-form", "barrier", "--stage-composed-fold-tau", "0"],
         "needs stage_composed_fold_tau > 0"),
        (st + on + ["--stage-composed-fold-tau", "nan"], "stage_composed_fold_tau must be finite"),
        (st + on + ["--stage-composed-fold-pairs", "0"], "stage_composed_fold_pairs must be an int >= 1"),
        (st + on[:4] + ["--stage-composed-fold-patch-size", "2"], "stage_composed_fold_patch_size must be an int >= 3"),
        (st + on + ["--stage-composed-fold-guard", "1"], "stage_composed_fold_guard must be an int >= 2"),
        (st + on + ["--stage-composed-fold-chunk", "0"], "stage_composed_fold_chunk must be an int >= 1"),
        (_stage_args("single", mode="all", init=stage1["nores"]) + on,
         "--lambda-stage-composed-fold > 0 needs --stage-train stage (mode all would need gradients through the coarse "
         "inverse)"),
        (st + on + ["--group-size", "1", "--stage-composed-fold-pairs", "1"],
         "--lambda-stage-composed-fold > 0 needs --group-size >= 2, got 1"),
        (st + on + ["--stage-composed-fold-pairs", "4"], "--stage-composed-fold-pairs 4 exceeds --group-size 3"),
        (st + on + ["--stage-composed-fold-guard", "4"], "--stage-composed-fold-guard 4 exceeds --stage-margin 3"),
        (st + on[:4], "--stage-composed-fold-patch-size 5 does not fit the usable template block 5^3 (--patch-size 5 + "
                      "2 x (--stage-margin 3 - --stage-composed-fold-guard 3); needs <= 4)"),
        (st + on + ["--stage-composed-fold-map", "inverse", "--stage-margin", "2"],
         "--stage-composed-fold-guard 3 exceeds --stage-margin 2"),
    ]
    for k, (extra, msg) in enumerate(cases):
        run = tmp_path / ("bad%d" % k)
        res = _train(fine_export, run, "--steps", "1", *extra)
        assert res.returncode == 2 and msg in res.stderr, (extra, res.stderr[-2000:])
        assert "error:" in res.stderr
        assert not os.path.exists(str(run)), extra


def test_train_cli_stage_composed_warnings(fine_export, stage1, tmp_path):
    """T-C11: the settings at weight 0 log one WARNING and train without the term; the barrier with the hinge default
    tau logs one WARNING and trains with it; the composed term alone silences the 'not regularised' WARNING."""
    st = _stage_args("single", init=stage1["nores"])
    run = tmp_path / "w0"
    res = _train(fine_export, run, "--steps", "1", "--val-every", "0", *st, "--stage-composed-fold-map", "inverse",
                 "--stage-composed-fold-tau", "0.3", "--stage-composed-fold-guard", "2")
    _ok(res)
    assert res.stderr.count(CF_NO_EFFECT) == 1 and "composed stage fold term:" not in res.stderr
    assert not any(k in _records(run, "train")[0] for k in CF_TRAIN_KEYS)
    run = tmp_path / "barrier"
    res = _train(fine_export, run, "--steps", "1", "--val-every", "0", *st, "--lambda-stage-composed-fold", "1",
                 "--stage-composed-fold-form", "barrier", "--stage-composed-fold-patch-size", "3",
                 "--stage-composed-fold-pairs", "3")
    _ok(res)
    assert res.stderr.count(CF_BARRIER_TAU) == 1 and CF_NO_EFFECT not in res.stderr
    assert res.stderr.count("composed stage fold term: map pair, weight 1, form barrier, tau 0.05, delta 0.02; 3 pairs "
                            "x 4 lattices of 3^3 in target space (324 points, 12 det points per step), guard 3 (usable "
                            "template block 5^3 of the 11^3 stage lattices), chunk 4") == 1, res.stderr[-3000:]
    assert all(k in _records(run, "train")[0] for k in CF_TRAIN_KEYS)
    run = tmp_path / "cf_only"
    res = _train(fine_export, run, "--steps", "1", "--val-every", "0", *st, "--lambda-smooth", "0", "--lambda-fold",
                 "0", *CF_FLAGS["pair"])
    _ok(res)
    assert "the stage displacement is not regularised" not in res.stderr
    rec = _records(run, "train")[0]
    assert "loss_smooth" not in rec and "loss_stage_composed_fold" in rec


def test_train_cli_stage_without_composed_has_no_new_keys(fine_export, stage1, tmp_path):
    """T-C11: a stage run without the new flags logs none of the new train keys (and no inverse reach stats) and no
    INFO line; its loss_config holds the 9 settings at their defaults."""
    run = tmp_path / "run"
    res = _train(fine_export, run, "--steps", "2", *STAGE_VAL, *_stage_args("single", init=stage1["nores"]))
    _ok(res)
    assert "composed stage fold term" not in res.stderr and CF_NO_EFFECT not in res.stderr
    for r in _records(run, "train"):
        assert not any(k in r for k in CF_TRAIN_KEYS), sorted(r)
    c = _ck(run)["loss_config"]
    assert {k: c[k] for k in CF_DEFAULTS} == CF_DEFAULTS
    assert {k: _config(run)["args"][k] for k in CF_DEFAULTS} == CF_DEFAULTS


def test_train_cli_stage_composed_predict_seam(fine_export, stage1, tmp_path):
    """T-C11 seam: the predict CLI of a last.pt trained with the term (--recenter 2 --svf-integration-grid fine) exits 0
    with a stage record (a checkpoint trained with the term is an ordinary stage checkpoint)."""
    from inrgroup.synthetic import write_processed
    run = tmp_path / "run"
    _ok(_train(fine_export, run, "--steps", "2", "--val-every", "0", *_stage_args("v2", init=stage1["nores"]),
               *CF_FLAGS["pair"]))
    processed = str(tmp_path / "processed")
    write_processed(processed, 3, SHAPE, seed=5)
    out = str(tmp_path / "pred")
    cmd = [sys.executable, "-m", "inrgroup.predict", "--checkpoint", os.path.join(str(run), "ckpt", "last.pt"),
           "--processed-dir", processed, "--out", out, "--device", "cpu", "--recenter", "2",
           "--svf-integration-grid", "fine"]
    res = subprocess.run(cmd, cwd=REPO, capture_output=True, text=True, timeout=600)
    _ok(res)
    with open(os.path.join(out, "predict.json")) as f:
        done = json.load(f)
    assert done["stage"] is not None and done["stage"]["nonfinite"] == 0


# ------------------------------------------------------------------ pass-2 features (stage-pass2-features AC 1, 7-11)
P2 = ["--stage-features", "pass2"]
P2_VAL = ["--val-every", "2", "--val-subject-pairs", "--val-parcels", "synthfine", "--val-stage-folds",
          "--val-at-start"]


def _stage_info(stderr):
    """The startup INFO line of the implicit stage."""
    return [l for l in stderr.splitlines() if "implicit stage: context" in l][0]


@pytest.mark.parametrize("context,mode", [("aligned", "stage"), ("same_voxel", "stage"), ("none", "stage"),
                                          ("aligned", "all")])
def test_train_cli_stage_pass2(fine_export, stage1, tmp_path, context, mode):
    """AC 7: V2 pass-2 stage runs train, validate at steps 0 and 2 (every key of metric_names(True, True) with the
    suffixes '', _identity, _coarse and _pass1, the 2 stage keys and the 4 stage fold keys, all finite) and checkpoint
    with stage_features pass2 in config.json (model_config, args), last.pt and best.pt; the INFO line names the
    features; the init line lists only encoder.heads.* / stage.* as fresh; mode stage keeps every coarse tensor."""
    from inrgroup.validate import metric_names
    run = tmp_path / "run"
    res = _train(fine_export, run, "--steps", "2", *P2_VAL, *_stage_args("v2", context, mode, stage1["nores"]), *P2)
    _ok(res)
    info = _stage_info(res.stderr)
    want = "implicit stage: context %s, steps 7, features pass2, cond_dim %d" % (context, 24 if context == "none" else 48)
    assert want in info and ("train %s;" % mode) in info, info
    fresh = _fresh_names(res.stderr)
    assert fresh and all(k.startswith(STAGE_PREFIXES) for k in fresh), fresh
    tr = _records(run, "train")
    assert [r["step"] for r in tr] == [1, 2]
    for r in tr:
        assert r["nonfinite"] == 0 and r["stage_nonfinite"] == 0 and r["prewarp_nonfinite"] == 0
        assert all(math.isfinite(r[k]) for k in STAGE_TRAIN_KEYS + ("loss_smooth", "loss_fold", "total", "pass1_disp_mm",
                                                                    "pass2_disp_mm"))
    val = _records(run, "val")
    assert [r["step"] for r in val] == [0, 2]
    names = metric_names(subject_pairs=True, parcels=True)
    for v in val:
        for m in names:
            for s in ("", "_identity", "_coarse", "_pass1"):
                assert math.isfinite(v["val/%s%s" % (m, s)]), m + s
        for k in ("stage_disp_mm", "stage_lattice_err_mm") + INV_VAL_KEYS:
            assert math.isfinite(v["val/" + k]), k
        assert v["val/stage_lattice_err_mm"] <= 1e-3
    assert val[0]["val/stage_disp_mm"] == 0.0 and all(val[0]["val/" + m] == 0.0 for m in INV_VAL_KEYS)
    if mode == "stage":                                                 # frozen coarse model: same coarse keys
        assert all(val[0]["val/%s_coarse" % m] == val[1]["val/%s_coarse" % m] for m in names)
    ck, best, cfg = _ck(run), _ck(run, "best.pt"), _config(run)
    for mc in (ck["model_config"], best["model_config"], cfg["model_config"]):
        assert mc["stage_features"] == "pass2" and mc["stage_context"] == context
    assert cfg["args"]["stage_features"] == "pass2" and ck["args"]["stage_features"] == "pass2"
    assert ck["cascade"]["passes"] == 2 and ck["stage"]["train"] == mode
    src = compat.torch_load(stage1["nores"])["model"]
    assert set(ck["model"]) == set(src) | set(fresh)
    coarse_same = [torch.equal(ck["model"][k], src[k]) for k in src]
    assert all(coarse_same) if mode == "stage" else not all(coarse_same)


def test_train_stage_pass2_resume_is_exact(fine_export, stage1, tmp_path):
    """AC 8: --max-steps-this-run 2 then the same command == one uninterrupted 4-step run; a resume with
    --stage-features pass1 or without the flag exits 2 with both configs printed and leaves last.pt at step 2."""
    common = ["--val-every", "0", "--ckpt-every", "100"] + _stage_args("v2", init=stage1["nores"])
    args = ["--steps", "4"] + common + P2
    a, b = tmp_path / "a", tmp_path / "b"
    _ok(_train(fine_export, a, *args, "--max-steps-this-run", "2"))
    assert _ck(a)["step"] == 2 and _ck(a)["model_config"]["stage_features"] == "pass2"
    for flags in (["--stage-features", "pass1"], []):
        res = _train(fine_export, a, "--steps", "4", *common, *flags)
        assert res.returncode == 2 and "ModelConfig of" in res.stderr, (flags, res.stderr[-2000:])
        assert "differs from this command" in res.stderr
        assert '"stage_features": "pass2"' in res.stderr and '"stage_features": "pass1"' in res.stderr
        assert _ck(a)["step"] == 2
    _ok(_train(fine_export, a, *args))
    _ok(_train(fine_export, b, *args))
    ra, rb = _records(a, "train"), _records(b, "train")
    assert [r["step"] for r in ra] == [r["step"] for r in rb] == [1, 2, 3, 4]
    for x, y in zip(ra, rb):
        for k in ("total", "stage_disp_mm", "loss_smooth"):
            assert x[k] == pytest.approx(y[k], rel=1e-5, abs=1e-7), k
        assert x["lr"] == pytest.approx(y["lr"], rel=1e-9)
    sa, sb = _ck(a), _ck(b)
    for k in sa["model"]:
        assert torch.allclose(sa["model"][k], sb["model"][k], rtol=1e-5, atol=1e-6), k
    assert sa["step"] == sb["step"] == 4
    assert sa["model_config"]["stage_features"] == sb["model_config"]["stage_features"] == "pass2"


def test_train_cli_stage_pass2_startup_errors(fine_export, stage1, tmp_path):
    """AC 9 (design 4.2): every startup error of --stage-features exits 2 with its message and leaves no run
    directory."""
    nores = stage1["nores"]
    v2 = _stage_args("v2", init=nores)
    single = _stage_args("single", init=nores)
    cases = [
        (NORES + P2, "--stage-features is only for --implicit-stage 1"),
        (NORES + ["--cascade", "recursive", "--stage-features", "pass1"], "--stage-features is only for --implicit-stage 1"),
        (v2 + ["--stage-features", "pass3"], "invalid choice"),
        (single + P2, "--stage-features pass2 needs --cascade recursive (the stage reads pass 2 of the recursive "
                      "cascade; got --cascade none)"),
        (single + ["--cascade", "frozen", "--stage1-checkpoint", nores] + P2,
         "--cascade frozen does not support implicit-stage"),
        (_stage_args("v2", mode="all", init=nores) + ["--recursive-grad", "detach"] + P2,
         "--stage-train all needs --recursive-grad full (joint stage training is supported with full gradients only)"),
        (v2 + P2 + ["--lambda-pair-fold", "1"], "--lambda-pair-fold does not support implicit-stage"),
        ([a for a in v2 if a not in ("--init-from", nores)] + P2, "--stage-train stage needs --init-from"),
    ]
    for k, (extra, msg) in enumerate(cases):
        run = tmp_path / ("bad%d" % k)
        res = _train(fine_export, run, "--steps", "1", *extra)
        assert res.returncode == 2 and msg in res.stderr, (extra, res.stderr[-2000:])
        assert "error:" in res.stderr
        assert not os.path.exists(str(run)), extra


@pytest.mark.parametrize("term", ["inverse", "composed"])
def test_train_cli_stage_pass2_with_stage_terms(fine_export, stage1, tmp_path, term):
    """AC 10: V2 pass-2 runs with the inverse stage fold term (hinge 10 at tau 1.5) or the composed stage fold term
    (pair map, CF_FLAGS) exit 0 with the term's INFO line and train keys finite; validation with subject pairs."""
    if term == "inverse":
        flags, keys, info = INV_FORMS["hinge"][0], INV_TRAIN_KEYS, INV_INFO % INV_FORMS["hinge"][2]
    else:
        flags, keys, info = CF_FLAGS["pair"], CF_TRAIN_KEYS, CF_INFO % "pair"
    run = tmp_path / "run"
    res = _train(fine_export, run, "--steps", "2", *STAGE_VAL, *_stage_args("v2", init=stage1["nores"]), *P2, *flags)
    _ok(res)
    assert "features pass2" in _stage_info(res.stderr)
    assert res.stderr.count(info) == 1, res.stderr[-3000:]
    tr = _records(run, "train")
    assert [r["step"] for r in tr] == [1, 2]
    for r in tr:
        assert r["nonfinite"] == 0 and r["stage_nonfinite"] == 0
        assert all(math.isfinite(r[k]) for k in keys + ("loss_fold", "total")), r
    val = _records(run, "val")
    assert [r["step"] for r in val] == [0, 2]
    for v in val:
        assert math.isfinite(v["val/spair_fold_pct"]) and math.isfinite(v["val/spair_fold_pct_coarse"])
    assert _ck(run)["model_config"]["stage_features"] == "pass2"


def test_train_cli_stage_default_features_and_old_checkpoint(fine_export, stage1, tmp_path):
    """AC 1 / AC 2: a stage run without the flag records stage_features pass1 (args None, INFO 'features pass1'); a
    last.pt whose model_config lacks the key (written before the field) resumes (exit 0) and predicts (exit 0,
    predict.json model_config.stage_features pass1, the stage record)."""
    from inrgroup.synthetic import write_processed
    run = tmp_path / "run"
    args = ["--steps", "3", "--val-every", "0"] + _stage_args("v2", init=stage1["nores"])
    res = _train(fine_export, run, *args, "--max-steps-this-run", "2")
    _ok(res)
    assert "steps 7, features pass1, cond_dim 48" in _stage_info(res.stderr)
    cfg = _config(run)
    assert cfg["model_config"]["stage_features"] == "pass1" and cfg["args"]["stage_features"] is None
    last = os.path.join(str(run), "ckpt", "last.pt")
    ck = compat.torch_load(last)
    assert ck["model_config"]["stage_features"] == "pass1" and ck["step"] == 2
    del ck["model_config"]["stage_features"]
    torch.save(ck, last)
    res = _train(fine_export, run, *args)
    _ok(res)
    assert "resumed from" in res.stderr and _ck(run)["step"] == 3
    ck = _ck(run)
    assert ck["model_config"]["stage_features"] == "pass1"
    del ck["model_config"]["stage_features"]
    old = str(tmp_path / "old_last.pt")
    torch.save(ck, old)
    processed = str(tmp_path / "processed")
    write_processed(processed, 3, SHAPE, seed=5)
    out = str(tmp_path / "pred")
    cmd = [sys.executable, "-m", "inrgroup.predict", "--checkpoint", old, "--processed-dir", processed, "--out", out,
           "--device", "cpu"]
    res = subprocess.run(cmd, cwd=REPO, capture_output=True, text=True, timeout=600)
    _ok(res)
    assert "features pass1" in res.stderr
    with open(os.path.join(out, "predict.json")) as f:
        done = json.load(f)
    assert done["model_config"]["stage_features"] == "pass1" and done["stage"]["nonfinite"] == 0
    assert done["cascade"]["passes"] == 2


def test_train_cli_stage_pass2_predict_seam(fine_export, stage1, tmp_path):
    """AC 11 seam (the VT chain): the predict CLI of a V2 pass-2 last.pt with --recenter 2 --svf-integration-grid fine
    --store-device cpu exits 0 with a stage record (0 non-finite), model_config.stage_features pass2, 2 cascade
    passes and re-centring ok."""
    from inrgroup.synthetic import write_processed
    run = tmp_path / "run"
    _ok(_train(fine_export, run, "--steps", "2", "--val-every", "0", *_stage_args("v2", init=stage1["nores"]), *P2))
    processed = str(tmp_path / "processed")
    write_processed(processed, 3, SHAPE, seed=5)
    out = str(tmp_path / "pred")
    cmd = [sys.executable, "-m", "inrgroup.predict", "--checkpoint", os.path.join(str(run), "ckpt", "last.pt"),
           "--processed-dir", processed, "--out", out, "--device", "cpu", "--recenter", "2",
           "--svf-integration-grid", "fine", "--store-device", "cpu"]
    res = subprocess.run(cmd, cwd=REPO, capture_output=True, text=True, timeout=600)
    _ok(res)
    assert "implicit stage: context aligned, steps 7, features pass2, train stage" in res.stderr
    with open(os.path.join(out, "predict.json")) as f:
        done = json.load(f)
    assert done["stage"] is not None and done["stage"]["nonfinite"] == 0 and done["stage"]["train"] == "stage"
    assert done["model_config"]["stage_features"] == "pass2" and done["cascade"]["passes"] == 2
    assert done["recenter"]["status"] == "ok" and done["nonfinite"] == {"fwd": 0, "inv": 0}
    assert done["store_device"] == "cpu" and done["svf_integration"]["grid"] == "fine"
