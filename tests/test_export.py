"""Export in the MultiMorph layout, checked by the sibling project's own evaluator (design 12)."""
import json
import math
import os
import subprocess
import sys
import types

import nibabel as nib
import numpy as np
import pytest
import torch

from inrgroup import compat
from inrgroup import fields as FL
from inrgroup import predict as PR
from inrgroup import recenter as RC
from inrgroup import svf
from inrgroup import stage as STG
from inrgroup.cascade import CascadeConfig, FrozenStage, load_runtime
from inrgroup.coords import Grid, coarse_shape, mm_to_norm, sample_features, sample_features_points, voxel_center_points
from inrgroup.dataio import find_subjects
from inrgroup.deformation import DeformationModel, SVFCoarse
from inrgroup.encoder import GroupFeatures
from inrgroup.evaluator import CONVENTION_FLAGS, field_templates, find_bgr_repo, run_evaluator
from inrgroup.model import ModelConfig, build_model
from inrgroup.predict import ExportOptions, export_group, first_pass, load_group
from inrgroup.synthetic import write_processed

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SHAPE = (32, 40, 36)
GRID = Grid(SHAPE, 1.0)
N = 4
TRANSLATIONS = ((2.0, 0.0, 0.0), (-2.0, 0.0, 0.0), (0.0, 2.0, 0.0), (0.0, -2.0, 0.0))   # voxels = mm
SINE_SIGN = (1.0, -1.0, -1.0, 1.0)
SINE_AMP = 0.5
WAVELENGTH = 16.0
RESULT_LINE = "RESULT: use  --components xyz --signs +++ --units mm"
EVAL_TIMEOUT = 900


def _bgr():
    repo = find_bgr_repo()
    if repo is None:
        pytest.skip("sibling evaluator (brain-group-rad/evaluation/evaluate.py) not found; set BGR_REPO")
    return repo


def analytic_disp(x):
    """Centered displacements d_i(x) [N, K, 3] mm: translations t_i - mean(t) plus a smooth sinusoid
    of amplitude 0.5 mm with signs summing to zero over the group."""
    t = torch.tensor(TRANSLATIONS, dtype=x.dtype, device=x.device)
    t = t - t.mean(0, keepdim=True)
    k = 2.0 * np.pi / WAVELENGTH
    w = torch.stack([torch.sin(k * x[:, 1]), torch.sin(k * x[:, 2]), torch.sin(k * x[:, 0])], -1) * SINE_AMP
    c = torch.tensor(SINE_SIGN, dtype=x.dtype, device=x.device)
    c = c - c.mean()
    return t[:, None, :] + c[:, None, None] * w[None]


class StubMaps(DeformationModel):
    """Known maps T_i(x) = x + d_i(x) (ignores the features)."""
    name = "stub"
    exact_center = True

    def maps(self, feats, x_mm, subject_chunk=None):
        return x_mm + analytic_disp(x_mm)


def _stub_feats():
    return GroupFeatures([torch.zeros(N, 1, 1, 1, 1)], [torch.zeros(1, 1, 1, 1, 1)], (1,))


@pytest.fixture(scope="module")
def processed(tmp_path_factory):
    root = str(tmp_path_factory.mktemp("processed"))
    write_processed(root, N, SHAPE, seed=5)
    return root


def _ok(res, what):
    assert res.returncode == 0, "%s failed (%d):\n%s\n%s" % (what, res.returncode, res.stdout[-4000:],
                                                                 res.stderr[-4000:])


def _expected_files(subjects):
    names = {"atlas.nii.gz", "atlas_seg.nii.gz", "predict.json"}
    for s in subjects:
        names.update("%s_%s.nii.gz" % (s["dir"], k) for k in ("fwd", "inv", "moved", "moved_seg"))
    return names


def _eval_run(bgr, processed, out, res_dir, method, cwd, pairs="all"):
    fwd, inv, _ = field_templates(out)
    argv = ["run", "--processed-dir", processed, "--method", method, "--fwd", fwd, "--inv", inv,
            "--atlas", os.path.join(out, "atlas.nii.gz"), "--atlas-seg", os.path.join(out, "atlas_seg.nii.gz")]
    argv += CONVENTION_FLAGS + ["--pairs", pairs, "--out", res_dir]
    res = run_evaluator(argv, bgr, cwd=cwd, timeout=EVAL_TIMEOUT)
    _ok(res, "evaluator run")
    with open(os.path.join(res_dir, "summary.json")) as f:
        return json.load(f)


def test_export_stub_accepted_by_evaluator(processed, tmp_path, device):
    bgr = _bgr()
    subjects = find_subjects(processed)
    images, labels, affine = load_group(subjects, SHAPE, 1.0)
    out = str(tmp_path / "out")
    opt = ExportOptions(point_chunk=7000, subject_chunk=3, device=str(device))
    rec = export_group(StubMaps(), _stub_feats(), subjects, images, labels, affine, GRID, out, opt,
                       meta={"checkpoint": "stub"})
    assert set(os.listdir(out)) == _expected_files(subjects)
    # The written forward fields are the analytic displacements at the voxel centers.
    x = voxel_center_points(GRID, dtype=torch.float64)
    ref = analytic_disp(x).reshape((N,) + SHAPE + (3,)).numpy()
    for i, s in enumerate(subjects):
        img = nib.load(os.path.join(out, s["dir"] + "_fwd.nii.gz"))
        assert np.allclose(img.affine, affine)
        fwd = np.asanyarray(img.dataobj)
        assert fwd.dtype == np.float32 and fwd.shape == SHAPE + (3,)
        assert np.max(np.abs(fwd - ref[i])) < 1e-5
        seg = np.asanyarray(nib.load(os.path.join(out, s["dir"] + "_moved_seg.nii.gz")).dataobj)
        assert seg.dtype == np.int32
    with open(os.path.join(out, "predict.json")) as f:
        done = json.load(f)
    assert done["convention"] == "--components xyz --signs +++ --units mm" and done["n"] == N
    assert done["checkpoint"] == "stub" and done["nonfinite"] == {"fwd": 0, "inv": 0}
    summ = rec["inverse"]["summary"]
    assert summ["n_not_converged"] == 0 and summ["residual_max_mm"] < 1e-2
    assert set(done["timing_s"]) >= {"dense_maps_s", "inverse_s", "warp_s", "atlas_s", "write_s"}

    fwd_t, inv_t, moved_t = field_templates(out)
    res = run_evaluator(["check-convention", "--processed-dir", processed, "--fwd", fwd_t, "--inv", inv_t,
                         "--moved", moved_t, "--n-subjects", "2"], bgr, cwd=str(tmp_path), timeout=EVAL_TIMEOUT)
    _ok(res, "check-convention")
    assert RESULT_LINE in [ln.strip() for ln in res.stdout.splitlines()], res.stdout

    summary = _eval_run(bgr, processed, out, str(tmp_path / "eval"), "stub", str(tmp_path))
    assert summary["n_subjects"] == N and summary["n_pairs"] == N * (N - 1)
    assert summary["group"]["centrality_mean_mm"] < 1e-3
    assert summary["subject_metrics"]["inv_err_inv_mm"]["mean"] < 0.01
    assert summary["subject_metrics"]["inv_err_fwd_mm"]["mean"] < 0.05


def _small_checkpoint(path, grid_shape):
    cfg = ModelConfig(grid_shape=grid_shape, enc_widths=(8, 16, 16), feature_scales=(2, 4, 8), feature_dim=8,
                      hidden=16, layers=2)
    torch.manual_seed(0)
    model = build_model(cfg).eval()
    out = model.deformation.decoder.out
    with torch.no_grad():
        out.weight.copy_(torch.randn(out.weight.shape, generator=torch.Generator().manual_seed(1)))
        images = torch.rand((3, 1) + tuple(grid_shape), generator=torch.Generator().manual_seed(2))
        feats = model.encode(images)
        x = torch.randn(2000, 3) * 8.0
        dmax = float((model.maps(feats, x) - x).abs().max())
        out.weight.mul_(0.6 / max(dmax, 1e-8))         # fields non-zero but small (~0.6 mm)
    torch.save({"model": model.state_dict(), "model_config": cfg.to_dict(), "step": 7}, path)


def _small_svf_checkpoint(path, grid_shape, coarse_mm=0.5, residual_mm=0.2):
    """svf_coarse checkpoint whose coarse displacement and residual reach ~coarse_mm / ~residual_mm
    on a random group (velocity head and residual output layer perturbed, then rescaled)."""
    cfg = ModelConfig(grid_shape=grid_shape, enc_widths=(8, 16, 16), feature_scales=(2, 4, 8), feature_dim=8,
                      hidden=16, layers=2, deformation="svf_coarse", svf_factor=2, svf_steps=7, svf_residual=True)
    torch.manual_seed(0)
    model = build_model(cfg).eval()
    vel, out = model.encoder.vel_head.conv, model.deformation.decoder.out
    with torch.no_grad():
        vel.weight.copy_(torch.randn(vel.weight.shape, generator=torch.Generator().manual_seed(3)))
        out.weight.copy_(torch.randn(out.weight.shape, generator=torch.Generator().manual_seed(1)))
        images = torch.rand((3, 1) + tuple(grid_shape), generator=torch.Generator().manual_seed(2))
        feats = model.encode(images)
        vel.weight.mul_(coarse_mm / max(float(feats.velocity.abs().max()), 1e-8))
        feats = model.encode(images)
        x = torch.randn(2000, 3) * 8.0
        rmax = float(model.maps_parts(feats, x).reg_disp.abs().max())
        out.weight.mul_(residual_mm / max(rmax, 1e-8))
    torch.save({"model": model.state_dict(), "model_config": cfg.to_dict(), "step": 5}, path)


def test_predict_cli_svf_coarse(processed, tmp_path):
    """predict on an svf_coarse checkpoint: the composed inverse (id + r)^-1 o exp(-v_i), predict.json
    records, and the sibling evaluator's convention check and run accept the output."""
    bgr = _bgr()
    ck = str(tmp_path / "svf.pt")
    _small_svf_checkpoint(ck, SHAPE)
    out = str(tmp_path / "pred_svf")
    res = _predict(["--checkpoint", ck, "--processed-dir", processed, "--out", out, "--device", "cpu",
                    "--store-device", "cpu", "--encoder-chunk", "3", "--point-chunk", "20000",
                    "--subject-chunk", "3"])
    _ok(res, "predict svf_coarse")
    subjects = find_subjects(processed)
    assert set(os.listdir(out)) == _expected_files(subjects)
    with open(os.path.join(out, "predict.json")) as f:
        done = json.load(f)
    assert done["deformation"] == "svf_coarse" and done["model_config"]["deformation"] == "svf_coarse"
    per = done["inverse"]["per_subject"]
    assert len(per) == N and all(p["residual_inverse_iters"] >= 1 and p["converged"] for p in per)
    summ = done["inverse"]["summary"]
    print("\nsvf predict: inverse residual mean %.4g / max %.4g mm" % (summ["residual_mean_mm"],
                                                                         summ["residual_max_mm"]))
    assert summ["residual_max_mm"] < 0.05 and done["nonfinite"] == {"fwd": 0, "inv": 0}
    fwd = np.asanyarray(nib.load(os.path.join(out, subjects[0]["dir"] + "_fwd.nii.gz")).dataobj)
    assert 0.2 < float(np.abs(fwd).max()) < 2.0

    # Convention check. Its RESULT line needs an NCC margin of 0.002 over the role-swapped, sign-flipped
    # reading (inv taken as -fwd), which differs from the right one only at second order in the field
    # (|fwd| |grad fwd|): fields this small (needed for the inverse bound above) stay AMBIGUOUS (exit 2),
    # as would the small centered_disp checkpoint. Measured: up to 1.1 mm random svf fields still give
    # second 0.9996 vs best 1.0000. So the full-precision ranking (--out JSON) is checked instead: the
    # right convention reproduces the moved images exactly and must rank strictly first.
    fwd_t, inv_t, moved_t = field_templates(out)
    conv_json = str(tmp_path / "convention.json")
    res = run_evaluator(["check-convention", "--processed-dir", processed, "--fwd", fwd_t, "--inv", inv_t,
                         "--moved", moved_t, "--n-subjects", "2", "--out", conv_json], bgr, cwd=str(tmp_path),
                        timeout=EVAL_TIMEOUT)
    assert res.returncode in (0, 2), res.stdout[-3000:] + res.stderr[-3000:]
    with open(conv_json) as f:
        rank = json.load(f)["ranking"]
    best = {k: rank[0][k] for k in ("components", "signs", "units", "swap_roles")}
    assert best == {"components": "xyz", "signs": "+++", "units": "mm", "swap_roles": False}, rank[:3]
    assert rank[0]["ncc"] > 0.9999 and rank[0]["ncc"] > rank[1]["ncc"], rank[:3]
    summary = _eval_run(bgr, processed, out, str(tmp_path / "eval"), "inr_svf", str(tmp_path))
    assert summary["n_pairs"] == N * (N - 1)
    assert summary["subject_metrics"]["inv_err_inv_mm"]["mean"] < 0.05


def _predict(args, timeout=900):
    cmd = [sys.executable, "-m", "inrgroup.predict"] + [str(a) for a in args]
    return subprocess.run(cmd, cwd=REPO, capture_output=True, text=True, timeout=timeout)


def test_predict_cli_end_to_end(processed, tmp_path):
    bgr = _bgr()
    ck = str(tmp_path / "last.pt")
    _small_checkpoint(ck, SHAPE)
    out = str(tmp_path / "pred")
    base = ["--checkpoint", ck, "--processed-dir", processed, "--out", out, "--device", "cpu",
            "--store-device", "cpu", "--encoder-chunk", "3", "--point-chunk", "20000", "--subject-chunk", "3"]
    res = _predict(base)
    _ok(res, "predict")
    subjects = find_subjects(processed)
    assert set(os.listdir(out)) == _expected_files(subjects)
    with open(os.path.join(out, "predict.json")) as f:
        done = json.load(f)
    assert done["checkpoint_step"] == 7 and done["n"] == N
    assert done["model_config"]["grid_shape"] == list(SHAPE)
    assert done["inverse"]["summary"]["n_not_converged"] == 0
    fwd = np.asanyarray(nib.load(os.path.join(out, subjects[0]["dir"] + "_fwd.nii.gz")).dataobj)
    assert 0.05 < float(np.abs(fwd).max()) < 2.0

    summary = _eval_run(bgr, processed, out, str(tmp_path / "eval"), "inr_small", str(tmp_path))
    assert summary["n_pairs"] == N * (N - 1)
    assert summary["group"]["centrality_mean_mm"] < 1e-3
    assert summary["subject_metrics"]["inv_err_inv_mm"]["mean"] < 0.01

    # A rerun with predict.json present does no work; a grid mismatch exits 2.
    mtime = os.path.getmtime(os.path.join(out, "predict.json"))
    res = _predict(base)
    _ok(res, "predict rerun")
    assert os.path.getmtime(os.path.join(out, "predict.json")) == mtime
    ck2 = str(tmp_path / "other.pt")
    _small_checkpoint(ck2, (32, 40, 32))
    res = _predict(["--checkpoint", ck2, "--processed-dir", processed, "--out", str(tmp_path / "bad"),
                    "--device", "cpu"])
    assert res.returncode == 2, res.stderr[-2000:]
    assert "grid_shape" in res.stderr
    assert not os.path.exists(os.path.join(str(tmp_path / "bad"), "predict.json"))


# ------------------------------------------------------------------ re-centring and fine integration
COARSE = coarse_shape(SHAPE, 2)


def _group_velocity(amp_mm=3.0, wavelength_mm=32.0, seed=11):
    """Smooth, uncentred velocities [N, 3, X', Y', Z'] (mm) on the 2 mm grid of SHAPE: per component
    three plane waves in random directions with wavelengths ~``wavelength_mm`` (+-20 %), max |v| =
    ``amp_mm`` (min det J of the fields ~0.5, no folds). `_smooth_velocity` ties its wavelengths to
    the (small) grid; these are shorter, so the 2 mm upsampling error is visible against the 1 mm
    composition floor of the evaluator."""
    rng = np.random.default_rng(seed)
    p = np.indices(COARSE).astype(np.float64) * 2.0
    out = np.zeros((N, 3) + COARSE)
    for i in range(N):
        for c in range(3):
            f = np.zeros(COARSE)
            for _ in range(3):
                d = rng.normal(size=3)
                k = d / np.linalg.norm(d) * 2 * np.pi / (wavelength_mm * rng.uniform(0.8, 1.2))
                f += np.sin((k[:, None, None, None] * p).sum(0) + rng.uniform(0, 2 * np.pi))
            out[i, c] = f / np.abs(f).max() * amp_mm
    return torch.from_numpy(out).float()


def _svf_group_nores():
    deformation = SVFCoarse(None, GRID, 2, 7, residual=False).eval()
    return deformation, GroupFeatures([], [], (), velocity=_group_velocity(), velocity_factor=2)


def _svf_group_residual(images, residual_mm=0.2):
    cfg = ModelConfig(grid_shape=SHAPE, enc_widths=(8, 16, 16), feature_scales=(2, 4, 8), feature_dim=8,
                      hidden=16, layers=2, deformation="svf_coarse", svf_factor=2, svf_steps=7, svf_residual=True)
    torch.manual_seed(0)
    model = build_model(cfg).eval()
    out = model.deformation.decoder.out
    with torch.no_grad():
        out.weight.copy_(torch.randn(out.weight.shape, generator=torch.Generator().manual_seed(1)))
        enc = model.encode(torch.as_tensor(images)[:, None])
        feats = GroupFeatures(enc.grids, enc.means, enc.factors, velocity=_group_velocity(), velocity_factor=2)
        x = torch.randn(2000, 3) * 8.0
        rmax = float(model.maps_parts(feats, x).reg_disp.abs().max())
        out.weight.mul_(residual_mm / max(rmax, 1e-8))
    feats.cache.clear()
    return model.deformation, feats


def _convention_best(bgr, processed, out, tmp_path, name):
    fwd_t, inv_t, moved_t = field_templates(out)
    conv_json = str(tmp_path / ("convention_%s.json" % name))
    res = run_evaluator(["check-convention", "--processed-dir", processed, "--fwd", fwd_t, "--inv", inv_t,
                         "--moved", moved_t, "--n-subjects", "2", "--out", conv_json], bgr, cwd=str(tmp_path),
                        timeout=EVAL_TIMEOUT)
    assert res.returncode in (0, 2), res.stdout[-3000:] + res.stderr[-3000:]
    with open(conv_json) as f:
        rank = json.load(f)["ranking"]
    best = {k: rank[0][k] for k in ("components", "signs", "units", "swap_roles")}
    assert best == {"components": "xyz", "signs": "+++", "units": "mm", "swap_roles": False}, rank[:3]
    assert rank[0]["ncc"] > 0.9999 and rank[0]["ncc"] > rank[1]["ncc"], rank[:3]


def _template_eval(bgr, processed, out, tmp_path, name):
    s = _eval_run(bgr, processed, out, str(tmp_path / ("eval_" + name)), name, str(tmp_path), pairs="none")
    return {"centrality": s["group"]["centrality_mean_mm"], "centrality_max": s["group"]["centrality_max_mm"],
            "inv_fwd": s["subject_metrics"]["inv_err_fwd_mm"]["mean"],
            "inv_inv": s["subject_metrics"]["inv_err_inv_mm"]["mean"]}


def _niftis(out):
    return {f: np.asanyarray(nib.load(os.path.join(out, f)).dataobj) for f in sorted(os.listdir(out))
            if f.endswith(".nii.gz")}


def test_export_svf_recenter_and_fine_accepted_by_evaluator(processed, tmp_path, device):
    """No residual: re-centring takes the evaluator's centrality to ~0 without hurting the inverse
    consistency, and fine-grid integration lowers the inverse error; all outputs pass the
    evaluator's convention check and run."""
    bgr = _bgr()
    subjects = find_subjects(processed)
    images, labels, affine = load_group(subjects, SHAPE, 1.0)
    runs = {}
    for name, rounds, grid in (("default", 0, "coarse"), ("rc2", 2, "coarse"), ("rc2_fine", 2, "fine")):
        deformation, feats = _svf_group_nores()
        deformation.set_integration(grid)
        out = str(tmp_path / name)
        opt = ExportOptions(point_chunk=9000, subject_chunk=3, device=str(device), recenter=rounds)
        rec = export_group(deformation, feats, subjects, images, labels, affine, GRID, out, opt)
        assert set(os.listdir(out)) == _expected_files(subjects) and rec["nonfinite"] == {"fwd": 0, "inv": 0}
        assert rec["options"]["recenter"] == rounds
        assert rec["svf_integration"] == {"grid": grid, "steps": 7, "checkpoint_steps": 7, "factor": 2}
        _convention_best(bgr, processed, out, tmp_path, name)
        runs[name] = (rec, _template_eval(bgr, processed, out, tmp_path, name))
    (r0, e0), (r2, e2), (rf, ef) = runs["default"], runs["rc2"], runs["rc2_fine"]
    for name, (rec, ev) in runs.items():
        rc = rec["recenter"]
        print("\n%s: evaluator centrality mean %.4g / max %.4g mm, inv_err fwd %.4g / inv %.4g mm; recenter %s"
              % (name, ev["centrality"], ev["centrality_max"], ev["inv_fwd"], ev["inv_inv"],
                 {k: rc[k] for k in ("rounds", "centrality_by_round", "centrality_written") if k in rc}))
    assert r0["recenter"] == {"rounds": 0}
    assert e0["centrality"] > 0.02
    for rec, ev in ((r2, e2), (rf, ef)):
        rc = rec["recenter"]
        assert rc["status"] == "ok" and rc["rounds"] == 2 and len(rc["centrality_by_round"]) == 3
        assert ev["centrality"] <= 2e-3 and ev["centrality"] <= 0.05 * e0["centrality"]
        assert abs(rc["centrality_written"]["max_all_mm"] - rc["centrality_by_round"][-1]["max_all_mm"]) <= 1e-4
        assert abs(rc["centrality_written"]["mean_mm"] - ev["centrality"]) <= 1e-4
        assert set(rc["timing_s"]) == {"plan_s", "apply_s"} and rc["integration_steps"] == 7
        per = rec["inverse"]["per_subject"]
        assert all("pre_recenter_residual_mean_mm" in p and "pre_recenter_residual_max_mm" in p for p in per)
    assert e2["inv_fwd"] <= e0["inv_fwd"] + 0.01 and e2["inv_inv"] <= e0["inv_inv"] + 0.01
    # Round 0 is the default run's centrality, on the (slightly different) mask of the written images.
    assert r2["recenter"]["centrality_by_round"][0]["mean_mm"] == pytest.approx(e0["centrality"], rel=0.05)
    assert ef["inv_inv"] <= 0.6 * e2["inv_inv"]


def test_export_svf_residual_recenter_fine(processed, tmp_path):
    bgr = _bgr()
    subjects = find_subjects(processed)
    images, labels, affine = load_group(subjects, SHAPE, 1.0)
    deformation, feats = _svf_group_residual(images)
    deformation.set_integration("fine")
    out = str(tmp_path / "res")
    opt = ExportOptions(point_chunk=9000, subject_chunk=3, device="cpu", recenter=2)
    rec = export_group(deformation, feats, subjects, images, labels, affine, GRID, out, opt)
    assert set(os.listdir(out)) == _expected_files(subjects) and rec["recenter"]["status"] == "ok"
    per = rec["inverse"]["per_subject"]
    assert all(p["residual_inverse_iters"] >= 1 and "pre_recenter_residual_mean_mm" in p for p in per)
    ev = _template_eval(bgr, processed, out, tmp_path, "res")
    print("\nresidual + fine + recenter 2: evaluator centrality %.4g mm, inv_err fwd %.4g / inv %.4g mm"
          % (ev["centrality"], ev["inv_fwd"], ev["inv_inv"]))
    assert ev["centrality"] <= 2e-3


def test_predict_cli_recenter_flags(processed, tmp_path):
    ck = str(tmp_path / "svf.pt")
    _small_svf_checkpoint(ck, SHAPE)
    base = ["--checkpoint", ck, "--processed-dir", processed, "--device", "cpu", "--store-device", "cpu",
            "--encoder-chunk", "3", "--point-chunk", "20000", "--subject-chunk", "3"]
    subjects = find_subjects(processed)
    out = str(tmp_path / "rc_fine")
    res = _predict(base + ["--out", out, "--recenter", "2", "--svf-integration-grid", "fine",
                           "--svf-integration-steps", "8"])
    _ok(res, "predict --recenter 2 fine")
    assert set(os.listdir(out)) == _expected_files(subjects)
    with open(os.path.join(out, "predict.json")) as f:
        done = json.load(f)
    assert done["recenter"]["status"] == "ok" and done["options"]["recenter"] == 2
    assert done["svf_integration"] == {"grid": "fine", "steps": 8, "checkpoint_steps": 7, "factor": 2}
    # Default vs the explicit default flags: identical files.
    outs = {}
    for name, extra in (("dflt", []), ("explicit", ["--recenter", "0", "--svf-integration-grid", "coarse"])):
        outs[name] = str(tmp_path / name)
        _ok(_predict(base + ["--out", outs[name]] + extra), "predict " + name)
    a, b = _niftis(outs["dflt"]), _niftis(outs["explicit"])
    assert set(a) == set(b) and len(a) == 4 * N + 2
    assert all(np.array_equal(a[k], b[k]) for k in a)
    for name in outs:
        with open(os.path.join(outs[name], "predict.json")) as f:
            done = json.load(f)
        assert done["recenter"] == {"rounds": 0} and done["options"]["recenter"] == 0
        assert done["svf_integration"] == {"grid": "coarse", "steps": 7, "checkpoint_steps": 7, "factor": 2}
    # Negative values exit 2 before any work.
    for bad in (["--recenter", "-1"], ["--svf-integration-steps", "-1"]):
        res = _predict(base + ["--out", str(tmp_path / "bad")] + bad)
        assert res.returncode == 2, res.stderr[-2000:]
        assert not os.path.exists(str(tmp_path / "bad"))


def test_predict_cli_recenter_centered_disp(processed, tmp_path):
    bgr = _bgr()
    ck = str(tmp_path / "cd.pt")
    _small_checkpoint(ck, SHAPE)
    base = ["--checkpoint", ck, "--processed-dir", processed, "--device", "cpu", "--store-device", "cpu",
            "--encoder-chunk", "3", "--point-chunk", "20000", "--subject-chunk", "3"]
    outs = {}
    for name, extra in (("dflt", []), ("fine", ["--svf-integration-grid", "fine"]), ("rc1", ["--recenter", "1"])):
        outs[name] = str(tmp_path / name)
        res = _predict(base + ["--out", outs[name]] + extra)
        _ok(res, "predict " + name)
        if name == "fine":
            assert "ignored" in res.stderr and "WARNING" in res.stderr, res.stderr[-2000:]
    a, b = _niftis(outs["dflt"]), _niftis(outs["fine"])
    assert set(a) == set(b) and all(np.array_equal(a[k], b[k]) for k in a)
    with open(os.path.join(outs["fine"], "predict.json")) as f:
        assert json.load(f)["svf_integration"] is None
    with open(os.path.join(outs["rc1"], "predict.json")) as f:
        assert json.load(f)["recenter"]["status"] == "ok"
    ev = _template_eval(bgr, processed, outs["rc1"], tmp_path, "cd_rc1")
    assert ev["centrality"] < 1e-3


# ------------------------------------------------------------------ T1a velocity scaling
def _scaled_dense(deformation, feats, alpha, grid_kind):
    """Reference dense fwd [N, X, Y, Z, 3] (mm, cpu) of exp(alpha (v - vbar)) by direct integration:
    on the 2 mm grid sampled at the voxel centres, or upsampled to 1 mm and integrated there."""
    v = feats.velocity.cpu()
    c = (v - svf.velocity_mean(v)) * alpha
    if grid_kind == "coarse":
        u = svf.integrate_svf(c, deformation.coarse_spacing, deformation.steps)
        f = sample_features([u], (deformation.factor,), voxel_center_points(GRID), GRID)
    else:
        u = svf.integrate_svf(deformation._upsample(c), GRID.spacing, deformation.steps)
        f = u.permute(0, 2, 3, 4, 1)
    return f.reshape((N,) + SHAPE + (3,)).float()


def _written_fwd(out, subjects):
    return np.stack([np.asanyarray(nib.load(os.path.join(out, s["dir"] + "_fwd.nii.gz")).dataobj) for s in subjects])


def _written_inv(out, subjects):
    return np.stack([np.asanyarray(nib.load(os.path.join(out, s["dir"] + "_inv.nii.gz")).dataobj) for s in subjects])


def test_export_svf_velocity_scale(processed, tmp_path, device):
    """alpha 1.3 on an svf group without residual: the written fwd is exp(1.3 (v - vbar)), the
    inverse stays consistent, re-centring still works and the evaluator accepts the output."""
    bgr = _bgr()
    subjects = find_subjects(processed)
    images, labels, affine = load_group(subjects, SHAPE, 1.0)
    for grid_kind in ("coarse", "fine"):
        runs = {}
        for name, alpha, rounds in (("a1", 1.0, 0), ("a13", 1.3, 0), ("a13_rc2", 1.3, 2)):
            deformation, feats = _svf_group_nores()
            deformation.set_integration(grid_kind, None, alpha)
            out = str(tmp_path / ("%s_%s" % (grid_kind, name)))
            opt = ExportOptions(point_chunk=9000, subject_chunk=3, device=str(device), recenter=rounds)
            rec = export_group(deformation, feats, subjects, images, labels, affine, GRID, out, opt)
            assert set(os.listdir(out)) == _expected_files(subjects) and rec["nonfinite"] == {"fwd": 0, "inv": 0}
            assert rec["svf_velocity_scale"] == alpha and rec["two_pass"] is None
            assert rec["svf_integration"] == {"grid": grid_kind, "steps": 7, "checkpoint_steps": 7, "factor": 2}
            runs[name] = (rec, out)
        d, f = _svf_group_nores()
        ref = _scaled_dense(d, f, 1.3, grid_kind).numpy()
        w = _written_fwd(runs["a13"][1], subjects)
        err = float(np.abs(w - ref).max())
        w1 = _written_fwd(runs["a1"][1], subjects)
        res = {k: runs[k][0]["inverse"]["summary"]["residual_mean_mm"] for k in runs}
        evs = {}
        for k in ("a13", "a13_rc2"):
            _convention_best(bgr, processed, runs[k][1], tmp_path, "%s_%s" % (grid_kind, k))
            evs[k] = _template_eval(bgr, processed, runs[k][1], tmp_path, "%s_%s" % (grid_kind, k))
        print("\nalpha 1.3 %s: max |fwd - ref| %.3g mm, max |fwd| %.3g (alpha 1: %.3g); pair residual mean "
              "a1 %.4g / a13 %.4g / a13_rc2 %.4g mm; evaluator rc0 %s, rc2 %s"
              % (grid_kind, err, np.abs(w).max(), np.abs(w1).max(), res["a1"], res["a13"], res["a13_rc2"],
                 evs["a13"], evs["a13_rc2"]))
        assert err <= 1e-5
        assert np.abs(w).max() > 1.2 * np.abs(w1).max()
        assert res["a13"] <= res["a1"] + 0.01 and res["a13_rc2"] <= res["a1"] + 0.01
        assert evs["a13_rc2"]["centrality"] <= 2e-3
        assert runs["a13_rc2"][0]["recenter"]["status"] == "ok"


def _small_svf_nores_checkpoint(path, grid_shape, coarse_mm=0.5, vel_seed=3):
    """svf_coarse checkpoint without residual, coarse displacement ~coarse_mm on a random group."""
    cfg = ModelConfig(grid_shape=grid_shape, enc_widths=(8, 16, 16), feature_scales=(2, 4, 8), feature_dim=8,
                      hidden=16, layers=2, deformation="svf_coarse", svf_factor=2, svf_steps=7, svf_residual=False)
    torch.manual_seed(0)
    model = build_model(cfg).eval()
    vel = model.encoder.vel_head.conv
    with torch.no_grad():
        vel.weight.copy_(torch.randn(vel.weight.shape, generator=torch.Generator().manual_seed(vel_seed)))
        images = torch.rand((3, 1) + tuple(grid_shape), generator=torch.Generator().manual_seed(2))
        feats = model.encode(images)
        vel.weight.mul_(coarse_mm / max(float(feats.velocity.abs().max()), 1e-8))
    torch.save({"model": model.state_dict(), "model_config": cfg.to_dict(), "step": 4}, path)


@pytest.fixture(scope="module")
def cli_runs(processed, tmp_path_factory):
    """Checkpoints and a default predict run of the no-residual svf checkpoint (shared by the T1 CLI tests)."""
    d = tmp_path_factory.mktemp("t1_cli")
    cks = {"nores": str(d / "nores.pt"), "res": str(d / "res.pt"), "cd": str(d / "cd.pt")}
    _small_svf_nores_checkpoint(cks["nores"], SHAPE)
    _small_svf_checkpoint(cks["res"], SHAPE)
    _small_checkpoint(cks["cd"], SHAPE)
    out = str(d / "nores_default")
    _ok(_predict(_cli_base(cks["nores"], processed) + ["--out", out]), "predict nores default")
    return {"ckpt": cks, "default": out, "dir": d}


def _cli_base(ck, processed):
    return ["--checkpoint", ck, "--processed-dir", processed, "--device", "cpu", "--store-device", "cpu",
            "--encoder-chunk", "3", "--point-chunk", "20000", "--subject-chunk", "3"]


def test_predict_cli_velocity_scale(processed, cli_runs, tmp_path):
    cks = cli_runs["ckpt"]
    with open(os.path.join(cli_runs["default"], "predict.json")) as f:
        done = json.load(f)
    assert done["svf_velocity_scale"] == 1.0 and done["two_pass"] is None
    # Explicit alpha 1 = the default, bit for bit.
    out = str(tmp_path / "a1")
    _ok(_predict(_cli_base(cks["nores"], processed) + ["--out", out, "--svf-velocity-scale", "1"]), "predict a1")
    a, b = _niftis(cli_runs["default"]), _niftis(out)
    assert set(a) == set(b) and len(a) == 4 * N + 2 and all(np.array_equal(a[k], b[k]) for k in a)
    out = str(tmp_path / "a13")
    _ok(_predict(_cli_base(cks["nores"], processed) + ["--out", out, "--svf-velocity-scale", "1.3",
                                                         "--recenter", "2", "--svf-integration-grid", "fine"]),
        "predict a13")
    with open(os.path.join(out, "predict.json")) as f:
        done = json.load(f)
    assert done["svf_velocity_scale"] == 1.3 and done["recenter"]["status"] == "ok"
    assert done["svf_integration"]["grid"] == "fine"
    # Rejected settings exit 2 before any output.
    for ck, extra, needle in ((cks["res"], ["--svf-velocity-scale", "1.3"], "residual"),
                              (cks["cd"], ["--svf-velocity-scale", "1.3"], "svf_coarse"),
                              (cks["nores"], ["--svf-velocity-scale", "0"], "velocity-scale"),
                              (cks["nores"], ["--svf-velocity-scale", "-1"], "velocity-scale"),
                              (cks["nores"], ["--svf-velocity-scale", "nan"], "velocity-scale")):
        bad = str(tmp_path / "bad")
        res = _predict(_cli_base(ck, processed) + ["--out", bad] + extra)
        assert res.returncode == 2, (extra, res.stderr[-2000:])
        assert needle in res.stderr, res.stderr[-2000:]
        assert not os.path.exists(bad)


# ------------------------------------------------------------------ T1b two-pass
SINE_AMP_B = 0.8
WAVELENGTH_B = 20.0
SIGN_B = (1.0, 1.0, -1.0, -1.0)


def analytic_disp_b(x):
    """Second stub field [N, K, 3] mm: sines of amplitude 0.8 mm, wavelength 20 mm, zero-sum signs."""
    k = 2.0 * np.pi / WAVELENGTH_B
    w = torch.stack([torch.sin(k * x[:, 2]), torch.sin(k * x[:, 0]), torch.sin(k * x[:, 1])], -1) * SINE_AMP_B
    c = torch.tensor(SIGN_B, dtype=x.dtype, device=x.device)
    return c[:, None, None] * w[None]


class StubMapsB(DeformationModel):
    name = "stub_b"
    exact_center = True

    def maps(self, feats, x_mm, subject_chunk=None):
        return x_mm + analytic_disp_b(x_mm)


def _per_subject(fn, y):
    """fn evaluated at per-subject points y [N, K, 3] (subject i's row of fn(y_i))."""
    return torch.stack([fn(y[i])[i] for i in range(y.shape[0])])


def test_export_two_pass_stub_composition(processed, tmp_path, device):
    bgr = _bgr()
    subjects = find_subjects(processed)
    images, labels, affine = load_group(subjects, SHAPE, 1.0)
    opt = ExportOptions(point_chunk=7000, subject_chunk=3, device=str(device))
    fp = first_pass(StubMaps(), _stub_feats(), images, GRID, opt)
    assert set(fp.record) == {"inverse", "nonfinite", "timing_s", "gpu_peak"}
    out = str(tmp_path / "two_pass")
    rec = export_group(StubMapsB(), _stub_feats(), subjects, images, labels, affine, GRID, out, opt, prior=fp)
    assert set(os.listdir(out)) == _expected_files(subjects) and rec["nonfinite"] == {"fwd": 0, "inv": 0}
    assert set(rec["two_pass"]) == {"inverse", "nonfinite", "timing_s", "gpu_peak", "convention", "compose_s"}
    assert rec["svf_velocity_scale"] is None and rec["recenter"] == {"rounds": 0}
    fwd_w = torch.from_numpy(_written_fwd(out, subjects)).to(device)
    inv_w = torch.from_numpy(_written_inv(out, subjects)).to(device)
    stub = types.SimpleNamespace
    dA = FL.dense_maps(stub(deformation=StubMaps()), _stub_feats(), GRID, 7000, 3, device=device)
    dB = FL.dense_maps(stub(deformation=StubMapsB()), _stub_feats(), GRID, 7000, 3, device=device)
    e_ref = []
    for i in range(N):
        ref = RC.compose_mm(dB[i], dA[i], GRID)
        assert torch.max(torch.abs(fwd_w[i] - ref)).item() <= 1e-5
        invA = FL.invert_fixed_point(dA[i], GRID, opt.inverse_iters, opt.inverse_tol)[0]
        invB = FL.invert_fixed_point(dB[i], GRID, opt.inverse_iters, opt.inverse_tol)[0]
        e_ref.append(torch.max(torch.abs(inv_w[i] - RC.compose_mm(invA, invB, GRID))).item())
    assert max(e_ref) <= 1e-5, e_ref
    # Analytic order check in the interior: u = dB(x) + dA(x + dB(x)), not dA(x) + dB(x + dA(x)).
    x = voxel_center_points(GRID, dtype=torch.float64)
    b = analytic_disp_b(x)
    a = analytic_disp(x)
    ana = b + _per_subject(analytic_disp, x[None] + b)
    swapped = a + _per_subject(analytic_disp_b, x[None] + a)
    shape = (N,) + SHAPE + (3,)
    inner = (slice(None), slice(4, -4), slice(4, -4), slice(4, -4))
    w = fwd_w.cpu().double()
    err = (w - ana.reshape(shape))[inner].abs().max().item()
    gap = (w - swapped.reshape(shape))[inner].abs().max().item()
    per = rec["inverse"]["per_subject"]
    ev = _template_eval(bgr, processed, out, tmp_path, "two_pass_stub")
    print("\ntwo-pass stub: max |fwd - compose ref| ok, max |inv - ref| %.3g; analytic err %.4g mm, swapped gap %.3g mm; "
          "pair residual mean %s vs pass1 + pass2 %s; evaluator %s"
          % (max(e_ref), err, gap, [round(p["residual_mean_mm"], 5) for p in per],
             [round(p["pass1_residual_mean_mm"] + p["pass2_residual_mean_mm"], 5) for p in per], ev))
    assert err <= 0.02 and gap > 0.1
    for p in per:
        assert p["residual_mean_mm"] <= p["pass1_residual_mean_mm"] + p["pass2_residual_mean_mm"] + 0.02
        assert {"pass1_residual_max_mm", "pass2_residual_max_mm", "pass1_nonconverged_frac",
                "pass2_nonconverged_frac"} <= set(p)
    assert ev["inv_inv"] < 0.05


def test_export_two_pass_svf_recenter(processed, tmp_path, device):
    """svf two-pass (different velocities per pass), re-centring on the composed fields: the
    convention check passes and the centrality goes to ~0."""
    bgr = _bgr()
    subjects = find_subjects(processed)
    images, labels, affine = load_group(subjects, SHAPE, 1.0)
    for grid_kind in ("coarse", "fine"):
        evs, recs = {}, {}
        for rounds in (0, 2):
            deformation = SVFCoarse(None, GRID, 2, 7, residual=False).eval()
            deformation.set_integration(grid_kind)
            opt = ExportOptions(point_chunk=9000, subject_chunk=3, device=str(device), recenter=rounds)
            f1 = GroupFeatures([], [], (), velocity=_group_velocity(seed=11), velocity_factor=2)
            f2 = GroupFeatures([], [], (), velocity=_group_velocity(seed=12), velocity_factor=2)
            fp = first_pass(deformation, f1, images, GRID, opt)
            out = str(tmp_path / ("%s_rc%d" % (grid_kind, rounds)))
            rec = export_group(deformation, f2, subjects, images, labels, affine, GRID, out, opt, prior=fp)
            assert set(os.listdir(out)) == _expected_files(subjects) and rec["nonfinite"] == {"fwd": 0, "inv": 0}
            _convention_best(bgr, processed, out, tmp_path, "%s_rc%d" % (grid_kind, rounds))
            evs[rounds] = _template_eval(bgr, processed, out, tmp_path, "tp_%s_rc%d" % (grid_kind, rounds))
            recs[rounds] = rec
        print("\ntwo-pass svf %s: evaluator rc0 %s / rc2 %s; pair residual mean rc0 %.4g / rc2 %.4g mm"
              % (grid_kind, evs[0], evs[2], recs[0]["inverse"]["summary"]["residual_mean_mm"],
                 recs[2]["inverse"]["summary"]["residual_mean_mm"]))
        assert recs[2]["recenter"]["status"] == "ok"
        assert evs[2]["centrality"] <= 2e-3 and evs[2]["centrality"] <= 0.05 * evs[0]["centrality"]
        assert all("pre_recenter_residual_mean_mm" in p for p in recs[2]["inverse"]["per_subject"])


def test_predict_cli_two_pass(processed, cli_runs, tmp_path):
    bgr = _bgr()
    cks = cli_runs["ckpt"]
    subjects = find_subjects(processed)
    for name in ("nores", "cd"):
        out = str(tmp_path / ("tp_" + name))
        _ok(_predict(_cli_base(cks[name], processed) + ["--out", out, "--two-pass"]), "predict two-pass " + name)
        assert set(os.listdir(out)) == _expected_files(subjects)
        with open(os.path.join(out, "predict.json")) as f:
            done = json.load(f)
        tp = done["two_pass"]
        assert set(tp) == {"inverse", "nonfinite", "timing_s", "gpu_peak", "convention", "compose_s"}
        assert set(tp["timing_s"]) == {"dense_maps_s", "inverse_s", "warp_s", "pass2_encode_s"}
        assert done["nonfinite"] == {"fwd": 0, "inv": 0}
        summary = _eval_run(bgr, processed, out, str(tmp_path / ("eval_tp_" + name)), "tp_" + name, str(tmp_path),
                            pairs="none")
        assert summary["subject_metrics"]["inv_err_inv_mm"]["mean"] < 0.05
        if name == "nores":  # the composed field is larger than one pass
            one = _written_fwd(cli_runs["default"], subjects)
            two = _written_fwd(out, subjects)
            assert np.abs(two).max() > 1.2 * np.abs(one).max()
    # Without --two-pass the output equals the shared default run (rerun).
    out = str(tmp_path / "rerun_default")
    _ok(_predict(_cli_base(cks["nores"], processed) + ["--out", out]), "predict rerun")
    a, b = _niftis(cli_runs["default"]), _niftis(out)
    assert set(a) == set(b) and all(np.array_equal(a[k], b[k]) for k in a)


# ------------------------------------------------------------------ cascades: chained predict (design 10, T12)
PASS_KEYS = ("residual_mean_mm", "residual_max_mm", "nonconverged_frac")
RECORD_KEYS = {"inverse", "nonfinite", "timing_s", "gpu_peak"}
FINE_INFO = {"grid": "fine", "steps": 7, "checkpoint_steps": 7, "factor": 2}
CASCADE_FLAGS = ["--recenter", "2", "--svf-integration-grid", "fine"]


def _fine_stage(seed):
    """svf_coarse without a residual (fine integration) and stub features with synthetic
    velocities of max |v| 3 mm (`_group_velocity`, centred by the deformation)."""
    dfm = SVFCoarse(None, GRID, 2, 7, residual=False).eval()
    dfm.set_integration("fine")
    return dfm, GroupFeatures([], [], (), velocity=_group_velocity(seed=seed), velocity_factor=2)


def test_export_cascade_chain_inverse_and_centrality(processed, tmp_path, device):
    """AC 2 / AC 3 at the API level: two svf_coarse stages without a residual (different centred
    velocities, fine integration) chained by first_pass + export_group(prior): the written pair
    equals the direct composition of the per-stage fields, the composed inverse is exact up to
    discretisation, and --recenter 2 (once, after the composition) centres the group."""
    bgr = find_bgr_repo()
    subjects = find_subjects(processed)
    images, labels, affine = load_group(subjects, SHAPE, 1.0)
    recs, outs, evs = {}, {}, {}
    for rounds in (0, 2):
        (d1, f1), (d2, f2) = _fine_stage(21), _fine_stage(22)
        opt = ExportOptions(point_chunk=9000, subject_chunk=3, device=str(device), recenter=rounds)
        fp = first_pass(d1, f1, images, GRID, opt)
        assert fp.passes == []
        out = str(tmp_path / ("chain_rc%d" % rounds))
        rec = export_group(d2, f2, subjects, images, labels, affine, GRID, out, opt, prior=fp)
        assert set(os.listdir(out)) == _expected_files(subjects) and rec["nonfinite"] == {"fwd": 0, "inv": 0}
        assert "cascade" not in rec
        recs[rounds], outs[rounds] = rec, out
        if bgr is not None:
            _convention_best(bgr, processed, out, tmp_path, "chain_rc%d" % rounds)
            evs[rounds] = _template_eval(bgr, processed, out, tmp_path, "chain_rc%d" % rounds)
    # Direct composition of the per-stage dense fields: fwd = compose(d2, d1), inv = compose(e1, e2).
    dense, invs = [], []
    for seed in (21, 22):
        dfm, feats = _fine_stage(seed)
        d = FL.dense_maps(types.SimpleNamespace(deformation=dfm), feats, GRID, 9000, 3, device=device)
        dense.append(d)
        invs.append([dfm.invert(feats, i, d[i], None, GRID)[0] for i in range(N)])
    fwd_w = torch.from_numpy(_written_fwd(outs[0], subjects)).to(device)
    inv_w = torch.from_numpy(_written_inv(outs[0], subjects)).to(device)
    err_f = max(torch.max(torch.abs(fwd_w[i] - RC.compose_mm(dense[1][i], dense[0][i], GRID))).item()
                for i in range(N))
    err_i = max(torch.max(torch.abs(inv_w[i] - RC.compose_mm(invs[0][i], invs[1][i], GRID))).item()
                for i in range(N))
    interior = torch.zeros(SHAPE, dtype=torch.bool, device=device)
    interior[4:-4, 4:-4, 4:-4] = True
    inner = [RC.pair_residual_stats(fwd_w[i], inv_w[i], GRID, mask=interior)["residual_mean_mm"] for i in range(N)]
    per = recs[0]["inverse"]["per_subject"]
    print("\ncascade chain (fine): max |fwd - compose(d2, d1)| %.3g, max |inv - compose(e1, e2)| %.3g mm; "
          "max |fwd| %.3g mm (pass 1 %.3g, pass 2 %.3g); interior residual mean %s mm; pair residual mean %s vs "
          "pass1 + pass2 %s; recenter %s; evaluator rc0 %s / rc2 %s"
          % (err_f, err_i, fwd_w.abs().max().item(), dense[0].abs().max().item(), dense[1].abs().max().item(),
             [round(v, 5) for v in inner], [round(p["residual_mean_mm"], 5) for p in per],
             [round(p["pass1_residual_mean_mm"] + p["pass2_residual_mean_mm"], 5) for p in per],
             recs[2]["recenter"].get("centrality_written"), evs.get(0), evs.get(2)))
    assert err_f <= 1e-5 and err_i <= 1e-5
    assert dense[0].abs().max().item() > 1.0 and dense[1].abs().max().item() > 1.0
    assert max(inner) <= 0.05
    for p in per:
        assert p["residual_mean_mm"] <= p["pass1_residual_mean_mm"] + p["pass2_residual_mean_mm"] + 0.02
        assert {"pass%d_%s" % (k, key) for k in (1, 2) for key in PASS_KEYS} <= set(p)
    rc = recs[2]["recenter"]
    assert rc["status"] == "ok" and rc["centrality_written"]["mean_mm"] <= 2e-3
    if bgr is None:
        pytest.skip("sibling evaluator not found: the evaluator parts of AC 2 / AC 3 are skipped; set BGR_REPO")
    assert evs[0]["inv_inv"] < 0.05
    assert evs[2]["centrality"] <= 2e-3 and evs[2]["centrality"] <= 0.05 * evs[0]["centrality"]


def _cascade_checkpoint(path, base, mode, passes=2, stage1=None):
    """A cascade checkpoint from the plain checkpoint ``base`` (the trained / shared model):
    "frozen" embeds the stage-1 checkpoint ``stage1`` (FrozenStage.embedded), "recursive" runs
    ``passes`` passes."""
    ck = compat.torch_load(base)
    if mode == "frozen":
        fr = FrozenStage.from_checkpoint(stage1, "cpu")
        ck["cascade"] = CascadeConfig(mode="frozen", passes=2, stage1_source=stage1, stage1_step=fr.step,
                                      stage1_fingerprint=fr.fingerprint).to_dict()
        ck["frozen_stage"] = fr.embedded()
    else:
        ck["cascade"] = CascadeConfig(mode="recursive", passes=passes, recursive_grad="full").to_dict()
    torch.save(ck, path)
    return path


@pytest.fixture(scope="module")
def cascade_runs(processed, cli_runs):
    """V1 (frozen stage 1 with other weights + the no-residual svf model), V2 K 2 and K 3 (the
    no-residual svf model shared) and a plain --two-pass run of that model, all with
    --recenter 2 --svf-integration-grid fine."""
    d = cli_runs["dir"]
    nores = cli_runs["ckpt"]["nores"]
    s1 = str(d / "stage1.pt")
    _small_svf_nores_checkpoint(s1, SHAPE, vel_seed=5)
    cks = {"v1": _cascade_checkpoint(str(d / "v1.pt"), nores, "frozen", stage1=s1),
           "v2k2": _cascade_checkpoint(str(d / "v2k2.pt"), nores, "recursive", 2),
           "v2k3": _cascade_checkpoint(str(d / "v2k3.pt"), nores, "recursive", 3)}
    outs = {}
    for name, ck in sorted(cks.items()):
        outs[name] = str(d / ("pred_" + name))
        _ok(_predict(_cli_base(ck, processed) + ["--out", outs[name]] + CASCADE_FLAGS), "predict cascade " + name)
    outs["two_pass"] = str(d / "pred_two_pass_rc2_fine")
    _ok(_predict(_cli_base(nores, processed) + ["--out", outs["two_pass"], "--two-pass"] + CASCADE_FLAGS),
        "predict two-pass rc2 fine")
    done = {}
    for name, out in outs.items():
        with open(os.path.join(out, "predict.json")) as f:
            done[name] = json.load(f)
    return {"ckpt": dict(cks, stage1=s1, nores=nores), "out": outs, "done": done}


def test_predict_cli_cascade_records(processed, cascade_runs):
    subjects = find_subjects(processed)
    for name, mode, k in (("v1", "frozen", 2), ("v2k2", "recursive", 2), ("v2k3", "recursive", 3)):
        out, done = cascade_runs["out"][name], cascade_runs["done"][name]
        assert set(os.listdir(out)) == _expected_files(subjects)
        assert done["nonfinite"] == {"fwd": 0, "inv": 0} and done["recenter"]["status"] == "ok"
        assert done["svf_integration"] == FINE_INFO and done["svf_velocity_scale"] == 1.0
        c = done["cascade"]
        assert c["mode"] == mode and c["passes"] == k and c["diffeomorphic_by_construction"] is True
        assert c["recursive_grad"] == (None if mode == "frozen" else "full")
        assert c["svf_integration"] == [FINE_INFO] * k
        assert len(c["pass_records"]) == k - 1 and all(set(r) == RECORD_KEYS for r in c["pass_records"])
        tp = done["two_pass"]
        assert set(tp) == RECORD_KEYS | {"convention", "compose_s"}
        assert {key: tp[key] for key in RECORD_KEYS} == c["pass_records"][0]
        enc = {"pass2_encode_s"} if k == 2 else set()
        assert set(tp["timing_s"]) == {"dense_maps_s", "inverse_s", "warp_s"} | enc
        if k == 3:
            r2 = c["pass_records"][1]
            assert set(r2["timing_s"]) == {"encode_s", "dense_maps_s", "compose_s", "inverse_s", "warp_s",
                                           "pass3_encode_s"}
            assert len(r2["inverse"]["per_subject"]) == N and r2["nonfinite"] == {"fwd": 0, "inv": 0, "moved": 0}
        want = {"pass%d_%s" % (j, key) for j in range(1, k + 1) for key in PASS_KEYS}
        per = done["inverse"]["per_subject"]
        print("\ncascade %s: pre-recentre pair residual mean %s vs sum of the passes %s mm; centrality written %s"
              % (name, [round(p["pre_recenter_residual_mean_mm"], 5) for p in per],
                 [round(sum(p["pass%d_residual_mean_mm" % j] for j in range(1, k + 1)), 5) for p in per],
                 done["recenter"]["centrality_written"]))
        for p in per:
            assert want <= set(p) and not any(key.startswith("pass%d_" % (k + 1)) for key in p)
            assert p["pre_recenter_residual_mean_mm"] <= sum(
                p["pass%d_residual_mean_mm" % j] for j in range(1, k + 1)) + 0.02 * (k - 1)
    fr = FrozenStage.from_checkpoint(cascade_runs["ckpt"]["stage1"], "cpu")
    st1 = cascade_runs["done"]["v1"]["cascade"]["stage1"]
    assert st1 == {"fingerprint": fr.fingerprint, "source": cascade_runs["ckpt"]["stage1"], "step": 4,
                   "model_config": json.loads(json.dumps(fr.model.cfg.to_dict()))}
    assert cascade_runs["done"]["v2k2"]["cascade"]["stage1"] is None
    # Plain checkpoints, also with --two-pass, keep today's key set (no 'cascade').
    assert "cascade" not in cascade_runs["done"]["two_pass"]
    # V1's stage 1 differs from V2's pass 1 (other weights): the written fields differ.
    a, b = _niftis(cascade_runs["out"]["v1"]), _niftis(cascade_runs["out"]["v2k2"])
    assert any(not np.array_equal(a[key], b[key]) for key in a)


_RUN_SPECIFIC = {"cascade", "git_sha", "timing_s", "compose_s", "checkpoint"}


def _strip(rec):
    if isinstance(rec, dict):
        return {k: _strip(v) for k, v in rec.items() if k not in _RUN_SPECIFIC}
    if isinstance(rec, list):
        return [_strip(v) for v in rec]
    return rec


def test_predict_cli_cascade_k2_equals_two_pass(cascade_runs):
    """A recursive K 2 cascade of one model is a plain --two-pass run of that model: same files,
    same predict.json except the cascade record, timings and the checkpoint path."""
    a, b = _niftis(cascade_runs["out"]["v2k2"]), _niftis(cascade_runs["out"]["two_pass"])
    assert set(a) == set(b) and len(a) == 4 * N + 2 and all(np.array_equal(a[k], b[k]) for k in a)
    ra, rb = cascade_runs["done"]["v2k2"], cascade_runs["done"]["two_pass"]
    assert set(ra) == set(rb) | {"cascade"}
    assert _strip(ra) == _strip(rb)


def test_predict_cli_cascade_passes_override(processed, cascade_runs, tmp_path):
    """--cascade-passes 3 on the K 2 checkpoint (same shared model as the K 3 one) writes the K 3
    run's files exactly; the cascade record keeps the trained pass count."""
    out = str(tmp_path / "v2k2_as_k3")
    _ok(_predict(_cli_base(cascade_runs["ckpt"]["v2k2"], processed) + ["--out", out, "--cascade-passes", "3"]
                 + CASCADE_FLAGS), "predict --cascade-passes 3")
    a, b = _niftis(out), _niftis(cascade_runs["out"]["v2k3"])
    assert set(a) == set(b) and all(np.array_equal(a[k], b[k]) for k in a)
    with open(os.path.join(out, "predict.json")) as f:
        c = json.load(f)["cascade"]
    assert c["passes"] == 3 and c["trained_passes"] == 2 and len(c["pass_records"]) == 2
    assert cascade_runs["done"]["v2k3"]["cascade"]["trained_passes"] == 3
    assert cascade_runs["done"]["v2k2"]["cascade"]["trained_passes"] == 2


def test_predict_cli_cascade_evaluator(processed, cascade_runs, tmp_path):
    """AC 6: V1 and V2 chained exports (--recenter 2, fine) pass check-convention (xyz +++ mm)
    and a template-only evaluation run."""
    bgr = _bgr()
    for name in ("v1", "v2k2"):
        out = cascade_runs["out"][name]
        _convention_best(bgr, processed, out, tmp_path, "cascade_" + name)
        ev = _template_eval(bgr, processed, out, tmp_path, "cascade_" + name)
        print("\ncascade %s (rc2 fine): evaluator %s" % (name, ev))
        assert ev["centrality"] <= 2e-3 and ev["inv_inv"] < 0.05


def test_predict_cli_cascade_rejections(processed, cascade_runs, tmp_path, capsys):
    """Every cascade rejection exits 2 before the output folder exists (design 11.3, T9b)."""
    cks = cascade_runs["ckpt"]
    ck = compat.torch_load(cks["v1"])
    name = "encoder.vel_head.conv.weight"
    ck["frozen_stage"]["model"][name] = ck["frozen_stage"]["model"][name] + 1.0
    tampered = str(tmp_path / "tampered.pt")
    torch.save(ck, tampered)
    del ck["frozen_stage"]
    missing = str(tmp_path / "missing.pt")
    torch.save(ck, missing)
    cases = ((cks["v2k2"], ["--two-pass"], "--two-pass"),
             (cks["v1"], ["--two-pass"], "--two-pass"),
             (cks["v2k2"], ["--svf-velocity-scale", "1.3"], "--svf-velocity-scale"),
             (cks["v1"], ["--svf-integration-steps", "0"], "--svf-integration-steps 0"),
             (cks["v2k3"], ["--svf-integration-steps", "0", "--svf-integration-grid", "fine"],
              "--svf-integration-steps 0"),
             (tampered, [], "corrupt"),
             (missing, [], "frozen_stage"),
             (cks["nores"], ["--cascade-passes", "3"], "--cascade-passes needs a recursive cascade"),
             (cks["v1"], ["--cascade-passes", "3"], "--cascade-passes needs a recursive cascade"),
             (cks["v2k2"], ["--cascade-passes", "5"], "--cascade-passes must be in [2, 4]"),
             (cks["v2k2"], ["--cascade-passes", "1"], "--cascade-passes must be in [2, 4]"))
    for ck_path, extra, needle in cases:
        bad = str(tmp_path / "bad")
        rc = PR.run(_cli_base(ck_path, processed) + ["--out", bad] + extra)
        err = capsys.readouterr().err
        assert rc == 2, (ck_path, extra, err[-2000:])
        assert needle in err, err[-2000:]
        assert not os.path.exists(bad)


# ------------------------------------------------------------------ implicit group stage (T13 / AC 9, T19 / AC 14)
STAGE_RC0 = ["--encoder-chunk", "0"]        # whole-group encode, as the in-test reference
STAGE_KEYS = {"coarse_residual_mean_mm", "coarse_residual_max_mm", "stage_residual_mean_mm", "stage_residual_max_mm"}


def _small_stage_checkpoint(path, grid_shape, images=None, context="aligned", stage_mm=1.0, coarse_mm=0.5,
                            vel_seed=3):
    """svf_coarse checkpoint without residual plus an implicit stage (n_freqs 2, design 1.4 test setup):
    random velocity head scaled as `_small_svf_nores_checkpoint`, random stage output layer scaled so
    that max dense |w| = ``stage_mm`` on ``images`` [N, X, Y, Z] (default: random images); ck["stage"]
    = StageTrainConfig()."""
    cfg = ModelConfig(grid_shape=grid_shape, enc_widths=(8, 16, 16), feature_scales=(2, 4, 8), feature_dim=8,
                      hidden=16, layers=2, n_freqs=2, deformation="svf_coarse", svf_factor=2, svf_steps=7,
                      svf_residual=False, implicit_stage=True, stage_context=context)
    torch.manual_seed(0)
    model = build_model(cfg).eval()
    vel = model.encoder.vel_head.conv
    out = model.stage.decoder.out
    g = torch.Generator().manual_seed(vel_seed + 100)
    with torch.no_grad():
        vel.weight.copy_(torch.randn(vel.weight.shape, generator=torch.Generator().manual_seed(vel_seed)))
        rnd = torch.rand((3, 1) + tuple(grid_shape), generator=torch.Generator().manual_seed(2))
        feats = model.encode(rnd)
        vel.weight.mul_(coarse_mm / max(float(feats.velocity.abs().max()), 1e-8))
        out.weight.copy_(torch.randn(out.weight.shape, generator=g) * 0.05)
        out.bias.copy_(torch.randn(out.bias.shape, generator=g) * 0.05)
        imgs = rnd if images is None else torch.as_tensor(np.asarray(images, np.float32))[:, None]
        feats = model.encode(imgs)
        sf = model.stage.dense_fields(feats, FL.dense_maps(model, feats, device="cpu"), "cpu")
        wmax = max(float(torch.linalg.vector_norm(sf.velocity(i), dim=-1).max()) for i in range(sf.n))
        out.weight.mul_(stage_mm / wmax)
        out.bias.mul_(stage_mm / wmax)
    torch.save({"model": model.state_dict(), "model_config": cfg.to_dict(), "step": 4,
                "stage": STG.StageTrainConfig().to_dict()}, path)
    return path


@pytest.fixture(scope="module")
def stage_runs(processed, tmp_path_factory):
    """Single-pass and V2 (recursive K 2) stage checkpoints and their predicts: rc0 coarse (whole-group
    encode) and --recenter 2 --svf-integration-grid fine."""
    d = tmp_path_factory.mktemp("stage_cli")
    images, _, _ = load_group(find_subjects(processed), SHAPE, 1.0)
    single = _small_stage_checkpoint(str(d / "stage.pt"), SHAPE, images)
    cks = {"single": single, "v2": _cascade_checkpoint(str(d / "stage_v2.pt"), single, "recursive", 2)}
    outs, done = {}, {}
    for name, ck in sorted(cks.items()):
        for tag, flags in (("rc0", STAGE_RC0), ("rc2f", CASCADE_FLAGS)):
            out = str(d / ("pred_%s_%s" % (name, tag)))
            _ok(_predict(_cli_base(ck, processed) + ["--out", out] + flags), "predict stage %s %s" % (name, tag))
            outs[name, tag] = out
            with open(os.path.join(out, "predict.json")) as f:
                done[name, tag] = json.load(f)
    return {"ckpt": cks, "out": outs, "done": done, "dir": d}


def _naive_stage_pairs(model, feats1, comp):
    """AC 9 (a) reference: (s_i, e_i) [X, Y, Z, 3] from one whole-group dense decode per subject (no
    chunks): a_j = x + comp_j(x), m = mean_j f_j(a_j) (aligned), w~_i = decoder(x_n, f_i(a_i), m),
    w_i = w~_i - mean_j w~_j, (e, s) = recenter.exp_pair(w_i)."""
    grid = model.grid
    v = int(np.prod(SHAPE))
    n = int(comp.shape[0])
    _, x = next(FL.grid_points(grid, v))
    f = sample_features_points(feats1.grids, feats1.factors, x[None] + comp.reshape(n, v, 3), grid)
    if model.stage.context == "aligned":
        m = f.mean(0)
    elif model.stage.context == "same_voxel":
        m = sample_features(feats1.means, feats1.factors, x, grid)[0]
    else:
        m = x.new_zeros((v, 0))
    xn = mm_to_norm(x, grid)
    wt = torch.stack([model.stage.decoder(xn, f[i:i + 1], m)[0] for i in range(n)])
    w = wt - wt.mean(0, keepdim=True)
    pairs = []
    for i in range(n):
        e, s = RC.exp_pair(w[i].reshape(SHAPE + (3,)), grid, model.stage.steps)
        pairs.append((s, e))
    return pairs


def _stage_reference(ck_path, images):
    """Coarse per-pass fields, coarse inverses, pass-1 features of a stage checkpoint (whole group, cpu)."""
    ck = compat.torch_load(ck_path)
    model = build_model(ModelConfig.from_dict(ck["model_config"])).eval()
    model.load_state_dict(ck["model"])
    runtime = load_runtime(ck, model, "cpu")
    x = torch.from_numpy(images)[:, None]
    with torch.no_grad():
        if runtime is None:
            feats1 = model.encode(x)
            d = FL.dense_maps(model, feats1, GRID, device="cpu")
            inv_c = torch.stack([model.deformation.invert(feats1, i, d[i], None, GRID)[0] for i in range(N)])
            parts, comp = [d], d
        else:
            cf = runtime.dense_fields(x, inverses=True, device="cpu", keep_feats1=True)
            feats1, parts, comp, inv_c = cf.feats1, cf.parts, cf.fwd, cf.inv
        pairs = _naive_stage_pairs(model, feats1, comp)
    return model, parts, inv_c, pairs


@pytest.mark.parametrize("name", ["single", "v2"])
def test_predict_cli_stage_composition(processed, stage_runs, name):
    """AC 9 (a): --recenter 0, coarse integration: written fwd_i = compose_mm(s_i, d_i) (V2:
    compose_mm(compose_mm(s_i, d_2,i), d_1,i)) and inv_i = compose_mm(inv_c,i, e_i) within 1e-5 mm, with
    (s_i, e_i) from a naive whole-group dense decode; predict.json stage record and per-subject keys."""
    subjects = find_subjects(processed)
    images, _, _ = load_group(subjects, SHAPE, 1.0)
    out = stage_runs["out"][name, "rc0"]
    assert set(os.listdir(out)) == _expected_files(subjects)
    model, parts, inv_c, pairs = _stage_reference(stage_runs["ckpt"][name], images)
    fwd_w = torch.from_numpy(_written_fwd(out, subjects))
    inv_w = torch.from_numpy(_written_inv(out, subjects))
    err_f = err_i = smax = 0.0
    for i, (s, e) in enumerate(pairs):
        ref = RC.compose_mm(s, parts[-1][i], GRID)
        if len(parts) == 2:
            ref = RC.compose_mm(ref, parts[0][i], GRID)
        err_f = max(err_f, float((fwd_w[i] - ref).abs().max()))
        err_i = max(err_i, float((inv_w[i] - RC.compose_mm(inv_c[i], e, GRID)).abs().max()))
        smax = max(smax, float(torch.linalg.vector_norm(s, dim=-1).max()))
    done = stage_runs["done"][name, "rc0"]
    st = done["stage"]
    per = done["inverse"]["per_subject"]
    print("\nstage export %s (rc0 coarse): max |fwd - ref| %.3g mm, max |inv - ref| %.3g mm, max |s| %.3g mm, "
          "max |coarse| %.3g mm; stage residual %s; coarse residual mean %s; final residual mean %s"
          % (name, err_f, err_i, smax, max(float(p.abs().max()) for p in parts), st["residual"],
             [round(p["coarse_residual_mean_mm"], 5) for p in per], [round(p["residual_mean_mm"], 5) for p in per]))
    assert err_f <= 1e-5 and err_i <= 1e-5
    assert 0.3 < smax < 2.0
    assert set(st) == {"context", "steps", "train", "margin", "diffeomorphic_by_construction", "timing_s", "gpu_peak",
                       "dense_rows", "nonfinite", "residual"}
    assert (st["context"], st["steps"], st["train"], st["margin"]) == ("aligned", 7, "stage", 3)
    assert st["diffeomorphic_by_construction"] is True and st["nonfinite"] == 0
    assert st["dense_rows"] == N * int(np.prod(SHAPE))
    assert set(st["timing_s"]) == {"aligned_field_s", "decode_s", "pairs_s"} and st["gpu_peak"] is None
    assert st["residual"]["stage_residual_max_mm"] == max(p["stage_residual_max_mm"] for p in per)
    assert done["nonfinite"] == {"fwd": 0, "inv": 0} and done["recenter"] == {"rounds": 0}
    for p in per:
        assert STAGE_KEYS <= set(p) and all(math.isfinite(p[k]) for k in STAGE_KEYS)
    assert ("cascade" in done) is (name == "v2")
    if name == "v2":
        assert done["cascade"]["passes"] == 2 and done["cascade"]["diffeomorphic_by_construction"] is True


@pytest.mark.parametrize("name", ["single", "v2"])
def test_predict_cli_stage_quality(processed, stage_runs, tmp_path, name):
    """AC 9 (b): --recenter 2 --svf-integration-grid fine: interior inverse residual mean <= 0.05 mm, no
    det J <= 0 in fwd (moved image > 0) and inv (image > 0); check-convention xyz +++ mm and a
    template-only evaluator run (skipped without the sibling repo)."""
    subjects = find_subjects(processed)
    images, _, _ = load_group(subjects, SHAPE, 1.0)
    out = stage_runs["out"][name, "rc2f"]
    assert set(os.listdir(out)) == _expected_files(subjects)
    done = stage_runs["done"][name, "rc2f"]
    assert done["recenter"]["status"] == "ok" and done["nonfinite"] == {"fwd": 0, "inv": 0}
    assert done["svf_integration"] == FINE_INFO and done["stage"]["context"] == "aligned"
    fwd_w = torch.from_numpy(_written_fwd(out, subjects))
    inv_w = torch.from_numpy(_written_inv(out, subjects))
    interior = torch.zeros(SHAPE, dtype=torch.bool)
    interior[4:-4, 4:-4, 4:-4] = True
    inner, folds = [], []
    for i, s in enumerate(subjects):
        inner.append(RC.pair_residual_stats(fwd_w[i], inv_w[i], GRID, mask=interior)["residual_mean_mm"])
        moved = torch.from_numpy(np.asanyarray(nib.load(os.path.join(out, s["dir"] + "_moved.nii.gz")).dataobj))
        det_f = FL.jacobian_det_grid(fwd_w[i])
        det_i = FL.jacobian_det_grid(inv_w[i])
        folds.append((int((det_f[moved > 0] <= 0).sum()), int((det_i[torch.from_numpy(images[i]) > 0] <= 0).sum()),
                      float(det_f[moved > 0].min()), float(det_i[torch.from_numpy(images[i]) > 0].min())))
    print("\nstage export %s (rc2 fine): interior residual mean %s mm; (fwd folds, inv folds, min det fwd, inv) %s; "
          "centrality written %s; stage residual %s" % (name, [round(v, 5) for v in inner], folds,
                                                        done["recenter"]["centrality_written"],
                                                        done["stage"]["residual"]))
    assert max(inner) <= 0.05
    assert all(f[0] == 0 and f[1] == 0 for f in folds)
    bgr = _bgr()
    _convention_best(bgr, processed, out, tmp_path, "stage_" + name)
    ev = _template_eval(bgr, processed, out, tmp_path, "stage_" + name)
    print("stage export %s (rc2 fine): evaluator %s" % (name, ev))
    assert ev["inv_inv"] < 0.05


def test_predict_cli_stage_cascade_passes(processed, stage_runs, tmp_path):
    """--cascade-passes 3 on the V2 stage checkpoint: the stage acts on the 3-pass composition."""
    subjects = find_subjects(processed)
    out = str(tmp_path / "stage_v2_k3")
    _ok(_predict(_cli_base(stage_runs["ckpt"]["v2"], processed) + ["--out", out, "--cascade-passes", "3"]
                 + CASCADE_FLAGS), "predict stage v2 --cascade-passes 3")
    assert set(os.listdir(out)) == _expected_files(subjects)
    with open(os.path.join(out, "predict.json")) as f:
        done = json.load(f)
    c = done["cascade"]
    assert c["passes"] == 3 and c["trained_passes"] == 2 and len(c["pass_records"]) == 2
    assert done["nonfinite"] == {"fwd": 0, "inv": 0} and done["stage"]["nonfinite"] == 0
    assert all(STAGE_KEYS <= set(p) for p in done["inverse"]["per_subject"])
    a, b = _niftis(out), _niftis(stage_runs["out"]["v2", "rc2f"])
    assert any(not np.array_equal(a[k], b[k]) for k in a)


def test_predict_cli_stage_rejections(processed, stage_runs, cli_runs, tmp_path, capsys):
    """Stage checkpoints exit 2 before the output folder exists for --two-pass, --svf-velocity-scale
    != 1, --svf-integration-steps 0 and --stream-export (design 8.3); a frozen-cascade checkpoint with a
    stage model as stage 1 (frozen_stage entry and fingerprint replaced) or stage 2 exits 2 (8.4, T19)."""
    cks = stage_runs["ckpt"]
    d = stage_runs["dir"]
    nores = cli_runs["ckpt"]["nores"]
    s1 = str(d / "plain_s1.pt")
    _small_svf_nores_checkpoint(s1, SHAPE, vel_seed=5)
    v1 = _cascade_checkpoint(str(d / "v1_plain.pt"), nores, "frozen", stage1=s1)
    ck = compat.torch_load(v1)
    fr = FrozenStage.from_checkpoint(cks["single"], "cpu")
    ck["frozen_stage"] = fr.embedded()
    ck["cascade"]["stage1_fingerprint"] = fr.fingerprint
    frozen_s1 = str(tmp_path / "frozen_stage1_is_stage.pt")
    torch.save(ck, frozen_s1)
    frozen_s2 = _cascade_checkpoint(str(tmp_path / "frozen_stage2_is_stage.pt"), cks["single"], "frozen", stage1=s1)
    msg = "does not support implicit-stage models yet"
    cases = ((cks["single"], ["--two-pass"], "--two-pass is not supported"),
             (cks["single"], ["--svf-velocity-scale", "1.3"], "--svf-velocity-scale 1.3 is not defined"),
             (cks["single"], ["--svf-integration-steps", "0"], "--svf-integration-steps 0"),
             (cks["single"], ["--stream-export"], "--stream-export " + msg),
             (cks["v2"], ["--stream-export"] + CASCADE_FLAGS, "--stream-export " + msg),
             (cks["v2"], ["--two-pass"], "--two-pass"),
             (cks["v2"], ["--svf-velocity-scale", "1.3"], "--svf-velocity-scale"),
             (cks["v2"], ["--svf-integration-steps", "0"], "--svf-integration-steps 0"),
             (frozen_s1, [], "--cascade frozen (stage 1) " + msg),
             (frozen_s2, [], "--cascade frozen (stage 2) " + msg))
    for ck_path, extra, needle in cases:
        bad = str(tmp_path / "bad")
        rc = PR.run(_cli_base(ck_path, processed) + ["--out", bad] + extra)
        err = capsys.readouterr().err
        assert rc == 2, (ck_path, extra, err[-2000:])
        assert needle in err, err[-2000:]
        assert not os.path.exists(bad)


def test_predict_json_stage_null_without_stage(cli_runs):
    """predict.json of every other checkpoint gains only 'stage': null."""
    with open(os.path.join(cli_runs["default"], "predict.json")) as f:
        done = json.load(f)
    assert "stage" in done and done["stage"] is None


# ------------------------------------------------------------------ pass-2 stage features (stage-pass2-features AC 11)
def _small_stage_v2_checkpoint(path, grid_shape, images=None, features="pass2", context="aligned", stage_mm=1.0,
                               coarse_mm=0.5, vel_seed=3, passes=2):
    """The model of `_small_stage_checkpoint` with ``stage_features`` and the recursive cascade record of
    `_cascade_checkpoint` (``passes``, full gradients); the stage output layer is scaled so that max dense |w| =
    ``stage_mm`` on the V2 dense path (`validate.stage_dense_fields` with the recursive runtime) of ``images``
    [N, X, Y, Z] (default: random images)."""
    from inrgroup import validate as V
    from inrgroup.cascade import CascadeRuntime
    cfg = ModelConfig(grid_shape=grid_shape, enc_widths=(8, 16, 16), feature_scales=(2, 4, 8), feature_dim=8,
                      hidden=16, layers=2, n_freqs=2, deformation="svf_coarse", svf_factor=2, svf_steps=7,
                      svf_residual=False, implicit_stage=True, stage_context=context, stage_features=features)
    torch.manual_seed(0)
    model = build_model(cfg).eval()
    vel = model.encoder.vel_head.conv
    out = model.stage.decoder.out
    g = torch.Generator().manual_seed(vel_seed + 100)
    with torch.no_grad():
        vel.weight.copy_(torch.randn(vel.weight.shape, generator=torch.Generator().manual_seed(vel_seed)))
        rnd = torch.rand((3, 1) + tuple(grid_shape), generator=torch.Generator().manual_seed(2))
        feats = model.encode(rnd)
        vel.weight.mul_(coarse_mm / max(float(feats.velocity.abs().max()), 1e-8))
        out.weight.copy_(torch.randn(out.weight.shape, generator=g) * 0.05)
        out.bias.copy_(torch.randn(out.bias.shape, generator=g) * 0.05)
        imgs = rnd if images is None else torch.as_tensor(np.asarray(images, np.float32))[:, None]
        sd = V.stage_dense_fields(model, imgs, model.grid, "cpu", cascade=CascadeRuntime("recursive", model,
                                                                                         passes=passes))
        wmax = max(float(torch.linalg.vector_norm(sd.fields.velocity(i), dim=-1).max()) for i in range(sd.fields.n))
        out.weight.mul_(stage_mm / wmax)
        out.bias.mul_(stage_mm / wmax)
    torch.save({"model": model.state_dict(), "model_config": cfg.to_dict(), "step": 4,
                "stage": STG.StageTrainConfig().to_dict(),
                "cascade": CascadeConfig(mode="recursive", passes=passes, recursive_grad="full").to_dict()}, path)
    return path


@pytest.fixture(scope="module")
def stage_p2_runs(processed, tmp_path_factory):
    """A V2 (recursive K 2) pass-2 stage checkpoint and its predicts: rc0 coarse (whole-group encode) and --recenter 2
    --svf-integration-grid fine (`_cli_base` has --store-device cpu: the VT chain's settings)."""
    d = tmp_path_factory.mktemp("stage_p2_cli")
    images, _, _ = load_group(find_subjects(processed), SHAPE, 1.0)
    ck = _small_stage_v2_checkpoint(str(d / "stage_v2_p2.pt"), SHAPE, images)
    outs, done = {}, {}
    for tag, flags in (("rc0", STAGE_RC0), ("rc2f", CASCADE_FLAGS)):
        out = str(d / ("pred_%s" % tag))
        _ok(_predict(_cli_base(ck, processed) + ["--out", out] + flags), "predict stage v2 pass2 %s" % tag)
        outs[tag] = out
        with open(os.path.join(out, "predict.json")) as f:
            done[tag] = json.load(f)
    return {"ckpt": ck, "out": outs, "done": done, "dir": d}


def test_predict_cli_stage_pass2_composition(processed, stage_p2_runs):
    """AC 11: --recenter 0, coarse integration, whole-group encode: the written fwd_i =
    compose_mm(compose_mm(s_i, d_2,i), d_1,i) and inv_i = compose_mm(inv_c,i, e_i) within 1e-5 mm, with (s_i, e_i)
    from a naive dense decode of independently encoded pass-2 features (g = the heads of model.encode(J_2),
    J_2 = warp_linear(images, d_1)) at x + d_2(x); the pass-1 reading (heads of the original images at phi(x))
    gives other pairs; predict.json records the features and the cascade."""
    subjects = find_subjects(processed)
    images, _, _ = load_group(subjects, SHAPE, 1.0)
    out = stage_p2_runs["out"]["rc0"]
    assert set(os.listdir(out)) == _expected_files(subjects)
    ck = compat.torch_load(stage_p2_runs["ckpt"])
    model = build_model(ModelConfig.from_dict(ck["model_config"])).eval()
    model.load_state_dict(ck["model"])
    assert model.stage.feature_pass == 2
    x = torch.from_numpy(images)[:, None]
    with torch.no_grad():
        cf = load_runtime(ck, model, "cpu").dense_fields(x, inverses=True, device="cpu")
        f1 = model.encode(x)
        d1 = FL.dense_maps(model, f1, GRID, device="cpu")
        g = model.encode(FL.warp_linear(x[:, 0], d1, GRID)[:, None])
        d2 = FL.dense_maps(model, g, GRID, device="cpu")
        pairs = _naive_stage_pairs(model, g, d2)
        pairs_p1 = _naive_stage_pairs(model, f1, cf.fwd)
    fwd_w = torch.from_numpy(_written_fwd(out, subjects))
    inv_w = torch.from_numpy(_written_inv(out, subjects))
    err_f = err_i = smax = gap = 0.0
    for i, (s, e) in enumerate(pairs):
        ref = RC.compose_mm(RC.compose_mm(s, d2[i], GRID), d1[i], GRID)
        err_f = max(err_f, float((fwd_w[i] - ref).abs().max()))
        err_i = max(err_i, float((inv_w[i] - RC.compose_mm(cf.inv[i], e, GRID)).abs().max()))
        smax = max(smax, float(torch.linalg.vector_norm(s, dim=-1).max()))
        gap = max(gap, float((s - pairs_p1[i][0]).abs().max()))
    print("\nstage export v2 pass2 (rc0 coarse): max |fwd - ref| %.3g mm, max |inv - ref| %.3g mm, max |s| %.3g mm, "
          "pass-1 reading differs by %.3g mm" % (err_f, err_i, smax, gap))
    assert err_f <= 1e-5 and err_i <= 1e-5
    assert 0.3 < smax < 2.0 and gap > 1e-3
    done = stage_p2_runs["done"]["rc0"]
    st = done["stage"]
    assert set(st) == {"context", "steps", "train", "margin", "diffeomorphic_by_construction", "timing_s", "gpu_peak",
                       "dense_rows", "nonfinite", "residual"}
    assert (st["context"], st["steps"], st["train"], st["margin"], st["nonfinite"]) == ("aligned", 7, "stage", 3, 0)
    assert st["dense_rows"] == N * int(np.prod(SHAPE))
    assert done["model_config"]["stage_features"] == "pass2" and done["cascade"]["passes"] == 2
    assert done["nonfinite"] == {"fwd": 0, "inv": 0} and done["recenter"] == {"rounds": 0}
    assert all(STAGE_KEYS <= set(p) for p in done["inverse"]["per_subject"])


def test_predict_cli_stage_pass2_quality_and_passes(processed, stage_p2_runs, tmp_path):
    """AC 11: --recenter 2 --svf-integration-grid fine --store-device cpu: interior inverse residual mean <= 0.05 mm,
    no det J <= 0 in fwd (moved image > 0) and inv (image > 0), 0 non-finite values; --cascade-passes 3 exits 0
    (3 passes, trained 2, files differ from K 2); check-convention xyz +++ mm and a template-only evaluator run
    (skipped without the sibling repo)."""
    subjects = find_subjects(processed)
    images, _, _ = load_group(subjects, SHAPE, 1.0)
    out = stage_p2_runs["out"]["rc2f"]
    assert set(os.listdir(out)) == _expected_files(subjects)
    done = stage_p2_runs["done"]["rc2f"]
    assert done["recenter"]["status"] == "ok" and done["nonfinite"] == {"fwd": 0, "inv": 0}
    assert done["svf_integration"] == FINE_INFO and done["stage"]["nonfinite"] == 0 and done["store_device"] == "cpu"
    assert done["model_config"]["stage_features"] == "pass2" and done["cascade"]["passes"] == 2
    fwd_w = torch.from_numpy(_written_fwd(out, subjects))
    inv_w = torch.from_numpy(_written_inv(out, subjects))
    interior = torch.zeros(SHAPE, dtype=torch.bool)
    interior[4:-4, 4:-4, 4:-4] = True
    inner, folds = [], []
    for i, s in enumerate(subjects):
        inner.append(RC.pair_residual_stats(fwd_w[i], inv_w[i], GRID, mask=interior)["residual_mean_mm"])
        moved = torch.from_numpy(np.asanyarray(nib.load(os.path.join(out, s["dir"] + "_moved.nii.gz")).dataobj))
        det_f = FL.jacobian_det_grid(fwd_w[i])
        det_i = FL.jacobian_det_grid(inv_w[i])
        folds.append((int((det_f[moved > 0] <= 0).sum()), int((det_i[torch.from_numpy(images[i]) > 0] <= 0).sum())))
    print("\nstage export v2 pass2 (rc2 fine, cpu store): interior residual mean %s mm; (fwd, inv) folds %s; "
          "centrality written %s" % ([round(v, 5) for v in inner], folds, done["recenter"]["centrality_written"]))
    assert max(inner) <= 0.05
    assert all(f == (0, 0) for f in folds)
    out3 = str(tmp_path / "stage_v2_p2_k3")
    _ok(_predict(_cli_base(stage_p2_runs["ckpt"], processed) + ["--out", out3, "--cascade-passes", "3"]
                 + CASCADE_FLAGS), "predict stage v2 pass2 --cascade-passes 3")
    assert set(os.listdir(out3)) == _expected_files(subjects)
    with open(os.path.join(out3, "predict.json")) as f:
        done3 = json.load(f)
    c = done3["cascade"]
    assert c["passes"] == 3 and c["trained_passes"] == 2 and len(c["pass_records"]) == 2
    assert done3["nonfinite"] == {"fwd": 0, "inv": 0} and done3["stage"]["nonfinite"] == 0
    a, b = _niftis(out3), _niftis(out)
    assert any(not np.array_equal(a[k], b[k]) for k in a)
    bgr = _bgr()
    _convention_best(bgr, processed, out, tmp_path, "stage_v2_p2")
    ev = _template_eval(bgr, processed, out, tmp_path, "stage_v2_p2")
    print("stage export v2 pass2 (rc2 fine): evaluator %s" % ev)
    assert ev["inv_inv"] < 0.05


def test_predict_cli_stage_pass2_rejections(processed, stage_p2_runs, tmp_path, capsys):
    """A pass-2 checkpoint without its recursive cascade record exits 2 (also with --recenter / --two-pass /
    --stream-export), and the V2 pass-2 checkpoint with --two-pass, --stream-export or --svf-velocity-scale 1.3
    exits 2, each before the output folder exists (design 5.3, 7)."""
    ck = compat.torch_load(stage_p2_runs["ckpt"])
    del ck["cascade"]
    nocascade = str(tmp_path / "stage_p2_no_cascade.pt")
    torch.save(ck, nocascade)
    v2 = stage_p2_runs["ckpt"]
    need = "stage_features pass2 needs a recursive cascade checkpoint (it has no 'cascade' record)"
    cases = ((nocascade, [], need),
             (nocascade, CASCADE_FLAGS, need),
             (nocascade, ["--two-pass"], need),
             (nocascade, ["--stream-export"], need),
             (v2, ["--two-pass"], "--two-pass"),
             (v2, ["--stream-export"] + CASCADE_FLAGS, "--stream-export does not support implicit-stage models yet"),
             (v2, ["--svf-velocity-scale", "1.3"], "--svf-velocity-scale"))
    for ck_path, extra, needle in cases:
        bad = str(tmp_path / "bad")
        rc = PR.run(_cli_base(ck_path, processed) + ["--out", bad] + extra)
        err = capsys.readouterr().err
        assert rc == 2, (ck_path, extra, err[-2000:])
        assert needle in err, err[-2000:]
        assert not os.path.exists(bad)
