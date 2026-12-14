"""Export in the MultiMorph layout, checked by the sibling project's own evaluator (design 12)."""
import json
import os
import subprocess
import sys

import nibabel as nib
import numpy as np
import pytest
import torch

from inrgroup.coords import Grid, voxel_center_points
from inrgroup.dataio import find_subjects
from inrgroup.deformation import DeformationModel
from inrgroup.encoder import GroupFeatures
from inrgroup.evaluator import CONVENTION_FLAGS, field_templates, find_bgr_repo, run_evaluator
from inrgroup.model import ModelConfig, build_model
from inrgroup.predict import ExportOptions, export_group, load_group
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


def _eval_run(bgr, processed, out, res_dir, method, cwd):
    fwd, inv, _ = field_templates(out)
    argv = ["run", "--processed-dir", processed, "--method", method, "--fwd", fwd, "--inv", inv,
            "--atlas", os.path.join(out, "atlas.nii.gz"), "--atlas-seg", os.path.join(out, "atlas_seg.nii.gz")]
    argv += CONVENTION_FLAGS + ["--pairs", "all", "--out", res_dir]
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
