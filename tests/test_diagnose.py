"""scripts/diagnose_folds.py (design 5.2, WP1): fold statistics, patch estimator and the CLI."""
import importlib.util
import json
import math
import os
import subprocess
import sys

import numpy as np
import pytest
import torch

from inrgroup import compat
from inrgroup import fields as FL
from inrgroup.coords import Grid
from inrgroup.dataio import GroupDataset, case_files, collate_group, read_manifest
from inrgroup.model import ModelConfig, build_model
from inrgroup.sampling import PatchSampler
from inrgroup.synthetic import write_npy_export
from inrgroup.validate import group_metrics
from tests.test_export import _small_checkpoint, _small_svf_checkpoint

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SCRIPT = os.path.join(REPO, "scripts", "diagnose_folds.py")
SHAPE = (24, 28, 24)


def _module():
    spec = importlib.util.spec_from_file_location("diagnose_folds", SCRIPT)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


DF = _module()


def _voxel_grid(shape, device):
    axes = [torch.arange(n, dtype=torch.float32, device=device) for n in shape]
    return torch.stack(torch.meshgrid(*axes, indexing="ij"), dim=-1)


def test_planted_fold_located(device):
    """One planted fold in label 2, 7-9 mm from the mask edge: all folds in that label and the
    [5, 10) mm bin, one cluster, a large |grad d| there."""
    shape = (32, 32, 32)
    p = _voxel_grid(shape, device)
    c = torch.tensor([23.0, 16.0, 16.0], device=device)
    r2 = ((p - c) ** 2).sum(-1)
    disp = torch.zeros(shape + (3,), device=device)
    disp[..., 0] = -3.0 * (p[..., 0] - c[0]) * torch.exp(-r2 / (2 * 1.5 ** 2))   # d d_x / dx = -3 at c
    mask = torch.zeros(shape, dtype=torch.bool, device=device)
    mask[1:31, 1:31, 1:31] = True
    labels = torch.zeros(shape, dtype=torch.int64, device=device)
    labels[1:16, 1:31, 1:31] = 1
    labels[16:31, 1:31, 1:31] = 2
    det = FL.jacobian_det_grid(disp)
    st = DF.fold_stats(det, mask, labels, disp, (1.0, 1.0, 1.0), n_labels=3)
    assert st["n_fold"] > 0
    assert st["fold_pct"] == pytest.approx(FL.folding_pct(det, mask), abs=1e-12)
    s = DF.summarize([st])
    assert s["labels"]["2"]["fold_share"] == 1.0 and s["labels"]["1"]["fold_share"] == 0.0
    assert s["labels"]["2"]["enrichment"] == pytest.approx(2.0)          # label 2 = half of the mask
    assert s["distance_bins"]["[5,10)"]["fold_share"] == 1.0
    assert s["clusters"]["count"] == 1 and s["clusters"]["max_size"] == st["n_fold"]
    assert s["median_grad_frob"]["folded"] > 1.0 > s["median_grad_frob"]["all"]
    assert s["neardet_pct"]["0.5"] >= s["neardet_pct"]["0.3"] >= s["neardet_pct"]["0.2"] >= s["fold_pct"]
    assert s["det_quantiles"]["0.0001"] < 0


def test_patch_estimate_uniform_rate(device):
    """A periodic field with det = 1 + 2 cos(2 pi x / L) folds on a third of space: the patch
    estimator and the dense grid give the same rate (statistical tolerance)."""
    grid = Grid((40, 24, 24), 1.0)
    period = 37.0 / 6.0
    amp = 2.0 / math.sin(2 * math.pi / period)       # central difference slope amplitude 2

    def disp_fn(x):
        x = x.to(device)
        d = torch.zeros_like(x)
        d[:, 0] = amp * torch.sin(2 * math.pi * x[:, 0] / period)
        return d[None]

    dense = torch.cat([disp_fn(x)[0] for _, x in FL.grid_points(grid, 100000, device=device)])
    det = FL.jacobian_det_grid(dense.reshape(grid.shape + (3,)))
    inner = torch.zeros(grid.shape, dtype=torch.bool, device=device)
    inner[1:-1, 1:-1, 1:-1] = True
    rate = FL.folding_pct(det, inner) / 100.0
    assert abs(rate - 1.0 / 3.0) < 0.05
    sampler = PatchSampler(grid, 32, 5, 1.0, None, 0.0, seed=0)
    pe = DF.patch_estimate(disp_fn, sampler, 32)
    assert pe["draws"] == 32 and pe["fold_pct"] == pytest.approx(100.0 * pe["fold_frac_mean"])
    assert abs(pe["fold_frac_mean"] - rate) < 0.05, (pe, rate)


def test_build_groups_rules():
    train = [("t%d" % i, "", "") for i in range(6)]
    val = [("v%d" % i, "", "") for i in range(5)]
    specs, skipped = DF.build_groups(train, val, val_n=2, val_groups=2, train_groups=2, group_size=4)
    names = [(s["group"], s["index"], [f[0] for f in s["files"]]) for s in specs]
    assert names == [("V8", 0, ["v0", "v1"]), ("V8", 1, ["v2", "v3"]), ("T8", 0, ["t0", "t1"]),
                     ("T8", 1, ["t2", "t3"]), ("T32", 0, ["t0", "t1", "t2", "t3"]), ("V32", 0, ["v0", "v1", "v2", "v3"])]
    assert skipped == []
    _, skipped = DF.build_groups(train, val[:3], val_n=2, val_groups=2, train_groups=2, group_size=4)
    assert [s["group"] for s in skipped] == ["V32"]
    with pytest.raises(ValueError):
        DF.build_groups(train, val, val_n=2, val_groups=2, train_groups=3, group_size=4)
    with pytest.raises(ValueError):
        DF.build_groups(train[:3], val, val_n=2, val_groups=2, train_groups=2, group_size=4)


# ------------------------------------------------------------------ CLI
@pytest.fixture(scope="module")
def export(tmp_path_factory):
    root = str(tmp_path_factory.mktemp("diag_export"))
    write_npy_export(root, n_train=4, n_val=3, shape=SHAPE, seed=3)
    return root


@pytest.fixture(scope="module")
def checkpoints(tmp_path_factory):
    d = tmp_path_factory.mktemp("diag_ckpt")
    disp, svf = str(d / "disp.pt"), str(d / "svf.pt")
    _small_checkpoint(disp, SHAPE)
    _small_svf_checkpoint(svf, SHAPE)
    return {"disp": disp, "svf": svf}


CLI = ["--val-n", "2", "--train-groups", "1", "--train-group-size", "4", "--n-classes", "5", "--patches", "4",
       "--patch-size", "5", "--estimator-draws", "3", "--point-chunk", "4096", "--subject-chunk", "2"]


def _diagnose(export, ckpt, out, device="cpu", extra=()):
    cmd = [sys.executable, SCRIPT, "--checkpoint", ckpt, "--export-root", export, "--device", device,
           "--out", str(out)] + CLI + list(extra)
    return subprocess.run(cmd, cwd=REPO, capture_output=True, text=True, timeout=600, stdin=subprocess.DEVNULL)


def test_cli_groups_and_dense_equality(export, checkpoints, tmp_path, device):
    out = tmp_path / "diag.json"
    res = _diagnose(export, checkpoints["disp"], out, device.type)
    assert res.returncode == 0, res.stdout[-3000:] + res.stderr[-3000:]
    assert "WARNING" in res.stderr and "V32 skipped" in res.stderr
    assert "fold%" in res.stdout                                         # the table
    with open(out) as f:
        rep = json.load(f)
    assert rep["step"] == 7
    recs = {(r["group"], r["index"]): r for r in rep["records"]}
    assert sorted(recs) == [("T32", 0), ("T8", 0), ("V8", 0)]
    assert {r["size"] for r in rep["records"]} == {2, 4} and recs[("T32", 0)]["size"] == 4
    assert all(r["step"] == 7 for r in rep["records"])
    t8, t32 = recs[("T8", 0)]["subjects"], recs[("T32", 0)]["subjects"]
    assert set(t8) < set(t32)
    assert [s["group"] for s in rep["skipped"]] == ["V32"]
    comp = rep["comparisons"]
    assert comp["group_size_T8_vs_T32"]["subjects"] == 2 and comp["group_size_V8_vs_V32"] is None
    assert comp["sampling_bias_T32_patch_vs_dense"]["patch_fold_pct"] == recs[("T32", 0)]["patch_estimate"]["fold_pct"]
    assert comp["generalisation_V8_vs_T8"] is not None
    assert recs[("T32", 0)]["patch_estimate"]["draws"] == 3

    # The 2-subject record equals a direct dense_maps evaluation of that group.
    ck = compat.torch_load(checkpoints["disp"])
    model = build_model(ModelConfig.from_dict(ck["model_config"])).to(device).eval()
    model.load_state_dict(ck["model"])
    files = case_files(read_manifest(os.path.join(export, "export_manifest.csv")), export, "train", "train18")[:2]
    assert [f[0] for f in files] == t8
    ds = GroupDataset(files)
    images, labels = collate_group([ds[j] for j in range(2)])
    with torch.no_grad():
        feats = model.encode(images, chunk=2, store_device=device)
        fwd = FL.dense_maps(model, feats, model.grid, 4096, 2, device=device)
    m = group_metrics(images.to(device), labels.to(device), fwd, model.grid, n_classes=5)
    rec = recs[("T8", 0)]
    assert rec["fold_pct"] == pytest.approx(m["fold_pct"], abs=1e-12)
    assert rec["neardet_pct"]["0.3"] == pytest.approx(m["neardet_pct"], abs=1e-12)
    assert rec["neardet_pct"]["0.2"] == pytest.approx(m["neardet02_pct"], abs=1e-12)
    wi = FL.warp_linear(images[:, 0].to(device), fwd, model.grid)
    mask = (wi > 0).sum(0) * 2 >= 2
    assert rec["atlas_mask_voxels"] == int(mask.sum())
    med = [float(torch.linalg.vector_norm(fwd[i], dim=-1)[mask].median()) for i in range(2)]
    assert med[0] > 0
    assert rec["median_abs_disp_mm"]["all"] == pytest.approx(float(np.mean(med)), rel=1e-5)


def test_cli_svf_checkpoint(export, checkpoints, tmp_path):
    out = tmp_path / "diag_svf.json"
    res = _diagnose(export, checkpoints["svf"], out)
    assert res.returncode == 0, res.stdout[-3000:] + res.stderr[-3000:]
    with open(out) as f:
        rep = json.load(f)
    assert rep["model_config"]["deformation"] == "svf_coarse" and rep["step"] == 5
    assert sorted(r["group"] for r in rep["records"]) == ["T32", "T8", "V8"]
    for r in rep["records"]:
        assert r["fold_pct"] is not None and r["median_abs_disp_mm"]["all"] > 0


def test_cli_patch_align(export, checkpoints, tmp_path):
    """--patch-align voxel runs and is recorded; the default follows the checkpoint (off here)."""
    reps = {}
    for name, extra in (("default", []), ("voxel", ["--patch-align", "voxel"])):
        out = tmp_path / ("diag_align_%s.json" % name)
        res = _diagnose(export, checkpoints["disp"], out, extra=extra)
        assert res.returncode == 0, res.stdout[-3000:] + res.stderr[-3000:]
        with open(out) as f:
            reps[name] = json.load(f)
    assert reps["default"]["patch_sampler"]["align"] == "off"
    assert reps["voxel"]["patch_sampler"]["align"] == "voxel"
    for a, b in zip(reps["default"]["records"], reps["voxel"]["records"]):   # same dense fields
        assert a["group"] == b["group"] and a["fold_pct"] == b["fold_pct"]


def test_train_parser_patch_align():
    from inrgroup.train import build_parser
    base = ["--export-root", "e", "--run-dir", "r"]
    assert build_parser().parse_args(base).patch_align == "off"
    assert build_parser().parse_args(base + ["--patch-align", "voxel"]).patch_align == "voxel"
    with pytest.raises(SystemExit):
        build_parser().parse_args(base + ["--patch-align", "grid"])


def test_cli_exit_2(export, checkpoints, tmp_path):
    out = tmp_path / "x.json"
    res = _diagnose(export, str(tmp_path / "missing.pt"), out)
    assert res.returncode == 2 and "not found" in res.stderr
    res = _diagnose(export, checkpoints["disp"], out, extra=["--train-groups", "3"])     # G 4 < 2 x 3
    assert res.returncode == 2 and "--train-group-size" in res.stderr
    res = _diagnose(export, checkpoints["disp"], out, extra=["--train-group-size", "5"])  # only 4 train cases
    assert res.returncode == 2 and "training cases" in res.stderr
    bad = str(tmp_path / "bad.pt")
    torch.save({"model": {}, "step": 1}, bad)
    res = _diagnose(export, bad, out)
    assert res.returncode == 2 and "model_config" in res.stderr
    assert not out.exists()


def test_cli_cascade_checkpoint_refused(export, checkpoints, tmp_path):
    """Cascade checkpoints exit 2 (the patch estimates assume a single model, cascade design 10);
    a 'cascade' record with mode none is a plain checkpoint."""
    from inrgroup.cascade import CascadeConfig
    ck = compat.torch_load(checkpoints["svf"])
    ck["cascade"] = CascadeConfig(mode="recursive", passes=2, recursive_grad="full").to_dict()
    casc = str(tmp_path / "cascade.pt")
    torch.save(ck, casc)
    out = tmp_path / "x.json"
    res = _diagnose(export, casc, out)
    assert res.returncode == 2 and "cascade checkpoints are not supported" in res.stderr, res.stderr[-2000:]
    assert not out.exists()
    ck["cascade"] = CascadeConfig().to_dict()
    plain = str(tmp_path / "mode_none.pt")
    torch.save(ck, plain)
    res = _diagnose(export, plain, out)
    assert res.returncode == 0, res.stdout[-3000:] + res.stderr[-3000:]


def test_cli_stage_checkpoint_refused(export, tmp_path):
    """Implicit-stage checkpoints exit 2 before anything is written (implicit-group-stage design 8.4)."""
    from tests.test_export import _small_stage_checkpoint
    ck = _small_stage_checkpoint(str(tmp_path / "stage.pt"), SHAPE)
    out = tmp_path / "stage.json"
    res = _diagnose(export, ck, out)
    assert res.returncode == 2, res.stderr[-2000:]
    assert "scripts/diagnose_folds.py does not support implicit-stage models yet" in res.stderr, res.stderr[-2000:]
    assert not out.exists()
