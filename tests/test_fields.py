import importlib.util
import os
import sys

import numpy as np
import pytest
import torch
from scipy import ndimage

from inrgroup import fields as FL
from inrgroup.coords import Grid, voxel_center_points
from inrgroup.decoders import FiLMSiren
from inrgroup.model import ModelConfig, build_model
from tests.test_coords import _sibling_fields

GRID = Grid((13, 16, 11), 1.0)
ANISO = Grid((13, 16, 11), (1.0, 2.0, 1.5))


def _sibling_metrics():
    """The sibling evaluator's metrics module (loaded from its file, no bytecode written), or None."""
    cur = os.path.dirname(os.path.abspath(__file__))
    while True:
        cand = os.path.join(cur, "brain-group-rad", "evaluation", "metrics.py")
        if os.path.isfile(cand):
            break
        parent = os.path.dirname(cur)
        if parent == cur:
            return None
        cur = parent
    old = sys.dont_write_bytecode
    sys.dont_write_bytecode = True
    try:
        spec = importlib.util.spec_from_file_location("_bgr_eval_metrics", cand)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
    finally:
        sys.dont_write_bytecode = old
    return mod


def _random_field(shape, rng, amp, sigma=1.5):
    return np.stack([ndimage.gaussian_filter(rng.standard_normal(shape), sigma) * amp for _ in range(3)],
                    -1).astype(np.float32)


def _np_coords(disp_vox):
    return np.indices(disp_vox.shape[:3], dtype=np.float32) + np.moveaxis(disp_vox, -1, 0)


def test_grid_points(device):
    pts = torch.cat([x for _, x in FL.grid_points(ANISO, 500, device=device)])
    assert torch.allclose(pts, voxel_center_points(ANISO, device=device))
    starts = [s for s, _ in FL.grid_points(ANISO, 500)]
    assert starts == list(range(0, 13 * 16 * 11, 500))


@pytest.mark.parametrize("decoder", ["fourier", "siren"])
def test_dense_maps_equal_point_maps(device, decoder):
    cfg = ModelConfig(grid_shape=GRID.shape, enc_widths=(8, 12, 16), feature_scales=(2, 4, 8), feature_dim=8,
                      decoder=decoder, hidden=32, layers=3)
    torch.manual_seed(0)
    model = build_model(cfg).to(device).eval()
    dec = model.deformation.decoder
    g = torch.Generator().manual_seed(1)
    with torch.no_grad():
        for lin in [dec.out] + ([dec.film] if isinstance(dec, FiLMSiren) else []):
            lin.weight.copy_(torch.randn(lin.weight.shape, generator=g) * 0.1)
    images = torch.rand((3, 1) + GRID.shape, generator=torch.Generator().manual_seed(2)).to(device)
    with torch.no_grad():
        feats = model.encode(images)
        x = voxel_center_points(GRID, device=device)
        ref = (model.maps(feats, x) - x).reshape((3,) + GRID.shape + (3,))
    assert ref.abs().max() > 1e-3
    d = FL.dense_maps(model, feats, GRID, point_chunk=777, device=device)
    assert d.shape == (3,) + GRID.shape + (3,) and d.dtype == torch.float32
    assert torch.allclose(d, ref, atol=1e-5)
    d2 = FL.dense_maps(model, feats, GRID, point_chunk=1000, subject_chunk=2, device=device, out_device="cpu")
    assert d2.device.type == "cpu"
    assert torch.allclose(d2, ref.cpu(), atol=1e-5)
    assert d.mean(0).abs().max() < 1e-6                  # centered displacements
    # with_parts: centered_disp keeps the displacements path (identical output) and has no reg_disp.
    d3, reg = FL.dense_maps(model, feats, GRID, point_chunk=777, device=device, with_parts=True)
    assert reg is None and torch.equal(d3, d)


@pytest.mark.parametrize("residual", [True, False])
def test_dense_maps_with_parts_svf(device, residual):
    """svf_coarse: with_parts gives the same displacements and the dense residual r (None without)."""
    cfg = ModelConfig(grid_shape=GRID.shape, enc_widths=(8, 12, 16), feature_scales=(2, 4, 8), feature_dim=8,
                      hidden=32, layers=3, deformation="svf_coarse", svf_residual=residual)
    torch.manual_seed(0)
    model = build_model(cfg).to(device).eval()
    g = torch.Generator().manual_seed(1)
    with torch.no_grad():
        mods = [model.encoder.vel_head.conv] + ([model.deformation.decoder.out] if residual else [])
        for lin in mods:
            lin.weight.copy_(torch.randn(lin.weight.shape, generator=g) * 0.05)
    images = torch.rand((3, 1) + GRID.shape, generator=torch.Generator().manual_seed(2)).to(device)
    with torch.no_grad():
        feats = model.encode(images)
        x = voxel_center_points(GRID, device=device)
        parts = model.maps_parts(feats, x)
    d, reg = FL.dense_maps(model, feats, GRID, point_chunk=777, device=device, with_parts=True)
    plain = FL.dense_maps(model, feats, GRID, point_chunk=777, device=device)
    assert torch.equal(d, plain) and d.abs().max() > 1e-3
    assert torch.allclose(d, (parts.maps - x).reshape(d.shape), atol=1e-5)
    if residual:
        assert reg.shape == d.shape and reg.dtype == torch.float32 and reg.abs().max() > 1e-4
        assert torch.allclose(reg, parts.reg_disp.reshape(d.shape), atol=1e-6)
    else:
        assert reg is None


@pytest.mark.parametrize("grid", [GRID, ANISO], ids=["iso", "aniso"])
def test_warps_match_map_coordinates(device, rng, grid):
    n = 2
    s = np.array(grid.spacing, np.float32)
    imgs = rng.random((n,) + grid.shape).astype(np.float32)
    labs = rng.integers(0, 7, (n,) + grid.shape).astype(np.uint8)
    fwd = np.stack([_random_field(grid.shape, rng, 6.0) for _ in range(n)])    # mm, some points leave the grid
    out_l = FL.warp_linear(torch.from_numpy(imgs).to(device), torch.from_numpy(fwd).to(device), grid).cpu().numpy()
    out_n = FL.warp_nearest(torch.from_numpy(labs).to(device), torch.from_numpy(fwd).to(device), grid).cpu().numpy()
    assert out_n.dtype == np.uint8
    sib = _sibling_fields()
    outside = 0
    for i in range(n):
        coords = _np_coords(fwd[i] / s)
        ref_l = ndimage.map_coordinates(imgs[i], coords, order=1, mode="constant", cval=0.0, output=np.float32,
                                        prefilter=False)
        ref_n = ndimage.map_coordinates(labs[i], coords, order=0, mode="constant", cval=0.0, output=labs.dtype)
        assert np.max(np.abs(out_l[i] - ref_l)) < 1e-5
        frac = coords - np.floor(coords)
        tie = np.any(np.abs(frac - 0.5) < 1e-4, axis=0)
        assert tie.mean() < 0.01
        assert np.array_equal(out_n[i][~tie], ref_n[~tie])
        hi = (np.array(grid.shape) - 1)[:, None, None, None]
        outside += int((~np.all((coords >= 0) & (coords <= hi), axis=0)).sum())
        if sib is not None:
            assert np.max(np.abs(out_l[i] - sib.warp(imgs[i], fwd[i] / s, order=1))) < 1e-5
            assert np.array_equal(out_n[i][~tie], sib.warp(labs[i], fwd[i] / s, order=0)[~tie])
    assert outside > 100                                   # the zero-outside rule was exercised


def test_warp_zero_field_is_identity(device, rng):
    imgs = torch.from_numpy(rng.random((2,) + GRID.shape).astype(np.float32)).to(device)
    labs = torch.from_numpy(rng.integers(0, 5, (2,) + GRID.shape).astype(np.uint8)).to(device)
    zero = torch.zeros((2,) + GRID.shape + (3,), device=device)
    assert torch.allclose(FL.warp_linear(imgs, zero, GRID), imgs, atol=1e-6)
    assert torch.equal(FL.warp_nearest(labs, zero, GRID), labs)


def test_compose_grid_matches_evaluator(device, rng):
    a = _random_field(GRID.shape, rng, 4.0)
    b = _random_field(GRID.shape, rng, 4.0)                 # a pushes points outside: border clamping
    out = FL.compose_grid(torch.from_numpy(a).to(device), torch.from_numpy(b).to(device)).cpu().numpy()
    coords = _np_coords(a)
    ref = a + np.stack([ndimage.map_coordinates(b[..., c], coords, order=1, mode="nearest", prefilter=False)
                        for c in range(3)], -1)
    assert np.max(np.abs(out - ref)) < 1e-5
    hi = (np.array(GRID.shape) - 1)[:, None, None, None]
    assert (~np.all((coords >= 0) & (coords <= hi), axis=0)).sum() > 50
    sib = _sibling_fields()
    if sib is not None:
        assert np.max(np.abs(out - sib.compose(a, b))) < 1e-5


def _smooth_invertible(shape, rng, max_vox, sigma=4.0):
    f = np.stack([ndimage.gaussian_filter(rng.standard_normal(shape), sigma) for _ in range(3)], -1)
    return (f * (max_vox / np.sqrt((f ** 2).sum(-1)).max())).astype(np.float32)


@pytest.mark.parametrize("spacing", [(1.0, 1.0, 1.0), (1.0, 2.0, 1.5)], ids=["iso", "aniso"])
def test_invert_fixed_point(device, rng, spacing):
    grid = Grid((32, 30, 28), spacing)
    f_vox = _smooth_invertible(grid.shape, rng, 3.0)
    assert _np_jacobian(f_vox).min() > 0.2                  # a smooth, invertible test field
    s = np.array(spacing, np.float32)
    fwd = torch.from_numpy(f_vox * s).to(device)
    mask = torch.zeros(grid.shape, dtype=torch.bool, device=device)
    mask[4:-4, 4:-4, 4:-4] = True
    inv, st = FL.invert_fixed_point(fwd, grid, iters=50, tol=1e-4, mask=mask)
    assert inv.shape == fwd.shape and inv.dtype == torch.float32
    assert st["converged"] and 1 < st["iters"] < 50 and st["max_step"] < 1e-4
    sv = torch.tensor(spacing, device=device)
    res = FL.compose_grid(inv / sv, fwd / sv).abs().max(-1).values           # voxels
    assert float(res[4:-4, 4:-4, 4:-4].max()) < 1e-3
    assert st["residual_max_mm"] < 1e-3 * max(spacing) * 3 and st["nonconverged_frac"] == 0.0
    assert st["residual_mean_mm"] <= st["residual_max_mm"]
    # The forward composition (the evaluator's inv_err_fwd) is limited by trilinear interpolation
    # of the inverse (~0.04 voxel for this 3-voxel field), not by the fixed point.
    res_fwd = FL.compose_grid(fwd / sv, inv / sv).abs().max(-1).values
    assert float(res_fwd[6:-6, 6:-6, 6:-6].max()) < 0.1
    sib = _sibling_fields()
    if sib is not None:
        e = sib.norm_mm(sib.compose(inv.cpu().numpy() / s, f_vox), spacing)
        assert float(e[4:-4, 4:-4, 4:-4].max()) < 1e-3 * max(spacing) * 3


def test_invert_zero_field(device):
    inv, st = FL.invert_fixed_point(torch.zeros(GRID.shape + (3,), device=device), GRID)
    assert float(inv.abs().max()) == 0.0 and st["iters"] == 1 and st["converged"]


def _np_jacobian(u):
    g = [[np.gradient(u[..., c].astype(np.float64), axis=a) for a in range(3)] for c in range(3)]
    j = np.zeros(u.shape[:3] + (3, 3))
    for c in range(3):
        for a in range(3):
            j[..., c, a] = g[c][a] + (1.0 if a == c else 0.0)
    return np.linalg.det(j)


def test_jacobian_det_grid(device, rng):
    u = _random_field(GRID.shape, rng, 1.5)
    det = FL.jacobian_det_grid(torch.from_numpy(u).to(device)).cpu().numpy()
    assert det.dtype == np.float32 and det.shape == GRID.shape
    assert np.max(np.abs(det - _np_jacobian(u))) < 1e-4
    batched = FL.jacobian_det_grid(torch.from_numpy(np.stack([u, 2 * u])).to(device)).cpu().numpy()
    assert np.allclose(batched[0], det, atol=1e-6)
    assert np.max(np.abs(batched[1] - _np_jacobian(2 * u))) < 1e-4
    sib = _sibling_fields()
    if sib is not None:
        assert np.max(np.abs(det - sib.jacobian_det(u))) < 1e-5
    # Affine map: det(I + A) everywhere (incl. the one-sided borders).
    a = np.array([[0.1, 0.05, 0.0], [-0.02, -0.2, 0.1], [0.03, 0.0, 0.15]])
    p = np.indices(GRID.shape).astype(np.float64)
    ua = np.einsum("ca,axyz->xyzc", a, p).astype(np.float32)
    deta = FL.jacobian_det_grid(torch.from_numpy(ua).to(device)).cpu().numpy()
    assert np.max(np.abs(deta - np.linalg.det(np.eye(3) + a))) < 1e-5


def test_folding_pct(device):
    det = torch.tensor([[-1.0, 0.0, 0.5, 2.0]], device=device)
    mask = torch.tensor([[True, True, True, False]], device=device)
    assert FL.folding_pct(det, mask) == pytest.approx(200.0 / 3.0)
    assert np.isnan(FL.folding_pct(det, torch.zeros_like(mask)))


def _np_majority(labels, skip=None):
    keep = [i for i in range(labels.shape[0]) if i != skip]
    vals = np.unique(labels)
    counts = np.stack([(labels[keep] == v).sum(0) for v in vals])
    return vals[np.argmax(counts, axis=0)].astype(labels.dtype)   # argmax: first = smaller label on ties


def test_majority_vote(device, rng):
    labs = rng.integers(0, 4, (5, 6, 7, 5)).astype(np.uint8)
    labs[:, 0, 0, 0] = [3, 1, 3, 1, 2]                     # tie 1 vs 3 -> 1
    labs[:, 0, 0, 1] = [2, 2, 0, 0, 5]                     # tie 0 vs 2 -> 0
    t = torch.from_numpy(labs).to(device)
    full = FL.majority_vote(t).cpu().numpy()
    assert full.dtype == np.uint8
    assert np.array_equal(full, _np_majority(labs))
    assert full[0, 0, 0] == 1 and full[0, 0, 1] == 0
    sib = _sibling_metrics()
    mv = sib.MajorityVote(labs) if sib is not None else None
    if mv is not None:
        assert np.array_equal(full, mv.full())
    for i in range(5):
        loo = FL.majority_vote(t, loo_index=i).cpu().numpy()
        assert np.array_equal(loo, _np_majority(labs, skip=i))
        if mv is not None:
            assert np.array_equal(loo, mv.loo(i))


def test_hard_dice_per_label(device, rng):
    a = rng.integers(0, 5, (6, 7, 5)).astype(np.uint8)
    b = rng.integers(0, 5, (6, 7, 5)).astype(np.uint8)
    b[a == 2] = 2
    labels = [1, 2, 3, 4, 7]
    d = FL.hard_dice_per_label(torch.from_numpy(a).to(device), torch.from_numpy(b).to(device), labels).cpu().numpy()
    ref = []
    for l in labels:
        ma, mb = a == l, b == l
        tot = ma.sum() + mb.sum()
        ref.append(2.0 * (ma & mb).sum() / tot if tot else np.nan)
    assert np.allclose(d, ref, equal_nan=True)
    assert np.isnan(d[-1]) and d.dtype == np.float64
    sib = _sibling_metrics()
    if sib is not None:
        assert np.allclose(d, sib.dice_per_label(a, b, labels), equal_nan=True)
    assert FL.nanmean(torch.from_numpy(d)) == pytest.approx(np.nanmean(ref))
