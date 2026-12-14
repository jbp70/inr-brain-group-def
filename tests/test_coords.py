import importlib.util
import os
import sys

import numpy as np
import pytest
import torch
from scipy import ndimage

from inrgroup.coords import (Grid, coarse_shape, mm_to_norm, mm_to_vox, norm_to_grid, sample_features,
                             sample_features_points, sample_volume, vox_to_mm, voxel_center_points)

GRID = Grid((12, 14, 10), (1.0, 1.0, 1.0))
ANISO = Grid((12, 14, 10), (1.0, 2.0, 1.5))


def _np_warp(vol, disp_vox):
    """Numpy reimplementation of the evaluator's fields.warp (order 1): out(p) = vol(p + disp(p))."""
    coords = np.indices(vol.shape, dtype=np.float32) + np.moveaxis(disp_vox, -1, 0)
    return ndimage.map_coordinates(vol.astype(np.float32), coords, order=1, mode="constant", cval=0.0,
                                   output=np.float32, prefilter=False)


def _sibling_fields():
    """The sibling evaluator's fields module (loaded from its file, no bytecode written), or None."""
    cur = os.path.dirname(os.path.abspath(__file__))
    while True:
        cand = os.path.join(cur, "brain-group-rad", "evaluation", "fields.py")
        if os.path.isfile(cand):
            break
        parent = os.path.dirname(cur)
        if parent == cur:
            return None
        cur = parent
    old = sys.dont_write_bytecode
    sys.dont_write_bytecode = True
    try:
        spec = importlib.util.spec_from_file_location("_bgr_eval_fields", cand)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
    finally:
        sys.dont_write_bytecode = old
    return mod


def _smooth_volume(shape, rng, sigma=1.5):
    return ndimage.gaussian_filter(rng.random(shape), sigma).astype(np.float32)


def test_grid_geometry():
    g = Grid((160, 224, 192), 1.0)
    assert g.spacing == (1.0, 1.0, 1.0)
    assert g.center() == (79.5, 111.5, 95.5)
    assert ANISO.half_extent_mm() == (5.5, 13.0, 6.75)
    assert coarse_shape((160, 224, 192), 4) == (40, 56, 48)
    assert coarse_shape((12, 14, 9), 8) == (2, 2, 2)


def test_round_trips(device):
    for grid in (GRID, ANISO):
        p = torch.rand(100, 3, device=device, dtype=torch.float64) * torch.tensor(
            [n - 1 for n in grid.shape], device=device, dtype=torch.float64)
        x = vox_to_mm(p, grid)
        assert torch.allclose(mm_to_vox(x, grid), p, atol=1e-12)
        xn = mm_to_norm(x, grid)
        half = torch.tensor(grid.half_extent_mm(), device=device, dtype=torch.float64)
        assert torch.allclose(xn * half, x, atol=1e-12)
        corners = torch.tensor([[0, 0, 0], [n - 1 for n in grid.shape]], device=device, dtype=torch.float64)
        cn = mm_to_norm(vox_to_mm(corners, grid), grid)
        assert torch.allclose(cn, torch.tensor([[-1.0] * 3, [1.0] * 3], device=device, dtype=torch.float64))
        assert torch.equal(norm_to_grid(xn), xn[..., [2, 1, 0]])


def test_voxel_center_points_order(device):
    pts = voxel_center_points(ANISO, device=device).reshape(12, 14, 10, 3)
    p = torch.tensor([3.0, 7.0, 2.0], device=device)
    assert torch.allclose(pts[3, 7, 2], vox_to_mm(p, ANISO))
    assert torch.allclose(pts[0, 0, 0], -torch.tensor(ANISO.half_extent_mm(), device=device))


def test_sample_volume_voxel_centers(device, rng):
    vol = torch.from_numpy(rng.random((2, 3) + GRID.shape).astype(np.float32)).to(device)
    pts = voxel_center_points(GRID, device=device)
    out = sample_volume(vol, pts, GRID)                       # shared points [K, 3]
    ref = vol.reshape(2, 3, -1).transpose(1, 2)
    assert out.shape == (2, pts.shape[0], 3)
    assert torch.allclose(out, ref, atol=1e-6)


def test_sample_volume_voxel_centers_full_grid(rng):
    grid = Grid((160, 224, 192), 1.0)
    vol = torch.from_numpy(rng.random((1, 1) + grid.shape))  # float64
    pts = voxel_center_points(grid, dtype=torch.float64)
    out = sample_volume(vol, pts[None], grid)
    assert torch.max(torch.abs(out[0, :, 0] - vol.reshape(-1))).item() < 1e-10


def test_sample_volume_linear_ramp(device, rng):
    grid = ANISO
    coef = np.array([0.05, -0.03, 0.02])
    p = np.indices(grid.shape).astype(np.float64)
    ramp = (coef[:, None, None, None] * p).sum(0) + 0.3
    vol = torch.from_numpy(ramp.astype(np.float32))[None, None].to(device)
    pv = rng.random((500, 3)) * (np.array(grid.shape) - 1)
    x = vox_to_mm(torch.from_numpy(pv), grid).float().to(device)
    out = sample_volume(vol, x[None], grid)[0, :, 0].cpu().numpy()
    assert np.max(np.abs(out - (pv @ coef + 0.3))) < 1e-5


def test_sample_volume_matches_map_coordinates(device, rng):
    vol = rng.random(GRID.shape).astype(np.float32)
    pv = 1.0 + rng.random((400, 3)) * (np.array(GRID.shape) - 3)
    ref = ndimage.map_coordinates(vol, pv.T, order=1, mode="constant", cval=0.0, prefilter=False)
    x = vox_to_mm(torch.from_numpy(pv), GRID).float().to(device)
    out = sample_volume(torch.from_numpy(vol)[None, None].to(device), x[None], GRID)[0, :, 0].cpu().numpy()
    assert np.max(np.abs(out - ref)) < 1e-5


@pytest.mark.parametrize("grid", [GRID, ANISO], ids=["iso", "aniso"])
def test_pull_matches_evaluator_warp(device, rng, grid):
    vol = _smooth_volume(grid.shape, rng)
    fwd_mm = np.stack([ndimage.gaussian_filter(rng.standard_normal(grid.shape), 2.0) * 20.0 for _ in range(3)], -1)
    fwd_mm = fwd_mm.astype(np.float32)
    s = np.array(grid.spacing, dtype=np.float32)
    ref = _np_warp(vol, fwd_mm / s)
    pts = voxel_center_points(grid, device=device) + torch.from_numpy(fwd_mm).to(device).reshape(-1, 3)
    out = sample_volume(torch.from_numpy(vol)[None, None].to(device), pts[None], grid)
    out = out[0, :, 0].reshape(grid.shape).cpu().numpy()
    # Compare >= 2 voxels from the border and where the pulled point lies inside the grid (the
    # zero-padding conventions of grid_sample and map_coordinates differ only outside).
    q = np.indices(grid.shape) + np.moveaxis(fwd_mm / s, -1, 0)
    hi = (np.array(grid.shape) - 1)[:, None, None, None]
    keep = np.all((q >= 0) & (q <= hi), axis=0)
    inner = np.zeros(grid.shape, bool)
    inner[2:-2, 2:-2, 2:-2] = True
    keep &= inner
    assert keep.sum() > 0.5 * inner.sum()
    assert np.max(np.abs(out - ref)[keep]) < 1e-5
    sib = _sibling_fields()
    if sib is not None:
        ref_sib = sib.warp(vol, fwd_mm / s, order=1)
        assert np.max(np.abs(out - ref_sib)[keep]) < 1e-5


def test_sample_features_alignment(device, rng):
    grid = Grid((13, 16, 11), 1.0)
    p = np.indices(grid.shape).astype(np.float64)
    coef = np.array([0.04, 0.03, -0.05])
    ramp = (coef[:, None, None, None] * p).sum(0)
    smooth = (np.sin(2 * np.pi * p[0] / 26.0) * np.cos(2 * np.pi * p[1] / 32.0)
              + np.sin(2 * np.pi * p[2] / 22.0))
    vols = np.stack([ramp, smooth])[None].astype(np.float32)            # [1, 2, X, Y, Z]
    factors = (1, 2, 4)
    grids = [torch.from_numpy(np.ascontiguousarray(vols[..., ::f, ::f, ::f])).to(device) for f in factors]
    grids = [g.expand(3, -1, -1, -1, -1).contiguous() for g in grids]   # N = 3 identical subjects
    for f, g in zip(factors, grids):
        assert tuple(g.shape[2:]) == coarse_shape(grid.shape, f)
    # Points inside the region covered by every coarse grid (fine index <= f (m - 1)).
    upper = np.min([[f * (m - 1) for m in coarse_shape(grid.shape, f)] for f in factors], axis=0)
    pv = rng.random((300, 3)) * upper
    x = vox_to_mm(torch.from_numpy(pv), grid).float().to(device)
    out = sample_features(grids, factors, x, grid)
    assert out.shape == (3, 300, 2 * len(factors))
    fine = sample_volume(torch.from_numpy(vols).to(device), x, grid)[0]   # [K, 2]
    assert torch.allclose(out[0, :, 0:2], fine, atol=1e-5)               # factor 1 = sample_volume
    exact_ramp = torch.from_numpy(pv @ coef).float().to(device)
    for li, f in enumerate(factors):
        assert torch.max(torch.abs(out[:, :, 2 * li] - exact_ramp)).item() < 1e-5
        # Trilinear error bound h^2 / 8 * sum_a max |f_aa| (= 0.0224 h^2 here) for both samplings.
        err = torch.max(torch.abs(out[:, :, 2 * li + 1] - fine[:, 1])).item()
        assert err < 0.025 * (f * f + 1), (f, err)
    # Group-mean grids with B = 1.
    out1 = sample_features([g[:1] for g in grids], factors, x, grid)
    assert out1.shape == (1, 300, 6)
    assert torch.allclose(out1[0], out[0])
    # Misaligned shapes are rejected.
    with pytest.raises(ValueError):
        sample_features([grids[1][..., :-1]], (2,), x, grid)


def test_sample_features_points(device, rng):
    grid = ANISO
    n, k = 3, 200
    factors = (2, 4)
    grids = [torch.from_numpy(rng.random((n, 2) + coarse_shape(grid.shape, f))).float().to(device)
             for f in factors]
    x = vox_to_mm(torch.from_numpy(rng.random((k, 3)) * (np.array(grid.shape) - 1)), grid).float().to(device)
    # Identical points for every subject: exactly sample_features.
    out = sample_features_points(grids, factors, x.unsqueeze(0).expand(n, -1, -1), grid)
    assert out.shape == (n, k, 4)
    assert torch.equal(out, sample_features(grids, factors, x, grid))
    # A coarse field linear in the fine index p (voxel q at fine index f q), different per subject,
    # read at different points per subject inside the covered region (fine index <= f (m - 1)).
    f = 2
    m = coarse_shape(grid.shape, f)
    q = np.indices(m).astype(np.float64)
    coef = rng.normal(size=(n, 3))
    off = rng.normal(size=n)
    lin = np.stack([(coef[i][:, None, None, None] * f * q).sum(0) + off[i] for i in range(n)])[:, None]
    g = torch.from_numpy(lin).to(device)                                            # float64
    upper = np.array([f * (mi - 1) for mi in m], np.float64)
    pv = rng.random((n, k, 3)) * upper
    pts = vox_to_mm(torch.from_numpy(pv), grid).to(device)
    got = sample_features_points([g], (f,), pts, grid)[..., 0].cpu().numpy()
    want = (pv * coef[:, None, :]).sum(-1) + off[:, None]
    assert np.max(np.abs(got - want)) <= 1e-10
    # Shape errors: subject count, point layout, misaligned grid, grids / factors mismatch.
    with pytest.raises(ValueError):
        sample_features_points(grids, factors, x.unsqueeze(0).expand(n - 1, -1, -1), grid)
    with pytest.raises(ValueError):
        sample_features_points(grids, factors, x, grid)
    with pytest.raises(ValueError):
        sample_features_points([grids[0][..., :-1]], (2,), x.unsqueeze(0).expand(n, -1, -1), grid)
    with pytest.raises(ValueError):
        sample_features_points(grids, (2,), x.unsqueeze(0).expand(n, -1, -1), grid)
