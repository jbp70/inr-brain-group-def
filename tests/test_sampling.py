import numpy as np
import pytest
import torch
import torch.nn.functional as F

from inrgroup.coords import Grid, mm_to_vox, sample_volume, vox_to_mm
from inrgroup.sampling import PatchSampler, sample_labels_onehot

GRID = Grid((12, 14, 10), (1.0, 1.0, 1.0))
BIG = Grid((40, 48, 36), (1.0, 1.0, 1.0))


def _onehot_volume(labels, n_classes):
    return F.one_hot(labels.long(), n_classes).permute(0, 4, 1, 2, 3).float()


def _points(rng, grid, n, k, margin):
    """[n, k, 3] mm points over the grid extended by ``margin`` voxels on each side."""
    pv = -margin + rng.random((n, k, 3)) * (np.array(grid.shape) - 1 + 2 * margin)
    return vox_to_mm(torch.from_numpy(pv), grid).float()


def test_label_sampler_equals_grid_sample(device, rng):
    labels = torch.from_numpy(rng.integers(0, 19, (2,) + GRID.shape).astype(np.uint8)).to(device)
    pts = _points(rng, GRID, 2, 2000, margin=1.5).to(device)
    # float64: the two samplers agree to rounding (the 1e-6 acceptance bound with a wide margin).
    out64 = sample_labels_onehot(labels, pts.double(), GRID, 19)
    ref64 = sample_volume(_onehot_volume(labels, 19).double(), pts.double(), GRID)
    assert torch.max(torch.abs(out64 - ref64)).item() < 1e-10
    # float32: grid_sample's normalize / unnormalize round trip of the coordinates adds ~1e-6.
    out = sample_labels_onehot(labels, pts, GRID, 19)
    ref = sample_volume(_onehot_volume(labels, 19), pts, GRID)
    assert out.shape == (2, 2000, 19) and out.dtype == torch.float32
    assert torch.max(torch.abs(out - ref)).item() < 5e-6
    # Inside the grid the class probabilities sum to 1; far outside everything is 0.
    v = mm_to_vox(pts, GRID)
    hi = torch.tensor([n - 1 for n in GRID.shape], device=device)
    inside = ((v >= 0) & (v <= hi)).all(-1)
    assert torch.allclose(out.sum(-1)[inside], torch.ones_like(out.sum(-1)[inside]), atol=1e-6)
    far = torch.full((2, 5, 3), 50.0, device=device)
    assert torch.count_nonzero(sample_labels_onehot(labels, far, GRID, 19)) == 0


def test_label_sampler_gradient(device, rng):
    labels = torch.from_numpy(rng.integers(0, 5, (2,) + GRID.shape).astype(np.uint8)).to(device)
    base = _points(rng, GRID, 2, 500, margin=0.8).to(device)
    r = torch.randn(2, 500, 5, device=device)
    p1 = base.clone().requires_grad_(True)
    (sample_labels_onehot(labels, p1, GRID, 5) * r).sum().backward()
    p2 = base.clone().requires_grad_(True)
    (sample_volume(_onehot_volume(labels, 5), p2, GRID) * r).sum().backward()
    assert torch.allclose(p1.grad, p2.grad, atol=1e-4, rtol=1e-4)
    assert p1.grad.abs().sum() > 0


def test_patches_inside_and_lattice(device):
    sampler = PatchSampler(GRID, n_patches=20, patch_size=5, patch_spacing=1.5, seed=3)
    half = torch.tensor(GRID.half_extent_mm())
    for step in range(10):
        x, shape = sampler.sample(step, device=device)
        assert shape == (20, 5, 5, 5)
        assert x.shape == (20 * 125, 3) and x.dtype == torch.float32 and x.device.type == device.type
        assert bool((x.abs().cpu() <= half + 1e-5).all())
        lat = x.reshape(20, 5, 5, 5, 3)
        for a in range(3):
            diff = lat.narrow(a + 1, 1, 4) - lat.narrow(a + 1, 0, 4)
            expect = torch.zeros(3, device=device)
            expect[a] = 1.5
            assert torch.allclose(diff, expect.expand_as(diff), atol=1e-5)


def test_patch_does_not_fit():
    with pytest.raises(ValueError):
        PatchSampler(GRID, 4, 11, patch_spacing=1.0)


def test_foreground_fraction(rng):
    mask = np.zeros(BIG.shape, bool)
    mask[15:22, 20:26, 14:20] = True            # interior box (2.4 % of the grid)
    sampler = PatchSampler(BIG, n_patches=1000, patch_size=3, fg_mask=mask, fg_fraction=0.8, seed=1)
    x, _ = sampler.sample(0)
    centers = x.reshape(1000, 27, 3)[:, 13]     # middle lattice point of each 3^3 patch
    v = mm_to_vox(centers.double(), BIG).numpy()
    lo, hi = np.array([15, 20, 14]) - 0.5, np.array([21, 25, 19]) + 0.5
    frac = np.all((v >= lo) & (v <= hi), axis=1).mean()
    box_frac = mask.mean()
    assert 0.8 <= frac <= 0.8 + 0.2 * box_frac + 0.03, frac
    # Tensor masks are accepted too.
    x2, _ = PatchSampler(BIG, 1000, 3, fg_mask=torch.from_numpy(mask), fg_fraction=0.8, seed=1).sample(0)
    assert torch.equal(x, x2)


def test_determinism():
    a = PatchSampler(GRID, 8, 5, seed=7)
    b = PatchSampler(GRID, 8, 5, seed=7)
    c = PatchSampler(GRID, 8, 5, seed=8)
    assert torch.equal(a.sample(4)[0], b.sample(4)[0])
    assert torch.equal(a.sample(4)[0], a.sample(4)[0])
    assert not torch.equal(a.sample(4)[0], a.sample(5)[0])
    assert not torch.equal(a.sample(4)[0], c.sample(4)[0])


ODD_ANISO = Grid((13, 16, 11), (1.0, 0.5, 2.0))   # odd / even sizes, anisotropic spacing


def _on_voxel_centers(x, grid, tol=1e-4):
    v = mm_to_vox(x.double().cpu(), grid)
    hi = torch.tensor([n - 1 for n in grid.shape], dtype=torch.float64)
    return bool((torch.abs(v - torch.round(v)) <= tol).all()) and bool(((v >= -tol) & (v <= hi + tol)).all())


@pytest.mark.parametrize("grid,k,h", [(GRID, 5, 1.0), (GRID, 4, 1.0), (BIG, 11, 1.0), (BIG, 4, 2.0),
                                      (ODD_ANISO, 3, 2.0), (ODD_ANISO, 4, 2.0)])
def test_voxel_aligned_patches(device, grid, k, h):
    """align='voxel': every lattice point is a voxel center inside the grid, the patches are the
    'off' patches shifted by at most half a voxel per axis (same random draws), the lattice keeps
    its spacing, and flips keep the alignment."""
    off = PatchSampler(grid, 30, k, patch_spacing=h, seed=5)
    vox = PatchSampler(grid, 30, k, patch_spacing=h, seed=5, align="voxel")
    sp = torch.tensor(grid.spacing, dtype=torch.float32, device=device)
    for step in range(6):
        for flips in [(False, False, False), (True, False, True), (False, True, False)]:
            x0, shape0 = off.sample(step, flips, device=device)
            x1, shape1 = vox.sample(step, flips, device=device)
            assert shape1 == shape0 and x1.shape == x0.shape and x1.dtype == torch.float32
            assert _on_voxel_centers(x1, grid), (step, flips)
            shift = (x1 - x0).reshape(30, -1, 3)
            assert torch.allclose(shift, shift[:, :1].expand_as(shift), atol=1e-4)   # one shift per patch
            assert bool((shift[:, 0].abs() <= sp / 2 + 1e-4).all())
            lat = x1.reshape(30, k, k, k, 3)
            for a in range(3):
                diff = lat.narrow(a + 1, 1, k - 1) - lat.narrow(a + 1, 0, k - 1)
                expect = torch.zeros(3, device=device)
                expect[a] = h
                assert torch.allclose(diff, expect.expand_as(diff), atol=1e-4)


def test_voxel_alignment_default_unchanged():
    a = PatchSampler(BIG, 16, 5, seed=4)
    b = PatchSampler(BIG, 16, 5, seed=4, align="off")
    assert a.align == "off" and torch.equal(a.sample(3)[0], b.sample(3)[0])
    assert not _on_voxel_centers(a.sample(3)[0], BIG)          # continuous offsets by default


def test_voxel_alignment_rejects_bad_settings():
    with pytest.raises(ValueError):
        PatchSampler(GRID, 4, 5, patch_spacing=1.5, align="voxel")   # not a multiple of 1 mm
    with pytest.raises(ValueError):
        PatchSampler(ODD_ANISO, 4, 3, patch_spacing=1.0, align="voxel")  # not a multiple of 2 mm
    with pytest.raises(ValueError):
        PatchSampler(GRID, 4, 5, align="grid")


FLIPS = [(False, False, False), (True, False, True), (False, True, False)]


@pytest.mark.parametrize("align", ["off", "voxel"])
def test_margin_zero_equals_default_sampler(device, align):
    for seed in (0, 3):
        ref = PatchSampler(BIG, 6, 5, seed=seed, align=align)
        zero = PatchSampler(BIG, 6, 5, seed=seed, align=align, margin=0)
        for step in (0, 4):
            for flips in FLIPS:
                x_ref, shape = ref.sample(step, flips, device=device)
                assert torch.equal(zero.sample(step, flips, device=device)[0], x_ref)
                x, ps, x_enl, es = zero.sample_stage(step, flips, device=device)
                assert ps == shape and es == shape
                assert torch.equal(x, x_ref) and torch.equal(x_enl, x_ref)


@pytest.mark.parametrize("align", ["off", "voxel"])
@pytest.mark.parametrize("grid,k,h,margin", [(BIG, 5, 1.0, 3), (BIG, 11, 1.0, 3), (BIG, 4, 2.0, 2),
                                             (ODD_ANISO, 2, 2.0, 1)])
def test_sample_stage_enlarged_lattices(device, align, grid, k, h, margin):
    """The inner block of every enlarged lattice equals the patch bit for bit (and `sample`'s points),
    the enlarged lattices lie inside the grid (on voxel centres with align 'voxel') and increase along
    every axis, also for flipped groups."""
    sampler = PatchSampler(grid, 7, k, patch_spacing=h, seed=2, align=align, margin=margin)
    k2 = k + 2 * margin
    half = torch.tensor(grid.half_extent_mm(), dtype=torch.float64)
    for step in (0, 1, 5):
        for flips in FLIPS:
            x, ps, x_enl, es = sampler.sample_stage(step, flips, device=device)
            assert ps == (7, k, k, k) and es == (7, k2, k2, k2) and es == sampler.enl_shape
            assert x_enl.shape == (7 * k2 ** 3, 3) and x_enl.dtype == torch.float32
            assert torch.equal(x, sampler.sample(step, flips, device=device)[0])
            lat = x_enl.reshape(7, k2, k2, k2, 3)
            inner = lat[:, margin:margin + k, margin:margin + k, margin:margin + k].reshape(-1, 3)
            assert torch.equal(inner, x)
            assert bool((x_enl.double().abs().cpu() <= half + 1e-5).all())
            if align == "voxel":
                assert _on_voxel_centers(x_enl, grid)
            for a in range(3):
                diff = lat.narrow(a + 1, 1, k2 - 1) - lat.narrow(a + 1, 0, k2 - 1)
                expect = torch.zeros(3, device=device)
                expect[a] = h
                assert torch.allclose(diff, expect.expand_as(diff), atol=1e-4)


def test_margin_rejections():
    with pytest.raises(ValueError, match="margin of 3"):
        PatchSampler(GRID, 4, 5, margin=3)          # radius 2 + 3 > half extent 4.5 of the 10-voxel axis
    PatchSampler(GRID, 4, 5, margin=2)              # 2 + 2 <= 4.5 fits
    for bad in (-1, True, 1.5):
        with pytest.raises(ValueError):
            PatchSampler(GRID, 4, 3, margin=bad)


def test_flip_negation(device):
    sampler = PatchSampler(GRID, 6, 5, patch_spacing=1.0, seed=2)
    flips = (True, False, True)
    x, shape = sampler.sample(11, device=device)
    xf, _ = sampler.sample(11, flip_axes=flips, device=device)
    lat = x.reshape(6, 5, 5, 5, 3)
    latf = xf.reshape(6, 5, 5, 5, 3)
    sign = torch.tensor([-1.0, 1.0, -1.0], device=device)
    expect = (lat * sign).flip(1).flip(3)       # lattice index reversed on the flipped axes
    assert torch.allclose(latf, expect, atol=1e-5)
    # Lattice axes still increase with their world axes.
    assert bool((latf[:, 1:, :, :, 0] > latf[:, :-1, :, :, 0]).all())
    assert bool((latf[:, :, :, 1:, 2] > latf[:, :, :, :-1, 2]).all())
