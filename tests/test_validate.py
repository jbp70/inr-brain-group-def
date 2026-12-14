"""WP0 validation keys (design 5.1): evaluator / sibling template LNCC and near-det fractions."""
import math

import numpy as np
import pytest
import torch
from scipy import ndimage

from inrgroup import fields as FL
from inrgroup.coords import Grid
from inrgroup.model import build_model
from inrgroup.validate import METRICS, ValGroup, group_metrics, lncc_dense, validate
from tests.test_deformation import _cfg
from tests.test_fields import _random_field, _sibling_metrics

SHAPE = (24, 24, 24)
GRID = Grid(SHAPE, 1.0)
W = 9


def _group(rng, n=4, shape=SHAPE):
    """Smooth random brains: intensity inside an ellipsoid (0 outside), labels 1..4 by intensity
    quantile inside, and smooth random fields (mm) of ~1 mm with a few folds."""
    idx = np.stack(np.meshgrid(*[np.linspace(-1, 1, s) for s in shape], indexing="ij"), -1)
    images, labels, fwd = [], [], []
    for _ in range(n):
        r = np.sqrt(((idx / np.array([0.8, 0.75, 0.7])) ** 2).sum(-1)) + 0.05 * rng.standard_normal(shape)
        inside = r < 1.0
        img = ndimage.gaussian_filter(rng.random(shape), 1.5)
        img = (img - img.min()) / (img.max() - img.min()) * 0.8 + 0.2
        img = np.where(inside, img, 0.0).astype(np.float32)
        q = np.quantile(img[inside], [0.25, 0.5, 0.75])
        lab = np.where(inside, 1 + np.digitize(img, q), 0).astype(np.uint8)
        images.append(img)
        labels.append(lab)
        fwd.append(_random_field(shape, rng, 15.0, sigma=1.5))
    return np.stack(images), np.stack(labels), np.stack(fwd)


def _torch(images, labels, fwd, device):
    return (torch.from_numpy(images)[:, None].to(device), torch.from_numpy(labels).to(device),
            torch.from_numpy(fwd).to(device))


def _np_lncc_incl(a, b, mask, w=W, eps=1e-5):
    f = lambda v: ndimage.uniform_filter(v, size=w, mode="constant", cval=0.0)   # noqa: E731
    ma, mb = f(a), f(b)
    cov = f(a * b) - ma * mb
    va = np.maximum(f(a * a) - ma * ma, 0)
    vb = np.maximum(f(b * b) - mb * mb, 0)
    return float((cov * cov / (va * vb + eps))[mask].mean())


def _np_lncc_count(a, b, mask, w=W, eps=1e-7):
    """Sibling local_ncc: true-count box means at the borders."""
    cnt = ndimage.uniform_filter(np.ones_like(a), size=w, mode="constant", cval=0.0)
    f = lambda v: ndimage.uniform_filter(v, size=w, mode="constant", cval=0.0) / cnt   # noqa: E731
    ma, mb = f(a), f(b)
    cov = f(a * b) - ma * mb
    va = np.maximum(f(a * a) - ma * ma, 0)
    vb = np.maximum(f(b * b) - mb * mb, 0)
    return float((cov * cov / (va * vb + eps))[mask].mean())


@pytest.fixture
def warped(device, rng):
    images, labels, fwd = _group(rng)
    ti, tl, tf = _torch(images, labels, fwd, device)
    res = group_metrics(ti, tl, tf, GRID, n_classes=5, ncc_window=W)
    wi = FL.warp_linear(ti[:, 0], tf, GRID).double().cpu().numpy()
    fg = FL.warp_linear((tl > 0).float(), tf, GRID).double().cpu().numpy()
    return res, wi, fg, (ti, tl, tf)


def test_lncc_tmpl_incl_matches_evaluator(warped):
    res, wi, _, _ = warped
    n = wi.shape[0]
    mask = (wi > 0).sum(0) * 2 >= n
    tmpl = wi.mean(0)
    ref = np.mean([_np_lncc_incl(wi[i], tmpl, mask) for i in range(n)])
    assert 0.05 < ref < 0.99
    assert abs(res["lncc_tmpl_incl"] - ref) < 1e-4
    mod = _sibling_metrics()
    if mod is None:
        pytest.skip("sibling evaluator (brain-group-rad) not found")
    sib = np.mean([mod.lncc(wi[i], tmpl, mask, W) for i in range(n)])
    assert abs(res["lncc_tmpl_incl"] - sib) < 1e-4


def test_lncc_tmpl_sib_matches_sibling_definition(warped):
    res, wi, fg, _ = warped
    n = wi.shape[0]
    roi = ndimage.uniform_filter(fg.mean(0), size=W, mode="constant", cval=0.0) * W ** 3 > 1e-3
    assert roi.mean() > ((wi > 0).sum(0) * 2 >= n).mean()       # dilated beyond the atlas mask
    total = wi.sum(0)
    ref = np.mean([_np_lncc_count(wi[i], (total - wi[i]) / (n - 1), roi) for i in range(n)])
    assert abs(res["lncc_tmpl_sib"] - ref) < 1e-4
    assert abs(res["lncc_tmpl_sib"] - res["lncc_tmpl"]) > 1e-4   # a different definition


def test_existing_keys_unchanged(warped):
    """fold_pct / lncc_tmpl equal today's formulas (413b34e group_metrics) exactly."""
    res, _, _, (ti, tl, tf) = warped
    n = ti.shape[0]
    wi = FL.warp_linear(ti[:, 0], tf, GRID)
    atlas_mask = (wi > 0).sum(0) * 2 >= n
    s = torch.tensor(GRID.spacing, dtype=torch.float32, device=tf.device)
    fold = [FL.folding_pct(FL.jacobian_det_grid(tf[i] / s), atlas_mask) for i in range(n)]
    total = wi.sum(0)
    lncc = [lncc_dense(wi[i], (total - wi[i]) / (n - 1), atlas_mask, W) for i in range(n)]
    assert res["fold_pct"] == sum(fold) / n and res["lncc_tmpl"] == sum(lncc) / n
    assert res["fold_pct"] > 0                                    # the fields fold somewhere


@pytest.mark.parametrize("det,expect", [(0.25, (100.0, 0.0)), (0.15, (100.0, 100.0)), (0.5, (0.0, 0.0))])
def test_neardet_on_affine_fields(device, det, expect):
    n = 2
    ax = [torch.arange(s, dtype=torch.float32) - (s - 1) / 2.0 for s in SHAPE]
    x = torch.stack(torch.meshgrid(*ax, indexing="ij"), -1)
    fwd = x * torch.tensor([det - 1.0, 0.0, 0.0])               # det J = det everywhere
    fwd = fwd[None].expand(n, -1, -1, -1, -1).contiguous().to(device)
    images = (1.0 + torch.rand((n, 1) + SHAPE, generator=torch.Generator().manual_seed(0))).to(device)
    labels = torch.ones((n,) + SHAPE, dtype=torch.uint8, device=device)
    res = group_metrics(images, labels, fwd, GRID, n_classes=2, ncc_window=W)
    assert (res["neardet_pct"], res["neardet02_pct"]) == expect
    assert res["fold_pct"] == 0.0
    ident = group_metrics(images, labels, torch.zeros_like(fwd), GRID, n_classes=2, ncc_window=W)
    assert ident["neardet_pct"] == 0.0 and ident["neardet02_pct"] == 0.0


def test_lncc_dense_zero_pad_and_empty_mask(device, rng):
    a = torch.from_numpy(rng.random(SHAPE)).float().to(device)
    b = 0.5 * a + torch.from_numpy(rng.random(SHAPE)).float().to(device)
    mask = torch.zeros(SHAPE, dtype=torch.bool, device=device)
    assert math.isnan(lncc_dense(a, b, mask, W, zero_pad=True))
    mask[:3] = True                                               # border voxels: the two paddings differ
    ref = _np_lncc_incl(a.double().cpu().numpy(), b.double().cpu().numpy(), mask.cpu().numpy(), 5)
    assert abs(lncc_dense(a, b, mask, 5, zero_pad=True) - ref) < 1e-4
    assert abs(lncc_dense(a, b, mask, 5) - ref) > 1e-4


def test_validate_returns_every_key(device, rng):
    torch.manual_seed(0)
    cfg = _cfg(grid_shape=SHAPE)
    model = build_model(cfg).to(device)
    images, labels, _ = _group(rng, n=3)
    group = ValGroup(torch.from_numpy(images)[:, None], torch.from_numpy(labels))
    out = validate(model, [group], model.grid, device, ncc_window=W, n_classes=5)
    assert set(out) == {"val/" + m for m in METRICS} | {"val/%s_identity" % m for m in METRICS}
    for m in ("lncc_tmpl_incl", "lncc_tmpl_sib", "neardet_pct", "neardet02_pct"):
        assert math.isfinite(out["val/" + m]) and math.isfinite(out["val/%s_identity" % m])
    assert out["val/neardet_pct_identity"] == 0.0
