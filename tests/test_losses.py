import numpy as np
import pytest
import torch
from scipy import ndimage

from inrgroup.coords import Grid
from inrgroup.losses import (LossConfig, compute_losses, fold_penalty, jacobian_det_patches, pair_dice, pair_index,
                             pair_lncc, patch_lncc, smoothness_patches, soft_dice_points, template_dice_loo,
                             template_lncc_loo)
from inrgroup.sampling import PatchSampler

GRID = Grid((16, 18, 14), 1.0)


def _np_soft_dice(a, b, eps=1e-5):
    """Dense reference of the sibling's soft_dice on [N, X, Y, Z, C] arrays (background excluded)."""
    a, b = a[..., 1:], b[..., 1:]
    axes = (1, 2, 3)
    inter = (a * b).sum(axes)
    total = a.sum(axes) + b.sum(axes)
    dice = (2 * inter + eps) / (total + eps)
    present = total > 1e-3
    out = np.ones(a.shape[0])
    for n in range(a.shape[0]):
        if present[n].any():
            out[n] = dice[n][present[n]].mean()
    return out


def _soft_onehot(rng, shape, c):
    x = rng.random(shape + (c,))
    return x / x.sum(-1, keepdims=True)


def _np_lncc_patch(a, b, fg, w, eps=1e-7):
    """scipy reference for one patch: (cc^2 values, roi) on the valid interior windows."""
    r = w // 2
    inner = (slice(r, a.shape[0] - r),) * 3
    mean = lambda v: ndimage.uniform_filter(v, size=w, mode="constant")[inner]   # noqa: E731
    ma, mb = mean(a), mean(b)
    cov = mean(a * b) - ma * mb
    va = np.maximum(mean(a * a) - ma ** 2, 0)
    vb = np.maximum(mean(b * b) - mb ** 2, 0)
    cc = cov ** 2 / (va * vb + eps)
    roi = mean(fg) * w ** 3 > 1e-3
    return cc, roi


def test_point_dice_equals_dense(device, rng):
    a = _soft_onehot(rng, (3, 6, 7, 5), 4)
    b = _soft_onehot(rng, (3, 6, 7, 5), 4)
    ref = _np_soft_dice(a, b)
    ta = torch.from_numpy(a.reshape(3, -1, 4)).float().to(device)
    tb = torch.from_numpy(b.reshape(3, -1, 4)).float().to(device)
    out = soft_dice_points(ta, tb).cpu().numpy()
    assert np.allclose(out, ref, atol=1e-5)


def test_present_class_masking(device):
    k = 50
    a = torch.zeros(2, k, 5, device=device)
    b = torch.zeros(2, k, 5, device=device)
    a[0, :20, 1] = 1.0
    a[0, 20:, 0] = 1.0
    b[0, :10, 1] = 1.0
    b[0, 10:30, 2] = 1.0
    b[0, 30:, 0] = 1.0
    a[1, :, 0] = 1.0                       # only background in both: no present class -> 1
    b[1, :, 0] = 1.0
    out = soft_dice_points(a, b).cpu()
    d1 = (2 * 10 + 1e-5) / (30 + 1e-5)
    d2 = 1e-5 / (20 + 1e-5)
    assert abs(out[0].item() - (d1 + d2) / 2) < 1e-6      # classes 3, 4 absent: excluded
    assert out[1].item() == 1.0


def test_template_loo(device, rng):
    s = _soft_onehot(rng, (4, 300), 6)
    loss, dice = template_dice_loo(torch.from_numpy(s).float().to(device))
    ref = []
    for i in range(4):
        tmpl = (s.sum(0) - s[i]) / 3
        ref.append(_np_soft_dice(s[i][None, :, None, None], tmpl[None, :, None, None])[0])
    assert np.allclose(dice.cpu().numpy(), ref, atol=1e-5)
    assert abs(loss.item() - np.mean(1 - np.array(ref))) < 1e-5


def test_pair_index():
    i, j = pair_index(5)
    assert len(i) == 10 and bool((i < j).all())
    assert len({(a, b) for a, b in zip(i.tolist(), j.tolist())}) == 10
    g = torch.Generator().manual_seed(0)
    i2, j2 = pair_index(5, max_pairs=4, generator=g)
    assert len(i2) == 4 and bool((i2 < j2).all())
    assert len({(a, b) for a, b in zip(i2.tolist(), j2.tolist())}) == 4
    assert len(pair_index(5, max_pairs=20)[0]) == 10


def test_pair_dice_equals_loop(device, rng):
    s = torch.from_numpy(_soft_onehot(rng, (5, 200), 6)).float().to(device)
    pairs = pair_index(5)
    loss, dice = pair_dice(s, pairs)
    ref = torch.stack([soft_dice_points(s[a][None], s[b][None])[0] for a, b in zip(*[p.tolist() for p in pairs])])
    assert torch.allclose(dice, ref, atol=1e-6)
    assert abs(loss.item() - (1 - ref).mean().item()) < 1e-6


@pytest.mark.parametrize("k,window", [(7, 3), (11, 9), (5, 5)])
def test_patch_lncc_matches_scipy(device, rng, k, window):
    b_, p = 2, 3
    a = rng.random((b_, p, k, k, k))
    b = 0.6 * a + 0.4 * rng.random((b_, p, k, k, k))
    fg = np.zeros((b_, p, k, k, k))
    fg[:, :, : k // 2] = 1.0                     # half the patch is foreground
    fg[:, 1] = 0.0                               # patch 1 has no foreground at all
    out = patch_lncc(*[torch.from_numpy(v).float().to(device) for v in (a, b, fg)], window=window).cpu().numpy()
    for n in range(b_):
        ccs, rois = [], []
        for q in range(p):
            cc, roi = _np_lncc_patch(a[n, q], b[n, q], fg[n, q], window)
            ccs.append(cc.ravel())
            rois.append(roi.ravel())
        cc, roi = np.concatenate(ccs), np.concatenate(rois)
        assert abs(out[n] - cc[roi].mean()) < 1e-5


def test_patch_lncc_window_equals_patch_is_global_ncc(device, rng):
    k = 7
    a = rng.random((1, 2, k, k, k))
    b = 0.5 * a + rng.random((1, 2, k, k, k))
    out = patch_lncc(torch.from_numpy(a).float().to(device), torch.from_numpy(b).float().to(device),
                     torch.ones(1, 2, k, k, k, device=device), window=k).item()
    ref = []
    for q in range(2):
        x, y = a[0, q].ravel(), b[0, q].ravel()
        cov = (x * y).mean() - x.mean() * y.mean()
        ref.append(cov ** 2 / (x.var() * y.var() + 1e-7))
    assert abs(out - np.mean(ref)) < 1e-5


def test_identical_inputs_give_zero_loss(device, rng):
    sampler = PatchSampler(GRID, 4, 9, seed=0)
    x, shape = sampler.sample(0)
    k = x.shape[0]
    w1 = torch.from_numpy(rng.random(k)).float().to(device)
    w = w1.expand(3, -1).contiguous()
    lab = torch.from_numpy(rng.integers(0, 4, k)).to(device)
    s = torch.nn.functional.one_hot(lab, 4).float().expand(3, -1, -1).contiguous()
    loss_t, _ = template_lncc_loo(w, s[0, :, 1:].sum(-1), shape, window=5)
    loss_p, _ = pair_lncc(w, s[..., 1:].sum(-1), pair_index(3), shape, window=5)
    assert loss_t.item() < 1e-4 and loss_p.item() < 1e-4
    assert template_dice_loo(s)[0].item() < 1e-6
    assert pair_dice(s, pair_index(3))[0].item() < 1e-6
    d = torch.zeros(3, k, 3, device=device)
    out = compute_losses(w, s, d, shape, 1.0, LossConfig(ncc_window=5))
    assert out["total"].item() < 3e-4
    assert out["loss_smooth"].item() == 0.0 and out["loss_fold"].item() == 0.0


def _affine_patch_field(device, a_mat, t, patch_size=5, spacing=1.0):
    sampler = PatchSampler(GRID, 6, patch_size, patch_spacing=spacing, seed=1)
    x, shape = sampler.sample(0, device=device)
    a = torch.tensor(a_mat, dtype=torch.float32, device=device)
    d = x @ (a - torch.eye(3, device=device)).T + torch.tensor(t, device=device)
    return d[None].expand(2, -1, -1).contiguous(), shape


def test_jacobian_of_affine_map(device):
    a_mat = [[1.1, 0.2, -0.1], [0.05, 0.9, 0.15], [-0.2, 0.1, 1.2]]
    d, shape = _affine_patch_field(device, a_mat, [1.0, -2.0, 0.5], spacing=1.5)
    det = jacobian_det_patches(d, shape, 1.5)
    assert det.shape == (2, 6, 3, 3, 3)
    assert torch.max(torch.abs(det - float(np.linalg.det(a_mat)))).item() < 1e-5


def test_folding_penalty(device):
    d, shape = _affine_patch_field(device, np.eye(3).tolist(), [0.0, 0.0, 0.0])
    det = jacobian_det_patches(d, shape, 1.0)
    assert fold_penalty(det).item() == 0.0
    d, shape = _affine_patch_field(device, [[-1.0, 0, 0], [0, 1, 0], [0, 0, 1]], [0.0, 0.0, 0.0])
    det = jacobian_det_patches(d, shape, 1.0)
    assert fold_penalty(det, tau=0.05).item() == pytest.approx(1.05, abs=1e-5)
    out = compute_losses(torch.rand(2, d.shape[1], device=device),
                         torch.full((2, d.shape[1], 3), 1 / 3, device=device), d, shape, 1.0, LossConfig(ncc_window=3))
    assert out["fold_frac"].item() == 1.0


def test_smoothness(device):
    d = torch.ones(2, 6 * 125, 3, device=device) * torch.tensor([1.0, -2.0, 3.0], device=device)
    assert smoothness_patches(d, (6, 5, 5, 5), 1.0).item() == 0.0
    g = [[0.1, 0.2, 0.0], [0.0, -0.3, 0.1], [0.2, 0.0, 0.05]]
    d, shape = _affine_patch_field(device, (np.eye(3) + np.array(g)).tolist(), [0.0, 0.0, 0.0], spacing=2.0)
    ref = (np.array(g) ** 2).sum() / 9.0
    assert smoothness_patches(d, shape, 2.0).item() == pytest.approx(ref, rel=1e-4)


def test_loss_config():
    cfg = LossConfig(lambda_ncc_pair=0.0, max_pairs=6)
    assert LossConfig.from_dict(cfg.to_dict()) == cfg
    with pytest.raises(ValueError):
        LossConfig(lambda_dice_tmpl=0, lambda_dice_pair=0, lambda_ncc_tmpl=0, lambda_ncc_pair=0)
    with pytest.raises(ValueError):
        LossConfig.from_dict({"lambda_bogus": 1.0})


def test_compute_losses_terms_and_gradients(device, rng):
    sampler = PatchSampler(GRID, 3, 7, seed=0)
    x, shape = sampler.sample(0)
    n, k = 4, x.shape[0]
    w = torch.rand(n, k, device=device, requires_grad=True)
    s = torch.from_numpy(_soft_onehot(rng, (n, k), 5)).float().to(device).requires_grad_(True)
    d = (0.1 * torch.randn(n, k, 3, device=device)).requires_grad_(True)
    out = compute_losses(w, s, d, shape, 1.0, LossConfig(ncc_window=5))
    for key in ("total", "loss_dice_tmpl", "loss_dice_pair", "loss_ncc_tmpl", "loss_ncc_pair", "loss_smooth",
                "loss_fold", "dice_tmpl", "dice_pair", "ncc_tmpl", "ncc_pair", "fold_frac"):
        assert key in out and out[key].dim() == 0 and torch.isfinite(out[key])
    expect = sum(out[key] for key in ("loss_dice_tmpl", "loss_dice_pair", "loss_ncc_tmpl", "loss_ncc_pair",
                                      "loss_smooth", "loss_fold"))
    assert torch.allclose(out["total"], expect)
    out["total"].backward()
    for t in (w, s, d):
        assert t.grad is not None and t.grad.abs().sum() > 0
    # Zero weights: LNCC / smoothness skipped, Dice still logged without a graph.
    cfg = LossConfig(lambda_dice_pair=0.0, lambda_ncc_tmpl=0.0, lambda_ncc_pair=0.0, lambda_smooth=0.0,
                     lambda_fold=0.0, max_pairs=2)
    out = compute_losses(w, s, d, shape, 1.0, cfg, generator=torch.Generator().manual_seed(0))
    assert "loss_ncc_tmpl" not in out and "loss_ncc_pair" not in out and "loss_smooth" not in out
    assert not out["loss_dice_pair"].requires_grad and "dice_pair" in out and "fold_frac" in out
    assert torch.allclose(out["total"], out["loss_dice_tmpl"])
