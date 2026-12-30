import math

import numpy as np
import pytest
import torch
from scipy import ndimage

from inrgroup.coords import Grid
from inrgroup.deformation import DeformationParts
from inrgroup.losses import (LossConfig, compute_losses, fold_barrier, fold_elementwise, fold_penalty,
                             jacobian_det_patches, pair_dice, pair_index, pair_lncc, patch_lncc, smoothness_grid,
                             smoothness_patches, soft_dice_points, template_dice_loo, template_lncc_loo)
from inrgroup.losses import STAGE_INV_KEYS, fold_term, stage_inverse_fold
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


# ------------------------------------------------------------------ barrier fold penalty (design 5.3)
TAU, DELTA = 0.3, 0.02


def _barrier_ref(z, tau=TAU, delta=DELTA):
    if z >= tau:
        return 0.0
    if z >= delta:
        return math.log(tau / z)
    return math.log(tau / delta) + (delta - z) / delta


@pytest.mark.parametrize("z", [-1.0, 0.0, 0.01, 0.02, 0.1, 0.3, 1.0])
def test_fold_barrier_values(device, z):
    det = torch.full((2, 3), z, dtype=torch.float64, device=device)
    assert fold_barrier(det, TAU, DELTA).item() == pytest.approx(_barrier_ref(z), abs=1e-12)
    assert _barrier_ref(0.0) == pytest.approx(math.log(15.0) + 1.0)


def test_fold_barrier_continuity(device):
    for z0 in (DELTA, TAU):
        lo = fold_barrier(torch.tensor([z0 - 1e-9], dtype=torch.float64, device=device), TAU, DELTA).item()
        hi = fold_barrier(torch.tensor([z0 + 1e-9], dtype=torch.float64, device=device), TAU, DELTA).item()
        assert abs(lo - hi) < 1e-6


def test_fold_barrier_gradients(device):
    z = [-0.5, 0.0, 0.01, 0.05, 0.2, 0.299, 0.5, 2.0]
    slope = [-1 / DELTA, -1 / DELTA, -1 / DELTA, -1 / 0.05, -1 / 0.2, -1 / 0.299, 0.0, 0.0]
    det = torch.tensor(z, dtype=torch.float64, device=device, requires_grad=True)
    fold_barrier(det, TAU, DELTA).backward()
    g = det.grad.cpu().numpy() * len(z)                       # the mean's 1 / n
    assert np.all(np.isfinite(g))
    assert np.allclose(g, slope, rtol=1e-10, atol=1e-12)
    # float32, deep folds: finite gradients
    det = torch.tensor([-3.0, 0.0, -1e-8], device=device, requires_grad=True)
    fold_barrier(det, TAU, DELTA).backward()
    assert bool(torch.isfinite(det.grad).all())


def test_fold_config_validation():
    cfg = LossConfig()
    assert cfg.fold_form == "hinge" and cfg.fold_delta == 0.02
    old = cfg.to_dict()
    del old["fold_form"], old["fold_delta"]
    assert LossConfig.from_dict(old) == LossConfig()
    cfg = LossConfig(fold_form="barrier", fold_tau=0.3)
    assert LossConfig.from_dict(cfg.to_dict()) == cfg
    for bad in (dict(fold_form="bogus"), dict(fold_form="barrier", fold_tau=0.3, fold_delta=0.3),
                dict(fold_form="barrier", fold_tau=0.3, fold_delta=0.0),
                dict(fold_form="barrier", fold_tau=0.0, fold_delta=-0.1),
                dict(fold_form="barrier", fold_tau=0.02)):
        with pytest.raises(ValueError):
            LossConfig(**bad)
    LossConfig(fold_tau=0.0, fold_delta=0.5)                  # hinge ignores fold_delta


def test_compute_losses_barrier_and_neardet(device):
    d, shape = _affine_patch_field(device, [[0.1, 0, 0], [0, 1, 0], [0, 0, 1]], [0.0, 0.0, 0.0])
    n, k = d.shape[0], d.shape[1]
    w = torch.rand(n, k, device=device)
    s = torch.full((n, k, 3), 1 / 3, device=device)
    out = compute_losses(w, s, d, shape, 1.0, LossConfig(ncc_window=3, fold_form="barrier", fold_tau=0.3))
    assert out["loss_fold"].item() == pytest.approx(math.log(3.0), rel=1e-5)
    assert out["neardet_frac"].item() == 1.0 and out["fold_frac"].item() == 0.0
    out = compute_losses(w, s, d, shape, 1.0, LossConfig(ncc_window=3))
    assert out["loss_fold"].item() == 0.0 and out["neardet_frac"].item() == 0.0     # det 0.1 > tau 0.05
    assert not out["neardet_frac"].requires_grad


def _compute_losses_413b34e(w, s, d, patch_shape, h, cfg, generator=None):
    """Verbatim copy of compute_losses at 413b34e (inrgroup/losses.py l.218-266): golden reference."""
    n = w.shape[0]
    if n < 2:
        raise ValueError("compute_losses needs a group of N >= 2")
    pairs = pair_index(n, cfg.max_pairs, generator)
    out = {}
    total = w.new_zeros(())

    def term(name, weight, fn):
        nonlocal total
        if float(weight) > 0:
            loss, values = fn()
            total = total + float(weight) * loss
        else:
            with torch.no_grad():
                loss, values = fn()
        out["loss_" + name] = loss
        return values

    out["dice_tmpl"] = term("dice_tmpl", cfg.lambda_dice_tmpl, lambda: template_dice_loo(s, cfg.dice_eps)).mean().detach()
    out["dice_pair"] = term("dice_pair", cfg.lambda_dice_pair, lambda: pair_dice(s, pairs, cfg.dice_eps)).mean().detach()
    if cfg.lambda_ncc_tmpl > 0 or cfg.lambda_ncc_pair > 0:
        fg = s[..., 1:].sum(-1)
    if cfg.lambda_ncc_tmpl > 0:
        ncc = term("ncc_tmpl", cfg.lambda_ncc_tmpl,
                   lambda: template_lncc_loo(w, fg.mean(0), patch_shape, cfg.ncc_window, cfg.ncc_eps))
        out["ncc_tmpl"] = ncc.mean().detach()
    if cfg.lambda_ncc_pair > 0:
        ncc = term("ncc_pair", cfg.lambda_ncc_pair,
                   lambda: pair_lncc(w, fg, pairs, patch_shape, cfg.ncc_window, cfg.ncc_eps))
        out["ncc_pair"] = ncc.mean().detach()
    if cfg.lambda_smooth > 0:
        out["loss_smooth"] = smoothness_patches(d, patch_shape, h)
        total = total + float(cfg.lambda_smooth) * out["loss_smooth"]

    def fold():
        det = jacobian_det_patches(d, patch_shape, h)
        return fold_penalty(det, cfg.fold_tau), det

    det = term("fold", cfg.lambda_fold, fold)
    out["fold_frac"] = (det <= 0).to(d.dtype).mean().detach()
    out["total"] = total
    return out


@pytest.mark.parametrize("kw", [{}, dict(lambda_fold=1000.0, lambda_smooth=8.0)])
def test_hinge_golden_413b34e(device, rng, kw):
    sampler = PatchSampler(GRID, 4, 7, seed=3)
    x, shape = sampler.sample(0)
    n, k = 5, x.shape[0]
    w0 = torch.rand(n, k, generator=torch.Generator().manual_seed(1)).to(device)
    s0 = torch.from_numpy(_soft_onehot(rng, (n, k), 5)).float().to(device)
    d0 = 0.4 * torch.randn(n, k, 3, generator=torch.Generator().manual_seed(2)).to(device)   # some folds
    cfg = LossConfig(ncc_window=5, **kw)
    res = []
    for fn in (compute_losses, _compute_losses_413b34e):
        w, s, d = (t.clone().requires_grad_(True) for t in (w0, s0, d0))
        out = fn(w, s, d, shape, 1.0, cfg, generator=torch.Generator().manual_seed(0))
        out["total"].backward()
        res.append((out, [t.grad for t in (w, s, d)]))
    (new, g_new), (old, g_old) = res
    assert old["fold_frac"].item() > 0 and old["loss_fold"].item() > 0
    assert set(new) - set(old) == {"neardet_frac"}
    for key in old:
        assert torch.equal(new[key], old[key]), key
    for a, b in zip(g_new, g_old):
        assert torch.equal(a, b)


# ------------------------------------------------------------------ parts-aware regularisers (design 5.4)
def _golden_inputs(device, rng):
    sampler = PatchSampler(GRID, 4, 7, seed=3)
    x, shape = sampler.sample(0, device=device)
    n, k = 5, x.shape[0]
    w = torch.rand(n, k, generator=torch.Generator().manual_seed(1)).to(device)
    s = torch.from_numpy(_soft_onehot(rng, (n, k), 5)).float().to(device)
    d = 0.4 * torch.randn(n, k, 3, generator=torch.Generator().manual_seed(2)).to(device)
    return x, shape, w, s, d


@pytest.mark.parametrize("kw", [{}, dict(lambda_fold=1000.0, lambda_smooth=8.0, fold_form="barrier", fold_tau=0.3)])
def test_compute_losses_reg_from_centered_disp_equals_none(device, rng, kw):
    """reg_disp = maps - x (the centered_disp parts) gives exactly the reg=None outputs and gradients;
    an equal but separate reg_disp tensor adds fold_frac_reg / neardet_frac_full with equal values."""
    x, shape, w0, s0, d0 = _golden_inputs(device, rng)
    cfg = LossConfig(ncc_window=5, **kw)
    res = []
    for mode in ("none", "same", "copy"):
        w, s, d0g = (t.clone().requires_grad_(True) for t in (w0, s0, d0))
        maps = x + d0g
        d = maps - x
        reg = {"none": None, "same": DeformationParts(maps, d), "copy": DeformationParts(maps, maps - x)}[mode]
        out = compute_losses(w, s, d, shape, 1.0, cfg, torch.Generator().manual_seed(0), reg=reg)
        out["total"].backward()
        res.append((out, [t.grad for t in (w, s, d0g)]))
    (ref, g_ref), (same, g_same), (copy, g_copy) = res
    assert set(same) == set(ref) and "fold_frac_reg" not in ref and "neardet_frac_full" not in ref
    for key in ref:
        assert torch.equal(same[key], ref[key]), key
        assert torch.equal(copy[key], ref[key]), key
    assert set(copy) - set(ref) == {"fold_frac_reg", "neardet_frac_full"}
    assert ref["fold_frac"].item() > 0
    assert torch.equal(copy["fold_frac_reg"], ref["fold_frac"])
    assert torch.equal(copy["neardet_frac_full"], ref["neardet_frac"])
    for a, b, c in zip(g_ref, g_same, g_copy):
        assert torch.equal(a, b) and torch.allclose(a, c, rtol=1e-6, atol=1e-7)


def _linear_grid_field(device, g, shape, spacing, n=2, dtype=torch.float64):
    """u_c(p) = sum_a G[c, a] x_a with x_a = p_a s_a, [n, 3, X, Y, Z] mm."""
    axes = [torch.arange(m, dtype=dtype, device=device) * float(sp) for m, sp in zip(shape, spacing)]
    xs = torch.stack(torch.meshgrid(*axes, indexing="ij"), 0)                     # [3, X, Y, Z]
    gm = torch.tensor(g, dtype=dtype, device=device)
    u = torch.einsum("ca,axyz->cxyz", gm, xs)
    return u[None].expand(n, -1, -1, -1, -1).contiguous()


def _np_smoothness_grid(u, spacing, mask=None):
    total = 0.0
    for a in range(3):
        m = u.shape[2 + a]
        hi = np.take(u, np.arange(1, m), axis=2 + a)
        lo = np.take(u, np.arange(0, m - 1), axis=2 + a)
        sq = ((hi - lo) / spacing[a]) ** 2
        if mask is None:
            total += sq.mean()
        else:
            w = np.take(mask, np.arange(0, m - 1), axis=a)[None, None]
            total += (sq * w).sum() / max(w.sum() * u.shape[0] * u.shape[1], 1.0)
    return total / 3.0


def test_smoothness_grid(device, rng):
    shape, spacing = (6, 7, 5), (1.0, 2.0, 1.5)
    g = [[0.1, 0.2, 0.0], [0.0, -0.3, 0.1], [0.2, 0.0, 0.05]]
    u = _linear_grid_field(device, g, shape, spacing)
    ref = (np.array(g) ** 2).sum() / 9.0
    assert smoothness_grid(u, spacing).item() == pytest.approx(ref, rel=1e-12)
    mask = torch.from_numpy(rng.random(shape) < 0.4).to(device)
    assert smoothness_grid(u, spacing, mask).item() == pytest.approx(ref, rel=1e-12)
    assert smoothness_grid(u, spacing, mask[None, None]).item() == pytest.approx(ref, rel=1e-12)
    assert smoothness_grid(u, spacing, torch.zeros(shape, dtype=torch.bool, device=device)).item() == 0.0
    assert smoothness_grid(torch.ones(2, 3, 4, 4, 4, device=device), 2.0).item() == 0.0
    # A random field: masked and unmasked means vs numpy.
    v = rng.standard_normal((3, 3) + shape)
    m = rng.random(shape) < 0.5
    tv = torch.from_numpy(v).to(device)
    assert smoothness_grid(tv, spacing).item() == pytest.approx(_np_smoothness_grid(v, spacing), rel=1e-12)
    assert smoothness_grid(tv, spacing, torch.from_numpy(m).to(device)).item() == pytest.approx(
        _np_smoothness_grid(v, spacing, m), rel=1e-12)


def test_compute_losses_coarse_terms(device, rng):
    x, shape, w, s, d = _golden_inputs(device, rng)
    n = w.shape[0]
    coarse = (0.5 * torch.randn(n, 3, 4, 5, 4, generator=torch.Generator().manual_seed(5))).to(device)
    coarse.requires_grad_(True)
    spacing = (2.0, 2.0, 2.0)
    reg = DeformationParts(x + d, d, coarse, spacing)
    cmask = torch.from_numpy(rng.random((4, 5, 4)) < 0.5).to(device)[None, None]
    base = compute_losses(w, s, d, shape, 1.0, LossConfig(ncc_window=5), reg=reg)
    assert "loss_smooth_coarse" not in base and "smooth_coarse_fg" not in base       # weight 0, no mask
    out = compute_losses(w, s, d, shape, 1.0, LossConfig(ncc_window=5, lambda_smooth_coarse=2.0), reg=reg,
                         coarse_mask=cmask)
    assert torch.allclose(out["loss_smooth_coarse"], smoothness_grid(coarse, spacing))
    assert torch.allclose(out["total"], base["total"] + 2.0 * out["loss_smooth_coarse"])
    assert out["smooth_coarse_fg"].item() == pytest.approx(smoothness_grid(coarse, spacing, cmask).item(), rel=1e-6)
    assert not out["smooth_coarse_fg"].requires_grad
    out["total"].backward()
    assert coarse.grad is not None and coarse.grad.abs().sum() > 0
    # coarse_mask without a coarse field: no key; lambda_smooth_coarse > 0 without one raises.
    out = compute_losses(w, s, d, shape, 1.0, LossConfig(ncc_window=5), coarse_mask=cmask)
    assert "smooth_coarse_fg" not in out
    for r in (None, DeformationParts(x + d, d)):
        with pytest.raises(ValueError, match="coarse"):
            compute_losses(w, s, d, shape, 1.0, LossConfig(ncc_window=5, lambda_smooth_coarse=1.0), reg=r)
    with pytest.raises(ValueError):
        LossConfig(lambda_smooth_coarse=-1.0)
    old = LossConfig().to_dict()
    del old["lambda_smooth_coarse"]
    assert LossConfig.from_dict(old) == LossConfig()


def test_compute_losses_residual_regularisers(device):
    """svf_coarse parts: the lattice terms and neardet_frac act on reg_disp, fold_frac on the full d."""
    d, shape = _affine_patch_field(device, [[-1.0, 0, 0], [0, 1, 0], [0, 0, 1]], [0.0, 0.0, 0.0])   # det -1
    r, _ = _affine_patch_field(device, [[0.04, 0, 0], [0, 1, 0], [0, 0, 1]], [0.0, 0.0, 0.0])        # det 0.04
    n, k = d.shape[0], d.shape[1]
    w = torch.rand(n, k, device=device)
    s = torch.full((n, k, 3), 1 / 3, device=device)
    cfg = LossConfig(ncc_window=3)
    out = compute_losses(w, s, d, shape, 1.0, cfg, reg=DeformationParts(d, r))
    assert out["fold_frac"].item() == 1.0 and out["neardet_frac_full"].item() == 1.0
    assert out["fold_frac_reg"].item() == 0.0 and out["neardet_frac"].item() == 1.0
    assert out["loss_fold"].item() == pytest.approx(0.01, abs=1e-6)                  # relu(0.05 - 0.04) on r
    assert torch.equal(out["loss_smooth"], smoothness_patches(r, shape, 1.0))
    # No residual: no lattice terms, no neardet_frac / fold_frac_reg; fold_frac still on d.
    out = compute_losses(w, s, d, shape, 1.0, cfg, reg=DeformationParts(d, None))
    for key in ("loss_smooth", "loss_fold", "neardet_frac", "fold_frac_reg"):
        assert key not in out, key
    assert out["fold_frac"].item() == 1.0 and out["neardet_frac_full"].item() == 1.0
    sim = sum(out[key] for key in ("loss_dice_tmpl", "loss_dice_pair", "loss_ncc_tmpl", "loss_ncc_pair"))
    assert torch.allclose(out["total"], sim)


# ------------------------------------------------------------------ pair-map fold term config (pair-fold design 4.1)
PAIR_FOLD_DEFAULTS = dict(lambda_pair_fold=0.0, pair_fold_form="hinge", pair_fold_tau=0.05, pair_fold_delta=0.02,
                          pair_fold_pairs=16, pair_fold_patches=16, pair_fold_patch_size=9, pair_fold_chunk=4)


def test_pair_fold_config_defaults_and_round_trip():
    cfg = LossConfig()
    for key, value in PAIR_FOLD_DEFAULTS.items():
        assert getattr(cfg, key) == value, key
    names = list(cfg.to_dict())
    assert names[names.index("lambda_smooth_coarse") + 1:] == list(PAIR_FOLD_DEFAULTS)
    cfg = LossConfig(lambda_pair_fold=10.0, pair_fold_form="barrier", pair_fold_tau=0.3, pair_fold_delta=0.05,
                     pair_fold_pairs=3, pair_fold_patches=8, pair_fold_patch_size=5, pair_fold_chunk=1)
    assert LossConfig.from_dict(cfg.to_dict()) == cfg
    old = LossConfig().to_dict()                              # a loss_config of a pre-pair-fold checkpoint
    for key in PAIR_FOLD_DEFAULTS:
        del old[key]
    assert LossConfig.from_dict(old) == LossConfig()


@pytest.mark.parametrize("bad, match", [
    (dict(lambda_pair_fold=-1.0), "loss weights"), (dict(lambda_pair_fold=float("nan")), "lambda_pair_fold"),
    (dict(lambda_pair_fold=float("inf")), "lambda_pair_fold"), (dict(pair_fold_form="bogus"), "pair_fold_form"),
    (dict(pair_fold_tau=float("nan")), "pair_fold_tau"),
    (dict(pair_fold_form="barrier", pair_fold_tau=0.3, pair_fold_delta=0.3), "pair_fold_delta"),
    (dict(pair_fold_form="barrier", pair_fold_tau=0.3, pair_fold_delta=0.5), "pair_fold_delta"),
    (dict(pair_fold_form="barrier", pair_fold_tau=0.3, pair_fold_delta=0.0), "pair_fold_delta"),
    (dict(pair_fold_form="barrier", pair_fold_tau=0.0, pair_fold_delta=-0.1), "pair_fold_tau"),
    (dict(pair_fold_pairs=0), "pair_fold_pairs"), (dict(pair_fold_patches=0), "pair_fold_patches"),
    (dict(pair_fold_patch_size=2), "pair_fold_patch_size"), (dict(pair_fold_chunk=0), "pair_fold_chunk"),
    (dict(pair_fold_pairs=True), "pair_fold_pairs"), (dict(pair_fold_patches=2.5), "pair_fold_patches"),
    (dict(pair_fold_chunk="4"), "pair_fold_chunk")])
def test_pair_fold_config_rejections(bad, match):
    with pytest.raises(ValueError, match=match):
        LossConfig(**bad)


def test_pair_fold_config_accepts():
    LossConfig(pair_fold_tau=0.0, pair_fold_delta=0.5)        # hinge ignores pair_fold_delta
    LossConfig(pair_fold_tau=-1.0, pair_fold_delta=-3.0)
    LossConfig(pair_fold_form="barrier", pair_fold_tau=0.3, pair_fold_delta=0.02, pair_fold_patch_size=3)
    LossConfig(lambda_pair_fold=1e6, pair_fold_pairs=1, pair_fold_patches=1, pair_fold_chunk=1)


def test_fold_elementwise_equals_fold_forms(device):
    det = torch.tensor([-2.0, -0.3, 0.0, 0.005, 0.02, 0.03, 0.05, 0.1, 0.29, 0.3, 0.31, 1.0, 2.5],
                       dtype=torch.float64, device=device)
    det = torch.cat([det, torch.linspace(-1.0, 1.5, 101, dtype=torch.float64, device=device)])
    for dt in (torch.float64, torch.float32):
        z = det.to(dt)
        for tau in (0.05, 0.3, 1.0):
            assert torch.equal(fold_elementwise(z, "hinge", tau, 0.02).mean(), fold_penalty(z, tau))
        e = fold_elementwise(z, "barrier", 0.3, 0.02)
        assert e.shape == z.shape
        assert torch.equal(e.mean(), fold_barrier(z, 0.3, 0.02))
        assert bool(((z < 0.02) & (e > 0)).any()) and bool(((z >= 0.02) & (z < 0.3) & (e > 0)).any())
        assert bool((e[z >= 0.3] == 0).all())
    with pytest.raises(ValueError, match="fold form"):
        fold_elementwise(det, "bogus", 0.3, 0.02)


# ------------------------------------------------------------------ inverse stage fold term (stage-inverse-fold 3.1-3.2)
STAGE_INV_DEFAULTS = dict(lambda_stage_inv_fold=0.0, stage_inv_fold_form="hinge", stage_inv_fold_tau=0.05,
                          stage_inv_fold_delta=0.02)


def test_stage_inv_fold_config_defaults_and_round_trip():
    """T-I10: defaults, position right after fold_delta (before lambda_smooth_coarse), round trip, and a
    loss_config of an older checkpoint (without the 4 keys) loads with the defaults."""
    cfg = LossConfig()
    for key, value in STAGE_INV_DEFAULTS.items():
        assert getattr(cfg, key) == value and type(getattr(cfg, key)) is type(value), key
    names = list(cfg.to_dict())
    i = names.index("fold_delta")
    # the composed stage fold fields follow (stage-composed-fold design 4.6): all stage fold settings stay together
    assert names[i + 1:i + 5] == list(STAGE_INV_DEFAULTS) and names[i + 5] == "lambda_stage_composed_fold"
    cfg = LossConfig(lambda_stage_inv_fold=20.0, stage_inv_fold_form="barrier", stage_inv_fold_tau=0.3,
                     stage_inv_fold_delta=0.05)
    assert LossConfig.from_dict(cfg.to_dict()) == cfg
    old = LossConfig().to_dict()
    for key in STAGE_INV_DEFAULTS:
        del old[key]
    assert LossConfig.from_dict(old) == LossConfig()


@pytest.mark.parametrize("bad, match", [
    (dict(lambda_stage_inv_fold=-1.0), "loss weights"),
    (dict(lambda_stage_inv_fold=float("nan")), "lambda_stage_inv_fold must be finite"),
    (dict(lambda_stage_inv_fold=float("inf")), "lambda_stage_inv_fold must be finite"),
    (dict(stage_inv_fold_form="bogus"), "stage_inv_fold_form must be one of"),
    (dict(stage_inv_fold_tau=float("nan")), "stage_inv_fold_tau must be finite"),
    (dict(stage_inv_fold_tau=float("inf")), "stage_inv_fold_tau must be finite"),
    (dict(stage_inv_fold_form="barrier", stage_inv_fold_tau=0.0), "needs stage_inv_fold_tau > 0"),
    (dict(stage_inv_fold_form="barrier", stage_inv_fold_tau=-0.3, stage_inv_fold_delta=-0.5),
     "needs stage_inv_fold_tau > 0"),
    (dict(stage_inv_fold_form="barrier", stage_inv_fold_tau=0.3, stage_inv_fold_delta=0.3), "stage_inv_fold_delta"),
    (dict(stage_inv_fold_form="barrier", stage_inv_fold_tau=0.3, stage_inv_fold_delta=0.5), "stage_inv_fold_delta"),
    (dict(stage_inv_fold_form="barrier", stage_inv_fold_tau=0.3, stage_inv_fold_delta=0.0), "stage_inv_fold_delta"),
    (dict(stage_inv_fold_form="barrier", stage_inv_fold_tau=0.3, stage_inv_fold_delta=float("nan")),
     "stage_inv_fold_delta"),
    (dict(stage_inv_fold_form="barrier", stage_inv_fold_delta=0.05), "stage_inv_fold_delta")])
def test_stage_inv_fold_config_rejections(bad, match):
    with pytest.raises(ValueError, match=match):
        LossConfig(**bad)


def test_stage_inv_fold_config_accepts():
    LossConfig(stage_inv_fold_tau=0.0, stage_inv_fold_delta=0.5)        # the hinge ignores the delta
    LossConfig(stage_inv_fold_tau=-1.0, stage_inv_fold_delta=float("nan"))
    LossConfig(stage_inv_fold_tau=2.0)                                   # no upper bound (the tests use 2.0)
    LossConfig(stage_inv_fold_form="barrier")                            # tau 0.05 / delta 0.02 is valid
    LossConfig(stage_inv_fold_form="barrier", stage_inv_fold_tau=0.3, stage_inv_fold_delta=0.02,
               lambda_stage_inv_fold=1e6)
    # the forward settings stay independent
    cfg = LossConfig(fold_form="barrier", fold_tau=0.3, stage_inv_fold_form="hinge", stage_inv_fold_tau=0.05)
    assert (cfg.fold_form, cfg.fold_tau, cfg.stage_inv_fold_form, cfg.stage_inv_fold_tau) == ("barrier", 0.3, "hinge",
                                                                                              0.05)


def test_fold_term_equals_fold_forms(device):
    det = torch.tensor([-2.0, -0.3, 0.0, 0.005, 0.02, 0.03, 0.05, 0.1, 0.29, 0.3, 0.31, 1.0, 2.5],
                       dtype=torch.float64, device=device)
    det = torch.cat([det, torch.linspace(-1.0, 1.5, 101, dtype=torch.float64, device=device)])
    for dt in (torch.float64, torch.float32):
        z = det.to(dt)
        for tau in (0.05, 0.3, 2.0):
            assert torch.equal(fold_term(z, "hinge", tau, 0.02), fold_penalty(z, tau))
        for tau, delta in ((0.3, 0.02), (2.0, 0.5)):
            assert torch.equal(fold_term(z, "barrier", tau, delta), fold_barrier(z, tau, delta))
    with pytest.raises(ValueError, match="fold form"):
        fold_term(det, "bogus", 0.3, 0.02)


def test_stage_inverse_fold_affine(device):
    """T-I10: affine e with a known det J: hinge / barrier values and both fractions; only the loss carries a
    gradient; the identity gives 0; the term equals compute_losses' forward term on the same field."""
    e, shape = _affine_patch_field(device, [[0.1, 0, 0], [0, 1, 0], [0, 0, 1]], [0.5, -1.0, 0.0])   # det 0.1
    out = stage_inverse_fold(e, shape, 1.0, LossConfig(stage_inv_fold_tau=0.3))
    assert set(out) == set(STAGE_INV_KEYS) and all(v.dim() == 0 for v in out.values())
    assert out["loss_stage_inv_fold"].item() == pytest.approx(0.2, rel=1e-5)
    assert out["stage_inv_neardet_frac"].item() == 1.0 and out["stage_inv_fold_frac"].item() == 0.0
    cfg = LossConfig(stage_inv_fold_form="barrier", stage_inv_fold_tau=0.3)
    assert stage_inverse_fold(e, shape, 1.0, cfg)["loss_stage_inv_fold"].item() == pytest.approx(math.log(3.0), rel=1e-5)
    assert stage_inverse_fold(e, shape, 1.0, LossConfig())["stage_inv_neardet_frac"].item() == 0.0    # tau 0.05
    # spacing: the same map sampled at 2 mm has the same det
    e2, shape2 = _affine_patch_field(device, [[0.1, 0, 0], [0, 1, 0], [0, 0, 1]], [0.0, 0.0, 0.0], spacing=2.0)
    assert stage_inverse_fold(e2, shape2, 2.0, LossConfig(stage_inv_fold_tau=0.3))["loss_stage_inv_fold"].item() == \
        pytest.approx(0.2, rel=1e-5)
    # a fold (mirror, det -1)
    e, shape = _affine_patch_field(device, [[-1.0, 0, 0], [0, 1, 0], [0, 0, 1]], [0.0, 0.0, 0.0])
    e = e.clone().requires_grad_(True)
    out = stage_inverse_fold(e, shape, 1.0, LossConfig())
    assert out["loss_stage_inv_fold"].item() == pytest.approx(1.05, abs=1e-5)
    assert out["stage_inv_fold_frac"].item() == 1.0 and out["stage_inv_neardet_frac"].item() == 1.0
    assert out["loss_stage_inv_fold"].requires_grad
    assert not out["stage_inv_fold_frac"].requires_grad and not out["stage_inv_neardet_frac"].requires_grad
    out["loss_stage_inv_fold"].backward()
    assert e.grad is not None and float(e.grad.abs().max()) > 0
    # the identity: zero; the forward term of compute_losses on the same field: the same values
    zero = torch.zeros_like(e.detach())
    assert all(v.item() == 0.0 for v in stage_inverse_fold(zero, shape, 1.0, LossConfig()).values())
    d = e.detach()
    for form, tau in (("hinge", 0.05), ("barrier", 0.3)):
        cfg = LossConfig(ncc_window=3, fold_form=form, fold_tau=tau, stage_inv_fold_form=form, stage_inv_fold_tau=tau)
        fwd = compute_losses(torch.rand(2, d.shape[1], device=device), torch.full((2, d.shape[1], 3), 1 / 3,
                                                                                    device=device), d, shape, 1.0, cfg)
        inv = stage_inverse_fold(d, shape, 1.0, cfg)
        assert torch.equal(fwd["loss_fold"], inv["loss_stage_inv_fold"]) and torch.equal(fwd["fold_frac"],
                                                                                          inv["stage_inv_fold_frac"])
        assert torch.equal(fwd["neardet_frac"], inv["stage_inv_neardet_frac"])


# ------------------------------------------------------------------ composed stage fold term (stage-composed-fold 4.6)
STAGE_COMPOSED_DEFAULTS = dict(lambda_stage_composed_fold=0.0, stage_composed_fold_map="pair",
                               stage_composed_fold_form="hinge", stage_composed_fold_tau=0.05,
                               stage_composed_fold_delta=0.02, stage_composed_fold_pairs=16,
                               stage_composed_fold_patch_size=5, stage_composed_fold_guard=3,
                               stage_composed_fold_chunk=4)


def test_stage_composed_fold_config_defaults_and_round_trip():
    """T-C13 / AC 13: defaults and types, position right after stage_inv_fold_delta (before lambda_smooth_coarse),
    round trip, and a loss_config of an older checkpoint (without the 9 keys) loads with the defaults."""
    from inrgroup.losses import STAGE_COMPOSED_MAPS
    assert STAGE_COMPOSED_MAPS == ("pair", "inverse")
    cfg = LossConfig()
    for key, value in STAGE_COMPOSED_DEFAULTS.items():
        assert getattr(cfg, key) == value and type(getattr(cfg, key)) is type(value), key
    names = list(cfg.to_dict())
    i = names.index("stage_inv_fold_delta")
    assert names[i + 1:i + 10] == list(STAGE_COMPOSED_DEFAULTS) and names[i + 10] == "lambda_smooth_coarse"
    cfg = LossConfig(lambda_stage_composed_fold=1000.0, stage_composed_fold_map="inverse",
                     stage_composed_fold_form="barrier", stage_composed_fold_tau=0.3, stage_composed_fold_delta=0.05,
                     stage_composed_fold_pairs=8, stage_composed_fold_patch_size=3, stage_composed_fold_guard=2,
                     stage_composed_fold_chunk=1)
    assert LossConfig.from_dict(cfg.to_dict()) == cfg
    old = LossConfig().to_dict()
    for key in STAGE_COMPOSED_DEFAULTS:
        del old[key]
    assert LossConfig.from_dict(old) == LossConfig()


@pytest.mark.parametrize("bad, match", [
    (dict(lambda_stage_composed_fold=-1.0), "loss weights"),
    (dict(lambda_stage_composed_fold=float("nan")), "lambda_stage_composed_fold must be finite"),
    (dict(lambda_stage_composed_fold=float("inf")), "lambda_stage_composed_fold must be finite"),
    (dict(stage_composed_fold_map="both"), "stage_composed_fold_map must be one of"),
    (dict(stage_composed_fold_form="bogus"), "stage_composed_fold_form must be one of"),
    (dict(stage_composed_fold_tau=float("nan")), "stage_composed_fold_tau must be finite"),
    (dict(stage_composed_fold_tau=float("inf")), "stage_composed_fold_tau must be finite"),
    (dict(stage_composed_fold_form="barrier", stage_composed_fold_tau=0.0), "needs stage_composed_fold_tau > 0"),
    (dict(stage_composed_fold_form="barrier", stage_composed_fold_tau=0.3, stage_composed_fold_delta=0.3),
     "stage_composed_fold_delta"),
    (dict(stage_composed_fold_form="barrier", stage_composed_fold_tau=0.3, stage_composed_fold_delta=0.0),
     "stage_composed_fold_delta"),
    (dict(stage_composed_fold_form="barrier", stage_composed_fold_delta=0.05), "stage_composed_fold_delta"),
    (dict(stage_composed_fold_pairs=0), "stage_composed_fold_pairs must be an int >= 1"),
    (dict(stage_composed_fold_pairs=True), "stage_composed_fold_pairs"),
    (dict(stage_composed_fold_patch_size=2), "stage_composed_fold_patch_size must be an int >= 3"),
    (dict(stage_composed_fold_patch_size=4.5), "stage_composed_fold_patch_size"),
    (dict(stage_composed_fold_guard=1), "stage_composed_fold_guard must be an int >= 2"),
    (dict(stage_composed_fold_guard="3"), "stage_composed_fold_guard"),
    (dict(stage_composed_fold_chunk=0), "stage_composed_fold_chunk must be an int >= 1")])
def test_stage_composed_fold_config_rejections(bad, match):
    with pytest.raises(ValueError, match=match):
        LossConfig(**bad)


def test_stage_composed_fold_config_accepts():
    LossConfig(stage_composed_fold_tau=0.0, stage_composed_fold_delta=0.5)      # the hinge ignores the delta
    LossConfig(stage_composed_fold_tau=2.0)                                     # no upper bound (the tests use 2.0)
    LossConfig(stage_composed_fold_form="barrier")                              # tau 0.05 / delta 0.02 is valid
    LossConfig(stage_composed_fold_form="barrier", stage_composed_fold_tau=0.3, stage_composed_fold_delta=0.02,
               lambda_stage_composed_fold=1e6, stage_composed_fold_pairs=1, stage_composed_fold_patch_size=3,
               stage_composed_fold_guard=2, stage_composed_fold_chunk=1)
    # the inverse stage and pair-fold settings stay independent
    cfg = LossConfig(stage_inv_fold_form="barrier", stage_inv_fold_tau=0.3, stage_composed_fold_form="hinge",
                     stage_composed_fold_tau=0.05, pair_fold_tau=0.5)
    assert (cfg.stage_inv_fold_form, cfg.stage_composed_fold_form, cfg.stage_composed_fold_tau,
            cfg.pair_fold_tau) == ("barrier", "hinge", 0.05, 0.5)
