"""Coarse stationary velocity fields: centring and scaling and squaring (inrgroup/svf.py, design 5.4)."""
import numpy as np
import pytest
import torch
import torch.nn.functional as F
from scipy import ndimage

from inrgroup import fields as FL
from inrgroup.svf import center_velocities, integrate_svf, velocity_mean


def _smooth_velocity(n, shape, amp_vox, spacing, seed=0, dtype=torch.float64):
    """Sum of low-frequency sinusoids per component, max |v| = amp_vox voxels, in mm."""
    rng = np.random.default_rng(seed)
    p = np.indices(shape).astype(np.float64)
    out = np.zeros((n, 3) + tuple(shape))
    for i in range(n):
        for c in range(3):
            f = np.zeros(shape)
            for _ in range(3):
                k = rng.uniform(0.5, 1.0, 3) * 2 * np.pi / (2.0 * np.array(shape))
                f += np.sin((k[:, None, None, None] * p).sum(0) + rng.uniform(0, 2 * np.pi))
            out[i, c] = f / np.abs(f).max() * amp_vox * spacing[c]
    return torch.from_numpy(out).to(dtype)


def _ss_reference(v_mm, spacing, steps):
    """numpy / scipy scaling and squaring (map_coordinates order 1, mode 'nearest' = border)."""
    sp = np.asarray(spacing, np.float64)[:, None, None, None]
    u = v_mm / sp / 2.0 ** steps
    idx = np.indices(v_mm.shape[1:]).astype(np.float64)
    for _ in range(steps):
        q = idx + u
        u = u + np.stack([ndimage.map_coordinates(u[c], q, order=1, mode="nearest") for c in range(3)])
    return u * sp


def test_zero_and_steps_zero(device, monkeypatch):
    v = torch.zeros(2, 3, 6, 7, 5, device=device)
    assert torch.equal(integrate_svf(v, 2.0, 7), v)
    calls = []
    orig = F.grid_sample
    monkeypatch.setattr(F, "grid_sample", lambda *a, **k: calls.append(1) or orig(*a, **k))
    w = torch.randn(2, 3, 6, 7, 5, device=device)
    assert integrate_svf(w, (2.0, 1.0, 3.0), 0) is w
    assert calls == []
    integrate_svf(w, 2.0, 3)
    assert len(calls) == 3
    with pytest.raises(ValueError):
        integrate_svf(w, 2.0, -1)
    with pytest.raises(ValueError):
        integrate_svf(w[:, :2], 2.0, 1)


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_constant_velocity_is_translation(device, dtype):
    c = torch.tensor([1.3, -2.1, 0.7], dtype=dtype, device=device)
    v = c.view(1, 3, 1, 1, 1).expand(2, 3, 9, 8, 7).contiguous()
    u = integrate_svf(v, (2.0, 1.5, 1.0), 7)
    assert u.dtype == dtype
    tol = 1e-12 if dtype == torch.float64 else 1e-6
    assert torch.max(torch.abs(u - v)).item() <= tol


def test_half_precision_input_integrates_in_float32(device):
    v = _smooth_velocity(1, (6, 7, 5), 1.0, (2.0,) * 3).to(device)
    u = integrate_svf(v.half(), 2.0, 4)
    assert u.dtype == torch.float32
    ref = integrate_svf(v.half().float(), 2.0, 4)
    assert torch.equal(u, ref)


def test_matches_scipy_reference(device):
    shape, spacing, steps = (12, 14, 10), (1.5, 2.0, 2.5), 7
    v = _smooth_velocity(2, shape, 2.5, spacing, seed=1)
    u = integrate_svf(v.to(device), spacing, steps).cpu().numpy()
    for i in range(2):
        ref = _ss_reference(v[i].numpy(), spacing, steps)
        assert np.max(np.abs(u[i] - ref)) <= 1e-10
    assert np.abs(u).max() > 1.0


def test_inverse_composition(device):
    """exp(v) o exp(-v) = id within 1e-2 voxel in the interior (smooth v of 3 voxels)."""
    shape, spacing = (40, 40, 40), (1.0, 1.0, 1.0)
    v = _smooth_velocity(1, shape, 3.0, spacing, seed=2).to(device)
    a = integrate_svf(v, spacing, 7)[0].permute(1, 2, 3, 0)    # exp(v), voxels (spacing 1)
    b = integrate_svf(-v, spacing, 7)[0].permute(1, 2, 3, 0)   # exp(-v)
    comp = FL.compose_grid(b.float(), a.float())                # p -> p + b(p) + a(p + b(p))
    inner = comp[6:-6, 6:-6, 6:-6]
    err = torch.linalg.vector_norm(inner, dim=-1).max().item()
    assert a.abs().max().item() > 2.0
    assert err < 1e-2, err


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_checkpointed_equals_plain(device, dtype):
    v0 = _smooth_velocity(2, (8, 9, 7), 2.0, (2.0,) * 3, seed=3, dtype=dtype).to(device)
    wts = torch.randn(v0.shape, generator=torch.Generator().manual_seed(0), dtype=dtype).to(device)
    out, grads = [], []
    for ckpt in (False, True):
        v = v0.clone().requires_grad_(True)
        u = integrate_svf(v, 2.0, 5, checkpoint=ckpt)
        (u * wts).sum().backward()
        out.append(u.detach())
        grads.append(v.grad)
    assert torch.equal(out[0], out[1])
    tol = 1e-12 if dtype == torch.float64 else 1e-5
    assert torch.max(torch.abs(grads[0] - grads[1])).item() <= tol * grads[0].abs().max().item()
    assert grads[0].abs().max().item() > 0


def test_center_velocities(device):
    v = torch.randn(5, 3, 4, 5, 6, generator=torch.Generator().manual_seed(0), dtype=torch.float64).to(device) + 3.0
    c = center_velocities(v)
    assert c.dtype == torch.float64
    assert c.sum(0).abs().max().item() <= 1e-12
    assert torch.allclose(velocity_mean(v), v.mean(0, keepdim=True))
    c32 = center_velocities(v.float())
    assert c32.dtype == torch.float32
    assert c32.sum(0).abs().max().item() <= 1e-5
