"""Cascades (inrgroup/cascade.py, cascade design 3-5, 9, 13, 15): point and dense composition,
per-stage centring, pre-warps, V2 gradients, frozen-stage invariants and the configuration.

Composition tests use `_FieldNet`, an svf_coarse stand-in without parameters whose velocities are
prescribed smooth fields (max ~3 mm, a different spatial frequency per pass, so points leave the
grid and the swapped order differs clearly) plus a small term of the input image, so the pre-warp
of the earlier passes matters. Float32 checks compare the training composition with
`CascadeRuntime.dense_fields` itself; `dense_maps` / `compose_mm` / `warp_linear` store float32 by
design, so the float64 checks compare with the same dense rules written here in float64."""
import math

import numpy as np
import pytest
import torch
import torch.nn.functional as F
from scipy import ndimage

from inrgroup import cascade as C
from inrgroup import compat
from inrgroup import fields as FL
from inrgroup import predict as P
from inrgroup import recenter as RC
from inrgroup.coords import Grid, coarse_shape, mm_to_vox, sample_features, voxel_center_points
from inrgroup.deformation import SVFCoarse
from inrgroup.encoder import GroupFeatures
from inrgroup.losses import LossConfig
from inrgroup.model import ModelConfig, build_model
from inrgroup.sampling import PatchSampler
from inrgroup.synthetic import make_phantom_group
from inrgroup.train import Trainer

SHAPE = (24, 28, 24)
ODD = (25, 29, 23)
N = 3
N_CLASSES = 5
PATCHES, PATCH_SIZE = 2, 5
MODEL = dict(enc_widths=(8, 16, 16), feature_scales=(2, 4, 8), feature_dim=8, hidden=32, layers=3)
LOSS = LossConfig(ncc_window=5, lambda_smooth_coarse=1.0)
FREQS = (1.0, 1.6, 1.3)          # spatial frequency (periods over the grid) of pass 1, 2, 3


# ------------------------------------------------------------------ helpers
def _group(shape=SHAPE, dtype=torch.float32, device="cpu", n=N):
    _, _, images, labels, _ = make_phantom_group(n, shape, seed=0, max_disp_vox=2.0, n_classes=N_CLASSES - 1)
    return torch.from_numpy(images)[:, None].to(device=device, dtype=dtype), torch.from_numpy(labels).to(device)


def _cfg(shape=SHAPE, residual=False, factor=2, steps=7):
    return ModelConfig(grid_shape=shape, deformation="svf_coarse", svf_residual=residual, svf_factor=factor,
                       svf_steps=steps, **MODEL)


def _svf(shape=SHAPE, residual=False, factor=2, seed=0, vel_std=0.2, dec_std=0.02, **kw):
    """A tiny svf_coarse model with a random (non-zero) velocity head (and residual output)."""
    compat.seed_all(seed)
    model = build_model(_cfg(shape, residual, factor), **kw)
    g = torch.Generator().manual_seed(seed + 1)
    with torch.no_grad():
        w = model.encoder.vel_head.conv.weight
        w.copy_(torch.randn(w.shape, generator=g) * vel_std)
        if residual:
            o = model.deformation.decoder.out.weight
            o.copy_(torch.randn(o.shape, generator=g) * dec_std)
    return model


def _fields(n, shape, factor, amp_mm, freq, seed, dtype=torch.float32, device="cpu"):
    """Smooth velocity fields [n, 3, X', Y', Z'] mm on the grid of ``factor``: three sinusoids per
    component with ~``freq`` periods over the template grid, max |v| = amp_mm per component."""
    cs = coarse_shape(shape, factor)
    rng = np.random.default_rng(seed)
    p = np.indices(cs).astype(np.float64) * factor          # fine-voxel positions of the coarse voxels
    out = np.zeros((n, 3) + cs)
    for i in range(n):
        for c in range(3):
            f = np.zeros(cs)
            for _ in range(3):
                k = freq * rng.uniform(0.7, 1.3, 3) * 2 * np.pi / np.array(shape, np.float64)
                f += np.sin((k[:, None, None, None] * p).sum(0) + rng.uniform(0, 2 * np.pi))
            out[i, c] = f / np.abs(f).max() * amp_mm
    return torch.from_numpy(out).to(device=device, dtype=dtype)


class _FieldNet(torch.nn.Module):
    """svf_coarse stand-in without a residual: the velocity of encode call c is
    fields[c % len(fields)] + gain x the input image averaged onto the velocity grid."""

    def __init__(self, grid, factor, fields, gain=0.3):
        super().__init__()
        self.grid = grid
        self.deformation = SVFCoarse(None, grid, factor=factor, steps=7, residual=False)
        self.fields = fields
        self.gain = gain
        self.calls = 0

    def encode(self, images, chunk=None, store_device=None, amp=False):
        v0 = self.fields[self.calls % len(self.fields)]
        self.calls += 1
        pooled = F.adaptive_avg_pool3d(images.to(v0), tuple(v0.shape[2:]))
        return GroupFeatures([], [], (), velocity=v0 + self.gain * pooled, velocity_factor=self.deformation.factor)

    def maps_parts(self, feats, x, subject_chunk=None):
        return self.deformation.forward_parts(feats, x, subject_chunk)


def _dense64(u, factor, grid):
    """Dense displacement [N, X, Y, Z, 3] of a coarse field u at the voxel centres (dense_maps' values)."""
    x = voxel_center_points(grid, device=u.device, dtype=u.dtype)
    return sample_features([u], (factor,), x, grid).reshape((int(u.shape[0]),) + grid.shape + (3,))


def _compose64(a, b):
    """compose_mm(a, b) = a + b o (id + a) at spacing 1 in the input dtype ([X, Y, Z, 3] or
    per subject [N, X, Y, Z, 3])."""
    if a.dim() == 5:
        return torch.stack([_compose64(a[i], b[i]) for i in range(int(a.shape[0]))])
    return a + FL._sample_border(b, FL._identity_vox(tuple(a.shape[:3]), a) + a)


def _warp64(images, disp, grid):
    """warp_linear's rule (zero outside [0, n - 1]) in the input dtype, images [N, X, Y, Z]."""
    out = []
    half = torch.tensor([(n - 1) / 2.0 for n in grid.shape], dtype=disp.dtype, device=disp.device)
    for i in range(int(images.shape[0])):
        q = FL._identity_vox(grid.shape, disp[i]) + disp[i]
        g = (q / half - 1.0).flip(-1)[None]
        v = F.grid_sample(images[i][None, None], g, mode="bilinear", padding_mode="zeros", align_corners=True)[0, 0]
        hi = torch.tensor([n - 1 for n in grid.shape], dtype=q.dtype, device=q.device)
        out.append(torch.where(((q >= 0) & (q <= hi)).all(-1), v, torch.zeros_like(v)))
    return torch.stack(out)


def _leaves_grid(disp, grid):
    """True if some voxel centre + disp lies outside the grid box (border clamping exercised)."""
    q = FL._identity_vox(grid.shape, disp) + disp
    hi = torch.tensor([n - 1 for n in grid.shape], dtype=q.dtype, device=q.device)
    return bool(((q < 0) | (q > hi)).any())


def _max(t):
    return float(torch.max(torch.abs(t)))


# ------------------------------------------------------------------ T1: point composition vs scipy
@pytest.mark.parametrize("dtype", [torch.float32, torch.float64], ids=["f32", "f64"])
@pytest.mark.parametrize("spacing", [1.0, (1.5, 1.0, 1.25)], ids=["iso", "aniso"])
def test_point_composition_matches_scipy(device, dtype, spacing):
    grid = Grid(ODD, spacing)
    sp = np.asarray(grid.spacing)
    n, k, f = 2, 3000, 2
    rng = np.random.default_rng(0)
    d1 = _fields(n, ODD, 1, 3.0, 1.4, seed=1, dtype=torch.float64)          # dense field on the 1 mm grid
    us = [_fields(n, ODD, f, 3.0, fr, seed=2 + j, dtype=torch.float64) for j, fr in enumerate(FREQS)]
    half = np.asarray(grid.half_extent_mm())
    y = rng.uniform(-1.15, 1.15, (n, k, 3)) * half                          # points beyond the grid included
    x = rng.uniform(-1.15, 1.15, (k, 3)) * half

    def vox(pts):
        return pts / sp + np.asarray(grid.center())

    def mc(field, q):                                                      # field [3, ...] at voxel coords q [K, 3]
        return np.stack([ndimage.map_coordinates(field[c], q.T, order=1, mode="nearest") for c in range(3)], -1)

    ref1 = np.stack([y[i] + mc(d1[i].numpy(), vox(y[i])) for i in range(n)])
    got1 = C.compose_dense_points(d1.to(device=device, dtype=dtype), torch.from_numpy(y).to(device=device, dtype=dtype),
                                  grid)
    ref2 = []
    for i in range(n):
        z = x + mc(us[-1][i].numpy(), vox(x) / f)
        for j in range(len(us) - 2, -1, -1):
            z = z + mc(us[j][i].numpy(), vox(z) / f)
        ref2.append(z)
    ref2 = np.stack(ref2)
    got2 = C.chain_points([u.to(device=device, dtype=dtype) for u in us], f, torch.from_numpy(x).to(device), grid)
    e1 = float(np.abs(got1.double().cpu().numpy() - ref1).max())
    e2 = float(np.abs(got2.double().cpu().numpy() - ref2).max())
    print("\nT1 %s %s %s: compose_dense_points %.2e mm, chain_points %.2e mm" % (device.type, dtype, spacing, e1, e2))
    assert got1.dtype == dtype and got2.dtype == dtype
    assert np.abs(ref1 - y).max() > 2.0 and np.abs(ref2 - x).max() > 3.0
    assert e1 <= 1e-5 and e2 <= 1e-5


# ------------------------------------------------------------------ T3: training vs dense composition
@pytest.mark.parametrize("shape", [SHAPE, ODD], ids=["even", "odd"])
@pytest.mark.parametrize("factor2", [2, 1])
def test_v1_training_composition_equals_dense(device, shape, factor2):
    grid = Grid(shape)
    images, _ = _group(shape, device=device)
    s1 = _FieldNet(grid, 2, [_fields(N, shape, 2, 3.0, FREQS[0], seed=1, device=device)])
    s2 = _FieldNet(grid, factor2, [_fields(N, shape, factor2, 3.0, FREQS[1], seed=2, device=device)])
    rt = C.CascadeRuntime("frozen", s2, frozen=C.FrozenStage(s1))
    assert rt.stages() == [s1, s2]
    x = voxel_center_points(grid, device=device)
    with torch.no_grad():
        phi, parts, extra, stats = rt.train_forward(images, x, amp=False)
    dense = rt.dense_fields(images)
    assert dense.inv is None and dense.pass1_inv is None
    train = (phi - x).reshape((N,) + shape + (3,))
    err = _max(train - dense.fwd)
    # negative control: the swapped order T2 o T1 on the same fields
    with torch.no_grad():
        J = FL.warp_linear(images[:, 0], dense.pass1_fwd, grid)[:, None]
        d2 = FL.dense_maps(s2, s2.encode(J), grid, device=device)
    swapped = torch.stack([RC.compose_mm(dense.pass1_fwd[i], d2[i], grid) for i in range(N)])
    gap = _max(swapped - dense.fwd)
    print("\nT3 V1 %s %s f2=%d: train vs dense %.2e mm, swapped order %.3f mm" % (device.type, shape, factor2, err, gap))
    assert extra == {} and set(stats) == {"prewarp_nonfinite", "pass1_disp_mm", "pass2_disp_mm"}
    assert stats["prewarp_nonfinite"] == 0 and stats["pass1_disp_mm"] > 0.5 and stats["pass2_disp_mm"] > 0.5
    assert parts.maps is phi and parts.reg_disp is None and parts.coarse_disp.shape[2:] == coarse_shape(shape, factor2)
    assert _max(dense.pass1_fwd) > 2.0 and _max(d2) > 2.0
    assert _leaves_grid(dense.pass1_fwd, grid) and _leaves_grid(dense.fwd, grid)
    assert err <= 1e-5
    assert gap > 1e-3


@pytest.mark.parametrize("shape", [SHAPE, ODD], ids=["even", "odd"])
@pytest.mark.parametrize("passes", [2, 3])
def test_v2_training_composition_equals_dense(device, shape, passes):
    grid = Grid(shape)
    images, _ = _group(shape, device=device)
    net = _FieldNet(grid, 2, [_fields(N, shape, 2, 3.0, FREQS[k], seed=1 + k, device=device) for k in range(passes)])
    rt = C.CascadeRuntime("recursive", net, passes=passes, recursive_grad="full", fullres_chunk=2)
    assert rt.stages() == [net] * passes
    x = voxel_center_points(grid, device=device)
    with torch.no_grad():
        phi, parts, extra, stats = rt.train_forward(images, x, amp=False)
        us = [net.deformation.coarse(net.encode(images), device)]         # pass 1 again, for the control
    net.calls = 0
    dense = rt.dense_fields(images)
    train = (phi - x).reshape((N,) + shape + (3,))
    err = _max(train - dense.fwd)
    print("\nT3 V2 %s %s K=%d: train vs dense %.2e mm" % (device.type, shape, passes, err))
    assert set(stats) == {"prewarp_nonfinite"} | {"pass%d_disp_mm" % k for k in range(1, passes + 1)}
    assert stats["prewarp_nonfinite"] == 0 and all(stats["pass%d_disp_mm" % k] > 0.5 for k in range(1, passes + 1))
    assert extra == {} and parts.reg_disp is None
    assert _leaves_grid(dense.fwd, grid)
    assert err <= 1e-5
    # negative control: the chain in the reverse order on the same coarse fields
    x_all = voxel_center_points(grid, device=device)
    u_last = parts.coarse_disp
    rev = C.chain_points([u_last, us[0]], 2, x_all, grid)
    fwd2 = C.chain_points([us[0], u_last], 2, x_all, grid)
    assert _max(rev - fwd2) > 1e-3


@pytest.mark.parametrize("shape", [SHAPE, ODD], ids=["even", "odd"])
@pytest.mark.parametrize("passes", [2, 3])
def test_v2_training_composition_float64(device, shape, passes):
    grid = Grid(shape)
    images, _ = _group(shape, dtype=torch.float64, device=device)
    net = _FieldNet(grid, 2, [_fields(N, shape, 2, 3.0, FREQS[k], seed=1 + k, dtype=torch.float64, device=device)
                              for k in range(passes)])
    rt = C.CascadeRuntime("recursive", net, passes=passes, recursive_grad="full", fullres_chunk=2)
    x = voxel_center_points(grid, device=device, dtype=torch.float64)
    with torch.no_grad():
        phi, _, _, _ = rt.train_forward(images, x, amp=False)
        inp, ds, c = images, [], None
        for k in range(passes):                     # the dense rule in float64 (exact association)
            ds.append(_dense64(net.deformation.coarse(net.encode(inp), device), 2, grid))
            c = ds[-1]
            for j in range(k - 1, -1, -1):
                c = _compose64(c, ds[j])
            if k < passes - 1:
                inp = _warp64(images[:, 0], c, grid)[:, None]
    assert phi.dtype == torch.float64
    err = _max((phi - x).reshape((N,) + shape + (3,)) - c)
    print("\nT3 V2 f64 %s %s K=%d: train vs dense %.2e mm" % (device.type, shape, passes, err))
    assert _leaves_grid(c, grid) and _max(c) > 2.0
    assert err <= 1e-10


@pytest.mark.parametrize("shape", [SHAPE, ODD], ids=["even", "odd"])
@pytest.mark.parametrize("factor2", [2, 1])
def test_v1_training_composition_float64(device, shape, factor2):
    """compose_dense_points (training) vs compose_mm's rule on dense float64 fields at the voxel
    centres (the frozen stage itself runs fp32 by design)."""
    grid = Grid(shape)
    images, _ = _group(shape, dtype=torch.float64, device=device)
    s1 = _FieldNet(grid, 2, [_fields(N, shape, 2, 3.0, FREQS[0], seed=1, dtype=torch.float64, device=device)])
    s2 = _FieldNet(grid, factor2, [_fields(N, shape, factor2, 3.0, FREQS[1], seed=2, dtype=torch.float64,
                                           device=device)])
    x = voxel_center_points(grid, device=device, dtype=torch.float64)
    with torch.no_grad():
        d1 = _dense64(s1.deformation.coarse(s1.encode(images), device), 2, grid)
        J = _warp64(images[:, 0], d1, grid)[:, None]
        y = s2.maps_parts(s2.encode(J), x).maps
        phi = C.compose_dense_points(d1.permute(0, 4, 1, 2, 3).contiguous(), y, grid)
        d2 = (y - x).reshape((N,) + shape + (3,))
        ref = torch.stack([_compose64(d2[i], d1[i]) for i in range(N)])
    err = _max((phi - x).reshape((N,) + shape + (3,)) - ref)
    print("\nT3 V1 f64 %s %s f2=%d: train vs dense %.2e mm" % (device.type, shape, factor2, err))
    assert _leaves_grid(ref, grid)
    assert err <= 1e-10


def test_v1_real_models_training_equals_dense(device):
    """V1 with real tiny models (stage 1 without, stage 2 with a residual), float32."""
    images, _ = _group(device=device)
    s1 = _svf(vel_std=0.5).to(device)
    s2 = _svf(residual=True, seed=3, vel_std=0.5, dec_std=0.2).to(device)
    rt = C.CascadeRuntime("frozen", s2, frozen=C.FrozenStage(s1))
    x = voxel_center_points(s2.grid, device=device)
    with torch.no_grad():
        phi, parts, _, _ = rt.train_forward(images, x, amp=False)
    dense = rt.dense_fields(images)
    assert s2.training and not s1.training          # dense_fields restores the training mode
    err = _max((phi - x).reshape((N,) + SHAPE + (3,)) - dense.fwd)
    print("\nT3 V1 real %s: train vs dense %.2e mm (|d1| max %.3f, |r2| max %.3f)" % (
        device.type, err, _max(dense.pass1_fwd), _max(parts.reg_disp)))
    assert _max(dense.pass1_fwd) > 0.1 and _max(parts.reg_disp) > 0.01
    assert err <= 1e-5


# ------------------------------------------------------------------ T4: centring
def test_per_stage_centring_and_composed_not_centred(device):
    images, _ = _group(device=device)
    grid = Grid(SHAPE)
    # real models: each stage's centred velocities sum to 0 over the group
    s1 = _svf(vel_std=0.5).to(device)
    s2 = _svf(residual=True, seed=3, vel_std=0.5).to(device).eval()
    fs = C.FrozenStage(s1)
    with torch.no_grad():
        _, J = fs.prewarp(images)
        for model, inp in ((s1, images), (s2, J)):
            feats = model.encode(inp)
            v = feats.velocity
            c = (v - model.deformation._vbar(feats)).sum(0)
            assert _max(v) > 0 and _max(c) <= 1e-5 * _max(v), (_max(c), _max(v))
        v2 = _svf(seed=5, vel_std=0.5).to(device).eval()
        u1 = v2.deformation.coarse(v2.encode(images), device)
        inp = C.prewarp_points(images, [u1], 2, grid, chunk=2, checkpoint=False)
        feats = v2.encode(inp)
        c = (feats.velocity - v2.deformation._vbar(feats)).sum(0)
        assert _max(c) <= 1e-5 * _max(feats.velocity)
    # prescribed 3 mm fields: every pass centred, the composed fields are not
    net = _FieldNet(grid, 2, [_fields(N, SHAPE, 2, 3.0, FREQS[k], seed=1 + k, device=device) for k in range(2)])
    rt = C.CascadeRuntime("recursive", net, passes=2, recursive_grad="full")
    seen = []
    real = net.encode

    def spy(images, **kw):
        feats = real(images, **kw)
        seen.append(feats)
        return feats

    net.encode = spy
    dense = rt.dense_fields(images)
    assert len(seen) == 2
    for feats in seen:
        c = (feats.velocity - net.deformation._vbar(feats)).sum(0)
        assert _max(c) <= 1e-5 * _max(feats.velocity)
    mean_pass1 = _max(dense.pass1_fwd.mean(0))
    mean_comp = _max(dense.fwd.mean(0))
    print("\nT4 %s: max |group mean| pass 1 %.3f mm, composed %.3f mm" % (device.type, mean_pass1, mean_comp))
    assert mean_comp > 1e-2


# ------------------------------------------------------------------ T6: pre-warps
def test_prewarp_points_equals_dense_warp(device):
    images, _ = _group(device=device)
    model = _svf(vel_std=0.5).to(device).eval()
    grid = model.grid
    with torch.no_grad():
        feats = model.encode(images)
        u1 = model.deformation.coarse(feats, device)
        d1 = FL.dense_maps(model, feats, grid, device=device)
        u2 = _fields(N, SHAPE, 2, 3.0, FREQS[1], seed=2, device=device)
        got1 = C.prewarp_points(images, [u1], 2, grid, chunk=2, checkpoint=True)
        ref1 = FL.warp_linear(images[:, 0], d1, grid)[:, None]
        got2 = C.prewarp_points(images, [u1, u2], 2, grid, chunk=1, checkpoint=False)
        d2 = _dense64(u2, 2, grid)
        comp = torch.stack([RC.compose_mm(d2[i], d1[i], grid) for i in range(N)])
        ref2 = FL.warp_linear(images[:, 0], comp, grid)[:, None]
    e1, e2 = _max(got1 - ref1), _max(got2 - ref2)
    print("\nT6 %s: prewarp_points K=1 %.2e, K=2 %.2e" % (device.type, e1, e2))
    assert got1.shape == images.shape and _max(d1) > 0.1 and _max(ref2 - images) > 0.1
    assert e1 <= 1e-5 and e2 <= 1e-5
    with pytest.raises(ValueError):
        C.prewarp_points(images, [u1], 2, grid, chunk=0, checkpoint=False)


@pytest.mark.parametrize("residual", [False, True], ids=["nores", "res"])
def test_frozen_prewarp_equals_predict_first_pass(device, residual):
    images, _ = _group(device=device)
    s1 = _svf(residual=residual, vel_std=0.5, dec_std=0.2).to(device)
    fs = C.FrozenStage(s1)
    fs.profile = True
    d1, J = fs.prewarp(images)
    assert fs.last_s is not None and fs.last_s >= 0
    assert (fs.last_peak_mib is None) == (device.type == "cpu")
    img_np = images[:, 0].cpu().numpy()
    feats = P._encode(s1, img_np, 8, device, device)
    fp = P.first_pass(s1.deformation, feats, img_np, s1.grid, P.ExportOptions(device=device.type))
    e_img = _max(J[:, 0].cpu() - fp.moved)
    e_fwd = _max(d1.permute(0, 2, 3, 4, 1).cpu() - fp.fwd)
    print("\nT6 frozen %s residual=%s: moved %.2e, fwd %.2e" % (device.type, residual, e_img, e_fwd))
    assert d1.shape == (N, 3) + SHAPE and J.shape == images.shape and d1.dtype == torch.float32
    assert _max(fp.fwd) > 0.1
    assert e_img <= 1e-6 and e_fwd <= 1e-6


# ------------------------------------------------------------------ T7: V2 gradients
def _v2_trainer(device, grad_mode, ckpt_encoder, fullres_chunk, lr=1e-3, passes=2):
    model = _svf(vel_std=0.3, ckpt_encoder=ckpt_encoder).to(device=device, dtype=torch.float64)
    sampler = PatchSampler(model.grid, PATCHES, PATCH_SIZE, 1.0, None, 0.0, seed=0)
    cmask = torch.ones((1, 1) + tuple(model.deformation.coarse_grid_shape), dtype=torch.bool, device=device)
    rt = C.CascadeRuntime("recursive", model, passes=passes, recursive_grad=grad_mode, fullres_chunk=fullres_chunk,
                          lambda_smooth_coarse=LOSS.lambda_smooth_coarse)
    return Trainer(model, LOSS, sampler, device, lr=lr, warmup=0, steps=1000, clip=0.0, amp=False, seed=0,
                   flip_prob=0.0, n_classes=N_CLASSES, coarse_mask=cmask, cascade=rt)


def _grads(model):
    return {k: p.grad.detach().clone() for k, p in model.named_parameters()}


@pytest.mark.parametrize("grad_mode", ["full", "detach"])
def test_v2_gradients_equal_float64_reference(device, grad_mode, monkeypatch):
    """Trainer.train_step of a V2 cascade (encoder checkpointing, pre-warp per subject in its own
    checkpoint, per-squaring S&S checkpoints, checkpointed smoothness) vs the naive reference
    (no checkpointing anywhere, whole-group pre-warp) in float64."""
    images, labels = _group(dtype=torch.float64)
    plain = _v2_trainer(device, grad_mode, ckpt_encoder=False, fullres_chunk=N)
    ck = _v2_trainer(device, grad_mode, ckpt_encoder=True, fullres_chunk=1)
    for k, v in plain.model.state_dict().items():
        assert torch.equal(v, ck.model.state_dict()[k]), k
    real = compat.checkpoint
    monkeypatch.setattr(compat, "checkpoint", lambda fn, *args: fn(*args))
    out_ref = plain.train_step(images, labels, 0)
    ref = _grads(plain.model)
    calls = []

    def counting(fn, *args):
        calls.append(getattr(fn, "__name__", repr(fn)))
        return real(fn, *args)

    monkeypatch.setattr(compat, "checkpoint", counting)
    out = ck.train_step(images, labels, 0)
    got = _grads(ck.model)
    full = grad_mode == "full"
    assert calls.count("_prewarp_chunk") == (N if full else 0), calls
    assert calls.count("smoothness_grid") == (2 if full else 1) and "_square" in calls, calls
    assert ("loss_smooth_coarse_pass1" in out) == full and ("loss_smooth_coarse_pass1" in out_ref) == full
    assert out["nonfinite"] == 0 and out_ref["nonfinite"] == 0
    assert out["pass1_disp_mm"] > 0.05 and out["prewarp_nonfinite"] == 0
    for key in ("total", "loss_smooth_coarse") + (("loss_smooth_coarse_pass1",) if full else ()):
        assert abs(out[key] - out_ref[key]) <= 1e-11 * max(1.0, abs(out_ref[key])), key
    assert set(got) == set(ref)
    scale = max(_max(g) for g in ref.values())
    assert scale > 0 and _max(ref["encoder.vel_head.conv.weight"]) > 1e-3 * scale
    worst_rel = max(_max(got[k] - ref[k]) / _max(ref[k]) for k in ref if _max(ref[k]) > 1e-8 * scale)
    worst_abs = max(_max(got[k] - ref[k]) for k in ref)
    print("\nT7 %s %s: total %.6g, max rel diff per param %.2e, max abs %.2e" % (
        device.type, grad_mode, out_ref["total"], worst_rel, worst_abs))
    for k in ref:
        assert _max(got[k] - ref[k]) <= 1e-10 * _max(ref[k]) + 1e-12, k


def test_v2_gradients_finite_differences_and_detach(device):
    """Central finite differences on 3 scalar parameters (full gradient), float64; the detached
    gradient differs (pass 1's contribution is excluded)."""
    images, labels = _group(dtype=torch.float64)
    tr = _v2_trainer(device, "full", ckpt_encoder=True, fullres_chunk=1, lr=0.0)
    out = tr.train_step(images, labels, 0)
    grads = _grads(tr.model)
    params = dict(tr.model.named_parameters())
    h = 1e-6
    worst = 0.0
    for name in ("encoder.vel_head.conv.weight", "encoder.stem.weight", "encoder.dec.1.conv.weight"):
        p, g = params[name], grads[name].reshape(-1)
        idx = int(torch.argmax(torch.abs(g)))
        orig = float(p.detach().reshape(-1)[idx])
        vals = []
        for sign in (1.0, -1.0):
            with torch.no_grad():
                p.view(-1)[idx] = orig + sign * h
            vals.append(tr.train_step(images, labels, 0)["total"])
        with torch.no_grad():
            p.view(-1)[idx] = orig
        fd = (vals[0] - vals[1]) / (2 * h)
        rel = abs(fd - float(g[idx])) / abs(float(g[idx]))
        worst = max(worst, rel)
        print("\nT7 FD %s %s[%d]: analytic %.10g, central FD %.10g, rel %.2e" % (
            device.type, name, idx, float(g[idx]), fd, rel))
        assert abs(float(g[idx])) > 1e-6 * max(_max(v) for v in grads.values())
        assert rel <= 1e-5, (name, rel)
    again = tr.train_step(images, labels, 0)["total"]                   # lr 0: parameters unchanged
    assert abs(again - out["total"]) <= 1e-12 * abs(out["total"])
    det = _v2_trainer(device, "detach", ckpt_encoder=True, fullres_chunk=1, lr=0.0)
    det.train_step(images, labels, 0)
    g_det = _grads(det.model)
    diff = max(_max(g_det[k] - grads[k]) for k in grads) / max(_max(v) for v in grads.values())
    print("T7 %s: detach vs full gradient max rel diff %.3f, worst FD rel %.2e" % (device.type, diff, worst))
    assert diff > 1e-3


# ------------------------------------------------------------------ T8: frozen invariants
def _save_stage1(tmp_path, model, step=7, **extra):
    path = str(tmp_path / "stage1.pt")
    torch.save(dict(model_config=model.cfg.to_dict(), model=model.state_dict(), step=step, **extra), path)
    return path


def test_frozen_stage_invariants(device, tmp_path):
    images, labels = _group()
    s1 = _svf(vel_std=0.5)
    src = {k: v.detach().clone() for k, v in s1.state_dict().items()}
    path = _save_stage1(tmp_path, s1)
    fs = C.FrozenStage.from_checkpoint(path, device)
    assert fs.step == 7 and fs.source == path and fs.fingerprint == C.fingerprint(src)
    assert not fs.model.training
    s2 = _svf(seed=3, vel_std=0.1).to(device)
    C.check_frozen_pair(fs.model.cfg, s2.cfg)
    rt = C.CascadeRuntime("frozen", s2, frozen=fs)
    sampler = PatchSampler(s2.grid, PATCHES, PATCH_SIZE, 1.0, None, 0.0, seed=0)
    cmask = torch.ones((1, 1) + tuple(s2.deformation.coarse_grid_shape), dtype=torch.bool)
    tr = Trainer(s2, LOSS, sampler, device, lr=1e-2, warmup=0, steps=100, clip=10.0, amp=False, seed=0,
                 flip_prob=0.5, n_classes=N_CLASSES, coarse_mask=cmask, cascade=rt)
    p0 = {k: p.detach().clone() for k, p in s2.named_parameters()}
    outs = [tr.train_step(images, labels, s) for s in range(3)]
    for o in outs:
        assert o["nonfinite"] == 0 and o["prewarp_nonfinite"] == 0 and o["pass1_disp_mm"] > 0.1, o
        assert all(math.isfinite(o[k]) for k in ("total", "dice_pair", "loss_smooth_coarse", "grad_norm"))
    assert any(o["flips"] for o in outs)
    emb = fs.embedded()
    for k, v in fs.model.state_dict().items():
        assert torch.equal(v.cpu(), src[k]), k
        assert torch.equal(emb["model"][k], src[k]), k
    assert emb["fingerprint"] == fs.fingerprint == C.fingerprint(emb["model"])
    assert emb["model_config"] == s1.cfg.to_dict()
    for p in fs.model.parameters():
        assert p.grad is None and not p.requires_grad
    opt = {id(p) for g in tr.optimizer.param_groups for p in g["params"]}
    assert opt == {id(p) for p in s2.parameters()}
    assert not opt & {id(p) for p in fs.model.parameters()}
    assert any(not torch.equal(p0[k], p.detach()) for k, p in s2.named_parameters())
    # the embedded copy restores bitwise; a tampered copy is rejected
    again = C.FrozenStage.from_embedded(emb, device, source="x", step=7)
    assert all(torch.equal(v, fs.model.state_dict()[k]) for k, v in again.model.state_dict().items())
    bad = fs.embedded()
    key = sorted(bad["model"])[0]
    bad["model"][key] = bad["model"][key] + 1.0
    with pytest.raises(C.CascadeError, match="corrupt"):
        C.FrozenStage.from_embedded(bad, device)
    with pytest.raises(C.CascadeError, match="missing"):
        C.FrozenStage.from_embedded({"model": emb["model"]}, device)


def test_from_checkpoint_rejections(tmp_path):
    s1 = _svf()
    with pytest.raises(C.CascadeError, match="nested"):
        C.FrozenStage.from_checkpoint(_save_stage1(tmp_path, s1, cascade={"mode": "recursive"}), "cpu")
    path = str(tmp_path / "nocfg.pt")
    torch.save({"model": s1.state_dict()}, path)
    with pytest.raises(C.CascadeError, match="model_config"):
        C.FrozenStage.from_checkpoint(path, "cpu")
    with pytest.raises(C.CascadeError, match="cannot load"):
        C.FrozenStage.from_checkpoint(str(tmp_path / "missing.pt"), "cpu")
    other = _svf(residual=True)
    path = str(tmp_path / "mismatch.pt")
    torch.save({"model_config": s1.cfg.to_dict(), "model": other.state_dict()}, path)
    with pytest.raises(C.CascadeError, match="state_dict"):
        C.FrozenStage.from_checkpoint(path, "cpu")
    path = str(tmp_path / "badcfg.pt")
    torch.save({"model_config": dict(s1.cfg.to_dict(), bogus=1), "model": s1.state_dict()}, path)
    with pytest.raises(C.CascadeError, match="model_config"):
        C.FrozenStage.from_checkpoint(path, "cpu")


# ------------------------------------------------------------------ T10: configuration and checks
def test_cascade_config_round_trip_and_validation():
    fp = "a" * 64
    for cfg in (C.CascadeConfig(),
                C.CascadeConfig("frozen", 2, None, "/x/best.pt", 1000, fp),
                C.CascadeConfig("frozen", 2, None, None, None, fp),
                C.CascadeConfig("recursive", 3, "detach"),
                C.CascadeConfig("recursive", C.MAX_PASSES, "full")):
        cfg.validate()
        d = cfg.to_dict()
        assert C.CascadeConfig.from_dict(d) == cfg and cfg.same_run_settings(C.CascadeConfig.from_dict(d))
    with pytest.raises(ValueError, match="unknown"):
        C.CascadeConfig.from_dict(dict(C.CascadeConfig().to_dict(), extra=1))
    bad = [dict(mode="cascade"), dict(mode="none", passes=2), dict(mode="frozen", passes=2),
           dict(mode="frozen", passes=3, stage1_fingerprint=fp), dict(mode="frozen", passes=2, stage1_fingerprint="x"),
           dict(mode="frozen", passes=2, recursive_grad="full", stage1_fingerprint=fp),
           dict(mode="frozen", passes=2, stage1_fingerprint=fp, stage1_step="7"),
           dict(mode="recursive", passes=1, recursive_grad="full"),
           dict(mode="recursive", passes=C.MAX_PASSES + 1, recursive_grad="full"),
           dict(mode="recursive", passes=True, recursive_grad="full"),
           dict(mode="recursive", passes=2, recursive_grad="none"),
           dict(mode="recursive", passes=2, recursive_grad="full", stage1_fingerprint=fp)]
    for d in bad:
        with pytest.raises(ValueError):
            C.CascadeConfig.from_dict(d)
    a, b = C.CascadeConfig("recursive", 2, "full"), C.CascadeConfig("recursive", 2, "detach")
    assert not a.same_run_settings(b)
    assert C.CascadeConfig("frozen", 2, None, "/a", 1, fp).same_run_settings(C.CascadeConfig("frozen", 2, None, "/b",
                                                                                              2, "b" * 64))
    assert C.MODES == ("none", "frozen", "recursive") and C.GRAD_MODES == ("full", "detach")
    assert (C.FROZEN_ENCODER_CHUNK, C.FROZEN_SUBJECT_CHUNK, C.FROZEN_POINT_CHUNK, C.MAX_PASSES) == (8, 8, 131072, 4)
    assert issubclass(C.CascadeError, ValueError)


def test_stage_checks():
    x2, x3b, f1 = _cfg(), _cfg(residual=True), _cfg(factor=1)
    C.check_frozen_pair(x2, x2)
    C.check_frozen_pair(x3b, f1)
    C.check_frozen_pair(x2, _cfg(factor=4, residual=True))
    C.check_recursive(x2)
    C.check_recursive(_cfg(factor=4))
    disp = ModelConfig(grid_shape=SHAPE, **MODEL)
    for s1, s2, match in ((disp, x2, "svf_coarse"), (x2, disp, "svf_coarse"), (_cfg(steps=0), x2, "svf_steps"),
                          (x2, _cfg(steps=0), "svf_steps"), (x2, _cfg(shape=ODD), "grid"),
                          (x2, ModelConfig(grid_shape=SHAPE, spacing=1.5, deformation="svf_coarse", svf_residual=False,
                                           **MODEL), "grid")):
        with pytest.raises(C.CascadeError, match=match):
            C.check_frozen_pair(s1, s2)
    for cfg, match in ((disp, "svf_coarse"), (x3b, "residual"), (_cfg(steps=0), "svf_steps"), (f1, "1 mm")):
        with pytest.raises(C.CascadeError, match=match):
            C.check_recursive(cfg)
    assert C.diffeomorphic_by_construction([x2, x2]) and C.diffeomorphic_by_construction([x2, f1])
    assert not C.diffeomorphic_by_construction([x2, x3b]) and not C.diffeomorphic_by_construction([x3b, x2])
    assert not C.diffeomorphic_by_construction([disp])


def test_runtime_arguments_and_load_runtime(tmp_path):
    s1, s2 = _svf(), _svf(seed=3)
    fs = C.FrozenStage(s1)
    with pytest.raises(C.CascadeError):
        C.CascadeRuntime("none", s2)
    with pytest.raises(C.CascadeError):
        C.CascadeRuntime("frozen", s2)
    for kw in (dict(passes=1), dict(passes=5), dict(recursive_grad="half"), dict(fullres_chunk=0),
               dict(lambda_smooth_coarse=-1.0)):
        with pytest.raises(C.CascadeError):
            C.CascadeRuntime("recursive", s2, **kw)
    assert C.load_runtime({"model": {}}, s2, "cpu") is None
    assert C.load_runtime({"cascade": C.CascadeConfig().to_dict()}, s2, "cpu") is None
    rt = C.load_runtime({"cascade": C.CascadeConfig("recursive", 3, "detach").to_dict()}, s2, "cpu", fullres_chunk=2,
                        lambda_smooth_coarse=4.0)
    assert (rt.mode, rt.passes, rt.recursive_grad, rt.fullres_chunk, rt.lambda_smooth_coarse) == (
        "recursive", 3, "detach", 2, 4.0)
    fs.fingerprint = C.fingerprint(s1.state_dict())
    emb = fs.embedded()
    rec = C.CascadeConfig("frozen", 2, None, "/src/best.pt", 5, emb["fingerprint"]).to_dict()
    rt = C.load_runtime({"cascade": rec, "frozen_stage": emb}, s2, "cpu")
    assert rt.mode == "frozen" and rt.frozen.source == "/src/best.pt" and rt.frozen.step == 5
    assert all(torch.equal(v, s1.state_dict()[k]) for k, v in rt.frozen.model.state_dict().items())
    with pytest.raises(C.CascadeError, match="frozen_stage"):
        C.load_runtime({"cascade": rec}, s2, "cpu")
    with pytest.raises(C.CascadeError, match="corrupt"):
        C.load_runtime({"cascade": dict(rec, stage1_fingerprint="c" * 64), "frozen_stage": emb}, s2, "cpu")
    with pytest.raises(C.CascadeError, match="invalid cascade"):
        C.load_runtime({"cascade": {"mode": "frozen"}}, s2, "cpu")
    with pytest.raises(C.CascadeError, match="residual"):
        C.load_runtime({"cascade": C.CascadeConfig("recursive", 2, "full").to_dict()}, _svf(residual=True), "cpu")


# ------------------------------------------------------------------ T2: dense composition vs the evaluator
@pytest.mark.parametrize("mode", ["frozen", "recursive3"])
def test_dense_fields_composition_matches_evaluator(device, mode, monkeypatch):
    """CascadeRuntime.dense_fields fwd / inv vs the evaluator's fields.compose of the per-pass
    dense fields (captured from dense_maps / invert) in voxel units: fwd = compose(... compose(d_K,
    d_{K-1}) ..., d_1), inv = compose(... compose(e_1, e_2) ..., e_K)."""
    from tests.test_coords import _sibling_fields
    ef = _sibling_fields()
    if ef is None:
        pytest.skip("sibling evaluator (brain-group-rad) not found")
    images, _ = _group(device=device)
    if mode == "frozen":
        s1 = _svf(vel_std=0.5).to(device)
        s2 = _svf(residual=True, seed=3, vel_std=0.5, dec_std=0.2).to(device)
        rt, stages = C.CascadeRuntime("frozen", s2, frozen=C.FrozenStage(s1)), [s1, s2]
    else:      # vel_std 0.2: per-pass |d| max ~3 mm (0.5 gives ~7.5 mm on the 24-voxel grid)
        m = _svf(vel_std=0.2).to(device)
        rt, stages = C.CascadeRuntime("recursive", m, passes=3), [m]
    ds, es = [], []
    real_dense = FL.dense_maps

    def dense_spy(*a, **k):
        out = real_dense(*a, **k)
        ds.append((out[0] if isinstance(out, tuple) else out).detach().clone())
        return out

    monkeypatch.setattr(FL, "dense_maps", dense_spy)
    for s in stages:
        def inv_spy(*a, _real=s.deformation.invert, **k):
            e, st = _real(*a, **k)
            es.append(e.detach().clone())
            return e, st
        monkeypatch.setattr(s.deformation, "invert", inv_spy)
    cf = rt.dense_fields(images, inverses=True)
    k_passes = 2 if mode == "frozen" else 3
    assert len(ds) == k_passes and len(es) == k_passes * N
    sp = np.asarray(stages[0].grid.spacing, np.float32)
    err_f = err_i = 0.0
    for i in range(N):
        d = [ds[k][i].cpu().numpy() / sp for k in range(k_passes)]
        e = [es[k * N + i].cpu().numpy() / sp for k in range(k_passes)]
        f_ref = d[-1]
        for k in range(k_passes - 2, -1, -1):
            f_ref = ef.compose(f_ref, d[k])
        i_ref = e[0]
        for k in range(1, k_passes):
            i_ref = ef.compose(i_ref, e[k])
        err_f = max(err_f, float(np.abs((cf.fwd[i].cpu().numpy() / sp - f_ref) * sp).max()))
        err_i = max(err_i, float(np.abs((cf.inv[i].cpu().numpy() / sp - i_ref) * sp).max()))
    print("\nT2 %s %s: dense_fields vs evaluator compose fwd %.2e, inv %.2e mm (|d_2| max %.3f)" % (
        mode, device.type, err_f, err_i, _max(ds[1])))
    assert torch.equal(cf.pass1_fwd, ds[0]) and _max(ds[1]) > 0.1
    assert err_f <= 1e-5 and err_i <= 1e-5


def test_predict_compose_exact_is_the_dense_fields_association():
    """predict.compose_exact (K >= 3 predictions) = the exact association of dense_fields: the
    float64 reference compose(compose(d3, d2), d1) of the per-pass fields to float32 rounding; the
    incremental association compose(d3, compose(d2, d1)) resamples a composed field and lies
    measurably further away (the K >= 3 association finding of the cascade review)."""
    grid = Grid(SHAPE, 1.0)
    ds = [_dense64(_fields(N, SHAPE, 2, 3.0, FREQS[k], seed=40 + k, dtype=torch.float64), 2, grid) for k in range(3)]
    ref = _compose64(_compose64(ds[2], ds[1]), ds[0])
    d32 = [d.float() for d in ds]
    exact = torch.stack([P.compose_exact(d32[2][i], d32[:2], i, grid, "cpu") for i in range(N)])
    incr = torch.stack([RC.compose_mm(d32[2][i], RC.compose_mm(d32[1][i], d32[0][i], grid), grid)
                        for i in range(N)])
    e_exact, e_incr = _max(exact.double() - ref), _max(incr.double() - ref)
    print("\ncompose_exact vs float64 exact association %.2e mm; incremental %.2e mm (|d| max %.2f)" % (
        e_exact, e_incr, max(_max(d) for d in ds)))
    assert e_exact <= 1e-5
    assert e_incr > 10 * e_exact and e_incr > 1e-4
    # K 2: both associations are compose_mm(d2, d1)
    k2 = torch.stack([P.compose_exact(d32[1][i], d32[:1], i, grid, "cpu") for i in range(N)])
    assert torch.equal(k2, torch.stack([RC.compose_mm(d32[1][i], d32[0][i], grid) for i in range(N)]))


@pytest.mark.parametrize("factor2,residual2", [(1, False), (2, True)], ids=["f1_nores", "f2_res"])
def test_v1_train_step_finite(device, factor2, residual2):
    """V1 with a factor-1 (1 mm velocity head) or a residual stage 2: one finite train step,
    gradients for every stage-2 parameter, none for the frozen stage."""
    images, labels = _group()
    fs = C.FrozenStage(_svf(vel_std=0.5).to(device))
    s2 = _svf(factor=factor2, residual=residual2, seed=3, vel_std=0.1, ckpt_encoder=True, fullres_chunk=2).to(device)
    C.check_frozen_pair(fs.model.cfg, s2.cfg)
    rt = C.CascadeRuntime("frozen", s2, frozen=fs, fullres_chunk=2)
    sampler = PatchSampler(s2.grid, PATCHES, PATCH_SIZE, 1.0, None, 0.0, seed=0)
    loss = LossConfig(ncc_window=5, lambda_smooth_coarse=4.0, lambda_fold=1.0 if residual2 else 0.0)
    tr = Trainer(s2, loss, sampler, device, lr=1e-3, warmup=0, steps=100, clip=10.0, amp=False, seed=0,
                 flip_prob=0.0, n_classes=N_CLASSES, cascade=rt)
    out = tr.train_step(images, labels, 0)
    assert out["nonfinite"] == 0 and math.isfinite(out["total"]) and math.isfinite(out["grad_norm"]), out
    assert ("loss_fold" in out) == residual2 and out["pass2_disp_mm"] >= 0
    for k, p in s2.named_parameters():
        assert p.grad is not None and bool(torch.isfinite(p.grad).all()), k
    assert all(p.grad is None for p in fs.model.parameters())


# ------------------------------------------------------------------ implicit group stage (design 4.2, 5.2, 8.4)
def _stage_v2(seed=0, vel_std=0.3, **kw):
    """A tiny implicit-stage model (aligned context) with a random velocity head."""
    compat.seed_all(seed)
    cfg = ModelConfig(grid_shape=SHAPE, deformation="svf_coarse", svf_residual=False, svf_factor=2, svf_steps=7,
                      implicit_stage=True, n_freqs=2, **MODEL)
    model = build_model(cfg, **kw)
    g = torch.Generator().manual_seed(seed + 1)
    with torch.no_grad():
        w = model.encoder.vel_head.conv.weight
        w.copy_(torch.randn(w.shape, generator=g) * vel_std)
    return model


def test_frozen_pair_rejects_stage_models():
    stage_cfg, x2 = _stage_v2().cfg, _cfg()
    with pytest.raises(C.CascadeError, match=r"--cascade frozen \(stage 1\) does not support implicit-stage"):
        C.check_frozen_pair(stage_cfg, x2)
    with pytest.raises(C.CascadeError, match=r"--cascade frozen \(stage 2\) does not support implicit-stage"):
        C.check_frozen_pair(x2, stage_cfg)
    C.check_recursive(stage_cfg)                       # the recursive cascade supports the stage


def _record_encodes(model, monkeypatch):
    seen = []
    real = model.encode

    def encode(*args, **kw):
        feats = real(*args, **kw)
        seen.append(feats)
        return feats

    monkeypatch.setattr(model, "encode", encode)
    return seen


def test_stage_coarse_frozen_and_tracked(device, monkeypatch):
    """stage_coarse: frozen -> no u carries a graph, the pass-1 grids do, passes >= 2 have no grids and no
    extras are built; not frozen -> its us equal the per-pass u records of _train_recursive."""
    images, _ = _group(device=device)
    x = voxel_center_points(Grid(SHAPE), device=device)[:500]
    tracked = _stage_v2().to(device).train()
    rt = C.CascadeRuntime("recursive", tracked, passes=2, lambda_smooth_coarse=1.0)
    _, _, _, _, records = rt._train_recursive(images, x, amp=False, keep_fields=True)
    seen = _record_encodes(tracked, monkeypatch)
    feats1, us, extra, stats = rt.stage_coarse(images, amp=False, frozen=False)
    assert len(seen) == 2 and seen[0] is feats1 and len(feats1.grids) == 3 and seen[1].grids == []
    assert all(u.requires_grad for u in us) and set(extra) == {"loss_smooth_coarse_pass1"}
    assert set(stats) == {"pass1_disp_mm", "pass2_disp_mm", "prewarp_nonfinite"} and stats["pass1_disp_mm"] > 0.05
    for u, rec in zip(us, records):
        if device.type == "cpu":
            assert torch.equal(u, rec.u)
        else:
            assert _max((u - rec.u).detach()) <= 1e-6
    monkeypatch.undo()
    frozen = _stage_v2().to(device)
    frozen.freeze_coarse()
    frozen.train()
    rt = C.CascadeRuntime("recursive", frozen, passes=2, lambda_smooth_coarse=1.0)
    seen = _record_encodes(frozen, monkeypatch)
    feats1, us, extra, stats = rt.stage_coarse(images, amp=False, frozen=True)
    assert not any(u.requires_grad for u in us) and extra == {}
    assert all(g.requires_grad for g in feats1.grids) and not feats1.velocity.requires_grad
    assert seen[1].grids == [] and seen[1].factors == ()
    with pytest.raises(C.CascadeError, match="recursive"):
        C.CascadeRuntime("frozen", frozen, frozen=C.FrozenStage(_svf())).stage_coarse(images, False, True)


def test_dense_fields_keep_feats1(device, monkeypatch):
    """keep_feats1: the same fwd / inv bitwise, parts[0] == pass1_fwd, feats1 with the feature grids, pass 2
    encoded without heads."""
    images, _ = _group(device=device)
    model = _stage_v2().to(device)
    rt = C.CascadeRuntime("recursive", model, passes=2)
    ref = rt.dense_fields(images, inverses=True)
    assert ref.feats1 is None and ref.parts is None
    seen = _record_encodes(model, monkeypatch)
    got = rt.dense_fields(images, inverses=True, keep_feats1=True)
    assert torch.equal(got.fwd, ref.fwd) and torch.equal(got.inv, ref.inv)
    assert torch.equal(got.pass1_fwd, ref.pass1_fwd) and torch.equal(got.pass1_inv, ref.pass1_inv)
    assert len(got.parts) == 2 and got.parts[0] is got.pass1_fwd
    assert torch.equal(got.fwd[0], RC.compose_mm(got.parts[1][0], got.parts[0][0], Grid(SHAPE)))
    assert got.feats1 is seen[0] and len(got.feats1.grids) == 3 and seen[1].grids == []
