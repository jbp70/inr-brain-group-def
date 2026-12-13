import contextlib
import time

import pytest
import torch

from inrgroup.coords import coarse_shape
from inrgroup.encoder import GroupFeatures, GroupUNet
from inrgroup.model import ModelConfig, build_model

ODD = (21, 26, 19)
SMALL = dict(enc_widths=(8, 12, 16, 16), feature_scales=(2, 4, 8), feature_dim=8)


def _images(n, shape, seed=0):
    g = torch.Generator().manual_seed(seed)
    return torch.rand((n, 1) + tuple(shape), generator=g)


def _check_shapes(feats, n, shape, scales, dim):
    assert isinstance(feats, GroupFeatures)
    assert feats.factors == tuple(scales) and feats.n_subjects == n
    for g, m, f in zip(feats.grids, feats.means, scales):
        assert tuple(g.shape) == (n, dim) + coarse_shape(shape, f)
        assert tuple(m.shape) == (1, dim) + coarse_shape(shape, f)


@contextlib.contextmanager
def _mkldnn(enabled):
    old = torch.backends.mkldnn.enabled
    torch.backends.mkldnn.enabled = enabled
    try:
        yield
    finally:
        torch.backends.mkldnn.enabled = old


def _max_diff(a, b):
    return max(torch.max(torch.abs(x.to(y.device) - y)).item()
               for x, y in zip(a.grids + a.means, b.grids + b.means))


def test_feature_shapes_full_size():
    cfg = ModelConfig()
    model = build_model(cfg).eval()
    t0 = time.time()
    with torch.no_grad():
        feats = model.encode(_images(1, cfg.grid_shape))
    elapsed = time.time() - t0
    print("full-size encode (CPU, N=1): {:.1f} s".format(elapsed))
    _check_shapes(feats, 1, cfg.grid_shape, cfg.feature_scales, cfg.feature_dim)
    assert all(g.dtype == torch.float32 for g in feats.grids)
    assert tuple(feats.grids[0].shape[2:]) == (80, 112, 96)


def test_feature_shapes_odd(device):
    enc = GroupUNet(**SMALL).to(device)
    with torch.no_grad():
        feats = enc(_images(3, ODD).to(device))
    _check_shapes(feats, 3, ODD, SMALL["feature_scales"], SMALL["feature_dim"])
    for g, m in zip(feats.grids, feats.means):
        assert torch.allclose(g.mean(0, keepdim=True), m)


@pytest.mark.parametrize("group_blocks", ["decoder", "all", "none"])
@pytest.mark.parametrize("chunk", [1, 2])
def test_streaming_equals_unchunked(device, group_blocks, chunk):
    torch.manual_seed(0)
    enc = GroupUNet(group_blocks=group_blocks, **SMALL).to(device).eval()
    images = _images(5, ODD).to(device)
    # On CPU the oneDNN conv kernels round differently for different batch sizes (~1e-5 after
    # the 9 blocks even with group_blocks='none', where chunking changes nothing else), so the
    # float32 check uses the batch-independent native conv there; cuDNN is used as is.
    with torch.no_grad(), _mkldnn(device.type != "cpu"):
        ref = enc(images)
        out = enc(images, chunk=chunk)
        stored = enc(images.cpu(), chunk=chunk, store_device="cpu")
    assert all(g.device == images.device for g in out.grids)
    assert all(g.device.type == "cpu" for g in stored.grids + stored.means)
    # cuDNN may pick different conv algorithms for different batch sizes (8.7e-6 on the GTX 1080;
    # other GPUs differ), so the float32 CUDA bound is loose; the float64 check below is the
    # exactness proof.
    tol = 1e-5 if device.type == "cpu" else 5e-5
    assert _max_diff(out, ref) <= tol
    assert _max_diff(stored, ref) <= tol
    # float64 with the default backends: exact up to rounding on every device.
    enc = enc.double()
    with torch.no_grad():
        assert _max_diff(enc(images.double(), chunk=chunk), enc(images.double())) <= 1e-10


@pytest.mark.parametrize("group_blocks", ["decoder", "all", "none"])
def test_permutation_equivariance(device, group_blocks):
    torch.manual_seed(0)
    enc = GroupUNet(group_blocks=group_blocks, **SMALL).to(device).eval()
    images = _images(4, ODD).to(device)
    perm = torch.tensor([2, 0, 3, 1], device=device)
    with torch.no_grad():
        ref = enc(images)
        out = enc(images[perm])
    for g, gp in zip(ref.grids, out.grids):
        assert torch.max(torch.abs(g[perm] - gp)).item() <= 1e-5
    for m, mp in zip(ref.means, out.means):
        assert torch.max(torch.abs(m - mp)).item() <= 1e-5


def test_group_blocks_use_group_information(device):
    # With group blocks a subject's features depend on the other subjects; with 'none' they do not.
    images = _images(3, ODD).to(device)
    other = images.clone()
    other[1:] = _images(2, ODD, seed=1).to(device)
    for group_blocks, depends in (("decoder", True), ("none", False)):
        torch.manual_seed(0)
        enc = GroupUNet(group_blocks=group_blocks, **SMALL).to(device).eval()
        with torch.no_grad():
            a, b = enc(images).grids[0][0], enc(other).grids[0][0]
        assert (torch.max(torch.abs(a - b)).item() > 1e-4) == depends


def test_checkpointing_matches(device):
    torch.manual_seed(0)
    enc = GroupUNet(**SMALL).to(device).train()
    images = _images(3, ODD).to(device)
    grads = []
    outs = []
    for ckpt in (False, True):
        enc.ckpt = ckpt
        enc.zero_grad()
        feats = enc(images)
        sum(g.square().sum() for g in feats.grids).backward()
        outs.append(feats.grids[0].detach())
        grads.append([p.grad.clone() for p in enc.parameters()])
    assert torch.allclose(outs[0], outs[1], atol=1e-6)
    # cuDNN backward kernels are not bitwise deterministic, and the conv biases in front of an
    # instance norm have an exactly-zero true gradient (pure noise), so compare against the
    # largest gradient of the network.
    scale = max(torch.max(torch.abs(a)).item() for a in grads[0])
    for a, b in zip(*grads):
        assert torch.max(torch.abs(a - b)).item() <= 1e-5 * scale
