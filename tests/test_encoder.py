import contextlib
import time

import pytest
import torch
import torch.nn as nn

from inrgroup.coords import coarse_shape
from inrgroup.encoder import FULLRES_WIDTH, GroupFeatures, GroupUNet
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


# ------------------------------------------------------------------ velocity head (svf_coarse)
# state_dict keys of GroupUNet(**SMALL) at 413b34e (before the velocity head existed).
SMALL_KEYS_413B34E = [
    'stem.weight', 'stem.bias', 'enc.0.norm.weight', 'enc.0.norm.bias', 'enc.0.conv.weight', 'enc.0.conv.bias',
    'enc.1.norm.weight', 'enc.1.norm.bias', 'enc.1.conv.weight', 'enc.1.conv.bias', 'enc.2.norm.weight',
    'enc.2.norm.bias', 'enc.2.conv.weight', 'enc.2.conv.bias', 'enc.3.norm.weight', 'enc.3.norm.bias',
    'enc.3.conv.weight', 'enc.3.conv.bias', 'down.0.norm.weight', 'down.0.norm.bias', 'down.0.conv.weight',
    'down.0.conv.bias', 'down.1.norm.weight', 'down.1.norm.bias', 'down.1.conv.weight', 'down.1.conv.bias',
    'down.2.norm.weight', 'down.2.norm.bias', 'down.2.conv.weight', 'down.2.conv.bias', 'dec.0.norm.weight',
    'dec.0.norm.bias', 'dec.0.conv.weight', 'dec.0.conv.bias', 'dec.1.norm.weight', 'dec.1.norm.bias',
    'dec.1.conv.weight', 'dec.1.conv.bias', 'dec.2.norm.weight', 'dec.2.norm.bias', 'dec.2.conv.weight',
    'dec.2.conv.bias', 'heads.0.norm.weight', 'heads.0.norm.bias', 'heads.0.conv.weight', 'heads.0.conv.bias',
    'heads.1.norm.weight', 'heads.1.norm.bias', 'heads.1.conv.weight', 'heads.1.conv.bias', 'heads.2.norm.weight',
    'heads.2.norm.bias', 'heads.2.conv.weight', 'heads.2.conv.bias']


def _perturb_vel_head(enc, std=0.1, seed=1):
    g = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        w = enc.vel_head.conv.weight
        w.copy_(torch.randn(w.shape, generator=g, dtype=w.dtype).to(w.device) * std)


def _max_vel_diff(a, b):
    return torch.max(torch.abs(a.velocity.to(b.velocity.device) - b.velocity)).item()


def test_heads_false_and_trunk_grad_false(device):
    """Implicit-stage options (design 11.1): heads=False gives the layout of a model without heads and
    the default call's velocity; trunk_grad=False gives the default call's velocity and grids; in
    training with ckpt the velocity then has no grad and the feature grids have."""
    torch.manual_seed(0)
    enc = GroupUNet(velocity_factor=2, **SMALL).to(device).eval()
    _perturb_vel_head(enc)
    images = _images(3, ODD).to(device)
    with torch.no_grad():
        ref = enc(images)
        nh = enc(images, heads=False)
        ng = enc(images, trunk_grad=False)
        ch = enc(images, chunk=2, heads=False)
    tol = 0.0 if device.type == "cpu" else 1e-6
    assert nh.grids == [] and nh.means == [] and nh.factors == () and nh.velocity_factor == 2 and nh.n_subjects == 3
    assert _max_vel_diff(nh, ref) <= tol and _max_vel_diff(ng, ref) <= tol
    assert ng.factors == ref.factors and _max_diff(ng, ref) <= tol
    assert ch.grids == [] and ch.means == [] and ch.factors == () and _max_vel_diff(ch, ref) <= 1e-5
    enc.ckpt = True
    enc.train()
    feats = enc(images, trunk_grad=False)
    assert not feats.velocity.requires_grad and all(g.requires_grad for g in feats.grids)
    sum(g.square().sum() for g in feats.grids).backward()
    for name, p in enc.named_parameters():
        assert (p.grad is not None) == name.startswith("heads."), name
    with torch.no_grad():
        assert _max_vel_diff(feats, ref) <= tol and _max_diff(feats, ref) <= tol


@pytest.mark.parametrize("factor,level", [(2, 0), (4, 1)])
def test_velocity_head_level_shape_and_zero_init(device, factor, level):
    torch.manual_seed(0)
    enc = GroupUNet(velocity_factor=factor, **SMALL).to(device)
    assert enc.vel_level == level and enc.velocity_factor == factor
    assert enc.vel_head.conv.in_channels == SMALL["enc_widths"][level] and enc.vel_head.conv.out_channels == 3
    assert not enc.vel_head.group
    with torch.no_grad():
        feats = enc(_images(3, ODD).to(device))
    assert tuple(feats.velocity.shape) == (3, 3) + coarse_shape(ODD, factor)
    assert feats.velocity_factor == factor
    assert torch.equal(feats.velocity, torch.zeros_like(feats.velocity))
    _check_shapes(feats, 3, ODD, SMALL["feature_scales"], SMALL["feature_dim"])


@pytest.mark.parametrize("scales", [(2, 4, 8), ()])
@pytest.mark.parametrize("factor", [2, 4])
def test_velocity_head_chunked_equals_unchunked(device, scales, factor):
    torch.manual_seed(0)
    enc = GroupUNet(velocity_factor=factor, **dict(SMALL, feature_scales=scales)).to(device).eval().double()
    _perturb_vel_head(enc)
    images = _images(5, ODD).double().to(device)
    with torch.no_grad():
        ref = enc(images)
        out = enc(images, chunk=2)
        stored = enc(images.cpu(), chunk=1, store_device="cpu")
    assert ref.velocity.abs().max().item() > 1e-3
    assert _max_vel_diff(out, ref) <= 1e-10 and _max_vel_diff(stored, ref) <= 1e-10
    assert stored.velocity.device.type == "cpu"
    if scales:
        assert _max_diff(out, ref) <= 1e-10
    else:
        assert ref.grids == [] and ref.means == [] and out.grids == [] and ref.factors == ()
    for f in (ref, out, stored):
        assert f.n_subjects == 5


def test_velocity_factor_and_feature_scales_validation():
    with pytest.raises(ValueError):
        GroupUNet(velocity_factor=3, **SMALL)
    with pytest.raises(ValueError):
        GroupUNet(velocity_factor=32, **SMALL)
    with pytest.raises(ValueError):
        GroupUNet(**dict(SMALL, feature_scales=()))
    enc = GroupUNet(velocity_factor=2, **dict(SMALL, feature_scales=()))
    assert len(enc.heads) == 0 and enc.min_level == 0
    assert all(not isinstance(d, nn.Identity) for d in enc.dec)


def test_velocity_factor_4_prunes_unused_decoder_stage(device):
    torch.manual_seed(0)
    enc = GroupUNet(velocity_factor=4, **dict(SMALL, feature_scales=())).to(device)
    assert enc.min_level == 1 and isinstance(enc.dec[0], nn.Identity)
    assert not any(k.startswith("dec.0.") for k in enc.state_dict())
    _perturb_vel_head(enc)
    enc.train()
    feats = enc(_images(3, ODD).to(device))
    feats.velocity.square().sum().backward()
    for name, p in enc.named_parameters():
        assert p.grad is not None and torch.isfinite(p.grad).all(), name
    # With the default heads (2 mm level read) nothing is pruned.
    enc = GroupUNet(velocity_factor=4, **SMALL)
    assert enc.min_level == 0 and not isinstance(enc.dec[0], nn.Identity)


def test_velocity_factor_0_keeps_todays_modules():
    torch.manual_seed(0)
    enc = GroupUNet(**SMALL)
    assert list(enc.state_dict().keys()) == SMALL_KEYS_413B34E
    assert enc.vel_head is None and enc.velocity_factor == 0 and enc.min_level == 0
    # A v0-style state dict (exactly these keys and shapes) loads strictly into a fresh encoder
    # and gives the same features.
    sd = {k: v.clone() for k, v in enc.state_dict().items()}
    other = GroupUNet(**SMALL)
    other.load_state_dict(sd, strict=True)
    images = _images(2, ODD)
    with torch.no_grad():
        a, b = enc.eval()(images), other.eval()(images)
    assert a.velocity is None and a.velocity_factor == 0
    assert _max_diff(a, b) == 0.0
    # A state dict with a velocity head does not load into a velocity_factor 0 encoder.
    with pytest.raises(RuntimeError):
        other.load_state_dict(GroupUNet(velocity_factor=2, **SMALL).state_dict(), strict=True)


def test_group_features_velocity_to_and_cache(device):
    v = torch.randn(4, 3, 2, 3, 2, dtype=torch.float64)
    feats = GroupFeatures([], [], (), velocity=v, velocity_factor=4)
    assert feats.n_subjects == 4
    feats.cache["u"] = 1
    moved = feats.to(device=device, dtype=torch.float32)
    assert moved.velocity.device.type == device.type and moved.velocity.dtype == torch.float32
    assert moved.velocity_factor == 4 and moved.cache == {} and feats.cache == {"u": 1}
    assert torch.equal(moved.velocity.cpu(), v.float())
    assert "cache" not in repr(feats)
    old = GroupFeatures([torch.zeros(2, 1, 1, 1, 1)], [torch.zeros(1, 1, 1, 1, 1)], (1,))
    assert old.velocity is None and old.velocity_factor == 0 and old.n_subjects == 2
    assert old.to(dtype=torch.float64).velocity is None
    with pytest.raises(ValueError):
        GroupFeatures([], [], ()).n_subjects


# ------------------------------------------------------------------ 1 mm velocity head (factor 1)
EVEN = (24, 28, 24)


def _vel_head_keys(prefix=""):
    return [prefix + k for k in ("vel_head.norm.weight", "vel_head.norm.bias", "vel_head.conv.weight",
                                 "vel_head.conv.bias")]


@pytest.mark.parametrize("shape", [EVEN, ODD], ids=["even", "odd"])
@pytest.mark.parametrize("scales", [(2, 4, 8), ()])
def test_velocity_factor_1_shape_and_zero_init(device, shape, scales):
    torch.manual_seed(0)
    enc = GroupUNet(velocity_factor=1, **dict(SMALL, feature_scales=scales)).to(device)
    assert enc.vel_level == 0 and enc.min_level == 0 and enc.velocity_factor == 1
    assert enc.full_stem.in_channels == 1 and enc.full_stem.out_channels == FULLRES_WIDTH
    assert enc.full_stem.stride == (1, 1, 1) and torch.equal(enc.full_stem.bias, torch.zeros_like(enc.full_stem.bias))
    assert enc.vel_head.conv.in_channels == SMALL["enc_widths"][0] + FULLRES_WIDTH
    assert enc.vel_head.conv.out_channels == 3 and not enc.vel_head.group
    assert all(not isinstance(d, nn.Identity) for d in enc.dec)
    for train in (False, True):   # eval and the (uncheckpointed) training forward
        enc.train(train)
        feats = enc(_images(3, shape).to(device))
        assert tuple(feats.velocity.shape) == (3, 3) + tuple(shape) and feats.velocity_factor == 1
        assert torch.equal(feats.velocity, torch.zeros_like(feats.velocity))
    if scales:
        _check_shapes(feats, 3, shape, scales, SMALL["feature_dim"])


def test_velocity_factor_1_parameters_and_keys():
    # Default widths (enc_widths[0] = 16): full_stem Conv3d(1, 8, 3) = 224, vel_head Block(24, 3, 3) =
    # norm 48 + conv 1,947 -> 2,219 parameters.
    f1 = GroupUNet(velocity_factor=1, feature_scales=())
    f2 = GroupUNet(velocity_factor=2, feature_scales=())
    head = sum(p.numel() for n, p in f1.named_parameters() if n.startswith(("full_stem.", "vel_head.")))
    assert head == 2219
    shared = [k for k in f2.state_dict() if not k.startswith("vel_head.")]
    assert list(f1.state_dict().keys()) == shared + ["full_stem.weight", "full_stem.bias"] + _vel_head_keys()
    # Factors >= 2 build exactly the pre-factor-1 modules: no full_stem, today's keys.
    for factor in (2, 4):
        enc = GroupUNet(velocity_factor=factor, **SMALL)
        assert not hasattr(enc, "full_stem")
        assert list(enc.state_dict().keys()) == SMALL_KEYS_413B34E + _vel_head_keys()
    # fullres_chunk is a runtime knob: same keys, validated.
    assert list(GroupUNet(velocity_factor=1, fullres_chunk=1, **SMALL).state_dict()) == \
        list(GroupUNet(velocity_factor=1, **SMALL).state_dict())
    for bad in (0, -1):
        with pytest.raises(ValueError):
            GroupUNet(velocity_factor=1, fullres_chunk=bad, **SMALL)


@pytest.mark.parametrize("scales", [(2, 4, 8), ()])
def test_velocity_factor_1_chunked_equals_unchunked(device, scales):
    torch.manual_seed(0)
    enc = GroupUNet(velocity_factor=1, **dict(SMALL, feature_scales=scales)).to(device).eval()
    _perturb_vel_head(enc)
    images = _images(5, ODD).to(device)
    # Batch-independent native conv on CPU, cuDNN as is (see test_streaming_equals_unchunked).
    with torch.no_grad(), _mkldnn(device.type != "cpu"):
        ref = enc(images)
        out = {c: enc(images, chunk=c) for c in (1, 2)}
        stored = enc(images.cpu(), chunk=2, store_device="cpu")
    assert ref.velocity.abs().max().item() > 1e-3
    grid_tol = 1e-5 if device.type == "cpu" else 5e-5   # feature grids: the existing streaming bound
    for c, f in out.items():
        assert _max_vel_diff(f, ref) <= 1e-5, c
        if scales:
            assert _max_diff(f, ref) <= grid_tol
    assert stored.velocity.device.type == "cpu" and _max_vel_diff(stored, ref) <= 1e-5
    assert tuple(stored.velocity.shape) == (5, 3) + ODD
    enc = enc.double()   # float64 with the default backends: exact up to rounding
    with torch.no_grad():
        ref = enc(images.double())
        for c in (1, 2):
            assert _max_vel_diff(enc(images.double(), chunk=c), ref) <= 1e-10, c
