import json

import pytest
import torch

from inrgroup import deformation, svf
from inrgroup import fields as FL
from inrgroup.coords import Grid, coarse_shape, sample_features, sample_volume, voxel_center_points
from inrgroup.decoders import FiLMSiren
from inrgroup.deformation import DEFORMATION_MODELS, CenteredDisplacement, DeformationModel, SVFCoarse
from inrgroup.encoder import GroupFeatures
from inrgroup.losses import LossConfig, compute_losses
from inrgroup.model import GroupRegNet, ModelConfig, build_model
from inrgroup.sampling import PatchSampler, sample_labels_onehot
from inrgroup.train import Trainer
from tests.test_svf import _smooth_velocity

ODD = (21, 26, 19)
KINDS = ["fourier", "siren"]


def _cfg(decoder="fourier", **kw):
    base = dict(grid_shape=ODD, enc_widths=(8, 12, 16, 16), feature_scales=(2, 4, 8), feature_dim=8,
                decoder=decoder, hidden=32, layers=4)
    base.update(kw)
    return ModelConfig(**base)


def _model(decoder, device):
    torch.manual_seed(0)
    return build_model(_cfg(decoder)).to(device)


def _perturb(model, std=0.1, seed=1):
    """The output layer (and FiLM) are zero-initialized; give them random weights so u != 0."""
    dec = model.deformation.decoder
    g = torch.Generator().manual_seed(seed)
    mods = [dec.out] + ([dec.film] if isinstance(dec, FiLMSiren) else [])
    with torch.no_grad():
        for lin in mods:
            lin.weight.copy_(torch.randn(lin.weight.shape, generator=g) * std)


def _images(n, device, seed=0):
    g = torch.Generator().manual_seed(seed)
    return torch.rand((n, 1) + ODD, generator=g).to(device)


def _points(k, device, seed=3):
    """Random template points over the grid box extended by 10 % (border reads included)."""
    g = torch.Generator().manual_seed(seed)
    half = torch.tensor(Grid(ODD).half_extent_mm())
    return ((torch.rand(k, 3, generator=g) * 2 - 1) * 1.1 * half).to(device)


@pytest.mark.parametrize("kind", KINDS)
@pytest.mark.parametrize("n", [2, 5])
def test_exact_centering(device, kind, n):
    model = _model(kind, device).eval()
    _perturb(model)
    images, x = _images(n, device), _points(2000, device)
    with torch.no_grad():
        feats = model.encode(images)
        u = model.deformation.decode(feats, x)
        d = model.deformation.displacements(feats, x)
    umax = u.abs().max().item()
    assert umax > 1e-3
    assert d.sum(0).abs().max().item() <= 1e-6 * umax + 1e-7
    model = model.double()
    with torch.no_grad():
        feats = model.encode(images.double())
        d64 = model.deformation.displacements(feats, x.double())
    assert d64.dtype == torch.float64
    assert d64.sum(0).abs().max().item() <= 1e-12


@pytest.mark.parametrize("kind", KINDS)
def test_zero_init_identity_and_gradients(device, kind):
    model = _model(kind, device).train()
    images, x = _images(3, device), _points(500, device)
    phi, feats = model(images, x)
    assert phi.shape == (3, 500, 3)
    assert torch.equal(phi, x.unsqueeze(0).expand(3, -1, -1))
    _perturb(model)
    phi, _ = model(images, x)
    (phi - x).square().sum().backward()
    for name, p in model.named_parameters():
        assert p.grad is not None, name
    enc = sum(p.grad.abs().sum().item() for p in model.encoder.parameters())
    dec = sum(p.grad.abs().sum().item() for p in model.deformation.parameters())
    assert enc > 0 and dec > 0


@pytest.mark.parametrize("kind", KINDS)
def test_subject_chunked_maps_and_displacements(device, kind):
    model = _model(kind, device).eval()
    _perturb(model)
    images, x = _images(5, device), _points(800, device)
    with torch.no_grad():
        feats = model.encode(images)
        ref = model.maps(feats, x)
        chunked = model.maps(feats, x, subject_chunk=2)
        d = model.deformation.displacements(feats, x)
        streamed = model.maps(model.encode(images, chunk=2, store_device="cpu"), x, subject_chunk=2)
        u = model.deformation.decode(feats, x)
    # Chunks change the matmul batch sizes and so the float32 rounding (amplified by the SIREN's
    # omega0 = 30), and x + d - x rounds at the scale of |x|: bounds relative to max(|u|, |x|).
    scale = max(u.abs().max().item(), x.abs().max().item())
    assert d.abs().max().item() > 1e-4
    assert torch.max(torch.abs(chunked - ref)).item() <= 1e-5 * scale
    assert torch.max(torch.abs((ref - x) - d)).item() <= 1e-6 * scale
    # Streamed features differ from the whole-group ones by <= 1e-5 (test_encoder); the SIREN
    # amplifies feature differences, so this end-to-end check is a looser sanity bound.
    assert torch.max(torch.abs(streamed - ref)).item() <= 1e-4 * scale


def test_registry_and_interface():
    assert DEFORMATION_MODELS == {"centered_disp": CenteredDisplacement, "svf_coarse": SVFCoarse}
    assert CenteredDisplacement.name == "centered_disp" and CenteredDisplacement.exact_center
    assert not CenteredDisplacement.has_coarse
    assert SVFCoarse.name == "svf_coarse" and SVFCoarse.exact_center is False and SVFCoarse.has_coarse is True
    assert issubclass(CenteredDisplacement, DeformationModel) and issubclass(SVFCoarse, DeformationModel)
    model = build_model(_cfg())
    assert isinstance(model, GroupRegNet) and isinstance(model.deformation, CenteredDisplacement)
    with pytest.raises(ValueError):
        model.encode(torch.zeros(2, 1, 20, 26, 19))
    model = build_model(_cfg(deformation="svf_coarse"))
    assert isinstance(model.deformation, SVFCoarse)
    assert (model.deformation.factor, model.deformation.steps, model.deformation.residual) == (2, 7, True)
    assert model.deformation.coarse_spacing == (2.0, 2.0, 2.0)


def test_model_config_round_trip_and_validation():
    cfg = _cfg("siren", spacing=1.0)
    d = json.loads(json.dumps(cfg.to_dict()))
    back = ModelConfig.from_dict(d)
    assert back == cfg and isinstance(back.grid_shape, tuple) and isinstance(back.enc_widths, tuple)
    assert ModelConfig.from_dict(ModelConfig().to_dict()) == ModelConfig()
    with pytest.raises(ValueError):
        ModelConfig.from_dict(dict(d, extra=1))
    for bad in (dict(group_blocks="enc"), dict(norm="batch"), dict(decoder="relu"),
                dict(feature_scales=(3,)), dict(feature_scales=(32,)), dict(deformation="svf_points"),
                dict(enc_widths=(8, 8, 8, 8, 8)), dict(decoder="siren", layers=1)):
        with pytest.raises(ValueError):
            _cfg(**bad).validate()
    # svf_coarse configurations.
    for kw in (dict(), dict(svf_factor=4, svf_steps=0, svf_residual=False), dict(svf_factor=16, svf_steps=12)):
        svf = _cfg(deformation="svf_coarse", **kw)
        back = ModelConfig.from_dict(json.loads(json.dumps(svf.to_dict())))
        assert back == svf and isinstance(back.svf_residual, bool)
    for bad in (dict(svf_factor=3), dict(svf_factor=32), dict(svf_steps=-1), dict(svf_steps=13),
                dict(svf_residual=1)):
        with pytest.raises(ValueError):
            _cfg(deformation="svf_coarse", **bad).validate()
    _cfg(svf_factor=3, svf_steps=-1).validate()  # the svf fields are checked only for svf_coarse
    # A config dict written before the svf fields existed (e.g. the v0 / sweep checkpoints).
    old = {k: v for k, v in d.items() if not k.startswith("svf_")}
    assert len(old) == len(d) - 3
    back = ModelConfig.from_dict(old)
    assert back == cfg and (back.svf_factor, back.svf_steps, back.svf_residual) == (2, 7, True)


# ------------------------------------------------------------------ centered_disp unchanged
def test_centered_disp_construction_unchanged():
    """Seed-0 initialisation of the test config at 413b34e (64 tensors, float64 sums)."""
    torch.manual_seed(0)
    model = build_model(_cfg())
    sd = model.state_dict()
    assert len(sd) == 64 and not any("vel_head" in k for k in sd)
    assert sum(float(v.double().abs().sum()) for v in sd.values()) == pytest.approx(4544.479783061553, rel=1e-12)
    assert float(sd["encoder.heads.2.conv.weight"].double().sum()) == pytest.approx(2.5836832362620044, rel=1e-12)
    assert float(sd["deformation.decoder.hidden.3.weight"].double().sum()) == pytest.approx(
        -4.490339509007754, rel=1e-12)


def test_centered_disp_forward_parts_and_invert(device):
    model = _model("fourier", device).eval()
    _perturb(model, std=0.02)
    feats = model.encode(_images(2, device))
    x = _points(300, device)
    with torch.no_grad():
        parts = model.maps_parts(feats, x)
        maps = model.maps(feats, x)
    assert torch.equal(parts.maps, maps) and torch.equal(parts.reg_disp, maps - x)
    assert parts.coarse_disp is None and parts.coarse_spacing is None
    fwd = FL.dense_maps(model, feats)
    mask = _images(1, device)[0, 0] > 0.3
    inv, stats = model.deformation.invert(feats, 1, fwd[1], None, model.grid, 20, 1e-4, mask)
    ref, ref_stats = FL.invert_fixed_point(fwd[1], model.grid, 20, 1e-4, mask)
    assert torch.equal(inv, ref) and stats == ref_stats


def test_centered_disp_unused_decoder_stage_without_scale_2(device):
    """Round-3 NIT: centered_disp with feature_scales omitting 2 keeps today's unused encoder.dec.0
    (gradient None); every other parameter gets a gradient."""
    torch.manual_seed(0)
    model = build_model(_cfg(feature_scales=(4, 8))).to(device).train()
    _perturb(model)
    images, x = _images(3, device), _points(400, device)
    phi, _ = model(images, x)
    (phi - x).square().sum().backward()
    none = sorted(n for n, p in model.named_parameters() if p.grad is None)
    assert none and all(n.startswith("encoder.dec.0.") for n in none)
    assert none == sorted(n for n, _ in model.named_parameters() if n.startswith("encoder.dec.0."))


# ------------------------------------------------------------------ svf_coarse
def _svf_model(device, residual=True, factor=2, steps=7, seed=0, **kw):
    torch.manual_seed(seed)
    cfg = _cfg(deformation="svf_coarse", svf_factor=factor, svf_steps=steps, svf_residual=residual, **kw)
    return build_model(cfg).to(device)


def _perturb_svf(model, vel_std=0.05, dec_std=0.02, seed=1):
    g = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        w = model.encoder.vel_head.conv.weight
        w.copy_((torch.randn(w.shape, generator=g, dtype=torch.float64) * vel_std).to(w))
    if model.deformation.residual:
        _perturb(model, std=dec_std, seed=seed + 1)


def _with_velocity(feats, v):
    return GroupFeatures(feats.grids, feats.means, feats.factors, velocity=v.to(feats.velocity),
                         velocity_factor=feats.velocity_factor)


def _smooth_feats(model, feats, amp_vox, seed=0):
    n = feats.n_subjects
    v = _smooth_velocity(n, tuple(feats.velocity.shape[2:]), amp_vox, model.deformation.coarse_spacing, seed=seed)
    return _with_velocity(feats, v)


def _dense_reg(model, feats):
    x = voxel_center_points(model.grid, device=feats.velocity.device, dtype=feats.velocity.dtype)
    with torch.no_grad():
        parts = model.maps_parts(feats, x)
    n = feats.n_subjects
    reg = None if parts.reg_disp is None else parts.reg_disp.float().reshape((n,) + model.grid.shape + (3,))
    return (parts.maps - x).float().reshape((n,) + model.grid.shape + (3,)), reg


def test_svf_constructor_and_structure():
    grid = Grid(ODD)
    with pytest.raises(ValueError):
        SVFCoarse(None, grid, residual=True)
    d = SVFCoarse(None, grid, factor=4, steps=3, residual=False)
    assert d.decoder is None and d.coarse_grid_shape == coarse_shape(ODD, 4)
    for factor in (2, 4):
        model = build_model(_cfg(deformation="svf_coarse", svf_factor=factor, svf_residual=False))
        names = [n for n, _ in model.named_parameters()]
        assert model.deformation.decoder is None and len(model.encoder.heads) == 0
        assert not any(n.startswith("deformation.") or n.startswith("encoder.heads.") for n in names)
        assert any(n.startswith("encoder.vel_head.") for n in names)
        assert isinstance(model.encoder.dec[0], torch.nn.Identity) == (factor == 4)
    # With a residual (and for centered_disp) the decoder and its ckpt_chunk are set as before.
    for kw in (dict(deformation="svf_coarse"), dict()):
        model = build_model(_cfg(**kw), ckpt_decoder=64)
        assert model.deformation.decoder.ckpt_chunk == 64
        assert len(model.encoder.heads) == 3


@pytest.mark.parametrize("residual", [True, False])
@pytest.mark.parametrize("factor", [2, 4])
def test_svf_zero_init_identity(device, residual, factor):
    model = _svf_model(device, residual, factor).train()
    images, x = _images(3, device), _points(500, device)
    feats = model.encode(images)
    parts = model.maps_parts(feats, x)
    assert torch.equal(parts.maps, x.unsqueeze(0).expand(3, -1, -1))
    assert torch.equal(parts.coarse_disp, torch.zeros_like(parts.coarse_disp))
    assert tuple(parts.coarse_disp.shape) == (3, 3) + coarse_shape(ODD, factor)
    assert parts.coarse_spacing == (float(factor),) * 3
    if residual:
        assert torch.equal(parts.reg_disp, torch.zeros_like(parts.reg_disp))
    else:
        assert parts.reg_disp is None
    phi, _ = model(images, x)
    assert torch.equal(phi, parts.maps)


def test_svf_centring(device):
    # steps 0: coarse() returns the centred velocity itself.
    model = _svf_model(device, residual=True, steps=0).eval()
    _perturb_svf(model)
    with torch.no_grad():
        feats = model.encode(_images(4, device))
        v = model.deformation.coarse(feats, device)
        parts = model.maps_parts(feats, _points(1000, device))
    vmax = feats.velocity.abs().max().item()
    assert vmax > 1e-2 and v.dtype == torch.float32
    assert v.sum(0).abs().max().item() <= 1e-6 * vmax
    assert torch.allclose(v, feats.velocity - feats.velocity.mean(0, keepdim=True), atol=1e-6 * vmax)
    rmax = parts.reg_disp.abs().max().item()
    assert rmax > 1e-3
    assert parts.reg_disp.sum(0).abs().max().item() <= 1e-6 * rmax


def test_svf_no_residual_smooth_velocity_does_not_fold(device):
    model = _svf_model(device, residual=False).eval()
    with torch.no_grad():
        feats = _smooth_feats(model, model.encode(_images(3, device)), amp_vox=1.5)
    fwd = FL.dense_maps(model, feats)
    s = torch.tensor(model.grid.spacing, device=device)
    det = FL.jacobian_det_grid(fwd / s)
    assert fwd.abs().max().item() > 1.0 and det.min().item() < 0.9
    assert FL.folding_pct(det, torch.ones(det.shape, dtype=torch.bool, device=device)) == 0.0


def test_svf_subject_chunked_equals_unchunked(device):
    model = _svf_model(device).eval().double()
    _perturb_svf(model)
    x = _points(800, device).double()
    with torch.no_grad():
        feats = model.encode(_images(5, device).double())
        ref = model.maps_parts(feats, x)
        feats.cache.clear()
        out = model.maps_parts(feats, x, subject_chunk=2)
    assert (ref.maps - x).abs().max().item() > 1e-2 and ref.reg_disp.abs().max().item() > 1e-3
    assert torch.max(torch.abs(out.maps - ref.maps)).item() <= 1e-10
    assert torch.max(torch.abs(out.reg_disp - ref.reg_disp)).item() <= 1e-10
    assert torch.max(torch.abs(out.coarse_disp - ref.coarse_disp)).item() <= 1e-10


@pytest.mark.parametrize("residual", [True, False])
def test_svf_streamed_dense_maps_equal_whole_group(device, residual):
    model = _svf_model(device, residual).eval().double()
    _perturb_svf(model)
    images = _images(5, device).double()
    with torch.no_grad():
        whole = model.encode(images)
        streamed = model.encode(images, chunk=1, store_device="cpu")
    assert streamed.velocity.device.type == "cpu" and streamed.n_subjects == whole.n_subjects == 5
    ref = FL.dense_maps(model, whole, point_chunk=4000)
    out = FL.dense_maps(model, streamed, point_chunk=3000, subject_chunk=2, out_device="cpu")
    assert out.device.type == "cpu" and ref.abs().max().item() > 1e-2
    assert torch.max(torch.abs(out - ref.cpu())).item() <= 1e-10


def test_svf_gradients_reach_velocity_head_and_decoder(device):
    model = _svf_model(device).train()
    _perturb_svf(model)
    images, x = _images(3, device), _points(500, device)
    feats = model.encode(images)
    parts = model.maps_parts(feats, x)
    ((parts.maps - x).square().sum() + parts.reg_disp.square().sum()).backward()
    for name, p in model.named_parameters():
        assert p.grad is not None and torch.isfinite(p.grad).all(), name
    vel = sum(p.grad.abs().sum().item() for p in model.encoder.vel_head.parameters())
    dec = sum(p.grad.abs().sum().item() for p in model.deformation.decoder.parameters())
    heads = sum(p.grad.abs().sum().item() for p in model.encoder.heads.parameters())
    assert vel > 0 and dec > 0 and heads > 0


@pytest.mark.parametrize("residual", [True, False])
@pytest.mark.parametrize("factor", [2, 4])
def test_svf_every_parameter_gets_a_finite_gradient(device, residual, factor):
    """One `Trainer.train_step` (parts-aware losses incl. the coarse smoothness): every parameter
    has a non-None, finite gradient."""
    model = _svf_model(device, residual, factor).train()
    _perturb_svf(model)
    if factor == 4 and not residual:
        assert isinstance(model.encoder.dec[0], torch.nn.Identity)
    images = _images(3, device)
    labels = torch.randint(0, 5, (3,) + ODD, generator=torch.Generator().manual_seed(0)).to(device)
    sampler = PatchSampler(model.grid, 2, 5, 1.0, None, 0.0, seed=0)
    trainer = Trainer(model, LossConfig(ncc_window=5, lambda_smooth_coarse=1.0), sampler, device, warmup=0,
                      steps=10, clip=0.0, seed=0, flip_prob=0.0, n_classes=5)
    out = trainer.train_step(images, labels, 0)
    assert out["nonfinite"] == 0 and "loss_smooth_coarse" in out
    assert ("loss_smooth" in out) == residual
    for name, p in model.named_parameters():
        assert p.grad is not None and torch.isfinite(p.grad).all(), name
    assert sum(p.grad.abs().sum().item() for p in model.parameters()) > 0


def test_svf_feature_positions_carry_no_gradient(device, monkeypatch):
    model = _svf_model(device).train()
    _perturb_svf(model)
    calls = []
    orig = deformation.sample_features_points

    def spy(grids, factors, pts, grid):
        calls.append((tuple(factors), pts.requires_grad))
        return orig(grids, factors, pts, grid)

    monkeypatch.setattr(deformation, "sample_features_points", spy)
    feats = model.encode(_images(3, device))
    x = _points(200, device)
    model.maps_parts(feats, x)
    model.maps_parts(feats, x, subject_chunk=2)
    feature_calls = [c for c in calls if c[0] == feats.factors]
    coarse_calls = [c for c in calls if c[0] == (2,)]
    assert len(feature_calls) == 1 + 2 * 2 and not any(g for _, g in feature_calls)
    assert len(coarse_calls) == 2 and all(g for _, g in coarse_calls)  # u at x + r keeps its gradient


def test_svf_coarse_cache(device, monkeypatch):
    model = _svf_model(device).train()
    _perturb_svf(model)
    count = []
    orig = svf.integrate_svf
    monkeypatch.setattr(svf, "integrate_svf", lambda *a, **k: count.append(1) or orig(*a, **k))
    images, x = _images(3, device), _points(300, device)
    feats = model.encode(images)               # one training step: several calls, one integration
    model.maps_parts(feats, x)
    model.maps(feats, x[:100])
    assert len(count) == 1
    # A no-grad entry is not reused under grad (and vice versa).
    feats = model.encode(images)
    with torch.no_grad():
        model.maps(feats, x)
    assert len(count) == 2
    phi = model.maps(feats, x)
    assert len(count) == 3 and phi.requires_grad
    # One integration per dense_maps call over several point chunks (and per subject chunk).
    model.eval()
    with torch.no_grad():
        feats = model.encode(images)
    count.clear()
    FL.dense_maps(model, feats, point_chunk=1000)
    assert len(count) == 1
    count.clear()
    FL.dense_maps(model, feats, point_chunk=1000, subject_chunk=2)
    assert len(count) == 2
    FL.dense_maps(model, feats, point_chunk=1000, subject_chunk=2)
    assert len(count) == 2                     # same feats object, cached


def test_svf_invert(device):
    # The coarse part is exact up to the trilinear interpolation of exp(-v) vs exp(v) to the fine
    # grid (error ~ amplitude x curvature; 0.03 voxel at 0.5 coarse voxels on this small grid,
    # 0.06 at 1 coarse voxel), so the field is kept at half a coarse voxel.
    model = _svf_model(device).eval()
    _perturb_svf(model, dec_std=0.2)
    with torch.no_grad():
        feats = _smooth_feats(model, model.encode(_images(3, device)), amp_vox=0.5)
    fwd, reg = _dense_reg(model, feats)
    assert fwd.abs().max().item() > 1.0 and 1e-2 < reg.abs().max().item() < 0.5
    s = torch.tensor(model.grid.spacing, device=device)
    inner = (slice(3, -3),) * 3
    for i in range(3):
        inv, stats = model.deformation.invert(feats, i, fwd[i], reg[i], model.grid, 50, 1e-5)
        err = torch.linalg.vector_norm(FL.compose_grid(inv / s, fwd[i] / s), dim=-1)[inner].max().item()
        assert err < 0.05, (i, err)
        assert stats["residual_inverse_iters"] == stats["iters"] >= 1 and stats["converged"]
        assert stats["residual_max_mm"] >= err * 0.999 - 1e-6
        assert set(stats) == {"residual_mean_mm", "residual_max_mm", "nonconverged_frac", "iters", "max_step",
                              "converged", "residual_inverse_iters"}
    assert ("vbar", feats.velocity.device, False) in feats.cache


def test_svf_invert_no_residual_and_steps_zero(device):
    model = _svf_model(device, residual=False).eval()
    with torch.no_grad():
        feats = _smooth_feats(model, model.encode(_images(2, device)), amp_vox=0.5)
    fwd, reg = _dense_reg(model, feats)
    assert reg is None and fwd.abs().max().item() > 0.5
    s = torch.tensor(model.grid.spacing, device=device)
    inv, stats = model.deformation.invert(feats, 0, fwd[0], None, model.grid)
    err = torch.linalg.vector_norm(FL.compose_grid(inv / s, fwd[0] / s), dim=-1)[3:-3, 3:-3, 3:-3].max().item()
    assert err < 0.05
    assert stats["iters"] == 0 and stats["max_step"] == 0.0 and stats["converged"] is True
    assert stats["residual_inverse_iters"] == 0
    # steps 0: no factorisation; the full field is inverted by the fixed point.
    model = _svf_model(device, residual=True, steps=0).eval()
    _perturb_svf(model)
    with torch.no_grad():
        feats = model.encode(_images(2, device))
    fwd, reg = _dense_reg(model, feats)
    inv, stats = model.deformation.invert(feats, 1, fwd[1], reg[1], model.grid, 30, 1e-4)
    ref, ref_stats = FL.invert_fixed_point(fwd[1], model.grid, 30, 1e-4)
    assert torch.equal(inv, ref)
    assert stats == dict(ref_stats, residual_inverse_iters=ref_stats["iters"])


# ------------------------------------------------------------------ svf_coarse inference integration
_INNER = (slice(3, -3),) * 3
_STATS_KEYS = {"residual_mean_mm", "residual_max_mm", "nonconverged_frac", "iters", "max_step", "converged",
               "residual_inverse_iters"}


def _svf_group(device, residual, amp_vox=0.5, n=3, steps=7, dec_std=0.2, dtype=torch.float32):
    model = _svf_model(device, residual, steps=steps).eval().to(dtype)
    _perturb_svf(model, dec_std=dec_std)
    with torch.no_grad():
        feats = _smooth_feats(model, model.encode(_images(n, device).to(dtype)), amp_vox=amp_vox)
    return model, feats


def _inverses(model, feats, fwd, reg):
    return [model.deformation.invert(feats, i, fwd[i], None if reg is None else reg[i], model.grid, 50, 1e-5)
            for i in range(feats.n_subjects)]


@pytest.mark.parametrize("residual", [True, False])
def test_svf_explicit_default_integration_is_identical(device, residual):
    model, feats = _svf_group(device, residual)
    fwd, reg = _dense_reg(model, feats)
    ref_inv = _inverses(model, feats, fwd, reg)
    assert model.deformation.integration_info() == {"grid": "coarse", "steps": 7, "checkpoint_steps": 7,
                                                    "factor": 2}
    for setting in (("coarse", None), ("coarse", model.deformation.steps)):
        model.deformation.set_integration(*setting)
        feats.cache.clear()
        fwd2, reg2 = _dense_reg(model, feats)
        assert torch.equal(fwd2, fwd)
        assert (reg2 is None and reg is None) or torch.equal(reg2, reg)
        for (inv, st), (inv_r, st_r) in zip(_inverses(model, feats, fwd2, reg2), ref_inv):
            assert torch.equal(inv, inv_r) and st == st_r


def test_svf_set_integration_rejects_bad_settings():
    d = SVFCoarse(None, Grid(ODD), residual=False)
    for bad in (("medium", None), ("Fine", None), ("fine", -1), ("coarse", 1.5), ("fine", True), ("fine", "7")):
        with pytest.raises(ValueError):
            d.set_integration(*bad)
    assert (d.integration_grid, d.integration_steps) == ("coarse", None)
    for scale in (0, 0.0, -1.0, float("nan"), float("inf"), True, "1.3", None):
        with pytest.raises(ValueError):
            d.set_integration("fine", 8, scale)
    assert (d.integration_grid, d.integration_steps, d.velocity_scale) == ("coarse", None, 1.0)
    d.set_integration("fine", 0)
    assert d.integration_info() == {"grid": "fine", "steps": 0, "checkpoint_steps": 7, "factor": 2}
    d.set_integration("coarse", None, 1.3)
    assert d.velocity_scale == 1.3 and not d._default_integration()
    d.set_integration("coarse", None, 1)
    assert d.velocity_scale == 1.0 and isinstance(d.velocity_scale, float) and d._default_integration()
    # With a residual, a scale != 1 is rejected (the residual is decoded at the unscaled psi_i(x)).
    model = _svf_model("cpu", residual=True)
    r = model.deformation
    with pytest.raises(ValueError, match="residual"):
        r.set_integration("fine", 8, 1.3)
    assert (r.integration_grid, r.integration_steps, r.velocity_scale) == ("coarse", None, 1.0)
    r.set_integration("fine", None, 1.0)
    assert r.velocity_scale == 1.0 and r.integration_grid == "fine"


def _scaled_reference(model, feats, alpha, grid_kind):
    """Dense fwd [N, X, Y, Z, 3] and inverses [N, X, Y, Z, 3] (mm) of exp(+-alpha (v - vbar)) by
    direct integration: on the coarse grid sampled at the voxel centres, or upsampled to the
    template grid and integrated there."""
    d = model.deformation
    v = feats.velocity
    vb = svf.velocity_mean(v)
    c = (v - vb) * alpha
    x = voxel_center_points(model.grid, device=v.device, dtype=v.dtype)
    n, shape = int(v.shape[0]), model.grid.shape
    out = []
    for sign in (1.0, -1.0):
        if grid_kind == "coarse":
            u = svf.integrate_svf(sign * c, d.coarse_spacing, d.steps)
            f = sample_features([u], (d.factor,), x, model.grid)
        else:
            u = svf.integrate_svf(d._upsample(sign * c), model.grid.spacing, d.steps)
            f = u.permute(0, 2, 3, 4, 1)
        out.append(f.reshape((n,) + shape + (3,)).float())
    return out


@pytest.mark.parametrize("grid_kind", ["coarse", "fine"])
def test_svf_velocity_scale(device, grid_kind):
    """alpha 1 reproduces the default exactly; alpha 1.3 integrates exp(+-1.3 (v - vbar))."""
    model, feats = _svf_group(device, residual=False)
    d = model.deformation
    d.set_integration(grid_kind)
    fwd1, reg1 = _dense_reg(model, feats)
    inv1 = _inverses(model, feats, fwd1, reg1)
    d.set_integration(grid_kind, None, 1.0)
    feats.cache.clear()
    fwd1b, _ = _dense_reg(model, feats)
    assert reg1 is None and torch.equal(fwd1b, fwd1)
    for (a, sa), (b, sb) in zip(_inverses(model, feats, fwd1b, None), inv1):
        assert torch.equal(a, b) and sa == sb
    d.set_integration(grid_kind, None, 1.3)
    fwd, _ = _dense_reg(model, feats)
    ref_fwd, ref_inv = _scaled_reference(model, feats, 1.3, grid_kind)
    err_f = torch.max(torch.abs(fwd - ref_fwd)).item()
    inv = _inverses(model, feats, fwd, None)
    err_i = max(torch.max(torch.abs(e - ref_inv[i])).item() for i, (e, _) in enumerate(inv))
    print("\nalpha 1.3 (%s): max |fwd - ref| %.3g, max |inv - ref| %.3g mm; max |fwd| %.3g vs %.3g at alpha 1"
          % (grid_kind, err_f, err_i, fwd.abs().max().item(), fwd1.abs().max().item()))
    assert err_f <= 1e-6 and err_i <= 1e-6
    assert fwd.abs().max().item() > 1.2 * fwd1.abs().max().item()


def test_svf_velocity_scale_linear_without_integration(device):
    """With steps 0 (psi = id + alpha (v - vbar)) the field scales exactly with alpha."""
    model, feats = _svf_group(device, residual=False, amp_vox=1.0, steps=0, dtype=torch.float64)
    x = _points(500, device).double()
    with torch.no_grad():
        d1 = model.maps(feats, x) - x
        model.deformation.set_integration("coarse", None, 1.3)
        d13 = model.maps(feats, x) - x
    assert d1.abs().max().item() > 0.5
    assert torch.max(torch.abs(d13 - 1.3 * d1)).item() <= 1e-10


def test_svf_velocity_scale_cache(device, monkeypatch):
    model, feats = _svf_group(device, residual=False)
    count = []
    orig = svf.integrate_svf
    monkeypatch.setattr(svf, "integrate_svf", lambda *a, **k: count.append(1) or orig(*a, **k))
    x = _points(300, device)
    d = model.deformation
    with torch.no_grad():
        u1 = d.coarse(feats, x.device)
        d.set_integration("coarse", None, 1.3)
        u13 = d.coarse(feats, x.device)
        assert len(count) == 2 and not torch.equal(u1, u13)
        d.set_integration("fine", None, 1.3)
        d.coarse(feats, x.device)
        assert len(count) == 3
        d.set_integration()
        assert d.coarse(feats, x.device) is u1 and len(count) == 3
    dev = x.device
    assert ("u", dev, False) in feats.cache and ("u", "coarse", 7, 1.3, dev, False) in feats.cache
    assert ("u", "fine", 7, 1.3, dev, False) in feats.cache


def test_svf_fine_zero_velocity_is_identity(device):
    model = _svf_model(device, residual=False).eval()
    model.deformation.set_integration("fine")
    with torch.no_grad():
        feats = model.encode(_images(2, device))
    feats = _with_velocity(feats, torch.zeros_like(feats.velocity))
    fwd, reg = _dense_reg(model, feats)
    assert reg is None and torch.equal(fwd, torch.zeros_like(fwd))
    u = model.deformation.coarse(feats, device)
    assert tuple(u.shape) == (2, 3) + ODD
    inv, st = model.deformation.invert(feats, 1, fwd[1], None, model.grid)
    assert torch.equal(inv, torch.zeros_like(inv)) and st["residual_max_mm"] == 0.0


@pytest.mark.parametrize("residual", [True, False])
def test_svf_fine_steps_zero_equals_coarse(device, residual):
    model, feats = _svf_group(device, residual, amp_vox=1.0, steps=0, dtype=torch.float64)
    fwd_c, reg_c = _dense_reg(model, feats)
    model.deformation.set_integration("fine")
    fwd_f, reg_f = _dense_reg(model, feats)
    assert fwd_c.abs().max().item() > 1.0
    assert torch.max(torch.abs(fwd_f - fwd_c)).item() <= 1e-10
    if residual:
        assert torch.max(torch.abs(reg_f - reg_c)).item() <= 1e-10


@pytest.mark.parametrize("residual", [True, False])
def test_svf_fine_chunked_and_streamed_equal_whole_group(device, residual):
    model = _svf_model(device, residual).eval().double()
    _perturb_svf(model)
    model.deformation.set_integration("fine")
    images = _images(5, device).double()
    x = _points(800, device).double()
    with torch.no_grad():
        whole = model.encode(images)
        streamed = model.encode(images, chunk=1, store_device="cpu")
        ref = model.maps_parts(whole, x)
        whole.cache.clear()
        out = model.maps_parts(whole, x, subject_chunk=2)
    assert tuple(ref.coarse_disp.shape) == (5, 3) + ODD and ref.coarse_spacing == (1.0, 1.0, 1.0)
    assert (ref.maps - x).abs().max().item() > 1e-2
    assert torch.max(torch.abs(out.maps - ref.maps)).item() <= 1e-10
    assert torch.max(torch.abs(out.coarse_disp - ref.coarse_disp)).item() <= 1e-10
    if residual:
        assert torch.max(torch.abs(out.reg_disp - ref.reg_disp)).item() <= 1e-10
    dref = FL.dense_maps(model, whole, point_chunk=4000)
    dout = FL.dense_maps(model, streamed, point_chunk=3000, subject_chunk=2, out_device="cpu")
    assert dout.device.type == "cpu" and dref.abs().max().item() > 1e-2
    assert torch.max(torch.abs(dout - dref.cpu())).item() <= 1e-10


def test_svf_fine_lowers_inverse_error(device):
    """Fine-grid integration (exp(+-up(v)) at 1 mm) vs the trained 2 mm path (exp(+-v) at 2 mm, each
    upsampled): the pair fwd / inv is far more consistent, the forward field nearly unchanged."""
    model, feats = _svf_group(device, residual=False, amp_vox=1.0)
    s = torch.tensor(model.grid.spacing, device=device)
    res = {}
    for grid in ("coarse", "fine"):
        model.deformation.set_integration(grid)
        fwd, reg = _dense_reg(model, feats)
        errs = []
        for i, (inv, _) in enumerate(_inverses(model, feats, fwd, reg)):
            for a, b in ((inv, fwd[i]), (fwd[i], inv)):
                errs.append(torch.linalg.vector_norm(FL.compose_grid(a / s, b / s), dim=-1)[_INNER].flatten())
        e = torch.cat(errs)
        res[grid] = (fwd, e.mean().item(), e.max().item())
    (fc, mc, xc), (ff, mf, xf) = res["coarse"], res["fine"]
    dfwd = torch.max(torch.abs(ff - fc)).item()
    print("\ninverse error (voxels, interior): coarse mean %.4g / max %.4g, fine mean %.4g / max %.4g "
          "(ratio %.3f); max |fwd_fine - fwd_coarse| %.4g of max |fwd| %.4g"
          % (mc, xc, mf, xf, mf / mc, dfwd, fc.abs().max().item()))
    assert fc.abs().max().item() > 1.0
    assert mf <= 0.6 * mc and xf < xc
    assert dfwd <= 0.1 * fc.abs().max().item()


def test_svf_fine_invert_with_residual(device):
    model, feats = _svf_group(device, residual=True)
    model.deformation.set_integration("fine")
    fwd, reg = _dense_reg(model, feats)
    assert fwd.abs().max().item() > 1.0 and 1e-2 < reg.abs().max().item() < 0.5
    s = torch.tensor(model.grid.spacing, device=device)
    for i, (inv, st) in enumerate(_inverses(model, feats, fwd, reg)):
        err = torch.linalg.vector_norm(FL.compose_grid(inv / s, fwd[i] / s), dim=-1)[_INNER].max().item()
        assert err < 0.05, (i, err)
        assert set(st) == _STATS_KEYS and st["converged"] and st["residual_inverse_iters"] >= 1


def test_svf_integration_cache_per_setting(device, monkeypatch):
    model, feats = _svf_group(device, residual=True)
    count = []
    orig = svf.integrate_svf
    monkeypatch.setattr(svf, "integrate_svf", lambda *a, **k: count.append(1) or orig(*a, **k))
    x = _points(300, device)
    with torch.no_grad():
        model.maps(feats, x)
        assert len(count) == 1
        model.deformation.set_integration("fine")
        model.maps(feats, x)
        assert len(count) == 2
        model.maps(feats, x[:100])
        assert len(count) == 2                 # same setting, cached
        model.deformation.set_integration("fine", 8)
        model.maps(feats, x)
        assert len(count) == 3
        model.deformation.set_integration()
        model.maps(feats, x)
        assert len(count) == 3                 # back to the default: its entry is still cached
    dev = x.device
    assert ("u", "fine", 7, dev, False) in feats.cache and ("u", dev, False) in feats.cache


# ------------------------------------------------------------------ svf_coarse factor 1 (1 mm velocity head)
def test_svf_factor_1_config_and_build():
    cfg = _cfg(deformation="svf_coarse", svf_factor=1, svf_residual=False)
    cfg.validate()
    assert ModelConfig.from_dict(json.loads(json.dumps(cfg.to_dict()))) == cfg
    for bad in (3, True, 1.0):
        with pytest.raises(ValueError, match="svf_factor"):
            _cfg(deformation="svf_coarse", svf_factor=bad).validate()
    model = build_model(cfg, fullres_chunk=2)
    d = model.deformation
    assert d.factor == 1 and d.coarse_grid_shape == ODD and d.coarse_spacing == (1.0, 1.0, 1.0)
    assert d.fullres_chunk == 2 and model.encoder.fullres_chunk == 2 and model.encoder.velocity_factor == 1
    keys = list(model.state_dict())
    assert "encoder.full_stem.weight" in keys and not any("fullres" in k for k in keys)
    assert keys == list(build_model(cfg).state_dict())
    assert build_model(cfg).deformation.fullres_chunk == 4
    for bad in (0, -2, 1.5, True):
        with pytest.raises(ValueError, match="fullres_chunk"):
            build_model(cfg, fullres_chunk=bad)
    with pytest.raises(ValueError, match="fullres_chunk"):
        SVFCoarse(None, Grid(ODD), factor=1, residual=False, fullres_chunk=0)
    # Factor 2 (and centered_disp) build no 1 mm stem.
    for kw in (dict(deformation="svf_coarse"), dict(deformation="svf_coarse", svf_residual=False), dict()):
        assert not any(k.startswith("encoder.full_stem.") for k in build_model(_cfg(**kw)).state_dict())


@pytest.mark.parametrize("residual", [True, False])
def test_svf_factor_1_zero_init_identity(device, residual):
    model = build_model(_cfg(deformation="svf_coarse", svf_factor=1, svf_residual=residual),
                        ckpt_encoder=True, fullres_chunk=2).to(device).train()
    images, x = _images(3, device), _points(500, device)
    feats = model.encode(images)            # checkpointed head, chunked integration
    assert tuple(feats.velocity.shape) == (3, 3) + ODD
    parts = model.maps_parts(feats, x)
    assert torch.equal(parts.maps, x.unsqueeze(0).expand(3, -1, -1))
    assert torch.equal(parts.coarse_disp, torch.zeros_like(parts.coarse_disp))
    assert tuple(parts.coarse_disp.shape) == (3, 3) + ODD and parts.coarse_spacing == (1.0, 1.0, 1.0)
    model.eval()
    with torch.no_grad():
        fwd = FL.dense_maps(model, model.encode(images))
    assert torch.equal(fwd, torch.zeros_like(fwd))


def test_svf_factor_1_training_chunked_integration(device, monkeypatch):
    """In training with grad, factor 1 integrates per subject chunk of fullres_chunk inside an
    outer checkpoint; the values equal the whole-group no-grad integration."""
    torch.manual_seed(0)
    model = build_model(_cfg(deformation="svf_coarse", svf_factor=1, svf_residual=False),
                        fullres_chunk=2).to(device).double()
    _perturb_svf(model)
    images = _images(5, device).double()
    model.eval()
    with torch.no_grad():
        ref = model.deformation.coarse(model.encode(images), device)
    calls = []
    real = deformation.compat.checkpoint

    def counting(fn, *args):
        calls.append(getattr(fn, "__name__", ""))
        return real(fn, *args)

    monkeypatch.setattr(deformation.compat, "checkpoint", counting)
    model.train()
    u = model.deformation.coarse(model.encode(images), device)
    assert calls.count("_integrate_ckpt") == 3 and u.requires_grad
    assert ref.abs().max().item() > 1e-2
    assert torch.max(torch.abs(u.detach() - ref)).item() <= 1e-10


@pytest.mark.parametrize("residual", [True, False])
def test_svf_factor_1_fine_equals_coarse(device, residual):
    """At factor 1 the velocity grid is the template grid, so 'fine' integration (upsampling by
    sample_features at the voxel centres) equals 'coarse' up to rounding, forward and inverse.
    float64: in float32 the difference is 1-2 ulp of the mm values (measured <= 1.9e-6 mm fwd,
    2.4e-7 mm inv), so the 1e-6 bound is checked without float32 rounding."""
    model = _svf_model(device, residual, factor=1).eval().double()
    _perturb_svf(model, dec_std=0.2)
    with torch.no_grad():
        feats = _smooth_feats(model, model.encode(_images(3, device).double()), amp_vox=1.0)
    fwd_c, reg_c = _dense_reg(model, feats)
    inv_c = _inverses(model, feats, fwd_c, reg_c)
    model.deformation.set_integration("fine")
    feats.cache.clear()
    fwd_f, reg_f = _dense_reg(model, feats)
    inv_f = _inverses(model, feats, fwd_f, reg_f)
    assert fwd_c.abs().max().item() > 0.5
    d_fwd = torch.max(torch.abs(fwd_f - fwd_c)).item()
    d_inv = max(torch.max(torch.abs(a[0] - b[0])).item() for a, b in zip(inv_f, inv_c))
    print("\nfactor 1 fine vs coarse %s residual=%s: fwd %.2e, inv %.2e mm" % (device.type, residual, d_fwd, d_inv))
    assert d_fwd <= 1e-6 and d_inv <= 1e-6
    if residual:
        assert torch.max(torch.abs(reg_f - reg_c)).item() <= 1e-6
