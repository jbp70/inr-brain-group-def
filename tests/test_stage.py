"""Implicit group stage core (implicit-group-stage design 1.4, 12): lattice integration (AC 2, AC 3, T12),
chain points, StageTrainConfig, ModelConfig rules (T11), centring (AC 1), chunked aligned field (AC 6),
chunk views in the autograd graph (AC 15), model keys / parameter counts, the coarse-only guard and the
zero stage.

Tests with random non-zero stage weights use n_freqs 2 and an output layer scaled so that max |w| is
about 1 mm (design 1.4 "Test setup")."""
import copy
import dataclasses
import math

import numpy as np
import pytest
import torch
from scipy import ndimage

from inrgroup import cascade as C
from inrgroup import compat
from inrgroup import fields as FL
from inrgroup import recenter as RC
from inrgroup import stage as STG
from inrgroup import svf as SVF
from inrgroup.coords import Grid, coarse_shape, mm_to_vox, sample_features_points, vox_to_mm, voxel_center_points
from inrgroup.decoders import FiLMSiren, FourierMLP
from inrgroup.encoder import GroupFeatures
from inrgroup.losses import LossConfig
from inrgroup.model import ModelConfig, build_model
from inrgroup.sampling import PatchSampler
from inrgroup.synthetic import make_phantom_group
from inrgroup.train import Trainer

SHAPE = (24, 28, 24)
GRID = Grid(SHAPE)
MODEL = dict(enc_widths=(8, 16, 16), feature_scales=(2, 4, 8), feature_dim=8, hidden=32, layers=3)
FACTORS = (2, 4, 8)
K_PATCH, MARGIN = 5, 3


# ------------------------------------------------------------------ helpers
def _field(shape, amp, seed, sigma=4.0, dtype=torch.float64):
    """Gaussian-smoothed noise [1, 3, X, Y, Z] mm (spacing 1) with max Euclidean |w| = amp
    (`.agents/tmp/igs_lattice_check.py`, the generator of the design's AC 2 / AC 3 measurements)."""
    rng = np.random.default_rng(seed)
    f = np.stack([ndimage.gaussian_filter(rng.standard_normal(shape), sigma, mode="nearest") for _ in range(3)], 0)
    f *= amp / np.sqrt((f ** 2).sum(0)).max()
    return torch.tensor(f, dtype=dtype)[None]


def _starts(shape, k, margin):
    """Inner-block corners: enlarged lattices at the low border, the centre, the high border and mixed."""
    out = [tuple(margin for _ in shape), tuple((n - k) // 2 for n in shape), tuple(n - k - margin for n in shape),
           (margin, (shape[1] - k) // 2, shape[2] - k - margin)]
    return out


def _blocks(w, k, margin, starts):
    """Enlarged blocks [B, 3, k', k', k'] of w [1, 3, X, Y, Z] around the inner blocks at ``starts``."""
    return torch.cat([w[:, :, p[0] - margin:p[0] + k + margin, p[1] - margin:p[1] + k + margin,
                        p[2] - margin:p[2] + k + margin] for p in starts], dim=0)


def _lattice_vs_grid(w, k, margin, steps=7):
    starts = _starts(tuple(w.shape[2:]), k, margin)
    full = SVF.integrate_svf(w, 1.0, steps)
    s, _ = STG.lattice_exp(_blocks(w, k, margin, starts), 1.0, steps)
    worst = 0.0
    for b, p in enumerate(starts):
        inner = s[b, :, margin:margin + k, margin:margin + k, margin:margin + k]
        ref = full[0, :, p[0]:p[0] + k, p[1]:p[1] + k, p[2]:p[2] + k]
        worst = max(worst, float((inner - ref).abs().max()))
    return worst


def _cfg(context="aligned", shape=SHAPE, **kw):
    base = dict(grid_shape=shape, deformation="svf_coarse", svf_residual=False, svf_factor=2, svf_steps=7,
                implicit_stage=True, stage_context=context, n_freqs=2, **MODEL)
    base.update(kw)
    return ModelConfig(**base)


def _stage_model(context="aligned", seed=0, vel_std=0.2, out_std=0.05, **kw):
    """A tiny stage model with a random velocity head and (out_std > 0) a random stage output layer."""
    compat.seed_all(seed)
    model = build_model(_cfg(context, **kw))
    g = torch.Generator().manual_seed(seed + 1)
    with torch.no_grad():
        w = model.encoder.vel_head.conv.weight
        w.copy_(torch.randn(w.shape, generator=g) * vel_std)
        if out_std:
            o = model.stage.decoder.out
            o.weight.copy_(torch.randn(o.weight.shape, generator=g) * out_std)
            o.bias.copy_(torch.randn(o.bias.shape, generator=g) * out_std)
    return model


def _group(n, device, dtype=torch.float32):
    _, _, images, _, _ = make_phantom_group(n, SHAPE, seed=0, max_disp_vox=2.0, n_classes=4)
    return torch.from_numpy(images)[:, None].to(device=device, dtype=dtype)


def _scale_out(model, feats, device, target=1.0):
    """Scale the stage output layer so that max |w| over the dense grid is ``target`` mm (w is linear in
    the output layer, centring included)."""
    coarse = FL.dense_maps(model, feats, device=device)
    sf = model.stage.dense_fields(feats, coarse, device)
    wmax = max(float(torch.linalg.vector_norm(sf.velocity(i), dim=-1).max()) for i in range(sf.n))
    with torch.no_grad():
        model.stage.decoder.out.weight.mul_(target / wmax)
        model.stage.decoder.out.bias.mul_(target / wmax)


def _sampler(n_patches=4, k=K_PATCH, margin=MARGIN, seed=0):
    return PatchSampler(GRID, n_patches, k, 1.0, seed=seed, align="voxel", margin=margin)


def _consumers(root, target):
    """Type names of the nodes reachable from ``root`` whose next functions include ``target``. Every
    visited node is kept alive in ``visited`` so that no id() is reused during the walk (review 14)."""
    seen, visited, out, stack = set(), [], [], [root]
    while stack:
        node = stack.pop()
        if node is None or id(node) in seen:
            continue
        seen.add(id(node))
        visited.append(node)
        nxt = [f for f, _ in node.next_functions]
        if any(f is target for f in nxt):
            out.append(type(node).__name__)
        stack.extend(f for f in nxt if f is not None)
    return sorted(out)


# ------------------------------------------------------------------ AC 2: lattice vs grid integration
@pytest.mark.parametrize("dtype,tol", [(torch.float64, 1e-13), (torch.float32, 2e-6)])
def test_lattice_exp_margin7_equals_grid(device, dtype, tol):
    w = _field((32, 40, 36), 1.5, seed=1).to(device=device, dtype=dtype)
    err = _lattice_vs_grid(w, 11, 7)
    print("\nAC 2 (a) margin 7 %s %s: %.2e mm" % (device.type, dtype, err))
    assert err <= tol


@pytest.mark.parametrize("shape", [(25, 29, 23), (32, 40, 36)])
@pytest.mark.parametrize("dtype,tol", [(torch.float64, 1e-6), (torch.float32, 2e-6)])
def test_lattice_exp_margin3_equals_grid(device, shape, dtype, tol):
    w = _field(shape, 2.0, seed=1).to(device=device, dtype=dtype)
    err = _lattice_vs_grid(w, 11, 3)
    print("\nAC 2 (b) margin 3 %s %s %s: %.2e mm" % (shape, device.type, dtype, err))
    assert err <= tol


@pytest.mark.parametrize("shape", [(25, 29, 23), (32, 40, 36)])
def test_lattice_exp_margin0_differs(device, shape):
    w = _field(shape, 2.0, seed=1).to(device)
    err = _lattice_vs_grid(w, 11, 0)
    print("\nAC 2 (c) margin 0 %s %s: %.2e mm" % (shape, device.type, err))
    assert err > 1e-3


# ------------------------------------------------------------------ AC 3: inverse accuracy
def test_inverse_accuracy_grid_and_lattice(device):
    shape = (32, 40, 36)
    w = _field(shape, 2.0, seed=2, dtype=torch.float32).to(device)
    e, s = RC.exp_pair(w[0].permute(1, 2, 3, 0), Grid(shape), 7)
    mask = torch.zeros(shape, dtype=torch.bool, device=device)
    mask[4:-4, 4:-4, 4:-4] = True
    st = RC.pair_residual_stats(s, e, Grid(shape), mask=mask)
    print("\nAC 3 grid %s: mean %.2e max %.2e mm" % (device.type, st["residual_mean_mm"], st["residual_max_mm"]))
    assert st["residual_mean_mm"] <= 2e-3 and st["residual_max_mm"] <= 1e-2
    k, m = 11, 3
    blocks = _blocks(w, k, m, _starts(shape, k, m))
    s_l, _ = STG.lattice_exp(blocks, 1.0, 7)
    e_l, _ = STG.lattice_exp(-blocks, 1.0, 7)
    res = []
    for b in range(blocks.shape[0]):
        sb, eb = s_l[b].permute(1, 2, 3, 0), e_l[b].permute(1, 2, 3, 0)
        p = FL._identity_vox(tuple(sb.shape[:3]), sb)
        r = torch.linalg.vector_norm(eb + FL._sample_border(sb, p + eb), dim=-1)
        res.append(r[m:m + k, m:m + k, m:m + k].reshape(-1))
    res = torch.cat(res)
    print("AC 3 lattice %s: mean %.2e max %.2e mm" % (device.type, float(res.mean()), float(res.max())))
    assert float(res.mean()) <= 2e-3 and float(res.max()) <= 1e-2


# ------------------------------------------------------------------ T12: reach
@pytest.mark.parametrize("h", [1.0, 2.0])
def test_lattice_exp_reach_constant_field(device, h):
    steps = 7
    c = torch.tensor([[0.5, -4.0, 1.0], [0.3, 0.2, -1.0]], dtype=torch.float64, device=device)
    w = c[:, :, None, None, None].expand(2, 3, 9, 9, 9).contiguous()
    s, reach = STG.lattice_exp(w, h, steps)
    expect = c.abs().amax(1) * (1.0 - 2.0 ** -steps)
    assert not reach.requires_grad and reach.shape == (2,)
    assert torch.allclose(reach, expect, rtol=0, atol=1e-12)
    assert torch.allclose(s, w, rtol=0, atol=1e-12)                    # exp of a constant field is the shift
    over = float((reach > MARGIN * 1.0).double().mean())               # E 3 at h 1 mm: 3.97 > 3, 0.99 < 3
    assert over == 0.5


def test_lattice_exp_checkpoint_matches(device):
    w0 = _field((11, 11, 11), 2.0, seed=4, sigma=2.0).repeat(2, 1, 1, 1, 1).to(device)
    w0[1] *= -0.5
    r = torch.randn(w0.shape, generator=torch.Generator().manual_seed(0), dtype=torch.float64).to(device)
    out = []
    for ckpt in (False, True):
        w = w0.clone().requires_grad_(True)
        s, reach = STG.lattice_exp(w, 1.0, 7, checkpoint=ckpt)
        (s * r).sum().backward()
        out.append((s.detach(), reach, w.grad))
    assert torch.equal(out[0][0], out[1][0]) and torch.equal(out[0][1], out[1][1])
    assert torch.allclose(out[0][2], out[1][2], rtol=0, atol=1e-12)
    assert float(out[0][2].abs().max()) > 0


def test_lattice_exp_rejections():
    w = torch.zeros(1, 3, 5, 5, 5)
    with pytest.raises(ValueError):
        STG.lattice_exp(w, 1.0, 0)
    with pytest.raises(ValueError):
        STG.lattice_exp(torch.zeros(1, 2, 5, 5, 5), 1.0, 7)
    with pytest.raises(ValueError):
        STG.lattice_exp(w, 0.0, 7)


# ------------------------------------------------------------------ chain points, compose_forward
@pytest.mark.parametrize("k", [1, 2, 3])
def test_chain_points_from_equals_cascade_chain_points(device, k):
    g = torch.Generator().manual_seed(k)
    cs = coarse_shape(SHAPE, 2)
    us = [(torch.randn((3, 3) + cs, generator=g) * 1.5).to(device) for _ in range(k)]
    half = torch.tensor(GRID.half_extent_mm())
    x = ((torch.rand(500, 3, generator=g) * 2 - 1) * 1.05 * half).to(device)
    ref = C.chain_points(us, 2, x, GRID)
    got = STG.chain_points_from(us, 2, x[None].expand(3, -1, -1), GRID)
    assert torch.equal(got, ref)


def test_compose_forward_association(device):
    g = torch.Generator().manual_seed(0)
    s, d1, d2 = [(torch.randn(SHAPE + (3,), generator=g) * 0.5).to(device) for _ in range(3)]
    assert torch.equal(STG.compose_forward(s, [d1], GRID), RC.compose_mm(s, d1, GRID))
    assert torch.equal(STG.compose_forward(s, [d1, d2], GRID),
                       RC.compose_mm(RC.compose_mm(s, d2, GRID), d1, GRID))


# ------------------------------------------------------------------ StageTrainConfig, unsupported_message
def test_stage_train_config_round_trip_and_rejections():
    cfg = STG.StageTrainConfig()
    assert cfg.to_dict() == {"train": "stage", "margin": 3, "chunk": 1}
    assert STG.StageTrainConfig.from_dict(cfg.to_dict()) == cfg
    other = STG.StageTrainConfig(train="all", margin=8, chunk=4)
    assert STG.StageTrainConfig.from_dict(other.to_dict()) == other
    bad = [{"extra": 1}, {"train": "coarse"}, {"margin": 0}, {"margin": 9}, {"margin": True}, {"margin": 3.0},
           {"chunk": 0}, {"chunk": True}, {"chunk": 1.5}]
    for d in bad:
        with pytest.raises(ValueError):
            STG.StageTrainConfig.from_dict(dict(cfg.to_dict(), **d))
    assert STG.TRAINABLE_PREFIXES == ("encoder.heads.", "stage.") and STG.MAX_MARGIN == 8
    assert STG.STAGE_CONTEXTS == ("aligned", "same_voxel", "none") and STG.STAGE_TRAIN_MODES == ("stage", "all")


def test_unsupported_message():
    assert STG.unsupported_message(ModelConfig(), "tool") is None
    assert STG.unsupported_message(object(), "tool") is None
    msg = STG.unsupported_message(_cfg(), "--stream-export")
    assert msg == "--stream-export does not support implicit-stage models yet (ModelConfig implicit_stage true)"


# ------------------------------------------------------------------ T11: ModelConfig rules
def test_model_config_stage_rules():
    cfg = _cfg()
    cfg.validate()
    d = cfg.to_dict()
    assert d["implicit_stage"] is True and d["stage_context"] == "aligned" and d["stage_steps"] == 7
    assert ModelConfig.from_dict(d) == cfg
    assert cfg.stage_cond_dim == 48 and _cfg("same_voxel").stage_cond_dim == 48 and _cfg("none").stage_cond_dim == 24
    bad = [dict(implicit_stage=1), dict(deformation="centered_disp"), dict(svf_residual=True), dict(svf_steps=0),
           dict(svf_factor=1), dict(stage_context="mean"), dict(stage_steps=0), dict(stage_steps=13),
           dict(stage_steps=True), dict(stage_steps=7.0), dict(spacing=(1.0, 1.0, 2.0))]
    for kw in bad:
        with pytest.raises(ValueError):
            _cfg(**kw).validate()
    _cfg(spacing=2.0).validate()                              # isotropic, not 1 mm: allowed
    # Old configs (no stage keys) load with the defaults; the stage settings are not validated
    # while implicit_stage is false.
    old = ModelConfig(deformation="svf_coarse", svf_residual=False).to_dict()
    for k in ("implicit_stage", "stage_context", "stage_steps"):
        del old[k]
    loaded = ModelConfig.from_dict(old)
    assert (loaded.implicit_stage, loaded.stage_context, loaded.stage_steps) == (False, "aligned", 7)
    ModelConfig(stage_context="bogus", stage_steps=99).validate()
    with pytest.raises(ValueError):
        ModelConfig(implicit_stage=None).validate()


# ------------------------------------------------------------------ model keys, parameters, guard
def test_stage_model_keys_and_parameter_counts():
    base = ModelConfig(deformation="svf_coarse", svf_residual=False, enc_widths=(20, 40, 80, 120, 160))
    m0 = build_model(base)
    k0 = m0.state_dict()
    assert m0.stage is None and m0.coarse_frozen is False
    assert not any(k.startswith(("encoder.heads.", "stage.")) for k in k0)
    for context, dec_params in (("aligned", 109187), ("same_voxel", 109187), ("none", 84611)):
        m = build_model(dataclasses.replace(base, implicit_stage=True, stage_context=context))
        sd = m.state_dict()
        new = [k for k in sd if k not in k0]
        assert all(k in sd and sd[k].shape == v.shape for k, v in k0.items())
        assert new and all(k.startswith(("encoder.heads.", "stage.decoder.")) for k in new)
        heads = sum(p.numel() for n, p in m.named_parameters() if n.startswith("encoder.heads."))
        dec = sum(p.numel() for n, p in m.named_parameters() if n.startswith("stage."))
        assert heads == 4856 and dec == dec_params, (context, heads, dec)
        assert m.n_parameters() == m0.n_parameters() + heads + dec
        assert torch.equal(m.stage.decoder.out.weight, torch.zeros_like(m.stage.decoder.out.weight))


def test_coarse_only_guard_and_freeze(device):
    model = _stage_model().to(device)
    images = _group(2, device)
    x = torch.zeros(10, 3, device=device)
    with torch.no_grad():
        feats = model.encode(images)
    for call in (lambda: model.maps(feats, x), lambda: model.maps_parts(feats, x), lambda: model(images, x)):
        with pytest.raises(ValueError, match="GroupRegNet.(maps|maps_parts|forward) does not support implicit-stage"):
            call()
    with pytest.raises(ValueError):
        build_model(_cfg(implicit_stage=False)).freeze_coarse()
    model.encoder.ckpt = True
    model.freeze_coarse()
    assert model.coarse_frozen
    for name, p in model.named_parameters():
        assert p.requires_grad == name.startswith(STG.TRAINABLE_PREFIXES), name
    model.train()
    feats = model.encode(images)
    assert not feats.velocity.requires_grad and all(g.requires_grad for g in feats.grids)
    sum(g.square().sum() for g in feats.grids).backward()
    for name, p in model.named_parameters():
        assert (p.grad is not None) == name.startswith("encoder.heads."), name


# ------------------------------------------------------------------ AC 1: exact centring
@pytest.mark.parametrize("n", [2, 3, 8])
@pytest.mark.parametrize("double", [False, True], ids=["float32", "float64"])
def test_exact_centering_lattice_and_dense(device, n, double):
    dtype = torch.float64 if double else torch.float32
    model = _stage_model().to(device).eval()
    images = _group(n, device)
    if double:
        model, images = model.double(), images.double()
    with torch.no_grad():
        feats = model.encode(images)
        us = [model.deformation.coarse(feats, device)]
        _, _, x_enl, _ = _sampler().sample_stage(0, device=device)
        w_t, w = model.stage.lattice_velocity(feats, us, 2, x_enl, 2)
        coarse = FL.dense_maps(model, feats, device=device)
        sf = model.stage.dense_fields(feats, coarse, device)
        vd = torch.stack([sf.velocity(i) for i in range(n)])
    assert w.dtype == dtype and vd.dtype == dtype
    for wt, wc in ((w_t, w), (sf.w_tilde, vd)):
        wmax = float(wt.abs().max())
        err = float(wc.sum(0).abs().max())
        assert float(wc.abs().max()) > 1e-3
        if double:
            assert err <= 1e-12 * max(1.0, wmax), err
        else:
            assert err <= 1e-6 * wmax + 1e-7, err


# ------------------------------------------------------------------ AC 6: chunked aligned field
@pytest.mark.parametrize("double", [False, True], ids=["float32", "float64"])
def test_chunked_aligned_field(device, double):
    n = 5
    model = _stage_model().to(device).eval()
    images = _group(n, device)
    if double:
        model, images = model.double(), images.double()
    rel = 1e-12 if double else 1e-6
    with torch.no_grad():
        feats = model.encode(images)
        u = model.deformation.coarse(feats, device)
        _, _, x_enl, _ = _sampler().sample_stage(0, device=device)
        a = STG.chain_points_from([u], 2, x_enl[None].expand(n, -1, -1), GRID)
        ref = sample_features_points(feats.grids, FACTORS, a, GRID).mean(0)
    grids = [g.detach().clone().requires_grad_(True) for g in feats.grids]
    for chunk in (1, 2, 3, n):
        with torch.enable_grad():
            m = STG.train_aligned_field([torch.split(g, chunk, dim=0) for g in grids], torch.split(a, chunk, dim=0),
                                        FACTORS, GRID, n)
        assert m.requires_grad and m.shape == ref.shape
        assert float((m.detach() - ref).abs().max()) <= rel * float(ref.abs().max()), chunk
    with torch.no_grad():
        coarse = FL.dense_maps(model, feats, device=device)
        x = voxel_center_points(GRID, device=device, dtype=torch.float32).to(feats.grids[0].dtype)
        pos = x[None] + coarse.reshape(n, -1, 3).to(x.dtype)
        dref = sample_features_points(feats.grids, FACTORS, pos, GRID).mean(0)
        for sc in (1, 3, n):
            md = STG.dense_aligned_field(feats, coarse, GRID, device, subject_chunk=sc, point_chunk=5000)
            assert md.shape == dref.shape and md.device.type == device.type
            assert float((md - dref).abs().max()) <= rel * float(dref.abs().max()), sc


def test_decoders_accept_zero_width_context():
    g = torch.Generator().manual_seed(0)
    x_n = torch.rand(50, 3, generator=g) * 2 - 1
    f = torch.randn(3, 50, 24, generator=g)
    m = torch.zeros(50, 0)
    for dec in (FourierMLP(24, hidden=16, layers=2, n_freqs=2), FiLMSiren(24, hidden=16, layers=2)):
        with torch.no_grad():
            dec.out.weight.copy_(torch.randn(dec.out.weight.shape, generator=g) * 0.1)
            out = dec(x_n, f, m)
            ref = dec._mlp(x_n[None].expand(3, -1, -1).reshape(-1, 3), f.reshape(-1, 24)).reshape(3, 50, 3)
        assert out.shape == (3, 50, 3) and torch.equal(out, ref) and float(out.abs().max()) > 0


# ------------------------------------------------------------------ AC 15: chunk views in the graph
@pytest.mark.parametrize("context", STG.STAGE_CONTEXTS)
@pytest.mark.parametrize("chunk", [1, 2])
def test_chunk_views_graph(device, context, chunk):
    n = 4
    model = _stage_model(context).to(device).train()
    g = torch.Generator().manual_seed(3)
    leaves = [torch.randn((n, 8) + coarse_shape(SHAPE, f), generator=g).to(device).requires_grad_(True)
              for f in FACTORS]
    grids = [lf * 1.0 for lf in leaves]                         # non-leaf feature grids
    feats = GroupFeatures(grids, [gr.mean(0, keepdim=True) for gr in grids], FACTORS)
    us = [(torch.randn((n, 3) + coarse_shape(SHAPE, 2), generator=g) * 0.5).to(device)]
    x, ps, x_enl, es = _sampler(n_patches=2).sample_stage(0, device=device)
    s, _ = model.stage.train_maps(feats, us, 2, x, x_enl, ps, es, chunk)
    allowed = {"SplitBackward0"} | ({"MeanBackward1"} if context == "same_voxel" else set())
    for gr in grids:
        names = _consumers(s.grad_fn, gr.grad_fn)
        assert names.count("SplitBackward0") == 1, names
        assert "SliceBackward0" not in names and "SelectBackward0" not in names, names
        assert set(names) <= allowed, names
    # Negative control: basic slices show up as one SliceBackward0 per chunk.
    a = STG.chain_points_from(us, 2, x_enl[None].expand(n, -1, -1), GRID).detach()
    sliced = [tuple(gr[i:i + chunk] for i in range(0, n, chunk)) for gr in grids]
    m = STG.train_aligned_field(sliced, torch.split(a, chunk, dim=0), FACTORS, GRID, n)
    names = _consumers(m.grad_fn, grids[0].grad_fn)
    assert names.count("SliceBackward0") == n // chunk, names


# ------------------------------------------------------------------ train_maps: values, stats, zero stage
def test_train_maps_inner_points_and_stats(device):
    n = 3
    model = _stage_model().to(device).eval()
    images = _group(n, device)
    with torch.no_grad():
        feats = model.encode(images)
        _scale_out(model, feats, device, target=1.0)
        us = [model.deformation.coarse(feats, device)]
        sampler = _sampler()
        x, ps, x_enl, es = sampler.sample_stage(0, device=device)
        s, stats = model.stage.train_maps(feats, us, 2, x, x_enl, ps, es, 2)
        _, w = model.stage.lattice_velocity(feats, us, 2, x_enl, 2)
    p, k, k2 = ps[0], ps[1], es[1]
    assert s.shape == (n, p * k ** 3, 3)
    wl = w.reshape(n, p, k2, k2, k2, 3)
    g = torch.Generator().manual_seed(0)
    for _ in range(5):          # inner node (i, j, l) of lattice q = the integration of that lattice alone
        sub, q = int(torch.randint(n, (1,), generator=g)), int(torch.randint(p, (1,), generator=g))
        i, j, l = (int(v) for v in torch.randint(k, (3,), generator=g))
        ref = SVF.integrate_svf(wl[sub, q].permute(3, 0, 1, 2)[None], 1.0, 7)[0]
        got = s[sub, q * k ** 3 + (i * k + j) * k + l]
        assert torch.allclose(got, ref[:, MARGIN + i, MARGIN + j, MARGIN + l], rtol=0, atol=1e-6)
    _, reach = STG.lattice_exp(wl.reshape(n * p, k2, k2, k2, 3).permute(0, 4, 1, 2, 3), 1.0, 7)
    assert set(stats) == {"stage_disp_mm", "stage_w_max_mm", "stage_reach_mm", "stage_reach_over_frac",
                          "stage_nonfinite"}
    assert stats["stage_reach_mm"] == pytest.approx(float(reach.max()), rel=1e-6)
    assert stats["stage_reach_over_frac"] == float((reach > MARGIN).double().mean())
    assert stats["stage_w_max_mm"] == pytest.approx(float(torch.linalg.vector_norm(w, dim=-1).max()), rel=1e-6)
    assert stats["stage_disp_mm"] == pytest.approx(float(torch.linalg.vector_norm(s, dim=-1).mean()), rel=1e-6)
    assert 0.05 < stats["stage_w_max_mm"] <= 1.0 + 1e-4 and stats["stage_nonfinite"] == 0.0
    with pytest.raises(ValueError):
        model.stage.train_maps(feats, us, 2, x, x_enl, ps, (p, k2 + 1, k2 + 1, k2 + 1), 2)
    with pytest.raises(ValueError):
        model.stage.lattice_velocity(feats, us, 2, x_enl, 0)


def test_zero_stage_gives_zero_displacement(device):
    n = 3
    model = _stage_model(out_std=0.0).to(device).train()
    images = _group(n, device)
    feats = model.encode(images)
    us = [model.deformation.coarse(feats, device)]
    x, ps, x_enl, es = _sampler().sample_stage(0, device=device)
    s, stats = model.stage.train_maps(feats, us, 2, x, x_enl, ps, es, 1)
    assert torch.equal(s, torch.zeros_like(s)) and stats["stage_disp_mm"] == 0.0
    s.sum().backward()                                     # the graph reaches the stage decoder
    assert model.stage.decoder.out.weight.grad is not None
    with torch.no_grad():
        coarse = FL.dense_maps(model.eval(), feats, device=device)
        sf = model.stage.dense_fields(feats, coarse, device, subject_chunk=2, point_chunk=4000)
    assert sf.rows == n * GRID.shape[0] * GRID.shape[1] * GRID.shape[2] and sf.nonfinite == 0
    assert set(sf.timing) == {"aligned_field_s", "decode_s"}
    for i in range(n):
        si, ei = sf.pair(i)
        assert si.shape == SHAPE + (3,) and si.dtype == torch.float32
        assert torch.equal(si, torch.zeros_like(si)) and torch.equal(ei, torch.zeros_like(ei))


@pytest.mark.parametrize("context", STG.STAGE_CONTEXTS)
def test_dense_fields_chunking_and_out_device(device, context):
    """Subject / point chunks and the host store give the same dense velocities (float rounding)."""
    n = 4
    model = _stage_model(context).to(device).eval()
    images = _group(n, device)
    with torch.no_grad():
        feats = model.encode(images)
        coarse = FL.dense_maps(model, feats, device=device)
        ref = model.stage.dense_fields(feats, coarse, device)
        other = model.stage.dense_fields(feats.to(device="cpu"), coarse.cpu(), device, subject_chunk=3,
                                         point_chunk=3000, out_device="cpu")
    assert other.w_tilde.device.type == "cpu" and other.w_sum.device.type == device.type
    assert float(ref.w_tilde.abs().max()) > 1e-3
    for i in range(n):
        assert float((ref.velocity(i) - other.velocity(i)).abs().max()) <= 1e-6


# ================================================================== training (FEAT-002: AC 4, 5, 7, 8)
N_CLASSES = 5
LOSS_ST = LossConfig(ncc_window=5, lambda_smooth=1.0, lambda_fold=10.0, lambda_smooth_coarse=1.0)


def _labelled_group(n, dtype=torch.float32):
    """Phantom group (CPU): images [n, 1, X, Y, Z] and labels [n, X, Y, Z] uint8."""
    _, _, images, labels, _ = make_phantom_group(n, SHAPE, seed=0, max_disp_vox=2.0, n_classes=N_CLASSES - 1)
    return torch.from_numpy(images)[:, None].to(dtype), torch.from_numpy(labels)


def _stage_trainer(model, device, mode, passes=1, chunk=1, fullres_chunk=4, lr=1e-3, margin=MARGIN, loss=LOSS_ST,
                   recursive_grad="full"):
    """Trainer of a stage model (mode "stage" freezes the coarse part first), voxel-aligned sampler with the
    margin, no flips, single pass or a recursive cascade of ``passes``."""
    if mode == "stage":
        model.freeze_coarse()
    sampler = PatchSampler(model.grid, 2, K_PATCH, 1.0, None, 0.0, seed=0, align="voxel", margin=margin)
    rt = None
    if passes > 1:
        rt = C.CascadeRuntime("recursive", model, passes=passes, recursive_grad=recursive_grad,
                              fullres_chunk=fullres_chunk, lambda_smooth_coarse=loss.lambda_smooth_coarse)
    cmask = torch.ones((1, 1) + tuple(model.deformation.coarse_grid_shape), dtype=torch.bool, device=device)
    return Trainer(model, loss, sampler, device, lr=lr, warmup=0, steps=1000, clip=0.0, amp=False, seed=0,
                   flip_prob=0.0, n_classes=N_CLASSES, coarse_mask=cmask, cascade=rt,
                   stage_cfg=STG.StageTrainConfig(train=mode, margin=margin, chunk=chunk))


def _scaled_stage_model(context, device, n=3, vel_std=0.3, target=1.0, **kw):
    """A stage model with random weights whose stage output layer gives max dense |w| ~ ``target`` mm."""
    model = _stage_model(context, vel_std=vel_std, **kw).to(device).eval()
    images, _ = _labelled_group(n)
    with torch.no_grad():
        _scale_out(model, model.encode(images.to(device)), device, target)
    return model


def _trainable_grads(model):
    return {k: p.grad.detach().clone() for k, p in model.named_parameters() if p.grad is not None}


def _amax(t):
    return float(t.detach().abs().max())


# ------------------------------------------------------------------ AC 4: training maps vs dense fields
@pytest.mark.parametrize("context", STG.STAGE_CONTEXTS)
@pytest.mark.parametrize("passes", [1, 2], ids=["single", "v2"])
def test_training_maps_equal_dense_fields(device, context, passes):
    """T4: Trainer._stage_maps at the inner points of sample_stage(0) == the dense validation fields
    (validate.stage_dense_fields) at the same voxel centres, float32, coarse integration, margin 3."""
    from inrgroup import validate as V
    n = 3
    model = _scaled_stage_model(context, device, n)
    images, _ = _labelled_group(n)
    images = images.to(device)
    tr = _stage_trainer(model, device, "stage", passes=passes)
    model.eval()
    with torch.no_grad():
        x, ps, phi, parts, extra, stats = tr._stage_maps(images, 0, (False, False, False))
        sd = V.stage_dense_fields(model, images, model.grid, device, cascade=tr.cascade)
    idx = torch.round(mm_to_vox(x.double(), model.grid)).long()
    assert float((vox_to_mm(idx.double(), model.grid) - x.double()).abs().max()) < 1e-6     # voxel centres
    dense = x[None] + sd.fwd[:, idx[:, 0], idx[:, 1], idx[:, 2]]
    err = _amax(phi - dense)
    print("\nT4 %s %s %s: training vs dense %.2e mm (stage disp %.3f mm, max |w| %.3f mm)" % (
        device.type, context, "V2" if passes == 2 else "single", err, stats["stage_disp_mm"], stats["stage_w_max_mm"]))
    assert stats["stage_disp_mm"] > 0.05 and stats["stage_nonfinite"] == 0
    assert extra == {} and parts.reg_disp.shape == phi.shape and parts.coarse_disp is not None
    assert err <= 1e-5
    assert (set(stats) >= {"pass1_disp_mm", "pass2_disp_mm", "prewarp_nonfinite"}) == (passes == 2)


# ------------------------------------------------------------------ AC 5: gradients (float64)
@pytest.mark.parametrize("context", STG.STAGE_CONTEXTS)
@pytest.mark.parametrize("mode", STG.STAGE_TRAIN_MODES)
@pytest.mark.parametrize("passes", [1, 2], ids=["single", "v2"])
def test_stage_gradients_equal_float64_reference(device, context, mode, passes, monkeypatch):
    """T5: Trainer.train_step with stage chunk 1, encoder checkpointing, per-squaring lattice checkpoints and
    (V2) per-subject pre-warp checkpoints == the naive float64 reference (compat.checkpoint = identity,
    stage chunk N, whole-group pre-warp) for every trainable parameter."""
    n = 3
    images, labels = _labelled_group(n, torch.float64)
    src = _scaled_stage_model(context, "cpu", n)
    plain_m = copy.deepcopy(src).to(device=device, dtype=torch.float64)
    ck_m = copy.deepcopy(src).to(device=device, dtype=torch.float64)
    ck_m.encoder.ckpt = True
    plain = _stage_trainer(plain_m, device, mode, passes, chunk=n, fullres_chunk=n)
    ck = _stage_trainer(ck_m, device, mode, passes, chunk=1, fullres_chunk=1)
    real = compat.checkpoint
    monkeypatch.setattr(compat, "checkpoint", lambda fn, *args: fn(*args))
    out_ref = plain.train_step(images, labels, 0)
    ref = _trainable_grads(plain_m)
    calls = []

    def counting(fn, *args):
        calls.append(getattr(fn, "__name__", repr(fn)))
        return real(fn, *args)

    monkeypatch.setattr(compat, "checkpoint", counting)
    out = ck.train_step(images, labels, 0)
    got = _trainable_grads(ck_m)
    assert out["nonfinite"] == 0 and out_ref["nonfinite"] == 0 and out["stage_nonfinite"] == 0
    # 7 lattice squarings; in mode all also the coarse integration of every tracked pass (7 each)
    squares = 7 + (7 * passes if mode == "all" else 0)
    assert calls.count("_decode_args") == n and calls.count("_square") == squares, calls
    assert calls.count("chunk_sum") == (n if context == "aligned" else 0), calls
    assert abs(out["total"] - out_ref["total"]) <= 1e-11 * max(1.0, abs(out_ref["total"]))
    trainable = {k for k, p in ck_m.named_parameters() if p.requires_grad}
    assert set(got) == set(ref) == trainable
    if mode == "stage":
        assert all(k.startswith(STG.TRAINABLE_PREFIXES) for k in trainable)
        assert any(k.startswith("encoder.heads.") for k in trainable)
    else:
        assert _amax(ref["encoder.vel_head.conv.weight"]) > 0 and _amax(ref["encoder.stem.weight"]) > 0
    scale = max(_amax(g) for g in ref.values())
    assert scale > 0 and _amax(ref["encoder.heads.0.conv.weight"]) > 1e-6 * scale
    assert _amax(ref["stage.decoder.hidden.0.weight"]) > 1e-6 * scale
    worst_rel = max(_amax(got[k] - ref[k]) / _amax(ref[k]) for k in ref if _amax(ref[k]) > 1e-8 * scale)
    print("\nT5 %s %s %s %s: total %.6g, max rel diff per param %.2e" % (
        device.type, context, mode, "V2" if passes == 2 else "single", out_ref["total"], worst_rel))
    for k in ref:
        assert _amax(got[k] - ref[k]) <= 1e-10 * _amax(ref[k]) + 1e-12, k


@pytest.mark.parametrize("mode,passes", [("stage", 1), ("all", 2)], ids=["single_stage", "v2_all"])
def test_stage_gradients_finite_differences(device, mode, passes):
    """T5: central finite differences on 3 scalar parameters (stage output layer, first stage hidden layer,
    first feature head), float64, aligned context."""
    n = 3
    images, labels = _labelled_group(n, torch.float64)
    model = _scaled_stage_model("aligned", "cpu", n).to(device=device, dtype=torch.float64)
    model.encoder.ckpt = True
    tr = _stage_trainer(model, device, mode, passes, chunk=1, fullres_chunk=1, lr=0.0)
    out = tr.train_step(images, labels, 0)
    grads = _trainable_grads(model)
    params = dict(model.named_parameters())
    h = 1e-6
    for name in ("stage.decoder.out.weight", "stage.decoder.hidden.0.weight", "encoder.heads.0.conv.weight"):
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
        print("\nT5 FD %s %s %s[%d]: analytic %.10g, central FD %.10g, rel %.2e" % (
            device.type, mode, name, idx, float(g[idx]), fd, rel))
        assert abs(float(g[idx])) > 1e-6 * max(_amax(v) for v in grads.values())
        assert rel <= 1e-5, (name, rel)
    again = tr.train_step(images, labels, 0)["total"]                       # lr 0: parameters unchanged
    assert abs(again - out["total"]) <= 1e-12 * abs(out["total"])


# ------------------------------------------------------------------ AC 7: frozen coarse model
@pytest.mark.parametrize("passes", [1, 2], ids=["single", "v2"])
def test_frozen_coarse_three_steps(device, passes):
    """T7: 3 steps at lr 1e-2 in mode stage leave every coarse parameter bitwise unchanged (grad None, not in
    the optimizer); the feature heads and the stage decoder change; the frozen trunk builds no graph."""
    n = 3
    images, labels = _labelled_group(n)
    model = _scaled_stage_model("aligned", device, n)
    init = {k: v.detach().clone() for k, v in model.state_dict().items()}
    tr = _stage_trainer(model, device, "stage", passes, lr=1e-2)
    outs = [tr.train_step(images, labels, s) for s in range(3)]
    assert all(o["nonfinite"] == 0 for o in outs) and all(math.isfinite(o["total"]) for o in outs)
    opt = {id(p) for g in tr.optimizer.param_groups for p in g["params"]}
    changed = set()
    for name, p in model.named_parameters():
        if name.startswith(STG.TRAINABLE_PREFIXES):
            assert id(p) in opt and p.requires_grad, name
            if not torch.equal(p.detach(), init[name]):
                changed.add(name)
        else:
            assert torch.equal(p.detach(), init[name]), name
            assert p.grad is None and not p.requires_grad and id(p) not in opt, name
    for name, b in model.named_buffers():
        assert torch.equal(b, init[name]), name
    assert "stage.decoder.out.weight" in changed and "stage.decoder.hidden.0.weight" in changed
    assert any(k.startswith("encoder.heads.") for k in changed)
    assert len(opt) == len([p for p in model.parameters() if p.requires_grad])
    model.train()
    feats = model.encode(images.to(device))
    assert not feats.velocity.requires_grad and feats.velocity.grad_fn is None
    assert all(g.requires_grad for g in feats.grids)


def test_trainer_stage_checks(device):
    model = _stage_model().to(device)
    sampler = PatchSampler(model.grid, 2, K_PATCH, 1.0, None, 0.0, seed=0, align="voxel", margin=MARGIN)
    with pytest.raises(ValueError, match="stage_cfg"):
        Trainer(model, LOSS_ST, sampler, device)
    with pytest.raises(ValueError, match="freeze_coarse"):
        Trainer(model, LOSS_ST, sampler, device, stage_cfg=STG.StageTrainConfig())
    Trainer(model, LOSS_ST, sampler, device, stage_cfg=STG.StageTrainConfig(train="all"))
    rt = C.CascadeRuntime("recursive", model, passes=2, recursive_grad="detach")
    with pytest.raises(ValueError, match="recursive-grad full"):
        Trainer(model, LOSS_ST, sampler, device, cascade=rt, stage_cfg=STG.StageTrainConfig(train="all"))
    frozen_rt = C.CascadeRuntime("frozen", model, frozen=C.FrozenStage(build_model(_cfg(implicit_stage=False))))
    with pytest.raises(ValueError, match="--cascade frozen does not support implicit-stage"):
        Trainer(model, LOSS_ST, sampler, device, cascade=frozen_rt, stage_cfg=STG.StageTrainConfig(train="all"))
    with pytest.raises(ValueError, match="--lambda-pair-fold does not support implicit-stage"):
        Trainer(model, dataclasses.replace(LOSS_ST, lambda_pair_fold=1.0), sampler, device,
                stage_cfg=STG.StageTrainConfig(train="all"))
    plain = build_model(_cfg(implicit_stage=False)).to(device)
    with pytest.raises(ValueError, match="only for models with an implicit stage"):
        Trainer(plain, LOSS_ST, sampler, device, stage_cfg=STG.StageTrainConfig())
    # Existing models: the optimizer holds every parameter in model order.
    tr = Trainer(plain, LOSS_ST, sampler, device)
    assert [id(p) for p in tr.optimizer.param_groups[0]["params"]] == [id(p) for p in plain.parameters()]


# ------------------------------------------------------------------ AC 8: zero stage == base model
CONTINUOUS = ("lncc_tmpl", "lncc_tmpl_incl", "lncc_tmpl_sib", "centrality_mm", "inv_residual_mm")


@pytest.mark.parametrize("passes", [1, 2], ids=["single", "v2"])
def test_zero_stage_equals_base(device, passes):
    """T8 (review finding 12): a fresh stage model (zero output layer) gives (a) s = e = 0 exactly, (b) final
    fields equal to compose_mm(0, d_base) / compose_mm(inv_base, 0) exactly and d_base / inv_base within
    1e-5 mm, (c) validation keys equal their _coarse keys (continuous within 1e-5, Dice / % within 1e-3)."""
    from inrgroup import validate as V
    n = 3
    images, labels = _labelled_group(n)
    model = _stage_model("aligned", vel_std=0.3, out_std=0.0).to(device).eval()
    base = build_model(_cfg(implicit_stage=False)).to(device).eval()
    sd_stage = model.state_dict()
    base.load_state_dict({k: sd_stage[k] for k in base.state_dict()}, strict=True)
    rt_s = C.CascadeRuntime("recursive", model, passes=2) if passes == 2 else None
    rt_b = C.CascadeRuntime("recursive", base, passes=2) if passes == 2 else None
    img = images.to(device)
    with torch.no_grad():
        sd = V.stage_dense_fields(model, img, model.grid, device, cascade=rt_s, inverses=True)
        if passes == 1:
            feats = base.encode(img)
            d_base = FL.dense_maps(base, feats, device=device)
            inv_base = torch.stack([base.deformation.invert(feats, i, d_base[i], None, GRID, mask=img[i, 0] > 0)[0]
                                    for i in range(n)])
            parts_base = [d_base]
        else:
            cf = rt_b.dense_fields(img, inverses=True, keep_feats1=True)
            d_base, inv_base, parts_base = cf.fwd, cf.inv, cf.parts
    zero = torch.zeros(SHAPE + (3,), device=device)
    worst = 0.0
    for i in range(n):
        s_i, e_i = sd.fields.pair(i)
        assert torch.equal(s_i, zero) and torch.equal(e_i, zero)
        assert torch.equal(sd.fwd[i], STG.compose_forward(zero, [p[i] for p in parts_base], GRID))
        assert torch.equal(sd.inv[i], RC.compose_mm(inv_base[i], zero, GRID))
        worst = max(worst, _amax(sd.fwd[i] - d_base[i]), _amax(sd.inv[i] - inv_base[i]))
    assert torch.equal(sd.fwd_coarse, d_base) and torch.equal(sd.inv_coarse, inv_base)
    print("\nT8 %s %s: zero stage vs base %.2e mm" % (device.type, "V2" if passes == 2 else "single", worst))
    # compose_mm(0, d) resamples d (float32 floor up to 1.5e-5 mm on this grid, review finding 12); V2
    # resamples d_2 once more than the base's compose_mm(d_2, d_1), hence the wider bound.
    assert worst <= (1e-5 if passes == 1 else 2e-5)
    out = V.validate(model, [V.ValGroup(images, labels)], model.grid, device, ncc_window=5, n_classes=N_CLASSES,
                     cascade=rt_s, subject_pairs=True)
    assert out["val/stage_disp_mm"] == 0.0 and out["val/stage_lattice_err_mm"] == 0.0
    for m in V.metric_names(subject_pairs=True):
        a, b = out["val/" + m], out["val/%s_coarse" % m]
        tol = 1e-5 if m in CONTINUOUS else 1e-3
        assert abs(a - b) <= tol, (m, a, b)
