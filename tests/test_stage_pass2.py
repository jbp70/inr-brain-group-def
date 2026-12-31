"""Implicit group stage on the pass-2 encoder features of the recursive cascade (stage-pass2-features design 3-5,
AC 2-6): ModelConfig.stage_features, the feature pass of `CascadeRuntime.stage_coarse` / `dense_fields`, the lookup
positions T_2 o ... o T_K (x) of training and of the dense paths (`ImplicitStage.lookup_displacements`,
`StageExport.prepare`), training vs dense maps, float64 gradients, the frozen coarse model, the zero stage and the
API guards.

Tests with random non-zero stage weights scale the stage output layer to max dense |w| ~1 mm through the V2 dense
path of the pass-2 model (`validate.stage_dense_fields` with a recursive runtime), so that the pass-2 decode sets the
scale (design 10)."""
import copy
import dataclasses
import math
import types

import pytest
import torch

import tests.test_stage as TS
from inrgroup import cascade as C
from inrgroup import compat
from inrgroup import fields as FL
from inrgroup import recenter as RC
from inrgroup import stage as STG
from inrgroup import validate as V
from inrgroup.coords import mm_to_norm, mm_to_vox, sample_features, sample_features_points, vox_to_mm
from inrgroup.model import ModelConfig, build_model
from inrgroup.sampling import PatchSampler
from inrgroup.train import Trainer

FLIPS0 = (False, False, False)


# ------------------------------------------------------------------ helpers
def _p2_model(context="aligned", vel_std=0.3, out_std=0.05, features="pass2", **kw):
    """`tests.test_stage._stage_model` with ``stage_features``: the same seeded weights for every value."""
    return TS._stage_model(context, vel_std=vel_std, out_std=out_std, stage_features=features, **kw)


def _scaled_v2_model(context, device, n=3, passes=2, vel_std=0.3, target=1.0, features="pass2", **kw):
    """A pass-2 (or pass-1) stage model whose stage output layer gives max dense |w| ~ ``target`` mm on the V2
    dense path (`validate.stage_dense_fields` with a recursive runtime of ``passes``)."""
    model = _p2_model(context, vel_std=vel_std, features=features, **kw).to(device).eval()
    images, _ = TS._labelled_group(n)
    rt = C.CascadeRuntime("recursive", model, passes=passes)
    with torch.no_grad():
        sd = V.stage_dense_fields(model, images.to(device), model.grid, device, cascade=rt)
        wmax = max(float(torch.linalg.vector_norm(sd.fields.velocity(i), dim=-1).max()) for i in range(sd.fields.n))
        model.stage.decoder.out.weight.mul_(target / wmax)
        model.stage.decoder.out.bias.mul_(target / wmax)
    return model


def _as_features(model, features):
    """A model of ``model``'s config with another ``stage_features`` value and the same weights (strict load)."""
    other = build_model(dataclasses.replace(model.cfg, stage_features=features))
    other.load_state_dict(model.state_dict(), strict=True)
    p = next(model.parameters())
    return other.to(device=p.device, dtype=p.dtype)


def _close(a, b, device, tol=1e-6):
    """Bitwise on cpu, within ``tol`` on cuda."""
    if torch.device(device).type == "cpu":
        return torch.equal(a, b)
    return a.shape == b.shape and float((a - b).abs().max()) <= tol


# ------------------------------------------------------------------ AC 2: ModelConfig.stage_features
def test_model_config_stage_features():
    assert STG.STAGE_FEATURES == ("pass1", "pass2") and STG.FEATURE_PASS == {"pass1": 1, "pass2": 2}
    assert ModelConfig().stage_features == "pass1" and ModelConfig.stage_features == "pass1"
    names = [f.name for f in dataclasses.fields(ModelConfig)]
    assert names[names.index("stage_steps") + 1] == "stage_features"
    cfg = TS._cfg(stage_features="pass2")
    cfg.validate()
    d = cfg.to_dict()
    assert d["stage_features"] == "pass2" and ModelConfig.from_dict(d) == cfg
    assert ModelConfig.from_dict(TS._cfg().to_dict()).stage_features == "pass1"
    old = TS._cfg().to_dict()                                   # a checkpoint written before the field
    del old["stage_features"]
    assert ModelConfig.from_dict(old).stage_features == "pass1"
    for bad in ("pass3", "", "PASS2", None, 2, 1.0, True):
        with pytest.raises(ValueError, match="stage_features must be one of"):
            TS._cfg(stage_features=bad).validate()
    with pytest.raises(ValueError, match="stage_features must be one of"):
        ModelConfig.from_dict(dict(TS._cfg().to_dict(), stage_features="pass3"))
    ModelConfig(stage_features="pass3").validate()               # ignored without the stage (the stage_context rule)
    ModelConfig(deformation="svf_coarse", svf_residual=False, stage_features=None).validate()
    for ctx in STG.STAGE_CONTEXTS:                                # the conditioning width does not change
        assert TS._cfg(ctx, stage_features="pass2").stage_cond_dim == TS._cfg(ctx).stage_cond_dim
    assert TS._cfg("aligned").stage_cond_dim == 48 and TS._cfg("none", stage_features="pass2").stage_cond_dim == 24


def test_stage_features_model_keys_and_counts():
    """Design 3.3: both values build the same modules, state_dict keys, shapes, counts and (same seed) weights;
    at the 1.25x widths: heads 4,856, stage decoder 109,187 (aligned / same_voxel) or 84,611 (none), mode stage
    114,043 (89,467) trainable / 5,891,983 frozen parameters."""
    base = dict(deformation="svf_coarse", svf_residual=False, enc_widths=(20, 40, 80, 120, 160), implicit_stage=True)
    expect = {"aligned": 109187, "same_voxel": 109187, "none": 84611}
    for ctx, dec in expect.items():
        models = {}
        for feat in STG.STAGE_FEATURES:
            compat.seed_all(0)
            models[feat] = build_model(ModelConfig(stage_context=ctx, stage_features=feat, **base))
        a, b = models["pass1"], models["pass2"]
        assert (a.stage.feature_pass, b.stage.feature_pass) == (1, 2)
        sa, sb = a.state_dict(), b.state_dict()
        assert list(sa) == list(sb)
        for k in sa:
            assert sa[k].shape == sb[k].shape and torch.equal(sa[k], sb[k]), k
        for m in (a, b):
            heads = sum(p.numel() for n, p in m.named_parameters() if n.startswith("encoder.heads."))
            stage = sum(p.numel() for n, p in m.named_parameters() if n.startswith("stage."))
            assert (heads, stage) == (4856, dec), (ctx, heads, stage)
            m.freeze_coarse()
            n_train = sum(p.numel() for p in m.parameters() if p.requires_grad)
            assert n_train == 4856 + dec and m.n_parameters() - n_train == 5891983
            assert {n for n, p in m.named_parameters() if p.requires_grad} == {
                n for n, _ in m.named_parameters() if n.startswith(STG.TRAINABLE_PREFIXES)}


# ------------------------------------------------------------------ lookup displacements (design 5.2, 5.3)
def test_lookup_displacements(device):
    """p = 1 returns the composed field itself, p = K returns d_K itself; K 3 with p 2 composes d_3 and d_2 per subject
    (compose_mm(d_3, d_2), on the compute device, written to the parts' device); the cascade's composed fwd is
    compose_forward(d_K, [d_1 .. d_(K-1)]) bitwise (the association lookup_displacements uses); bad calls raise."""
    n = 3
    images, _ = TS._labelled_group(n)
    images = images.to(device)
    m2 = _p2_model().to(device).eval()
    m1 = _as_features(m2, "pass1").eval()
    with torch.no_grad():
        cf3 = C.CascadeRuntime("recursive", m2, passes=3).dense_fields(images, keep_feats1=True)
        cf2 = C.CascadeRuntime("recursive", m2, passes=2).dense_fields(images, keep_feats1=True)
    d1, d2, d3 = cf3.parts
    assert m1.stage.lookup_displacements(cf3.fwd, cf3.parts) is cf3.fwd
    assert m1.stage.lookup_displacements(cf3.fwd, None) is cf3.fwd
    assert m2.stage.lookup_displacements(cf2.fwd, cf2.parts) is cf2.parts[-1]
    for i in range(n):
        assert torch.equal(STG.compose_forward(d3[i], [d1[i], d2[i]], m2.grid), cf3.fwd[i])
        assert torch.equal(STG.compose_forward(cf2.parts[1][i], [cf2.parts[0][i]], m2.grid), cf2.fwd[i])
    with torch.no_grad():
        look = m2.stage.lookup_displacements(cf3.fwd, cf3.parts)
        host = m2.stage.lookup_displacements(cf3.fwd, [p.cpu() for p in cf3.parts], device)
    assert look.device == d3.device and look.shape == d3.shape and look.dtype == d3.dtype
    assert host.device.type == "cpu"
    worst = 0.0
    for i in range(n):
        ref = RC.compose_mm(d3[i], d2[i], m2.grid)
        assert torch.equal(look[i], ref)
        assert _close(host[i], ref.cpu(), device)
        worst = max(worst, float((look[i] - d3[i]).abs().max()))
    assert worst > 1e-2                                           # T_2 o T_3 differs from T_3 alone
    with pytest.raises(ValueError, match="needs the per-pass coarse fields"):
        m2.stage.lookup_displacements(cf2.fwd, None)
    with pytest.raises(ValueError, match="reads pass 2 of the coarse chain, got 1 coarse pass$"):
        m2.stage.lookup_displacements(cf2.fwd, [cf2.parts[0]])


@pytest.mark.parametrize("passes", [2, 3])
@pytest.mark.parametrize("context", STG.STAGE_CONTEXTS)
def test_pass2_lookup_positions(device, passes, context):
    """`ImplicitStage.lattice_velocity` of a pass-2 model (float64) == a hand decode of the pass-2 features at
    b = T_2 o ... o T_K (x) (K 2: x + u_2(x)) with exact centring; b differs from phi(x) (non-vacuity); a 1-pass
    chain raises."""
    n = 3
    model = _scaled_v2_model(context, device, n, passes=passes).to(torch.float64)
    images, _ = TS._labelled_group(n, torch.float64)
    images = images.to(device)
    rt = C.CascadeRuntime("recursive", model, passes=passes)
    grid = model.grid
    with torch.no_grad():
        feats, us, _, _ = rt.stage_coarse(images, False, True)
        _, _, x_enl, _ = TS._sampler().sample_stage(0, device=device)
        factor = model.deformation._int_factor()
        w_t, w = model.stage.lattice_velocity(feats, us, factor, x_enl, 1)
        xe = x_enl.to(torch.float64)
        b = xe[None].expand(n, -1, -1)
        for j in range(passes - 1, 0, -1):                       # u_K .. u_2 (pass 1 is not part of b)
            b = b + sample_features_points([us[j]], (factor,), b, grid)
        f = sample_features_points(feats.grids, feats.factors, b, grid)
        if context == "aligned":
            m = f.mean(0)
        elif context == "same_voxel":
            m = sample_features(feats.means, feats.factors, xe, grid)[0]
        else:
            m = xe.new_zeros((int(xe.shape[0]), 0))
        xn = mm_to_norm(xe, grid)
        ref_t = torch.stack([model.stage.decoder(xn, f[i:i + 1], m)[0] for i in range(n)])
        ref = ref_t - ref_t.mean(0, keepdim=True)
        phi = STG.chain_points_from(us, factor, xe[None].expand(n, -1, -1), grid)
    err_t, err = TS._amax(w_t - ref_t), TS._amax(w - ref)
    shift = float(torch.linalg.vector_norm(phi - b, dim=-1).max())
    print("\npass-2 lookup %s K%d %s: |w~ - ref| %.2e, |w - ref| %.2e mm (max |w| %.3f mm, max |phi - b| %.3f mm)" % (
        device.type, passes, context, err_t, err, TS._amax(w), shift))
    assert err_t <= 1e-10 and err <= 1e-10
    assert TS._amax(w) > 0.1 and shift > 1e-2
    with pytest.raises(ValueError, match="stage_features pass2 reads pass 2 of the coarse chain, got 1 coarse pass"):
        model.stage.lattice_velocity(feats, us[:1], factor, x_enl, 1)


# ------------------------------------------------------------------ AC 3: the feature pass of the cascade runtime
@pytest.mark.parametrize("frozen", [True, False], ids=["frozen", "tracked"])
@pytest.mark.parametrize("passes", [2, 3])
def test_stage_coarse_feature_pass(device, passes, frozen, monkeypatch):
    """`CascadeRuntime.stage_coarse` of a pass-2 model: pass 1 runs without heads (grids == []), pass 2 with them and
    is returned, passes >= 3 without; the coarse displacements equal the pass-1 model's (same weights) bitwise;
    frozen: the grids carry grad, the velocity and the u's do not; tracked: every u and the grids carry grad."""
    n = 3
    model = _p2_model().to(device).train()
    ref = _as_features(model, "pass1").train()
    if frozen:
        model.freeze_coarse()
        ref.freeze_coarse()
    images, _ = TS._labelled_group(n)
    images = images.to(device)
    calls = []
    real = model.encode

    def recording(inp, *args, **kw):
        out = real(inp, *args, **kw)
        calls.append((kw.get("heads", True), out))
        return out

    monkeypatch.setattr(model, "encode", recording)
    rt = C.CascadeRuntime("recursive", model, passes=passes, recursive_grad="full", lambda_smooth_coarse=1.0)
    feats, us, extra, stats = rt.stage_coarse(images, False, frozen)
    assert [h for h, _ in calls] == [k == 2 for k in range(1, passes + 1)]
    assert calls[0][1].grids == [] and calls[0][1].factors == ()
    assert calls[1][1] is feats and len(feats.grids) == 3 and feats.factors == TS.FACTORS
    assert all(c[1].grids == [] for c in calls[2:])
    rt1 = C.CascadeRuntime("recursive", ref, passes=passes, recursive_grad="full", lambda_smooth_coarse=1.0)
    feats1, us1, extra1, stats1 = rt1.stage_coarse(images, False, frozen)
    assert len(us) == len(us1) == passes
    for u, v in zip(us, us1):
        assert torch.equal(u, v)
    assert set(extra) == set(extra1) and stats == stats1
    assert (extra == {}) == frozen
    assert all(g.requires_grad for g in feats.grids)
    if frozen:
        assert not feats.velocity.requires_grad and not any(u.requires_grad for u in us)
    else:
        assert feats.velocity.requires_grad and all(u.requires_grad for u in us)
    # the pass-1 model's feature heads read the original images, the pass-2 model's the pass-1 moved images
    assert TS._amax(feats.grids[0] - feats1.grids[0]) > 1e-4


@pytest.mark.parametrize("passes", [2, 3])
def test_dense_fields_keep_feats1_pass2(device, passes):
    """`CascadeRuntime.dense_fields(keep_feats1=True)` of a pass-2 model: fwd / inv / pass-1 fields bitwise equal to
    keep_feats1=False and to the pass-1 model's; parts are the K per-pass fields; feats1 holds pass 2's grids."""
    n = 3
    model = _p2_model().to(device).eval()
    ref = _as_features(model, "pass1").eval()
    images, _ = TS._labelled_group(n)
    images = images.to(device)
    with torch.no_grad():
        a = C.CascadeRuntime("recursive", model, passes=passes).dense_fields(images, inverses=True, keep_feats1=True)
        b = C.CascadeRuntime("recursive", model, passes=passes).dense_fields(images, inverses=True)
        r = C.CascadeRuntime("recursive", ref, passes=passes).dense_fields(images, inverses=True, keep_feats1=True)
    for x, y, z in ((a.fwd, b.fwd, r.fwd), (a.inv, b.inv, r.inv), (a.pass1_fwd, b.pass1_fwd, r.pass1_fwd),
                    (a.pass1_inv, b.pass1_inv, r.pass1_inv)):
        assert torch.equal(x, y) and torch.equal(x, z)
    assert b.feats1 is None and b.parts is None
    assert len(a.parts) == passes and torch.equal(a.parts[0], a.pass1_fwd)
    for p, q in zip(a.parts, r.parts):
        assert torch.equal(p, q)
    assert len(a.feats1.grids) == 3 and a.feats1.factors == TS.FACTORS
    assert TS._amax(a.feats1.grids[0] - r.feats1.grids[0]) > 1e-4


def test_pass2_features_equal_pass2_encoder(device):
    """AC 3: the stage features of `stage_coarse` and of `dense_fields(keep_feats1=True)` are the feature heads of
    model.encode(J_2), J_2 the pass-1 pre-warp of the images (`prewarp_points` in training, `warp_linear` of d_1 in
    the dense path); bitwise on cpu, within 1e-6 on cuda."""
    n = 3
    model = _p2_model().to(device).eval()
    images, _ = TS._labelled_group(n)
    images = images.to(device)
    rt = C.CascadeRuntime("recursive", model, passes=2)
    grid = model.grid
    with torch.no_grad():
        feats, us, _, _ = rt.stage_coarse(images, False, True)
        j2 = C.prewarp_points(images, us[:1], model.deformation._int_factor(), grid, rt.fullres_chunk, False)
        g_train = model.encode(j2)
        cf = rt.dense_fields(images, keep_feats1=True)
        g_dense = model.encode(FL.warp_linear(images[:, 0], cf.parts[0], grid)[:, None])
        g1 = model.encode(images)
    for got, want in ((feats, g_train), (cf.feats1, g_dense)):
        assert len(got.grids) == len(want.grids) == 3
        for x, y in zip(got.grids + got.means, want.grids + want.means):
            assert _close(x, y, device)
    assert TS._amax(feats.grids[0] - g1.grids[0]) > 1e-4         # not the pass-1 features


# ------------------------------------------------------------------ AC 4: training maps vs dense fields
@pytest.mark.parametrize("context", STG.STAGE_CONTEXTS)
def test_pass2_training_maps_equal_dense_fields(device, context):
    """Trainer._stage_maps of a V2 K 2 pass-2 model at the inner points of sample_stage(0) == the dense validation
    fields (validate.stage_dense_fields) at the same voxel centres within 1e-5 mm (float32, coarse integration,
    margin 3); the pass-1 model with the same weights gives maps that differ by > 1e-3 mm."""
    n = 3
    model = _scaled_v2_model(context, device, n)
    ref = _as_features(model, "pass1")
    images, _ = TS._labelled_group(n)
    images = images.to(device)
    tr = TS._stage_trainer(model, device, "stage", passes=2)
    tr1 = TS._stage_trainer(ref, device, "stage", passes=2)
    model.eval()
    ref.eval()
    with torch.no_grad():
        x, ps, phi, parts, extra, stats = tr._stage_maps(images, 0, FLIPS0)
        sd = V.stage_dense_fields(model, images, model.grid, device, cascade=tr.cascade)
        _, _, phi1, _, _, _ = tr1._stage_maps(images, 0, FLIPS0)
    idx = torch.round(mm_to_vox(x.double(), model.grid)).long()
    assert float((vox_to_mm(idx.double(), model.grid) - x.double()).abs().max()) < 1e-6
    dense = x[None] + sd.fwd[:, idx[:, 0], idx[:, 1], idx[:, 2]]
    err = TS._amax(phi - dense)
    gap = TS._amax(phi - phi1)
    print("\npass-2 T4 %s %s: training vs dense %.2e mm, pass 2 vs pass 1 %.3f mm (stage disp %.3f mm, max |w| %.3f)"
          % (device.type, context, err, gap, stats["stage_disp_mm"], stats["stage_w_max_mm"]))
    assert stats["stage_disp_mm"] > 0.05 and stats["stage_nonfinite"] == 0
    assert set(stats) >= {"pass1_disp_mm", "pass2_disp_mm", "prewarp_nonfinite"}
    assert err <= 1e-5
    assert gap > 1e-3


# ------------------------------------------------------------------ AC 5: gradients, frozen coarse model
@pytest.mark.parametrize("context", ["aligned", "none"])
@pytest.mark.parametrize("mode", STG.STAGE_TRAIN_MODES)
def test_pass2_gradients_equal_float64_reference(device, context, mode, monkeypatch):
    """Trainer.train_step of a V2 K 2 pass-2 model with stage chunk 1, encoder checkpointing, per-squaring lattice
    checkpoints and per-subject pre-warp checkpoints == the naive float64 reference (compat.checkpoint = identity,
    stage chunk N, whole-group pre-warp) within 1e-10 relative for every trainable parameter; the checkpoint call
    counts of the pass-1 test; the trainable parameter set equals the pass-1 model's."""
    n, passes = 3, 2
    images, labels = TS._labelled_group(n, torch.float64)
    src = _scaled_v2_model(context, "cpu", n)
    plain_m = copy.deepcopy(src).to(device=device, dtype=torch.float64)
    ck_m = copy.deepcopy(src).to(device=device, dtype=torch.float64)
    ck_m.encoder.ckpt = True
    plain = TS._stage_trainer(plain_m, device, mode, passes, chunk=n, fullres_chunk=n)
    ck = TS._stage_trainer(ck_m, device, mode, passes, chunk=1, fullres_chunk=1)
    real = compat.checkpoint
    monkeypatch.setattr(compat, "checkpoint", lambda fn, *args: fn(*args))
    out_ref = plain.train_step(images, labels, 0)
    ref = TS._trainable_grads(plain_m)
    calls = []

    def counting(fn, *args):
        calls.append(getattr(fn, "__name__", repr(fn)))
        return real(fn, *args)

    monkeypatch.setattr(compat, "checkpoint", counting)
    out = ck.train_step(images, labels, 0)
    got = TS._trainable_grads(ck_m)
    assert out["nonfinite"] == 0 and out_ref["nonfinite"] == 0 and out["stage_nonfinite"] == 0
    squares = 7 + (7 * passes if mode == "all" else 0)
    assert calls.count("_decode_args") == n and calls.count("_square") == squares, calls
    assert calls.count("chunk_sum") == (n if context == "aligned" else 0), calls
    assert abs(out["total"] - out_ref["total"]) <= 1e-11 * max(1.0, abs(out_ref["total"]))
    trainable = {k for k, p in ck_m.named_parameters() if p.requires_grad}
    p1 = _as_features(src, "pass1")
    if mode == "stage":
        p1.freeze_coarse()
    assert trainable == {k for k, p in p1.named_parameters() if p.requires_grad}
    assert set(got) == set(ref) == trainable
    if mode == "stage":
        assert all(k.startswith(STG.TRAINABLE_PREFIXES) for k in trainable)
    else:
        assert TS._amax(ref["encoder.vel_head.conv.weight"]) > 0 and TS._amax(ref["encoder.stem.weight"]) > 0
    scale = max(TS._amax(g) for g in ref.values())
    assert scale > 0 and TS._amax(ref["encoder.heads.0.conv.weight"]) > 1e-6 * scale
    assert TS._amax(ref["stage.decoder.hidden.0.weight"]) > 1e-6 * scale
    worst_rel = max(TS._amax(got[k] - ref[k]) / TS._amax(ref[k]) for k in ref if TS._amax(ref[k]) > 1e-8 * scale)
    print("\npass-2 T5 %s %s %s: total %.6g, max rel diff per param %.2e" % (device.type, context, mode,
                                                                         out_ref["total"], worst_rel))
    for k in ref:
        assert TS._amax(got[k] - ref[k]) <= 1e-10 * TS._amax(ref[k]) + 1e-12, k


def test_pass2_frozen_coarse_three_steps(device):
    """3 steps at lr 1e-2 in mode stage (V2 K 2, pass 2) leave every coarse parameter bitwise unchanged (grad None,
    not in the optimizer); the feature heads and the stage decoder change."""
    n = 3
    images, labels = TS._labelled_group(n)
    model = _scaled_v2_model("aligned", device, n)
    init = {k: v.detach().clone() for k, v in model.state_dict().items()}
    tr = TS._stage_trainer(model, device, "stage", 2, lr=1e-2)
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
    assert all("encoder.heads.%d.conv.weight" % h in changed for h in range(len(TS.FACTORS))), sorted(changed)


# ------------------------------------------------------------------ AC 6: zero stage, coarse keys
def test_pass2_zero_stage_and_coarse_keys(device):
    """A zero stage output gives s = e = 0 and final fields compose_forward(0, parts) / compose_mm(inv_c, 0) exactly;
    the validation key set of the pass-2 model equals the pass-1 model's, its _coarse / _pass1 / _identity keys
    equal the pass-1 model's (same weights), its final keys equal its _coarse keys (zero stage);
    stage_dense_fields without a cascade raises."""
    n = 3
    images, labels = TS._labelled_group(n)
    model = _p2_model(out_std=0.0).to(device).eval()
    ref = _as_features(model, "pass1").eval()
    rt, rt1 = C.CascadeRuntime("recursive", model, passes=2), C.CascadeRuntime("recursive", ref, passes=2)
    img = images.to(device)
    with torch.no_grad():
        sd = V.stage_dense_fields(model, img, model.grid, device, cascade=rt, inverses=True)
    zero = torch.zeros(TS.SHAPE + (3,), device=device)
    for i in range(n):
        s_i, e_i = sd.fields.pair(i)
        assert torch.equal(s_i, zero) and torch.equal(e_i, zero)
        assert torch.equal(sd.fwd[i], STG.compose_forward(zero, [p[i] for p in sd.parts], TS.GRID))
        assert torch.equal(sd.inv[i], RC.compose_mm(sd.inv_coarse[i], zero, TS.GRID))
    with pytest.raises(ValueError, match="stage_features pass2 needs a recursive cascade"):
        V.stage_dense_fields(model, img, model.grid, device)
    kw = dict(ncc_window=5, n_classes=TS.N_CLASSES, subject_pairs=True)
    out2 = V.validate(model, [V.ValGroup(images, labels)], model.grid, device, cascade=rt, **kw)
    out1 = V.validate(ref, [V.ValGroup(images, labels)], ref.grid, device, cascade=rt1, **kw)
    assert set(out2) == set(out1)
    names = V.metric_names(subject_pairs=True)
    for m in names:
        for suffix in ("_coarse", "_pass1", "_identity"):
            k = "val/%s%s" % (m, suffix)
            if device.type == "cpu":
                assert out2[k] == out1[k] or (math.isnan(out2[k]) and math.isnan(out1[k])), k
            else:
                assert out2[k] == pytest.approx(out1[k], rel=1e-6, abs=1e-6, nan_ok=True), k
        tol = 1e-5 if m in TS.CONTINUOUS else 1e-3
        assert abs(out2["val/" + m] - out2["val/%s_coarse" % m]) <= tol, m
    assert out2["val/stage_disp_mm"] == 0.0 and out2["val/stage_lattice_err_mm"] == 0.0


# ------------------------------------------------------------------ guards (design 3.4, 7)
def test_trainer_pass2_checks(device):
    model = _p2_model().to(device)
    sampler = PatchSampler(model.grid, 2, TS.K_PATCH, 1.0, None, 0.0, seed=0, align="voxel", margin=TS.MARGIN)
    with pytest.raises(ValueError, match=r"stage_features pass2 needs a recursive cascade \(cascade=CascadeRuntime"):
        Trainer(model, TS.LOSS_ST, sampler, device, stage_cfg=STG.StageTrainConfig(train="all"))
    frozen_rt = C.CascadeRuntime("frozen", model, frozen=C.FrozenStage(build_model(TS._cfg(implicit_stage=False))))
    with pytest.raises(ValueError, match="--cascade frozen does not support implicit-stage"):
        Trainer(model, TS.LOSS_ST, sampler, device, cascade=frozen_rt, stage_cfg=STG.StageTrainConfig(train="all"))
    detach = C.CascadeRuntime("recursive", model, passes=2, recursive_grad="detach")
    with pytest.raises(ValueError, match="joint stage training is supported with full gradients only"):
        Trainer(model, TS.LOSS_ST, sampler, device, cascade=detach, stage_cfg=STG.StageTrainConfig(train="all"))
    Trainer(model, TS.LOSS_ST, sampler, device, cascade=C.CascadeRuntime("recursive", model, passes=2),
            stage_cfg=STG.StageTrainConfig(train="all"))
    Trainer(model, TS.LOSS_ST, sampler, device, cascade=C.CascadeRuntime("recursive", model, passes=3),
            stage_cfg=STG.StageTrainConfig(train="all"))
    model.freeze_coarse()
    Trainer(model, TS.LOSS_ST, sampler, device, cascade=detach, stage_cfg=STG.StageTrainConfig(train="stage"))
    # the pass-1 message is unchanged
    p1 = _p2_model(features="pass1").to(device)
    with pytest.raises(ValueError, match=r"needs --recursive-grad full \(pass 1 carries the feature heads\)"):
        Trainer(p1, TS.LOSS_ST, sampler, device, cascade=C.CascadeRuntime("recursive", p1, passes=2,
                                                                         recursive_grad="detach"),
                stage_cfg=STG.StageTrainConfig(train="all"))


@pytest.mark.parametrize("passes", [2, 3])
def test_stage_export_prepare_pass2(device, passes):
    """`StageExport.prepare(comp, parts)` of a pass-2 model decodes at the pass-2 lookup positions: its w~ equal
    dense_fields(feats, lookup_displacements(comp, parts)) bitwise (K 2: d_2 itself, K 3: compose(d_3, d_2)) and
    differ from a decode at the composed field (the pass-1 rule); prepare without parts raises; feats are released."""
    n = 3
    model = _scaled_v2_model("aligned", device, n, passes=passes)
    images, _ = TS._labelled_group(n)
    images = images.to(device)
    chunks = dict(subject_chunk=2, point_chunk=5000, out_device="cpu")
    with torch.no_grad():
        cf = C.CascadeRuntime("recursive", model, passes=passes).dense_fields(images, keep_feats1=True)
        host_parts = [p.cpu() for p in cf.parts]
        want = model.stage.dense_fields(cf.feats1, model.stage.lookup_displacements(cf.fwd, cf.parts), device,
                                        **chunks)
        at_phi = model.stage.dense_fields(cf.feats1, cf.fwd, device, **chunks)
    opts = types.SimpleNamespace(subject_chunk=2, point_chunk=5000)
    ex = STG.StageExport(model.stage, cf.feats1, opts, device, train_record={"train": "stage", "margin": 3, "chunk": 1})
    with pytest.raises(ValueError, match="needs the per-pass coarse fields"):
        ex.prepare(cf.fwd.cpu())
    assert ex.feats1 is not None
    with torch.no_grad():
        ex.prepare(cf.fwd.cpu(), host_parts)
    assert ex.feats1 is None and ex.fields.w_tilde.device.type == "cpu"
    assert _close(ex.fields.w_tilde, want.w_tilde, device)
    assert TS._amax(want.w_tilde - at_phi.w_tilde) > 1e-3
    s, e = ex.pair(0)
    assert s.shape == TS.SHAPE + (3,) and bool(torch.isfinite(s).all()) and bool(torch.isfinite(e).all())
