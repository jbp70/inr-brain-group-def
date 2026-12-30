"""Inverse stage fold term (stage-inverse-fold design 1.4, 10): the inverse lattice map exp(-w) against the dense
1 mm integration (AC 1, 2; T-I1 - T-I3), the zero stage (AC 3; T-I4), the swap under w -> -w (AC 4; T-I5),
float64 gradients (AC 5; T-I6, T-I7), unchanged forward values at weight > 0 (AC 6; T-I8) and the opt-in
validation keys (AC 8; T-I9).

Models with random non-zero stage weights come from the helpers of tests/test_stage.py (n_freqs 2, a stage
output layer scaled to max dense |w| ~1 mm)."""
import copy
import dataclasses
import math

import pytest
import torch

from inrgroup import cascade as C
from inrgroup import compat
from inrgroup import fields as FL
from inrgroup import recenter as RC
from inrgroup import stage as STG
from inrgroup import svf as SVF
from inrgroup import validate as V
from inrgroup.coords import Grid, mm_to_vox, vox_to_mm
from inrgroup.deformation import DeformationParts
from inrgroup.losses import STAGE_INV_KEYS, LossConfig, compute_losses, stage_inverse_fold
from inrgroup.sampling import PatchSampler
from tests.test_stage import (LOSS_ST, _amax, _field, _labelled_group, _scale_out, _scaled_stage_model, _stage_model,
                              _stage_trainer, _starts, _trainable_grads)

INV_STATS = ("stage_inv_reach_mm", "stage_inv_reach_over_frac")
NEW_KEYS = set(STAGE_INV_KEYS) | set(INV_STATS)
# train-record pairs that swap under w -> -w with equal forward / inverse settings (design AC 4 b)
SWAPS = (("loss_fold", "loss_stage_inv_fold"), ("neardet_frac", "stage_inv_neardet_frac"),
         ("fold_frac_reg", "stage_inv_fold_frac"), ("stage_reach_mm", "stage_inv_reach_mm"),
         ("stage_reach_over_frac", "stage_inv_reach_over_frac"))


def _inv_loss(form="hinge", weight=10.0, tau=2.0, delta=0.5, both=False):
    """LOSS_ST plus the inverse term (form, weight, tau, delta); ``both``: the forward fold term gets the same
    form / tau / delta. tau 2.0 keeps both forms active at every point (det J ~ 1)."""
    kw = dict(lambda_stage_inv_fold=weight, stage_inv_fold_form=form, stage_inv_fold_tau=tau,
              stage_inv_fold_delta=delta)
    if both:
        kw.update(fold_form=form, fold_tau=tau, fold_delta=delta)
    return dataclasses.replace(LOSS_ST, **kw)


def _vox(points, grid):
    return torch.round(mm_to_vox(points.double(), grid)).long()


def _at(field, idx):
    """field [X, Y, Z, 3] at voxel indices idx [L, 3] -> [L, 3]."""
    return field[idx[:, 0], idx[:, 1], idx[:, 2]]


def _hand_lattices(shape, k, margin):
    """Voxel indices (inner [P k^3, 3], enlarged [P k'^3, 3]) and shapes of the four hand-placed blocks of
    test_stage._starts (low, centre, high, mixed borders) in the layout of `PatchSampler.sample_stage`
    (C order, lattice axis a = grid axis a)."""
    k2 = k + 2 * margin
    inner, enl = [], []
    for p in _starts(shape, k, margin):
        for lo, size, out in ((p, k, inner), (tuple(v - margin for v in p), k2, enl)):
            axes = [torch.arange(lo[a], lo[a] + size) for a in range(3)]
            out.append(torch.stack(torch.meshgrid(*axes, indexing="ij"), dim=-1).reshape(-1, 3))
    n = len(inner)
    return torch.cat(inner), torch.cat(enl), (n, k, k, k), (n, k2, k2, k2)


def _sampler_lattices(grid, k, margin, flips, n_patches=6, seed=3):
    """The same for `PatchSampler(align "voxel", margin).sample_stage(0, flips)`."""
    x, ps, x_enl, es = PatchSampler(grid, n_patches, k, float(grid.spacing[0]), seed=seed, align="voxel",
                                    margin=margin).sample_stage(0, flips)
    inner, enl = _vox(x, grid), _vox(x_enl, grid)
    assert float((vox_to_mm(inner.double(), grid) - x.double()).abs().max()) < 1e-6      # voxel centres
    assert float((vox_to_mm(enl.double(), grid) - x_enl.double()).abs().max()) < 1e-6
    return inner, enl, ps, es


def _smooth_lattice_velocity(n, p, k2, amp, seed, dtype=torch.float64):
    """A smooth velocity [n, p k2^3, 3] mm in the layout of the training lattices (one smooth field of max |w| amp
    per lattice; the inverse of `inner_lattice_maps`' reshape)."""
    wl = torch.cat([_field((k2, k2, k2), amp, seed=seed + b, sigma=2.0, dtype=dtype) for b in range(n * p)])
    return wl.permute(0, 2, 3, 4, 1).reshape(n, p * k2 ** 3, 3).contiguous()


def _close(a, b, rel):
    return a == b or abs(a - b) <= rel * max(abs(a), abs(b))


# ------------------------------------------------------------------ T-I1 / AC 1: inverse lattice map vs dense exp(-w)
LATTICE_CASES = [   # (shape, max |W| mm, margin, float64 bound, float32 bound): stage design AC 2 (b) / AC 2 (a)
    ((25, 29, 23), 2.0, 3, 1e-6, 2e-6), ((32, 40, 36), 2.0, 3, 1e-6, 2e-6), ((32, 40, 36), 1.5, 7, 1e-13, 2e-6)]


@pytest.mark.parametrize("shape,amp,margin,tol64,tol32", LATTICE_CASES, ids=["m3_small", "m3_large", "m7"])
@pytest.mark.parametrize("double", [True, False], ids=["float64", "float32"])
def test_inner_lattice_inverse_equals_dense_grid(device, shape, amp, margin, tol64, tol32, double):
    """T-I1: e of inner_lattice_maps(..., inverse=True) at the inner points == svf.integrate_svf(-W) on the whole
    grid (and, float32, == the exp(-w) of recenter.exp_pair(W)) for the hand-placed blocks and the sampler's
    lattices without and with flips; W is indexed at the enlarged-lattice voxels (the training velocity layout)."""
    dtype = torch.float64 if double else torch.float32
    tol = tol64 if double else tol32
    grid = Grid(shape)
    k, steps = 11, 7
    w_grid = _field(shape, amp, seed=1).to(device=device, dtype=dtype)       # [1, 3, X, Y, Z] mm
    wd = w_grid[0].permute(1, 2, 3, 0)                                       # [X, Y, Z, 3]
    dense_e = SVF.integrate_svf(-w_grid, 1.0, steps)[0].permute(1, 2, 3, 0)
    pair_e, _ = RC.exp_pair(wd, grid, steps)                                 # float32 (exp(-w), exp(+w))
    sets = {"hand": _hand_lattices(shape, k, margin)}
    for flips in ((False, False, False), (True, False, True)):
        sets["sampler_" + "".join("1" if f else "0" for f in flips)] = _sampler_lattices(grid, k, margin, flips)
    for name, (inner, enl, ps, es) in sets.items():
        inner, enl = inner.to(device), enl.to(device)
        s, e, _, reach_e = STG.inner_lattice_maps(_at(wd, enl)[None], ps, es, 1.0, steps, inverse=True)
        assert e.shape == s.shape == (1, ps[0] * k ** 3, 3) and e.dtype == dtype and reach_e.shape == (ps[0],)
        err = _amax(e[0] - _at(dense_e, inner))
        err_pair = _amax(e[0].float() - _at(pair_e, inner))
        print("\nT-I1 %s %s %s margin %d %s: lattice exp(-w) vs dense %.2e mm, vs exp_pair %.2e mm (max |e| %.2f mm, "
              "max reach %.2f mm)" % (device.type, dtype, shape, margin, name, err, err_pair, _amax(e),
                                      float(reach_e.max())))
        assert _amax(e) > 0.05                      # non-vacuous (max |W| is over the whole grid)
        assert err <= tol, (name, err)
        if not double:
            assert err_pair <= 2e-6, (name, err_pair)


# ------------------------------------------------------------------ T-I2: layout, reach, forward call unchanged
def test_inner_lattice_maps_layout_and_reach(device):
    """T-I2: s / e are the inner crops of lattice_exp(+wl) / lattice_exp(-wl) bitwise (wl = w as
    [N P, 3, k', k', k']); s and reach_s do not depend on ``inverse``; reach_e is lattice_exp(-wl)'s reach;
    without ``inverse`` e and reach_e are None. With and without grad (checkpointed squarings)."""
    n, p, k, m = 2, 3, 5, 3
    k2 = k + 2 * m
    ps, es = (p, k, k, k), (p, k2, k2, k2)
    w0 = _smooth_lattice_velocity(n, p, k2, 1.5, seed=7).to(device)
    for grad in (False, True):
        w = w0.clone().requires_grad_(grad)
        s0, e0, rs0, re0 = STG.inner_lattice_maps(w, ps, es, 1.0, 7)
        s, e, rs, re = STG.inner_lattice_maps(w, ps, es, 1.0, 7, inverse=True)
        assert e0 is None and re0 is None
        assert s.shape == e.shape == (n, p * k ** 3, 3) and rs.shape == re.shape == (n * p,)
        assert not rs.requires_grad and not re.requires_grad and e.requires_grad == grad
        assert torch.equal(s.detach(), s0.detach()) and torch.equal(rs, rs0)
        with torch.no_grad():
            wl = w0.reshape(n * p, k2, k2, k2, 3).permute(0, 4, 1, 2, 3)
            for v, out, reach in ((wl, s, rs), (-wl, e, re)):
                f, r = STG.lattice_exp(v, 1.0, 7)
                crop = f[:, :, m:m + k, m:m + k, m:m + k].permute(0, 2, 3, 4, 1).reshape(n, p * k ** 3, 3)
                assert torch.equal(out.detach(), crop) and torch.equal(reach, r)
    assert _amax(e + s) > 1e-2                      # exp(-w) - id is not -(exp(w) - id): the map is nonlinear


# ------------------------------------------------------------------ T-I3 / AC 2: training vs dense e_i
@pytest.mark.parametrize("context", STG.STAGE_CONTEXTS)
@pytest.mark.parametrize("passes", [1, 2], ids=["single", "v2"])
def test_train_maps_pair_inverse_equals_dense_fields(device, context, passes):
    """T-I3: Trainer._stage_maps with the term on gives parts.inv_disp == the dense e_i of StageFields.pair(i) at the
    same voxel centres within 1e-5 mm (float32, coarse integration, margin 3); its s, phi and stats equal the
    weight-0 path (train_maps) bitwise, plus the two inverse reach stats."""
    n = 3
    model = _scaled_stage_model(context, device, n)
    images, _ = _labelled_group(n)
    images = images.to(device)
    tr0 = _stage_trainer(model, device, "stage", passes=passes)
    tr1 = _stage_trainer(model, device, "stage", passes=passes, loss=_inv_loss("hinge", 1.0, 0.05))
    model.eval()
    with torch.no_grad():
        x0, _, phi0, parts0, _, st0 = tr0._stage_maps(images, 0, (False, False, False))
        x, ps, phi, parts, extra, st = tr1._stage_maps(images, 0, (False, False, False))
        sd = V.stage_dense_fields(model, images, model.grid, device, cascade=tr1.cascade)
    assert parts0.inv_disp is None and parts.inv_disp.shape == parts.reg_disp.shape == (n, x.shape[0], 3)
    assert torch.equal(x, x0) and torch.equal(parts.reg_disp, parts0.reg_disp) and torch.equal(phi, phi0)
    assert set(st) == set(st0) | set(INV_STATS) and all(st[key] == st0[key] for key in st0)
    assert st["stage_inv_reach_over_frac"] == 0.0 and 0 < st["stage_inv_reach_mm"] < 3.0
    idx = _vox(x, model.grid)
    worst = 0.0
    for i in range(n):
        _, e_i = sd.fields.pair(i)
        worst = max(worst, _amax(parts.inv_disp[i] - _at(e_i, idx)))
    print("\nT-I3 %s %s %s: training exp(-w) vs dense e_i %.2e mm (max |e| %.3f mm)" % (
        device.type, context, "V2" if passes == 2 else "single", worst, _amax(parts.inv_disp)))
    assert _amax(parts.inv_disp) > 0.05
    assert worst <= 1e-5


# ------------------------------------------------------------------ T-I4 / AC 3: zero stage
@pytest.mark.parametrize("form", ["hinge", "barrier"])
@pytest.mark.parametrize("passes", [1, 2], ids=["single", "v2"])
def test_zero_stage_gives_zero_inverse_term(device, passes, form):
    """T-I4: a fresh stage model (zero output layer) gives e == 0 and a zero term with zero fractions (hinge tau 0.05,
    barrier tau 0.3 / delta 0.02); one float64 train_step at weight 1000 equals the weight-0 step in total and in
    every gradient (bitwise on cpu, within 1e-10 relative on cuda: atomic-add order)."""
    n = 3
    kw = dict(stage_inv_fold_form=form, stage_inv_fold_tau=0.05 if form == "hinge" else 0.3, stage_inv_fold_delta=0.02)
    zeros = torch.zeros((2, 4 * 5 ** 3, 3), dtype=torch.float64, device=device)
    unit = stage_inverse_fold(zeros, (4, 5, 5, 5), 1.0, LossConfig(**kw))
    assert set(unit) == set(STAGE_INV_KEYS) and all(float(unit[key]) == 0.0 for key in STAGE_INV_KEYS)
    images, labels = _labelled_group(n, torch.float64)
    src = _stage_model("aligned", vel_std=0.3, out_std=0.0)
    outs, grads = {}, {}
    for weight in (0.0, 1000.0):
        model = copy.deepcopy(src).to(device=device, dtype=torch.float64)
        tr = _stage_trainer(model, device, "stage", passes, loss=dataclasses.replace(LOSS_ST, lambda_stage_inv_fold=weight,
                                                                                     **kw))
        if weight > 0:
            model.eval()
            with torch.no_grad():
                _, _, _, parts, _, _ = tr._stage_maps(images.to(device), 0, (False, False, False))
            assert parts.inv_disp.dtype == torch.float64
            assert torch.equal(parts.inv_disp, torch.zeros_like(parts.inv_disp))
            assert torch.equal(parts.reg_disp, torch.zeros_like(parts.reg_disp))
        outs[weight] = tr.train_step(images, labels, 0)
        grads[weight] = _trainable_grads(model)
    a, b = outs[0.0], outs[1000.0]
    assert a["nonfinite"] == 0 and b["nonfinite"] == 0
    assert set(b) == set(a) | NEW_KEYS and all(b[key] == 0.0 for key in STAGE_INV_KEYS)
    assert b["total"] == a["total"]
    assert set(grads[0.0]) == set(grads[1000.0]) and grads[0.0]
    for key, g0 in grads[0.0].items():
        g1 = grads[1000.0][key]
        if device.type == "cpu":
            assert torch.equal(g0, g1), key
        else:
            assert _amax(g1 - g0) <= 1e-10 * _amax(g0) + 1e-15, key


# ------------------------------------------------------------------ T-I5 / AC 4: w -> -w swaps the terms
@pytest.mark.parametrize("double", [False, True], ids=["float32", "float64"])
def test_negated_velocity_swaps_maps_and_terms(device, double):
    """T-I5 (a): inner_lattice_maps(-w) returns (e(w), s(w)) and the swapped reaches bitwise; stage_inverse_fold(e)
    equals compute_losses' forward fold term (loss_fold, neardet_frac, fold_frac) with reg_disp = e and the same
    form / tau / delta, bitwise."""
    dtype = torch.float64 if double else torch.float32
    n, p, k, m = 2, 3, 5, 3
    k2 = k + 2 * m
    ps, es = (p, k, k, k), (p, k2, k2, k2)
    w = _smooth_lattice_velocity(n, p, k2, 1.5, seed=11, dtype=dtype).to(device)
    s, e, rs, re = STG.inner_lattice_maps(w, ps, es, 1.0, 7, inverse=True)
    s2, e2, rs2, re2 = STG.inner_lattice_maps(-w, ps, es, 1.0, 7, inverse=True)
    assert torch.equal(s2, e) and torch.equal(e2, s) and torch.equal(rs2, re) and torch.equal(re2, rs)
    g = torch.Generator().manual_seed(0)
    n_pts = p * k ** 3
    intensities = torch.rand(n, n_pts, generator=g, dtype=dtype).to(device)
    onehot = torch.softmax(torch.randn(n, n_pts, 3, generator=g, dtype=dtype), -1).to(device)
    for form, tau, delta in (("hinge", 0.05, 0.02), ("hinge", 2.0, 0.02), ("barrier", 0.3, 0.02), ("barrier", 2.0, 0.5)):
        cfg = LossConfig(ncc_window=3, fold_form=form, fold_tau=tau, fold_delta=delta, stage_inv_fold_form=form,
                         stage_inv_fold_tau=tau, stage_inv_fold_delta=delta)
        inv = stage_inverse_fold(e, ps, 1.0, cfg)
        fwd = compute_losses(intensities, onehot, e, ps, 1.0, cfg, reg=DeformationParts(e, e))
        assert torch.equal(inv["loss_stage_inv_fold"], fwd["loss_fold"]), (form, tau)
        assert torch.equal(inv["stage_inv_neardet_frac"], fwd["neardet_frac"]), (form, tau)
        assert torch.equal(inv["stage_inv_fold_frac"], fwd["fold_frac"]), (form, tau)
        if tau == 2.0:
            assert float(inv["loss_stage_inv_fold"]) > 0 and float(inv["stage_inv_neardet_frac"]) == 1.0


@pytest.mark.parametrize("form", ["hinge", "barrier"])
@pytest.mark.parametrize("passes", [1, 2], ids=["single", "v2"])
def test_negated_stage_output_swaps_records(device, passes, form):
    """T-I5 (b): two float64 models that differ only in the sign of the stage output layer, with equal forward and
    inverse fold settings (tau 2.0, barrier delta 0.5: active at every point), swap their train records within
    1e-12 relative (SWAPS); within one run the forward and inverse terms differ (non-vacuity)."""
    n = 3
    images, labels = _labelled_group(n, torch.float64)
    src = _scaled_stage_model("aligned", "cpu", n)
    loss = _inv_loss(form, 10.0, both=True)
    recs = []
    for sign in (1.0, -1.0):
        model = copy.deepcopy(src).to(device=device, dtype=torch.float64)
        with torch.no_grad():
            model.stage.decoder.out.weight.mul_(sign)
            model.stage.decoder.out.bias.mul_(sign)
        recs.append(_stage_trainer(model, device, "stage", passes, lr=0.0, loss=loss).train_step(images, labels, 0))
    a, b = recs
    assert a["nonfinite"] == 0 and b["nonfinite"] == 0
    for fwd_key, inv_key in SWAPS:
        assert _close(a[fwd_key], b[inv_key], 1e-12), (fwd_key, a[fwd_key], b[inv_key])
        assert _close(a[inv_key], b[fwd_key], 1e-12), (inv_key, a[inv_key], b[fwd_key])
    print("\nT-I5 %s %s %s: loss_fold %.10g / loss_stage_inv_fold %.10g (swapped run %.10g / %.10g)" % (
        device.type, form, "V2" if passes == 2 else "single", a["loss_fold"], a["loss_stage_inv_fold"],
        b["loss_fold"], b["loss_stage_inv_fold"]))
    assert a["neardet_frac"] == 1.0 and a["stage_inv_neardet_frac"] == 1.0
    assert abs(a["loss_fold"] - a["loss_stage_inv_fold"]) > 1e-6 * abs(a["loss_fold"])


# ------------------------------------------------------------------ T-I6 / AC 5: float64 gradients
GRAD_CASES = ([("hinge", c, mode, passes) for c in ("aligned", "none") for mode in STG.STAGE_TRAIN_MODES
               for passes in (1, 2)] + [("barrier", "aligned", "stage", passes) for passes in (1, 2)])


@pytest.mark.parametrize("form,context,mode,passes", GRAD_CASES,
                         ids=["%s-%s-%s-%s" % (f, c, m, "v2" if p == 2 else "single") for f, c, m, p in GRAD_CASES])
def test_stage_inverse_gradients_equal_float64_reference(device, form, context, mode, passes, monkeypatch):
    """T-I6: train_step with the term on (weight 10, tau 2.0; stage chunk 1, encoder / squaring / pre-warp
    checkpoints) == the naive float64 reference (compat.checkpoint = identity, stage chunk N) for every trainable
    parameter within 1e-10 relative / 1e-12 absolute; one decode, 14 checkpointed squarings (+7 per tracked coarse
    pass in mode all); the term changes the reference gradient of stage.decoder.out.weight by > 1e-3 of its size."""
    n = 3
    images, labels = _labelled_group(n, torch.float64)
    src = _scaled_stage_model(context, "cpu", n)
    loss = _inv_loss(form, 10.0)
    plain_m, off_m, ck_m = [copy.deepcopy(src).to(device=device, dtype=torch.float64) for _ in range(3)]
    ck_m.encoder.ckpt = True
    plain = _stage_trainer(plain_m, device, mode, passes, chunk=n, fullres_chunk=n, loss=loss)
    off = _stage_trainer(off_m, device, mode, passes, chunk=n, fullres_chunk=n,
                         loss=dataclasses.replace(loss, lambda_stage_inv_fold=0.0))
    ck = _stage_trainer(ck_m, device, mode, passes, chunk=1, fullres_chunk=1, loss=loss)
    real = compat.checkpoint
    monkeypatch.setattr(compat, "checkpoint", lambda fn, *args: fn(*args))
    out_ref = plain.train_step(images, labels, 0)
    off.train_step(images, labels, 0)
    ref, ref_off = _trainable_grads(plain_m), _trainable_grads(off_m)
    calls = []

    def counting(fn, *args):
        calls.append(getattr(fn, "__name__", repr(fn)))
        return real(fn, *args)

    monkeypatch.setattr(compat, "checkpoint", counting)
    out = ck.train_step(images, labels, 0)
    got = _trainable_grads(ck_m)
    assert out["nonfinite"] == 0 and out_ref["nonfinite"] == 0 and out["stage_nonfinite"] == 0
    assert out_ref["loss_stage_inv_fold"] > 0 and out_ref["stage_inv_neardet_frac"] == 1.0
    squares = 14 + (7 * passes if mode == "all" else 0)
    assert calls.count("_decode_args") == n and calls.count("_square") == squares, calls
    assert calls.count("chunk_sum") == (n if context == "aligned" else 0), calls
    assert abs(out["total"] - out_ref["total"]) <= 1e-11 * max(1.0, abs(out_ref["total"]))
    trainable = {k for k, p in ck_m.named_parameters() if p.requires_grad}
    assert set(got) == set(ref) == set(ref_off) == trainable
    key = "stage.decoder.out.weight"
    change = _amax(ref[key] - ref_off[key]) / _amax(ref[key])
    scale = max(_amax(g) for g in ref.values())          # (the centred stage's output bias has a ~0 gradient)
    worst_rel = max(_amax(got[k] - ref[k]) / _amax(ref[k]) for k in ref if _amax(ref[k]) > 1e-8 * scale)
    print("\nT-I6 %s %s %s %s %s: total %.6g (term %.4g), gradient change by the term %.2e, max rel diff %.2e" % (
        device.type, form, context, mode, "V2" if passes == 2 else "single", out_ref["total"],
        out_ref["loss_stage_inv_fold"], change, worst_rel))
    assert change > 1e-3
    for k in ref:
        assert _amax(got[k] - ref[k]) <= 1e-10 * _amax(ref[k]) + 1e-12, k


@pytest.mark.parametrize("mode,passes", [("stage", 1), ("all", 2)], ids=["single_stage", "v2_all"])
def test_stage_inverse_gradients_finite_differences(device, mode, passes):
    """T-I6: central finite differences of the total (with the term: hinge weight 10, tau 2.0) on 3 scalar parameters
    (stage output layer, first stage hidden layer, first feature head), float64, aligned context, within 1e-5."""
    n = 3
    images, labels = _labelled_group(n, torch.float64)
    model = _scaled_stage_model("aligned", "cpu", n).to(device=device, dtype=torch.float64)
    model.encoder.ckpt = True
    tr = _stage_trainer(model, device, mode, passes, chunk=1, fullres_chunk=1, lr=0.0, loss=_inv_loss("hinge", 10.0))
    out = tr.train_step(images, labels, 0)
    assert out["loss_stage_inv_fold"] > 0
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
        print("\nT-I6 FD %s %s %s[%d]: analytic %.10g, central FD %.10g, rel %.2e" % (
            device.type, mode, name, idx, float(g[idx]), fd, rel))
        assert abs(float(g[idx])) > 1e-6 * max(_amax(v) for v in grads.values())
        assert rel <= 1e-5, (name, rel)
    again = tr.train_step(images, labels, 0)["total"]                       # lr 0: parameters unchanged
    assert abs(again - out["total"]) <= 1e-12 * abs(out["total"])


# ------------------------------------------------------------------ T-I7: checkpointed inverse integration
def test_inner_lattice_maps_inverse_checkpoint_gradients(device, monkeypatch):
    """T-I7: gradients of (s, e) through the per-squaring checkpoints == the plain graph within 1e-12 (float64);
    torch.autograd.gradcheck of e on 2 lattices of 7^3 (k 3, margin 2) with 3 squarings. The gradcheck velocity
    keeps every component in (0.3, 0.7) mm, so no sampling position lands on a lattice node or face (the kinks of
    trilinear interpolation) within the finite-difference step."""
    n, p, k, m = 2, 2, 5, 3
    k2 = k + 2 * m
    ps, es = (p, k, k, k), (p, k2, k2, k2)
    w0 = _smooth_lattice_velocity(n, p, k2, 1.5, seed=21).to(device)
    g = torch.Generator().manual_seed(1)
    cot_s = torch.randn((n, p * k ** 3, 3), generator=g, dtype=torch.float64).to(device)
    cot_e = torch.randn((n, p * k ** 3, 3), generator=g, dtype=torch.float64).to(device)
    out = []
    for plain in (False, True):
        if plain:
            monkeypatch.setattr(compat, "checkpoint", lambda fn, *args: fn(*args))
        w = w0.clone().requires_grad_(True)
        s, e, _, _ = STG.inner_lattice_maps(w, ps, es, 1.0, 7, inverse=True)
        ((s * cot_s).sum() + (e * cot_e).sum()).backward()
        out.append((s.detach(), e.detach(), w.grad))
    assert torch.equal(out[0][0], out[1][0]) and torch.equal(out[0][1], out[1][1])
    assert _amax(out[0][2]) > 0 and torch.allclose(out[0][2], out[1][2], rtol=0, atol=1e-12)
    monkeypatch.undo()                                  # gradcheck through the real per-squaring checkpoints
    wg = (0.5 + 0.2 * (2 * torch.rand((1, 2 * 7 ** 3, 3), generator=g, dtype=torch.float64) - 1)).to(device)
    wg.requires_grad_(True)

    def inverse_map(v):
        return STG.inner_lattice_maps(v, (2, 3, 3, 3), (2, 7, 7, 7), 1.0, 3, inverse=True)[1]

    assert torch.autograd.gradcheck(inverse_map, (wg,), eps=1e-6, atol=1e-7, rtol=1e-5,
                                    nondet_tol=0.0 if device.type == "cpu" else 1e-12)


# ------------------------------------------------------------------ T-I8 / AC 6: forward values unchanged
@pytest.mark.parametrize("passes", [1, 2], ids=["single", "v2"])
@pytest.mark.parametrize("double", [False, True], ids=["float32", "float64"])
def test_inverse_term_leaves_forward_values(device, passes, double):
    """T-I8: one train_step at weight 1000 (hinge, tau 2.0: active) vs weight 0: every record key except total,
    grad_norm and the new keys is bitwise equal (cpu float32 / float64; cuda forward values), and total differs by
    1000 x loss_stage_inv_fold within 1e-6 relative."""
    dtype = torch.float64 if double else torch.float32
    n = 3
    images, labels = _labelled_group(n, dtype)
    src = _scaled_stage_model("aligned", "cpu", n)
    outs = {}
    for weight in (0.0, 1000.0):
        model = copy.deepcopy(src).to(device=device, dtype=dtype)
        outs[weight] = _stage_trainer(model, device, "stage", passes, loss=_inv_loss("hinge", weight)).train_step(
            images, labels, 0)
    a, b = outs[0.0], outs[1000.0]
    assert a["nonfinite"] == 0 and b["nonfinite"] == 0
    assert set(b) == set(a) | NEW_KEYS and not (NEW_KEYS & set(a))
    for key, v in a.items():
        if key not in ("total", "grad_norm"):
            assert b[key] == v, (key, v, b[key])
    term = 1000.0 * b["loss_stage_inv_fold"]
    assert b["loss_stage_inv_fold"] > 0 and b["stage_inv_neardet_frac"] == 1.0
    assert abs((b["total"] - a["total"]) - term) <= 1e-6 * max(abs(b["total"]), term)


# ------------------------------------------------------------------ T-I9 / AC 8: opt-in validation keys
@pytest.mark.parametrize("passes", [1, 2], ids=["single", "v2"])
def test_validate_stage_folds_keys(device, rng, passes):
    """T-I9: validate(..., stage_folds=True) adds exactly the 4 STAGE_FOLD_METRICS keys, every other key is bitwise
    the stage_folds=False value; the keys equal a direct computation from StageFields.pair over the atlas mask; a
    zero stage gives 0.0; a model without a stage raises; at max dense |w| ~6 mm the inverse map has near-folds."""
    from tests.test_validate import SHAPE as VSHAPE
    from tests.test_validate import W as VW
    from tests.test_validate import _group as val_images
    from tests.test_validate import _plain_model, _same, _stage_model_val, _val_group
    model = _stage_model_val(device, frozen=True)
    rt = C.CascadeRuntime("recursive", model, passes=2) if passes == 2 else None
    images, labels, _ = val_images(rng, n=3)
    kw = dict(ncc_window=VW, n_classes=5, cascade=rt, subject_pairs=True)
    base = V.validate(model, [_val_group(images, labels, parcels=False)], model.grid, device, **kw)
    ext = V.validate(model, [_val_group(images, labels, parcels=False)], model.grid, device, stage_folds=True, **kw)
    new = {"val/" + m for m in V.STAGE_FOLD_METRICS}
    assert not (new & set(base)) and set(ext) == set(base) | new
    for key, v in base.items():
        assert _same(ext[key], v), (key, v, ext[key])
    img = torch.from_numpy(images)[:, None].to(device)

    def direct(mdl, runtime):
        grid = mdl.grid
        with torch.no_grad():
            sd = V.stage_dense_fields(mdl.eval(), img, grid, device, cascade=runtime, inverses=True)
            sp = torch.tensor(grid.spacing, dtype=torch.float32, device=device)
            mask = (FL.warp_linear(img[:, 0], sd.fwd, grid) > 0).sum(0) * 2 >= 3
            ref = {}
            for name, j in (("stage", 0), ("stage_inv", 1)):
                dets = [FL.jacobian_det_grid(sd.fields.pair(i)[j] / sp) for i in range(3)]
                fold = [FL.folding_pct(d, mask) for d in dets]
                near = [V._pct_below(d, mask, 0.3) for d in dets]
                ref[name + "_fold_pct"], ref[name + "_neardet_pct"] = sum(fold) / 3, sum(near) / 3
        return ref

    ref = direct(model, rt)
    for m in V.STAGE_FOLD_METRICS:
        assert ext["val/" + m] == ref[m], (m, ext["val/" + m], ref[m])
    # zero stage: 0.0
    zero = _stage_model("aligned", vel_std=0.3, out_std=0.0, shape=VSHAPE).to(device).eval()
    zrt = C.CascadeRuntime("recursive", zero, passes=2) if passes == 2 else None
    z = V.validate(zero, [_val_group(images, labels, parcels=False)], zero.grid, device, ncc_window=VW, n_classes=5,
                   cascade=zrt, stage_folds=True)
    assert all(z["val/" + m] == 0.0 for m in V.STAGE_FOLD_METRICS)
    # a model without a stage
    plain = _plain_model("svf_nores", device)
    with pytest.raises(ValueError, match="stage_folds is only for models with an implicit stage"):
        V.validate(plain, [_val_group(images, labels, parcels=False)], plain.grid, device, ncc_window=VW, n_classes=5,
                   stage_folds=True)
    # non-vacuity: a strong stage (max dense |w| ~6 mm) has near-folds in exp(-w)
    with torch.no_grad():
        _scale_out(model, model.encode(img), device, 6.0)
    strong = V.validate(model, [_val_group(images, labels, parcels=False)], model.grid, device, stage_folds=True, **kw)
    sref = direct(model, rt)
    print("\nT-I9 %s %s: stage fold / neardet %.4f / %.4f %%, inverse %.4f / %.4f %% (strong stage: %.4f / %.4f %%, "
          "inverse %.4f / %.4f %%)" % (device.type, "V2" if passes == 2 else "single", ext["val/stage_fold_pct"],
                                       ext["val/stage_neardet_pct"], ext["val/stage_inv_fold_pct"],
                                       ext["val/stage_inv_neardet_pct"], strong["val/stage_fold_pct"],
                                       strong["val/stage_neardet_pct"], strong["val/stage_inv_fold_pct"],
                                       strong["val/stage_inv_neardet_pct"]))
    for m in V.STAGE_FOLD_METRICS:
        assert strong["val/" + m] == sref[m], m
    assert strong["val/stage_inv_neardet_pct"] > 0
    assert math.isfinite(strong["val/stage_inv_fold_pct"])
