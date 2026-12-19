"""Pair-map fold term (inrgroup/pairfold.py, pair-fold design 3-4, 12), part 1.

T1  PairFoldSampler: seeds equal to train's, pairs, voxel-centre lattices, flip mirroring; the
    existing RNG streams (main patches, flips, compute_losses pairs, global RNG) are untouched (AC 1).
T2  Single pass: pair displacements at the lattice points vs compose(inv_j, fwd_i) of the dense
    fields (float32 1e-5 mm, float64 reference 1e-10 mm, sibling evaluator 1e-4 mm); corner rule
    = point-exact for K 1 (AC 2).
T3  Recursive cascade K 2 / 3: vs CascadeRuntime.dense_fields (float32 1e-5 mm) and a float64
    reference (1e-10 mm); negative controls: inverse chain in the wrong order, point-exact
    forward instead of the corner rule (AC 3).
T4  det J at the lattice interior vs the np.gradient rule (float32 1e-4, float64 1e-10, evaluator
    1e-4); the term's penalty, statistics and masked count vs direct formulas (AC 4).
T7  Guards: training-integration checks (single pass, train_forward(with_fields), the term),
    frozen cascades, check_supported rules; T7c return types of the term.

The composition tests use the cascade suite's `_FieldNet` (prescribed smooth ~3 mm velocity
fields, so points leave the grid and border clamping is exercised)."""
import types

import numpy as np
import pytest
import torch

from inrgroup import cascade as C
from inrgroup import fields as FL
from inrgroup import pairfold as PF
from inrgroup import recenter as RC
from inrgroup import svf as SVF
from inrgroup import train as T
from inrgroup.coords import Grid, mm_to_vox, sample_features_points, voxel_center_points
from inrgroup.losses import LossConfig, jacobian_det_patches, pair_index
from inrgroup.sampling import PatchSampler
from tests.test_cascade import (FREQS, N, ODD, SHAPE, _cfg, _compose64, _dense64, _FieldNet, _fields, _group,
                                _leaves_grid, _max, _svf)
from tests.test_coords import _sibling_fields

M, PP, K = 3, 4, 5                 # pairs, patches per pair and patch size of the composition tests
NOFLIP = (False, False, False)


# ------------------------------------------------------------------ helpers
def _net(shape, passes, dtype, device, amp=3.0):
    grid = Grid(shape)
    fields = [_fields(N, shape, 2, amp, FREQS[k], seed=1 + k, dtype=dtype, device=device) for k in range(passes)]
    return grid, _FieldNet(grid, 2, fields)


def _single_records(net, images):
    """(feats, parts, [PassFields]) of one single-pass forward (call under no_grad for _FieldNet)."""
    feats = net.encode(images)
    x = voxel_center_points(net.grid, device=images.device, dtype=images.dtype)[:8]
    parts = net.maps_parts(feats, x)
    return feats, parts, [PF.single_pass_fields(net.deformation, feats, parts)]


def _lattice(grid, device, dtype, step=0, flips=NOFLIP):
    s = PF.PairFoldSampler(grid, M, PP, K, seed=0, fg_mask=None, fg_fraction=0.0)
    i, j = s.pairs(step, N)
    pts, ps = s.lattices(step, flips, device, dtype)
    return i.to(device), j.to(device), pts, ps


def _gather(field, pts, grid):
    """field [X, Y, Z, ...] at the voxel centres pts [L, 3] mm -> [L, ...]."""
    q = torch.round(mm_to_vox(pts, grid)).long()
    return field[q[:, 0], q[:, 1], q[:, 2]]


def _inner(pts_m, ps):
    """Interior lattice points [P' (k - 2)^3, 3] of one pair's lattice pts_m [P' k^3, 3]."""
    return pts_m.reshape(tuple(ps) + (3,))[:, 1:-1, 1:-1, 1:-1].reshape(-1, 3)


def _point_exact(pts, z, i_idx, recs, grid):
    """Forward chain evaluated point-exactly at z (no corner rule): T_i(z) - p."""
    y = z
    for r in reversed(recs):
        y = y + sample_features_points([r.u[i_idx]], (r.factor,), y, grid)
    return y - pts.to(y.dtype)


def _det64(u):
    """det(I + grad u) of [X, Y, Z, 3] by the np.gradient rule, in u's dtype (torch.gradient)."""
    g = [[torch.gradient(u[..., c], dim=a)[0] for a in range(3)] for c in range(3)]
    for c in range(3):
        g[c][c] = g[c][c] + 1.0
    return (g[0][0] * (g[1][1] * g[2][2] - g[1][2] * g[2][1])
            - g[0][1] * (g[1][0] * g[2][2] - g[1][2] * g[2][0])
            + g[0][2] * (g[1][0] * g[2][1] - g[1][1] * g[2][0]))


def _sorted_rows(a):
    a = np.round(a.detach().cpu().double().numpy(), 6)
    return a[np.lexsort(a.T[::-1])]


def _single_case(shape, dtype, device):
    """Single-pass _FieldNet case: lattice pair displacements d and the dense references u_ij
    = compose(inv_j, fwd_i) (float32: dense_maps / invert / compose_mm; float64: _dense64 of
    exp(+-v) and _compose64)."""
    grid, net = _net(shape, 1, dtype, device)
    images, _ = _group(shape, dtype=dtype, device=device)
    with torch.no_grad():
        feats, parts, recs = _single_records(net, images)
        i, j, pts, ps = _lattice(grid, device, dtype)
        d, z = PF.pair_displacements(pts, i, j, recs, grid)
        r = recs[0]
        if dtype == torch.float64:
            fwd = _dense64(r.u, r.factor, grid)
            vbar = SVF.velocity_mean(r.velocity)
            invs = [_dense64(SVF.integrate_svf(-(r.velocity[jj:jj + 1] - vbar), r.spacing, r.steps), r.factor,
                             grid)[0] for jj in j.tolist()]
            refs = [_compose64(invs[m], fwd[int(i[m])]) for m in range(M)]
        else:
            fwd = FL.dense_maps(net, feats, grid, device=device)
            invs = [net.deformation.invert(feats, jj, fwd[jj], None, grid)[0] for jj in j.tolist()]
            refs = [RC.compose_mm(invs[m], fwd[int(i[m])], grid) for m in range(M)]
    return types.SimpleNamespace(grid=grid, net=net, images=images, feats=feats, recs=recs, i=i, j=j, pts=pts,
                                 ps=ps, d=d, z=z, fwd=fwd, invs=invs, refs=refs)


# ------------------------------------------------------------------ T1: sampler
def test_t1_seed_matches_train():
    assert PF.PAIR_STREAM == 3
    for args in [(0, 0, 3), (0, 5, 3), (7, 123, 3), (2 ** 31 - 1, 19999, 3), (3, 4, 1), (3, 4, 2)]:
        assert PF._seed_for(*args) == T._seed_for(*args), args


def test_t1_pairs():
    grid = Grid(SHAPE)
    s = PF.PairFoldSampler(grid, 5, 2, 5, seed=11)
    n = 8
    draws = [s.pairs(step, n) for step in range(30)]
    for step, (i, j) in enumerate(draws):
        i2, j2 = s.pairs(step, n)
        assert torch.equal(i, i2) and torch.equal(j, j2)
        assert i.dtype == torch.long and j.dtype == torch.long and i.device.type == "cpu"
        assert i.shape == (5,) and j.shape == (5,)
        assert len(set(j.tolist())) == 5 and bool((i != j).all())
        assert 0 <= int(i.min()) and int(i.max()) < n and 0 <= int(j.min()) and int(j.max()) < n
    assert len({tuple(j.tolist()) for _, j in draws}) > 1
    assert set(sum((i.tolist() for i, _ in draws), [])) == set(range(n))
    other = PF.PairFoldSampler(grid, 5, 2, 5, seed=12)
    assert any(not torch.equal(other.pairs(step, n)[1], draws[step][1]) for step in range(30))
    i, j = PF.PairFoldSampler(grid, 3, 2, 5, seed=0).pairs(0, 3)              # M = N: j is a permutation
    assert sorted(j.tolist()) == [0, 1, 2] and bool((i != j).all())
    with pytest.raises(ValueError, match="exceeds"):
        s.pairs(0, 4)
    with pytest.raises(ValueError, match="N >= 2"):
        PF.PairFoldSampler(grid, 1, 2, 5, seed=0).pairs(0, 1)


@pytest.mark.parametrize("shape, spacing", [(SHAPE, 1.0), (ODD, 1.0), (ODD, 1.5)], ids=["even", "odd", "odd1.5"])
def test_t1_lattices_voxel_centres_and_flips(device, shape, spacing):
    grid = Grid(shape, spacing)
    fg = torch.zeros(shape, dtype=torch.bool)
    fg[5:15, 6:20, 4:12] = True
    s = PF.PairFoldSampler(grid, 3, 4, 5, seed=2, fg_mask=fg, fg_fraction=0.5)
    pts, ps = s.lattices(3, NOFLIP, device, torch.float32)
    assert ps == (4, 5, 5, 5) and pts.shape == (3, 4 * 125, 3) and pts.dtype == torch.float32
    assert pts.device.type == device.type
    v = pts.double() / spacing + torch.tensor(grid.center(), dtype=torch.float64, device=device)
    assert _max(v - torch.round(v)) <= 1e-6
    hi = torch.tensor([n - 1 for n in shape], dtype=torch.float64, device=device)
    assert bool((v >= -1e-6).all()) and bool((v <= hi + 1e-6).all())
    lat = pts.reshape(3, 4, 5, 5, 5, 3)
    assert _max(lat[:, :, :, :, 1:, 2] - lat[:, :, :, :, :-1, 2] - spacing) <= 1e-6       # FD spacing = grid spacing
    again, _ = s.lattices(3, NOFLIP, device, torch.float64)
    assert torch.equal(again, pts.double())
    other, _ = s.lattices(4, NOFLIP, device, torch.float32)
    assert not torch.equal(other, pts)
    flips = (True, False, True)
    pf, _ = s.lattices(3, flips, device, torch.float32)
    sign = torch.tensor([-1.0, 1.0, -1.0], device=device)
    for m in range(3):
        assert np.array_equal(_sorted_rows(pf[m]), _sorted_rows(pts[m] * sign)), m
    assert not torch.equal(pf, pts)


def test_t1_existing_streams_unchanged(device):
    grid, net = _net(SHAPE, 1, torch.float32, device)
    images, _ = _group(device=device)
    main = PatchSampler(grid, 2, 5, 1.0, None, 0.0, seed=0, align="voxel")

    def snapshot(step):
        flips = T.flip_axes_for_step(0, step, 0.5)
        x, _ = main.sample(step, flips, device)
        pairs = pair_index(N, 2, torch.Generator().manual_seed(T._seed_for(0, step, 2)))
        return flips, x, pairs

    before = [snapshot(step) for step in range(4)]
    state = torch.get_rng_state()
    cfg = LossConfig(lambda_pair_fold=1.0, pair_fold_pairs=2, pair_fold_patches=2, pair_fold_patch_size=5)
    term = PF.PairFoldTerm(grid, cfg, seed=0)
    with torch.no_grad():
        _, _, recs = _single_records(net, images)
        for step in range(4):
            term(images, step, T.flip_axes_for_step(0, step, 0.5), recs)
    assert torch.equal(torch.get_rng_state(), state)
    for (f0, x0, p0), (f1, x1, p1) in zip(before, [snapshot(step) for step in range(4)]):
        assert f0 == f1 and torch.equal(x0, x1) and torch.equal(p0[0], p1[0]) and torch.equal(p0[1], p1[1])


# ------------------------------------------------------------------ T2: single-pass composition
@pytest.mark.parametrize("shape", [SHAPE, ODD], ids=["even", "odd"])
def test_t2_single_pass_equals_dense(device, shape):
    c = _single_case(shape, torch.float32, device)
    err = max(_max(c.d[m] - _gather(c.refs[m], c.pts[m], c.grid)) for m in range(M))
    print("\nT2 %s %s f32: lattice vs compose(inv_j, fwd_i) %.2e mm (max |u_ij| %.2f)" % (
        device.type, shape, err, max(_max(r) for r in c.refs)))
    assert c.d.dtype == torch.float32 and c.d.shape == c.pts.shape and c.z.shape == c.pts.shape
    assert _leaves_grid(c.fwd, c.grid) and _max(c.fwd) > 2.0
    assert err <= 1e-5


@pytest.mark.parametrize("shape", [SHAPE, ODD], ids=["even", "odd"])
def test_t2_single_pass_float64(device, shape):
    c = _single_case(shape, torch.float64, device)
    err = max(_max(c.d[m] - _gather(c.refs[m], c.pts[m], c.grid)) for m in range(M))
    with torch.no_grad():
        pe = _point_exact(c.pts, c.z, c.i, c.recs, c.grid)
    gap = _max(pe - c.d)
    print("\nT2 %s %s f64: lattice vs reference %.2e mm, corner rule vs point-exact %.2e mm" % (
        device.type, shape, err, gap))
    assert c.d.dtype == torch.float64 and _leaves_grid(c.fwd, c.grid)
    assert err <= 1e-10
    assert gap <= 1e-10


def test_t2_t4_match_evaluator(device):
    sib = _sibling_fields()
    if sib is None:
        pytest.skip("sibling evaluator (brain-group-rad/evaluation/fields.py) not found")
    c = _single_case(SHAPE, torch.float32, device)
    s = float(c.grid.spacing[0])
    det = jacobian_det_patches(c.d, c.ps, s)
    e_u = e_det = 0.0
    for m in range(M):
        u = torch.from_numpy(sib.compose(c.invs[m].cpu().numpy() / s, c.fwd[int(c.i[m])].cpu().numpy() / s))
        u = u.to(device)
        e_u = max(e_u, _max(c.d[m] - _gather(u, c.pts[m], c.grid) * s))
        jd = torch.from_numpy(sib.jacobian_det(u.cpu().numpy())).to(device)
        e_det = max(e_det, _max(det[m].reshape(-1) - _gather(jd, _inner(c.pts[m], c.ps), c.grid)))
    print("\nT2/T4 %s evaluator: pair displacement %.2e mm, det %.2e" % (device.type, e_u, e_det))
    assert e_u <= 1e-4 and e_det <= 1e-4


# ------------------------------------------------------------------ T3: recursive composition
@pytest.mark.parametrize("shape", [SHAPE, ODD], ids=["even", "odd"])
@pytest.mark.parametrize("passes", [2, 3])
def test_t3_recursive_equals_dense(device, shape, passes):
    grid, net = _net(shape, passes, torch.float32, device)
    images, _ = _group(shape, device=device)
    rt = C.CascadeRuntime("recursive", net, passes=passes, recursive_grad="full", fullres_chunk=2)
    x = voxel_center_points(grid, device=device)[:16]
    with torch.no_grad():
        out = rt.train_forward(images, x, amp=False, with_fields=True)
        recs = out[4]
        i, j, pts, _ = _lattice(grid, device, torch.float32)
        d, _ = PF.pair_displacements(pts, i, j, recs, grid)
    net.calls = 0
    dense = rt.dense_fields(images, inverses=True)
    err = 0.0
    for m in range(M):
        u = RC.compose_mm(dense.inv[int(j[m])], dense.fwd[int(i[m])], grid)
        err = max(err, _max(d[m] - _gather(u, pts[m], grid)))
    print("\nT3 %s %s K=%d f32: lattice vs dense_fields compose(inv_j, fwd_i) %.2e mm" % (
        device.type, shape, passes, err))
    assert len(out) == 5 and len(recs) == passes and out[1].coarse_disp is recs[-1].u
    assert all(isinstance(r, PF.PassFields) and r.deformation is net.deformation for r in recs)
    assert _leaves_grid(dense.fwd, grid)
    # K 3: both float32 pipelines lie 2e-5 - 5e-5 mm from the float64 lattice evaluation of the same
    # per-pass fields (float32 scaling and squaring of three ~3 mm passes, forward and inverse); they
    # agree with each other to ~2e-5 mm. Exactness is the float64 test below (1e-10 mm).
    assert err <= (1e-5 if passes == 2 else 3e-5)


@pytest.mark.parametrize("shape", [SHAPE, ODD], ids=["even", "odd"])
@pytest.mark.parametrize("passes", [2, 3])
def test_t3_recursive_float64_and_controls(device, shape, passes):
    grid, net = _net(shape, passes, torch.float64, device)
    images, _ = _group(shape, dtype=torch.float64, device=device)
    rt = C.CascadeRuntime("recursive", net, passes=passes, recursive_grad="full", fullres_chunk=2)
    x = voxel_center_points(grid, device=device, dtype=torch.float64)[:16]
    with torch.no_grad():
        recs = rt.train_forward(images, x, amp=False, with_fields=True)[4]
        i, j, pts, _ = _lattice(grid, device, torch.float64)
        d, z = PF.pair_displacements(pts, i, j, recs, grid)
        pe = _point_exact(pts, z, i, recs, grid)
        ds = [_dense64(r.u, r.factor, grid) for r in recs]
        es = [_dense64(SVF.integrate_svf(-(r.velocity - SVF.velocity_mean(r.velocity)), r.spacing, r.steps),
                       r.factor, grid) for r in recs]
        fwd = ds[-1]                                   # exact association, pass K first
        for k in range(passes - 2, -1, -1):
            fwd = _compose64(fwd, ds[k])
        inv = es[0]                                    # incremental, pass 1 first
        for k in range(1, passes):
            inv = _compose64(inv, es[k])
        wrong = es[-1]                                 # negative control: inverse chain pass K first
        for k in range(passes - 2, -1, -1):
            wrong = _compose64(wrong, es[k])
        err = gap_order = gap_pe = 0.0
        for m in range(M):
            jj, ii = int(j[m]), int(i[m])
            ref = _gather(_compose64(inv[jj], fwd[ii]), pts[m], grid)
            err = max(err, _max(d[m] - ref))
            gap_order = max(gap_order, _max(d[m] - _gather(_compose64(wrong[jj], fwd[ii]), pts[m], grid)))
            gap_pe = max(gap_pe, _max(pe[m] - ref))
    print("\nT3 %s %s K=%d f64: lattice vs reference %.2e mm; controls: wrong inverse order %.3f mm, "
          "point-exact forward %.2e mm" % (device.type, shape, passes, err, gap_order, gap_pe))
    assert d.dtype == torch.float64 and _leaves_grid(fwd, grid)
    assert err <= 1e-10
    assert gap_order > 1e-3
    assert gap_pe > 1e-4


# ------------------------------------------------------------------ T4: det and penalty
@pytest.mark.parametrize("shape", [SHAPE, ODD], ids=["even", "odd"])
def test_t4_lattice_det(device, shape):
    c32 = _single_case(shape, torch.float32, device)
    c64 = _single_case(shape, torch.float64, device)
    s = float(c32.grid.spacing[0])
    e32 = e64 = 0.0
    lo = float("inf")
    for c, rule in ((c32, lambda u: FL.jacobian_det_grid(u / s)), (c64, _det64)):
        det = jacobian_det_patches(c.d, c.ps, s)
        assert det.shape == (M, PP, K - 2, K - 2, K - 2) and det.dtype == c.d.dtype
        for m in range(M):
            ref = _gather(rule(c.refs[m]), _inner(c.pts[m], c.ps), c.grid)
            e = _max(det[m].reshape(-1) - ref)
            if c is c32:
                e32 = max(e32, e)
            else:
                e64 = max(e64, e)
        lo = min(lo, float(det.min()))
    print("\nT4 %s %s: lattice det vs np.gradient rule f32 %.2e, f64 %.2e (min det %.3f)" % (
        device.type, shape, e32, e64, lo))
    assert e32 <= 1e-4 and e64 <= 1e-10


def _direct_penalty(det, form, tau, delta):
    d = det.detach().cpu().double().numpy()
    if form == "hinge":
        return np.maximum(tau - d, 0.0)
    out = np.where(d >= delta, np.log(tau / np.maximum(d, delta)), np.log(tau / delta) + (delta - d) / delta)
    return np.where(d >= tau, 0.0, out)


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64], ids=["f32", "f64"])
@pytest.mark.parametrize("form, tau, delta, flips", [("hinge", 1.0, 0.02, NOFLIP),
                                                     ("barrier", 1.0, 0.5, (True, False, True))])
def test_t4_penalty_and_stats(device, dtype, form, tau, delta, flips):
    grid, net = _net(SHAPE, 1, dtype, device)
    images, _ = _group(dtype=dtype, device=device)
    dims = [2 + a for a in range(3) if flips[a]]
    images = torch.flip(images, dims) if dims else images
    fg = (images[:, 0] > 0).any(0)
    cfg = LossConfig(lambda_pair_fold=1.0, pair_fold_form=form, pair_fold_tau=tau, pair_fold_delta=delta,
                     pair_fold_pairs=M, pair_fold_patches=8, pair_fold_patch_size=K, pair_fold_chunk=2)
    term = PF.PairFoldTerm(grid, cfg, seed=0, fg_mask=fg, fg_fraction=1.0)
    step = 5
    with torch.no_grad():
        _, _, recs = _single_records(net, images)
        out = term(images, step, flips, recs)
        i, j = term.sampler.pairs(step, N)
        pts, ps = term.sampler.lattices(step, flips, device, dtype)
        d, z = PF.pair_displacements(pts, i.to(device), j.to(device), recs, grid)
        det = jacobian_det_patches(d, ps, 1.0).reshape(M, -1)
        det_inv = jacobian_det_patches(z - pts, ps, 1.0).reshape(M, -1)
        mask = torch.stack([_gather(images[int(j[m]), 0], _inner(pts[m], ps), grid) > 0 for m in range(M)])
    mk = mask.cpu().numpy()
    count = int(mk.sum())
    pen = _direct_penalty(det, form, tau, delta)
    ref = pen[mk].sum() / count
    dd, di = det.cpu().double().numpy(), det_inv.cpu().double().numpy()
    logs = np.log(dd[mk & (dd > 0)])
    got = {k: float(v) for k, v in out.items()}
    print("\nT4 %s %s %s: loss %.10g vs direct %.10g, %d det points, fold frac %.4f, neardet %.3f" % (
        device.type, dtype, form, got["loss_pair_fold"], ref, count, got["pair_fold_frac"],
        got["pair_neardet_frac"]))
    assert count >= 50 and got["pair_det_points"] == count
    assert ref > 0 and abs(got["loss_pair_fold"] - ref) <= 1e-6 * ref
    assert got["pair_fold_frac"] == pytest.approx(float((mk & (dd <= 0)).sum()) / count, abs=1e-6)
    assert got["pair_neardet_frac"] == pytest.approx(float((mk & (dd <= tau)).sum()) / count, abs=1e-6)
    assert got["pair_inv_fold_frac"] == pytest.approx(float((mk & (di <= 0)).sum()) / count, abs=1e-6)
    assert got["pair_logdet_std"] == pytest.approx(float(logs.std()), rel=1e-5, abs=1e-7)


# ------------------------------------------------------------------ T7: guards and return types
def test_t7c_return_types(device):
    model = _svf(vel_std=0.5).to(device)
    images, _ = _group(device=device)
    fg = (images[:, 0] > 0).any(0)
    cfg = LossConfig(lambda_pair_fold=1.0, pair_fold_pairs=3, pair_fold_patches=8, pair_fold_patch_size=5)
    term = PF.PairFoldTerm(model.grid, cfg, seed=0, fg_mask=fg, fg_fraction=1.0)
    feats = model.encode(images)
    x, _ = PatchSampler(model.grid, 2, 5, 1.0, None, 0.0, seed=0).sample(0, device=device)
    parts = model.maps_parts(feats, x)
    recs = [PF.single_pass_fields(model.deformation, feats, parts)]
    assert recs[0].u is parts.coarse_disp and recs[0].velocity is feats.velocity
    out = term(images, 0, NOFLIP, recs)
    assert tuple(out) == PF.KEYS
    for key, v in out.items():
        assert torch.is_tensor(v) and v.dim() == 0 and v.device == images.device, key
        assert v.requires_grad == (key == "loss_pair_fold"), key
    assert float(out["pair_det_points"]) > 0 and float(out["loss_pair_fold"].detach()) >= 0
    out["loss_pair_fold"].backward()
    g = model.encoder.vel_head.conv.weight.grad
    assert g is not None and bool(torch.isfinite(g).all())


@pytest.mark.parametrize("setting", [dict(grid="fine"), dict(steps=5)], ids=["fine", "steps5"])
def test_t7_integration_guards(device, setting):
    grid, net = _net(SHAPE, 2, torch.float32, device)
    images, _ = _group(device=device)
    dfm = net.deformation
    cfg = LossConfig(lambda_pair_fold=1.0, pair_fold_pairs=2, pair_fold_patches=2, pair_fold_patch_size=5)
    term = PF.PairFoldTerm(grid, cfg, seed=0)
    rt = C.CascadeRuntime("recursive", net, passes=2, recursive_grad="full", fullres_chunk=2)
    x = voxel_center_points(grid, device=device)[:16]
    with torch.no_grad():
        feats, parts, recs = _single_records(net, images)
        assert len(rt.train_forward(images, x, amp=False)) == 4
        crecs = rt.train_forward(images, x, amp=False, with_fields=True)[4]
        term(images, 0, NOFLIP, recs)
        term(images, 0, NOFLIP, crecs)
        dfm.set_integration(**setting)
        with pytest.raises(ValueError, match="training integration"):
            PF.single_pass_fields(dfm, feats, parts)
        with pytest.raises(ValueError, match="training integration"):
            rt.train_forward(images, x, amp=False, with_fields=True)
        for r in (recs, crecs):
            with pytest.raises(ValueError, match="training integration"):
                term(images, 0, NOFLIP, r)
        dfm.set_integration()
        term(images, 0, NOFLIP, recs)


def test_t7_frozen_with_fields_rejected(device):
    grid = Grid(SHAPE)
    images, _ = _group(device=device)
    s1 = _FieldNet(grid, 2, [_fields(N, SHAPE, 2, 3.0, FREQS[0], seed=1, device=device)])
    s2 = _FieldNet(grid, 2, [_fields(N, SHAPE, 2, 3.0, FREQS[1], seed=2, device=device)])
    rt = C.CascadeRuntime("frozen", s2, frozen=C.FrozenStage(s1))
    x = voxel_center_points(grid, device=device)[:16]
    with torch.no_grad():
        with pytest.raises(C.CascadeError, match="with_fields"):
            rt.train_forward(images, x, amp=False, with_fields=True)
        assert len(rt.train_forward(images, x, amp=False)) == 4


def test_t7_check_supported():
    base = _cfg()
    PF.check_supported(base, "none")
    PF.check_supported(base, "recursive", loss_cfg=LossConfig(pair_fold_pairs=3, pair_fold_patch_size=24),
                       group_size=3)

    def ns(**kw):
        d = base.to_dict()
        d.update(kw)
        return types.SimpleNamespace(**d)

    cases = [(ns(deformation="centered_disp"), "none", None, None, "svf_coarse"),
             (ns(svf_residual=True), "none", None, None, "without a residual"),
             (ns(svf_steps=0), "none", None, None, "svf-steps"),
             (ns(svf_factor=1), "recursive", None, None, "svf-factor"),
             (base, "frozen", None, None, "frozen"),
             (base, "bogus", None, None, "none or recursive"),
             (ns(spacing=(1.0, 1.5, 1.0)), "none", None, None, "isotropic"),
             (ns(grid_shape=(1, 28, 24)), "none", None, None, "axis"),
             (base, "none", LossConfig(pair_fold_patch_size=25), None, "does not fit"),
             (base, "recursive", LossConfig(pair_fold_pairs=4), 3, "exceeds")]
    for cfg, mode, loss_cfg, n, match in cases:
        with pytest.raises(ValueError, match=match):
            PF.check_supported(cfg, mode, loss_cfg=loss_cfg, group_size=n)
