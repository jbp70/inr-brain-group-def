"""Composed stage fold term (inrgroup/stagefold.py, stage-composed-fold design 1.4, 12).

T-C1  Pairs (stream 4) and target lattices (voxel centres, centre rule, flips), existing RNG streams untouched,
      zero coarse model + zero stage: z == pts, coverage 1 (AC 1).
T-C2  The corner rule on the enlarged lattices vs `fields._sample_border` of the dense 1 mm exp(+-W) (AC 2).
T-C3  Training composed maps (`Trainer._stage_maps` + `composed_displacements`) vs the dense composed fields of
      `validate.stage_dense_fields` (the fields predict exports: tests/test_export.py::
      test_predict_cli_stage_composition pins them to compose_mm(s, d) / compose_mm(inv_c, e)) (AC 3).
T-C4  The same against the sibling evaluator's numpy compose / jacobian_det (AC 4).
T-C5  Float64 exactness against a test-local dense float64 pipeline (stage steps 3 = margin 3) (AC 5).
T-C6  Zero stage = pairfold's coarse-only pair map / inverse on the same pairs and lattices; a smooth coarse model
      at weight 1000 = weight 0 (AC 6).
T-C7  Float64 gradients: checkpointed vs plain, vs autograd through the dense reference, finite differences (AC 7).
T-C8  Forward values unchanged at weight > 0, both stage terms together (AC 8).
T-C9  No second decode / coarse forward; call counts, return types (AC 9).
T-C10 Behaviour: 30 steps lower the fixed-sample penalty, fold and near-fold fractions (cpu) (AC 10).

Models with random non-zero stage weights come from the helpers of tests/test_stage.py (n_freqs 2, a stage
output layer scaled to max dense |w| ~1 mm). The phantom group has little foreground, so the trainers here put
their patch centres in the union foreground of the group (fg_fraction 1) with patches of 9^3 (a usable 9^3
block at guard 3 for the 5^3 target lattices)."""
import copy
import dataclasses
import math

import pytest
import torch

from inrgroup import cascade as C
from inrgroup import compat
from inrgroup import fields as FL
from inrgroup import pairfold as PF
from inrgroup import recenter as RC
from inrgroup import stage as STG
from inrgroup import stagefold as SF
from inrgroup import svf as SVF
from inrgroup import train as T
from inrgroup import validate as V
from inrgroup.coords import Grid, mm_to_vox, vox_to_mm, voxel_center_points
from inrgroup.deformation import SVFCoarse
from inrgroup.losses import LossConfig, fold_elementwise, jacobian_det_patches, pair_index
from inrgroup.sampling import PatchSampler
from tests.test_cascade import _compose64, _dense64, _svf
from tests.test_coords import _sibling_fields
from tests.test_pairfold import _det64
from tests.test_stage import (LOSS_ST, N_CLASSES, _amax, _field, _labelled_group, _scaled_stage_model, _stage_model,
                              _trainable_grads)
from tests.test_stage_inverse import _at, _hand_lattices, _sampler_lattices, _vox

N = 3
K_TPL = 9                 # template patch side: a usable 9^3 block at guard 3 (margin 3)
PATCHES = 8
NOFLIP = (False, False, False)
FLIP = (True, False, True)
SIM = dict(lambda_dice_tmpl=1e-6, lambda_dice_pair=1e-6, lambda_ncc_tmpl=1e-6, lambda_ncc_pair=1e-6)
INV_STATS = ("stage_inv_reach_mm", "stage_inv_reach_over_frac")
NEW_KEYS = set(SF.KEYS) | set(INV_STATS)
# tau 5.0 (pairfold's T5 value): the composed maps of the random test models reach det J > 2 at 15-25 % of the
# counted points (> 5 at 1-7 %), so the design's tau 2.0 would leave many points inactive; with 5.0 more than
# 90 % of the counted points are active (asserted > 0.5, pairfold's activity rule)
TAU_ACTIVE = 5.0
FORMS = {"hinge": dict(stage_composed_fold_form="hinge", stage_composed_fold_tau=TAU_ACTIVE),
         "barrier": dict(stage_composed_fold_form="barrier", stage_composed_fold_tau=TAU_ACTIVE,
                         stage_composed_fold_delta=0.5)}


# ------------------------------------------------------------------ helpers
def _cf_loss(weight=1.0, base=LOSS_ST, **kw):
    """``base`` plus the composed term on M = N pairs in chunks of 2 (defaults otherwise: pair map, hinge 0.05,
    5^3 target lattices, guard 3)."""
    d = dict(lambda_stage_composed_fold=weight, stage_composed_fold_pairs=N, stage_composed_fold_chunk=2)
    d.update(kw)
    return dataclasses.replace(base, **d)


def _cf_trainer(model, device, images, loss, passes=1, chunk=1, fullres_chunk=4, lr=1e-3, patches=PATCHES, k=K_TPL,
                margin=3):
    """Trainer of a stage model in mode stage (the coarse model frozen) as tests/test_stage.py `_stage_trainer`,
    with ``patches`` voxel-aligned patches of k^3 centred in the union foreground of ``images`` (fg_fraction 1),
    the margin, no flips, single pass or a recursive cascade of ``passes``."""
    model.freeze_coarse()
    fg = (images[:, 0] > 0).any(0).cpu()
    sampler = PatchSampler(model.grid, patches, k, 1.0, fg, 1.0, seed=0, align="voxel", margin=margin)
    rt = None
    if passes > 1:
        rt = C.CascadeRuntime("recursive", model, passes=passes, recursive_grad="full", fullres_chunk=fullres_chunk,
                              lambda_smooth_coarse=loss.lambda_smooth_coarse)
    cmask = torch.ones((1, 1) + tuple(model.deformation.coarse_grid_shape), dtype=torch.bool, device=device)
    return T.Trainer(model, loss, sampler, device, lr=lr, warmup=0, steps=1000, clip=0.0, amp=False, seed=0,
                     flip_prob=0.0, n_classes=N_CLASSES, coarse_mask=cmask, cascade=rt,
                     stage_cfg=STG.StageTrainConfig(train="stage", margin=margin, chunk=chunk))


def _flip(images, flips):
    dims = [2 + a for a in range(3) if flips[a]]
    return torch.flip(images, dims) if dims else images


def _step(tr, images, step=0, flips=NOFLIP):
    """(x, patch_shape, parts, stats) of Trainer._stage_maps in eval mode without grad."""
    tr.model.eval()
    with torch.no_grad():
        x, ps, _, parts, _, stats = tr._stage_maps(images, step, flips)
    return x, ps, parts, stats


def _coarse(model, rt, images, grad=False):
    """(feats1, us, records) of a stage model's coarse part as Trainer._stage_maps builds them in mode stage."""
    with torch.set_grad_enabled(grad):
        if rt is None:
            feats1 = model.encode(images)
            with torch.no_grad():
                u = model.deformation.coarse(feats1, images.device)
                rec = SF.pass_record(model.deformation, feats1, u)
            return feats1, [u], [rec]
        feats1, us, _, _, recs = rt.stage_coarse(images, False, True, keep_fields=True)
        return feats1, us, recs


def _composed(tr, ctx):
    return SF.composed_displacements(ctx.pts, ctx.z, ctx.i_idx, ctx.j_idx, ctx.s_enl, ctx.e_enl, ctx.us, ctx.factor,
                                     ctx.blocks, tr.model.grid, tr.composed_fold.map)


def _tshape(ctx, tr):
    k = tr.composed_fold.k_s
    return (int(ctx.blocks.patches), k, k, k)


def _interior(pts_m, tshape):
    """Interior points [P (k_s - 2)^3, 3] of one pair's lattices pts_m [P k_s^3, 3]."""
    return pts_m.reshape(tuple(tshape) + (3,))[:, 1:-1, 1:-1, 1:-1].reshape(-1, 3)


def _det_counted(d, valid, ctx, tshape):
    det = jacobian_det_patches(d, tshape, 1.0)
    return det, SF.stencil_valid(valid, tshape) & ctx.mask


def _dense_errors(ctx, d, valid, counted, det, tshape, fwd, inv, map_name, grid, compose, det_rule):
    """(max |d - u_ij| over the valid points, max |det - det J(u_ij)| over the counted det points) for dense fields
    fwd / inv [N, X, Y, Z, 3] mm; ``compose`` / ``det_rule`` the dense composition / Jacobian rule."""
    e_d = e_det = 0.0
    for m in range(int(ctx.pts.shape[0])):
        i, j = int(ctx.i_idx[m]), int(ctx.j_idx[m])
        u = compose(inv[j], fwd[i]) if map_name == "pair" else inv[j]
        v = valid[m]
        if bool(v.any()):
            e_d = max(e_d, _amax(d[m][v] - _at(u, _vox(ctx.pts[m], grid))[v]))
        c = counted[m].reshape(-1)
        if bool(c.any()):
            ref = _at(det_rule(u), _vox(_interior(ctx.pts[m], tshape), grid))
            e_det = max(e_det, _amax(det[m].reshape(-1)[c] - ref[c]))
    return e_d, e_det


def _dense64_maps(model, rt, images, grad=False):
    """Test-local dense pipeline (AC 5) of a stage model in its own dtype: w from ImplicitStage.lattice_velocity at
    every voxel centre (the one decode formula), exp(+-w) by svf.integrate_svf on the whole grid, the coarse
    fields / inverses at the voxel centres (`_dense64` of u_k and of exp(-(v_k - vbar_k))) and `_compose64` in the
    dense association: fwd_i = (((s_i o d_K) ...) o d_1), inv_j = (inv_c,j o e_j), inv_c pass 1 first. Returns
    (fwd, inv) [N, X, Y, Z, 3] mm (with grad into the stage when ``grad``)."""
    grid = model.grid
    feats1, us, recs = _coarse(model, rt, images, grad=grad)
    factor = model.deformation._int_factor()
    with torch.set_grad_enabled(grad):
        x_all = voxel_center_points(grid, device=images.device, dtype=us[-1].dtype)
        _, w = model.stage.lattice_velocity(feats1, us, factor, x_all, N)
        wv = w.reshape((N,) + grid.shape + (3,)).permute(0, 4, 1, 2, 3)
        s = SVF.integrate_svf(wv, grid.spacing, model.stage.steps).permute(0, 2, 3, 4, 1)
        e = SVF.integrate_svf(-wv, grid.spacing, model.stage.steps).permute(0, 2, 3, 4, 1)
        with torch.no_grad():
            ds = [_dense64(u, factor, grid) for u in us]
            es = [_dense64(SVF.integrate_svf(-(r.velocity - r.vbar), r.spacing, r.steps), r.factor, grid) for r in recs]
            inv_c = es[0]
            for k in range(1, len(es)):
                inv_c = _compose64(inv_c, es[k])
        fwd = s
        for dk in reversed(ds):
            fwd = _compose64(fwd, dk)
        inv = _compose64(inv_c, e)
    return fwd, inv


# ------------------------------------------------------------------ T-C1 / AC 1: pairs, lattices, streams
def test_draw_pairs():
    """T-C1: deterministic per (seed, step), M distinct targets, sources i != j, seed stream 4 (= train's seed
    rule), different from pairfold's stream 3; rejections."""
    assert SF.STAGE_PAIR_STREAM == 4 and SF.MAPS == ("pair", "inverse")
    assert SF.KEYS == ("loss_stage_composed_fold", "stage_composed_fold_frac", "stage_composed_neardet_frac",
                       "stage_composed_inv_fold_frac", "stage_composed_coverage", "stage_composed_det_points")
    for args in [(0, 0, 4), (0, 5, 4), (7, 123, 4), (2 ** 31 - 1, 19999, 4)]:
        assert PF._seed_for(*args) == T._seed_for(*args), args
    n, m = 8, 5
    draws = [SF.draw_pairs(11, step, n, m) for step in range(30)]
    pf = PF.PairFoldSampler(Grid((24, 28, 24)), m, 2, 5, seed=11)
    for step, (i, j) in enumerate(draws):
        i2, j2 = SF.draw_pairs(11, step, n, m)
        assert torch.equal(i, i2) and torch.equal(j, j2)
        assert i.dtype == torch.long and j.dtype == torch.long and i.device.type == "cpu" and i.shape == (m,)
        assert len(set(j.tolist())) == m and bool((i != j).all())
        assert 0 <= int(i.min()) and int(i.max()) < n and 0 <= int(j.min()) and int(j.max()) < n
        g = torch.Generator().manual_seed(T._seed_for(11, step, 4))
        jr = torch.randperm(n, generator=g)[:m]
        ir = (jr + 1 + torch.randint(0, n - 1, (m,), generator=g)) % n
        assert torch.equal(i, ir) and torch.equal(j, jr)
    assert any(not torch.equal(pf.pairs(step, n)[1], draws[step][1]) for step in range(30))
    assert len({tuple(j.tolist()) for _, j in draws}) > 1
    assert any(not torch.equal(SF.draw_pairs(12, step, n, m)[1], draws[step][1]) for step in range(30))
    i, j = SF.draw_pairs(0, 0, 3, 3)                                     # M = N: j is a permutation
    assert sorted(j.tolist()) == [0, 1, 2] and bool((i != j).all())
    with pytest.raises(ValueError, match="exceeds the group size"):
        SF.draw_pairs(0, 0, 3, 4)
    with pytest.raises(ValueError, match="N >= 2"):
        SF.draw_pairs(0, 0, 1, 1)


@pytest.mark.parametrize("passes", [1, 2], ids=["single", "v2"])
def test_target_lattices_and_streams(device, passes):
    """T-C1: every target lattice point is a voxel centre inside the grid, each lattice is centred within 0.5 voxel
    of phi_j(c_g) per axis unless clamped at the border and increases along every axis (also in a flipped step);
    the main sampler's points, the flips, the compute_losses pairs and the global RNG are those of the term off."""
    images, _ = _labelled_group(N)
    images = images.to(device)
    src = _scaled_stage_model("aligned", device, N)
    for flips in (NOFLIP, FLIP):
        imgs = _flip(images, flips)
        off = _cf_trainer(copy.deepcopy(src), device, imgs, LOSS_ST, passes)
        on = _cf_trainer(copy.deepcopy(src), device, imgs, _cf_loss(), passes)
        before = (T.flip_axes_for_step(0, 3, 0.5), pair_index(N, 2, torch.Generator().manual_seed(T._seed_for(0, 3, 2))))
        state = torch.get_rng_state()
        x0, _, parts0, _ = _step(off, imgs, 3, flips)
        x, ps, parts, _ = _step(on, imgs, 3, flips)
        with torch.no_grad():
            out = on.composed_fold(parts.stage_ctx)
        assert torch.equal(torch.get_rng_state(), state)
        after = (T.flip_axes_for_step(0, 3, 0.5), pair_index(N, 2, torch.Generator().manual_seed(T._seed_for(0, 3, 2))))
        assert before[0] == after[0] and all(torch.equal(a, b) for a, b in zip(before[1], after[1]))
        assert torch.equal(x, x0) and torch.equal(parts.maps, parts0.maps) and parts0.stage_ctx is None
        ctx = parts.stage_ctx
        grid = on.model.grid
        k_s = on.composed_fold.k_s
        i_ref, j_ref = SF.draw_pairs(0, 3, N, N)
        assert torch.equal(ctx.i_idx.cpu(), i_ref) and torch.equal(ctx.j_idx.cpu(), j_ref)
        assert ctx.pts.shape == (N, ps[0] * k_s ** 3, 3) and ctx.z.shape == ctx.pts.shape
        assert ctx.mask.shape == (N, ps[0], k_s - 2, k_s - 2, k_s - 2) and ctx.mask.dtype == torch.bool
        q = mm_to_vox(ctx.pts.double(), grid)
        assert _amax(q - torch.round(q)) <= 1e-6
        hi = torch.tensor([n - 1 for n in grid.shape], dtype=torch.float64, device=q.device)
        assert bool((q >= -1e-6).all()) and bool((q <= hi + 1e-6).all())
        lat = q.reshape(N, ps[0], k_s, k_s, k_s, 3)
        for a in range(3):                                         # increasing along every axis, 1 voxel apart
            step_a = lat.narrow(2 + a, 1, k_s - 1) - lat.narrow(2 + a, 0, k_s - 1)
            assert _amax(step_a[..., a] - 1.0) <= 1e-6 and _amax(step_a[..., [b for b in range(3) if b != a]]) <= 1e-6
        blocks = SF.template_blocks(x, ps, on.sampler.enl_shape, grid, 3)
        us = ctx.us
        a_mm = STG.chain_points_from(us, ctx.factor, blocks.centres.to(device=device, dtype=us[-1].dtype)[None].expand(
            N, -1, -1), grid)[ctx.j_idx]
        qa = mm_to_vox(a_mm.double(), grid)
        centre = lat.mean(dim=(2, 3, 4))
        first = lat[:, :, 0, 0, 0]
        top = torch.tensor([n - k_s for n in grid.shape], dtype=torch.float64, device=q.device)
        clamped = (first <= 1e-6) | (first >= top - 1e-6)
        dev = (centre - qa).abs()
        assert bool((dev[~clamped] <= 0.5 + 1e-6).all()), float(dev[~clamped].max())
        assert float(out["stage_composed_det_points"]) >= 50
        print("\nT-C1 %s %s flips %s: centre deviation max %.3f voxel (%d clamped axes), coverage %.3f" % (
            device.type, "V2" if passes == 2 else "single", flips, float(dev[~clamped].max()), int(clamped.sum()),
            float(out["stage_composed_coverage"])))


def test_zero_coarse_zero_stage_identity(device):
    """T-C1: a zero coarse velocity and a zero stage give z == pts exactly, the identity map (det 1) and coverage 1."""
    images, _ = _labelled_group(N)
    images = images.to(device)
    model = _stage_model("aligned", vel_std=0.0, out_std=0.0).to(device)
    for map_name in ("pair", "inverse"):
        tr = _cf_trainer(model, device, images, _cf_loss(stage_composed_fold_map=map_name))
        _, _, parts, _ = _step(tr, images)
        ctx = parts.stage_ctx
        assert torch.equal(ctx.z, ctx.pts)
        with torch.no_grad():
            d, d_inv, valid = _composed(tr, ctx)
            out = tr.composed_fold(ctx)
        assert bool(valid.all()) and _amax(d) == 0.0 and _amax(d_inv) == 0.0
        assert float(out["stage_composed_coverage"]) == 1.0
        assert float(out["stage_composed_det_points"]) == float(ctx.mask.sum()) > 0
        assert float(out["loss_stage_composed_fold"]) == 0.0 and float(out["stage_composed_neardet_frac"]) == 0.0


# ------------------------------------------------------------------ T-C2 / AC 2: the corner rule off the lattices
INTERP_CASES = [   # (shape, max |W| mm, margin, guard, float64 bound, float32 bound)
    ((25, 29, 23), 2.0, 3, 3, 1e-6, 2e-6), ((32, 40, 36), 2.0, 3, 3, 1e-6, 2e-6),
    ((25, 29, 23), 2.0, 3, 2, 1e-4, 1e-4), ((32, 40, 36), 2.0, 3, 2, 1e-4, 1e-4),
    ((32, 40, 36), 1.5, 7, 7, 1e-13, 2e-6)]


@pytest.mark.parametrize("shape,amp,margin,guard,tol64,tol32", INTERP_CASES,
                         ids=["m3g3_small", "m3g3_large", "m3g2_small", "m3g2_large", "m7g7"])
@pytest.mark.parametrize("double", [True, False], ids=["float64", "float32"])
def test_interp_lattice_equals_dense_sampling(device, shape, amp, margin, guard, tol64, tol32, double):
    """T-C2: the lattice integration of +-W (hand-placed and sampler lattices, k 11), evaluated by the corner rule
    at random off-grid points whose corners lie in the usable block, == fields._sample_border of
    svf.integrate_svf(+-W) on the whole grid at the same points; points beyond the block are flagged invalid."""
    dtype = torch.float64 if double else torch.float32
    tol = tol64 if double else tol32
    grid = Grid(shape)
    k, steps = 11, 7
    w_grid = _field(shape, amp, seed=1).to(device=device, dtype=dtype)
    wd = w_grid[0].permute(1, 2, 3, 0)
    dense = {1: SVF.integrate_svf(w_grid, 1.0, steps)[0].permute(1, 2, 3, 0),
             -1: SVF.integrate_svf(-w_grid, 1.0, steps)[0].permute(1, 2, 3, 0)}
    sets = {"hand": _hand_lattices(shape, k, margin)}
    for flips in (NOFLIP, FLIP):
        sets["sampler_" + "".join("1" if f else "0" for f in flips)] = _sampler_lattices(grid, k, margin, flips)
    g = torch.Generator().manual_seed(5)
    n_pt = 64
    worst = 0.0
    for name, (inner, enl, ps, es) in sets.items():
        inner, enl = inner.to(device), enl.to(device)
        x = vox_to_mm(inner.double(), grid).to(dtype)
        s_enl, e_enl, _, _ = STG.enlarged_lattice_maps(_at(wd, enl)[None], es, 1.0, steps, inverse=True)
        blocks = SF.template_blocks(x, ps, es, grid, guard)
        assert blocks.usable == k + 2 * (margin - guard)
        assert torch.equal(blocks.e0, inner.reshape(ps[0], k ** 3, 3)[:, 0] - margin)
        p = int(ps[0])
        lo, hi = blocks.lo.cpu().double(), blocks.hi.cpu().double()
        q_in = lo[:, None] + torch.rand((p, n_pt, 3), generator=g, dtype=torch.float64) * (hi - lo)[:, None]
        q_out = q_in.clone()
        below = torch.rand((p, n_pt), generator=g) < 0.5
        shift = 0.1 + 1.4 * torch.rand((p, n_pt), generator=g, dtype=torch.float64)
        q_out[..., 0] = torch.where(below, lo[:, None, 0] - shift, hi[:, None, 0] + shift)
        q_all = torch.cat([q_in, q_out], dim=1).reshape(1, p * 2 * n_pt, 3)
        pts = vox_to_mm(q_all, grid).to(device=device, dtype=dtype)
        g_of = torch.arange(p, device=device).repeat_interleave(2 * n_pt)
        inside = torch.arange(2 * n_pt, device=device).repeat(p) < n_pt
        for sign, f_enl in ((1, s_enl), (-1, e_enl)):
            vals, valid, i0, t = SF.interp_lattice(f_enl, g_of[None], pts, blocks.e0[g_of], blocks.lo[g_of],
                                                   blocks.hi[g_of], grid)
            ref = FL._sample_border(dense[sign], mm_to_vox(pts[0], grid).reshape(-1, 1, 1, 3)).reshape(-1, 3)
            assert vals.shape == (1, p * 2 * n_pt, 3) and vals.dtype == dtype
            assert bool(valid[0][inside].all()) and not bool(valid[0][~inside].any()), name
            err = _amax(vals[0][inside] - ref[inside])
            worst = max(worst, err)
            assert _amax(vals[0][inside]) > 0.05
            assert err <= tol, (name, sign, err)
    print("\nT-C2 %s %s %s margin %d guard %d: corner rule vs dense %.2e mm" % (device.type, dtype, shape, margin,
                                                                              guard, worst))


# ------------------------------------------------------------------ T-C3 / AC 3: training vs the dense fields
CASES3 = [(c, p, m) for c in ("aligned", "none") for p in (1, 2) for m in ("pair", "inverse")]


@pytest.mark.parametrize("context,passes,map_name", CASES3,
                         ids=["%s-%s-%s" % (c, "v2" if p == 2 else "single", m) for c, p, m in CASES3])
def test_composed_maps_equal_dense_fields(device, context, passes, map_name):
    """T-C3: at every valid lattice point the term's composed displacement equals the dense u_ij =
    compose_mm(inv_j, fwd_i) (map inverse: inv_j) of validate.stage_dense_fields on the same (flipped) group, and
    at every counted det point its det equals fields.jacobian_det_grid's (float32, coarse integration, margin 3;
    guard 3: 2e-5 mm / 2e-4, guard 2: 1e-4 mm / 1e-3). Non-vacuous: >= 50 counted det points, coverage >= 0.5,
    max |d - d_coarse| > 0.05 mm (pairfold's coarse-only map), pair map: max |forward part| > 0.5 mm."""
    images, _ = _labelled_group(N)
    images = images.to(device)
    model = _scaled_stage_model(context, device, N)
    grid = model.grid
    sp = torch.tensor(grid.spacing, dtype=torch.float32, device=device)
    for flips in (NOFLIP, FLIP):
        imgs = _flip(images, flips)
        sd = None
        for guard, tol_d, tol_det in ((3, 2e-5, 2e-4), (2, 1e-4, 1e-3)):
            tr = _cf_trainer(model, device, imgs, _cf_loss(stage_composed_fold_map=map_name,
                                                          stage_composed_fold_guard=guard), passes)
            _, ps, parts, _ = _step(tr, imgs, 0, flips)
            ctx = parts.stage_ctx
            tshape = _tshape(ctx, tr)
            with torch.no_grad():
                d, d_inv, valid = _composed(tr, ctx)
                out = tr.composed_fold(ctx)
                _, _, recs = _coarse(model, tr.cascade, imgs)
                d_pf, z_pf = PF.pair_displacements(ctx.pts, ctx.i_idx, ctx.j_idx, recs, grid)
                if sd is None:
                    sd = V.stage_dense_fields(model, imgs, grid, device, cascade=tr.cascade, inverses=True)
            det, counted = _det_counted(d, valid, ctx, tshape)
            e_d, e_det = _dense_errors(ctx, d, valid, counted, det, tshape, sd.fwd, sd.inv, map_name, grid,
                                       lambda a, b: RC.compose_mm(a, b, grid), lambda u: FL.jacobian_det_grid(u / sp))
            d_coarse = d_pf if map_name == "pair" else z_pf - ctx.pts
            n_counted = int(counted.sum())
            gap = _amax((d - d_coarse)[valid])
            fwd_part = _amax((d - d_inv)[valid])
            print("\nT-C3 %s %s %s %s flips %s guard %d: d %.2e mm, det %.2e; %d counted det points, coverage %.3f, "
                  "max |d - d_coarse| %.3f mm, max |forward part| %.3f mm" % (
                      device.type, context, "V2" if passes == 2 else "single", map_name, flips, guard, e_d, e_det,
                      n_counted, float(out["stage_composed_coverage"]), gap, fwd_part))
            assert n_counted == int(float(out["stage_composed_det_points"])) >= 50
            assert float(out["stage_composed_coverage"]) >= 0.5
            assert float(out["stage_composed_coverage"]) == pytest.approx(n_counted / int(ctx.mask.sum()), rel=1e-6)
            assert gap > 0.05
            if map_name == "pair":
                assert fwd_part > 0.5
            else:
                assert torch.equal(d, d_inv)
            assert e_d <= tol_d and e_det <= tol_det, (e_d, e_det)


def test_composed_maps_match_evaluator(device):
    """T-C4: the evaluator's numpy compose of the voxel-unit dense fields and its jacobian_det agree with the term
    within 1e-4 mm and 1e-3 at the valid / counted points (single pass, pair map, guard 3)."""
    sib = _sibling_fields()
    if sib is None:
        pytest.skip("sibling evaluator (brain-group-rad/evaluation/fields.py) not found")
    images, _ = _labelled_group(N)
    images = images.to(device)
    model = _scaled_stage_model("aligned", device, N)
    grid = model.grid
    s = float(grid.spacing[0])
    tr = _cf_trainer(model, device, images, _cf_loss())
    _, _, parts, _ = _step(tr, images)
    ctx = parts.stage_ctx
    tshape = _tshape(ctx, tr)
    with torch.no_grad():
        d, _, valid = _composed(tr, ctx)
        sd = V.stage_dense_fields(model, images, grid, device, inverses=True)
    det, counted = _det_counted(d, valid, ctx, tshape)

    def compose(a, b):
        return torch.from_numpy(sib.compose(a.cpu().numpy() / s, b.cpu().numpy() / s)).to(device) * s

    def det_rule(u):
        return torch.from_numpy(sib.jacobian_det(u.cpu().numpy() / s)).to(device=device, dtype=torch.float32)

    e_d, e_det = _dense_errors(ctx, d, valid, counted, det, tshape, sd.fwd, sd.inv, "pair", grid, compose, det_rule)
    print("\nT-C4 %s evaluator: composed displacement %.2e mm, det %.2e (%d counted det points)" % (
        device.type, e_d, e_det, int(counted.sum())))
    assert int(counted.sum()) >= 50
    assert e_d <= 1e-4 and e_det <= 1e-3


# ------------------------------------------------------------------ T-C5 / AC 5: float64 exactness
@pytest.mark.parametrize("map_name", ["pair", "inverse"])
@pytest.mark.parametrize("passes", [1, 2], ids=["single", "v2"])
def test_composed_maps_float64_exact(device, passes, map_name):
    """T-C5: with stage steps 3 = margin 3 (the lattice integration of the inner block equals the dense one to
    rounding) and guard 3, the float64 term equals the test-local float64 dense pipeline (`_dense64_maps`,
    `_compose64`, the np.gradient det `_det64`) within 1e-10 mm (d) and 1e-9 (det)."""
    images, _ = _labelled_group(N, torch.float64)
    images = images.to(device)
    model = _scaled_stage_model("aligned", "cpu", N, stage_steps=3).to(device=device, dtype=torch.float64)
    assert model.stage.steps == 3
    tr = _cf_trainer(model, device, images, _cf_loss(stage_composed_fold_map=map_name), passes)
    _, _, parts, _ = _step(tr, images)
    ctx = parts.stage_ctx
    tshape = _tshape(ctx, tr)
    assert ctx.s_enl.dtype == torch.float64 and ctx.z.dtype == torch.float64
    with torch.no_grad():
        d, _, valid = _composed(tr, ctx)
        fwd, inv = _dense64_maps(model, tr.cascade, images)
    det, counted = _det_counted(d, valid, ctx, tshape)
    e_d, e_det = _dense_errors(ctx, d, valid, counted, det, tshape, fwd, inv, map_name, model.grid, _compose64, _det64)
    print("\nT-C5 %s %s %s f64: d %.2e mm, det %.2e (%d counted det points)" % (
        device.type, "V2" if passes == 2 else "single", map_name, e_d, e_det, int(counted.sum())))
    assert int(counted.sum()) >= 50 and _amax(d) > 0.5
    assert e_d <= 1e-10 and e_det <= 1e-9


# ------------------------------------------------------------------ T-C6 / AC 6: zero stage = pairfold
@pytest.mark.parametrize("double", [False, True], ids=["float32", "float64"])
@pytest.mark.parametrize("passes", [1, 2, 3], ids=["single", "v2k2", "v2k3"])
def test_zero_stage_equals_pairfold(device, passes, double):
    """T-C6: a fresh stage (zero output layer) on a coarse model whose pair maps fold (velocity head std 0.5):
    s_enl = e_enl = 0 exactly; at every counted det point the pair-map det equals jacobian_det_patches of
    pairfold.pair_displacements on the same pairs, lattices and pass records, the inverse-map det that of
    pairfold's z - pts (bitwise on cpu; 1e-12 float64, 1e-6 float32); loss and fractions = the direct masked
    computation; some counted det <= 0.05."""
    dtype = torch.float64 if double else torch.float32
    tol = 1e-12 if double else 1e-6
    images, _ = _labelled_group(N, dtype)
    images = images.to(device)
    model = _stage_model("aligned", vel_std=0.5, out_std=0.0).to(device=device, dtype=dtype)
    grid = model.grid
    for map_name in ("pair", "inverse"):
        # 24 patches: the 2- and 3-pass coarse maps of std 0.5 stretch strongly (coverage ~0.3-0.5)
        tr = _cf_trainer(model, device, images, _cf_loss(stage_composed_fold_map=map_name), passes, patches=24)
        _, _, parts, _ = _step(tr, images)
        ctx = parts.stage_ctx
        tshape = _tshape(ctx, tr)
        assert torch.equal(ctx.s_enl, torch.zeros_like(ctx.s_enl)) and torch.equal(ctx.e_enl, torch.zeros_like(ctx.e_enl))
        with torch.no_grad():
            out = {k: float(v) for k, v in tr.composed_fold(ctx).items()}
            d, d_inv, valid = _composed(tr, ctx)
            _, _, recs = _coarse(model, tr.cascade, images)
            refs, zs = [], []
            c = tr.composed_fold.chunk
            for s in range(0, N, c):                               # the term's chunking
                dr, zr = PF.pair_displacements(ctx.pts[s:s + c], ctx.i_idx[s:s + c], ctx.j_idx[s:s + c], recs, grid)
                refs.append(dr)
                zs.append(zr)
            d_pf, z_pf = torch.cat(refs), torch.cat(zs)
        if device.type == "cpu":
            assert torch.equal(ctx.z, z_pf)
        assert _amax(ctx.z - z_pf) <= tol
        det, counted = _det_counted(d, valid, ctx, tshape)
        ref = jacobian_det_patches(d_pf if map_name == "pair" else z_pf - ctx.pts, tshape, 1.0)
        ref_inv = jacobian_det_patches(z_pf - ctx.pts, tshape, 1.0)
        diff = _amax(det[counted] - ref[counted])
        if device.type == "cpu":
            assert torch.equal(det[counted], ref[counted])
        assert diff <= tol
        n = int(counted.sum())
        rc = ref[counted]
        pen = fold_elementwise(rc, "hinge", 0.05, 0.02).sum() / n
        print("\nT-C6 %s %s K %d %s: det vs pairfold %.2e; %d counted det points, %d <= 0.05, %d <= 0; loss %.6g" % (
            device.type, dtype, passes, map_name, diff, n, int((rc <= 0.05).sum()), int((rc <= 0).sum()),
            out["loss_stage_composed_fold"]))
        assert n >= 50 and bool((rc <= 0.05).any())
        assert out["stage_composed_det_points"] == n
        assert out["loss_stage_composed_fold"] == pytest.approx(float(pen), rel=tol, abs=1e-12)
        assert out["stage_composed_fold_frac"] == pytest.approx(float((rc <= 0).double().mean()), abs=1e-7)
        assert out["stage_composed_neardet_frac"] == pytest.approx(float((rc <= 0.05).double().mean()), abs=1e-7)
        assert out["stage_composed_inv_fold_frac"] == pytest.approx(float((ref_inv[counted] <= 0).double().mean()),
                                                                    abs=1e-7)


@pytest.mark.parametrize("passes", [1, 2], ids=["single", "v2"])
def test_zero_stage_smooth_coarse_step_equals_weight_zero(device, passes):
    """T-C6: a zero stage on a smooth coarse model (no counted det below tau 0.05): one float64 train_step at weight
    1000 equals the weight-0 step in total and in every gradient (cpu bitwise, cuda within 1e-10 relative)."""
    images, labels = _labelled_group(N, torch.float64)
    src = _stage_model("aligned", vel_std=0.1, out_std=0.0)
    outs, grads = {}, {}
    for weight in (0.0, 1000.0):
        model = copy.deepcopy(src).to(device=device, dtype=torch.float64)
        tr = _cf_trainer(model, device, images, _cf_loss(weight), passes)
        outs[weight] = tr.train_step(images, labels, 0)
        grads[weight] = _trainable_grads(model)
    a, b = outs[0.0], outs[1000.0]
    assert a["nonfinite"] == 0 and b["nonfinite"] == 0
    assert set(b) == set(a) | NEW_KEYS
    assert b["stage_composed_det_points"] >= 50 and b["stage_composed_neardet_frac"] == 0.0
    assert b["loss_stage_composed_fold"] == 0.0 and b["total"] == a["total"]
    assert set(grads[0.0]) == set(grads[1000.0]) and grads[0.0]
    for key, g0 in grads[0.0].items():
        g1 = grads[1000.0][key]
        if device.type == "cpu":
            assert torch.equal(g0, g1), key
        else:
            assert _amax(g1 - g0) <= 1e-10 * _amax(g0) + 1e-15, key


# ------------------------------------------------------------------ T-C7 / AC 7: float64 gradients
GRAD_CASES = ([("hinge", c, p, m) for c in ("aligned", "none") for p in (1, 2) for m in ("pair", "inverse")]
              + [("barrier", "aligned", p, "pair") for p in (1, 2)])


@pytest.mark.parametrize("form,context,passes,map_name", GRAD_CASES,
                         ids=["%s-%s-%s-%s" % (f, c, "v2" if p == 2 else "single", m) for f, c, p, m in GRAD_CASES])
def test_composed_gradients_checkpointed_equal_plain(device, form, context, passes, map_name, monkeypatch):
    """T-C7a: train_step with the term in chunks of 1 / 2 pairs (each one activation checkpoint), stage chunk 1,
    encoder / squaring / pre-warp checkpoints == the plain float64 reference (compat.checkpoint = identity, one
    chunk) for every trainable parameter within 1e-10 relative / 1e-12 absolute; ceil(M / C) chunk calls and 14
    checkpointed squarings; the term (weight 10, tau 2.0: active at every counted point) changes the reference
    gradient of stage.decoder.out.weight by > 1e-3 of its size."""
    images, labels = _labelled_group(N, torch.float64)
    src = _scaled_stage_model(context, "cpu", N)
    loss = _cf_loss(10.0, stage_composed_fold_map=map_name, **FORMS[form])
    plain_m, off_m = [copy.deepcopy(src).to(device=device, dtype=torch.float64) for _ in range(2)]
    plain = _cf_trainer(plain_m, device, images, dataclasses.replace(loss, stage_composed_fold_chunk=N), passes,
                        chunk=N, fullres_chunk=N)
    off = _cf_trainer(off_m, device, images, dataclasses.replace(loss, lambda_stage_composed_fold=0.0), passes, chunk=N,
                      fullres_chunk=N)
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
    assert out_ref["nonfinite"] == 0 and out_ref["loss_stage_composed_fold"] > 0
    assert out_ref["stage_composed_det_points"] >= 50 and out_ref["stage_composed_neardet_frac"] > 0.5
    key = "stage.decoder.out.weight"
    change = _amax(ref[key] - ref_off[key]) / _amax(ref[key])
    scale = max(_amax(g) for g in ref.values())
    worst_rel = 0.0
    for chunk in (1, 2):
        ck_m = copy.deepcopy(src).to(device=device, dtype=torch.float64)
        ck_m.encoder.ckpt = True
        ck = _cf_trainer(ck_m, device, images, dataclasses.replace(loss, stage_composed_fold_chunk=chunk), passes,
                         chunk=1, fullres_chunk=1)
        del calls[:]
        out = ck.train_step(images, labels, 0)
        got = _trainable_grads(ck_m)
        assert out["nonfinite"] == 0 and out["stage_nonfinite"] == 0
        assert calls.count("_composed_chunk") == math.ceil(N / chunk) and calls.count("_square") == 14, calls
        assert calls.count("_decode_args") == N, calls
        for k in SF.KEYS + ("total",):
            assert abs(out[k] - out_ref[k]) <= 1e-11 * max(1.0, abs(out_ref[k])), k
        assert set(got) == set(ref) == set(ref_off)
        for k in ref:
            diff = _amax(got[k] - ref[k])
            if _amax(ref[k]) > 1e-8 * scale:
                worst_rel = max(worst_rel, diff / _amax(ref[k]))
            assert diff <= 1e-10 * _amax(ref[k]) + 1e-12, (chunk, k)
    print("\nT-C7a %s %s %s %s %s: term %.4g (%d det points), gradient change by the term %.2e, max rel diff %.2e" % (
        device.type, form, context, "V2" if passes == 2 else "single", map_name, out_ref["loss_stage_composed_fold"],
        out_ref["stage_composed_det_points"], change, worst_rel))
    assert change > 1e-3


@pytest.mark.parametrize("passes", [1, 2], ids=["single", "v2"])
def test_composed_gradient_equals_dense_reference(device, passes):
    """T-C7b (AC 5 setup: stage steps 3, margin 3, guard 3, float64, pair map, hinge tau 2.0): the gradient of
    loss_stage_composed_fold alone equals the autograd gradient of the dense pipeline's masked penalty at the same
    counted points, per parameter within 1e-9 x max |g_ref| + 1e-12."""
    images, _ = _labelled_group(N, torch.float64)
    images = images.to(device)
    model = _scaled_stage_model("aligned", "cpu", N, stage_steps=3).to(device=device, dtype=torch.float64)
    tr = _cf_trainer(model, device, images, _cf_loss(10.0, **FORMS["hinge"]), passes)
    model.train()
    _, ps, _, parts, _, _ = tr._stage_maps(images, 0, NOFLIP)
    ctx = parts.stage_ctx
    tshape = _tshape(ctx, tr)
    out = tr.composed_fold(ctx)
    with torch.no_grad():
        d, _, valid = _composed(tr, ctx)
        _, counted = _det_counted(d, valid, ctx, tshape)
    fwd, inv = _dense64_maps(model, tr.cascade, images, grad=True)
    pen, count = 0.0, 0
    for m in range(N):
        i, j = int(ctx.i_idx[m]), int(ctx.j_idx[m])
        det = _at(_det64(_compose64(inv[j], fwd[i])), _vox(_interior(ctx.pts[m], tshape), model.grid))
        c = counted[m].reshape(-1)
        pen = pen + (fold_elementwise(det, "hinge", TAU_ACTIVE, 0.02) * c.to(det.dtype)).sum()
        count += int(c.sum())
    ref_loss = pen / count
    assert count == int(float(out["stage_composed_det_points"])) >= 50
    names, params = zip(*[(k, p) for k, p in model.named_parameters() if p.requires_grad])
    g = torch.autograd.grad(out["loss_stage_composed_fold"], params, retain_graph=True, allow_unused=True)
    g_ref = torch.autograd.grad(ref_loss, params, retain_graph=True, allow_unused=True)
    g = [torch.zeros_like(p) if v is None else v for p, v in zip(params, g)]
    g_ref = [torch.zeros_like(p) if v is None else v for p, v in zip(params, g_ref)]
    loss, loss_ref = float(out["loss_stage_composed_fold"].detach()), float(ref_loss.detach())
    ref_norm = math.sqrt(sum(float((v * v).sum()) for v in g_ref))
    scale = max(_amax(b) for b in g_ref)
    worst = max(_amax(a - b) / _amax(b) for a, b in zip(g, g_ref) if _amax(b) > 1e-8 * scale)
    print("\nT-C7b %s %s: loss %.12g vs dense reference %.12g, %d counted det points, |g_ref| %.4g, worst rel diff "
          "per param %.2e" % (device.type, "V2" if passes == 2 else "single", loss, loss_ref, count, ref_norm, worst))
    assert ref_norm > 0
    assert abs(loss - loss_ref) <= 1e-10 * abs(loss_ref)
    for name, a, b in zip(names, g, g_ref):
        assert _amax(a - b) <= 1e-9 * _amax(b) + 1e-12, name


@pytest.mark.parametrize("passes", [1, 2], ids=["single", "v2"])
def test_composed_gradients_finite_differences(device, passes):
    """T-C7c: central finite differences (h 1e-6) of the total (the term on: hinge weight 10, tau 2.0) on 3 scalar
    parameters (stage output layer, first stage hidden layer, first feature head), float64, stage steps 7, margin 3,
    within 1e-5 relative."""
    images, labels = _labelled_group(N, torch.float64)
    model = _scaled_stage_model("aligned", "cpu", N).to(device=device, dtype=torch.float64)
    model.encoder.ckpt = True
    tr = _cf_trainer(model, device, images, _cf_loss(10.0, **FORMS["hinge"]), passes, chunk=1, fullres_chunk=1, lr=0.0)
    out = tr.train_step(images, labels, 0)
    assert out["loss_stage_composed_fold"] > 0 and out["nonfinite"] == 0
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
        print("\nT-C7c FD %s %s %s[%d]: analytic %.10g, central FD %.10g, rel %.2e" % (
            device.type, "V2" if passes == 2 else "single", name, idx, float(g[idx]), fd, rel))
        assert abs(float(g[idx])) > 1e-6 * max(_amax(v) for v in grads.values())
        assert rel <= 1e-5, (name, rel)
    again = tr.train_step(images, labels, 0)["total"]                       # lr 0: parameters unchanged
    assert abs(again - out["total"]) <= 1e-12 * abs(out["total"])


# ------------------------------------------------------------------ T-C8 / AC 8: forward values unchanged
@pytest.mark.parametrize("passes", [1, 2], ids=["single", "v2"])
@pytest.mark.parametrize("double", [False, True], ids=["float32", "float64"])
def test_composed_term_leaves_forward_values(device, passes, double, monkeypatch):
    """T-C8: one train_step at weight 1000 (hinge, tau 2.0) vs weight 0: every record key except total, grad_norm
    and the new keys (6 term keys + 2 inverse reach stats) is bitwise equal (cpu; cuda forward values); total
    differs by 1000 x loss_stage_composed_fold within 1e-6 relative. With the inverse stage term also on, each
    term's value equals its value with the other term off (bitwise) and exp(-w) is integrated once."""
    dtype = torch.float64 if double else torch.float32
    images, labels = _labelled_group(N, dtype)
    src = _scaled_stage_model("aligned", "cpu", N)
    inv_kw = dict(lambda_stage_inv_fold=10.0, stage_inv_fold_tau=2.0)
    real = STG.lattice_exp
    calls = []

    def counting(*args, **kw):
        calls.append(1)
        return real(*args, **kw)

    monkeypatch.setattr(STG, "lattice_exp", counting)
    outs, n_calls = {}, {}
    for tag, loss in (("off", _cf_loss(0.0)), ("on", _cf_loss(1000.0, **FORMS["hinge"])),
                      ("inv", _cf_loss(0.0, **inv_kw)), ("both", _cf_loss(1000.0, **FORMS["hinge"], **inv_kw))):
        model = copy.deepcopy(src).to(device=device, dtype=dtype)
        del calls[:]
        outs[tag] = _cf_trainer(model, device, images, loss, passes).train_step(images, labels, 0)
        n_calls[tag] = len(calls)
    a, b = outs["off"], outs["on"]
    assert all(o["nonfinite"] == 0 for o in outs.values())
    assert set(b) == set(a) | NEW_KEYS and not (NEW_KEYS & set(a))
    for key, v in a.items():
        if key not in ("total", "grad_norm"):
            assert b[key] == v, (key, v, b[key])
    term = 1000.0 * b["loss_stage_composed_fold"]
    assert b["loss_stage_composed_fold"] > 0 and b["stage_composed_neardet_frac"] > 0.5
    assert abs((b["total"] - a["total"]) - term) <= 1e-6 * max(abs(b["total"]), term)
    c, d = outs["inv"], outs["both"]
    assert set(d) == set(c) | set(SF.KEYS)
    assert d["loss_stage_inv_fold"] == c["loss_stage_inv_fold"] and c["loss_stage_inv_fold"] > 0
    for key in SF.KEYS:
        assert d[key] == b[key], key
    assert n_calls == {"off": 1, "on": 2, "inv": 2, "both": 2}, n_calls


# ------------------------------------------------------------------ T-C9 / AC 9: reuse, no second work
@pytest.mark.parametrize("passes", [1, 2], ids=["single", "v2"])
def test_composed_term_reuses_step_tensors(device, passes, monkeypatch):
    """T-C9: with the term, ImplicitStage._decode_args runs as often as without it, SVFCoarse.coarse once per pass,
    stage.lattice_exp twice and svf.integrate_svf K times for the coarse forward plus ceil(M / C) x K times for the
    coarse inverses (under no_grad); the term returns 0-dim tensors, only the loss with a gradient."""
    images, labels = _labelled_group(N)
    src = _scaled_stage_model("aligned", "cpu", N)
    counts = {}
    real = {"decode": STG.ImplicitStage._decode_args, "coarse": SVFCoarse.coarse, "lattice": STG.lattice_exp,
            "integrate": SVF.integrate_svf}

    def wrap(name, fn):
        def inner(*args, **kw):
            counts.setdefault(name, []).append(torch.is_grad_enabled())
            return fn(*args, **kw)
        return inner

    monkeypatch.setattr(STG.ImplicitStage, "_decode_args", wrap("decode", real["decode"]))
    monkeypatch.setattr(SVFCoarse, "coarse", wrap("coarse", real["coarse"]))
    monkeypatch.setattr(STG, "lattice_exp", wrap("lattice", real["lattice"]))
    monkeypatch.setattr(SVF, "integrate_svf", wrap("integrate", real["integrate"]))
    seen = {}
    for tag, loss in (("off", LOSS_ST), ("on", _cf_loss())):
        counts.clear()
        model = copy.deepcopy(src).to(device)
        out = _cf_trainer(model, device, images, loss, passes).train_step(images, labels, 0)
        assert out["nonfinite"] == 0
        seen[tag] = {k: list(v) for k, v in counts.items()}
    off, on = seen["off"], seen["on"]
    chunks = math.ceil(N / 2)
    # N decode chunks in the forward (stage chunk 1), recomputed once each in the backward (checkpoints)
    assert len(on["decode"]) == len(off["decode"]) == 2 * N and sum(on["decode"]) == sum(off["decode"])
    assert len(on["coarse"]) == len(off["coarse"]) == passes
    assert len(off["lattice"]) == 1 and len(on["lattice"]) == 2
    assert len(off["integrate"]) == passes and len(on["integrate"]) == passes + chunks * passes
    assert not any(on["integrate"][passes:]), on["integrate"]
    # return types: 0-dim tensors, only the loss carries a gradient
    model = copy.deepcopy(src).to(device)
    tr = _cf_trainer(model, device, images.to(device), _cf_loss())
    model.train()
    _, _, _, parts, _, _ = tr._stage_maps(images.to(device), 0, NOFLIP)
    res = tr.composed_fold(parts.stage_ctx)
    assert tuple(res) == SF.KEYS
    assert all(torch.is_tensor(v) and v.dim() == 0 and v.device.type == device.type for v in res.values())
    assert res["loss_stage_composed_fold"].requires_grad
    assert not any(res[k].requires_grad for k in SF.KEYS[1:])


# ------------------------------------------------------------------ library guards
def _loss_like(**kw):
    """A LossConfig stand-in with every field (for values LossConfig itself rejects)."""
    d = {f.name: getattr(LossConfig(), f.name) for f in dataclasses.fields(LossConfig)}
    d.update(kw)
    return type("LossLike", (), d)()


def test_composed_term_guards(device):
    """Trainer, term and cascade rejections (design 7, 'Library guards')."""
    images, labels = _labelled_group(N)
    images = images.to(device)
    model = _scaled_stage_model("aligned", device, N)
    loss = _cf_loss()
    sampler = PatchSampler(model.grid, 2, K_TPL, 1.0, None, 0.0, seed=0, align="voxel", margin=3)
    with pytest.raises(ValueError, match="needs --stage-train stage"):
        T.Trainer(model, loss, sampler, device, stage_cfg=STG.StageTrainConfig(train="all"))
    with pytest.raises(ValueError, match="needs an implicit-stage model"):
        T.Trainer(_svf().to(device), loss, PatchSampler(model.grid, 2, 5, 1.0, seed=0), device)
    model.freeze_coarse()
    for bad, match in ((dict(stage_composed_fold_guard=4), "exceeds --stage-margin 3"),
                       (dict(stage_composed_fold_patch_size=9), "does not fit the usable template block 9"),
                       (dict(stage_composed_fold_pairs=4), None)):
        cfg = _cf_loss(**bad)
        if match is not None:
            with pytest.raises(ValueError, match=match):
                T.Trainer(model, cfg, sampler, device, stage_cfg=STG.StageTrainConfig())
            continue
        tr = T.Trainer(model, cfg, sampler, device, stage_cfg=STG.StageTrainConfig())
        with pytest.raises(ValueError, match="exceeds the group size 3"):
            tr.train_step(images.cpu(), labels, 0)
    tr = T.Trainer(model, loss, sampler, device, stage_cfg=STG.StageTrainConfig())
    model.deformation.set_integration("fine")
    try:
        with pytest.raises(ValueError, match="needs the training integration"):
            tr.train_step(images.cpu(), labels, 0)
    finally:
        model.deformation.set_integration("coarse")
    _, _, parts, _ = _step(tr, images)
    with pytest.raises(ValueError, match="without the enlarged lattice maps"):
        tr.composed_fold(dataclasses.replace(parts.stage_ctx, s_enl=None))
    with pytest.raises(ValueError, match="stage_composed_fold_map"):
        SF.StageComposedFoldTerm(model.grid, _loss_like(stage_composed_fold_map="both"), 0)
    with pytest.raises(ValueError, match="exceeds the grid"):
        SF.StageComposedFoldTerm(Grid((24, 4, 24)), _cf_loss(), 0)
    with pytest.raises(ValueError, match="isotropic"):
        SF.StageComposedFoldTerm(Grid((24, 28, 24), (1.0, 1.0, 2.0)), _cf_loss(), 0)
    rt = C.CascadeRuntime("recursive", model, passes=2)
    model.deformation.set_integration("coarse", steps=5)
    try:
        with pytest.raises(ValueError, match="needs the training integration"):
            rt.stage_coarse(images, False, True, keep_fields=True)
    finally:
        model.deformation.set_integration("coarse")


# ------------------------------------------------------------------ T-C10 / AC 10: behaviour (cpu)
def _fixed_eval(tr, images, labels):
    """The term on step 0's pairs and lattices (eval mode, no grad) and the dense spair_fold_pct of the group."""
    model = tr.model
    model.eval()
    try:
        with torch.no_grad():
            _, _, _, parts, _, _ = tr._stage_maps(images, 0, NOFLIP)
            out = {k: float(v) for k, v in tr.composed_fold(parts.stage_ctx).items()}
            sd = V.stage_dense_fields(model, images, model.grid, images.device, cascade=tr.cascade, inverses=True)
            dense = V.subject_pair_metrics(images, labels, sd.fwd, sd.inv, model.grid, n_classes=N_CLASSES)
    finally:
        model.train()
    return out, dense["spair_fold_pct"]


def test_composed_term_reduces_folding():
    """T-C10 (cpu, single pass): a stage scaled to max dense |w| ~6 mm (composed folds present), hinge tau 0.05 at
    weight 10, similarity weights 1e-6, no stage smoothing / forward fold term, lr 1e-2, 32 fg patches of 9^3:
    30 steps lower the fixed-sample penalty by >= 50 % and its fold and near-fold fractions (>= 20 counted folds
    at the start)."""
    device = torch.device("cpu")
    images, labels = _labelled_group(N)
    model = _scaled_stage_model("aligned", device, N, target=6.0)
    loss = LossConfig(ncc_window=5, lambda_smooth=0.0, lambda_fold=0.0, lambda_smooth_coarse=0.0, **SIM,
                      lambda_stage_composed_fold=10.0, stage_composed_fold_tau=0.05, stage_composed_fold_pairs=N,
                      stage_composed_fold_chunk=2)
    tr = _cf_trainer(model, device, images, loss, lr=1e-2, patches=32)
    before, dense0 = _fixed_eval(tr, images, labels)
    n_folds = before["stage_composed_fold_frac"] * before["stage_composed_det_points"]
    assert before["stage_composed_det_points"] >= 50 and n_folds >= 20, before
    for step in range(30):
        assert tr.train_step(images, labels, step)["nonfinite"] == 0
    after, dense1 = _fixed_eval(tr, images, labels)
    print("\nT-C10: loss %.5g -> %.5g, fold frac %.4f -> %.4f (%d counted folds at the start), neardet %.4f -> %.4f, "
          "coverage %.3f -> %.3f; dense spair_fold_pct %.3f -> %.3f" % (
              before["loss_stage_composed_fold"], after["loss_stage_composed_fold"],
              before["stage_composed_fold_frac"], after["stage_composed_fold_frac"], round(n_folds),
              before["stage_composed_neardet_frac"], after["stage_composed_neardet_frac"],
              before["stage_composed_coverage"], after["stage_composed_coverage"], dense0, dense1))
    assert after["loss_stage_composed_fold"] <= 0.5 * before["loss_stage_composed_fold"]
    assert after["stage_composed_fold_frac"] < before["stage_composed_fold_frac"]
    assert after["stage_composed_neardet_frac"] < before["stage_composed_neardet_frac"]
