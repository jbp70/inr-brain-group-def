"""WP0 validation keys (design 5.1): evaluator / sibling template LNCC and near-det fractions;
T9 (cascade design 8): subject-space pair keys, parcel keys and cascade validation keys."""
import math
import os

import numpy as np
import pytest
import torch
from scipy import ndimage

from inrgroup import cascade as C
from inrgroup import fields as FL
from inrgroup import parcels as PA
from inrgroup import recenter as RC
from inrgroup import validate as V
from inrgroup.coords import Grid
from inrgroup.dataio import case_files, read_manifest
from inrgroup.model import ModelConfig, build_model
from inrgroup.synthetic import write_npy_export
from inrgroup.validate import (METRICS, PARCEL_METRICS, PARCEL_SPAIR_METRICS, SPAIR_METRICS, ValGroup, attach_parcels,
                               build_val_groups, group_metrics, lncc_dense, metric_names, subject_pair_metrics,
                               validate)
from tests.test_coords import _sibling_fields
from tests.test_deformation import _cfg
from tests.test_fields import _random_field, _sibling_metrics

SHAPE = (24, 24, 24)
GRID = Grid(SHAPE, 1.0)
W = 9


def _group(rng, n=4, shape=SHAPE):
    """Smooth random brains: intensity inside an ellipsoid (0 outside), labels 1..4 by intensity
    quantile inside, and smooth random fields (mm) of ~1 mm with a few folds."""
    idx = np.stack(np.meshgrid(*[np.linspace(-1, 1, s) for s in shape], indexing="ij"), -1)
    images, labels, fwd = [], [], []
    for _ in range(n):
        r = np.sqrt(((idx / np.array([0.8, 0.75, 0.7])) ** 2).sum(-1)) + 0.05 * rng.standard_normal(shape)
        inside = r < 1.0
        img = ndimage.gaussian_filter(rng.random(shape), 1.5)
        img = (img - img.min()) / (img.max() - img.min()) * 0.8 + 0.2
        img = np.where(inside, img, 0.0).astype(np.float32)
        q = np.quantile(img[inside], [0.25, 0.5, 0.75])
        lab = np.where(inside, 1 + np.digitize(img, q), 0).astype(np.uint8)
        images.append(img)
        labels.append(lab)
        fwd.append(_random_field(shape, rng, 15.0, sigma=1.5))
    return np.stack(images), np.stack(labels), np.stack(fwd)


def _torch(images, labels, fwd, device):
    return (torch.from_numpy(images)[:, None].to(device), torch.from_numpy(labels).to(device),
            torch.from_numpy(fwd).to(device))


def _np_lncc_incl(a, b, mask, w=W, eps=1e-5):
    f = lambda v: ndimage.uniform_filter(v, size=w, mode="constant", cval=0.0)   # noqa: E731
    ma, mb = f(a), f(b)
    cov = f(a * b) - ma * mb
    va = np.maximum(f(a * a) - ma * ma, 0)
    vb = np.maximum(f(b * b) - mb * mb, 0)
    return float((cov * cov / (va * vb + eps))[mask].mean())


def _np_lncc_count(a, b, mask, w=W, eps=1e-7):
    """Sibling local_ncc: true-count box means at the borders."""
    cnt = ndimage.uniform_filter(np.ones_like(a), size=w, mode="constant", cval=0.0)
    f = lambda v: ndimage.uniform_filter(v, size=w, mode="constant", cval=0.0) / cnt   # noqa: E731
    ma, mb = f(a), f(b)
    cov = f(a * b) - ma * mb
    va = np.maximum(f(a * a) - ma * ma, 0)
    vb = np.maximum(f(b * b) - mb * mb, 0)
    return float((cov * cov / (va * vb + eps))[mask].mean())


@pytest.fixture
def warped(device, rng):
    images, labels, fwd = _group(rng)
    ti, tl, tf = _torch(images, labels, fwd, device)
    res = group_metrics(ti, tl, tf, GRID, n_classes=5, ncc_window=W)
    wi = FL.warp_linear(ti[:, 0], tf, GRID).double().cpu().numpy()
    fg = FL.warp_linear((tl > 0).float(), tf, GRID).double().cpu().numpy()
    return res, wi, fg, (ti, tl, tf)


def test_lncc_tmpl_incl_matches_evaluator(warped):
    res, wi, _, _ = warped
    n = wi.shape[0]
    mask = (wi > 0).sum(0) * 2 >= n
    tmpl = wi.mean(0)
    ref = np.mean([_np_lncc_incl(wi[i], tmpl, mask) for i in range(n)])
    assert 0.05 < ref < 0.99
    assert abs(res["lncc_tmpl_incl"] - ref) < 1e-4
    mod = _sibling_metrics()
    if mod is None:
        pytest.skip("sibling evaluator (brain-group-rad) not found")
    sib = np.mean([mod.lncc(wi[i], tmpl, mask, W) for i in range(n)])
    assert abs(res["lncc_tmpl_incl"] - sib) < 1e-4


def test_lncc_tmpl_sib_matches_sibling_definition(warped):
    res, wi, fg, _ = warped
    n = wi.shape[0]
    roi = ndimage.uniform_filter(fg.mean(0), size=W, mode="constant", cval=0.0) * W ** 3 > 1e-3
    assert roi.mean() > ((wi > 0).sum(0) * 2 >= n).mean()       # dilated beyond the atlas mask
    total = wi.sum(0)
    ref = np.mean([_np_lncc_count(wi[i], (total - wi[i]) / (n - 1), roi) for i in range(n)])
    assert abs(res["lncc_tmpl_sib"] - ref) < 1e-4
    assert abs(res["lncc_tmpl_sib"] - res["lncc_tmpl"]) > 1e-4   # a different definition


def test_existing_keys_unchanged(warped):
    """fold_pct / lncc_tmpl equal today's formulas (413b34e group_metrics) exactly."""
    res, _, _, (ti, tl, tf) = warped
    n = ti.shape[0]
    wi = FL.warp_linear(ti[:, 0], tf, GRID)
    atlas_mask = (wi > 0).sum(0) * 2 >= n
    s = torch.tensor(GRID.spacing, dtype=torch.float32, device=tf.device)
    fold = [FL.folding_pct(FL.jacobian_det_grid(tf[i] / s), atlas_mask) for i in range(n)]
    total = wi.sum(0)
    lncc = [lncc_dense(wi[i], (total - wi[i]) / (n - 1), atlas_mask, W) for i in range(n)]
    assert res["fold_pct"] == sum(fold) / n and res["lncc_tmpl"] == sum(lncc) / n
    assert res["fold_pct"] > 0                                    # the fields fold somewhere


@pytest.mark.parametrize("det,expect", [(0.25, (100.0, 0.0)), (0.15, (100.0, 100.0)), (0.5, (0.0, 0.0))])
def test_neardet_on_affine_fields(device, det, expect):
    n = 2
    ax = [torch.arange(s, dtype=torch.float32) - (s - 1) / 2.0 for s in SHAPE]
    x = torch.stack(torch.meshgrid(*ax, indexing="ij"), -1)
    fwd = x * torch.tensor([det - 1.0, 0.0, 0.0])               # det J = det everywhere
    fwd = fwd[None].expand(n, -1, -1, -1, -1).contiguous().to(device)
    images = (1.0 + torch.rand((n, 1) + SHAPE, generator=torch.Generator().manual_seed(0))).to(device)
    labels = torch.ones((n,) + SHAPE, dtype=torch.uint8, device=device)
    res = group_metrics(images, labels, fwd, GRID, n_classes=2, ncc_window=W)
    assert (res["neardet_pct"], res["neardet02_pct"]) == expect
    assert res["fold_pct"] == 0.0
    ident = group_metrics(images, labels, torch.zeros_like(fwd), GRID, n_classes=2, ncc_window=W)
    assert ident["neardet_pct"] == 0.0 and ident["neardet02_pct"] == 0.0


def test_lncc_dense_zero_pad_and_empty_mask(device, rng):
    a = torch.from_numpy(rng.random(SHAPE)).float().to(device)
    b = 0.5 * a + torch.from_numpy(rng.random(SHAPE)).float().to(device)
    mask = torch.zeros(SHAPE, dtype=torch.bool, device=device)
    assert math.isnan(lncc_dense(a, b, mask, W, zero_pad=True))
    mask[:3] = True                                               # border voxels: the two paddings differ
    ref = _np_lncc_incl(a.double().cpu().numpy(), b.double().cpu().numpy(), mask.cpu().numpy(), 5)
    assert abs(lncc_dense(a, b, mask, 5, zero_pad=True) - ref) < 1e-4
    assert abs(lncc_dense(a, b, mask, 5) - ref) > 1e-4


def test_validate_returns_every_key(device, rng):
    torch.manual_seed(0)
    cfg = _cfg(grid_shape=SHAPE)
    model = build_model(cfg).to(device)
    images, labels, _ = _group(rng, n=3)
    group = ValGroup(torch.from_numpy(images)[:, None], torch.from_numpy(labels))
    out = validate(model, [group], model.grid, device, ncc_window=W, n_classes=5)
    assert set(out) == {"val/" + m for m in METRICS} | {"val/%s_identity" % m for m in METRICS}
    for m in ("lncc_tmpl_incl", "lncc_tmpl_sib", "neardet_pct", "neardet02_pct"):
        assert math.isfinite(out["val/" + m]) and math.isfinite(out["val/%s_identity" % m])
    assert out["val/neardet_pct_identity"] == 0.0


# ------------------------------------------------------------------ T9: opt-in keys (cascade design 8)
PTABLE = {"ids": [1, 2, 3, 4, 11, 12, 13, 14], "cortical": [False] * 4 + [True] * 4}
UNKNOWN_ID = 99


def _parcels(labels):
    """Parcel maps from labels [N, X, Y, Z]: class k in the low / high x half -> id k / 10 + k
    (the high half 'cortical' in PTABLE); one voxel per subject gets an id outside the table."""
    half = (np.arange(labels.shape[1]) >= labels.shape[1] // 2)[None, :, None, None]
    p = np.where(labels > 0, labels + 10 * half, 0).astype(np.uint8)
    p[:, 0, 0, 0] = UNKNOWN_ID
    return p


def _inverses(fwd, grid):
    return torch.stack([FL.invert_fixed_point(fwd[i], grid)[0] for i in range(int(fwd.shape[0]))])


def _ref_subject_pairs(images, labels, parcels, fwd, inv, grid, n_classes, table):
    """Plain float32 torch loop over the ordered pairs with the library primitives only."""
    s = torch.tensor(grid.spacing, dtype=torch.float32, device=fwd.device)
    n = int(images.shape[0])
    ids = list(table["ids"])
    cort_ids = [v for v, c in zip(ids, table["cortical"]) if c]
    dice, fold, pd, pc = [], [], [], []
    for i in range(n):
        for j in range(n):
            if i == j:
                continue
            u = RC.compose_mm(inv[j], fwd[i], grid)
            wl = FL.warp_nearest(labels[i:i + 1], u[None], grid)[0]
            dice.append(FL.nanmean(FL.hard_dice_per_label(wl, labels[j], list(range(1, n_classes)))))
            fold.append(FL.folding_pct(FL.jacobian_det_grid(u / s), images[j, 0] > 0))
            wp = FL.warp_nearest(parcels[i:i + 1], u[None], grid)[0]
            pd.append(FL.nanmean(FL.hard_dice_per_label(wp, parcels[j], ids)))
            pc.append(FL.nanmean(FL.hard_dice_per_label(wp, parcels[j], cort_ids)))
    res = [RC.pair_residual_stats(fwd[i], inv[i], grid, mask=images[i, 0] > 0)["residual_mean_mm"] for i in range(n)]
    return {"spair_dice": float(np.mean(dice)), "spair_fold_pct": float(np.mean(fold)),
            "inv_residual_mm": float(np.mean(res)), "parcel_spair_dice": float(np.mean(pd)),
            "parcel_spair_dice_cortical": float(np.mean(pc))}


def test_subject_pair_metrics_equal_reference(device, rng):
    """AC 7 (1): the new keys equal a plain loop over the library primitives within 1e-12."""
    images, labels, fwd = _group(rng)
    ti, tl, tf = _torch(images, labels, fwd, device)
    tp = torch.from_numpy(_parcels(labels)).to(device)
    inv = _inverses(tf, GRID)
    got = subject_pair_metrics(ti, tl, tf, inv, GRID, 5, tp, PTABLE)
    ref = _ref_subject_pairs(ti, tl, tp, tf, inv, GRID, 5, PTABLE)
    assert set(got) == set(SPAIR_METRICS) | set(PARCEL_SPAIR_METRICS)
    for k, v in ref.items():
        assert abs(got[k] - v) <= 1e-12, (k, got[k], v)
    ident = subject_pair_metrics(ti, tl, torch.zeros_like(tf), torch.zeros_like(tf), GRID, 5, tp, PTABLE)
    print("\nT9 spair %s: Dice %.4f (identity %.4f), fold %.3f %%, inv residual %.4f mm" % (
        device.type, got["spair_dice"], ident["spair_dice"], got["spair_fold_pct"], got["inv_residual_mm"]))
    assert ident["spair_fold_pct"] == 0.0 and ident["inv_residual_mm"] == 0.0
    assert got["spair_dice"] != ident["spair_dice"] and got["inv_residual_mm"] > 0
    assert set(subject_pair_metrics(ti, tl, tf, inv, GRID, 5)) == set(SPAIR_METRICS)


def test_subject_pair_metrics_match_evaluator(device, rng):
    """AC 7 (2): the sibling evaluator's numpy functions on the same fields in voxel units."""
    ef, em = _sibling_fields(), _sibling_metrics()
    if ef is None or em is None:
        pytest.skip("sibling evaluator (brain-group-rad) not found")
    grid = Grid(SHAPE, (1.2, 1.0, 0.8))
    images, labels, fwd = _group(rng)
    ti, tl, tf = _torch(images, labels, fwd, device)
    inv = _inverses(tf, grid)
    got = subject_pair_metrics(ti, tl, tf, inv, grid, 5)
    s = np.asarray(grid.spacing, np.float32)
    fv, iv = tf.cpu().numpy() / s, inv.cpu().numpy() / s
    n = images.shape[0]
    dice, fold = [], []
    for i in range(n):
        for j in range(n):
            if i == j:
                continue
            u = ef.compose(iv[j], fv[i])
            w = ef.warp(labels[i], u, order=0)
            dice.append(np.nanmean(em.dice_per_label(w, labels[j], [1, 2, 3, 4])))
            fold.append(em.folding_pct(ef.jacobian_det(u), images[j] > 0))
    d_ref, f_ref = float(np.mean(dice)), float(np.mean(fold))
    print("\nT9 evaluator %s: pair Dice %.5f vs %.5f, fold %.4f vs %.4f %%" % (
        device.type, got["spair_dice"], d_ref, got["spair_fold_pct"], f_ref))
    assert f_ref > 0 and d_ref < 0.99
    assert abs(got["spair_dice"] - d_ref) <= 2e-3
    assert abs(got["spair_fold_pct"] - f_ref) <= 0.01


def _plain_model(kind, device):
    from tests.test_cascade import MODEL, _svf
    if kind == "svf_nores":
        return _svf(shape=SHAPE, vel_std=0.5).to(device)
    if kind == "svf_res":
        return _svf(shape=SHAPE, residual=True, vel_std=0.5, dec_std=0.2).to(device)
    torch.manual_seed(0)
    model = build_model(ModelConfig(grid_shape=SHAPE, **MODEL)).eval()
    out = model.deformation.decoder.out
    with torch.no_grad():                 # centred displacements of ~2 mm on a random group
        out.weight.copy_(torch.randn(out.weight.shape, generator=torch.Generator().manual_seed(1)))
        images = torch.rand((3, 1) + SHAPE, generator=torch.Generator().manual_seed(2))
        x = torch.randn(2000, 3) * 6.0
        dmax = float((model.maps(model.encode(images), x) - x).abs().max())
        out.weight.mul_(2.0 / max(dmax, 1e-8))
    return model.train().to(device)


def _val_group(images, labels, parcels=True):
    g = ValGroup(torch.from_numpy(images)[:, None], torch.from_numpy(labels))
    if parcels:
        g.parcels = torch.from_numpy(_parcels(labels))
    return g


def _same(a, b):
    return a == b or (math.isnan(a) and math.isnan(b))


@pytest.mark.parametrize("kind", ["svf_nores", "svf_res", "centered_disp"])
def test_opt_in_keys_leave_existing_keys_bit_for_bit(device, rng, kind, caplog):
    """AC 9: with subject pairs and parcels on, every existing key is bit-for-bit today's."""
    model = _plain_model(kind, device)
    images, labels, _ = _group(rng, n=3)
    base = validate(model, [_val_group(images, labels, parcels=False)], model.grid, device, ncc_window=W, n_classes=5)
    g = _val_group(images, labels)
    with caplog.at_level("WARNING", logger="inrgroup.validate"):
        ext = validate(model, [g], model.grid, device, ncc_window=W, n_classes=5, subject_pairs=True, parcels=PTABLE)
        again = validate(model, [g], model.grid, device, ncc_window=W, n_classes=5, subject_pairs=True,
                         parcels=PTABLE)
    new = SPAIR_METRICS + PARCEL_METRICS + PARCEL_SPAIR_METRICS
    assert set(base) == {"val/" + m for m in METRICS} | {"val/%s_identity" % m for m in METRICS}
    assert set(ext) == set(base) | {"val/" + m for m in new} | {"val/%s_identity" % m for m in new}
    assert set(metric_names(True, True)) == set(METRICS + new)
    for k, v in base.items():
        assert _same(ext[k], v), (k, ext[k], v)
        assert _same(again[k], v), (k, again[k], v)
    assert base["val/pair_dice"] != base["val/pair_dice_identity"]          # the fields move the labels
    assert ext["val/spair_fold_pct_identity"] == 0.0 and ext["val/inv_residual_mm_identity"] == 0.0
    assert ext["val/inv_residual_mm"] > 0 and math.isfinite(ext["val/parcel_spair_dice_cortical"])
    warns = [r for r in caplog.records if "not in the label table" in r.getMessage()]
    assert len(warns) == 1 and str(UNKNOWN_ID) in warns[0].getMessage()
    print("\nT9 %s %s: spair Dice %.4f (identity %.4f), parcel spair %.4f, inv residual %.4f mm" % (
        kind, device.type, ext["val/spair_dice"], ext["val/spair_dice_identity"], ext["val/parcel_spair_dice"],
        ext["val/inv_residual_mm"]))


@pytest.fixture(scope="module")
def fine_val(tmp_path_factory):
    root = str(tmp_path_factory.mktemp("val_fine_export"))
    write_npy_export(root, n_train=2, n_val=6, shape=SHAPE, seed=3, fine_labels=True)
    rows = read_manifest(os.path.join(root, "export_manifest.csv"))
    return {"root": root, "train18": case_files(rows, root, "val", "train18"),
            "synthfine": case_files(rows, root, "val", "synthfine")}


def test_parcel_keys_equal_val_parcel_dice_functions(device, fine_val):
    """AC 7 (parcels): the parcel keys equal the T2 tool's functions on the same fields."""
    from tests.test_val_parcel_dice import VP
    groups = build_val_groups(fine_val["train18"], 3, 2)
    attach_parcels(groups, fine_val["synthfine"])
    assert all(g.parcels.dtype == torch.uint8 and g.parcels.shape == g.labels.shape for g in groups)
    assert any(not torch.equal(g.parcels, g.labels) for g in groups)
    table = VP.read_label_table(os.path.join(fine_val["root"], VP.LUT_NAME), "synthfine")
    model = _plain_model("svf_nores", device)
    out = validate(model, groups, model.grid, device, ncc_window=W, n_classes=5, parcels=table)
    warped, ident = [], []
    with torch.no_grad():
        for g in groups:
            fwd = FL.dense_maps(model, model.encode(g.images.to(device)), model.grid, device=device)
            parc = g.parcels.to(device)
            warped.append(VP.dice_arrays(FL.warp_nearest(parc, fwd, model.grid), table["ids"]))
            ident.append(VP.dice_arrays(parc, table["ids"]))
    m, _, _ = VP.summarize(warped, table)
    m_id, _, _ = VP.summarize(ident, table)
    for key in ("pair_dice", "pair_dice_cortical", "tmpl_dice_loo", "tmpl_dice_loo_cortical"):
        assert abs(out["val/parcel_" + key] - m[key]) <= 1e-12, key
        assert abs(out["val/parcel_%s_identity" % key] - m_id[key]) <= 1e-12, key
    assert out["val/parcel_pair_dice"] != out["val/parcel_pair_dice_identity"]
    assert not any(k.startswith("val/spair") for k in out)
    # mismatching cases / missing maps are rejected
    with pytest.raises(ValueError, match="do not match"):
        attach_parcels(build_val_groups(fine_val["train18"], 3, 2), list(reversed(fine_val["synthfine"])))
    with pytest.raises(ValueError, match="attach_parcels"):
        validate(model, build_val_groups(fine_val["train18"], 3, 2), model.grid, device, parcels=table)


@pytest.mark.parametrize("mode", ["frozen", "recursive"])
def test_cascade_validation_keys(device, rng, mode, monkeypatch):
    """Cascade validation: val keys of the composed fields, _pass1 keys of the pass-1 field, the
    frozen stage's pass-1 metrics computed once per group."""
    from tests.test_cascade import _svf
    if mode == "frozen":
        model = _svf(shape=SHAPE, residual=True, seed=3, vel_std=0.5, dec_std=0.2).to(device)
        rt = C.CascadeRuntime("frozen", model, frozen=C.FrozenStage(_svf(shape=SHAPE, vel_std=0.5).to(device)))
    else:
        model = _svf(shape=SHAPE, seed=5, vel_std=0.5).to(device)
        rt = C.CascadeRuntime("recursive", model, passes=2)
    images, labels, _ = _group(rng, n=3)
    g = _val_group(images, labels, parcels=False)
    calls = []
    real = V.group_metrics

    def counting(*a, **k):
        calls.append(1)
        return real(*a, **k)

    monkeypatch.setattr(V, "group_metrics", counting)
    out = validate(model, [g], model.grid, device, ncc_window=W, n_classes=5, cascade=rt, subject_pairs=True)
    first = len(calls)
    again = validate(model, [g], model.grid, device, ncc_window=W, n_classes=5, cascade=rt, subject_pairs=True)
    second = len(calls) - first
    assert (first, second) == ((3, 1) if mode == "frozen" else (3, 2))
    names = METRICS + SPAIR_METRICS
    assert set(out) == {"val/%s%s" % (m, s) for m in names for s in ("", "_identity", "_pass1")}
    ti, tl = torch.from_numpy(images)[:, None].to(device), torch.from_numpy(labels).to(device)
    cf = rt.dense_fields(ti, inverses=True)
    ref = real(ti, tl, cf.fwd, model.grid, 5, W)
    ref.update(subject_pair_metrics(ti, tl, cf.fwd, cf.inv, model.grid, 5))
    ref1 = real(ti, tl, cf.pass1_fwd, model.grid, 5, W)
    ref1.update(subject_pair_metrics(ti, tl, cf.pass1_fwd, cf.pass1_inv, model.grid, 5))
    for m in names:
        assert abs(out["val/" + m] - ref[m]) <= 1e-9, (m, out["val/" + m], ref[m])
        assert abs(out["val/%s_pass1" % m] - ref1[m]) <= 1e-9, (m, out["val/%s_pass1" % m], ref1[m])
        assert abs(again["val/" + m] - out["val/" + m]) <= 1e-9, m
        if mode == "frozen":                                          # the cached stage-1 metrics
            assert again["val/%s_pass1" % m] == out["val/%s_pass1" % m], m
    assert out["val/pair_dice"] != out["val/pair_dice_pass1"]
    print("\nT9 cascade %s %s: pair Dice %.4f (pass 1 %.4f, identity %.4f), spair Dice %.4f (pass 1 %.4f), "
          "inv residual %.4f mm" % (mode, device.type, out["val/pair_dice"], out["val/pair_dice_pass1"],
                                    out["val/pair_dice_identity"], out["val/spair_dice"], out["val/spair_dice_pass1"],
                                    out["val/inv_residual_mm"]))


# ------------------------------------------------------------------ implicit group stage (FEAT-002, design 5.2)
def _stage_model_val(device, frozen):
    """A stage model on SHAPE with a random velocity head and stage output (max dense |w| ~1 mm)."""
    from tests.test_stage import _scale_out, _stage_model
    model = _stage_model("aligned", vel_std=0.3, shape=SHAPE).to(device).eval()
    with torch.no_grad():
        images = torch.rand((3, 1) + SHAPE, generator=torch.Generator().manual_seed(2)).to(device)
        _scale_out(model, model.encode(images), device, 1.0)
    if frozen:
        model.freeze_coarse()
    return model


@pytest.mark.parametrize("passes", [1, 2], ids=["single", "v2"])
@pytest.mark.parametrize("frozen", [True, False], ids=["stage", "all"])
def test_stage_validation_keys(device, rng, passes, frozen, monkeypatch):
    """Every key of metric_names(True, True) plus _coarse (and _pass1 for V2) and the two stage keys, all
    finite; the coarse metrics are computed once over two calls with a frozen coarse model, twice otherwise;
    stage_lattice with a plain model raises."""
    model = _stage_model_val(device, frozen)
    rt = C.CascadeRuntime("recursive", model, passes=2) if passes == 2 else None
    images, labels, _ = _group(rng, n=3)
    g = _val_group(images, labels)
    calls = []
    real = V._field_metrics

    def counting(*a, **k):
        calls.append(1)
        return real(*a, **k)

    monkeypatch.setattr(V, "_field_metrics", counting)
    kw = dict(ncc_window=W, n_classes=5, cascade=rt, subject_pairs=True, parcels=PTABLE)
    out = validate(model, [g], model.grid, device, **kw)
    first = len(calls)
    again = validate(model, [g], model.grid, device, stage_lattice=(5, 2), **kw)
    second = len(calls) - first
    per_call = 2 + (passes == 2)
    assert (first, second) == (per_call, per_call - 1 if frozen else per_call)
    names = metric_names(True, True)
    suffixes = ("", "_identity", "_coarse") + (("_pass1",) if passes == 2 else ())
    assert set(out) == {"val/%s%s" % (m, s) for m in names for s in suffixes} | {"val/stage_disp_mm",
                                                                                  "val/stage_lattice_err_mm"}
    assert set(again) == set(out)
    assert all(math.isfinite(v) for v in out.values()), {k: v for k, v in out.items() if not math.isfinite(v)}
    assert 0.02 < out["val/stage_disp_mm"] < 2.0 and out["val/stage_lattice_err_mm"] <= 1e-3
    assert again["val/stage_lattice_err_mm"] <= 1e-3
    for m in names:
        assert abs(again["val/" + m] - out["val/" + m]) <= 1e-9, m
        if frozen:
            assert again["val/%s_coarse" % m] == out["val/%s_coarse" % m], m
    assert out["val/lncc_tmpl"] != out["val/lncc_tmpl_coarse"]
    print("\nstage val %s %s %s: pair Dice %.4f (coarse %.4f), LNCC %.4f (coarse %.4f), stage disp %.3f mm, "
          "lattice err %.2e / %.2e mm" % (device.type, "V2" if passes == 2 else "single", "stage" if frozen else "all",
                                          out["val/pair_dice"], out["val/pair_dice_coarse"], out["val/lncc_tmpl"],
                                          out["val/lncc_tmpl_coarse"], out["val/stage_disp_mm"],
                                          out["val/stage_lattice_err_mm"], again["val/stage_lattice_err_mm"]))
    plain = _plain_model("svf_nores", device)
    with pytest.raises(ValueError, match="stage_lattice"):
        validate(plain, [g], plain.grid, device, ncc_window=W, n_classes=5, stage_lattice=(11, 3))


def test_stage_dense_fields_composition(device, rng):
    """stage_dense_fields: fwd_i = compose_forward(s_i, parts_i), inv_i = compose_mm(inv_c_i, e_i) with the
    pairs of StageFields; the stage metrics read the same pairs."""
    model = _stage_model_val(device, frozen=True)
    images, _, _ = _group(rng, n=3)
    img = torch.from_numpy(images)[:, None].to(device)
    lat = V.stage_val_lattice(img, model.grid, 5, 3)
    assert lat[0].shape == (32 * 125, 3) and lat[1].shape == (32 * 11 ** 3, 3) and lat[2] == (32, 5, 5, 5)
    assert int(lat[1].min()) >= 0 and all(int(lat[1][:, a].max()) < SHAPE[a] for a in range(3))
    with torch.no_grad():
        sd = V.stage_dense_fields(model, img, model.grid, device, inverses=True, lattice=lat)
        for i in range(3):
            s_i, e_i = sd.fields.pair(i)
            assert torch.equal(sd.fwd[i], RC.compose_mm(s_i, sd.fwd_coarse[i], model.grid))
            assert torch.equal(sd.inv[i], RC.compose_mm(sd.inv_coarse[i], e_i, model.grid))
    assert sd.pass1_fwd is None and len(sd.parts) == 1 and sd.parts[0] is sd.fwd_coarse
    assert set(sd.stage_metrics) == {"stage_disp_mm", "stage_lattice_err_mm"}
    def resid(f, i):
        return RC.pair_residual_stats(f[0], f[1], model.grid, mask=img[i, 0] > 0)["residual_mean_mm"]
    final = [resid((sd.fwd[i], sd.inv[i]), i) for i in range(3)]
    coarse = [resid((sd.fwd_coarse[i], sd.inv_coarse[i]), i) for i in range(3)]
    stage = [resid(sd.fields.pair(i), i) for i in range(3)]
    print("\nstage dense %s: inverse residual mean final %s / coarse %s / stage pair %s mm" % (
        device.type, ["%.2e" % r for r in final], ["%.2e" % r for r in coarse], ["%.2e" % r for r in stage]))
    # The random coarse model is rough (residual ~0.4 mm); the stage pair itself inverts to ~1e-2 mm.
    assert max(stage) <= 0.03 and all(f <= c + 0.05 for f, c in zip(final, coarse))
