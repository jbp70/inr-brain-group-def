"""scripts/val_parcel_dice.py (test T2): parcel Dice vs a numpy reference, cortical grouping, CLI."""
import importlib.util
import json
import math
import os
import subprocess
import sys

import numpy as np
import pytest
import torch

from inrgroup import compat
from inrgroup import fields as FL
from inrgroup.coords import Grid
from inrgroup.dataio import case_files, read_manifest
from inrgroup.model import ModelConfig, build_model
from inrgroup.synthetic import make_phantom_group, write_npy_export
from inrgroup.validate import build_val_groups, group_metrics
from tests.test_export import _small_checkpoint, _small_svf_checkpoint

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SCRIPT = os.path.join(REPO, "scripts", "val_parcel_dice.py")
SHAPE = (24, 28, 24)


def _module():
    spec = importlib.util.spec_from_file_location("val_parcel_dice", SCRIPT)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


VP = _module()


# ------------------------------------------------------------------ numpy reference
def _np_dice(a, b, ids):
    out = []
    for lab in ids:
        ca, cb = int((a == lab).sum()), int((b == lab).sum())
        out.append(float("nan") if ca + cb == 0 else 2.0 * int(((a == lab) & (b == lab)).sum()) / (ca + cb))
    return out


def _np_vote(wl, skip):
    """Majority vote of all subjects but ``skip``; ties to the smaller label (argmax takes the first)."""
    others = np.stack([wl[k] for k in range(len(wl)) if k != skip])
    vals = np.unique(wl)
    counts = np.stack([(others == v).sum(0) for v in vals])
    return vals[np.argmax(counts, 0)]


def _mean_finite(v):
    v = [x for x in v if not math.isnan(x)]
    return sum(v) / len(v) if v else float("nan")


def _np_reference(groups_wl, ids, cortical):
    subsets = {"": [True] * len(ids), "_cortical": list(cortical), "_noncortical": [not c for c in cortical]}
    per_group, pairs_all, subj_all = [], [], []
    for wl in groups_wl:
        n = len(wl)
        rows = {"pair_dice": [_np_dice(wl[i], wl[j], ids) for i in range(n) for j in range(i + 1, n)],
                "tmpl_dice_loo": [_np_dice(wl[i], _np_vote(wl, i), ids) for i in range(n)]}
        g = {}
        for kind, rr in rows.items():
            for suffix, sel in subsets.items():
                g[kind + suffix] = _mean_finite([_mean_finite([x for x, s in zip(r, sel) if s]) for r in rr])
        per_group.append(g)
        pairs_all += rows["pair_dice"]
        subj_all += rows["tmpl_dice_loo"]
    metrics = {k: _mean_finite([g[k] for g in per_group]) for k in per_group[0]}
    per_label = []
    for c in range(len(ids)):
        p = [r[c] for r in pairs_all]
        t = [r[c] for r in subj_all]
        per_label.append({"pair_dice": _mean_finite(p), "tmpl_dice_loo": _mean_finite(t),
                          "n_pairs": sum(not math.isnan(x) for x in p), "n_subjects": sum(not math.isnan(x) for x in t)})
    return metrics, per_label


def _close(a, b, tol=1e-12):
    if a is None or b is None or (isinstance(a, float) and math.isnan(a)) or (isinstance(b, float) and math.isnan(b)):
        na = a is None or math.isnan(a)
        nb = b is None or math.isnan(b)
        return na and nb
    return abs(a - b) <= tol


def _check(metrics, per_label, ref_metrics, ref_per_label, suffix=""):
    for k, v in ref_metrics.items():
        assert _close(metrics[k + suffix], v), (k + suffix, metrics[k + suffix], v)
    for a, b in zip(per_label, ref_per_label):
        assert _close(a["pair_dice" + suffix], b["pair_dice"]) and _close(a["tmpl_dice_loo" + suffix], b["tmpl_dice_loo"])
        if not suffix:
            assert a["n_pairs"] == b["n_pairs"] and a["n_subjects"] == b["n_subjects"]


def _table(ids, cortical):
    return {"ids": list(ids), "raw_ids": [1000 + i if c else i for i, c in zip(ids, cortical)],
            "names": [str(i) for i in ids], "cortical": list(cortical)}


# ------------------------------------------------------------------ core functions
def test_dice_and_summary_equal_numpy_reference(device):
    g = torch.Generator().manual_seed(4)
    groups = [torch.randint(0, 7, (4, 6, 7, 5), generator=g), torch.randint(0, 5, (3, 6, 7, 5), generator=g)]
    ids = [1, 2, 3, 4, 5, 9]                         # 9 absent everywhere, 5 absent in group 1
    cortical = [True, False, True, False, True, False]
    arrays = [VP.dice_arrays(wl.to(device), ids) for wl in groups]
    assert arrays[0][0].shape == (6, 6) and arrays[0][1].shape == (4, 6) and arrays[1][0].shape == (3, 6)
    metrics, per_label, per_group = VP.summarize(arrays, _table(ids, cortical))
    ref_m, ref_pl = _np_reference([wl.numpy() for wl in groups], ids, cortical)
    _check(metrics, per_label, ref_m, ref_pl)
    assert per_label[5]["n_pairs"] == 0 and math.isnan(per_label[5]["pair_dice"])
    assert per_label[4]["n_pairs"] == 6 and per_label[4]["n_subjects"] == 4
    assert len(per_group) == 2 and set(metrics) == {k + s for k in VP.KINDS for s in VP.SUBSETS}


def test_cortical_grouping_and_label_table(tmp_path, device):
    lut = {"remap_labels": True, "luts": {"synthfine": {"n_labels": 4, "map": {"0": 0, "1002": 1, "17": 2, "2002": 3},
                                                        "names": {"0": "bg", "1002": "ctx-lh-x", "17": "hippo",
                                                                  "2002": "ctx-rh-x"}}}}
    path = str(tmp_path / "luts.json")
    with open(path, "w") as f:
        json.dump(lut, f)
    table = VP.read_label_table(path, "synthfine")
    assert table["ids"] == [1, 2, 3] and table["raw_ids"] == [1002, 17, 2002]
    assert table["cortical"] == [True, False, True] and table["names"] == ["ctx-lh-x", "hippo", "ctx-rh-x"]
    # Cortical ids agree everywhere, the non-cortical id sits in disjoint regions.
    wl = torch.zeros((3, 8, 6, 6), dtype=torch.uint8)
    wl[:, :2] = 1
    wl[:, 2:4] = 3
    for i in range(3):
        wl[i, 4 + i:5 + i] = 2
    metrics, _, _ = VP.summarize([VP.dice_arrays(wl.to(device), table["ids"])], table)
    assert metrics["pair_dice_cortical"] == 1.0 and metrics["tmpl_dice_loo_cortical"] == 1.0
    assert metrics["pair_dice_noncortical"] == 0.0 and metrics["tmpl_dice_loo_noncortical"] == 0.0
    assert metrics["pair_dice"] == pytest.approx(2.0 / 3.0, abs=1e-12)
    for bad in ({"remap_labels": True, "luts": {"synthfine": {"map": {"0": 0, "2": 1, "41": 1}}}},
                {"remap_labels": True, "luts": {"train18": {"map": {"0": 0, "2": 1}}}},
                {"remap_labels": False, "luts": {"synthfine": {"map": {"0": 0, "2": 1}}}}):
        with open(path, "w") as f:
            json.dump(bad, f)
        with pytest.raises(ValueError):
            VP.read_label_table(path, "synthfine")
    with pytest.raises(ValueError, match="not found"):
        VP.read_label_table(str(tmp_path / "missing.json"))


def test_overall_equals_validate_group_metrics(device):
    _, _, images, labels, _ = make_phantom_group(4, SHAPE, seed=6, n_classes=4)
    grid = Grid(SHAPE)
    p = torch.stack(torch.meshgrid(*[torch.arange(n, dtype=torch.float32) for n in SHAPE], indexing="ij"), -1)
    fwd = torch.zeros((4,) + SHAPE + (3,))
    for i in range(4):
        fwd[i] = (1.5 * torch.sin(p[..., 1] / 4.0 + i))[..., None] * torch.tensor([1.0, -0.5, 0.7])
    fwd = fwd.to(device)
    images_t = torch.from_numpy(images)[:, None].to(device)
    labels_t = torch.from_numpy(labels).to(device)
    ref = group_metrics(images_t, labels_t, fwd, grid, n_classes=5)
    wl = FL.warp_nearest(labels_t, fwd, grid)
    ids = [1, 2, 3, 4]
    metrics, _, _ = VP.summarize([VP.dice_arrays(wl, ids)], _table(ids, [False] * 4))
    assert abs(ref["pair_dice"] - metrics["pair_dice"]) <= 1e-12
    assert abs(ref["tmpl_dice_loo"] - metrics["tmpl_dice_loo"]) <= 1e-12
    assert metrics["pair_dice"] < 0.999                 # the field moves the labels


# ------------------------------------------------------------------ CLI
@pytest.fixture(scope="module")
def fine_export(tmp_path_factory):
    root = str(tmp_path_factory.mktemp("parc_export"))
    write_npy_export(root, n_train=2, n_val=6, shape=SHAPE, seed=3, fine_labels=True)
    plain = str(tmp_path_factory.mktemp("parc_export_plain"))
    write_npy_export(plain, n_train=2, n_val=6, shape=SHAPE, seed=3)
    d = tmp_path_factory.mktemp("parc_ckpt")
    cks = {"disp": str(d / "disp.pt"), "svf": str(d / "svf.pt"), "other": str(d / "other.pt")}
    _small_checkpoint(cks["disp"], SHAPE)
    ck = compat.torch_load(cks["disp"])     # ~0.6 mm -> ~1.8 mm: the nearest-neighbour labels move
    ck["model"]["deformation.decoder.out.weight"] = ck["model"]["deformation.decoder.out.weight"] * 3.0
    torch.save(ck, cks["disp"])
    _small_svf_checkpoint(cks["svf"], SHAPE, coarse_mm=2.0)
    _small_checkpoint(cks["other"], (24, 28, 20))
    return {"root": root, "plain": plain, "ckpt": cks}


def _cli(export, ckpt, out, extra=()):
    cmd = [sys.executable, SCRIPT, "--checkpoint", ckpt, "--export-root", export, "--device", "cpu",
           "--val-n", "3", "--val-groups", "2", "--out", str(out)] + list(extra)
    return subprocess.run(cmd, cwd=REPO, capture_output=True, text=True, timeout=600, stdin=subprocess.DEVNULL)


@pytest.mark.parametrize("kind", ["disp", "svf"])
def test_cli_equals_reference(fine_export, tmp_path, kind):
    root, ck_path = fine_export["root"], fine_export["ckpt"][kind]
    out = tmp_path / "parc.json"
    res = _cli(root, ck_path, out)
    assert res.returncode == 0, res.stdout[-3000:] + res.stderr[-3000:]
    assert "pair Dice" in res.stdout
    with open(out) as f:
        rep = json.load(f)
    assert rep["labels"]["count"] == 8 and rep["labels"]["cortical"] == 4 and rep["labels"]["unknown_ids"] == []
    assert [g["size"] for g in rep["groups"]] == [3, 3] and rep["label_set"] == "synthfine"
    assert sum(p["cortical"] for p in rep["per_label"]) == 4
    assert all((1000 <= p["raw_id"] < 3000) == p["cortical"] for p in rep["per_label"])
    # Reference: the same groups, fields and chunks, numpy Dice.
    ck = compat.torch_load(ck_path)
    model = build_model(ModelConfig.from_dict(ck["model_config"])).eval()
    model.load_state_dict(ck["model"])
    files = case_files(read_manifest(os.path.join(root, "export_manifest.csv")), root, "val", "synthfine")
    groups = build_val_groups(files, 3, 2)
    assert [g["cases"] for g in rep["groups"]] == [g.names for g in groups]
    wls, raws = [], []
    with torch.no_grad():
        for g in groups:
            feats = model.encode(g.images, chunk=8, store_device=torch.device("cpu"))
            fwd = FL.dense_maps(model, feats, model.grid, 131072, 8, device="cpu")
            wls.append(FL.warp_nearest(g.labels, fwd, model.grid).numpy())
            raws.append(g.labels.numpy())
    ids = [p["id"] for p in rep["per_label"]]
    cortical = [p["cortical"] for p in rep["per_label"]]
    assert ids == list(range(1, 9))
    ref_m, ref_pl = _np_reference(wls, ids, cortical)
    _check(rep["metrics"], rep["per_label"], ref_m, ref_pl)
    id_m, id_pl = _np_reference(raws, ids, cortical)
    _check(rep["metrics"], rep["per_label"], id_m, id_pl, suffix="_identity")
    print("\n%s: pair Dice %.4f (cort %.4f / non %.4f), identity %.4f" % (
        kind, rep["metrics"]["pair_dice"], rep["metrics"]["pair_dice_cortical"],
        rep["metrics"]["pair_dice_noncortical"], rep["metrics"]["pair_dice_identity"]))
    assert rep["metrics"]["pair_dice"] != rep["metrics"]["pair_dice_identity"]


def test_cli_cascade_checkpoint(fine_export, tmp_path):
    """A V1 cascade checkpoint (plain svf nores stage 2 + 'cascade' / 'frozen_stage'): the CLI
    Dice equals the reference on CascadeRuntime.dense_fields output; a corrupt stage 1 exits 2."""
    from inrgroup import cascade as C
    from tests.test_export import _small_svf_nores_checkpoint
    root = fine_export["root"]
    p1, p2 = str(tmp_path / "stage1.pt"), str(tmp_path / "stage2.pt")
    _small_svf_nores_checkpoint(p1, SHAPE, coarse_mm=2.0)
    _small_svf_nores_checkpoint(p2, SHAPE, coarse_mm=0.8)
    fs = C.FrozenStage.from_checkpoint(p1, "cpu")
    ck = compat.torch_load(p2)
    emb = fs.embedded()
    ck["cascade"] = C.CascadeConfig("frozen", 2, None, p1, fs.step, emb["fingerprint"]).to_dict()
    ck["frozen_stage"] = emb
    path = str(tmp_path / "cascade.pt")
    torch.save(ck, path)
    out = tmp_path / "parc.json"
    res = _cli(root, path, out)
    assert res.returncode == 0, res.stdout[-3000:] + res.stderr[-3000:]
    with open(out) as f:
        rep = json.load(f)
    model = build_model(ModelConfig.from_dict(ck["model_config"])).eval()
    model.load_state_dict(ck["model"])
    rt = C.load_runtime(ck, model, torch.device("cpu"))
    files = case_files(read_manifest(os.path.join(root, "export_manifest.csv")), root, "val", "synthfine")
    groups = build_val_groups(files, 3, 2)
    wls, plain = [], []
    with torch.no_grad():
        for g in groups:
            fwd = rt.dense_fields(g.images, encoder_chunk=8, point_chunk=131072, subject_chunk=8).fwd
            wls.append(FL.warp_nearest(g.labels, fwd, model.grid).numpy())
            feats = model.encode(g.images, chunk=8, store_device=torch.device("cpu"))
            plain.append(FL.warp_nearest(g.labels, FL.dense_maps(model, feats, model.grid, 131072, 8, device="cpu"),
                                         model.grid).numpy())
    ids = [p["id"] for p in rep["per_label"]]
    cortical = [p["cortical"] for p in rep["per_label"]]
    ref_m, ref_pl = _np_reference(wls, ids, cortical)
    _check(rep["metrics"], rep["per_label"], ref_m, ref_pl)
    plain_m, _ = _np_reference(plain, ids, cortical)
    print("\ncascade: pair Dice %.4f (stage 2 alone %.4f, identity %.4f)" % (
        rep["metrics"]["pair_dice"], plain_m["pair_dice"], rep["metrics"]["pair_dice_identity"]))
    assert rep["metrics"]["pair_dice"] != plain_m["pair_dice"]            # stage 1 is applied
    bad = dict(ck, frozen_stage=dict(emb, model=dict(emb["model"])))
    key = sorted(bad["frozen_stage"]["model"])[0]
    bad["frozen_stage"]["model"][key] = bad["frozen_stage"]["model"][key] + 1.0
    torch.save(bad, path)
    out2 = tmp_path / "bad.json"
    res = _cli(root, path, out2)
    assert res.returncode == 2 and "corrupt" in res.stderr, res.stderr[-2000:]
    assert not out2.exists()


def test_cli_exit_2(fine_export, tmp_path):
    root, cks = fine_export["root"], fine_export["ckpt"]
    out = tmp_path / "x.json"
    cases = ((root, str(tmp_path / "missing.pt"), [], "not found"),
             (fine_export["plain"], cks["disp"], [], "label_luts.json"),
             (root, cks["disp"], ["--label-set", "train18"], "train18"),
             (root, cks["other"], [], "shape_l1"),
             (root, cks["disp"], ["--val-groups", "0"], "val group"))
    for export, ck, extra, needle in cases:
        res = _cli(export, ck, out, extra)
        assert res.returncode == 2, (extra, res.stdout[-2000:], res.stderr[-2000:])
        assert needle in res.stderr, res.stderr[-2000:]
        assert not out.exists()


def test_cli_stage_checkpoint_refused(fine_export, tmp_path):
    """Implicit-stage checkpoints (single pass and V2) exit 2 before anything is written, with the
    --val-parcels hint (implicit-group-stage design 8.4)."""
    from tests.test_export import _cascade_checkpoint, _small_stage_checkpoint
    single = _small_stage_checkpoint(str(tmp_path / "stage.pt"), SHAPE)
    v2 = _cascade_checkpoint(str(tmp_path / "stage_v2.pt"), single, "recursive", 2)
    for ck in (single, v2):
        out = tmp_path / "stage.json"
        res = _cli(fine_export["root"], ck, out)
        assert res.returncode == 2, res.stderr[-2000:]
        assert "scripts/val_parcel_dice.py does not support implicit-stage models yet" in res.stderr
        assert "--val-parcels" in res.stderr and not out.exists()
