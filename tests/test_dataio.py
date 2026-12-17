import importlib.util
import json
import os
import sys

import numpy as np
import pytest
import torch

from inrgroup import dataio
from inrgroup.synthetic import make_phantom_group, write_npy_export, write_processed

SHAPE = (24, 28, 24)


@pytest.fixture(scope="module")
def export(tmp_path_factory):
    root = str(tmp_path_factory.mktemp("export"))
    write_npy_export(root, n_train=7, n_val=3, shape=SHAPE, seed=1)
    return root


def _sibling_evaluate():
    """The sibling evaluator package (imported from its clone without writing bytecode), or None."""
    cur = os.path.dirname(os.path.abspath(__file__))
    while True:
        cand = os.path.join(cur, "brain-group-rad")
        if os.path.isfile(os.path.join(cand, "evaluation", "evaluate.py")):
            break
        parent = os.path.dirname(cur)
        if parent == cur:
            return None
        cur = parent
    if importlib.util.find_spec("nibabel") is None:
        return None
    old_path, old_bc = list(sys.path), sys.dont_write_bytecode
    saved = {k: v for k, v in sys.modules.items() if k == "evaluation" or k.startswith("evaluation.")}
    sys.dont_write_bytecode = True
    sys.path.insert(0, cand)
    try:
        for k in saved:
            del sys.modules[k]
        import evaluation.evaluate as ev
        return ev
    except Exception:
        return None
    finally:
        sys.path[:] = old_path
        sys.dont_write_bytecode = old_bc
        for k in [k for k in sys.modules if k == "evaluation" or k.startswith("evaluation.")]:
            del sys.modules[k]
        sys.modules.update(saved)


def test_phantom_group():
    t_img, t_lab, images, labels, fields = make_phantom_group(4, (40, 48, 40), seed=0, max_disp_vox=2.5)
    assert images.shape == (4, 40, 48, 40) and images.dtype == np.float32
    assert labels.dtype == np.uint8 and fields.shape == (4, 40, 48, 40, 3)
    assert images.min() >= 0.0 and images.max() <= 1.0
    assert len(np.unique(labels)) >= 5                      # background + >= 4 classes
    assert np.all((images > 0) == (labels > 0))             # background exactly 0
    for v in (images, t_img[None]):
        assert not v[:, :3].any() and not v[:, -3:].any()
        assert not v[:, :, :3].any() and not v[:, :, -3:].any()
        assert not v[..., :3].any() and not v[..., -3:].any()
    assert np.abs(np.sqrt((fields ** 2).sum(-1)).max() - 2.5) < 1e-4
    # Different subjects differ (independent displacements).
    assert (labels[0] != labels[1]).mean() > 0.005


def test_manifest_and_case_files(export):
    rows = dataio.read_manifest(os.path.join(export, dataio.MANIFEST_NAME))
    assert len(rows) == 10
    for col in ("dataset", "subject_dir", "subject", "contrast", "split", "image_l1", "shape_l1", "labels_l1"):
        assert col in rows[0]
    assert rows[0]["labels_l1"] == "labels_train18.npy;labels_synthfine.npy"
    train = dataio.case_files(rows, export, "train", shape=SHAPE)
    val = dataio.case_files(rows, export, "val")
    allc = dataio.case_files(rows, export, None)
    assert len(train) == 7 and len(val) == 3 and len(allc) == 10
    case, img, lab = train[0]
    assert case == "case_0000"
    assert img == os.path.join(export, "lumir_ants", "case_0000", "image.npy")
    assert lab.endswith("labels_train18.npy") and os.path.isfile(lab)
    fine = dataio.case_files(rows, export, "train", label_set="synthfine")
    assert fine[0][2].endswith("labels_synthfine.npy")
    with pytest.raises(ValueError, match="shape_l1"):
        dataio.case_files(rows, export, "train", shape=(160, 224, 192))
    bad = [dict(r) for r in rows]
    bad[2]["labels_l1"] = "labels_synthfine.npy"
    with pytest.raises(ValueError, match="case_0002"):
        dataio.case_files(bad, export, "train")
    mask = dataio.load_fg_mask(os.path.join(export, dataio.TEMPLATE_MASK))
    assert mask.dtype == bool and mask.shape == SHAPE and mask.any()
    assert dataio.load_fg_mask("none") is None


def test_dataset_and_loader(export):
    rows = dataio.read_manifest(os.path.join(export, dataio.MANIFEST_NAME))
    ds = dataio.GroupDataset(dataio.case_files(rows, export, "train"))
    img, lab = ds[0]
    assert img.shape == (1,) + SHAPE and img.dtype == torch.float32
    assert lab.shape == SHAPE and lab.dtype == torch.uint8
    sampler = dataio.GroupBatchSampler(len(ds), 3, seed=0)
    for workers in (0, 2):
        loader = dataio.make_loader(ds, sampler, workers=workers)
        it = iter(loader)
        images, labels = next(it)
        assert images.shape == (3, 1) + SHAPE and images.dtype == torch.float32
        assert labels.shape == (3,) + SHAPE and labels.dtype == torch.uint8
        first = sampler.group(0)
        assert torch.equal(images[1], ds[first[1]][0])
        del it, loader


def test_group_batch_sampler():
    s = dataio.GroupBatchSampler(10, 3, seed=5)
    assert s.steps_per_epoch == 3
    groups = [s.group(t) for t in range(9)]
    for g in groups:
        assert len(g) == 3 and len(set(g)) == 3
    for e in range(3):                                   # each epoch: distinct cases, tail dropped
        flat = sum(groups[3 * e:3 * e + 3], [])
        assert len(set(flat)) == 9
    assert groups[0:3] != groups[3:6]                    # reshuffled per epoch
    it = iter(s)
    assert [next(it) for _ in range(9)] == groups
    r = dataio.GroupBatchSampler(10, 3, seed=5, start_step=4)
    it = iter(r)
    assert [next(it) for _ in range(5)] == groups[4:9]
    assert dataio.GroupBatchSampler(10, 3, seed=6).group(0) != groups[0] or \
        dataio.GroupBatchSampler(10, 3, seed=6).group(1) != groups[1]
    with pytest.raises(ValueError):
        dataio.GroupBatchSampler(2, 3)


def test_find_subjects(tmp_path):
    root = str(tmp_path / "processed")
    names = write_processed(root, 4, (24, 28, 24), seed=2)
    subs = dataio.find_subjects(root)
    assert [s["subject"] for s in subs] == names
    assert [s["dir"] for s in subs] == [n + "_T1w" for n in names]
    assert all(os.path.isfile(s["image"]) and os.path.isfile(s["labels"]) for s in subs)
    import nibabel as nib
    lab = np.asarray(nib.load(subs[0]["labels"]).dataobj)
    assert (lab >= 1000).any()
    # No meta.json: the folder name without _T1w; meta without a subject: the folder name.
    os.remove(os.path.join(root, "S001_T1w", "meta.json"))
    with open(os.path.join(root, "S002_T1w", "meta.json"), "w") as f:
        json.dump({"row": {}}, f)
    os.makedirs(os.path.join(root, "empty_dir"))
    subs = dataio.find_subjects(root)
    assert [s["subject"] for s in subs] == ["S000", "S001", "S002_T1w", "S003"]
    sf = str(tmp_path / "subjects.txt")
    with open(sf, "w") as f:
        f.write("# comment\nS003\nS000_T1w  # by folder\n\n")
    subs_f = dataio.find_subjects(root, subjects_file=sf)
    assert [s["dir"] for s in subs_f] == ["S003_T1w", "S000_T1w"]
    ev = _sibling_evaluate()
    if ev is not None:
        assert ev.find_subjects(root, "dkt31aseg") == subs
        assert ev.find_subjects(root, "dkt31aseg", sf) == subs_f
    with open(sf, "w") as f:
        f.write("S009\n")
    with pytest.raises(ValueError):
        dataio.find_subjects(root, subjects_file=sf)
    with pytest.raises(FileNotFoundError):
        dataio.find_subjects(root, label_name="synthseg")
    one = str(tmp_path / "one")
    write_processed(one, 1, (24, 28, 24))
    with pytest.raises(ValueError):
        dataio.find_subjects(one)


def test_npy_export_fine_labels(export, tmp_path):
    from inrgroup.synthetic import PROCESSED_LUT
    root = str(tmp_path / "fine")
    write_npy_export(root, n_train=7, n_val=3, shape=SHAPE, seed=1, fine_labels=True)
    with open(os.path.join(root, "label_luts.json")) as f:
        luts = json.load(f)
    assert luts["remap_labels"] is True and list(luts["luts"]) == ["synthfine"]
    lut = luts["luts"]["synthfine"]
    assert lut["n_labels"] == 9 and lut["dtype"] == "uint8"
    assert lut["map"] == {str(PROCESSED_LUT[j]): j for j in range(9)}
    assert set(lut["names"]) == set(lut["map"]) and lut["names"]["0"] == "background"
    assert sum(1000 <= int(r) < 3000 for r in lut["map"]) == 4
    half = SHAPE[0] // 2
    for case in ("case_0000", "case_0008"):
        coarse = np.load(os.path.join(root, "lumir_ants", case, "labels_train18.npy"))
        fine = np.load(os.path.join(root, "lumir_ants", case, "labels_synthfine.npy"))
        assert fine.dtype == np.uint8 and fine.shape == SHAPE
        c = coarse.astype(np.int32)
        assert np.array_equal(fine[:half], np.where(c[:half] > 0, 2 * c[:half] - 1, 0))
        assert np.array_equal(fine[half:], np.where(c[half:] > 0, 2 * c[half:], 0))
        assert set(np.unique(fine).tolist()) <= set(range(9)) and len(np.unique(fine)) > 5
        # Same phantom group and images as the default export of the same seed.
        assert np.array_equal(coarse, np.load(os.path.join(export, "lumir_ants", case, "labels_train18.npy")))
    # Default: no LUT file, synthfine = train18.
    assert not os.path.exists(os.path.join(export, "label_luts.json"))
    a = np.load(os.path.join(export, "lumir_ants", "case_0001", "labels_synthfine.npy"))
    b = np.load(os.path.join(export, "lumir_ants", "case_0001", "labels_train18.npy"))
    assert np.array_equal(a, b)
    with pytest.raises(ValueError):
        write_npy_export(str(tmp_path / "bad"), 1, 1, SHAPE, n_classes=5, fine_labels=True)
