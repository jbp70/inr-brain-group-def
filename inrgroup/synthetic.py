"""Synthetic phantom groups and the on-disk layouts the code reads (tests, overfit, smoke checks).

* `make_phantom_group`: a blob template (sum of Gaussian blobs, as the sibling's MultiMorph
  self-test) under a smooth envelope that vanishes near the borders; labels by intensity
  thresholds; subject i = the template pulled through an independent smooth random displacement
  (voxels, max norm ``max_disp_vox``), its labels re-thresholded, plus noise inside the
  foreground. The background is exactly 0 (like skull-stripped data) and the foreground keeps an
  empty margin of >= 3 voxels at the borders (the evaluator's subject mask is image > 0).
* `write_npy_export`: the npy_v3 layout (export_manifest.csv with the real column names,
  lumir_ants/<case>/image.npy, labels_train18.npy, labels_synthfine.npy, template/template_mask.npy).
* `write_processed`: a processed NIfTI folder (<S>_T1w/image.nii.gz, labels_<name>.nii.gz,
  meta.json; identity affine), label ids include cortical ids >= 1000.
"""
import csv
import json
import os

import numpy as np
from scipy import ndimage

from .dataio import MANIFEST_NAME, TEMPLATE_MASK, shape_string

MANIFEST_COLUMNS = ("dataset", "subject_dir", "subject", "session", "contrast", "split", "npy_dir",
                    "image_l1", "shape_l1", "labels_l1", "spacing_l1")
# Phantom class -> processed label id (aseg-like ids and DKT cortical ids >= 1000).
PROCESSED_LUT = (0, 2, 1002, 17, 2002, 1028, 41, 2028, 10, 49)


def _envelope(shape, margin):
    """Separable taper: 0 within ``margin`` voxels of the border, rising smoothly to 1."""
    env = np.ones(shape, np.float64)
    for a, n in enumerate(shape):
        i = np.arange(n, dtype=np.float64)
        dist = np.minimum(i, n - 1 - i) - margin
        ramp = np.clip(dist / max(2.0, 0.15 * n), 0.0, 1.0)
        prof = np.sin(0.5 * np.pi * ramp) ** 2
        sh = [1, 1, 1]
        sh[a] = n
        env *= prof.reshape(sh)
    return env


def _blob_template(shape, rng, margin):
    shape = tuple(int(s) for s in shape)
    xx = np.indices(shape).astype(np.float64)
    blob = np.zeros(shape, np.float64)
    lo = np.array([margin + 2.0] * 3)
    hi = np.array(shape, np.float64) - margin - 3.0
    n_blobs = 24
    scale = min(shape) / 40.0
    for _ in range(n_blobs):
        c = rng.uniform(lo, hi)
        sig = rng.uniform(2.5, 5.0) * max(scale, 0.5)
        blob += rng.uniform(0.6, 1.0) * np.exp(-((xx - c[:, None, None, None]) ** 2).sum(0) / (2 * sig ** 2))
    blob *= _envelope(shape, margin)
    return blob / blob.max()


def _thresholds(n_classes):
    return np.linspace(0.12, 0.8, int(n_classes))


def _labels_of(blob, thr):
    return np.digitize(blob, thr).astype(np.uint8)


def _random_field(shape, rng, max_disp, sigma):
    f = np.stack([ndimage.gaussian_filter(rng.standard_normal(shape), sigma, mode="constant") for _ in range(3)], -1)
    norm = np.sqrt((f ** 2).sum(-1)).max()
    return (f * (max_disp / norm)).astype(np.float32) if norm > 0 else f.astype(np.float32)


def _pull(vol, disp, order):
    coords = np.indices(vol.shape, dtype=np.float64) + np.moveaxis(disp.astype(np.float64), -1, 0)
    return ndimage.map_coordinates(vol, coords, order=order, mode="constant", cval=0.0, prefilter=False)


def make_phantom_group(n, shape, seed=0, max_disp_vox=2.5, n_classes=4, noise=0.02, smooth_sigma=None):
    """A synthetic group.

    Returns (template image float32 [X, Y, Z], template labels uint8 [X, Y, Z], images float32
    [n, X, Y, Z] in [0, 1], labels uint8 [n, X, Y, Z] with values 0 .. n_classes, true
    displacement fields float32 [n, X, Y, Z, 3] in voxels): subject i(p) = template(p + v_i(p)).
    ``n_classes`` is the number of foreground classes (>= 4 recommended)."""
    shape = tuple(int(s) for s in shape)
    rng = np.random.default_rng(int(seed))
    margin = 3 + int(np.ceil(max_disp_vox)) + 1
    if min(shape) <= 2 * margin + 6:
        raise ValueError("shape %s too small for a %d-voxel empty margin" % (shape, margin))
    thr = _thresholds(n_classes)
    blob = _blob_template(shape, rng, margin)
    t_lab = _labels_of(blob, thr)
    t_img = np.where(t_lab > 0, blob, 0.0).astype(np.float32)
    sigma = smooth_sigma if smooth_sigma is not None else max(3.0, min(shape) / 8.0)
    images = np.zeros((n,) + shape, np.float32)
    labels = np.zeros((n,) + shape, np.uint8)
    fields = np.zeros((n,) + shape + (3,), np.float32)
    for i in range(int(n)):
        v = _random_field(shape, rng, float(max_disp_vox), sigma)
        b = _pull(blob, v, 1)
        lab = _labels_of(b, thr)
        img = b + noise * rng.standard_normal(shape)
        images[i] = np.where(lab > 0, np.clip(img, 1e-3, 1.0), 0.0)
        labels[i] = lab
        fields[i] = v
    return t_img, t_lab, images, labels, fields


FINE_LUT_NAME = "label_luts.json"


def fine_label_lut(n_classes):
    """The synthfine-style LUT of `write_npy_export(fine_labels=True)` in the sibling's
    label_luts.json form: contiguous id j <-> raw id PROCESSED_LUT[j] (j = 0 .. 2 n_classes)."""
    k = 2 * int(n_classes) + 1
    names = {0: "background"}
    for j in range(1, k):
        names[j] = "phantom%d_%s" % ((j + 1) // 2, "low_x" if j % 2 else "high_x")
    return {"source": "synthetic phantom split", "dtype": "uint8", "n_labels": k,
            "map": {str(PROCESSED_LUT[j]): j for j in range(k)},
            "names": {str(PROCESSED_LUT[j]): names[j] for j in range(k)}}


def write_npy_export(root, n_train, n_val, shape, seed=0, max_disp_vox=2.5, n_classes=4, fine_labels=False):
    """Write a synthetic npy_v3 export under ``root``; returns the manifest path.

    ``fine_labels``: labels_synthfine.npy splits every phantom class k into contiguous ids
    2k - 1 (x < X // 2) and 2k (x >= X // 2), and ``<root>/label_luts.json`` maps them to raw ids
    `PROCESSED_LUT` (4 DK-style cortical ids >= 1000 for 4 classes; `fine_label_lut`); needs
    n_classes <= 4. Default: labels_synthfine.npy = the train18 labels, no label_luts.json."""
    if fine_labels and int(n_classes) > 4:
        raise ValueError("fine_labels needs n_classes <= 4, got %d" % int(n_classes))
    n = int(n_train) + int(n_val)
    t_img, t_lab, images, labels, _ = make_phantom_group(n, shape, seed, max_disp_vox, n_classes)
    if fine_labels:
        high = (np.arange(int(shape[0])) >= int(shape[0]) // 2)[:, None, None]
        lab = labels.astype(np.int32)
        fine = np.where(lab > 0, 2 * lab - 1 + high, 0).astype(np.uint8)
    else:
        fine = labels
    rows = []
    for i in range(n):
        case = "case_%04d" % i
        d = os.path.join(root, "lumir_ants", case)
        os.makedirs(d, exist_ok=True)
        np.save(os.path.join(d, "image.npy"), images[i])
        np.save(os.path.join(d, "labels_train18.npy"), labels[i])
        np.save(os.path.join(d, "labels_synthfine.npy"), fine[i])
        rows.append({"dataset": "lumir_ants", "subject_dir": case, "subject": case, "session": "",
                     "contrast": "T1w", "split": "train" if i < int(n_train) else "val",
                     "npy_dir": os.path.abspath(d), "image_l1": "image.npy", "shape_l1": shape_string(shape),
                     "labels_l1": "labels_train18.npy;labels_synthfine.npy", "spacing_l1": "1.0x1.0x1.0"})
    os.makedirs(os.path.join(root, "template"), exist_ok=True)
    mask = (t_lab > 0) | (labels > 0).any(0)
    np.save(os.path.join(root, TEMPLATE_MASK), mask.astype(np.uint8))
    path = os.path.join(root, MANIFEST_NAME)
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(MANIFEST_COLUMNS))
        w.writeheader()
        w.writerows(rows)
    if fine_labels:
        with open(os.path.join(root, FINE_LUT_NAME), "w") as f:
            json.dump({"remap_labels": True, "luts": {"synthfine": fine_label_lut(n_classes)}}, f, indent=2)
    return path


def write_processed(root, n, shape, seed=0, label_name="dkt31aseg", max_disp_vox=2.5, n_classes=4):
    """Write a processed NIfTI group under ``root`` (<S>_T1w/image.nii.gz,
    labels_<label_name>.nii.gz, meta.json {row: {subject}}); returns the subject names."""
    import nibabel as nib
    if int(n_classes) >= len(PROCESSED_LUT):
        raise ValueError("at most %d classes" % (len(PROCESSED_LUT) - 1))
    _, _, images, labels, _ = make_phantom_group(n, shape, seed, max_disp_vox, n_classes)
    lut = np.asarray(PROCESSED_LUT, np.int32)
    names = []
    for i in range(int(n)):
        subj = "S%03d" % i
        d = os.path.join(root, subj + "_T1w")
        os.makedirs(d, exist_ok=True)
        nib.save(nib.Nifti1Image(images[i], np.eye(4)), os.path.join(d, "image.nii.gz"))
        nib.save(nib.Nifti1Image(lut[labels[i]], np.eye(4)), os.path.join(d, "labels_%s.nii.gz" % label_name))
        with open(os.path.join(d, "meta.json"), "w") as f:
            json.dump({"row": {"subject": subj}}, f)
        names.append(subj)
    return names
