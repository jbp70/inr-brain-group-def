"""Data pipeline (design 7): npy_v3 export manifest, group dataset / sampler / loader, and the
processed-NIfTI subject discovery of the evaluator.

The export layout (``export_root``): ``export_manifest.csv`` with one row per case (columns
``dataset, subject_dir, subject, contrast, split, image_l1, shape_l1, labels_l1, ...``), the
case files ``<dataset>/<subject_dir>/<image_l1>`` and ``labels_<label_set>.npy`` (one of the
``;``-separated ``labels_l1`` entries) and the template foreground ``template/template_mask.npy``.
Paths are rebuilt from ``export_root`` (not the absolute ``npy_dir`` column), so the export can move.
"""
import csv
import glob
import json
import os

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset, Sampler

DEFAULT_LABEL_SET = "train18"
DEFAULT_SHAPE = (160, 224, 192)
MANIFEST_NAME = "export_manifest.csv"
TEMPLATE_MASK = os.path.join("template", "template_mask.npy")


# ------------------------------------------------------------------ manifest
def read_manifest(path):
    """export_manifest.csv -> list of row dicts (csv module; no pandas)."""
    with open(path, "r", newline="") as f:
        return list(csv.DictReader(f))


def shape_string(shape):
    return "x".join(str(int(v)) for v in shape)


def check_shape(rows, shape=DEFAULT_SHAPE):
    """Raise ValueError if any row's ``shape_l1`` differs from ``shape`` (e.g. '160x224x192')."""
    want = shape_string(shape)
    bad = [r.get("subject_dir") for r in rows if r.get("shape_l1") != want]
    if bad:
        raise ValueError("%d case(s) have shape_l1 != %s, e.g. %s" % (len(bad), want, bad[:3]))


def case_files(rows, export_root, split="train", label_set=DEFAULT_LABEL_SET, shape=None):
    """[(case_id, image_path, label_path)] of the rows of ``split`` ('train', 'val'; None = all),
    in manifest order. ``case_id`` is ``subject_dir``; the paths are
    ``<export_root>/<dataset>/<subject_dir>/<image_l1>`` and ``.../labels_<label_set>.npy``, which
    must be listed in the row's ``labels_l1``. ``shape``: if given, every selected row's
    ``shape_l1`` must equal it."""
    want = "labels_%s.npy" % label_set
    sel = [r for r in rows if split is None or r.get("split") == split]
    if shape is not None:
        check_shape(sel, shape)
    out = []
    for r in sel:
        case = "%s/%s" % (r.get("dataset"), r.get("subject_dir"))
        image = (r.get("image_l1") or "").strip()
        if not image:
            raise ValueError("case %s has no image_l1" % case)
        names = [v.strip() for v in (r.get("labels_l1") or "").split(";") if v.strip()]
        if want not in names:
            raise ValueError("case %s has no %s (labels_l1 = %r)" % (case, want, r.get("labels_l1")))
        d = os.path.join(export_root, r["dataset"], r["subject_dir"])
        out.append((r["subject_dir"], os.path.join(d, image), os.path.join(d, want)))
    return out


def load_case(image_path, label_path):
    """(image float32 [1, X, Y, Z], labels uint8 [X, Y, Z]) torch tensors."""
    img = np.asarray(np.load(image_path), dtype=np.float32)
    lab = np.load(label_path)
    if lab.dtype != np.uint8:
        if lab.size and (int(lab.min()) < 0 or int(lab.max()) > 255):
            raise ValueError("labels of %s do not fit uint8" % label_path)
        lab = lab.astype(np.uint8)
    if img.shape != lab.shape:
        raise ValueError("image %s %s and labels %s differ in shape" % (image_path, img.shape, lab.shape))
    return torch.from_numpy(np.ascontiguousarray(img))[None], torch.from_numpy(np.ascontiguousarray(lab))


class GroupDataset(Dataset):
    """Cases from `case_files`; item i -> (image float32 [1, X, Y, Z], labels uint8 [X, Y, Z])."""

    def __init__(self, files):
        self.files = list(files)

    def __len__(self):
        return len(self.files)

    def __getitem__(self, i):
        _, image, labels = self.files[i]
        return load_case(image, labels)


def _epoch_seed(seed, epoch):
    return int(np.random.SeedSequence([int(seed), int(epoch)]).generate_state(1, dtype=np.uint64)[0]) >> 1  # Python int shift: numpy 1.26 rejects uint64 >> int


class GroupBatchSampler(Sampler):
    """Infinite stream of groups of ``group_size`` distinct case indices.

    Each epoch is a permutation of the cases (torch.randperm with a generator seeded by
    (seed, epoch)) cut into consecutive chunks of ``group_size``; an epoch tail shorter than
    the group is dropped. Group t (0-based training step) is `group(t)`; iteration starts at
    ``start_step``, so a resumed run sees exactly the groups it would have seen."""

    def __init__(self, n_cases, group_size, seed=0, start_step=0):
        self.n_cases = int(n_cases)
        self.group_size = int(group_size)
        self.seed = int(seed)
        self.start_step = int(start_step)
        if self.group_size < 1 or self.n_cases < self.group_size:
            raise ValueError("need group_size >= 1 and at least group_size cases, got %d cases, group %d"
                             % (self.n_cases, self.group_size))
        self.steps_per_epoch = self.n_cases // self.group_size
        self._perm_epoch = None
        self._perm = None

    def _permutation(self, epoch):
        if self._perm_epoch != epoch:
            gen = torch.Generator().manual_seed(_epoch_seed(self.seed, epoch))
            self._perm = torch.randperm(self.n_cases, generator=gen)
            self._perm_epoch = epoch
        return self._perm

    def group(self, step):
        epoch, j = divmod(int(step), self.steps_per_epoch)
        perm = self._permutation(epoch)
        return perm[j * self.group_size:(j + 1) * self.group_size].tolist()

    def __iter__(self):
        step = self.start_step
        while True:
            yield self.group(step)
            step += 1


def collate_group(items):
    return torch.stack([a for a, _ in items]), torch.stack([b for _, b in items])


def make_loader(dataset, sampler, workers=0, pin_memory=False):
    """DataLoader over ``sampler`` groups: batches (images [N, 1, X, Y, Z], labels [N, X, Y, Z])."""
    workers = int(workers)
    kw = {}
    if workers > 0:
        kw.update(persistent_workers=True, prefetch_factor=2)
    return DataLoader(dataset, batch_sampler=sampler, num_workers=workers, pin_memory=bool(pin_memory),
                      collate_fn=collate_group, **kw)


def default_workers():
    return max(0, min(3, (os.cpu_count() or 1) - 1))


def load_fg_mask(path):
    """Foreground mask (bool numpy [X, Y, Z]) from a .npy file; None for None / 'none'."""
    if path is None or str(path).lower() == "none":
        return None
    return np.load(path).astype(bool)


# ------------------------------------------------------------------ processed NIfTI subjects
def find_subjects(processed_dir, label_name="dkt31aseg", subjects_file=None):
    """The evaluator's subject discovery (evaluation/evaluate.py find_subjects), reimplemented:
    sorted folders containing image.nii.gz; subject = meta.json row.subject (else the folder
    name), or the folder name without '_T1w' when there is no meta.json; the label file
    labels_<label_name>.nii.gz is required; ``subjects_file`` (one name per line, '#'
    comments) selects and orders subjects by subject or folder name; >= 2 subjects.
    Returns [{subject, dir, image, labels}]."""
    dirs = sorted(d for d in glob.glob(os.path.join(processed_dir, "*")) if os.path.isdir(d)
                  and os.path.isfile(os.path.join(d, "image.nii.gz")))
    subs = []
    for d in dirs:
        name = os.path.basename(d)
        subj = name
        meta = os.path.join(d, "meta.json")
        if os.path.isfile(meta):
            try:
                with open(meta) as f:
                    subj = json.load(f).get("row", {}).get("subject") or name
            except ValueError:
                pass
        elif name.endswith("_T1w"):
            subj = name[:-4]
        lab = os.path.join(d, "labels_%s.nii.gz" % label_name)
        if not os.path.isfile(lab):
            raise FileNotFoundError("missing %s" % lab)
        subs.append({"subject": subj, "dir": name, "image": os.path.join(d, "image.nii.gz"), "labels": lab})
    if subjects_file:
        with open(subjects_file) as f:
            want = [x.split("#", 1)[0].strip() for x in f]
        want = [w for w in want if w]
        by = {s["subject"]: s for s in subs}
        by.update({s["dir"]: s for s in subs})
        missing = [w for w in want if w not in by]
        if missing:
            raise ValueError("subjects not found in %s: %s" % (processed_dir, missing[:5]))
        subs = [by[w] for w in want]
    if len(subs) < 2:
        raise ValueError("need at least 2 subjects, found %d in %s" % (len(subs), processed_dir))
    return subs
