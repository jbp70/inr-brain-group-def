"""Parcel label tables and parcel Dice (test T2; shared by scripts/val_parcel_dice.py and the
validation parcel keys, design 8.3).

Labels: the contiguous ids 1 .. n - 1 of ``luts.<label set>.map`` (raw id -> contiguous id) in an
export's label_luts.json (the map must be one to one). Cortical: raw id in [1000, 3000) (the
sibling evaluator's ``metrics.is_cortical``: the DK parcels 1001-1035 / 2001-2035); non-cortical:
every other label.

Dice (`fields.hard_dice_per_label`, NaN where a label is absent in both maps):
* ``pair_dice``: every unordered pair (i, j) of a group; ``tmpl_dice_loo``: subject i vs the
  majority vote of the other subjects (`fields.majority_vote`, ties to the smaller label);
* per pair / subject the NaN-aware mean over the label subset (all, cortical, non-cortical), then
  the mean over the group's pairs / subjects, then the mean over the groups (NaNs skipped);
* per label: the NaN-aware mean over all pairs / subjects of all groups, with the counts.
"""
import json
import os

import numpy as np

CORTICAL_RANGE = (1000, 3000)
LUT_NAME = "label_luts.json"
KINDS = ("pair_dice", "tmpl_dice_loo")
SUBSETS = ("", "_cortical", "_noncortical")


# ------------------------------------------------------------------ labels
def read_label_table(path, label_set="synthfine"):
    """{ids, raw_ids, names, cortical, n_labels} of ``label_set`` in a label_luts.json: the
    contiguous ids (0 excluded) in ascending order with their raw ids, names and the cortical
    flag (raw id in [1000, 3000)). ValueError for a missing file / set or a map that is not one
    to one."""
    if not os.path.isfile(path):
        raise ValueError("label LUT %s not found" % path)
    with open(path) as f:
        data = json.load(f)
    if data.get("remap_labels") is False:
        raise ValueError("%s: labels are not remapped (remap_labels false)" % path)
    luts = data.get("luts") or {}
    if label_set not in luts:
        raise ValueError("label set %r not in %s (sets: %s)" % (label_set, path, sorted(luts)))
    lut = luts[label_set]
    mp = {int(k): int(v) for k, v in (lut.get("map") or {}).items()}
    if not mp:
        raise ValueError("label set %r in %s has an empty map" % (label_set, path))
    if len(set(mp.values())) != len(mp):
        raise ValueError("label set %r in %s maps several raw ids to one id; the cortical grouping needs a "
                         "one-to-one LUT" % (label_set, path))
    inv = {v: k for k, v in mp.items()}
    names = lut.get("names") or {}
    ids = sorted(v for v in inv if v != 0)
    raw = [inv[j] for j in ids]
    return {"ids": ids, "raw_ids": raw, "names": [str(names.get(str(r), r)) for r in raw],
            "cortical": [CORTICAL_RANGE[0] <= r < CORTICAL_RANGE[1] for r in raw],
            "n_labels": lut.get("n_labels")}


# ------------------------------------------------------------------ Dice
def dice_arrays(wl, ids):
    """(pair [n_pairs, L], tmpl [N, L]) float64 numpy Dice of label maps wl [N, X, Y, Z] (one
    device) for the label ids ``ids``: all unordered pairs i < j, and each subject vs the
    leave-one-out majority vote."""
    from inrgroup import fields as FL
    n = int(wl.shape[0])
    ids = [int(v) for v in ids]
    pair = [FL.hard_dice_per_label(wl[i], wl[j], ids).cpu().numpy() for i in range(n) for j in range(i + 1, n)]
    tmpl = [FL.hard_dice_per_label(wl[i], FL.majority_vote(wl, loo_index=i), ids).cpu().numpy() for i in range(n)]
    empty = np.zeros((0, len(ids)), np.float64)
    return (np.stack(pair) if pair else empty), (np.stack(tmpl) if tmpl else empty)


def _row_means(a, sel):
    """NaN-aware mean over the selected label columns per row of a [R, L] (NaN if none finite)."""
    sub = a[:, sel]
    fin = np.isfinite(sub)
    cnt = fin.sum(1)
    tot = np.where(fin, sub, 0.0).sum(1)
    return np.where(cnt > 0, tot / np.maximum(cnt, 1), np.nan)


def _nanmean(v):
    v = np.asarray(v, np.float64)
    v = v[np.isfinite(v)]
    return float(v.mean()) if v.size else float("nan")


def group_summary(arrays, cortical):
    """Metrics of one group from `dice_arrays` output (pair, tmpl) and the cortical flags [L]."""
    cort = np.asarray(cortical, bool)
    sel = {"": np.ones_like(cort), "_cortical": cort, "_noncortical": ~cort}
    out = {}
    for kind, a in zip(KINDS, arrays):
        for suffix in SUBSETS:
            out[kind + suffix] = _nanmean(_row_means(a, sel[suffix])) if a.shape[0] else float("nan")
    return out


def summarize(groups_arrays, table):
    """(metrics, per_label, per_group): per_group = `group_summary` of every group; metrics = their
    NaN-aware mean over the groups; per_label = one
    dict per label (id, raw_id, name, cortical, pair_dice, tmpl_dice_loo, n_pairs, n_subjects)
    over all pairs / subjects of all groups. ``table``: `read_label_table` output (or a dict with
    ids, raw_ids, names, cortical)."""
    per_group = [group_summary(a, table["cortical"]) for a in groups_arrays]
    metrics = {k + s: _nanmean([g[k + s] for g in per_group]) for k in KINDS for s in SUBSETS}
    allp = np.concatenate([a[0] for a in groups_arrays], 0)
    allt = np.concatenate([a[1] for a in groups_arrays], 0)
    per_label = []
    for c, lid in enumerate(table["ids"]):
        p, t = allp[:, c], allt[:, c]
        per_label.append({"id": int(lid), "raw_id": int(table["raw_ids"][c]), "name": table["names"][c],
                          "cortical": bool(table["cortical"][c]), "pair_dice": _nanmean(p),
                          "tmpl_dice_loo": _nanmean(t), "n_pairs": int(np.isfinite(p).sum()),
                          "n_subjects": int(np.isfinite(t).sum())})
    return metrics, per_label, per_group
