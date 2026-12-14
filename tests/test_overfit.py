"""Synthetic groupwise overfit (slow): one phantom group of N = 4, both MLP types, cpu and cuda,
AMP vs fp32 on cuda, and svf_coarse (fourier) on cpu and cuda.

The Trainer's train step (inrgroup.train) runs on the same group for a fixed budget; dense
validation (inrgroup.validate) must then beat the identity by a clear margin."""
import functools
import time

import pytest
import torch

from inrgroup import compat
from inrgroup.losses import LossConfig
from inrgroup.model import ModelConfig, build_model
from inrgroup.sampling import PatchSampler
from inrgroup.synthetic import make_phantom_group
from inrgroup.train import Trainer
from inrgroup.validate import ValGroup, validate

SHAPE = (40, 48, 40)
N = 4
N_CLASSES = 5            # background + 4 phantom classes
STEPS = 400
PATCHES = 24
PATCH_SIZE = 7
LR = 2e-3
WARMUP = 20
LOSS = dict(lambda_dice_tmpl=1.0, lambda_dice_pair=1.0, lambda_ncc_tmpl=0.5, lambda_ncc_pair=0.5,
            lambda_smooth=1.0, lambda_fold=10.0, ncc_window=5)
MODEL = dict(enc_widths=(16, 32, 32), feature_scales=(2, 4, 8), feature_dim=16, hidden=64, layers=3)
MLP_EXTRA = {"fourier": {}, "siren": {"omega0": 30.0}}
AMP_DICE_TOL = 0.02      # |AMP - fp32| of the validation Dice values
SVF_SMOOTH_COARSE = 1.0  # lambda_smooth_coarse of the svf_coarse overfit (design 5.4 tests)


def _group():
    _, _, images, labels, _ = make_phantom_group(N, SHAPE, seed=0, max_disp_vox=2.5, n_classes=N_CLASSES - 1)
    return torch.from_numpy(images)[:, None], torch.from_numpy(labels)


@functools.lru_cache(maxsize=None)
def _overfit(device_type, mlp, amp, deformation="centered_disp"):
    """(validation results, non-finite steps) after STEPS train steps; cached per configuration
    so the AMP comparison reuses the fp32 cuda run of test_overfit_group. ``svf_coarse`` adds
    lambda_smooth_coarse 1 to LOSS (factor 2, 7 steps, with the residual)."""
    device = torch.device(device_type)
    images, labels = _group()
    compat.seed_all(0)
    cfg = ModelConfig(grid_shape=SHAPE, decoder=mlp, deformation=deformation, **MODEL, **MLP_EXTRA[mlp])
    model = build_model(cfg).to(device)
    fg = (labels > 0).any(0).numpy()
    sampler = PatchSampler(model.grid, PATCHES, PATCH_SIZE, 1.0, fg, 0.9, seed=0)
    loss = dict(LOSS, lambda_smooth_coarse=SVF_SMOOTH_COARSE) if deformation == "svf_coarse" else LOSS
    trainer = Trainer(model, LossConfig(**loss), sampler, device, lr=LR, warmup=WARMUP, steps=STEPS, clip=10.0,
                      amp=amp, seed=0, flip_prob=0.0, n_classes=N_CLASSES)
    assert trainer.amp == amp
    images_d, labels_d = images.to(device), labels.to(device)
    t0 = time.time()
    nonfinite = 0
    for step in range(STEPS):
        nonfinite += trainer.train_step(images_d, labels_d, step)["nonfinite"]
    train_s = time.time() - t0
    group = ValGroup(images, labels)
    res = validate(model, [group], model.grid, device, ncc_window=5, n_classes=N_CLASSES)
    print("\noverfit %s %s %s%s: %d steps in %.1f s, nonfinite %d; %s" % (
        deformation, mlp, device.type, " amp" if amp else "", STEPS, train_s, nonfinite,
        " ".join("%s=%.4g" % (k[4:], v) for k, v in sorted(res.items()))))
    return res, nonfinite


def _check_dice_gain(res):
    for m in ("pair_dice", "tmpl_dice_loo"):
        ident = res["val/%s_identity" % m]
        gain = res["val/" + m] - ident
        assert gain >= max(0.05, 0.3 * (1.0 - ident)), (m, res["val/" + m], ident)


def _check_alignment(res):
    _check_dice_gain(res)
    assert res["val/fold_pct"] <= 0.1, res["val/fold_pct"]
    assert res["val/centrality_mm"] <= 1e-4, res["val/centrality_mm"]


@pytest.mark.slow
@pytest.mark.parametrize("mlp", ["fourier", "siren"])
def test_overfit_group(device, mlp):
    res, _ = _overfit(device.type, mlp, False)
    _check_alignment(res)


@pytest.mark.slow
def test_overfit_svf_coarse(device):
    """svf_coarse (coarse SVF + centred residual): the same Dice margins over the identity and no
    folds in the dense field. No centrality check (the composed maps are not centred exactly)."""
    res, nonfinite = _overfit(device.type, "fourier", False, "svf_coarse")
    assert nonfinite == 0
    _check_dice_gain(res)
    assert res["val/fold_pct"] == 0.0, res["val/fold_pct"]


@pytest.mark.slow
@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA not available")
@pytest.mark.parametrize("mlp", ["fourier", "siren"])
def test_overfit_amp_vs_fp32(mlp):
    """--amp (fp16 encoder) reaches the fp32 alignment without non-finite steps."""
    ref, _ = _overfit("cuda", mlp, False)
    res, nonfinite = _overfit("cuda", mlp, True)
    assert nonfinite == 0
    _check_alignment(res)
    for m in ("pair_dice", "tmpl_dice_loo"):
        assert abs(res["val/" + m] - ref["val/" + m]) <= AMP_DICE_TOL, (m, res["val/" + m], ref["val/" + m])
