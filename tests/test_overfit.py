"""Synthetic groupwise overfit (slow): one phantom group of N = 4, both MLP types, cpu and cuda.

The Trainer's train step (inrgroup.train) runs on the same group for a fixed budget; dense
validation (inrgroup.validate) must then beat the identity by a clear margin."""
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


def _group():
    _, _, images, labels, _ = make_phantom_group(N, SHAPE, seed=0, max_disp_vox=2.5, n_classes=N_CLASSES - 1)
    return torch.from_numpy(images)[:, None], torch.from_numpy(labels)


@pytest.mark.slow
@pytest.mark.parametrize("mlp", ["fourier", "siren"])
def test_overfit_group(device, mlp):
    images, labels = _group()
    compat.seed_all(0)
    cfg = ModelConfig(grid_shape=SHAPE, decoder=mlp, **MODEL, **MLP_EXTRA[mlp])
    model = build_model(cfg).to(device)
    fg = (labels > 0).any(0).numpy()
    sampler = PatchSampler(model.grid, PATCHES, PATCH_SIZE, 1.0, fg, 0.9, seed=0)
    trainer = Trainer(model, LossConfig(**LOSS), sampler, device, lr=LR, warmup=WARMUP, steps=STEPS, clip=10.0,
                      seed=0, flip_prob=0.0, n_classes=N_CLASSES)
    images_d, labels_d = images.to(device), labels.to(device)
    t0 = time.time()
    nonfinite = 0
    for step in range(STEPS):
        nonfinite += trainer.train_step(images_d, labels_d, step)["nonfinite"]
    train_s = time.time() - t0
    group = ValGroup(images, labels)
    res = validate(model, [group], model.grid, device, ncc_window=5, n_classes=N_CLASSES)
    print("\noverfit %s %s: %d steps in %.1f s, nonfinite %d; %s" % (
        mlp, device.type, STEPS, train_s, nonfinite,
        " ".join("%s=%.4g" % (k[4:], v) for k, v in sorted(res.items()))))
    for m in ("pair_dice", "tmpl_dice_loo"):
        ident = res["val/%s_identity" % m]
        gain = res["val/" + m] - ident
        assert gain >= max(0.05, 0.3 * (1.0 - ident)), (m, res["val/" + m], ident)
    assert res["val/fold_pct"] <= 0.1, res["val/fold_pct"]
    assert res["val/centrality_mm"] <= 1e-4, res["val/centrality_mm"]
