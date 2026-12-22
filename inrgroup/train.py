"""Trainer and CLI (design 5): python -m inrgroup.train --export-root R --run-dir D [options].

One step = one group of N distinct training cases:
1. images [N, 1, X, Y, Z] float32 and labels [N, X, Y, Z] uint8 on the device, group flip;
2. feats = model.encode(images); x = sampler.sample(step); phi = model.maps(feats, x); d = phi - x
   (deformations with a coarse field, --deformation svf_coarse: parts = model.maps_parts(feats, x),
   phi = parts.maps, and the parts go to the regularisers);
3. w = sample_volume(images, phi)[..., 0]; s = sample_labels_onehot(labels, phi);
4. losses (losses.compute_losses), AdamW, grad-norm clip, GradScaler with --amp.
For svf_coarse with a foreground mask, the coarse-grid mask (max-pool of the template mask over
each coarse voxel's footprint) gives the logged smooth_coarse_fg. --lambda-smooth-coarse > 0
without a coarse field exits 2.
Non-finite steps are skipped (never applied); 20 consecutive ones abort with exit 3.

Run directory: config.json, metrics.jsonl (train records every --log-every steps, one record
per validation), ckpt/last.pt (every --ckpt-every steps and at the end of the invocation,
atomic) and ckpt/best.pt (best val/pair_dice). Re-running the same command resumes from
ckpt/last.pt; a different ModelConfig exits 2 (the checkpoint's config is completed with the
defaults of fields added later, so older checkpoints resume).

Cascades (cascade design 4, 5, 9, 11.1; `inrgroup.cascade`): --cascade frozen trains a stage 2 on
groups pre-warped by a frozen stage 1 (--stage1-checkpoint, embedded in every checkpoint as
``frozen_stage``); --cascade recursive runs one shared svf_coarse model --passes times
(--recursive-grad full | detach). Cascade checkpoints add ``cascade`` (CascadeConfig); resume
needs the same mode / passes / grad mode (else exit 2). --init-from CKPT initialises a fresh run
from any checkpoint's weights (strict for the same ModelConfig, else by name and shape; a partial
init that leaves encoder trunk tensors fresh exits 2 unless --init-allow-fresh-trunk).
--val-subject-pairs / --val-parcels SET add validation keys; --val-at-start validates at step 0.

Pair-map fold term (pair-fold design 4, 5; `inrgroup.pairfold`): --lambda-pair-fold W > 0 adds
W x the fold penalty (--pair-fold-form hinge | barrier, --pair-fold-tau, --pair-fold-delta) of the
subject-space pair maps compose(inv_j, fwd_i), evaluated at voxel-aligned lattices in subject j's
space for --pair-fold-pairs sampled pairs (--pair-fold-patches patches of --pair-fold-patch-size^3
points each, --pair-fold-chunk pairs per activation checkpoint). Supported: svf_coarse without a
residual (--svf-residual 0, --svf-steps >= 1, --svf-factor >= 2), single pass or --cascade
recursive; other models exit 2 at startup. Train records add loss_pair_fold, pair_fold_frac,
pair_neardet_frac, pair_inv_fold_frac, pair_logdet_std and pair_det_points. Weight 0 (default)
builds nothing and leaves training unchanged.
"""
import argparse
import json
import logging
import math
import os
import subprocess
import sys
import time
from dataclasses import fields as dc_fields

import numpy as np
import torch
import torch.nn.functional as F

from . import cascade as CC
from . import compat
from . import pairfold
from .coords import Grid, coarse_shape, sample_volume
from .deformation import DEFORMATION_MODELS
from .dataio import (DEFAULT_LABEL_SET, MANIFEST_NAME, TEMPLATE_MASK, GroupBatchSampler, GroupDataset,
                     case_files, default_workers, load_fg_mask, make_loader, read_manifest)
from .losses import LossConfig, compute_losses
from .model import ModelConfig, build_model
from .parcels import LUT_NAME, read_label_table
from .sampling import PatchSampler, sample_labels_onehot
from .validate import attach_parcels, build_val_groups, validate

log = logging.getLogger("inrgroup.train")

MAX_CONSECUTIVE_NONFINITE = 20
EXIT_CONFIG_MISMATCH = 2
EXIT_NONFINITE = 3
INIT_TRUNK_PREFIXES = ("encoder.enc.", "encoder.down.", "encoder.stem.")   # --init-from: WARNING if fresh


def _seed_for(seed, step, stream):
    return int(np.random.SeedSequence([int(seed), int(step), int(stream)]).generate_state(1, dtype=np.uint64)[0]) >> 1  # Python int shift: numpy 1.26 rejects uint64 >> int


def flip_axes_for_step(seed, step, prob):
    """Per-axis group flips of a step (deterministic per (seed, step))."""
    if prob <= 0:
        return (False, False, False)
    gen = torch.Generator().manual_seed(_seed_for(seed, step, 1))
    return tuple(bool(v) for v in (torch.rand(3, generator=gen) < float(prob)).tolist())


def lr_factor(step, warmup, steps):
    """Linear warmup over ``warmup`` steps, then cosine to 0 at ``steps``."""
    if warmup > 0 and step < warmup:
        return (step + 1) / float(warmup)
    span = max(1, int(steps) - int(warmup))
    t = min(1.0, max(0.0, (step - warmup) / float(span)))
    return 0.5 * (1.0 + math.cos(math.pi * t))


class Trainer:
    """Optimizer, schedule and the train step of one model (shared by the CLI, the overfit test
    and scripts/probe_memory.py)."""

    def __init__(self, model, loss_cfg, sampler, device, lr=1e-4, weight_decay=0.0, warmup=500, steps=20000,
                 clip=10.0, amp=False, seed=0, flip_prob=0.5, n_classes=19, betas=(0.9, 0.999), coarse_mask=None,
                 cascade=None, pair_fold=None):
        self.model = model
        # cascade.CascadeRuntime or None. Its frozen stage is a separate model, so the optimizer
        # below (over model.parameters()) never sees it.
        self.cascade = cascade
        # pairfold.PairFoldTerm or None: built exactly when loss_cfg.lambda_pair_fold > 0 (design 5.1)
        if loss_cfg.lambda_pair_fold > 0 and pair_fold is None:
            raise ValueError("lambda_pair_fold > 0 needs a pairfold.PairFoldTerm (pair_fold=...)")
        if pair_fold is not None and loss_cfg.lambda_pair_fold == 0:
            raise ValueError("pair_fold given but lambda_pair_fold is 0")
        if pair_fold is not None:
            pairfold.check_supported(model.cfg, "none" if cascade is None else cascade.mode, loss_cfg=loss_cfg)
        self.pair_fold = pair_fold
        self.loss_cfg = loss_cfg
        self.sampler = sampler
        self.device = torch.device(device)
        # bool [1, 1, X', Y', Z'] foreground mask of the coarse grid (svf_coarse diagnostic smooth_coarse_fg)
        self.coarse_mask = None if coarse_mask is None else coarse_mask.to(self.device)
        self.clip = float(clip)
        self.amp = bool(amp) and self.device.type == "cuda"
        self.seed = int(seed)
        self.flip_prob = float(flip_prob)
        self.n_classes = int(n_classes)
        self.optimizer = torch.optim.AdamW(model.parameters(), lr=float(lr), betas=tuple(betas),
                                           weight_decay=float(weight_decay))
        self.scheduler = torch.optim.lr_scheduler.LambdaLR(
            self.optimizer, lambda s: lr_factor(s, int(warmup), int(steps)))
        self.scaler = compat.grad_scaler(self.amp)

    def train_step(self, images, labels, step):
        """One optimization step on a group (CPU or device tensors). Returns a dict of floats:
        the losses, ``grad_norm``, ``lr`` (used for this step), ``nonfinite`` (1 if skipped),
        ``k_points`` and ``flips``."""
        model, grid = self.model, self.model.grid
        model.train()
        lr = float(self.optimizer.param_groups[0]["lr"])
        flips = flip_axes_for_step(self.seed, step, self.flip_prob)
        images = images.to(self.device, non_blocking=True)
        labels = labels.to(self.device, non_blocking=True)
        dims = [a for a in range(3) if flips[a]]
        if dims:
            images = torch.flip(images, [2 + a for a in dims])
            labels = torch.flip(labels, [1 + a for a in dims])
        self.optimizer.zero_grad(set_to_none=True)
        if self.cascade is not None:         # cascade: the composed map of all stages at the points
            x, patch_shape = self.sampler.sample(step, flips, device=self.device)
            if self.pair_fold is None:
                phi, parts, extra, cstats = self.cascade.train_forward(images, x, self.amp)
            else:                            # plus the per-pass records of the pair-map fold term
                phi, parts, extra, cstats, pass_fields = self.cascade.train_forward(images, x, self.amp,
                                                                                    with_fields=True)
            coarse_mask = None
            if self.coarse_mask is not None:  # the flipped group sees the mirrored template
                coarse_mask = torch.flip(self.coarse_mask, [2 + a for a in dims]) if dims else self.coarse_mask
        else:
            feats = model.encode(images, amp=self.amp)
            x, patch_shape = self.sampler.sample(step, flips, device=self.device)
            parts, coarse_mask = None, None
            if model.deformation.has_coarse:     # the parts feed the parts-aware regularisers (design 5.4)
                parts = model.maps_parts(feats, x)
                phi = parts.maps
                if self.pair_fold is not None:   # u = parts.coarse_disp: no second integration
                    pass_fields = [pairfold.single_pass_fields(model.deformation, feats, parts)]
                if self.coarse_mask is not None:  # the flipped group sees the mirrored template
                    coarse_mask = torch.flip(self.coarse_mask, [2 + a for a in dims]) if dims else self.coarse_mask
            else:                                # centered_disp: the original graph, unchanged
                phi = model.maps(feats, x)
        d = phi - x
        w = sample_volume(images, phi, grid)[..., 0]
        s = sample_labels_onehot(labels, phi, grid, self.n_classes)
        gen = torch.Generator().manual_seed(_seed_for(self.seed, step, 2))
        losses = compute_losses(w, s, d, patch_shape, self.sampler.patch_spacing, self.loss_cfg, gen,
                                reg=parts, coarse_mask=coarse_mask)
        if self.cascade is not None:         # coarse smoothness of the earlier tracked passes (V2)
            for key, term in extra.items():
                losses["total"] = losses["total"] + float(self.loss_cfg.lambda_smooth_coarse) * term
                losses[key] = term
        if self.pair_fold is not None:       # pair-map fold term, after the template losses (NFR2)
            pf = self.pair_fold(images, step, flips, pass_fields)
            losses["total"] = losses["total"] + float(self.loss_cfg.lambda_pair_fold) * pf["loss_pair_fold"]
            losses.update(pf)
            del pass_fields
        total = losses["total"]
        finite = bool(torch.isfinite(total).item())
        grad_norm = float("nan")
        if finite:
            self.scaler.scale(total).backward()
            self.scaler.unscale_(self.optimizer)
            gn = torch.nn.utils.clip_grad_norm_(model.parameters(), self.clip if self.clip > 0 else float("inf"))
            grad_norm = float(gn)
            if math.isfinite(grad_norm):
                self.scaler.step(self.optimizer)
            else:
                # Skipped and reported like a non-finite loss, under AMP too (fp16 overflow); the
                # scaler's update() below then lowers the loss scale (unscale_ recorded the infs).
                finite = False
                self.optimizer.zero_grad(set_to_none=True)
            self.scaler.update()
        self.scheduler.step()
        out = {k: float(v.detach()) for k, v in losses.items()}
        out.update(grad_norm=grad_norm, lr=lr, nonfinite=0 if finite else 1, k_points=int(x.shape[0]),
                   flips="".join("xyz"[a] for a in dims))
        if self.cascade is not None:
            out.update(cstats)
        return out

    def state_dict(self):
        return {"model": self.model.state_dict(), "optimizer": self.optimizer.state_dict(),
                "scheduler": self.scheduler.state_dict(), "scaler": self.scaler.state_dict()}

    def load_state_dict(self, st):
        self.model.load_state_dict(st["model"])
        self.optimizer.load_state_dict(st["optimizer"])
        self.scheduler.load_state_dict(st["scheduler"])
        if st.get("scaler"):
            self.scaler.load_state_dict(st["scaler"])


# ------------------------------------------------------------------ CLI
def _ints(s):
    return tuple(int(v) for v in str(s).split(",") if v.strip())


def build_parser():
    mc, lc = ModelConfig(), LossConfig()
    p = argparse.ArgumentParser(prog="python -m inrgroup.train", description=__doc__.split("\n")[0])
    a = p.add_argument
    a("--export-root", required=True, help="npy_v3 export (export_manifest.csv, <dataset>/<case>/...)")
    a("--run-dir", required=True, help="run directory (config, metrics, checkpoints)")
    a("--label-set", default=DEFAULT_LABEL_SET)
    a("--n-classes", type=int, default=19, help="label classes incl. background (train18: 19)")
    a("--group-size", type=int, default=16)
    a("--patches", type=int, default=48)
    a("--patch-size", type=int, default=11)
    a("--patch-spacing", type=float, default=1.0)
    a("--patch-align", default="off", choices=PatchSampler.ALIGNS,
      help="voxel: snap every patch lattice point to a template voxel center (where the dense maps and the evaluator are computed)")
    a("--fg-mask", default="auto", help="auto (<export_root>/template/template_mask.npy), none or a .npy path")
    a("--fg-fraction", type=float, default=0.9)
    a("--flip-prob", type=float, default=0.5)
    a("--steps", type=int, default=20000)
    a("--lr", type=float, default=1e-4)
    a("--weight-decay", type=float, default=0.0)
    a("--warmup", type=int, default=500)
    a("--clip", type=float, default=10.0)
    a("--seed", type=int, default=0)
    a("--amp", action="store_true", help="fp16 autocast for the CNN encoder (CUDA only)")
    a("--ckpt-encoder", action="store_true", help="gradient checkpointing per encoder block")
    a("--ckpt-decoder", type=int, default=None, metavar="C", help="checkpoint the decoder over chunks of C rows")
    a("--workers", type=int, default=None, help="data loader workers (default min(3, cpus - 1))")
    a("--log-every", type=int, default=25)
    a("--val-every", type=int, default=1000, help="0 = only at the end")
    a("--val-n", type=int, default=8)
    a("--val-groups", type=int, default=2)
    a("--val-point-chunk", type=int, default=131072)
    a("--ckpt-every", type=int, default=500)
    a("--max-steps-this-run", type=int, default=None, metavar="S", help="stop (and checkpoint) after S steps")
    a("--device", default="cuda")
    # ModelConfig
    a("--grid", type=_ints, default=mc.grid_shape, help="template grid X,Y,Z (manifest shape_l1 must match)")
    a("--spacing", type=float, default=mc.spacing)
    a("--enc-widths", type=_ints, default=mc.enc_widths)
    a("--group-blocks", default=mc.group_blocks)
    a("--norm", default=mc.norm)
    a("--feature-scales", type=_ints, default=mc.feature_scales)
    a("--feature-dim", type=int, default=mc.feature_dim)
    a("--mlp", default=mc.decoder, choices=("fourier", "siren"))
    a("--hidden", type=int, default=mc.hidden)
    a("--layers", type=int, default=mc.layers)
    a("--n-freqs", type=int, default=mc.n_freqs)
    a("--omega0", type=float, default=mc.omega0)
    a("--deformation", default=mc.deformation, help="centered_disp (default) or svf_coarse")
    a("--svf-factor", type=int, default=mc.svf_factor,
      help="svf_coarse: velocity grid factor (a CNN level, or 1 = the 1 mm velocity head)")
    a("--svf-steps", type=int, default=mc.svf_steps, help="svf_coarse: scaling-and-squaring steps (0-12)")
    a("--svf-residual", type=int, choices=(0, 1), default=int(mc.svf_residual),
      help="svf_coarse: 1 = centred INR residual on top of the coarse SVF, 0 = coarse SVF only")
    a("--fullres-chunk", type=int, default=4,
      help="svf_factor 1: subjects per checkpointed chunk of the 1 mm velocity head / integration (and of the "
           "recursive pre-warp)")
    # Cascades (cascade design 11.1)
    a("--cascade", default="none", choices=CC.MODES,
      help="frozen: train a stage 2 on groups pre-warped by --stage1-checkpoint; recursive: one shared model, "
           "--passes passes")
    a("--stage1-checkpoint", default=None, metavar="PATH",
      help="--cascade frozen: the stage-1 svf_coarse checkpoint (required on a fresh run, embedded afterwards)")
    a("--passes", type=int, default=None, help="--cascade recursive: passes K in [2, %d] (default 2)" % CC.MAX_PASSES)
    a("--recursive-grad", default=None, choices=CC.GRAD_MODES,
      help="--cascade recursive: gradients through every pass (full, default) or only the last (detach)")
    a("--init-from", default=None, metavar="PATH",
      help="fresh run: initialise the weights from this checkpoint (strict for the same ModelConfig, else every "
           "name-and-shape match)")
    a("--init-allow-fresh-trunk", action="store_true",
      help="--init-from: accept a partial init that leaves encoder trunk tensors (stem / enc / down) fresh, e.g. "
           "a checkpoint of other --enc-widths (default: exit 2)")
    # Validation options
    a("--val-subject-pairs", action="store_true", help="add the subject-space pair keys (spair_*, inv_residual_mm)")
    a("--val-at-start", action="store_true", help="fresh run: validate once at step 0 (best.pt not updated)")
    a("--val-parcels", default="none", metavar="SET",
      help="parcel Dice keys with labels_<SET>.npy and <export_root>/%s (none = off)" % LUT_NAME)
    # LossConfig: every field as --<name with dashes>
    for f in dc_fields(LossConfig):
        a("--" + f.name.replace("_", "-"), type=type(getattr(lc, f.name)), default=getattr(lc, f.name))
    return p


def model_config_from_args(args):
    cfg = ModelConfig(grid_shape=tuple(args.grid), spacing=float(args.spacing), enc_widths=tuple(args.enc_widths),
                      group_blocks=args.group_blocks, norm=args.norm, feature_scales=tuple(args.feature_scales),
                      feature_dim=args.feature_dim, decoder=args.mlp, hidden=args.hidden, layers=args.layers,
                      n_freqs=args.n_freqs, omega0=args.omega0, deformation=args.deformation,
                      svf_factor=args.svf_factor, svf_steps=args.svf_steps, svf_residual=bool(args.svf_residual))
    cfg.validate()
    return cfg


def loss_config_from_args(args):
    return LossConfig(**{f.name: getattr(args, f.name) for f in dc_fields(LossConfig)})


def check_cascade_args(args, cfg):
    """Command-level cascade / new-flag checks (design 11.1); raises ValueError."""
    mode = args.cascade
    if isinstance(args.fullres_chunk, bool) or args.fullres_chunk < 1:
        raise ValueError("--fullres-chunk must be >= 1, got %r" % args.fullres_chunk)
    if args.stage1_checkpoint is not None and mode != "frozen":
        raise ValueError("--stage1-checkpoint is only for --cascade frozen (got --cascade %s)" % mode)
    if mode != "recursive" and (args.passes is not None or args.recursive_grad is not None):
        raise ValueError("--passes / --recursive-grad are only for --cascade recursive (got --cascade %s)" % mode)
    if args.passes is not None and not 2 <= args.passes <= CC.MAX_PASSES:
        raise ValueError("--passes must be in [2, %d], got %d" % (CC.MAX_PASSES, args.passes))
    if mode == "frozen":
        if cfg.deformation != "svf_coarse":
            raise ValueError("--cascade frozen needs a svf_coarse stage 2 (--deformation svf_coarse), got %s"
                             % cfg.deformation)
        if int(cfg.svf_steps) < 1:
            raise ValueError("--cascade frozen needs --svf-steps >= 1 (svf_steps 0 has no exp and no factorised "
                             "inverse), got %d" % cfg.svf_steps)
    elif mode == "recursive":
        CC.check_recursive(cfg)


def cascade_settings_from_args(args):
    """The command's CascadeConfig run settings (mode, passes, recursive_grad; no stage-1 fields)."""
    if args.cascade == "frozen":
        return CC.CascadeConfig(mode="frozen", passes=2)
    if args.cascade == "recursive":
        return CC.CascadeConfig(mode="recursive", passes=2 if args.passes is None else int(args.passes),
                                recursive_grad=args.recursive_grad or "full")
    return CC.CascadeConfig()


def init_from_plan(ck, cfg, ref_shapes):
    """--init-from (design 9.3): (mode 'strict' | 'partial', copied names, fresh names) for the
    checkpoint dict ``ck`` and a model of ``cfg`` with state_dict shapes ``ref_shapes`` {name:
    shape}. Strict if the checkpoint's ModelConfig equals ``cfg`` (its state_dict must then match
    completely), else every name-and-shape match is copied. ValueError for a checkpoint without
    a state_dict, a strict mismatch or zero matches."""
    if not isinstance(ck, dict) or not isinstance(ck.get("model"), dict):
        raise ValueError("needs a 'model' state_dict")
    src = ck["model"]
    try:
        same = ModelConfig.from_dict(ck["model_config"]).to_dict() == cfg.to_dict()
    except (KeyError, TypeError, ValueError):
        same = False
    copied = [k for k, shape in ref_shapes.items()
              if torch.is_tensor(src.get(k)) and tuple(src[k].shape) == tuple(shape)]
    have = set(copied)
    fresh = [k for k in ref_shapes if k not in have]
    if same:
        if fresh or set(src) != set(ref_shapes):
            raise ValueError("same ModelConfig as this command but the state_dict does not match it (missing or "
                             "reshaped: %s; unexpected: %s)" % (fresh[:5], sorted(set(src) - set(ref_shapes))[:5]))
        return "strict", copied, fresh
    if not copied:
        raise ValueError("no parameter or buffer matches this command's model by name and shape")
    return "partial", copied, fresh


def apply_init_from(model, src, mode, copied):
    """Load the --init-from weights ``src`` (a state_dict) into ``model`` (`init_from_plan`)."""
    if mode == "strict":
        model.load_state_dict(src, strict=True)
    else:
        model.load_state_dict({k: src[k] for k in copied}, strict=False)


def git_sha():
    repo = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    try:
        out = subprocess.run(["git", "-C", repo, "rev-parse", "HEAD"], capture_output=True, text=True, timeout=10)
        return out.stdout.strip() if out.returncode == 0 and out.stdout.strip() else "unknown"
    except (OSError, subprocess.SubprocessError):
        return "unknown"


def _atomic_save(obj, path):
    tmp = path + ".tmp"
    torch.save(obj, tmp)
    os.replace(tmp, path)


def _atomic_json(obj, path):
    tmp = path + ".tmp"
    with open(tmp, "w") as f:
        json.dump(obj, f, indent=2, sort_keys=True)
    os.replace(tmp, path)


def _truncate_metrics(path, step):
    """Keep only the records with step <= ``step`` (a resumed run continues after it)."""
    if not os.path.isfile(path):
        return
    keep = []
    with open(path) as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                if int(json.loads(line).get("step", 0)) <= step:
                    keep.append(line)
            except ValueError:
                continue
    tmp = path + ".tmp"
    with open(tmp, "w") as f:
        f.write("".join(k + "\n" for k in keep))
    os.replace(tmp, path)


def _resolve_device(name):
    dev = torch.device(name)
    if dev.type == "cuda" and not torch.cuda.is_available():
        log.warning("CUDA is not available: falling back to cpu")
        return torch.device("cpu")
    return dev


def _rng_state():
    st = {"torch": torch.get_rng_state()}
    if torch.cuda.is_available():
        st["cuda"] = torch.cuda.get_rng_state_all()
    return st


def _set_rng_state(st):
    if not st:
        return
    torch.set_rng_state(st["torch"])
    if "cuda" in st and torch.cuda.is_available() and len(st["cuda"]) == torch.cuda.device_count():
        torch.cuda.set_rng_state_all(st["cuda"])


def run(argv=None):
    args = build_parser().parse_args(argv)
    device = _resolve_device(args.device)
    try:
        cfg = model_config_from_args(args)
        loss_cfg = loss_config_from_args(args)
        if loss_cfg.lambda_smooth_coarse > 0 and not DEFORMATION_MODELS[cfg.deformation].has_coarse:
            raise ValueError("--lambda-smooth-coarse > 0 needs a deformation with a coarse field (svf_coarse), "
                             "got --deformation %s" % cfg.deformation)
        check_cascade_args(args, cfg)
        if loss_cfg.lambda_pair_fold > 0:   # pair-fold design 8.1: model rules only with the term on
            pairfold.check_supported(cfg, args.cascade, loss_cfg=loss_cfg, group_size=args.group_size)
    except ValueError as e:
        print("error: %s" % e, file=sys.stderr)
        return EXIT_CONFIG_MISMATCH
    svf = cfg.deformation == "svf_coarse"
    if svf:
        log.info("svf_coarse: velocity grid %s at factor %d (spacing %s mm), %d scaling-and-squaring steps, "
                 "residual %s%s", coarse_shape(cfg.grid_shape, cfg.svf_factor), cfg.svf_factor,
                 tuple(cfg.svf_factor * s for s in Grid(cfg.grid_shape, cfg.spacing).spacing), cfg.svf_steps,
                 "on" if cfg.svf_residual else "off",
                 "" if cfg.svf_residual else " (feature_scales %s unused)" % (tuple(cfg.feature_scales),))
        if not cfg.svf_residual and (loss_cfg.lambda_smooth > 0 or loss_cfg.lambda_fold > 0):
            log.warning("--lambda-smooth %g / --lambda-fold %g are ignored without a residual (--svf-residual 0); "
                        "use --lambda-smooth-coarse", loss_cfg.lambda_smooth, loss_cfg.lambda_fold)
    if loss_cfg.fold_form == "barrier" and loss_cfg.fold_tau == LossConfig().fold_tau:
        log.warning("--fold-form barrier with the hinge default --fold-tau %g: the barrier's margin zone is "
                    "(%g, %g); the design's barrier uses --fold-tau 0.3", loss_cfg.fold_tau, loss_cfg.fold_delta,
                    loss_cfg.fold_tau)
    if loss_cfg.pair_fold_form == "barrier" and loss_cfg.pair_fold_tau == LossConfig().pair_fold_tau:
        log.warning("--pair-fold-form barrier with the hinge default --pair-fold-tau %g: the barrier's margin zone "
                    "is (%g, %g)", loss_cfg.pair_fold_tau, loss_cfg.pair_fold_delta, loss_cfg.pair_fold_tau)
    run_dir = os.path.abspath(args.run_dir)
    ckpt_dir = os.path.join(run_dir, "ckpt")
    last_path, best_path = os.path.join(ckpt_dir, "last.pt"), os.path.join(ckpt_dir, "best.pt")
    metrics_path = os.path.join(run_dir, "metrics.jsonl")

    # Startup checks of the new options (design 11.1): exit 2 before anything is written.
    fresh = not os.path.isfile(last_path)
    frozen, parcel_table, parcel_files, init_src, init_info = None, None, None, None, None
    try:
        if args.cascade == "frozen" and fresh:
            if args.stage1_checkpoint is None:
                raise ValueError("--cascade frozen needs --stage1-checkpoint on a fresh run")
            frozen = CC.FrozenStage.from_checkpoint(os.path.abspath(args.stage1_checkpoint), device)
            CC.check_frozen_pair(frozen.model.cfg, cfg)
        if args.val_parcels != "none":
            try:
                parcel_table = read_label_table(os.path.join(args.export_root, LUT_NAME), args.val_parcels)
                parcel_files = case_files(read_manifest(os.path.join(args.export_root, MANIFEST_NAME)),
                                          args.export_root, "val", args.val_parcels, shape=cfg.grid_shape)
            except (OSError, ValueError) as e:
                raise ValueError("--val-parcels %s: %s" % (args.val_parcels, e))
        if args.init_from is not None and fresh:
            try:
                init_ck = compat.torch_load(args.init_from)
            except Exception as e:  # missing, unreadable or not a torch file
                raise ValueError("--init-from %s: cannot load: %s" % (args.init_from, e))
            with torch.random.fork_rng(devices=[]):     # shapes of this command's model (CPU, RNG untouched)
                ref = build_model(cfg, fullres_chunk=args.fullres_chunk)
                ref_shapes = {k: tuple(v.shape) for k, v in ref.state_dict().items()}
                del ref
            try:
                mode, copied, fresh_names = init_from_plan(init_ck, cfg, ref_shapes)
            except ValueError as e:
                raise ValueError("--init-from %s: %s" % (args.init_from, e))
            trunk = [k for k in fresh_names if k.startswith(INIT_TRUNK_PREFIXES)]
            if mode == "partial" and trunk and not args.init_allow_fresh_trunk:
                raise ValueError("--init-from %s: partial init would leave %d encoder trunk tensors fresh (e.g. %s; "
                                 "a checkpoint of other --enc-widths?); pass --init-allow-fresh-trunk to accept"
                                 % (args.init_from, len(trunk), ", ".join(trunk[:3])))
            init_src = init_ck["model"]
            init_info = {"path": os.path.abspath(args.init_from), "mode": mode, "copied": len(copied),
                         "fresh": len(fresh_names), "fresh_names": fresh_names, "copied_names": copied}
            del init_ck
    except ValueError as e:
        print("error: %s" % e, file=sys.stderr)
        return EXIT_CONFIG_MISMATCH
    os.makedirs(ckpt_dir, exist_ok=True)

    ck = None
    if os.path.isfile(last_path):
        ck = compat.torch_load(last_path)
        try:        # checkpoints written before newer ModelConfig fields compare with their defaults
            old_cfg = ModelConfig.from_dict(ck["model_config"]).to_dict()
        except (KeyError, TypeError, ValueError):
            old_cfg = None
        if old_cfg is None or old_cfg != cfg.to_dict():
            print("error: ModelConfig of %s differs from this command:\n  checkpoint: %s\n  command:    %s\n"
                  "use a new --run-dir or the checkpoint's settings" % (
                      last_path, json.dumps(ck.get("model_config"), sort_keys=True),
                      json.dumps(cfg.to_dict(), sort_keys=True)), file=sys.stderr)
            return EXIT_CONFIG_MISMATCH
        old_loss = ck.get("loss_config")
        try:        # older checkpoints lack the newer LossConfig fields: compare with their defaults
            old_loss = LossConfig.from_dict(old_loss).to_dict()
        except (TypeError, ValueError):
            pass
        if old_loss != loss_cfg.to_dict():
            log.warning("LossConfig differs from the checkpoint's; using this command's")
        if args.cascade != "none" or ck.get("cascade") is not None:     # design 9.4
            def _settings(c):
                return json.dumps({"mode": c.mode, "passes": c.passes, "recursive_grad": c.recursive_grad},
                                  sort_keys=True)
            try:
                old_cascade = (CC.CascadeConfig() if ck.get("cascade") is None
                               else CC.CascadeConfig.from_dict(ck["cascade"]))
            except (TypeError, ValueError) as e:
                print("error: %s: invalid cascade record: %s" % (last_path, e), file=sys.stderr)
                return EXIT_CONFIG_MISMATCH
            cmd_cascade = cascade_settings_from_args(args)
            if not old_cascade.same_run_settings(cmd_cascade):
                print("error: cascade settings of %s differ from this command:\n  checkpoint: %s\n  command:    %s\n"
                      "use a new --run-dir or the checkpoint's settings" % (
                          last_path, _settings(old_cascade), _settings(cmd_cascade)), file=sys.stderr)
                return EXIT_CONFIG_MISMATCH
        if args.init_from is not None:
            log.info("--init-from %s ignored on resume (the weights come from %s)", args.init_from, last_path)

    rows = read_manifest(os.path.join(args.export_root, MANIFEST_NAME))
    train_files = case_files(rows, args.export_root, "train", args.label_set, shape=cfg.grid_shape)
    val_files = case_files(rows, args.export_root, "val", args.label_set, shape=cfg.grid_shape)
    if args.fg_mask == "auto":
        auto = os.path.join(args.export_root, TEMPLATE_MASK)
        if os.path.isfile(auto):
            fg_mask = load_fg_mask(auto)
        else:
            log.warning("no %s: patch centers are sampled uniformly", auto)
            fg_mask = None
    else:
        fg_mask = load_fg_mask(args.fg_mask)

    compat.seed_all(args.seed)
    model = build_model(cfg, ckpt_encoder=args.ckpt_encoder, ckpt_decoder=args.ckpt_decoder,
                        fullres_chunk=args.fullres_chunk).to(device)
    if init_info is not None:           # after seed_all + build_model: the fresh tensors keep the seeded init
        apply_init_from(model, init_src, init_info["mode"], init_info["copied_names"])
        del init_src
        log.info("--init-from %s (%s): %d tensors copied, %d fresh%s", init_info["path"], init_info["mode"],
                 init_info["copied"], init_info["fresh"],
                 (": " + ", ".join(init_info["fresh_names"])) if init_info["fresh_names"] else "")
        if init_info["mode"] == "partial":
            log.info("--init-from copied: %s", ", ".join(init_info["copied_names"]))
            trunk = [k for k in init_info["fresh_names"] if k.startswith(INIT_TRUNK_PREFIXES)]
            if trunk:
                log.warning("--init-from: encoder trunk tensors keep their fresh initialisation: %s", ", ".join(trunk))
        init_info = {k: init_info[k] for k in ("path", "mode", "copied", "fresh")}

    runtime, cascade_cfg, ck_extra = None, None, {}
    if args.cascade != "none":
        try:
            if ck is None:
                if args.cascade == "frozen":
                    cascade_cfg = CC.CascadeConfig(mode="frozen", passes=2, stage1_source=frozen.source,
                                                   stage1_step=frozen.step, stage1_fingerprint=frozen.fingerprint)
                    cascade_cfg.validate()
                    runtime = CC.CascadeRuntime("frozen", model, frozen=frozen, fullres_chunk=args.fullres_chunk,
                                                lambda_smooth_coarse=loss_cfg.lambda_smooth_coarse)
                else:
                    cascade_cfg = cascade_settings_from_args(args)
                    cascade_cfg.validate()
                    runtime = CC.CascadeRuntime("recursive", model, passes=cascade_cfg.passes,
                                                recursive_grad=cascade_cfg.recursive_grad,
                                                fullres_chunk=args.fullres_chunk,
                                                lambda_smooth_coarse=loss_cfg.lambda_smooth_coarse)
            else:   # resume: the checkpoint's record and (V1) its embedded stage 1, fingerprint-checked
                cascade_cfg = CC.CascadeConfig.from_dict(ck["cascade"])
                runtime = CC.load_runtime(ck, model, device, fullres_chunk=args.fullres_chunk,
                                          lambda_smooth_coarse=loss_cfg.lambda_smooth_coarse)
                frozen = runtime.frozen
        except ValueError as e:
            print("error: %s: %s" % (last_path if ck is not None else "cascade", e), file=sys.stderr)
            return EXIT_CONFIG_MISMATCH
        if ck is not None and frozen is not None and args.stage1_checkpoint is not None:
            try:
                src_fp = CC.fingerprint(compat.torch_load(args.stage1_checkpoint)["model"])
            except Exception as e:  # missing, unreadable or without a state_dict
                log.warning("--stage1-checkpoint %s cannot be read (%s): using the stage 1 embedded in %s",
                            args.stage1_checkpoint, e, last_path)
            else:
                if src_fp != frozen.fingerprint:
                    log.warning("--stage1-checkpoint %s differs from the stage 1 embedded in %s (fingerprint %s vs "
                                "%s): continuing with the embedded copy", args.stage1_checkpoint, last_path,
                                src_fp[:12], frozen.fingerprint[:12])
        ck_extra["cascade"] = cascade_cfg.to_dict()
        stage_cfgs = [cfg] if frozen is None else [frozen.model.cfg, cfg]
        diffeo = CC.diffeomorphic_by_construction(stage_cfgs)
        if frozen is not None:
            ck_extra["frozen_stage"] = frozen.embedded()   # fixed weights: one CPU copy for every save
            log.info("cascade frozen: 2 passes; stage 1 %s (step %s, fingerprint %s), config %s",
                     cascade_cfg.stage1_source, cascade_cfg.stage1_step, cascade_cfg.stage1_fingerprint,
                     json.dumps(frozen.model.cfg.to_dict(), sort_keys=True))
        else:
            log.info("cascade recursive: %d passes, gradients %s", cascade_cfg.passes, cascade_cfg.recursive_grad)
        log.info("cascade diffeomorphic_by_construction %s%s", diffeo,
                 "" if diffeo else " (a stage has the INR residual: its inverse is a fixed-point inversion)")
    sampler = PatchSampler(model.grid, args.patches, args.patch_size, args.patch_spacing, fg_mask,
                           args.fg_fraction, args.seed, align=getattr(args, "patch_align", "off"))
    pair_fold = None
    if loss_cfg.lambda_pair_fold > 0:
        pair_fold = pairfold.PairFoldTerm(model.grid, loss_cfg, seed=args.seed, fg_mask=fg_mask,
                                          fg_fraction=args.fg_fraction)
        k = int(loss_cfg.pair_fold_patch_size)
        m, pp = int(loss_cfg.pair_fold_pairs), int(loss_cfg.pair_fold_patches)
        log.info("pair-map fold term: weight %g, form %s, tau %g%s; %d pairs x %d patches of %d^3 = %d points "
                 "(%d det points) per step, chunk %d pairs, passes %d", loss_cfg.lambda_pair_fold,
                 loss_cfg.pair_fold_form, loss_cfg.pair_fold_tau,
                 ", delta %g" % loss_cfg.pair_fold_delta if loss_cfg.pair_fold_form == "barrier" else "",
                 m, pp, k, m * pp * k ** 3, m * pp * (k - 2) ** 3, loss_cfg.pair_fold_chunk,
                 1 if runtime is None else runtime.passes)
    coarse_mask = None
    if svf and fg_mask is not None:
        # coarse voxel q sits on fine voxel f q: its footprint is [f q - f + 1, f q + f - 1] per axis
        f = cfg.svf_factor
        fg = torch.as_tensor(np.asarray(fg_mask, dtype=np.float32))[None, None].to(device)
        coarse_mask = F.max_pool3d(fg, kernel_size=2 * f - 1, stride=f, padding=f - 1) > 0
        del fg
    trainer = Trainer(model, loss_cfg, sampler, device, lr=args.lr, weight_decay=args.weight_decay,
                      warmup=args.warmup, steps=args.steps, clip=args.clip, amp=args.amp, seed=args.seed,
                      flip_prob=args.flip_prob, n_classes=args.n_classes, coarse_mask=coarse_mask, cascade=runtime,
                      pair_fold=pair_fold)
    step, best = 0, -float("inf")
    resumed = ck is not None
    if ck is not None:
        trainer.load_state_dict(ck)
        step = int(ck["step"])
        best = float(ck.get("best", best))
        _set_rng_state(ck.get("rng"))
        _truncate_metrics(metrics_path, step)
        log.info("resumed from %s at step %d", last_path, step)
    del ck

    config = {"args": vars(args), "model_config": cfg.to_dict(), "loss_config": loss_cfg.to_dict(),
              "git_sha": git_sha(), "torch": torch.__version__, "device": str(device),
              "n_parameters": model.n_parameters(), "n_train": len(train_files), "n_val": len(val_files),
              "resumed_at_step": step, "k_points": args.patches * args.patch_size ** 3}
    if runtime is not None:
        config.update(cascade=cascade_cfg.to_dict(), diffeomorphic_by_construction=diffeo)
    if init_info is not None:
        config["init_from"] = init_info
    elif resumed:       # keep the record of the first start
        try:
            with open(os.path.join(run_dir, "config.json")) as f:
                old_init = json.load(f).get("init_from")
        except (OSError, ValueError):
            old_init = None
        if old_init is not None:
            config["init_from"] = old_init
    _atomic_json(config, os.path.join(run_dir, "config.json"))

    val_groups = build_val_groups(val_files, args.val_n, args.val_groups)
    if not val_groups:
        log.warning("no validation groups (need >= 2 val cases)")
    if parcel_table is not None and val_groups:
        try:
            attach_parcels(val_groups, parcel_files)
        except ValueError as e:
            print("error: --val-parcels %s: %s" % (args.val_parcels, e), file=sys.stderr)
            return EXIT_CONFIG_MISMATCH

    def save_last():
        _atomic_save(dict(trainer.state_dict(), step=step, best=best, model_config=cfg.to_dict(),
                          loss_config=loss_cfg.to_dict(), args=vars(args), rng=_rng_state(), **ck_extra), last_path)

    def write(rec):
        with open(metrics_path, "a") as f:
            f.write(json.dumps(rec, sort_keys=True) + "\n")

    def run_validation(update_best=True):
        nonlocal best
        if not val_groups:
            return
        t0 = time.time()
        res = validate(model, val_groups, model.grid, device, ncc_window=loss_cfg.ncc_window,
                       n_classes=args.n_classes, point_chunk=args.val_point_chunk, cascade=runtime,
                       subject_pairs=args.val_subject_pairs, parcels=parcel_table)
        rec = dict(res, type="val", step=step, val_s=time.time() - t0)
        write(rec)
        log.info("val step %d: %s", step, " ".join("%s=%.4f" % (k[4:], v) for k, v in sorted(res.items())))
        if update_best and math.isfinite(res["val/pair_dice"]) and res["val/pair_dice"] > best:
            best = res["val/pair_dice"]
            _atomic_save(dict(trainer.state_dict(), step=step, best=best, model_config=cfg.to_dict(),
                              loss_config=loss_cfg.to_dict(), args=vars(args), **ck_extra), best_path)

    if step >= args.steps:
        log.info("already at step %d >= --steps %d", step, args.steps)
        return 0
    if args.val_at_start:
        if resumed:
            log.info("--val-at-start ignored on resume (step %d)", step)
        else:
            run_validation(update_best=False)

    workers = default_workers() if args.workers is None else args.workers
    batches = GroupBatchSampler(len(train_files), args.group_size, args.seed, start_step=step)
    loader = make_loader(GroupDataset(train_files), batches, workers, pin_memory=device.type == "cuda")
    budget = args.max_steps_this_run if args.max_steps_this_run is not None else args.steps
    ran, consecutive, window = 0, 0, []
    validated_at = None
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    t_wait = time.time()
    for images, labels in loader:
        if step >= args.steps or ran >= budget:
            break
        t0 = time.time()
        wait = t0 - t_wait
        stats = trainer.train_step(images, labels, step)
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        step += 1
        ran += 1
        stats.update(step_s=time.time() - t0, data_wait_s=wait)
        window.append(stats)
        consecutive = consecutive + 1 if stats["nonfinite"] else 0
        if consecutive >= MAX_CONSECUTIVE_NONFINITE:
            log.error("%d consecutive non-finite steps at step %d: aborting", consecutive, step)
            return EXIT_NONFINITE
        if step % max(1, args.log_every) == 0 or step == args.steps:
            rec = {k: v for k, v in stats.items() if k not in ("step_s", "data_wait_s")}
            rec.update(type="train", step=step, step_s=float(np.mean([w["step_s"] for w in window])),
                       data_wait_s=float(np.mean([w["data_wait_s"] for w in window])),
                       nonfinite=int(sum(w["nonfinite"] for w in window)))
            mem = compat.gpu_memory_stats(device)
            rec["gpu_peak_allocated_mib"] = mem["peak_allocated_mib"] if mem else 0.0
            rec["gpu_peak_reserved_mib"] = mem["peak_reserved_mib"] if mem else 0.0
            write(rec)
            log.info("step %d total %.4f dice_pair %.4f dice_tmpl %.4f lr %.2e %.2fs/step (wait %.2fs)",
                     step, rec["total"], rec["dice_pair"], rec["dice_tmpl"], rec["lr"], rec["step_s"],
                     rec["data_wait_s"])
            window = []
            if device.type == "cuda":
                torch.cuda.reset_peak_memory_stats(device)
        if args.val_every > 0 and step % args.val_every == 0:
            run_validation()
            validated_at = step
        if args.ckpt_every > 0 and step % args.ckpt_every == 0:
            save_last()
        t_wait = time.time()
    if step >= args.steps and validated_at != step:
        run_validation()
    save_last()
    log.info("stopped at step %d (%d this run)", step, ran)
    return 0


def main(argv=None):
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(levelname)s %(message)s")
    sys.exit(run(argv))


if __name__ == "__main__":
    main()
