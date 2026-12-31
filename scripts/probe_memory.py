"""Peak GPU memory and step time vs group size N, patches P and MLP type (design 9).

    python scripts/probe_memory.py --n-list 4,8,16,32 --patches-list 16,32,64 --patch-size 11 \
        --mlp fourier,siren [--amp] [--ckpt-encoder] [--ckpt-decoder C] [--steps 6] \
        [--grid 160,224,192] [--device cuda] [--memory-fraction F] \
        [--deformation svf_coarse --svf-factor 2 --svf-steps 7 --svf-residual 1 --lambda-smooth-coarse 4] \
        [--cascade none|frozen|recursive --stage1-residual 0|1 --passes 2 --recursive-grad full|detach \
         --fullres-chunk 4] \
        [--lambda-pair-fold 1 --pair-fold-pairs 16 --pair-fold-patches 16 --pair-fold-patch-size 9 \
         --pair-fold-chunk 4] \
        [--implicit-stage 1 --stage-context aligned|same_voxel|none --stage-margin 3 --stage-train stage|all \
         --stage-chunk 1 --stage-features pass1|pass2 [--lambda-stage-inv-fold 1] [--lambda-stage-composed-fold 1 \
         --stage-composed-fold-map pair|inverse --stage-composed-fold-pairs 16 --stage-composed-fold-patch-size 5 \
         --stage-composed-fold-guard 3 --stage-composed-fold-chunk 4]] --out probe.json

The parent process launches one subprocess per configuration (``--single``), so an OOM cannot
poison later configurations; for a given (MLP, P) the N sweep stops after the first OOM. Each
child builds the real model, random images / labels of --grid on the device (no data read) and
runs --steps training steps with `inrgroup.train.Trainer.train_step`, then prints one JSON line:
status (ok | oom | error), peak_allocated_mib, peak_reserved_mib, median step_s of the steps
after 2 warm-up steps, k_points, n, patches, mlp, amp, ckpt flags and the deformation settings
(deformation, svf_factor, svf_steps, svf_residual, lambda_smooth_coarse). The parent writes all
records to --out and prints a table.

Cascades (cascade design 7.1): --cascade frozen trains the probed model as stage 2 behind a
randomly initialised frozen stage 1 of x2's architecture (svf_coarse factor 2, 7 steps, no
residual; --stage1-residual 1: x3b's, with the default fourier decoder), same --grid and
--enc-widths; its zero-initialised heads give the identity pre-warp, which changes neither the
memory nor the op count. --cascade recursive runs the probed model --passes times
(--recursive-grad full | detach). Records gain cascade, passes, recursive_grad, stage1_residual,
fullres_chunk and, for frozen, frozen_s (median wall time of the frozen pre-warp over the timed
steps) and frozen_peak_mib (peak allocated during the frozen phase of the first timed step);
peak_allocated_mib / peak_reserved_mib stay the maxima over all steps.

Pair-map fold term (pair-fold design 7): --lambda-pair-fold > 0 adds `inrgroup.pairfold.PairFoldTerm`
to the trainer (uniform lattice centres, no foreground mask) with min(--pair-fold-pairs, N) pairs
of --pair-fold-patches voxel-aligned patches of --pair-fold-patch-size^3 points, in chunks of
--pair-fold-chunk pairs. Only svf_coarse without the residual (--svf-residual 0; the probe's
default is 1), --svf-steps >= 1, --svf-factor >= 2, single pass or --cascade recursive. Records gain
lambda_pair_fold, pair_fold_pairs (requested), pair_fold_pairs_used, pair_fold_patches,
pair_fold_patch_size and pair_fold_chunk; the label gets '+pf<pairs>' (requested pairs).

Implicit group stage (implicit-group-stage design 7.2, 8.2): --implicit-stage 1 adds the stage to
the probed svf_coarse model (--stage-context aligned | same_voxel | none, --stage-margin E lattice
steps per side, --stage-train stage | all, --stage-chunk subjects per checkpointed decode chunk).
The child uses a voxel-aligned sampler with the margin; in mode stage its random coarse model is
frozen without an init (zero velocity heads give phi = id, which changes neither the op count nor
the memory). Only svf_coarse without the residual (--svf-residual 0), --svf-steps >= 1,
--svf-factor >= 2, single pass or --cascade recursive, no pair-map fold term, mode all not with
--recursive-grad detach. Records gain implicit_stage, stage_context, stage_margin, stage_train and
stage_chunk (None without the stage); the label gets '+stg:<context>[:all][:m<E>]' (':m<E>' only
for E != 3). Older records read as no stage.

Pass-2 features (stage-pass2-features design 6): --stage-features pass1 | pass2 (default pass1) selects the
encoder pass whose feature heads the stage reads; pass2 needs --implicit-stage 1 and --cascade recursive
(checked in the parent, exit 2), --stage-features pass2 without --implicit-stage 1 exits 2 as well. Records
gain stage_features (None without the stage); the label gets ':p2' right after the context
('V2x2:full+stg:aligned:p2'). Older records read as pass1 (no suffix).

Inverse stage fold term (stage-inverse-fold design 3.6): --lambda-stage-inv-fold W > 0 (finite; needs
--implicit-stage 1, checked in the parent) goes into the stage child's LossConfig with the default form,
tau and delta (they do not change the cost): the child also integrates exp(-w) on the training lattices.
Records gain lambda_stage_inv_fold (always; 0.0 without the term); the label gets ':inv' at the end of
the '+stg:' suffix. Older records read as weight 0.

Composed stage fold term (stage-composed-fold design 6, 7): --lambda-stage-composed-fold W > 0 (finite; needs
--implicit-stage 1 and --stage-train stage, checked in the parent) goes into the stage child's LossConfig with
--stage-composed-fold-map pair | inverse, min(--stage-composed-fold-pairs, N) pairs, --stage-composed-fold-patch-size
k_s, --stage-composed-fold-guard G (<= --stage-margin, k_s <= --patch-size + 2 (margin - G) - 1) and
--stage-composed-fold-chunk; form / tau / delta stay at their defaults (they do not change the cost). Records gain
lambda_stage_composed_fold, stage_composed_fold_map, stage_composed_fold_pairs (requested),
stage_composed_fold_pairs_used (child, with the term), stage_composed_fold_patch_size, stage_composed_fold_guard and
stage_composed_fold_chunk; the label gets ':cf<M>' (pair map) or ':cfi<M>' (inverse map), M the requested pairs, at
the end of the '+stg:' suffix. Older records read as weight 0.
"""
import argparse
import json
import math
import os
import subprocess
import sys
import time
import traceback

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO not in sys.path:
    sys.path.insert(0, REPO)

WARMUP_STEPS = 2
CASCADE_MODES = ("none", "frozen", "recursive")   # = inrgroup.cascade.MODES (the parent does not import torch)
MAX_PASSES = 4                                    # = inrgroup.cascade.MAX_PASSES
STAGE_CONTEXTS = ("aligned", "same_voxel", "none")   # = inrgroup.stage.STAGE_CONTEXTS
STAGE_TRAIN_MODES = ("stage", "all")                 # = inrgroup.stage.STAGE_TRAIN_MODES
DEFAULT_MARGIN = 3                                   # = inrgroup.stage.DEFAULT_MARGIN
MAX_MARGIN = 8                                       # = inrgroup.stage.MAX_MARGIN
STAGE_COMPOSED_MAPS = ("pair", "inverse")            # = inrgroup.stagefold.MAPS
STAGE_FEATURES = ("pass1", "pass2")                  # = inrgroup.stage.STAGE_FEATURES


def _ints(s):
    return [int(v) for v in str(s).split(",") if v.strip()]


def _strs(s):
    return [v.strip() for v in str(s).split(",") if v.strip()]


def build_parser():
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    a = p.add_argument
    a("--n-list", type=_ints, default=[4, 8, 16, 32])
    a("--patches-list", type=_ints, default=[16, 32, 64])
    a("--patch-size", type=int, default=11)
    a("--mlp", type=_strs, default=["fourier", "siren"])
    a("--amp", action="store_true")
    a("--ckpt-encoder", action="store_true")
    a("--ckpt-decoder", type=int, default=None)
    a("--steps", type=int, default=6)
    a("--grid", type=_ints, default=[160, 224, 192])
    a("--enc-widths", type=_ints, default=None, help="ModelConfig enc_widths (default: ModelConfig's)")
    a("--feature-scales", type=_ints, default=None)
    a("--feature-dim", type=int, default=None)
    a("--hidden", type=int, default=None)
    a("--layers", type=int, default=None)
    a("--ncc-window", type=int, default=9)
    a("--deformation", default="centered_disp", help="ModelConfig deformation (centered_disp or svf_coarse)")
    a("--svf-factor", type=int, default=2)
    a("--svf-steps", type=int, default=7)
    a("--svf-residual", type=int, choices=(0, 1), default=1)
    a("--lambda-smooth-coarse", type=float, default=0.0)
    a("--cascade", default="none", choices=CASCADE_MODES,
      help="frozen: random frozen stage 1 (x2 architecture) + the probed model as stage 2; recursive: --passes passes")
    a("--stage1-residual", type=int, choices=(0, 1), default=0,
      help="--cascade frozen: stage 1 with the INR residual (x3b architecture)")
    a("--passes", type=int, default=2, help="--cascade recursive: passes K in [2, %d]" % MAX_PASSES)
    a("--recursive-grad", default="full", choices=("full", "detach"))
    a("--fullres-chunk", type=int, default=4, help="subject chunk of the 1 mm head / integration / V2 pre-warp")
    a("--lambda-pair-fold", type=float, default=0.0, help="pair-map fold term weight (0 = off)")
    a("--pair-fold-pairs", type=int, default=16, help="pairs per step (the child uses min(pairs, N))")
    a("--pair-fold-patches", type=int, default=16, help="voxel-aligned patches per pair")
    a("--pair-fold-patch-size", type=int, default=9)
    a("--pair-fold-chunk", type=int, default=4, help="pairs per checkpointed chunk")
    a("--implicit-stage", type=int, choices=(0, 1), default=0, help="1 = add the implicit group stage")
    a("--stage-context", default="aligned", choices=STAGE_CONTEXTS)
    a("--stage-margin", type=int, default=DEFAULT_MARGIN, help="lattice enlargement E per side, 1-%d" % MAX_MARGIN)
    a("--stage-train", default="stage", choices=STAGE_TRAIN_MODES,
      help="stage = random coarse model frozen (no init); all = joint")
    a("--stage-chunk", type=int, default=1, help="subjects per checkpointed stage decode chunk")
    a("--stage-features", default="pass1", choices=STAGE_FEATURES,
      help="--implicit-stage 1: the encoder pass whose feature heads the stage reads (pass2: --cascade recursive)")
    a("--lambda-stage-inv-fold", type=float, default=0.0,
      help="--implicit-stage 1: inverse stage fold term weight (0 = off; the cost does not depend on the weight)")
    a("--lambda-stage-composed-fold", type=float, default=0.0,
      help="--implicit-stage 1, --stage-train stage: composed stage fold term weight (0 = off)")
    a("--stage-composed-fold-map", default="pair", choices=STAGE_COMPOSED_MAPS)
    a("--stage-composed-fold-pairs", type=int, default=16, help="pairs per step (the child uses min(pairs, N))")
    a("--stage-composed-fold-patch-size", type=int, default=5, help="k_s of the target-space lattices")
    a("--stage-composed-fold-guard", type=int, default=3, help="corner nodes >= G nodes inside the stage lattices")
    a("--stage-composed-fold-chunk", type=int, default=4, help="pairs per checkpointed chunk")
    a("--device", default="cuda")
    a("--memory-fraction", type=float, default=None)
    a("--timeout", type=float, default=1800.0, help="seconds per configuration")
    a("--out", default=None, help="JSON output (parent)")
    a("--single", action="store_true", help=argparse.SUPPRESS)
    a("--n", type=int, default=None, help=argparse.SUPPRESS)
    a("--patches", type=int, default=None, help=argparse.SUPPRESS)
    return p


def _record(args, mlp, n, patches):
    rec = {"mlp": mlp, "n": n, "patches": patches, "patch_size": args.patch_size,
            "k_points": patches * args.patch_size ** 3, "amp": bool(args.amp), "ckpt_encoder": bool(args.ckpt_encoder),
            "ckpt_decoder": args.ckpt_decoder, "grid": list(args.grid), "device": args.device, "steps": args.steps,
            "deformation": args.deformation, "svf_factor": args.svf_factor, "svf_steps": args.svf_steps,
            "svf_residual": bool(args.svf_residual), "lambda_smooth_coarse": args.lambda_smooth_coarse,
            "cascade": args.cascade, "fullres_chunk": args.fullres_chunk,
            "passes": {"frozen": 2, "recursive": args.passes}.get(args.cascade),
            "recursive_grad": args.recursive_grad if args.cascade == "recursive" else None,
            "stage1_residual": bool(args.stage1_residual) if args.cascade == "frozen" else None,
            "lambda_pair_fold": args.lambda_pair_fold, "pair_fold_pairs": args.pair_fold_pairs,
            "pair_fold_patches": args.pair_fold_patches, "pair_fold_patch_size": args.pair_fold_patch_size,
            "pair_fold_chunk": args.pair_fold_chunk, "lambda_stage_inv_fold": args.lambda_stage_inv_fold,
            "lambda_stage_composed_fold": args.lambda_stage_composed_fold,
            "stage_composed_fold_map": args.stage_composed_fold_map,
            "stage_composed_fold_pairs": args.stage_composed_fold_pairs,
            "stage_composed_fold_patch_size": args.stage_composed_fold_patch_size,
            "stage_composed_fold_guard": args.stage_composed_fold_guard,
            "stage_composed_fold_chunk": args.stage_composed_fold_chunk}
    stg = bool(args.implicit_stage)
    rec.update(implicit_stage=stg, stage_context=args.stage_context if stg else None,
               stage_margin=args.stage_margin if stg else None, stage_train=args.stage_train if stg else None,
               stage_chunk=args.stage_chunk if stg else None, stage_features=args.stage_features if stg else None)
    return rec


def _stage_errors(args):
    """Messages for implicit-stage flags the child cannot build (checked in the parent, exit 2)."""
    if not args.implicit_stage:
        if args.stage_features != "pass1":
            return ["--stage-features %s needs --implicit-stage 1" % args.stage_features]
        return []
    errs = []
    if args.stage_features == "pass2" and args.cascade != "recursive":
        errs.append("--stage-features pass2 needs --cascade recursive (got --cascade %s)" % args.cascade)
    if args.deformation != "svf_coarse":
        errs.append("--implicit-stage 1 needs --deformation svf_coarse, got %s" % args.deformation)
    if args.svf_residual:
        errs.append("--implicit-stage 1 needs --svf-residual 0")
    if args.svf_factor < 2:
        errs.append("--implicit-stage 1 needs --svf-factor >= 2, got %d" % args.svf_factor)
    if args.svf_steps < 1:
        errs.append("--implicit-stage 1 needs --svf-steps >= 1, got %d" % args.svf_steps)
    if args.cascade == "frozen":
        errs.append("--implicit-stage 1 does not support --cascade frozen")
    if args.lambda_pair_fold != 0:
        errs.append("--implicit-stage 1 does not support --lambda-pair-fold")
    if not 1 <= args.stage_margin <= MAX_MARGIN:
        errs.append("--stage-margin must be in [1, %d], got %d" % (MAX_MARGIN, args.stage_margin))
    if args.stage_chunk < 1:
        errs.append("--stage-chunk must be >= 1, got %d" % args.stage_chunk)
    if args.stage_train == "all" and args.cascade == "recursive" and args.recursive_grad == "detach":
        errs.append("--stage-train all needs --recursive-grad full")
    return errs


def _stage_inv_fold_errors(args):
    """Messages for an inverse stage fold weight the child cannot build (checked in the parent, exit 2)."""
    w = args.lambda_stage_inv_fold
    if not math.isfinite(w) or w < 0:
        return ["--lambda-stage-inv-fold must be finite and >= 0, got %r" % w]
    if w > 0 and not args.implicit_stage:
        return ["--lambda-stage-inv-fold needs --implicit-stage 1"]
    return []


def _stage_composed_fold_errors(args):
    """Messages for composed stage fold flags the child cannot build (checked in the parent, exit 2): the
    LossConfig ranges always, the model / lattice rules with the term on."""
    w = args.lambda_stage_composed_fold
    if not math.isfinite(w) or w < 0:
        return ["--lambda-stage-composed-fold must be finite and >= 0, got %r" % w]
    errs = []
    for name, low in (("stage_composed_fold_pairs", 1), ("stage_composed_fold_patch_size", 3),
                      ("stage_composed_fold_guard", 2), ("stage_composed_fold_chunk", 1)):
        if getattr(args, name) < low:
            errs.append("--%s must be >= %d, got %d" % (name.replace("_", "-"), low, getattr(args, name)))
    if w == 0 or errs:
        return errs
    if not args.implicit_stage:
        return ["--lambda-stage-composed-fold needs --implicit-stage 1"]
    if args.stage_train == "all":
        errs.append("--lambda-stage-composed-fold needs --stage-train stage")
    g = args.stage_composed_fold_guard
    if g > args.stage_margin:
        errs.append("--stage-composed-fold-guard %d exceeds --stage-margin %d" % (g, args.stage_margin))
    else:
        usable = args.patch_size + 2 * (args.stage_margin - g)
        if args.stage_composed_fold_patch_size > usable - 1:
            errs.append("--stage-composed-fold-patch-size %d does not fit the usable template block %d^3 (needs <= %d)"
                        % (args.stage_composed_fold_patch_size, usable, usable - 1))
    return errs


def _pair_fold_errors(args):
    """Messages for pair-map fold flags the child cannot build (checked in the parent, exit 2)."""
    errs = []
    w = args.lambda_pair_fold
    if not math.isfinite(w) or w < 0:
        errs.append("--lambda-pair-fold must be finite and >= 0, got %r" % w)
    for name in ("pair_fold_pairs", "pair_fold_patches", "pair_fold_chunk"):
        if getattr(args, name) < 1:
            errs.append("--%s must be >= 1, got %d" % (name.replace("_", "-"), getattr(args, name)))
    if args.pair_fold_patch_size < 3:
        errs.append("--pair-fold-patch-size must be >= 3, got %d" % args.pair_fold_patch_size)
    if not (math.isfinite(w) and w > 0):
        return errs
    if args.deformation != "svf_coarse":
        errs.append("--lambda-pair-fold needs --deformation svf_coarse, got %s" % args.deformation)
    if args.svf_residual:
        errs.append("--lambda-pair-fold needs --svf-residual 0")
    if args.svf_steps < 1:
        errs.append("--lambda-pair-fold needs --svf-steps >= 1, got %d" % args.svf_steps)
    if args.svf_factor < 2:
        errs.append("--lambda-pair-fold needs --svf-factor >= 2, got %d" % args.svf_factor)
    if args.cascade == "frozen":
        errs.append("--lambda-pair-fold does not support --cascade frozen")
    return errs


def _cascade_errors(args):
    """Messages for flag combinations the child cannot build (checked in the parent, exit 2)."""
    errs = []
    if args.passes < 2 or args.passes > MAX_PASSES:
        errs.append("--passes must be in [2, %d], got %d" % (MAX_PASSES, args.passes))
    if args.fullres_chunk < 1:
        errs.append("--fullres-chunk must be >= 1, got %d" % args.fullres_chunk)
    if args.cascade == "none":
        return errs
    if args.deformation != "svf_coarse" or args.svf_steps < 1:
        errs.append("--cascade %s needs --deformation svf_coarse with --svf-steps >= 1" % args.cascade)
    if args.cascade == "frozen" and args.passes != 2:
        errs.append("--cascade frozen has 2 passes, got --passes %d" % args.passes)
    if args.cascade == "recursive" and (args.svf_residual or args.svf_factor < 2):
        errs.append("--cascade recursive needs --svf-residual 0 and --svf-factor >= 2")
    return errs


def _stage1_config(args):
    """ModelConfig of the probe's random frozen stage 1: x2 (svf_coarse factor 2, 7 steps, no
    residual) or, with --stage1-residual 1, x3b (the same with the residual and ModelConfig's
    default fourier decoder); grid and --enc-widths of the probed model."""
    from inrgroup.model import ModelConfig
    kw = {"grid_shape": tuple(args.grid), "decoder": "fourier", "deformation": "svf_coarse", "svf_factor": 2,
          "svf_steps": 7, "svf_residual": bool(args.stage1_residual)}
    if args.enc_widths is not None:
        kw["enc_widths"] = tuple(args.enc_widths)
    return ModelConfig(**kw)


def _cascade_runtime(args, model, device):
    """(CascadeRuntime, FrozenStage or None) of --cascade frozen / recursive."""
    from inrgroup import cascade as CC
    from inrgroup.model import build_model
    if args.cascade == "frozen":
        cfg1 = _stage1_config(args)
        CC.check_frozen_pair(cfg1, model.cfg)
        frozen = CC.FrozenStage(build_model(cfg1).to(device))
        frozen.profile = True
        return CC.CascadeRuntime("frozen", model, frozen=frozen, fullres_chunk=args.fullres_chunk,
                                 lambda_smooth_coarse=args.lambda_smooth_coarse), frozen
    CC.check_recursive(model.cfg)
    return CC.CascadeRuntime("recursive", model, passes=args.passes, recursive_grad=args.recursive_grad,
                             fullres_chunk=args.fullres_chunk, lambda_smooth_coarse=args.lambda_smooth_coarse), None


def single(args):
    """Child: one configuration; prints exactly one JSON line (last line of stdout)."""
    import torch
    from inrgroup import compat
    from inrgroup.losses import LossConfig
    from inrgroup.model import ModelConfig, build_model
    from inrgroup.sampling import PatchSampler
    from inrgroup.train import Trainer

    mlp = args.mlp[0]
    rec = _record(args, mlp, args.n, args.patches)
    rec.update(status="error", peak_allocated_mib=0.0, peak_reserved_mib=0.0, step_s=None)
    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        device = torch.device("cpu")
        rec["device"] = "cpu"
    if device.type == "cuda" and device.index is None:
        device = torch.device("cuda", torch.cuda.current_device())
    before_reset = None      # peak stats of the steps before the frozen-phase reset (frozen only)
    try:
        if device.type == "cuda":
            if args.memory_fraction:
                torch.cuda.set_per_process_memory_fraction(float(args.memory_fraction), device)
            torch.cuda.reset_peak_memory_stats(device)
        kw = {"grid_shape": tuple(args.grid), "decoder": mlp, "deformation": args.deformation,
              "svf_factor": args.svf_factor, "svf_steps": args.svf_steps, "svf_residual": bool(args.svf_residual)}
        for k in ("enc_widths", "feature_scales"):
            if getattr(args, k) is not None:
                kw[k] = tuple(getattr(args, k))
        for k in ("feature_dim", "hidden", "layers"):
            if getattr(args, k) is not None:
                kw[k] = getattr(args, k)
        if args.implicit_stage:
            kw.update(implicit_stage=True, stage_context=args.stage_context, stage_features=args.stage_features)
        cfg = ModelConfig(**kw)
        compat.seed_all(0)
        model = build_model(cfg, ckpt_encoder=args.ckpt_encoder, ckpt_decoder=args.ckpt_decoder,
                            fullres_chunk=args.fullres_chunk).to(device)
        stage_kw = {}
        if args.implicit_stage:      # implicit-group-stage design 7.2: random coarse model, frozen in mode stage
            from inrgroup.stage import StageTrainConfig
            if args.stage_train == "stage":
                model.freeze_coarse()
            stage_kw["stage_cfg"] = StageTrainConfig(train=args.stage_train, margin=args.stage_margin,
                                                     chunk=args.stage_chunk)
        runtime, frozen = (None, None) if args.cascade == "none" else _cascade_runtime(args, model, device)
        if args.implicit_stage:
            sampler = PatchSampler(model.grid, args.patches, args.patch_size, 1.0, None, 0.0, seed=0, align="voxel",
                                   margin=args.stage_margin)
        else:
            sampler = PatchSampler(model.grid, args.patches, args.patch_size, 1.0, None, 0.0, seed=0)
        if args.lambda_pair_fold > 0:
            from inrgroup import pairfold
            rec["pair_fold_pairs_used"] = m_used = min(args.pair_fold_pairs, args.n)
            loss_cfg = LossConfig(ncc_window=args.ncc_window, lambda_smooth_coarse=args.lambda_smooth_coarse,
                                  lambda_pair_fold=args.lambda_pair_fold, pair_fold_pairs=m_used,
                                  pair_fold_patches=args.pair_fold_patches,
                                  pair_fold_patch_size=args.pair_fold_patch_size, pair_fold_chunk=args.pair_fold_chunk)
            term = pairfold.PairFoldTerm(model.grid, loss_cfg, seed=0, fg_mask=None, fg_fraction=0.0)
            trainer = Trainer(model, loss_cfg, sampler, device, lr=1e-4, warmup=0, steps=max(1, args.steps),
                              amp=args.amp, flip_prob=0.5, cascade=runtime, pair_fold=term)
        else:
            inv_kw = {"lambda_stage_inv_fold": args.lambda_stage_inv_fold} if args.implicit_stage else {}
            if args.implicit_stage and args.lambda_stage_composed_fold > 0:   # stage-composed-fold design 6
                rec["stage_composed_fold_pairs_used"] = m_cf = min(args.stage_composed_fold_pairs, args.n)
                inv_kw.update(lambda_stage_composed_fold=args.lambda_stage_composed_fold,
                              stage_composed_fold_map=args.stage_composed_fold_map, stage_composed_fold_pairs=m_cf,
                              stage_composed_fold_patch_size=args.stage_composed_fold_patch_size,
                              stage_composed_fold_guard=args.stage_composed_fold_guard,
                              stage_composed_fold_chunk=args.stage_composed_fold_chunk)
            loss_cfg = LossConfig(ncc_window=args.ncc_window, lambda_smooth_coarse=args.lambda_smooth_coarse, **inv_kw)
            trainer = Trainer(model, loss_cfg, sampler, device, lr=1e-4, warmup=0,
                              steps=max(1, args.steps), amp=args.amp, flip_prob=0.5, cascade=runtime, **stage_kw)
        gen = torch.Generator(device=device).manual_seed(0)
        shape = (args.n,) + tuple(args.grid)
        images = torch.rand((args.n, 1) + tuple(args.grid), generator=gen, device=device)
        labels = torch.randint(0, 19, shape, generator=gen, device=device, dtype=torch.int64).to(torch.uint8)
        first_timed = WARMUP_STEPS if args.steps > WARMUP_STEPS else 0
        times, frozen_times = [], []
        for step in range(args.steps):
            if frozen is not None and step == first_timed and device.type == "cuda":
                before_reset = compat.gpu_memory_stats(device)
                torch.cuda.reset_peak_memory_stats(device)
            t0 = time.time()
            stats = trainer.train_step(images, labels, step)
            if device.type == "cuda":
                torch.cuda.synchronize(device)
            times.append(time.time() - t0)
            if frozen is not None and step >= first_timed:
                frozen_times.append(frozen.last_s)
                if step == first_timed:
                    rec["frozen_peak_mib"] = frozen.last_peak_mib
        timed = times[WARMUP_STEPS:] if len(times) > WARMUP_STEPS else times
        timed = sorted(timed)
        rec["step_s"] = timed[len(timed) // 2] if timed else None
        if frozen is not None:
            frozen_times = sorted(frozen_times)
            rec["frozen_s"] = frozen_times[len(frozen_times) // 2] if frozen_times else None
        rec["nonfinite"] = int(stats["nonfinite"]) if args.steps else 0
        rec["n_parameters"] = model.n_parameters()
        rec["status"] = "ok"
    except Exception as e:  # noqa: BLE001 - every failure becomes a record
        rec["status"] = "oom" if compat.is_oom(e) else "error"
        rec["error"] = "%s: %s" % (type(e).__name__, str(e).splitlines()[0] if str(e) else "")
        if rec["status"] == "error":
            traceback.print_exc(file=sys.stderr)
    mem = compat.gpu_memory_stats(device)
    if mem:
        if before_reset:     # the maxima over all steps, also those before the frozen-phase reset
            mem = {k: max(v, before_reset[k]) for k, v in mem.items()}
        rec.update(mem)
    print(json.dumps(rec, sort_keys=True), flush=True)
    return 0


def _run_child(args, mlp, n, patches):
    cmd = [sys.executable, os.path.abspath(__file__), "--single", "--mlp", mlp, "--n", str(n),
           "--patches", str(patches), "--patch-size", str(args.patch_size), "--steps", str(args.steps),
           "--grid", ",".join(str(v) for v in args.grid), "--device", args.device,
           "--ncc-window", str(args.ncc_window), "--deformation", args.deformation,
           "--svf-factor", str(args.svf_factor), "--svf-steps", str(args.svf_steps),
           "--svf-residual", str(int(args.svf_residual)), "--lambda-smooth-coarse", repr(float(args.lambda_smooth_coarse)),
           "--cascade", args.cascade, "--stage1-residual", str(int(args.stage1_residual)),
           "--passes", str(args.passes), "--recursive-grad", args.recursive_grad,
           "--fullres-chunk", str(args.fullres_chunk), "--lambda-pair-fold", repr(float(args.lambda_pair_fold)),
           "--pair-fold-pairs", str(args.pair_fold_pairs), "--pair-fold-patches", str(args.pair_fold_patches),
           "--pair-fold-patch-size", str(args.pair_fold_patch_size), "--pair-fold-chunk", str(args.pair_fold_chunk),
           "--implicit-stage", str(int(args.implicit_stage)), "--stage-context", args.stage_context,
           "--stage-margin", str(args.stage_margin), "--stage-train", args.stage_train,
           "--stage-chunk", str(args.stage_chunk), "--stage-features", args.stage_features,
           "--lambda-stage-inv-fold", repr(float(args.lambda_stage_inv_fold)),
           "--lambda-stage-composed-fold", repr(float(args.lambda_stage_composed_fold)),
           "--stage-composed-fold-map", args.stage_composed_fold_map,
           "--stage-composed-fold-pairs", str(args.stage_composed_fold_pairs),
           "--stage-composed-fold-patch-size", str(args.stage_composed_fold_patch_size),
           "--stage-composed-fold-guard", str(args.stage_composed_fold_guard),
           "--stage-composed-fold-chunk", str(args.stage_composed_fold_chunk)]
    for k in ("enc_widths", "feature_scales"):
        if getattr(args, k) is not None:
            cmd += ["--" + k.replace("_", "-"), ",".join(str(v) for v in getattr(args, k))]
    for k in ("feature_dim", "hidden", "layers", "ckpt_decoder", "memory_fraction"):
        if getattr(args, k) is not None:
            cmd += ["--" + k.replace("_", "-"), str(getattr(args, k))]
    if args.amp:
        cmd.append("--amp")
    if args.ckpt_encoder:
        cmd.append("--ckpt-encoder")
    rec = _record(args, mlp, n, patches)
    t0 = time.time()
    try:
        out = subprocess.run(cmd, capture_output=True, text=True, timeout=args.timeout, stdin=subprocess.DEVNULL)
    except subprocess.TimeoutExpired:
        rec.update(status="error", error="timeout after %.0f s" % args.timeout)
        return rec
    lines = [l for l in out.stdout.splitlines() if l.strip().startswith("{")]
    if lines:
        try:
            rec = json.loads(lines[-1])
        except ValueError:
            lines = []
    if not lines:
        rec.update(status="error", error="no JSON from child (exit %d): %s" % (
            out.returncode, out.stderr.strip().splitlines()[-1] if out.stderr.strip() else ""))
    rec["wall_s"] = time.time() - t0
    return rec


def _fmt(v, f="%.0f"):
    return "-" if v is None else (f % v)


def _deform_label(r):
    """centered_disp, or svf<factor>_res / svf<factor>_nores (older records: centered_disp);
    cascades prefix V1: / V1s1res: (frozen stage 1 without / with the residual) or are
    V2x<K>:<grad> (recursive). With the pair-map fold term on, '+pf<pairs>' (requested pairs) is
    appended; with the implicit stage '+stg:<context>[:p2][:all][:m<E>][:inv][:cf<M>|:cfi<M>]' (':p2' for
    pass-2 features, ':all' for mode all, ':m<E>' for a margin other than 3, ':inv' with the inverse stage fold
    term, ':cf<M>' / ':cfi<M>' with the composed stage fold term on the pair / inverse map, M the requested
    pairs). Older records read as plain (and as weight 0, no stage, pass-1 features)."""
    cascade = r.get("cascade") or "none"
    pf = "+pf%s" % r.get("pair_fold_pairs") if (r.get("lambda_pair_fold") or 0) > 0 else ""
    if r.get("implicit_stage"):
        margin = r.get("stage_margin")
        cf = ""
        if (r.get("lambda_stage_composed_fold") or 0) > 0:
            cf = ":%s%s" % ("cfi" if r.get("stage_composed_fold_map") == "inverse" else "cf",
                            r.get("stage_composed_fold_pairs"))
        pf += "+stg:%s%s%s%s%s%s" % (r.get("stage_context") or "aligned",
                                     ":p2" if r.get("stage_features") == "pass2" else "",
                                     ":all" if r.get("stage_train") == "all" else "",
                                     ":m%s" % margin if margin not in (None, DEFAULT_MARGIN) else "",
                                     ":inv" if (r.get("lambda_stage_inv_fold") or 0) > 0 else "", cf)
    if cascade == "recursive":
        return "V2x%s:%s" % (r.get("passes") or 2, r.get("recursive_grad") or "full") + pf
    d = r.get("deformation") or "centered_disp"
    label = d if d != "svf_coarse" else "svf%s_%s" % (r.get("svf_factor"), "res" if r.get("svf_residual") else "nores")
    if cascade == "frozen":
        return ("V1s1res:" if r.get("stage1_residual") else "V1:") + label + pf
    return label + pf


def table(records):
    width = max([13] + [len(_deform_label(r)) for r in records])
    frozen = any(r.get("frozen_s") is not None for r in records)
    cols = ("deformation", "mlp", "n", "P", "K", "amp", "ckE", "ckD", "alloc_MiB", "resv_MiB", "step_s")
    head = ("%-*s %-8s %4s %4s %8s %5s %6s %6s %10s %10s %8s" % ((width,) + cols)) + (
        " %8s" % "frozen_s" if frozen else "")
    rows = [head, "-" * len(head)]
    for r in records:
        rows.append(("%-*s %-8s %4d %4d %8d %5s %6s %6s %10s %10s %8s" % (
            width, _deform_label(r), r["mlp"], r["n"], r["patches"], r["k_points"], "y" if r.get("amp") else "n",
            "y" if r.get("ckpt_encoder") else "n", _fmt(r.get("ckpt_decoder"), "%d"),
            _fmt(r.get("peak_allocated_mib")), _fmt(r.get("peak_reserved_mib")), _fmt(r.get("step_s"), "%.3f")))
            + (" %8s" % _fmt(r.get("frozen_s"), "%.3f") if frozen else "") + "  %s" % r.get("status"))
    return "\n".join(rows)


def main(argv=None):
    parser = build_parser()
    args = parser.parse_args(argv)
    errs = (_cascade_errors(args) + _pair_fold_errors(args) + _stage_errors(args) + _stage_inv_fold_errors(args)
            + _stage_composed_fold_errors(args))
    if errs:
        parser.error("; ".join(errs))
    if args.single:
        if args.n is None or args.patches is None:
            raise SystemExit("--single needs --n and --patches")
        return single(args)
    records = []
    for mlp in args.mlp:
        for patches in args.patches_list:
            for n in args.n_list:
                rec = _run_child(args, mlp, n, patches)
                records.append(rec)
                print("%-8s n=%-4d P=%-4d %-5s alloc %s MiB, step %s s" % (
                    mlp, n, patches, rec.get("status"), _fmt(rec.get("peak_allocated_mib")),
                    _fmt(rec.get("step_s"), "%.3f")), flush=True)
                if rec.get("status") == "oom":
                    break
    if args.out:
        os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
        with open(args.out, "w") as f:
            json.dump({"records": records, "argv": sys.argv[1:]}, f, indent=2, sort_keys=True)
    print(table(records), flush=True)
    return 0 if all(r.get("status") in ("ok", "oom") for r in records) else 1


if __name__ == "__main__":
    sys.exit(main())
