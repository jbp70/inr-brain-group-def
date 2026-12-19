"""Peak GPU memory and step time vs group size N, patches P and MLP type (design 9).

    python scripts/probe_memory.py --n-list 4,8,16,32 --patches-list 16,32,64 --patch-size 11 \
        --mlp fourier,siren [--amp] [--ckpt-encoder] [--ckpt-decoder C] [--steps 6] \
        [--grid 160,224,192] [--device cuda] [--memory-fraction F] \
        [--deformation svf_coarse --svf-factor 2 --svf-steps 7 --svf-residual 1 --lambda-smooth-coarse 4] \
        [--cascade none|frozen|recursive --stage1-residual 0|1 --passes 2 --recursive-grad full|detach \
         --fullres-chunk 4] \
        [--lambda-pair-fold 1 --pair-fold-pairs 16 --pair-fold-patches 16 --pair-fold-patch-size 9 \
         --pair-fold-chunk 4] --out probe.json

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
    a("--device", default="cuda")
    a("--memory-fraction", type=float, default=None)
    a("--timeout", type=float, default=1800.0, help="seconds per configuration")
    a("--out", default=None, help="JSON output (parent)")
    a("--single", action="store_true", help=argparse.SUPPRESS)
    a("--n", type=int, default=None, help=argparse.SUPPRESS)
    a("--patches", type=int, default=None, help=argparse.SUPPRESS)
    return p


def _record(args, mlp, n, patches):
    return {"mlp": mlp, "n": n, "patches": patches, "patch_size": args.patch_size,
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
            "pair_fold_chunk": args.pair_fold_chunk}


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
        cfg = ModelConfig(**kw)
        compat.seed_all(0)
        model = build_model(cfg, ckpt_encoder=args.ckpt_encoder, ckpt_decoder=args.ckpt_decoder,
                            fullres_chunk=args.fullres_chunk).to(device)
        runtime, frozen = (None, None) if args.cascade == "none" else _cascade_runtime(args, model, device)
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
            loss_cfg = LossConfig(ncc_window=args.ncc_window, lambda_smooth_coarse=args.lambda_smooth_coarse)
            trainer = Trainer(model, loss_cfg, sampler, device, lr=1e-4, warmup=0,
                              steps=max(1, args.steps), amp=args.amp, flip_prob=0.5, cascade=runtime)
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
           "--pair-fold-patch-size", str(args.pair_fold_patch_size), "--pair-fold-chunk", str(args.pair_fold_chunk)]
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
    appended. Older records read as plain (and as weight 0)."""
    cascade = r.get("cascade") or "none"
    pf = "+pf%s" % r.get("pair_fold_pairs") if (r.get("lambda_pair_fold") or 0) > 0 else ""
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
    errs = _cascade_errors(args) + _pair_fold_errors(args)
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
