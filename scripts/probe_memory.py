"""Peak GPU memory and step time vs group size N, patches P and MLP type (design 9).

    python scripts/probe_memory.py --n-list 4,8,16,32 --patches-list 16,32,64 --patch-size 11 \
        --mlp fourier,siren [--amp] [--ckpt-encoder] [--ckpt-decoder C] [--steps 6] \
        [--grid 160,224,192] [--device cuda] [--memory-fraction F] \
        [--deformation svf_coarse --svf-factor 2 --svf-steps 7 --svf-residual 1 --lambda-smooth-coarse 4] \
        --out probe.json

The parent process launches one subprocess per configuration (``--single``), so an OOM cannot
poison later configurations; for a given (MLP, P) the N sweep stops after the first OOM. Each
child builds the real model, random images / labels of --grid on the device (no data read) and
runs --steps training steps with `inrgroup.train.Trainer.train_step`, then prints one JSON line:
status (ok | oom | error), peak_allocated_mib, peak_reserved_mib, median step_s of the steps
after 2 warm-up steps, k_points, n, patches, mlp, amp, ckpt flags and the deformation settings
(deformation, svf_factor, svf_steps, svf_residual, lambda_smooth_coarse). The parent writes all
records to --out and prints a table.
"""
import argparse
import json
import os
import subprocess
import sys
import time
import traceback

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO not in sys.path:
    sys.path.insert(0, REPO)

WARMUP_STEPS = 2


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
            "svf_residual": bool(args.svf_residual), "lambda_smooth_coarse": args.lambda_smooth_coarse}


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
        model = build_model(cfg, ckpt_encoder=args.ckpt_encoder, ckpt_decoder=args.ckpt_decoder).to(device)
        sampler = PatchSampler(model.grid, args.patches, args.patch_size, 1.0, None, 0.0, seed=0)
        loss_cfg = LossConfig(ncc_window=args.ncc_window, lambda_smooth_coarse=args.lambda_smooth_coarse)
        trainer = Trainer(model, loss_cfg, sampler, device, lr=1e-4, warmup=0,
                          steps=max(1, args.steps), amp=args.amp, flip_prob=0.5)
        gen = torch.Generator(device=device).manual_seed(0)
        shape = (args.n,) + tuple(args.grid)
        images = torch.rand((args.n, 1) + tuple(args.grid), generator=gen, device=device)
        labels = torch.randint(0, 19, shape, generator=gen, device=device, dtype=torch.int64).to(torch.uint8)
        times = []
        for step in range(args.steps):
            t0 = time.time()
            stats = trainer.train_step(images, labels, step)
            if device.type == "cuda":
                torch.cuda.synchronize(device)
            times.append(time.time() - t0)
        timed = times[WARMUP_STEPS:] if len(times) > WARMUP_STEPS else times
        timed = sorted(timed)
        rec["step_s"] = timed[len(timed) // 2] if timed else None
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
        rec.update(mem)
    print(json.dumps(rec, sort_keys=True), flush=True)
    return 0


def _run_child(args, mlp, n, patches):
    cmd = [sys.executable, os.path.abspath(__file__), "--single", "--mlp", mlp, "--n", str(n),
           "--patches", str(patches), "--patch-size", str(args.patch_size), "--steps", str(args.steps),
           "--grid", ",".join(str(v) for v in args.grid), "--device", args.device,
           "--ncc-window", str(args.ncc_window), "--deformation", args.deformation,
           "--svf-factor", str(args.svf_factor), "--svf-steps", str(args.svf_steps),
           "--svf-residual", str(int(args.svf_residual)), "--lambda-smooth-coarse", repr(float(args.lambda_smooth_coarse))]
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
    """centered_disp, or svf<factor>_res / svf<factor>_nores (older records: centered_disp)."""
    d = r.get("deformation") or "centered_disp"
    if d != "svf_coarse":
        return d
    return "svf%s_%s" % (r.get("svf_factor"), "res" if r.get("svf_residual") else "nores")


def table(records):
    head = "%-13s %-8s %4s %4s %8s %5s %6s %6s %10s %10s %8s" % (
        "deformation", "mlp", "n", "P", "K", "amp", "ckE", "ckD", "alloc_MiB", "resv_MiB", "step_s")
    rows = [head, "-" * len(head)]
    for r in records:
        rows.append("%-13s %-8s %4d %4d %8d %5s %6s %6s %10s %10s %8s  %s" % (
            _deform_label(r), r["mlp"], r["n"], r["patches"], r["k_points"], "y" if r.get("amp") else "n",
            "y" if r.get("ckpt_encoder") else "n", _fmt(r.get("ckpt_decoder"), "%d"),
            _fmt(r.get("peak_allocated_mib")), _fmt(r.get("peak_reserved_mib")), _fmt(r.get("step_s"), "%.3f"),
            r.get("status")))
    return "\n".join(rows)


def main(argv=None):
    args = build_parser().parse_args(argv)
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
