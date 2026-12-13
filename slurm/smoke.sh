#!/bin/bash
#SBATCH --job-name=inr-smoke
#SBATCH -A qtim
#SBATCH -p rtx8000
#SBATCH -N 1
#SBATCH --ntasks-per-node=1
#SBATCH --gpus=1
#SBATCH --cpus-per-task=3
#SBATCH --mem=64G
#SBATCH --time=01:00:00
#SBATCH --output=/autofs/space/crater_001/users/jn85/BrainRegProjects/GroupwiseReg/inr_runs/logs/%x-%j.out
#SBATCH --error=/autofs/space/crater_001/users/jn85/BrainRegProjects/GroupwiseReg/inr_runs/logs/%x-%j.err
#
# Cluster smoke test of inr-brain-group-def in pt_nv.sif (PyTorch). DO NOT submit without Jay's approval.
#
# 1. environment printout (python, torch, CUDA, numpy, scipy, nibabel, GPU)
# 2. py_compile of inrgroup/ and scripts/; pytest -m "not slow" only if pytest imports in the container
# 3. training on the real npy_v3 export: $STEPS1 steps (validation and checkpoint every 100), then the
#    identical command to $STEPS2 steps (resumes from ckpt/last.pt)
# 4. predict on the first 4 Mindboggle subjects (subject list written into the run dir), the sibling
#    evaluator's check-convention (non-blocking: a barely trained model may be ambiguous) and a
#    template-only evaluation (--pairs none)
# Outputs: $PROJ/inr_runs/results/smoke_<job>.
#
# One-time setup (login node): mkdir -p $PROJ/inr_runs/{logs,results,scratch/agent}
#
# Submit (from the repo clone):
#   sbatch slurm/smoke.sh
#   N=8 PATCHES=32 sbatch slurm/smoke.sh
#
# Environment overrides: REPO, SIF, DATA (default $PROJ/data/npy_v3), PROCESSED (default
# $PROJ/data/processed/mindboggle), BGR_REPO (default $PROJ/brain-group-rad), N (group size, 4),
# PATCHES (16), PATCH_SIZE (11), MLP (fourier), STEPS1 (200), STEPS2 (300), SKIP_PYTEST (1 = skip),
# EXTRA_ARGS (more inrgroup.train flags, e.g. --amp).
set -uo pipefail
PROJ=/autofs/space/crater_001/users/jn85/BrainRegProjects/GroupwiseReg
REPO=${REPO:-$PROJ/inr-brain-group-def}
SIF=${SIF:-/autofs/space/crater_001/users/jn85/Singularity_Files/pt_nv.sif}
DATA=${DATA:-$PROJ/data/npy_v3}
PROCESSED=${PROCESSED:-$PROJ/data/processed/mindboggle}
BGR_REPO=${BGR_REPO:-$PROJ/brain-group-rad}
N=${N:-4}
PATCHES=${PATCHES:-16}
PATCH_SIZE=${PATCH_SIZE:-11}
MLP=${MLP:-fourier}
STEPS1=${STEPS1:-200}
STEPS2=${STEPS2:-300}
SKIP_PYTEST=${SKIP_PYTEST:-0}
EXTRA_ARGS=${EXTRA_ARGS:-}
JOB=${SLURM_JOB_ID:-manual}
RUN=$PROJ/inr_runs/results/smoke_$JOB
export PYTHONDONTWRITEBYTECODE=1 BGR_REPO
export TMPDIR=/scratch/$JOB
[ -f "$DATA/export_manifest.csv" ] || { echo "missing $DATA/export_manifest.csv"; exit 2; }
[ -f "$BGR_REPO/evaluation/evaluate.py" ] || { echo "missing $BGR_REPO/evaluation/evaluate.py"; exit 2; }
mkdir -p "$TMPDIR" "$RUN"
echo "host $(hostname)  job $JOB  repo $(git -C "$REPO" log --oneline -1)  evaluator $(git -C "$BGR_REPO" log --oneline -1)"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
run() {
    singularity exec --nv -B /autofs -B /scratch "$SIF" bash -c 'cd "$1" && shift && python "$@"' \
        inr "$REPO" "$@" </dev/null
}
run_eval() {
    singularity exec -B /autofs -B /scratch "$SIF" bash -c 'cd "$1" && shift && python -m evaluation "$@"' \
        ev "$BGR_REPO" "$@" </dev/null
}

echo "== environment"
run -c 'import sys, torch, numpy, scipy, nibabel
print("python", sys.version.split()[0], "| torch", torch.__version__, "| CUDA", torch.version.cuda,
      "| cuDNN", torch.backends.cudnn.version(), "| numpy", numpy.__version__, "| scipy", scipy.__version__,
      "| nibabel", nibabel.__version__)
if torch.cuda.is_available():
    p = torch.cuda.get_device_properties(0)
    print("GPU", p.name, "%.0f MiB" % (p.total_memory / 2.0 ** 20))
else:
    print("no CUDA device visible")'
PYF=("$REPO"/inrgroup/*.py "$REPO"/scripts/*.py)
run -m py_compile "${PYF[@]}" && echo "py_compile OK (${#PYF[@]} files)" || { echo "py_compile FAILED"; exit 3; }

if [ "$SKIP_PYTEST" != "1" ]; then
    if run -c 'import pytest' 2>/dev/null; then
        echo "== pytest -m 'not slow'"
        run -m pytest tests -q -m "not slow" -p no:cacheprovider || { echo "pytest FAILED"; exit 3; }
    else
        echo "== pytest not importable in the container: skipped"
    fi
fi

echo "== training: $RUN"
TRAIN_ARGS=(-m inrgroup.train --export-root "$DATA" --run-dir "$RUN" --group-size "$N" --patches "$PATCHES"
            --patch-size "$PATCH_SIZE" --mlp "$MLP" --ckpt-encoder --workers 2 --log-every 10
            --val-every 100 --ckpt-every 100 --device cuda)
# shellcheck disable=SC2206
TRAIN_ARGS+=($EXTRA_ARGS)
run "${TRAIN_ARGS[@]}" --steps "$STEPS1"
rc1=$?
echo "training part 1 ($STEPS1 steps) exit status $rc1"
[ "$rc1" -eq 0 ] || exit "$rc1"
run "${TRAIN_ARGS[@]}" --steps "$STEPS2"
rc2=$?
echo "training part 2 (resume to $STEPS2) exit status $rc2"
[ "$rc2" -eq 0 ] || exit "$rc2"
run -c 'import json, sys
recs = [json.loads(l) for l in open(sys.argv[1]) if l.strip()]
for r in recs:
    if r.get("type") == "train" and r["step"] % 50 == 0:
        print("step %5d  total %.4f  dice_pair %.4f  step %.2f s  data %.2f s  peak alloc %.0f MiB  reserved %.0f MiB  nonfinite %d"
              % (r["step"], r["total"], r["dice_pair"], r["step_s"], r["data_wait_s"], r["gpu_peak_allocated_mib"],
                 r["gpu_peak_reserved_mib"], r["nonfinite"]))
    elif r.get("type") == "val":
        print(json.dumps(r, sort_keys=True))' "$RUN/metrics.jsonl"

echo "== predict on 4 Mindboggle subjects"
SUBJ="$RUN/subjects4.txt"
for d in "$PROCESSED"/*/; do
    [ -f "$d/image.nii.gz" ] && basename "$d"
done | head -4 > "$SUBJ"
cat "$SUBJ"
OUT="$RUN/predict4"
run -m inrgroup.predict --checkpoint "$RUN/ckpt/last.pt" --processed-dir "$PROCESSED" --subjects-file "$SUBJ" \
    --out "$OUT" --device cuda --overwrite || { echo "predict FAILED"; exit 4; }
FWD="$OUT/{subject_dir}_fwd.nii.gz"
INV="$OUT/{subject_dir}_inv.nii.gz"
MOVED="$OUT/{subject_dir}_moved.nii.gz"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
echo "== evaluator check-convention (non-blocking)"
run_eval check-convention --processed-dir "$PROCESSED" --subjects-file "$SUBJ" --fwd "$FWD" --inv "$INV" \
    --moved "$MOVED" --n-subjects 2 --out "$OUT/convention.json" \
    || echo "WARNING: check-convention rc $? (expected for a barely trained model: near-identity fields)"
echo "== evaluator template-only run"
run_eval run --processed-dir "$PROCESSED" --subjects-file "$SUBJ" --method "smoke_$JOB" --fwd "$FWD" --inv "$INV" \
    --atlas "$OUT/atlas.nii.gz" --atlas-seg "$OUT/atlas_seg.nii.gz" --components xyz --signs +++ --units mm \
    --pairs none --workers 3 --out "$RUN/eval4"
rc=$?
echo "exit status $rc"
exit $rc
