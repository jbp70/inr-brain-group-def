#!/bin/bash
#SBATCH --job-name=inr-diag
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
# Fold diagnostic (scripts/diagnose_folds.py, design 5.2): dense folds of V8 / T8 / T32 (/ V32)
# groups, where they sit (labels, distance to the mask edge, clusters) and the patch estimator,
# for each checkpoint of $CKPTS, in pt_nv.sif. DO NOT submit without Jay's approval.
#
# One JSON per checkpoint: $PROJ/inr_runs/results/diagnose_folds/$NAME/<run>_<ckpt>.json
# (checkpoints at <run>/ckpt/<ckpt>.pt; <ckpt> = the file name without .pt).
#
# Submit (from the repo clone):
#   sbatch slurm/diagnose_folds.sh                        (the four step-5000 sweep checkpoints)
#   CKPTS="v0_fourier_n32/ckpt/best.pt" NAME=v0_best sbatch slurm/diagnose_folds.sh
#
# Environment overrides: CKPTS (space-separated checkpoint paths relative to
# $PROJ/inr_runs/results, or absolute), NAME (output folder, default sweep_step5000), REPO, SIF,
# DATA (default $PROJ/data/npy_v3), EXTRA_ARGS (more diagnose_folds.py flags, e.g.
# "--train-group-size 32 --estimator-draws 64 --point-chunk 65536").
set -uo pipefail
PROJ=/autofs/space/crater_001/users/jn85/BrainRegProjects/GroupwiseReg
REPO=${REPO:-$PROJ/inr-brain-group-def}
SIF=${SIF:-/autofs/space/crater_001/users/jn85/Singularity_Files/pt_nv.sif}
DATA=${DATA:-$PROJ/data/npy_v3}
CKPTS=${CKPTS:-"sw1_f1000/ckpt/last.pt sw1_s4/ckpt/last.pt sw1_s16/ckpt/last.pt sw2_s4_f1000/ckpt/last.pt"}
NAME=${NAME:-sweep_step5000}
EXTRA_ARGS=${EXTRA_ARGS:-}
RESULTS=$PROJ/inr_runs/results
OUT=$RESULTS/diagnose_folds/$NAME
JOB=${SLURM_JOB_ID:-manual}
export PYTHONDONTWRITEBYTECODE=1
export TMPDIR=/scratch/$JOB
[ -f "$DATA/export_manifest.csv" ] || { echo "missing $DATA/export_manifest.csv"; exit 2; }
mkdir -p "$TMPDIR" "$OUT"
echo "host $(hostname)  job $JOB  repo $(git -C "$REPO" log --oneline -1)"
echo "checkpoints: $CKPTS  -> $OUT  extra '$EXTRA_ARGS'"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
run() {
    singularity exec --nv -B /autofs -B /scratch "$SIF" bash -c 'cd "$1" && shift && python "$@"' \
        inr "$REPO" "$@" </dev/null
}
run -m py_compile "$REPO"/inrgroup/*.py "$REPO"/scripts/diagnose_folds.py && echo "py_compile OK" \
    || { echo "py_compile FAILED"; exit 3; }

rc=0
for ck in $CKPTS; do
    case "$ck" in
        /*) path=$ck ;;
        *) path=$RESULTS/$ck ;;
    esac
    run_name=$(basename "$(dirname "$(dirname "$path")")")     # <run>/ckpt/<ckpt>.pt
    base=$(basename "$ck" .pt)
    out="$OUT/${run_name}_${base}.json"
    echo "== $path -> $out"
    # shellcheck disable=SC2086
    run scripts/diagnose_folds.py --checkpoint "$path" --export-root "$DATA" --device cuda --out "$out" $EXTRA_ARGS
    r=$?
    echo "diagnose $ck exit status $r"
    [ "$r" -eq 0 ] || rc=$r
done
echo "results in $OUT"
echo "exit status $rc"
exit $rc
