#!/bin/bash
#SBATCH --job-name=inr-valparc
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
# LUMIR-val parcel Dice in template space (scripts/val_parcel_dice.py, test T2): pair and
# leave-one-out template Dice of the validation groups on the SynthSeg parcels (labels_synthfine,
# label_luts.json of the export), overall / cortical (raw ids 1000-2999) / non-cortical / per label,
# for each checkpoint of $CKPTS, in pt_nv.sif. DO NOT submit without Jay's approval.
#
# One JSON per checkpoint: $PROJ/inr_runs/results/val_parcel_dice/$NAME/<run>_<ckpt>.json
# (checkpoints at <run>/ckpt/<ckpt>.pt; <ckpt> = the file name without .pt).
#
# Submit (from the repo clone):
#   sbatch slurm/val_parcel_dice.sh                       (the four best.pt of v0, s8_f1000, x2, x3b)
#   CKPTS="x2_svf2_nores/ckpt/last.pt" NAME=x2_last sbatch slurm/val_parcel_dice.sh
#
# Environment overrides: CKPTS (space-separated checkpoint paths relative to
# $PROJ/inr_runs/results, or absolute), NAME (output folder, default val_parcel_best), REPO, SIF,
# DATA (default $PROJ/data/npy_v3; must hold export_manifest.csv and label_luts.json), EXTRA_ARGS
# (more val_parcel_dice.py flags, e.g. "--val-n 8 --val-groups 2 --point-chunk 65536").
set -uo pipefail
PROJ=/autofs/space/crater_001/users/jn85/BrainRegProjects/GroupwiseReg
REPO=${REPO:-$PROJ/inr-brain-group-def}
SIF=${SIF:-/autofs/space/crater_001/users/jn85/Singularity_Files/pt_nv.sif}
DATA=${DATA:-$PROJ/data/npy_v3}
CKPTS=${CKPTS:-"v0_fourier_n32/ckpt/best.pt sw2_s8_f1000/ckpt/best.pt x2_svf2_nores/ckpt/best.pt x3b_svf2_res_s8/ckpt/best.pt"}
NAME=${NAME:-val_parcel_best}
EXTRA_ARGS=${EXTRA_ARGS:-}
RESULTS=$PROJ/inr_runs/results
OUT=$RESULTS/val_parcel_dice/$NAME
JOB=${SLURM_JOB_ID:-manual}
export PYTHONDONTWRITEBYTECODE=1
export TMPDIR=/scratch/$JOB
[ -f "$DATA/export_manifest.csv" ] || { echo "missing $DATA/export_manifest.csv"; exit 2; }
[ -f "$DATA/label_luts.json" ] || { echo "missing $DATA/label_luts.json"; exit 2; }
mkdir -p "$TMPDIR" "$OUT"
echo "host $(hostname)  job $JOB  repo $(git -C "$REPO" log --oneline -1)"
echo "checkpoints: $CKPTS  -> $OUT  extra '$EXTRA_ARGS'"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
run() {
    singularity exec --nv -B /autofs -B /scratch "$SIF" bash -c 'cd "$1" && shift && python "$@"' \
        inr "$REPO" "$@" </dev/null
}
run -m py_compile "$REPO"/inrgroup/*.py "$REPO"/scripts/val_parcel_dice.py && echo "py_compile OK" \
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
    run scripts/val_parcel_dice.py --checkpoint "$path" --export-root "$DATA" --device cuda --out "$out" $EXTRA_ARGS
    r=$?
    echo "val_parcel_dice $ck exit status $r"
    [ "$r" -eq 0 ] || rc=$r
done
echo "results in $OUT"
echo "exit status $rc"
exit $rc
