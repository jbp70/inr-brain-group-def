#!/bin/bash
#SBATCH --job-name=inr-eval
#SBATCH -A qtim
#SBATCH -p basic
#SBATCH -N 1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH --time=12:00:00
#SBATCH --output=/autofs/space/crater_001/users/jn85/BrainRegProjects/GroupwiseReg/inr_runs/logs/%x-%j.out
#SBATCH --error=/autofs/space/crater_001/users/jn85/BrainRegProjects/GroupwiseReg/inr_runs/logs/%x-%j.err
#
# CPU evaluation of one exported method on the processed Mindboggle grid with the sibling evaluator
# (python -m evaluation run from $BGR_REPO, inside tf10_nv.sif, the container of every sibling
# baseline evaluation, so the numbers are comparable). The sibling clone is only read
# (PYTHONDONTWRITEBYTECODE=1). DO NOT submit without Jay's approval.
#
# Cost (sibling measurement, 160x224x192): ~4 s per pair on one core -> 101 subjects = 10100 pairs,
# ~1.5-2 h on 8 workers. Memory ~11 GB subject arrays + ~8.4 GB preloaded fields + ~1-2 GB per worker.
#
# Submit (from the repo clone):
#   METHOD=v0_fourier_n16_best sbatch slurm/eval_mindboggle.sh
#   METHOD=identity IDENTITY=1 sbatch slurm/eval_mindboggle.sh
#
# Environment overrides: METHOD (required; name in summary.json and the output folder), FIELDS
# (predict output folder, default $PROJ/inr_runs/results/predict_mindboggle/$METHOD), FWD, INV,
# ATLAS, ATLAS_SEG (default: the files in $FIELDS), CONV (default "--components xyz --signs +++
# --units mm"), IDENTITY=1 (no-registration reference), SUBJECTS_FILE, PAIRS (all | none | number of
# seeded random pairs, default all), WORKERS (default $SLURM_CPUS_PER_TASK or 8), EXTRA (e.g. --hd95),
# OUT (default $PROJ/inr_runs/results/eval_mindboggle/$METHOD), PROCESSED, BGR_REPO, SIF_EVAL.
set -uo pipefail
PROJ=/autofs/space/crater_001/users/jn85/BrainRegProjects/GroupwiseReg
BGR_REPO=${BGR_REPO:-$PROJ/brain-group-rad}
SIF_EVAL=${SIF_EVAL:-/autofs/space/crater_001/users/jn85/Singularity_Files/tf10_nv.sif}
PROCESSED=${PROCESSED:-$PROJ/data/processed/mindboggle}
METHOD=${METHOD:?set METHOD}
FIELDS=${FIELDS:-$PROJ/inr_runs/results/predict_mindboggle/$METHOD}
SD='{subject_dir}'
FWD=${FWD:-$FIELDS/${SD}_fwd.nii.gz}
INV=${INV:-$FIELDS/${SD}_inv.nii.gz}
ATLAS=${ATLAS:-$FIELDS/atlas.nii.gz}
ATLAS_SEG=${ATLAS_SEG:-$FIELDS/atlas_seg.nii.gz}
CONV=${CONV:-"--components xyz --signs +++ --units mm"}
OUT=${OUT:-$PROJ/inr_runs/results/eval_mindboggle/$METHOD}
PAIRS=${PAIRS:-all}
WORKERS=${WORKERS:-${SLURM_CPUS_PER_TASK:-8}}
JOB=${SLURM_JOB_ID:-manual}
export PYTHONDONTWRITEBYTECODE=1
export TMPDIR=/scratch/$JOB
[ -f "$BGR_REPO/evaluation/evaluate.py" ] || { echo "missing $BGR_REPO/evaluation/evaluate.py"; exit 2; }
ARGS=(run --processed-dir "$PROCESSED" --method "$METHOD" --out "$OUT" --pairs "$PAIRS" --workers "$WORKERS")
if [ "${IDENTITY:-0}" = "1" ]; then
    ARGS+=(--identity)
else
    ARGS+=(--fwd "$FWD" --inv "$INV" --atlas "$ATLAS" --atlas-seg "$ATLAS_SEG")
    # shellcheck disable=SC2206
    ARGS+=($CONV)
fi
[ -n "${SUBJECTS_FILE:-}" ] && ARGS+=(--subjects-file "$SUBJECTS_FILE")
# shellcheck disable=SC2206
ARGS+=(${EXTRA:-})
mkdir -p "$TMPDIR" "$OUT"
echo "host $(hostname)  job $JOB  evaluator $(git -C "$BGR_REPO" log --oneline -1)"
echo "python -m evaluation ${ARGS[*]}"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
singularity exec -B /autofs -B /scratch "$SIF_EVAL" bash -c 'cd "$1" && shift && python -m evaluation "$@"' \
    ev "$BGR_REPO" "${ARGS[@]}" </dev/null
rc=$?
echo "exit status $rc"
exit $rc
