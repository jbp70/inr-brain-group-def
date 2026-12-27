#!/bin/bash
#SBATCH --job-name=inr-scale-mm
#SBATCH -A qtim
#SBATCH -p rtx8000
#SBATCH -N 1
#SBATCH --ntasks-per-node=1
#SBATCH --gpus=1
#SBATCH --cpus-per-task=3
#SBATCH --mem=128G
#SBATCH --time=03:00:00
#SBATCH --output=/autofs/space/crater_001/users/jn85/BrainRegProjects/GroupwiseReg/inr_runs/logs/%x-%j.out
#SBATCH --error=/autofs/space/crater_001/users/jn85/BrainRegProjects/GroupwiseReg/inr_runs/logs/%x-%j.err
#
# Scaling baseline: MultiMorph inference time and memory against group size N
# (scripts/multimorph_scaling_bench.py, one process per N, pt_nv.sif), on nested groups of the first N subjects
# of SUBJECTS_FILE (default: the processed Mindboggle folders, sorted). MultiMorph keeps the whole group's
# activations in memory (its CVPR 2025 paper names this limit; brain-group-rad measured an out-of-memory error at
# N 101 on a 48 GB GPU and ~239 GiB host memory at N 101 on CPU), so the loop stops at the first N that runs out of
# memory. Records $OUT/multimorph_N<n>.json, table $OUT/summary.md. DO NOT submit without Jay's approval.
#
# Environment overrides: REPO (frozen copy of this repo), SIF, MM (MultiMorph clone, read-only), MODEL, PROCESSED,
# SUBJECTS_FILE, SIZES (default "4 8 12 16 20 24 32 48 64 101"), DEVICE (cuda | cpu), REPS (2), THREADS, OUT.
set -uo pipefail
PROJ=/autofs/space/crater_001/users/jn85/BrainRegProjects/GroupwiseReg
REPO=${REPO:-$PROJ/inr-brain-group-def}
SIF=${SIF:-/autofs/space/crater_001/users/jn85/Singularity_Files/pt_nv.sif}
MM=${MM:-$PROJ/baselines/multimorph}
MODEL=${MODEL:-$MM/trained_models/model_cvpr.pt}
PROCESSED=${PROCESSED:-$PROJ/data/processed/mindboggle}
SIZES=${SIZES:-"4 8 12 16 20 24 32 48 64 101"}
DEVICE=${DEVICE:-cuda}
REPS=${REPS:-2}
THREADS=${THREADS:-${SLURM_CPUS_PER_TASK:-0}}
JOB=${SLURM_JOB_ID:-manual}
OUT=${OUT:-$PROJ/inr_runs/results/scaling_bench/multimorph_$JOB}
export PYTHONDONTWRITEBYTECODE=1
export TMPDIR=/scratch/$JOB
mkdir -p "$TMPDIR" "$OUT"
SUBJECTS_FILE=${SUBJECTS_FILE:-$OUT/subjects.txt}
if [ ! -f "$SUBJECTS_FILE" ]; then
    (cd "$PROCESSED" && ls -d *_T1w | sort) > "$SUBJECTS_FILE"
fi
echo "host $(hostname)  job $JOB  repo $(git -C "$REPO" log --oneline -1 2>/dev/null || echo "$REPO")"
echo "multimorph $(git -C "$MM" log --oneline -1 2>/dev/null || echo "$MM")  model $MODEL  device $DEVICE  sizes $SIZES"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader 2>/dev/null
run() {
    singularity exec --nv -B /autofs -B /scratch "$SIF" bash -c 'cd "$1" && shift && python -u "$@"' \
        inr "$REPO" "$@" </dev/null
}
fails=0
for n in $SIZES; do
    rec=$OUT/multimorph_N$n.json
    echo "################ multimorph N $n  $(date)"
    run scripts/multimorph_scaling_bench.py run --multimorph-dir "$MM" --model "$MODEL" --processed-dir "$PROCESSED" \
        --subjects-file "$SUBJECTS_FILE" --n "$n" --device "$DEVICE" --reps "$REPS" --threads "$THREADS" --out "$rec"
    rc=$?
    status=$(grep -o '"status": "[a-z]*"' "$rec" 2>/dev/null | head -1)
    echo "################ multimorph N $n finished rc $rc $status  $(date)"
    if [ "$rc" != 0 ]; then fails=$((fails + 1)); break; fi
    case $status in *ok*) ;; *) echo "stop: N $n did not run ($status)"; break ;; esac
done
run scripts/multimorph_scaling_bench.py summarize --dir "$OUT" | tee "$OUT/summary.md"
echo "multimorph scaling benchmark finished ($fails error(s)) -> $OUT"
exit 0
