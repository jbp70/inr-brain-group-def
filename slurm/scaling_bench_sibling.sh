#!/bin/bash
#SBATCH --job-name=inr-scale-sib
#SBATCH -A qtim
#SBATCH -p rtx8000
#SBATCH -N 1
#SBATCH --ntasks-per-node=1
#SBATCH --gpus=1
#SBATCH --cpus-per-task=3
#SBATCH --mem=128G
#SBATCH --time=16:00:00
#SBATCH --output=/autofs/space/crater_001/users/jn85/BrainRegProjects/GroupwiseReg/inr_runs/logs/%x-%j.out
#SBATCH --error=/autofs/space/crater_001/users/jn85/BrainRegProjects/GroupwiseReg/inr_runs/logs/%x-%j.err
#
# Scaling benchmark of the SIBLING model (brain-group-rad r1_v3_gB, level 1, TTA none, --recenter 2) in
# tf10_nv.sif with OUR wrapper scripts/sibling_scaling_bench.py, on the same nested npy_v3 groups as
# slurm/scaling_bench.sh. The sibling clone is only read (imported from BGR_REPO; the working directory
# is our repo; bytecode writing off). Every N runs in its own process; a failed / out-of-memory N skips
# the larger N. Records: $OUT/sibling_<config>_N<n>.json (+ .rc), table $OUT/summary.md (pt_nv.sif).
# Temporary files (the sibling's disk store above ~90 GB of activations, re-centring originals that
# do not fit in RAM) go to node-local $TMPDIR=/scratch/$SLURM_JOB_ID; a configuration whose disk need
# exceeds the free space there is skipped (status skipped). DO NOT submit without Jay's approval.
#
# Environment overrides: REPO (frozen copy of our repo), BGR_REPO (sibling clone, read only), CKPT
# (default $PROJ/results/r1_v3_gB/ckpt/last), TF_SIF, PT_SIF, EXPORT, LISTS, SIZES ("101 202 404 708"),
# RECENTER (2), REPS (2), FIELD_STORE (auto | ram | disk), STORE (auto | ram | disk), CONFIG (name,
# default r1_v3_gB_rc2), OUT, EXTRA.
set -uo pipefail
PROJ=/autofs/space/crater_001/users/jn85/BrainRegProjects/GroupwiseReg
REPO=${REPO:-$PROJ/inr-brain-group-def}
BGR_REPO=${BGR_REPO:-$PROJ/brain-group-rad}
CKPT=${CKPT:-$PROJ/results/r1_v3_gB/ckpt/last}
TF_SIF=${TF_SIF:-/autofs/space/crater_001/users/jn85/Singularity_Files/tf10_nv.sif}
PT_SIF=${PT_SIF:-/autofs/space/crater_001/users/jn85/Singularity_Files/pt_nv.sif}
EXPORT=${EXPORT:-$PROJ/data/npy_v3}
LISTS=${LISTS:-$PROJ/inr_runs/results/scaling_bench/lists}
SIZES=${SIZES:-"101 202 404 708"}
RECENTER=${RECENTER:-2}
REPS=${REPS:-2}
FIELD_STORE=${FIELD_STORE:-auto}
STORE=${STORE:-auto}
CONFIG=${CONFIG:-r1_v3_gB_rc$RECENTER}
EXTRA=${EXTRA:-}
JOB=${SLURM_JOB_ID:-manual}
OUT=${OUT:-$PROJ/inr_runs/results/scaling_bench/sibling_$JOB}
export PYTHONDONTWRITEBYTECODE=1
export TMPDIR=/scratch/$JOB
mkdir -p "$TMPDIR" "$OUT" "$LISTS"
echo "host $(hostname)  job $JOB  repo $(git -C "$REPO" log --oneline -1 2>/dev/null || echo "$REPO")  sibling $(git -C "$BGR_REPO" log --oneline -1)"
echo "checkpoint $CKPT  export $EXPORT  lists $LISTS  sizes $SIZES  recenter $RECENTER  reps $REPS  out $OUT"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
free -g | head -2
df -h "$TMPDIR" | tail -1
[ -e "$CKPT" ] || [ -e "$CKPT.index" ] || { echo "missing checkpoint $CKPT"; exit 2; }
tf_run() {
    singularity exec --nv -B /autofs -B /scratch "$TF_SIF" bash -c 'cd "$1" && shift && python -u "$@"' \
        sib "$REPO" "$@" </dev/null
}
pt_run() {
    singularity exec -B /autofs -B /scratch "$PT_SIF" bash -c 'cd "$1" && shift && python -u "$@"' \
        inr "$REPO" "$@" </dev/null
}
need_lists=0
for n in $SIZES; do [ -f "$LISTS/group_N$n.txt" ] || need_lists=1; done
if [ "$need_lists" = 1 ]; then
    # shellcheck disable=SC2086
    pt_run scripts/scaling_bench.py lists --export-root "$EXPORT" --out-dir "$LISTS" --sizes $SIZES || exit 2
fi
cp "$LISTS/groups.json" "$OUT/" 2>/dev/null

fails=0
stop=0
for n in $SIZES; do
    rec=$OUT/sibling_${CONFIG}_N$n
    if [ "$stop" = 1 ]; then
        echo "skip N $n (a smaller N failed)"
        continue
    fi
    echo "################ sibling $CONFIG N $n  $(date)"
    # shellcheck disable=SC2086
    tf_run scripts/sibling_scaling_bench.py --sibling-repo "$BGR_REPO" --checkpoint "$CKPT" \
        --export-root "$EXPORT" --subjects-file "$LISTS/group_N$n.txt" --config "$CONFIG" --recenter "$RECENTER" \
        --reps "$REPS" --field-store "$FIELD_STORE" --store "$STORE" --tmp-dir "$TMPDIR" $EXTRA --out "$rec.json"
    rc=$?
    echo "$rc" > "$rec.rc"
    echo "################ sibling N $n finished rc $rc  $(date)"
    df -h "$TMPDIR" | tail -1
    if [ "$rc" != 0 ]; then
        fails=$((fails + 1))
        stop=1
    fi
    rm -rf "${TMPDIR:?}"/sib_bench_* "${TMPDIR:?}"/recenter_* "${TMPDIR:?}"/bgr_stream_* 2>/dev/null  # left by a killed run
done
pt_run scripts/scaling_bench.py summarize --dir "$OUT"
echo "scaling benchmark (sibling) finished: $fails N failed, ran out of memory or were skipped -> $OUT"
exit 0
