#!/bin/bash
#SBATCH --job-name=inr-train
#SBATCH -A qtim
#SBATCH -p rtx8000
#SBATCH -N 1
#SBATCH --ntasks-per-node=1
#SBATCH --gpus=1
#SBATCH --cpus-per-task=3
#SBATCH --mem=64G
#SBATCH --time=48:00:00
#SBATCH --output=/autofs/space/crater_001/users/jn85/BrainRegProjects/GroupwiseReg/inr_runs/logs/%x-%j.out
#SBATCH --error=/autofs/space/crater_001/users/jn85/BrainRegProjects/GroupwiseReg/inr_runs/logs/%x-%j.err
#
# Training run (python -m inrgroup.train) on the npy_v3 export in pt_nv.sif.
# DO NOT submit without Jay's approval.
#
# Run directory $PROJ/inr_runs/results/$RUN_NAME (config.json, metrics.jsonl, ckpt/last.pt,
# ckpt/best.pt). Resubmitting with the same RUN_NAME resumes from ckpt/last.pt; a different
# ModelConfig for an existing RUN_NAME exits 2.
#
# Submit (from the repo clone):
#   RUN_NAME=v0_fourier_n16 N=16 PATCHES=48 MLP=fourier sbatch slurm/train.sh
#   RUN_NAME=v0_siren_n16 N=16 PATCHES=48 MLP=siren sbatch slurm/train.sh
#   RUN_NAME=v0_fourier_n16 sbatch slurm/train.sh               (resume)
#
# Environment overrides: RUN_NAME (default v0_<MLP>_n<N>), N (group size, 16), PATCHES (48),
# PATCH_SIZE (11), MLP (fourier | siren), STEPS (20000), LR (1e-4), CKPT_ENCODER (1 = --ckpt-encoder,
# the v0 default), WORKERS (data loader workers, 2 of the 3 CPUs), REPO, SIF, DATA (default
# $PROJ/data/npy_v3), EXTRA_ARGS (more inrgroup.train flags, e.g. "--amp --val-every 500").
set -uo pipefail
PROJ=/autofs/space/crater_001/users/jn85/BrainRegProjects/GroupwiseReg
REPO=${REPO:-$PROJ/inr-brain-group-def}
SIF=${SIF:-/autofs/space/crater_001/users/jn85/Singularity_Files/pt_nv.sif}
DATA=${DATA:-$PROJ/data/npy_v3}
N=${N:-16}
PATCHES=${PATCHES:-48}
PATCH_SIZE=${PATCH_SIZE:-11}
MLP=${MLP:-fourier}
STEPS=${STEPS:-20000}
LR=${LR:-1e-4}
CKPT_ENCODER=${CKPT_ENCODER:-1}
WORKERS=${WORKERS:-2}
EXTRA_ARGS=${EXTRA_ARGS:-}
RUN_NAME=${RUN_NAME:-v0_${MLP}_n${N}}
RUN=$PROJ/inr_runs/results/$RUN_NAME
JOB=${SLURM_JOB_ID:-manual}
export PYTHONDONTWRITEBYTECODE=1
export TMPDIR=/scratch/$JOB
[ -f "$DATA/export_manifest.csv" ] || { echo "missing $DATA/export_manifest.csv"; exit 2; }
mkdir -p "$TMPDIR" "$RUN"
echo "host $(hostname)  job $JOB  repo $(git -C "$REPO" log --oneline -1)"
echo "run $RUN  N $N  patches $PATCHES x $PATCH_SIZE^3  mlp $MLP  steps $STEPS  lr $LR  extra '$EXTRA_ARGS'"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
run() {
    singularity exec --nv -B /autofs -B /scratch "$SIF" bash -c 'cd "$1" && shift && python "$@"' \
        inr "$REPO" "$@" </dev/null
}
run -c 'import sys, torch, numpy, scipy, nibabel
print("python", sys.version.split()[0], "| torch", torch.__version__, "| CUDA", torch.version.cuda,
      "| numpy", numpy.__version__, "| scipy", scipy.__version__, "| nibabel", nibabel.__version__)'
run -m py_compile "$REPO"/inrgroup/*.py && echo "py_compile OK" || { echo "py_compile FAILED"; exit 3; }

ARGS=(-m inrgroup.train --export-root "$DATA" --run-dir "$RUN" --group-size "$N" --patches "$PATCHES"
      --patch-size "$PATCH_SIZE" --mlp "$MLP" --steps "$STEPS" --lr "$LR" --workers "$WORKERS" --device cuda)
[ "$CKPT_ENCODER" = "1" ] && ARGS+=(--ckpt-encoder)
# shellcheck disable=SC2206
ARGS+=($EXTRA_ARGS)
echo "python ${ARGS[*]}"
run "${ARGS[@]}"
rc=$?
echo "exit status $rc"
exit $rc
