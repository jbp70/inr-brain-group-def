#!/bin/bash
#SBATCH --job-name=inr-probe
#SBATCH -A qtim
#SBATCH -p rtx8000
#SBATCH -N 1
#SBATCH --ntasks-per-node=1
#SBATCH --gpus=1
#SBATCH --cpus-per-task=3
#SBATCH --mem=64G
#SBATCH --time=03:00:00
#SBATCH --output=/autofs/space/crater_001/users/jn85/BrainRegProjects/GroupwiseReg/inr_runs/logs/%x-%j.out
#SBATCH --error=/autofs/space/crater_001/users/jn85/BrainRegProjects/GroupwiseReg/inr_runs/logs/%x-%j.err
#
# Peak GPU memory and step time vs group size N, patches P and MLP type on the real 160x224x192
# grid (scripts/probe_memory.py: one subprocess per configuration, random data generated on the
# GPU, no data read), in pt_nv.sif. DO NOT submit without Jay's approval.
#
# One sweep per entry of $VARIANTS -> $PROJ/inr_runs/results/probe_<job>/probe_<variant>.json:
#   ckpt       --ckpt-encoder (the v0 training default)
#   ckpt_amp   --ckpt-encoder --amp
#   plain      no checkpointing, fp32
#   svf2_res   --ckpt-encoder --amp, svf_coarse at factor 2 (2 mm velocity), 7 steps, with the INR
#              residual, --lambda-smooth-coarse 4 (design 6.1 step 3)
#   svf2_nores the same without the residual (--svf-residual 0)
#   svf4_res   svf_coarse at factor 4 (4 mm velocity) with the residual (fallback if 2 mm is too big)
# (EXTRA_ARGS applies to every variant, so the svf settings live here.)
#
# Submit (from the repo clone):
#   sbatch slurm/probe_memory.sh
#   N_LIST=16,24,32,40 VARIANTS=ckpt sbatch slurm/probe_memory.sh
#   VARIANTS="svf2_res svf2_nores svf4_res" N_LIST=24,32,40 P_LIST=48 MLPS=fourier sbatch --time=01:00:00 slurm/probe_memory.sh
#
# Environment overrides: REPO, SIF, N_LIST (default 4,8,16,24,32), P_LIST (default 16,32,48,64),
# PATCH_SIZE (11), MLPS (fourier,siren), VARIANTS (default "ckpt ckpt_amp"), STEPS (6),
# EXTRA_ARGS (more probe flags).
set -uo pipefail
PROJ=/autofs/space/crater_001/users/jn85/BrainRegProjects/GroupwiseReg
REPO=${REPO:-$PROJ/inr-brain-group-def}
SIF=${SIF:-/autofs/space/crater_001/users/jn85/Singularity_Files/pt_nv.sif}
N_LIST=${N_LIST:-4,8,16,24,32}
P_LIST=${P_LIST:-16,32,48,64}
PATCH_SIZE=${PATCH_SIZE:-11}
MLPS=${MLPS:-fourier,siren}
VARIANTS=${VARIANTS:-"ckpt ckpt_amp"}
STEPS=${STEPS:-6}
EXTRA_ARGS=${EXTRA_ARGS:-}
JOB=${SLURM_JOB_ID:-manual}
OUT=$PROJ/inr_runs/results/probe_$JOB
export PYTHONDONTWRITEBYTECODE=1
export TMPDIR=/scratch/$JOB
mkdir -p "$TMPDIR" "$OUT"
echo "host $(hostname)  job $JOB  repo $(git -C "$REPO" log --oneline -1)"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
run() {
    singularity exec --nv -B /autofs -B /scratch "$SIF" bash -c 'cd "$1" && shift && python "$@"' \
        inr "$REPO" "$@" </dev/null
}
variant_flags() {
    case "$1" in
        ckpt) echo "--ckpt-encoder" ;;
        ckpt_amp) echo "--ckpt-encoder --amp" ;;
        plain) echo "" ;;
        svf2_res) echo "--ckpt-encoder --amp --deformation svf_coarse --svf-factor 2 --svf-steps 7 --svf-residual 1 --lambda-smooth-coarse 4" ;;
        svf2_nores) echo "--ckpt-encoder --amp --deformation svf_coarse --svf-factor 2 --svf-steps 7 --svf-residual 0 --lambda-smooth-coarse 4" ;;
        svf4_res) echo "--ckpt-encoder --amp --deformation svf_coarse --svf-factor 4 --svf-steps 7 --svf-residual 1 --lambda-smooth-coarse 4" ;;
        *) return 1 ;;
    esac
}

echo "== environment"
run -c 'import sys, torch
print("python", sys.version.split()[0], "| torch", torch.__version__, "| CUDA", torch.version.cuda)
print("GPU", torch.cuda.get_device_name(0) if torch.cuda.is_available() else "none")'
run -m py_compile "$REPO"/inrgroup/*.py "$REPO"/scripts/probe_memory.py && echo "py_compile OK" \
    || { echo "py_compile FAILED"; exit 3; }

rc=0
for v in $VARIANTS; do
    flags=$(variant_flags "$v") || { echo "unknown variant $v"; rc=2; continue; }
    echo "== probe $v ($flags): N $N_LIST, P $P_LIST, k $PATCH_SIZE, mlp $MLPS"
    # shellcheck disable=SC2086
    run scripts/probe_memory.py --n-list "$N_LIST" --patches-list "$P_LIST" --patch-size "$PATCH_SIZE" \
        --mlp "$MLPS" --steps "$STEPS" --grid 160,224,192 --device cuda --out "$OUT/probe_$v.json" $flags $EXTRA_ARGS
    r=$?
    echo "probe $v exit status $r"
    [ "$r" -eq 0 ] || rc=$r
done
echo "results in $OUT"
echo "exit status $rc"
exit $rc
