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
# Cascade variants (cascade design 7.1; all --ckpt-encoder --amp --deformation svf_coarse
# --svf-steps 7 --lambda-smooth-coarse 4; the frozen stage 1 is a random x2-architecture model):
#   v1_f2_nores       --cascade frozen --svf-factor 2 --svf-residual 0
#   v1s1res_f2_nores  --cascade frozen --stage1-residual 1 --svf-factor 2 --svf-residual 0
#                     (stage 1 = x3b architecture, with the INR residual)
#   v1_f2_res         --cascade frozen --svf-factor 2 --svf-residual 1
#   v1_f1_nores       --cascade frozen --svf-factor 1 --svf-residual 0 --fullres-chunk 4
#   v1_f1_res         --cascade frozen --svf-factor 1 --svf-residual 1 --fullres-chunk 4
#   v2_full           --cascade recursive --passes 2 --recursive-grad full --svf-factor 2 --svf-residual 0
#   v2_detach         --cascade recursive --passes 2 --recursive-grad detach --svf-factor 2 --svf-residual 0
# Pair-map fold term variants (pair-fold design 7; base variant's flags + --lambda-pair-fold 1
# --pair-fold-pairs M, 16 patches of 9^3 per pair, chunk 4):
#   svf2_nores_pf16   svf2_nores + 16 pairs
#   svf2_nores_pf32   svf2_nores + 32 pairs
#   v2_full_pf8       v2_full + 8 pairs
#   v2_full_pf16      v2_full + 16 pairs
#   v2_full_pf32      v2_full + 32 pairs
#   v2_detach_pf16    v2_detach + 16 pairs
# Implicit group stage variants (implicit-group-stage design 7.2; base variant's flags +
# --implicit-stage 1 --stage-context C --stage-train M; mode stage freezes the random coarse model):
#   stg_x2_aligned      svf2_nores + aligned context, mode stage
#   stg_x2_same_voxel   svf2_nores + same_voxel context (GroupBlock-style), mode stage
#   stg_x2_none         svf2_nores + no group context, mode stage
#   stg_x2_aligned_m4   stg_x2_aligned + --stage-margin 4
#   stg_x2_aligned_all  svf2_nores + aligned context, mode all (joint)
#   stg_v2_aligned      v2_full + aligned context, mode stage
#   stg_v2_aligned_all  v2_full + aligned context, mode all (joint)
# Inverse stage fold term variants (stage-inverse-fold design 3.6; base variant's flags +
# --lambda-stage-inv-fold 1: exp(-w) is also integrated on the training lattices; the cost does not
# depend on the weight):
#   stg_x2_aligned_inv  stg_x2_aligned + --lambda-stage-inv-fold 1
#   stg_v2_aligned_inv  stg_v2_aligned + --lambda-stage-inv-fold 1
# Composed stage fold term variants (stage-composed-fold design 6; base variant's flags +
# --lambda-stage-composed-fold 1 --stage-composed-fold-pairs M: det J of the composed pair maps (or the
# final inverse) at 5^3 target-space lattices per training patch, guard 3, chunk 4):
#   stg_x2_aligned_cf16   stg_x2_aligned + 16 pairs, pair map
#   stg_v2_aligned_cf16   stg_v2_aligned + 16 pairs, pair map
#   stg_v2_aligned_cf32   stg_v2_aligned + 32 pairs, pair map
#   stg_v2_aligned_cfi16  stg_v2_aligned_cf16 + --stage-composed-fold-map inverse (final inverse map)
# Pass-2 feature variant (stage-pass2-features design 6; base variant's flags + --stage-features pass2: the stage
# reads the feature heads of pass 2 of the recursive cascade instead of pass 1):
#   stg_v2_aligned_p2     stg_v2_aligned + --stage-features pass2
# (EXTRA_ARGS applies to every variant, so the svf settings live here.)
#
# Submit (from the repo clone):
#   sbatch slurm/probe_memory.sh
#   N_LIST=16,24,32,40 VARIANTS=ckpt sbatch slurm/probe_memory.sh
#   VARIANTS="svf2_res svf2_nores svf4_res" N_LIST=24,32,40 P_LIST=48 MLPS=fourier sbatch --time=01:00:00 slurm/probe_memory.sh
#   VARIANTS="v1_f2_nores v1s1res_f2_nores v1_f2_res v1_f1_nores v1_f1_res v2_full v2_detach" N_LIST=4,8,16,24,32 P_LIST=48 MLPS=fourier sbatch --time=02:00:00 slurm/probe_memory.sh
#   PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True VARIANTS="svf2_nores svf2_nores_pf16 svf2_nores_pf32 v2_full v2_full_pf8 v2_full_pf16 v2_full_pf32" N_LIST=16,24,32 P_LIST=48 MLPS=fourier sbatch --time=01:30:00 --mem=64G slurm/probe_memory.sh
#   PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True VARIANTS="svf2_nores stg_x2_aligned stg_x2_same_voxel stg_x2_none stg_x2_aligned_m4 stg_x2_aligned_all v2_full stg_v2_aligned stg_v2_aligned_all" N_LIST=16,24,32,48,64 P_LIST=48 MLPS=fourier EXTRA_ARGS="--enc-widths 20,40,80,120,160" sbatch --time=01:00:00 --mem=64G slurm/probe_memory.sh
#   PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True VARIANTS="stg_x2_aligned stg_x2_aligned_inv stg_v2_aligned stg_v2_aligned_inv" N_LIST=16,24,32,48 P_LIST=48 MLPS=fourier EXTRA_ARGS="--enc-widths 20,40,80,120,160" sbatch --time=01:00:00 --mem=64G slurm/probe_memory.sh
#   PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True VARIANTS="stg_x2_aligned stg_x2_aligned_cf16 stg_v2_aligned stg_v2_aligned_cf16 stg_v2_aligned_cf32 stg_v2_aligned_cfi16" N_LIST=16,24,32 P_LIST=48 MLPS=fourier EXTRA_ARGS="--enc-widths 20,40,80,120,160" sbatch --gpus=quadro_rtx_8000:1 --time=01:00:00 --mem=64G slurm/probe_memory.sh
#   PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True VARIANTS="stg_v2_aligned stg_v2_aligned_p2" N_LIST=16,24,32 P_LIST=48 MLPS=fourier EXTRA_ARGS="--enc-widths 20,40,80,120,160" sbatch --gpus=quadro_rtx_8000:1 --time=01:00:00 --mem=64G slurm/probe_memory.sh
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
        v1_f2_nores) echo "--ckpt-encoder --amp --deformation svf_coarse --svf-steps 7 --lambda-smooth-coarse 4 --cascade frozen --svf-factor 2 --svf-residual 0" ;;
        v1s1res_f2_nores) echo "--ckpt-encoder --amp --deformation svf_coarse --svf-steps 7 --lambda-smooth-coarse 4 --cascade frozen --stage1-residual 1 --svf-factor 2 --svf-residual 0" ;;
        v1_f2_res) echo "--ckpt-encoder --amp --deformation svf_coarse --svf-steps 7 --lambda-smooth-coarse 4 --cascade frozen --svf-factor 2 --svf-residual 1" ;;
        v1_f1_nores) echo "--ckpt-encoder --amp --deformation svf_coarse --svf-steps 7 --lambda-smooth-coarse 4 --cascade frozen --svf-factor 1 --svf-residual 0 --fullres-chunk 4" ;;
        v1_f1_res) echo "--ckpt-encoder --amp --deformation svf_coarse --svf-steps 7 --lambda-smooth-coarse 4 --cascade frozen --svf-factor 1 --svf-residual 1 --fullres-chunk 4" ;;
        v2_full) echo "--ckpt-encoder --amp --deformation svf_coarse --svf-steps 7 --lambda-smooth-coarse 4 --cascade recursive --passes 2 --recursive-grad full --svf-factor 2 --svf-residual 0" ;;
        v2_detach) echo "--ckpt-encoder --amp --deformation svf_coarse --svf-steps 7 --lambda-smooth-coarse 4 --cascade recursive --passes 2 --recursive-grad detach --svf-factor 2 --svf-residual 0" ;;
        svf2_nores_pf16) echo "$(variant_flags svf2_nores) --lambda-pair-fold 1 --pair-fold-pairs 16" ;;
        svf2_nores_pf32) echo "$(variant_flags svf2_nores) --lambda-pair-fold 1 --pair-fold-pairs 32" ;;
        v2_full_pf8) echo "$(variant_flags v2_full) --lambda-pair-fold 1 --pair-fold-pairs 8" ;;
        v2_full_pf16) echo "$(variant_flags v2_full) --lambda-pair-fold 1 --pair-fold-pairs 16" ;;
        v2_full_pf32) echo "$(variant_flags v2_full) --lambda-pair-fold 1 --pair-fold-pairs 32" ;;
        v2_detach_pf16) echo "$(variant_flags v2_detach) --lambda-pair-fold 1 --pair-fold-pairs 16" ;;
        stg_x2_aligned) echo "$(variant_flags svf2_nores) --implicit-stage 1 --stage-context aligned --stage-train stage" ;;
        stg_x2_same_voxel) echo "$(variant_flags svf2_nores) --implicit-stage 1 --stage-context same_voxel --stage-train stage" ;;
        stg_x2_none) echo "$(variant_flags svf2_nores) --implicit-stage 1 --stage-context none --stage-train stage" ;;
        stg_x2_aligned_m4) echo "$(variant_flags stg_x2_aligned) --stage-margin 4" ;;
        stg_x2_aligned_all) echo "$(variant_flags svf2_nores) --implicit-stage 1 --stage-context aligned --stage-train all" ;;
        stg_v2_aligned) echo "$(variant_flags v2_full) --implicit-stage 1 --stage-context aligned --stage-train stage" ;;
        stg_v2_aligned_all) echo "$(variant_flags v2_full) --implicit-stage 1 --stage-context aligned --stage-train all" ;;
        stg_x2_aligned_inv) echo "$(variant_flags stg_x2_aligned) --lambda-stage-inv-fold 1" ;;
        stg_v2_aligned_inv) echo "$(variant_flags stg_v2_aligned) --lambda-stage-inv-fold 1" ;;
        stg_x2_aligned_cf16) echo "$(variant_flags stg_x2_aligned) --lambda-stage-composed-fold 1 --stage-composed-fold-pairs 16" ;;
        stg_v2_aligned_cf16) echo "$(variant_flags stg_v2_aligned) --lambda-stage-composed-fold 1 --stage-composed-fold-pairs 16" ;;
        stg_v2_aligned_cf32) echo "$(variant_flags stg_v2_aligned) --lambda-stage-composed-fold 1 --stage-composed-fold-pairs 32" ;;
        stg_v2_aligned_cfi16) echo "$(variant_flags stg_v2_aligned_cf16) --stage-composed-fold-map inverse" ;;
        stg_v2_aligned_p2) echo "$(variant_flags stg_v2_aligned) --stage-features pass2" ;;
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
