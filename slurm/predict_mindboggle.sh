#!/bin/bash
#SBATCH --job-name=inr-predict
#SBATCH -A qtim
#SBATCH -p rtx8000
#SBATCH -N 1
#SBATCH --ntasks-per-node=1
#SBATCH --gpus=1
#SBATCH --cpus-per-task=3
#SBATCH --mem=96G
#SBATCH --time=04:00:00
#SBATCH --output=/autofs/space/crater_001/users/jn85/BrainRegProjects/GroupwiseReg/inr_runs/logs/%x-%j.out
#SBATCH --error=/autofs/space/crater_001/users/jn85/BrainRegProjects/GroupwiseReg/inr_runs/logs/%x-%j.err
#
# Groupwise prediction on the processed Mindboggle grid (python -m inrgroup.predict, all subjects,
# N = 101) in pt_nv.sif, then the sibling evaluator's check-convention and a template-only
# evaluation (--pairs none). The full pairwise evaluation runs separately on the basic partition
# (slurm/eval_mindboggle.sh); its command is printed at the end. DO NOT submit without Jay's approval.
#
# Outputs: $OUT (default $PROJ/inr_runs/results/predict_mindboggle/$NAME): <subject_dir>_{fwd,inv,
# moved,moved_seg}.nii.gz, atlas.nii.gz, atlas_seg.nii.gz, predict.json (done marker),
# convention.json, eval_template/.
#
# Submit (from the repo clone):
#   CKPT=$PROJ/inr_runs/results/v0_fourier_n16/ckpt/best.pt NAME=v0_fourier_n16_best sbatch slurm/predict_mindboggle.sh
#
# Environment overrides: CKPT (required), NAME (method name / output folder, required), PROCESSED
# (default $PROJ/data/processed/mindboggle), BGR_REPO (default $PROJ/brain-group-rad), OUT,
# SUBJECTS_FILE (optional subject list), ENC_CHUNK (subjects per encoder chunk, 8), STORE_DEVICE
# (cuda | cpu: where the encoder features are kept, default cuda; cpu if the GPU runs out of memory),
# POINT_CHUNK (131072), SUBJECT_CHUNK (32), EVAL_PAIRS (default none), OVERWRITE (1 = --overwrite),
# RECENTER (--recenter K: K rounds of post-hoc group re-centring; empty = off), SVF_INTEGRATION
# (--svf-integration-grid coarse | fine, svf_coarse only; empty = coarse, as trained),
# SVF_INTEGRATION_STEPS (--svf-integration-steps T; empty = the checkpoint's svf_steps),
# SVF_VELOCITY_SCALE (--svf-velocity-scale ALPHA: integrate ALPHA x the group-centered velocity; svf_coarse
# without a residual only; empty = 1, as trained), TWO_PASS (1 = --two-pass: rerun the model on the
# pass-1 moved images and compose, fwd = T1 o T2, inv = T2^-1 o T1^-1),
# EXTRA (more inrgroup.predict flags), REPO, SIF. Each of RECENTER / SVF_INTEGRATION /
# SVF_INTEGRATION_STEPS / SVF_VELOCITY_SCALE adds its flag only when set. SVF_INTEGRATION=fine keeps the 1 mm fields of
# all N subjects on the GPU (~8.3 GB at N 101); with a residual model use SUBJECT_CHUNK=16 or
# STORE_DEVICE=cpu if it runs out of memory. TWO_PASS=1 keeps the pass-1 fwd / inverse / moved
# images in host RAM (about +15-20 GB at N 101, within --mem=96G) with the GPU peak of a single
# pass; it doubles the encode / decode / inverse compute (a few minutes at N 101), while the NIfTI
# writes, which dominate the run time, happen once.
# STREAM_EXPORT (1 = --stream-export: bounded-memory export, svf_coarse without a residual, plain /
# TWO_PASS / cascades; same files and statistics as the default export at the same settings; also
# sets PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True unless set), FIELD_CHUNK (--field-chunk C,
# subjects per streamed chunk; empty = 4) and WRITE_WORKERS (--write-workers W, background NIfTI
# writer threads; empty = 2) and SPILL_DIR (--spill-dir DIR, needs STORE_DEVICE=cpu; e.g. $TMPDIR/spill on
# node-local disk) add their flags only when set. Streamed memory: the GPU peak does not depend on N
# with STORE_DEVICE=cpu; host RAM ~ N x (27.5 MB image + 10.3 MB velocity per pass + 73 MB transient
# encoder store during an encode), or bounded with SPILL_DIR (that data then sits in scratch files,
# ~110-120 MB of disk per subject). With the default STORE_DEVICE=cuda the encoder store (~73 MB per
# subject) is on the GPU: fine at N 101, but for groups of several hundred (MIRIAD-size) use
# STORE_DEVICE=cpu SPILL_DIR=$TMPDIR/spill (predict warns when the store will not fit). COMPARE_TO (an earlier export folder) runs
# scripts/compare_exports.py "$COMPARE_TO" "$OUT" after the predict (non-blocking; record in
# $OUT/compare.json; exact equality needs the same GPU model and chunk settings).
set -uo pipefail
PROJ=/autofs/space/crater_001/users/jn85/BrainRegProjects/GroupwiseReg
REPO=${REPO:-$PROJ/inr-brain-group-def}
SIF=${SIF:-/autofs/space/crater_001/users/jn85/Singularity_Files/pt_nv.sif}
PROCESSED=${PROCESSED:-$PROJ/data/processed/mindboggle}
BGR_REPO=${BGR_REPO:-$PROJ/brain-group-rad}
CKPT=${CKPT:?set CKPT (checkpoint path)}
NAME=${NAME:?set NAME (method name)}
OUT=${OUT:-$PROJ/inr_runs/results/predict_mindboggle/$NAME}
SUBJECTS_FILE=${SUBJECTS_FILE:-}
ENC_CHUNK=${ENC_CHUNK:-8}
STORE_DEVICE=${STORE_DEVICE:-cuda}
POINT_CHUNK=${POINT_CHUNK:-131072}
SUBJECT_CHUNK=${SUBJECT_CHUNK:-32}
EVAL_PAIRS=${EVAL_PAIRS:-none}
OVERWRITE=${OVERWRITE:-0}
RECENTER=${RECENTER:-}
SVF_INTEGRATION=${SVF_INTEGRATION:-}
SVF_INTEGRATION_STEPS=${SVF_INTEGRATION_STEPS:-}
SVF_VELOCITY_SCALE=${SVF_VELOCITY_SCALE:-}
TWO_PASS=${TWO_PASS:-0}
STREAM_EXPORT=${STREAM_EXPORT:-0}
FIELD_CHUNK=${FIELD_CHUNK:-}
WRITE_WORKERS=${WRITE_WORKERS:-}
SPILL_DIR=${SPILL_DIR:-}
COMPARE_TO=${COMPARE_TO:-}
EXTRA=${EXTRA:-}
JOB=${SLURM_JOB_ID:-manual}
export PYTHONDONTWRITEBYTECODE=1 BGR_REPO
export TMPDIR=/scratch/$JOB
[ -f "$CKPT" ] || { echo "missing checkpoint $CKPT"; exit 2; }
[ -f "$BGR_REPO/evaluation/evaluate.py" ] || { echo "missing $BGR_REPO/evaluation/evaluate.py"; exit 2; }
mkdir -p "$TMPDIR" "$OUT"
echo "host $(hostname)  job $JOB  repo $(git -C "$REPO" log --oneline -1)  evaluator $(git -C "$BGR_REPO" log --oneline -1)"
echo "checkpoint $CKPT  name $NAME  out $OUT  recenter ${RECENTER:-off}  svf integration ${SVF_INTEGRATION:-default} steps ${SVF_INTEGRATION_STEPS:-default}  velocity scale ${SVF_VELOCITY_SCALE:-1}  two-pass $TWO_PASS  stream-export $STREAM_EXPORT"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
run() {
    singularity exec --nv -B /autofs -B /scratch "$SIF" bash -c 'cd "$1" && shift && python "$@"' \
        inr "$REPO" "$@" </dev/null
}
run_eval() {
    singularity exec -B /autofs -B /scratch "$SIF" bash -c 'cd "$1" && shift && python -m evaluation "$@"' \
        ev "$BGR_REPO" "$@" </dev/null
}
SEL=()
[ -n "$SUBJECTS_FILE" ] && SEL=(--subjects-file "$SUBJECTS_FILE")

echo "=== 1 predict ==="
ARGS=(-m inrgroup.predict --checkpoint "$CKPT" --processed-dir "$PROCESSED" ${SEL[@]+"${SEL[@]}"} --out "$OUT"
      --encoder-chunk "$ENC_CHUNK" --store-device "$STORE_DEVICE" --point-chunk "$POINT_CHUNK"
      --subject-chunk "$SUBJECT_CHUNK" --device cuda)
[ "$OVERWRITE" = "1" ] && ARGS+=(--overwrite)
[ -n "$RECENTER" ] && ARGS+=(--recenter "$RECENTER")
[ -n "$SVF_INTEGRATION" ] && ARGS+=(--svf-integration-grid "$SVF_INTEGRATION")
[ -n "$SVF_INTEGRATION_STEPS" ] && ARGS+=(--svf-integration-steps "$SVF_INTEGRATION_STEPS")
[ -n "$SVF_VELOCITY_SCALE" ] && ARGS+=(--svf-velocity-scale "$SVF_VELOCITY_SCALE")
[ "$TWO_PASS" = "1" ] && ARGS+=(--two-pass)
if [ "$STREAM_EXPORT" = "1" ]; then
    ARGS+=(--stream-export)
    export PYTORCH_CUDA_ALLOC_CONF=${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}
fi
[ -n "$FIELD_CHUNK" ] && ARGS+=(--field-chunk "$FIELD_CHUNK")
[ -n "$WRITE_WORKERS" ] && ARGS+=(--write-workers "$WRITE_WORKERS")
[ -n "$SPILL_DIR" ] && ARGS+=(--spill-dir "$SPILL_DIR")
# shellcheck disable=SC2206
ARGS+=($EXTRA)
run "${ARGS[@]}" || exit $?
if [ -n "$COMPARE_TO" ]; then
    echo "=== 1b compare with $COMPARE_TO (non-blocking) ==="
    CMP_RC=0
    run scripts/compare_exports.py "$COMPARE_TO" "$OUT" --out "$OUT/compare.json" || CMP_RC=$?
    echo "compare_exports rc $CMP_RC (0 identical, 1 different, 2 bad input; see $OUT/compare.json)"
fi
FWD="$OUT/{subject_dir}_fwd.nii.gz"
INV="$OUT/{subject_dir}_inv.nii.gz"
MOVED="$OUT/{subject_dir}_moved.nii.gz"
CONV="--components xyz --signs +++ --units mm"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
echo "=== 2 evaluation check-convention (non-blocking) ==="
# Non-blocking: the exporter writes xyz +++ mm by construction (tests/test_export.py). The check
# can report AMBIGUOUS (exit 2) when fields are small, because xyz +++ and its swap-and-negate
# twin (xyz --- swap_roles) then reach the same NCC; read convention.json if it warns.
CONV_RC=0
run_eval check-convention --processed-dir "$PROCESSED" ${SEL[@]+"${SEL[@]}"} --fwd "$FWD" --inv "$INV" --moved "$MOVED" \
    --out "$OUT/convention.json" || CONV_RC=$?
[ "$CONV_RC" -eq 0 ] || echo "WARNING: check-convention rc $CONV_RC; continuing with $CONV (inspect $OUT/convention.json)"
echo "=== 3 template-only evaluation (--pairs $EVAL_PAIRS) ==="
# shellcheck disable=SC2086
run_eval run --processed-dir "$PROCESSED" ${SEL[@]+"${SEL[@]}"} --method "$NAME" --fwd "$FWD" --inv "$INV" \
    --atlas "$OUT/atlas.nii.gz" --atlas-seg "$OUT/atlas_seg.nii.gz" $CONV --pairs "$EVAL_PAIRS" --workers 3 \
    --out "$OUT/eval_template" || exit $?
EVAL_SEL=""
[ -n "$SUBJECTS_FILE" ] && EVAL_SEL=" SUBJECTS_FILE=$SUBJECTS_FILE"
echo "Full pairwise evaluation (basic partition; ask Jay before submitting):"
echo "  METHOD=$NAME FIELDS=$OUT$EVAL_SEL sbatch slurm/eval_mindboggle.sh"
echo "finished predict_mindboggle exit code 0"
exit 0
