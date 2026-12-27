#!/bin/bash
#SBATCH --job-name=inr-scale
#SBATCH -A qtim
#SBATCH -p rtx8000
#SBATCH -N 1
#SBATCH --ntasks-per-node=1
#SBATCH --gpus=1
#SBATCH --cpus-per-task=3
#SBATCH --mem=128G
#SBATCH --time=12:00:00
#SBATCH --output=/autofs/space/crater_001/users/jn85/BrainRegProjects/GroupwiseReg/inr_runs/logs/%x-%j.out
#SBATCH --error=/autofs/space/crater_001/users/jn85/BrainRegProjects/GroupwiseReg/inr_runs/logs/%x-%j.err
#
# Scaling benchmark of OUR model (scripts/scaling_bench.py) in pt_nv.sif: inference time and memory
# against group size N on deterministic nested LUMIR train groups of the npy_v3 export. Every
# (configuration, N) runs in its own process; a failed / out-of-memory N skips the larger N of that
# configuration. Records: $OUT/ours_<config>_N<n>.json (+ .rc exit code), table $OUT/summary.md.
# DO NOT submit without Jay's approval.
#
# Configurations (CONFIGS, space separated):
#   x2_coarse            x2 best.pt, stream path, velocity-grid integration (as trained), no re-centring
#   x2_fine_rc2          x2 best.pt, stream path, fine (1 mm) integration, --recenter 2 (the evaluated setting)
#   x2_2pass_fine_rc2    as x2_fine_rc2 with --two-pass
#   x2_fine_rc2_cpu      as x2_fine_rc2 with the encoder store in host memory at every N (--store-device cpu): the
#                        cpu-store copies through the 4 x 32 MiB pinned staging ring (the default)
#   x2_fine_rc2_cpu_pageable  as x2_fine_rc2_cpu with plain pageable copies (--no-pin-store): pinned vs pageable
#   x2_fine_rc2_predict  as x2_fine_rc2 through the inrgroup.predict code path (expected to run out of memory
#                        at large N: u cache of all N on the GPU, dense fields of all N in host RAM)
#   x3b_fine_rc2_predict x3b best.pt (INR residual), predict path, fine, --recenter 2 (optional; only at X3B_SIZES,
#                        default 101: its 136 MB / subject of feature grids go to the host above ~N 100 and are
#                        copied to the GPU for every point chunk, the known slow STORE_DEVICE=cpu decode)
#   v2_fine_rc2          V2 best.pt (recursive cascade, K 2), export path --fields-only (the streamed exporter,
#                        fields only: the same timing definition as x2_fine_rc2), fine, --recenter 2
#   x2_fine_rc2_export   x2 best.pt, full streamed export (predict --stream-export: fwd, inv, moved, moved_seg per
#                        subject, atlas, atlas_seg) written to EXPORT_DIR on node-local disk, sized and deleted
#                        after every N (~160 MB / subject compressed, ~220 MB raw: ~110-160 GB at N 708)
#   v2_fine_rc2_export   as x2_fine_rc2_export with the V2 checkpoint
#   The two *_export configurations pass --spill-dir SPILL_DIR: wherever the store goes to the host (STORE auto picks
#   cpu at N 708), the images, velocities and encoder store live in scratch files on node-local disk instead of host
#   memory (~110 MB / subject for x2, ~120 for V2; up to ~85 GB at N 708), so host memory does not grow with N.
#   x2_fine_rc2_spill    x2 best.pt, export path --fields-only (fields only, as v2_fine_rc2) with --spill-dir SPILL_DIR:
#                        for N in the thousands, where the host store no longer fits host memory; the spill applies
#                        only where the store goes to the host (at small N auto picks cuda and nothing spills).
#                        SPILL_DIR is removed after every N (as for the *_export configurations)
#   v2_fine_rc2_spill    as x2_fine_rc2_spill with the V2 checkpoint (fields only, K 2 passes)
#
# Environment overrides: REPO (frozen copy of this repo, required in practice), SIF, EXPORT (npy_v3),
# LISTS (subject lists; created with `scaling_bench.py lists` if group_N<n>.txt is missing), SIZES
# (default "101 202 404 708"), CONFIGS (default "x2_coarse x2_fine_rc2 x2_2pass_fine_rc2 x2_fine_rc2_cpu
# x2_fine_rc2_cpu_pageable v2_fine_rc2 x2_fine_rc2_export v2_fine_rc2_export"), X2_CKPT, V2_CKPT, X3B_CKPT, X3B_SIZES (101), REPS (2),
# EXPORT_REPS (1: reps of the two *_export configurations; the *_spill configurations use REPS), EXPORT_DIR (default
# $TMPDIR/export, removed after every export run), SPILL_DIR (default $TMPDIR/spill; "none" = no spill), LABEL_SET (train18), WRITE_WORKERS (2), ENC_CHUNK (8), FIELD_CHUNK (4), STORE (auto | cuda | cpu),
# OUT, EXTRA (e.g. "--no-pin-store" for pageable cpu-store copies everywhere).
set -uo pipefail
PROJ=/autofs/space/crater_001/users/jn85/BrainRegProjects/GroupwiseReg
REPO=${REPO:-$PROJ/inr-brain-group-def}
SIF=${SIF:-/autofs/space/crater_001/users/jn85/Singularity_Files/pt_nv.sif}
EXPORT=${EXPORT:-$PROJ/data/npy_v3}
LISTS=${LISTS:-$PROJ/inr_runs/results/scaling_bench/lists}
SIZES=${SIZES:-"101 202 404 708"}
CONFIGS=${CONFIGS:-"x2_coarse x2_fine_rc2 x2_2pass_fine_rc2 x2_fine_rc2_cpu x2_fine_rc2_cpu_pageable v2_fine_rc2 x2_fine_rc2_export v2_fine_rc2_export"}
X2_CKPT=${X2_CKPT:-$PROJ/inr_runs/results/x2_svf2_nores/ckpt/best.pt}
V2_CKPT=${V2_CKPT:-$PROJ/inr_runs/results/v2_k2_full_n32/ckpt/best.pt}
X3B_CKPT=${X3B_CKPT:-$PROJ/inr_runs/results/x3b_svf2_res_s8/ckpt/best.pt}
X3B_SIZES=${X3B_SIZES:-101}
REPS=${REPS:-2}
EXPORT_REPS=${EXPORT_REPS:-1}
LABEL_SET=${LABEL_SET:-train18}
WRITE_WORKERS=${WRITE_WORKERS:-2}
ENC_CHUNK=${ENC_CHUNK:-8}
FIELD_CHUNK=${FIELD_CHUNK:-4}
STORE=${STORE:-auto}
EXTRA=${EXTRA:-}
JOB=${SLURM_JOB_ID:-manual}
OUT=${OUT:-$PROJ/inr_runs/results/scaling_bench/ours_$JOB}
# expandable segments: the streamed encoder frees and allocates chunk-sized blocks of changing shapes;
# without it the caching allocator fragments (local test: N 32 ran out of a 4.5 GB cap with 0.7 GB
# reserved but unallocated, and fits with it). Allocation policy only, results unchanged.
export PYTORCH_CUDA_ALLOC_CONF=${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}
export PYTHONDONTWRITEBYTECODE=1
export TMPDIR=/scratch/$JOB
EXPORT_DIR=${EXPORT_DIR:-$TMPDIR/export}
SPILL_DIR=${SPILL_DIR:-$TMPDIR/spill}
SPILL=()
[ "$SPILL_DIR" != none ] && SPILL=(--spill-dir "$SPILL_DIR")
mkdir -p "$TMPDIR" "$OUT" "$LISTS"
echo "host $(hostname)  job $JOB  repo $(git -C "$REPO" log --oneline -1 2>/dev/null || echo "$REPO")"
echo "export $EXPORT  lists $LISTS  sizes $SIZES  configs $CONFIGS  reps $REPS  out $OUT  alloc $PYTORCH_CUDA_ALLOC_CONF"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
free -g | head -2
run() {
    singularity exec --nv -B /autofs -B /scratch "$SIF" bash -c 'cd "$1" && shift && python -u "$@"' \
        inr "$REPO" "$@" </dev/null
}
need_lists=0
for n in $SIZES; do [ -f "$LISTS/group_N$n.txt" ] || need_lists=1; done
if [ "$need_lists" = 1 ]; then
    # shellcheck disable=SC2086
    run scripts/scaling_bench.py lists --export-root "$EXPORT" --out-dir "$LISTS" --sizes $SIZES || exit 2
fi
cp "$LISTS/groups.json" "$OUT/" 2>/dev/null

fails=0
for cfg in $CONFIGS; do
    S=$STORE
    case $cfg in
        x2_coarse)            CK=$X2_CKPT;  A=(--path stream --svf-integration-grid coarse --recenter 0) ;;
        x2_fine_rc2)          CK=$X2_CKPT;  A=(--path stream --svf-integration-grid fine --recenter 2) ;;
        x2_2pass_fine_rc2)    CK=$X2_CKPT;  A=(--path stream --svf-integration-grid fine --recenter 2 --two-pass) ;;
        x2_fine_rc2_cpu)      CK=$X2_CKPT;  A=(--path stream --svf-integration-grid fine --recenter 2); S=cpu ;;
        x2_fine_rc2_cpu_pageable) CK=$X2_CKPT; A=(--path stream --svf-integration-grid fine --recenter 2 --no-pin-store)
                              S=cpu ;;
        x2_fine_rc2_predict)  CK=$X2_CKPT;  A=(--path predict --svf-integration-grid fine --recenter 2) ;;
        x3b_fine_rc2_predict) CK=$X3B_CKPT; A=(--path predict --svf-integration-grid fine --recenter 2 --subject-chunk 16) ;;
        v2_fine_rc2)          CK=$V2_CKPT;  A=(--path export --fields-only --svf-integration-grid fine --recenter 2) ;;
        x2_fine_rc2_export)   CK=$X2_CKPT;  A=(--path export --svf-integration-grid fine --recenter 2
                                               --export-dir "$EXPORT_DIR" --label-set "$LABEL_SET"
                                               --write-workers "$WRITE_WORKERS" "${SPILL[@]}") ;;
        v2_fine_rc2_export)   CK=$V2_CKPT;  A=(--path export --svf-integration-grid fine --recenter 2
                                               --export-dir "$EXPORT_DIR" --label-set "$LABEL_SET"
                                               --write-workers "$WRITE_WORKERS" "${SPILL[@]}") ;;
        x2_fine_rc2_spill)    CK=$X2_CKPT;  A=(--path export --fields-only --svf-integration-grid fine --recenter 2
                                               "${SPILL[@]}") ;;
        v2_fine_rc2_spill)    CK=$V2_CKPT;  A=(--path export --fields-only --svf-integration-grid fine --recenter 2
                                               "${SPILL[@]}") ;;
        *) echo "unknown configuration $cfg"; fails=$((fails + 1)); continue ;;
    esac
    exp=0
    R=$REPS
    case $cfg in *_export) exp=1; R=$EXPORT_REPS ;; *_spill) exp=1 ;; esac
    [ -f "$CK" ] || { echo "missing checkpoint $CK for $cfg"; fails=$((fails + 1)); continue; }
    stop=0
    sizes=$SIZES
    [ "$cfg" = x3b_fine_rc2_predict ] && sizes=$X3B_SIZES
    for n in $sizes; do
        rec=$OUT/ours_${cfg}_N$n
        if [ "$stop" = 1 ]; then
            echo "skip $cfg N $n (a smaller N failed)"
            continue
        fi
        echo "################ $cfg N $n  $(date)"
        [ "$exp" = 1 ] && df -h "$TMPDIR"
        # shellcheck disable=SC2086
        run scripts/scaling_bench.py run --checkpoint "$CK" --export-root "$EXPORT" \
            --subjects-file "$LISTS/group_N$n.txt" --config "$cfg" "${A[@]}" --encoder-chunk "$ENC_CHUNK" \
            --field-chunk "$FIELD_CHUNK" --store-device "$S" --reps "$R" $EXTRA --out "$rec.json"
        rc=$?
        echo "$rc" > "$rec.rc"
        [ "$exp" = 1 ] && rm -rf "$EXPORT_DIR" "$SPILL_DIR"
        echo "################ $cfg N $n finished rc $rc  $(date)"
        if [ "$rc" != 0 ]; then
            fails=$((fails + 1))
            stop=1
        fi
    done
done
run scripts/scaling_bench.py summarize --dir "$OUT"
echo "scaling benchmark (ours) finished: $fails configuration(s) failed or ran out of memory -> $OUT"
exit 0
