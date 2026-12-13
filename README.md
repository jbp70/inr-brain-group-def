# inr-brain-group-def

Amortized groupwise deformable registration of 3D brain MRI with an implicit neural
representation (INR) decoder. A CNN encoder turns a group of N images into multi-scale
feature grids; an MLP decodes each subject's displacement at arbitrary template-space points,
so training computes every loss on sampled points (small patches) instead of full volumes.

PyTorch. Package `inrgroup`, run from the repository root as `python -m inrgroup.<module>`.

## Environment

Local development uses a conda env `inr_pt` (Python 3.12). The CUDA 12.6 wheels of torch 2.8
still ship Pascal (sm_60/sm_61) kernels; the 12.8/12.9 wheels do not.

```bash
conda create -n inr_pt python=3.12 -y
conda activate inr_pt
pip install torch==2.8.0 --index-url https://download.pytorch.org/whl/cu126
pip install -r requirements.txt
```

Dependencies are limited to torch, numpy, scipy, nibabel and the standard library. The
requirements pin numpy 1.26.4, scipy 1.15.3 and nibabel 5.3.3, the versions in the cluster
container, so local tests match the cluster. The code avoids APIs newer than torch 2.8 (no
`torch.compile`).

## Tests

```bash
bash tests/run_tests_wsl.sh            # whole suite
bash tests/run_tests_wsl.sh tests/test_losses.py -v
```

The runner activates `inr_pt`, sets `CUDA_VISIBLE_DEVICES=0` (if unset) and
`PYTHONDONTWRITEBYTECODE=1`, and runs `python -m pytest tests -q` with any extra arguments.
Core tests run on CPU and on CUDA (the `device` fixture; CUDA is skipped when unavailable).
Each test process limits itself to 70 % of the GPU memory. Overfit tests carry the `slow`
marker and are still part of the default run.

## Command-line tools

The examples use placeholders: `$DATA` is the npy_v3 training export (`export_manifest.csv`,
`<dataset>/<case>/image.npy`, `labels_train18.npy`, `template/template_mask.npy`), `$PROCESSED`
a folder of processed NIfTI subjects (`<subject>_T1w/image.nii.gz`, `labels_dkt31aseg.nii.gz`,
`meta.json`), `$BGR_REPO` a clone of the sibling project brain-group-rad (its `evaluation`
package is the evaluator), and `$RUNS` an output folder outside the repository.

### Training

```bash
python -m inrgroup.train --export-root $DATA --run-dir $RUNS/v0_fourier_n16 \
    --group-size 16 --patches 48 --patch-size 11 --mlp fourier --ckpt-encoder --steps 20000
```

One step registers one group of N distinct training cases; every loss is computed at
P x k^3 sampled template points (P patches of k^3 points). The run directory holds
`config.json`, `metrics.jsonl` (training records every `--log-every` steps, validation records
every `--val-every` steps), `ckpt/last.pt` and `ckpt/best.pt` (best `val/pair_dice`).
Re-running the same command resumes from `ckpt/last.pt`; a different model configuration for an
existing run directory exits with status 2. `python -m inrgroup.train --help` lists all flags,
including every loss weight (`--lambda-dice-tmpl`, `--lambda-dice-pair`, `--lambda-ncc-tmpl`,
`--lambda-ncc-pair`, `--lambda-smooth`, `--lambda-fold`, `--fold-tau`, `--ncc-window`).

### Memory / step-time probe

```bash
python scripts/probe_memory.py --n-list 4,8,16,32 --patches-list 16,32,64 --patch-size 11 \
    --mlp fourier,siren --ckpt-encoder --device cuda --out $RUNS/probe.json
```

Runs every (MLP, P, N) configuration in its own subprocess on random data of the real shape
(an out-of-memory error cannot affect later configurations) and records the peak allocated /
reserved GPU memory and the median step time. `--memory-fraction F` caps the GPU memory.

### Export (predict)

```bash
python -m inrgroup.predict --checkpoint $RUNS/v0_fourier_n16/ckpt/best.pt \
    --processed-dir $PROCESSED --out $RUNS/predict/v0_fourier_n16 \
    [--subjects-file F] [--encoder-chunk 8] [--store-device cuda|cpu] [--point-chunk 131072] \
    [--subject-chunk 32] [--inverse-iters 50] [--inverse-tol 1e-4] [--device cuda] [--overwrite]
```

All subjects are registered as one group. Their images must share shape and affine, the shape
must equal the checkpoint's `grid_shape` and the spacing must be 1 mm (else exit status 2).
The encoder streams over subject chunks (exact), the displacements are decoded over chunks of
template voxel centers on the GPU, and the inverse fields come from a fixed-point iteration on
the GPU. A rerun with an existing `predict.json` exits 0 without work unless `--overwrite`.

Output layout (the MultiMorph layout of the sibling evaluator):

| File | Content |
|---|---|
| `<subject_dir>_fwd.nii.gz` | fwd_i on the template grid, `[X, Y, Z, 3]` float32 mm: voxel p of the template maps to voxel p + fwd_i(p) / s of subject i |
| `<subject_dir>_inv.nii.gz` | inv_i on subject i's grid (p + inv_i(p) / s is the template voxel) |
| `<subject_dir>_moved.nii.gz` | image i pulled into template space (trilinear, 0 outside the grid) |
| `<subject_dir>_moved_seg.nii.gz` | labels i pulled into template space (nearest neighbour, int32) |
| `atlas.nii.gz`, `atlas_seg.nii.gz` | mean of the moved images; majority vote of the moved labels (ties to the smaller label) |
| `predict.json` | written last (done marker): convention, checkpoint and step, model config, subjects, timing per phase, GPU peak memory, inverse residuals per subject and summary, non-finite counts, git sha |

### Evaluation (sibling evaluator)

The evaluator is called, never copied: `inrgroup.evaluator.find_bgr_repo()` uses `$BGR_REPO`, or
else looks for a `brain-group-rad` folder next to an ancestor of this repository. Run it with
`PYTHONDONTWRITEBYTECODE=1` so nothing is written into the sibling clone:

```bash
O=$RUNS/predict/v0_fourier_n16
cd $BGR_REPO
PYTHONDONTWRITEBYTECODE=1 python -m evaluation check-convention --processed-dir $PROCESSED \
    --fwd "$O/{subject_dir}_fwd.nii.gz" --inv "$O/{subject_dir}_inv.nii.gz" \
    --moved "$O/{subject_dir}_moved.nii.gz"
# expected: RESULT: use  --components xyz --signs +++ --units mm
PYTHONDONTWRITEBYTECODE=1 python -m evaluation run --processed-dir $PROCESSED --method v0_fourier_n16 \
    --fwd "$O/{subject_dir}_fwd.nii.gz" --inv "$O/{subject_dir}_inv.nii.gz" \
    --atlas $O/atlas.nii.gz --atlas-seg $O/atlas_seg.nii.gz \
    --components xyz --signs +++ --units mm --pairs all --workers 8 --out $RUNS/eval/v0_fourier_n16
```

`tests/test_export.py` runs both commands on a synthetic group (skipped only when the evaluator
is not found).

### Cluster scripts

`slurm/` holds the SLURM jobs (smoke test, memory probe, training, Mindboggle prediction and
full evaluation). Each script documents its resources and environment overrides in its header.

## Conventions

| Item | Convention |
|---|---|
| Array layout | torch volumes `[N, C, X, Y, Z]`; numpy / NIfTI `[X, Y, Z]` and `[X, Y, Z, 3]`. Array axis a is world axis a (RAS-aligned grid, affine diag(+1, +1, +1)). |
| Template coordinates | centered mm: voxel index p maps to x = (p - (n - 1)/2) * s per axis (s = spacing). |
| Normalized coordinates | x_n = x / ((n - 1)/2 * s) in [-1, 1]; with the components reversed (z, y, x) these are the `grid_sample(..., align_corners=True)` coordinates. |
| Map T_i | template -> image i in centered mm: T_i(x) = x + d_i(x); image i in template space is the pull I_i(T_i(x)). |
| Centered displacements | d_i(x) = u_i(x) - mean_j u_j(x) at the same template points, so sum_i d_i(x) = 0 at every point. |
| Sampling | images: trilinear, zero padding; labels: trilinear interpolation of the one-hot (zero outside the grid); feature grids: trilinear, border padding. A feature grid with factor f (shape ceil(n / f)) has its voxel q on fine voxel f q. |
| Output fields | `<subject_dir>_fwd.nii.gz` on the template grid (fwd_i(p) = d_i(x(p)) in mm) and `<subject_dir>_inv.nii.gz` on the subject grid, `[X, Y, Z, 3]` float32, convention `--components xyz --signs +++ --units mm`. |
| Units and dtypes | displacements in mm; coordinates, fields, decoder and losses in float32 (AMP only for the CNN). |
| Pairwise map (evaluator) | subject i moved into subject j: u_ij(y) = inv_j(y) + fwd_i(y + inv_j(y)). |

## Deformation-model interface

Losses, regularisers, validation and export use only `DeformationModel.maps`
(`inrgroup/deformation.py`):

```python
class DeformationModel(nn.Module):
    name: str            # registry key, stored in the checkpoint's ModelConfig.deformation
    exact_center: bool   # True if sum_i d_i(x) = 0 holds exactly at every point

    def maps(self, feats, x_mm, subject_chunk=None):
        """x_mm [K, 3] template points -> T_i(x) [N, K, 3] in centered mm (template -> image i)."""
```

`feats` is the encoder output (`GroupFeatures`: per-scale subject feature grids and their group
means). The implemented model `centered_disp` (variant a) decodes u_i(x) with the MLP and
returns T_i(x) = x + u_i(x) - mean_j u_j(x). Further variants register a class in
`DEFORMATION_MODELS` and are selected with `--deformation <name>` (`ModelConfig.deformation`):

- `svf_coarse` (variant b, not implemented): the encoder also outputs a coarse stationary
  velocity grid per subject; `maps` integrates it on the coarse grid (scaling and squaring),
  samples the displacement at x and composes it with a small INR residual.
- `svf_points` (variant c, not implemented): the decoder predicts velocities at arbitrary
  points; `maps` integrates the points with Euler steps, decoding at the moving points.

Neither needs changes to the losses, validation or export, which only see `maps`.
