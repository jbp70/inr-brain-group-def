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

Dependencies are limited to torch, numpy, scipy, nibabel and the standard library. The code
works with numpy 1.26 and 2.x and avoids APIs newer than torch 2.8 (no `torch.compile`).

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

To be documented with the training, export and probe tools (`inrgroup.train`,
`inrgroup.predict`, `scripts/probe_memory.py`).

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
