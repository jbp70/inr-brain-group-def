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
existing run directory exits with status 2 (checkpoints written before newer `ModelConfig`
fields existed are compared with those fields' defaults, so they resume).
`python -m inrgroup.train --help` lists all flags, including every loss weight
(`--lambda-dice-tmpl`, `--lambda-dice-pair`, `--lambda-ncc-tmpl`, `--lambda-ncc-pair`,
`--lambda-smooth`, `--lambda-fold`, `--lambda-smooth-coarse`, `--fold-tau`, `--ncc-window`) and:

| Flag | Meaning |
|---|---|
| `--fold-form hinge\|barrier` | fold penalty: `hinge` (default) = mean(relu(tau - det J)); `barrier` = margin log-barrier, 0 above `--fold-tau`, log(tau / det) down to `--fold-delta`, linear below (needs 0 < delta < tau) |
| `--fold-delta` | barrier: start of the linear part (default 0.02) |
| `--patch-align off\|voxel` | `off` (default): patch lattices at continuous offsets; `voxel`: every lattice point snapped to a template voxel center, where the dense maps and the evaluator are computed (same random draws, shift <= half a voxel; needs `--patch-spacing` = a multiple of the grid spacing) |
| `--deformation centered_disp\|svf_coarse` | deformation model (see the interface section below) |
| `--svf-factor F` | svf_coarse: velocity grid factor, 1 or a CNN level (default 2 = 2 mm; 1 = a 1 mm velocity head on the 2 mm decoder output plus a 1 mm image stem) |
| `--fullres-chunk C` | subjects per checkpointed chunk at `--svf-factor 1` of the 1 mm head (training with `--ckpt-encoder`) and of the 1 mm integration (training), and of the recursive cascade's pre-warp (default 4; a memory knob, not part of the model config) |
| `--svf-steps T` | svf_coarse: scaling-and-squaring steps, 0-12 (default 7; 0 = no integration) |
| `--svf-residual 1\|0` | svf_coarse: with (default) or without the centred INR residual |
| `--lambda-smooth-coarse` | weight of the smoothness of the coarse displacement grid (svf_coarse only; > 0 with `centered_disp` exits 2) |

For `svf_coarse`, `--lambda-smooth` and `--lambda-fold` act on the residual r only (the lattice
terms are skipped without a residual, with one warning), and the coarse field is regularised by
`--lambda-smooth-coarse`.

Logged values: training records hold every loss term (`loss_<term>`), `dice_*`, `ncc_*`,
`fold_frac` (det J <= 0 at the patch points, on the full field) and `neardet_frac` (det J <=
`--fold-tau` on the field the fold penalty acts on); svf_coarse adds `fold_frac_reg` (folds of r),
`neardet_frac_full` (on the full field), `loss_smooth_coarse` and `smooth_coarse_fg` (coarse
smoothness over the coarse foreground mask, no gradient). Validation records (dense, on
`--val-groups` groups of `--val-n`) hold `val/<m>` and `val/<m>_identity` for `pair_dice`,
`tmpl_dice_loo`, `fold_pct`, `lncc_tmpl` (leave-one-out template), `lncc_tmpl_incl` (the sibling
evaluator's template LNCC: inclusive template, zero-padded windows, atlas mask), `lncc_tmpl_sib`
(the sibling's training LNCC: count-normalised windows, eps 1e-7, dilated label ROI),
`neardet_pct` / `neardet02_pct` (% of the atlas mask with det J <= 0.3 / 0.2) and `centrality_mm`.

Optional validation keys (off by default; each also has `_identity`):

| Flag | Keys |
|---|---|
| `--val-subject-pairs` | subject-space pairs through the composed pair map u_ij = inv_j o fwd_i (all ordered pairs i != j, the evaluator's full-pairs definitions with the training label set): `spair_dice` (labels of i pulled to j, nearest neighbour, vs labels of j), `spair_fold_pct` (% of image_j > 0 with det J(u_ij) <= 0) and `inv_residual_mm` (mean inverse residual \|inv(p) + fwd(p + inv(p))\| over image_i > 0) |
| `--val-parcels SET` | parcel Dice with `labels_<SET>.npy` of the val cases and the one-to-one `luts.<SET>.map` of `<export-root>/label_luts.json` (e.g. `synthfine`; cortical = raw ids in [1000, 3000)): `parcel_pair_dice`, `parcel_pair_dice_cortical`, `parcel_tmpl_dice_loo`, `parcel_tmpl_dice_loo_cortical` (as `scripts/val_parcel_dice.py`); with `--val-subject-pairs` also `parcel_spair_dice` / `parcel_spair_dice_cortical`. A missing table or label file exits 2 before the run starts |
| `--val-at-start` | a fresh run validates once at step 0 (before any update); best.pt is not touched. Ignored on resume |

The existing keys are bit-for-bit unchanged with these flags on. best.pt stays on `val/pair_dice`.

#### Pair-map fold term

An optional training penalty on folding of the subject-space pair maps (off by default; with
weight 0 training is unchanged). Each step draws `--pair-fold-pairs` ordered pairs (i, j) of the
group and, per pair, `--pair-fold-patches` voxel-aligned lattices of k^3 points in subject j's
space (spacing = grid spacing, centres from the run's foreground mask as the main patches). At
each point it evaluates the pair map u_ij = compose(inv_j, fwd_i) (inverse exp(-v_j) of every pass,
pass 1 first, then the forward of every pass, last pass first, as the evaluator composes them),
takes det J by central differences at the interior lattice points and applies the fold form
(hinge or barrier, as `--fold-form`) at the points with image_j > 0. The training maps use the
coarse integration of the model (no fine 1 mm integration) and no re-centring.

| Flag | Meaning |
|---|---|
| `--lambda-pair-fold W` | weight (default 0 = off) |
| `--pair-fold-form hinge\|barrier` | fold form (default `hinge`) |
| `--pair-fold-tau T` | hinge threshold / barrier margin (default 0.05) |
| `--pair-fold-delta D` | barrier: start of the linear part, 0 < D < T (default 0.02) |
| `--pair-fold-pairs M` | pairs per step, <= `--group-size` (default 16) |
| `--pair-fold-patches P` | lattices per pair (default 16) |
| `--pair-fold-patch-size k` | lattice size, >= 3 (default 9) |
| `--pair-fold-chunk C` | pairs per checkpointed chunk (default 4; a memory knob) |

Supported models: `--deformation svf_coarse` without the residual (`--svf-residual 0`),
`--svf-steps` >= 1, `--svf-factor` >= 2, single pass or `--cascade recursive`; `--cascade frozen`,
residual models and other settings exit 2 before anything is written. Training records add
`loss_pair_fold` (masked mean penalty), `pair_fold_frac` (det J <= 0), `pair_neardet_frac`
(det J <= tau), `pair_inv_fold_frac` (folds of the inverse chain alone), `pair_logdet_std`
(std of log det J over the positive dets) and `pair_det_points` (masked det points of the step).

#### Cascades (coarse-to-fine)

```bash
# V1: frozen stage 1 (e.g. an svf_coarse checkpoint without residual) + a trained stage 2
python -m inrgroup.train --export-root $DATA --run-dir $RUNS/v1 --cascade frozen \
    --stage1-checkpoint $RUNS/x2/ckpt/best.pt --init-from $RUNS/x2/ckpt/best.pt \
    --deformation svf_coarse --svf-factor 2 --svf-residual 0 --lambda-smooth-coarse 4 ...
# V2: one shared model run --passes times
python -m inrgroup.train --export-root $DATA --run-dir $RUNS/v2 --cascade recursive --passes 2 \
    --recursive-grad full --init-from $RUNS/x2/ckpt/best.pt --deformation svf_coarse --svf-residual 0 ...
```

A cascade registers the group in K passes: pass k registers the moved images of passes 1..k-1,
and the composed map is T_i = T1_i o ... o TK_i (inverse TK_i^-1 o ... o T1_i^-1). The losses
are computed on the original images and labels through the composed map; every stage centres its
own velocities, the composed fields are not centred.

| Flag | Meaning |
|---|---|
| `--cascade none\|frozen\|recursive` | `none` (default): one model. `frozen` (V1): a frozen stage 1 pre-warps every group (fp32, no grad, never in the optimizer) and the model trains as stage 2. `recursive` (V2): the model is applied `--passes` times with shared weights |
| `--stage1-checkpoint PATH` | `frozen`: the stage-1 training checkpoint (svf_coarse, `svf_steps` >= 1, same grid; a cascade checkpoint is rejected). Needed on a fresh run; afterwards the stage-1 weights are embedded in every checkpoint (`frozen_stage`, sha256-fingerprinted) and restored from there; a changed file on resume only warns |
| `--passes K` | `recursive`: passes in [2, 4] (default 2) |
| `--recursive-grad full\|detach` | `recursive`: gradients through every pass (default) or through the last pass only |
| `--init-from PATH` | fresh run: copy weights from a checkpoint, strict for the same model config, else every tensor whose name and shape match (partial; the fresh names are logged; zero matches exit 2, and so do fresh encoder-trunk tensors (stem / enc / down, e.g. a checkpoint of other `--enc-widths`) unless `--init-allow-fresh-trunk`, which logs a WARNING instead). Recorded in config.json as `init_from`; ignored on resume |

Stage 2 / the shared model must be svf_coarse with `--svf-steps` >= 1; `recursive` also needs
`--svf-residual 0` and `--svf-factor` >= 2. Invalid combinations exit 2 before anything is
written. A resume must use the same mode / passes / grad mode (else exit 2). Cascade
checkpoints and config.json add `cascade` (the settings, stage-1 source / step / fingerprint);
config.json also records `diffeomorphic_by_construction` (true when no stage has the INR
residual). Training records add `pass<k>_disp_mm` (mean |u| of pass k), `prewarp_nonfinite`
and, for `recursive` with gradients through earlier passes, `loss_smooth_coarse_pass<k>` (the
coarse smoothness of pass k < K, weighted by `--lambda-smooth-coarse`; the last pass uses
`loss_smooth_coarse`). Validation of a cascade evaluates the composed fields and adds
`val/<m>_pass1` for every key (pass 1 / stage 1 alone).

#### Implicit group stage

```bash
# go/no-go: stage on a frozen single-pass svf_coarse model without residual (mode stage)
python -m inrgroup.train --export-root $DATA --run-dir $RUNS/stg_aligned --init-from $RUNS/x2/ckpt/best.pt \
    --deformation svf_coarse --svf-factor 2 --svf-steps 7 --svf-residual 0 --lambda-smooth-coarse 0 \
    --implicit-stage 1 --stage-context aligned --stage-train stage --patch-align voxel \
    --lambda-smooth 8 --lambda-fold 1000 --fold-tau 0.05 --amp --steps 5000 ...
```

An optional refinement of a diffeomorphic coarse model (svf_coarse without the residual, single
pass or `--cascade recursive`; off by default, and without it every model, checkpoint and output
is unchanged). With phi_i the coarse map (all passes composed), the stage decodes a velocity
w_i(x) = MLP(Fourier(x), f_i(phi_i(x)), m(x)) at shared template points, centres it over the
group at every point (sum_i w_i(x) = 0) and integrates it by scaling and squaring:
T_i = phi_i o exp(w_i), inverse exp(-w_i) o phi_i^-1 (no fixed-point inverse). f_i are the
feature heads (2 / 4 / 8 mm) of the pass-1 encoder read at phi_i(x) (lookup positions without
gradient); with `--stage-features pass2` (`--cascade recursive` only) they are the feature heads of
the pass-2 encoder (its input is the pass-1 moved image) read at T_2,i o ... o T_K,i(x), which is
T_2,i(x) for K = 2: the same anatomical point as phi_i(x) on the original image, so the two
settings differ only in which encoder pass computed the features. m is the group context
(`aligned`: the mean of the subject features at their lookup positions; `same_voxel`: the mean of
the feature pass's grids at x). Training decodes w on voxel-aligned lattices enlarged by
`--stage-margin` E lattice steps per side, integrates exp(w) on each lattice and computes the
losses at the inner k^3 points; validation and predict decode w on the 1 mm template grid and
integrate there.

| Flag | Meaning |
|---|---|
| `--implicit-stage 0\|1` | 1 = add the stage (ModelConfig `implicit_stage`); needs `--deformation svf_coarse --svf-residual 0`, `--svf-steps` >= 1, `--svf-factor` >= 2, isotropic `--spacing`, `--patch-align voxel` and `--patch-spacing` = the grid spacing |
| `--stage-context aligned\|same_voxel\|none` | group context m(x): `aligned` (default) = mean_j f_j(phi_j(x)); `same_voxel` (GroupBlock-style) = mean_j f_j(x); `none` = no context |
| `--stage-steps T` | squarings of exp(w), 1-12 (default 7) |
| `--stage-features pass1\|pass2` | the encoder pass whose feature heads the stage reads (ModelConfig `stage_features`, default `pass1`); `pass2` needs `--cascade recursive`: pass 1 then runs without the heads and pass 2 with them (one head set, the same parameters and initial weights as `pass1`). A resume with another value (or without the flag after a `pass2` run) exits 2 |
| `--stage-margin E` | lattice enlargement per side, 1-8 (default 3); a patch of k plus 2 E must fit the grid |
| `--stage-train stage\|all` | `stage` (default): the coarse model is frozen (no grad, not in the optimizer); only `encoder.heads.*` and `stage.*` train. `all`: joint training (with `--cascade recursive` it needs `--recursive-grad full`) |
| `--stage-chunk C` | subjects per checkpointed stage decode chunk (default 1; a memory knob) |

The `--stage-*` flags without `--implicit-stage 1` exit 2, and so do non-default `--stage-inv-fold-*`
values, `--lambda-stage-inv-fold` > 0 and `--val-stage-folds` (next section) and non-default
`--stage-composed-fold-*` values or `--lambda-stage-composed-fold` > 0 (section after it). Mode `stage` on a fresh run needs
`--init-from` (a coarse checkpoint), and its init may leave fresh only `encoder.heads.*` /
`stage.*` tensors (the init log line lists them); else exit 2. `--lambda-smooth` and
`--lambda-fold` (with `--fold-form` / `--fold-tau`) act on the stage displacement
s = exp(w) - id at the inner points; in mode `stage` the coarse model is fixed, so use
`--lambda-smooth-coarse 0` (a value > 0 adds a constant and logs a WARNING). A resume needs the
checkpoint's `--stage-train` (else exit 2); margin and chunk may change (INFO). Not supported
with the stage (exit 2 before anything is written): `--cascade frozen` (in either stage) and
`--lambda-pair-fold`; with `--stage-features pass2` also `--cascade none` and `--stage-train all
--recursive-grad detach` (joint stage training needs full gradients). Checkpoints and config.json
add `stage` (train, margin, chunk). Training
records add `stage_disp_mm` (mean |s|), `stage_w_max_mm` (max |w|), `stage_reach_mm` (max
integration reach), `stage_reach_over_frac` (share of lattices whose reach exceeds E h) and
`stage_nonfinite`. Validation evaluates the final fields T_i and adds `val/<m>_coarse` for every
key (the coarse model alone) and `val/stage_disp_mm` / `val/stage_lattice_err_mm` (the lattice
integration on 32 fixed voxel-aligned lattices against the dense 1 mm integration).

##### Inverse stage fold term

An optional fold penalty on the inverse stage map exp(-w) (off by default; with weight 0 training is
unchanged). With the weight > 0, training integrates exp(-w) on the same enlarged lattices as exp(w),
from the same decoded w (no second decode) and with the same scaling and squaring, takes det J of
e = exp(-w) - id by central differences at the (k-2)^3 interior points of every inner lattice (the
points of the forward fold term) and adds the weight times the mean fold form (hinge or barrier, as
`--fold-form`). A floor tau on the inverse det caps the forward stage expansion at about 1/tau, which
the forward term (a floor on the forward det) does not penalise.

| Flag | Meaning |
|---|---|
| `--lambda-stage-inv-fold W` | weight (default 0 = off); > 0 needs `--implicit-stage 1` and `--patch-size` >= 3 |
| `--stage-inv-fold-form hinge\|barrier` | fold form (default `hinge`) |
| `--stage-inv-fold-tau T` | hinge threshold / barrier margin (default 0.05; the barrier needs T > 0) |
| `--stage-inv-fold-delta D` | barrier: start of the linear part, 0 < D < T (default 0.02) |
| `--val-stage-folds` | validation adds the dense fold keys of both stage maps (below) |

The settings are separate from the forward term's (`--fold-form` / `--fold-tau` / `--fold-delta`).
Form / tau / delta without the weight log a WARNING (no effect), and so does the barrier with the
hinge default tau 0.05. Runs with the term log one INFO line `inverse stage fold term: ...`, and
training records add `loss_stage_inv_fold` (unweighted mean penalty), `stage_inv_fold_frac`
(det J <= 0), `stage_inv_neardet_frac` (det J <= tau), `stage_inv_reach_mm` and
`stage_inv_reach_over_frac` (the reach of the exp(-w) integration, as `stage_reach_*`). With
`--val-stage-folds` validation adds `val/stage_fold_pct` / `val/stage_neardet_pct` (% of atlas-mask
voxels with det J(exp(w)) <= 0 / <= 0.3, from the dense 1 mm stage pair) and `val/stage_inv_fold_pct` /
`val/stage_inv_neardet_pct` (the same for exp(-w)); the other keys are unchanged. The flag also works
at weight 0, e.g. for a diagnostic validation of an existing stage checkpoint:

```bash
python -m inrgroup.train --export-root $DATA --run-dir $RUNS/diag_stg --init-from $RUNS/stg_aligned/ckpt/last.pt \
    <the source run's model / stage flags> --val-at-start --max-steps-this-run 0 --val-stage-folds ...
# a training run with the term (go/no-go recipe plus the inverse hinge)
python -m inrgroup.train ... --implicit-stage 1 --stage-context aligned --stage-train stage --patch-align voxel \
    --lambda-smooth 8 --lambda-fold 1000 --fold-tau 0.05 --lambda-stage-inv-fold 1000 --stage-inv-fold-tau 0.05
```

##### Composed stage fold term

An optional fold penalty on the composed maps of the stage, the maps on which the evaluator measures folding
(off by default; with weight 0 training is unchanged). With the weight > 0 and `--stage-train stage`, every step
draws `--stage-composed-fold-pairs` M pairs (i, j) (distinct targets j) and puts, for every training patch g, a
k_s^3 lattice of voxel centres in subject j's space, centred at the voxel nearest to phi_j(c_g) (c_g the patch
centre, phi_j the coarse map). At each lattice point p it evaluates, with the rule of the dense fields that predict
exports and the evaluator composes:

- the final inverse inv_j(p) = z - p + e_j(z), z = phi_j^-1(p) (the coarse inverse chain, a constant in mode
  `stage`) and e_j = exp(-w_j) - id interpolated trilinearly from its voxel-corner values;
- with `--stage-composed-fold-map pair` (default) the pair map u_ij(p) = inv_j(p) + fwd_i(p + inv_j(p)), fwd_i
  interpolated trilinearly from its voxel-corner values phi_i(c + s_i(c)) - c, s_i = exp(w_i) - id.

The stage values at the voxel corners come from the step's own stage lattices: exp(+w) and exp(-w) integrated on
the whole enlarged lattices of patch g (no second decode), corner nodes at least `--stage-composed-fold-guard` G
nodes inside them (G = the margin: the inner block, where the lattice integration equals the dense one to float
rounding). det J is taken by central differences at the interior lattice points (np.gradient's stencil); the term
is the weight times the mean fold form over the interior points with image_j > 0 whose 6 stencil neighbours have
all their corners in the usable block. The gradient reaches the stage decoder and the feature heads through the
corner values of exp(+-w), the cell weights and the coarse sampling positions; the coarse model gets none.

| Flag | Meaning |
|---|---|
| `--lambda-stage-composed-fold W` | weight (default 0 = off); > 0 needs `--implicit-stage 1`, `--stage-train stage` and `--group-size` >= 2 |
| `--stage-composed-fold-map pair\|inverse` | the pair maps T_i o T_j^-1 (default) or the final inverse T_j^-1 |
| `--stage-composed-fold-form hinge\|barrier` | fold form (default `hinge`) |
| `--stage-composed-fold-tau T` | hinge threshold / barrier margin (default 0.05; the barrier needs T > 0) |
| `--stage-composed-fold-delta D` | barrier: start of the linear part, 0 < D < T (default 0.02) |
| `--stage-composed-fold-pairs M` | pairs per step, 1 <= M <= `--group-size` (default 16) |
| `--stage-composed-fold-patch-size k_s` | target-space lattice side, 3 <= k_s <= U - 1 with U = `--patch-size` + 2 (margin - G) (default 5) |
| `--stage-composed-fold-guard G` | 2 <= G <= `--stage-margin` (default 3) |
| `--stage-composed-fold-chunk C` | pairs per activation checkpoint (default 4; a memory knob) |

Every rule exits 2 before the run directory exists. The settings without the weight log a WARNING (no effect),
and so does the barrier with the hinge default tau 0.05. Runs with the term log one INFO line
`composed stage fold term: map pair, weight W, ...` (pairs, lattices, points and det points per step, the usable
block), and training records add `loss_stage_composed_fold` (unweighted mean penalty), `stage_composed_fold_frac`
(det J <= 0), `stage_composed_neardet_frac` (det J <= tau), `stage_composed_inv_fold_frac` (det J of the final
inverse <= 0 at the same points), `stage_composed_coverage` (counted / interior points with image_j > 0) and
`stage_composed_det_points`, plus `stage_inv_reach_mm` / `stage_inv_reach_over_frac` of the exp(-w) integration.
The term also acts on folds of the coarse maps alone (the paper counts total pair folding); read
`val/spair_fold_pct` (with `--val-subject-pairs`) against `val/spair_fold_pct_coarse`. A `stage_composed_coverage`
below 0.5 calls for `--stage-composed-fold-guard 2` or `--stage-composed-fold-patch-size 3`. Validation and predict
are unchanged (a checkpoint trained with the term is an ordinary stage checkpoint). Not supported: mode `all`.

```bash
python -m inrgroup.train ... --implicit-stage 1 --stage-context aligned --stage-train stage --patch-align voxel \
    --lambda-smooth 16 --lambda-fold 1000 --fold-tau 0.05 --lambda-stage-composed-fold 1000 \
    --stage-composed-fold-map pair --stage-composed-fold-tau 0.05 --stage-composed-fold-pairs 16
```

### Memory / step-time probe

```bash
python scripts/probe_memory.py --n-list 4,8,16,32 --patches-list 16,32,64 --patch-size 11 \
    --mlp fourier,siren --ckpt-encoder --device cuda --out $RUNS/probe.json
```

Runs every (MLP, P, N) configuration in its own subprocess on random data of the real shape
(an out-of-memory error cannot affect later configurations) and records the peak allocated /
reserved GPU memory and the median step time. `--memory-fraction F` caps the GPU memory.
`--deformation svf_coarse --svf-factor F --svf-steps T --svf-residual 1|0 --lambda-smooth-coarse W`
probe the svf_coarse model (the records and the table carry the deformation settings);
`slurm/probe_memory.sh` has the variants `svf2_res`, `svf2_nores` and `svf4_res` for this.

Cascades: `--cascade frozen` probes the model as stage 2 behind a randomly initialised frozen
stage 1 of an svf_coarse factor-2, 7-step architecture without residual (`--stage1-residual 1`:
with the INR residual and the default fourier decoder), same grid and encoder widths;
`--cascade recursive --passes K --recursive-grad full|detach` probes the shared model; `--fullres-chunk C`
as in training. The parent checks the ranges (exit 2). Records add `cascade`, `passes`,
`recursive_grad`, `stage1_residual`, `fullres_chunk` and, for `frozen`, `frozen_s` (median wall
time of the frozen pre-warp over the timed steps) and `frozen_peak_mib` (peak allocated memory
during the frozen phase of the first timed step); `peak_allocated_mib` stays the maximum over all
steps. Table labels: `V1:svf2_nores`, `V1s1res:svf2_nores`, `V2x2:full`, ...; a `frozen_s`
column appears when a record has it. `slurm/probe_memory.sh` variants: `v1_f2_nores`,
`v1s1res_f2_nores`, `v1_f2_res`, `v1_f1_nores`, `v1_f1_res`, `v2_full`, `v2_detach` (all
`--ckpt-encoder --amp --deformation svf_coarse --svf-steps 7 --lambda-smooth-coarse 4`; the
header lists the flags).

Pair-map fold term: `--lambda-pair-fold W --pair-fold-pairs M --pair-fold-patches P
--pair-fold-patch-size k --pair-fold-chunk C` (defaults 0, 16, 16, 9, 4) add the term to the probed
trainer (uniform lattice centres, min(M, N) pairs); only svf_coarse with `--svf-residual 0` (the
probe's default is 1), `--svf-steps` >= 1, `--svf-factor` >= 2, single pass or `--cascade
recursive` (else exit 2). Records add `lambda_pair_fold`, `pair_fold_pairs`,
`pair_fold_pairs_used`, `pair_fold_patches`, `pair_fold_patch_size`, `pair_fold_chunk`; labels get
`+pf<M>` (e.g. `V2x2:full+pf16`). `slurm/probe_memory.sh` variants: `svf2_nores_pf16`,
`svf2_nores_pf32`, `v2_full_pf8`, `v2_full_pf16`, `v2_full_pf32`, `v2_detach_pf16` (the base
variant's flags plus `--lambda-pair-fold 1 --pair-fold-pairs M`).

Implicit group stage: `--implicit-stage 1 --stage-context C --stage-margin E --stage-train M
--stage-chunk C` (defaults 0, aligned, 3, stage, 1) add the stage to the probed svf_coarse model
(voxel-aligned sampler with the margin; in mode `stage` the random coarse model is frozen without
an init); only `--svf-residual 0`, `--svf-steps` >= 1, `--svf-factor` >= 2, single pass or
`--cascade recursive`, no pair-map fold term, mode `all` not with `--recursive-grad detach` (else
exit 2). Records add `implicit_stage`, `stage_context`, `stage_margin`, `stage_train`,
`stage_chunk`; labels get `+stg:<context>[:all][:m<E>]` (e.g. `svf2_nores+stg:aligned`,
`V2x2:full+stg:aligned:all`). `slurm/probe_memory.sh` variants: `stg_x2_aligned`,
`stg_x2_same_voxel`, `stg_x2_none`, `stg_x2_aligned_m4`, `stg_x2_aligned_all` (on `svf2_nores`),
`stg_v2_aligned`, `stg_v2_aligned_all` (on `v2_full`).

Inverse stage fold term: `--lambda-stage-inv-fold W` (default 0, finite, >= 0; > 0 needs
`--implicit-stage 1`, else exit 2) adds the term to the probed stage trainer (default form / tau /
delta: the cost does not depend on them or on the weight). Records add `lambda_stage_inv_fold`;
labels get `:inv` at the end of the `+stg:` suffix (e.g. `svf2_nores+stg:aligned:inv`).
`slurm/probe_memory.sh` variants: `stg_x2_aligned_inv`, `stg_v2_aligned_inv` (the base variant's flags
plus `--lambda-stage-inv-fold 1`).

Composed stage fold term: `--lambda-stage-composed-fold W --stage-composed-fold-map pair|inverse
--stage-composed-fold-pairs M --stage-composed-fold-patch-size k_s --stage-composed-fold-guard G
--stage-composed-fold-chunk C` (defaults 0, pair, 16, 5, 3, 4; W finite and >= 0; > 0 needs `--implicit-stage 1`,
`--stage-train stage`, G <= `--stage-margin` and k_s <= `--patch-size` + 2 (margin - G) - 1, else exit 2) add the
term to the probed stage trainer with min(M, N) pairs (default form / tau / delta). Records add
`lambda_stage_composed_fold`, `stage_composed_fold_map`, `stage_composed_fold_pairs`,
`stage_composed_fold_pairs_used`, `stage_composed_fold_patch_size`, `stage_composed_fold_guard`,
`stage_composed_fold_chunk`; labels get `:cf<M>` (pair map) or `:cfi<M>` (inverse map) at the end of the `+stg:`
suffix, M the requested pairs (e.g. `V2x2:full+stg:aligned:cf16`). `slurm/probe_memory.sh` variants:
`stg_x2_aligned_cf16`, `stg_v2_aligned_cf16`, `stg_v2_aligned_cf32`, `stg_v2_aligned_cfi16` (the base variant's
flags plus `--lambda-stage-composed-fold 1 --stage-composed-fold-pairs M`, the last one also
`--stage-composed-fold-map inverse`).

Pass-2 features: `--stage-features pass1|pass2` (default pass1; pass2 needs `--implicit-stage 1` and
`--cascade recursive`, and pass2 without `--implicit-stage 1` exits 2) selects the encoder pass whose feature
heads the probed stage reads. Records add `stage_features` (None without the stage); labels get `:p2` right
after the context (e.g. `V2x2:full+stg:aligned:p2`; older records read as pass1). `slurm/probe_memory.sh`
variant: `stg_v2_aligned_p2` (`stg_v2_aligned` plus `--stage-features pass2`).

### Fold diagnostic

```bash
python scripts/diagnose_folds.py --checkpoint $RUNS/sw1_f1000/ckpt/last.pt --export-root $EXPORT \
    [--val-n 8] [--val-groups 2] [--train-groups 2] [--train-group-size 32] [--patches 48] \
    [--patch-size 11] [--patch-align off|voxel] [--estimator-draws 64] [--point-chunk 131072] [--subject-chunk 8] \
    --out $RUNS/diagnose_folds/sw1_f1000_last.json
```

Dense folds of the validation groups (V8), the first 16 training cases in groups of 8 (T8), the
first 32 training cases as one group (T32, contains the T8 subjects) and, if the val set has 32
cases, V32; per group the fold and near-det rates, where the folds sit (template label, distance
to the mask edge, 26-connected clusters, |d| and |grad d|) and the training patch estimate on the
same fields. The JSON compares T8 vs T32 (group size), T32 patch vs dense (sampling bias), V8 vs
T8 (generalisation) and V8 vs V32. `--patch-align` sets the estimator's lattice alignment (default: the checkpoint's training `--patch-align`, `off` for older runs), so the same checkpoint can be measured with continuous and voxel-aligned patches. `slurm/diagnose_folds.sh` runs it for a list of checkpoints (`EXTRA_ARGS="--patch-align voxel"`, with a different `NAME`).

### Val parcel Dice (T2)

```bash
python scripts/val_parcel_dice.py --checkpoint $RUNS/x2_svf2_nores/ckpt/best.pt --export-root $EXPORT \
    [--label-set synthfine] [--lut $EXPORT/label_luts.json] [--val-n 8] [--val-groups 2] \
    [--point-chunk 131072] [--subject-chunk 8] [--device cuda] --out $RUNS/val_parcel_dice/x2_best.json
```

Template-space Dice of the validation groups (the trainer's `build_val_groups`, dense fields at
the default inference settings, nearest-neighbour warped labels) on a fine label set, by default
the SynthSeg parcels `labels_synthfine.npy` of the export. The labels are the contiguous ids of
`luts.<set>.map` in `label_luts.json` (one-to-one maps only). Cortical labels are the raw ids in
[1000, 3000) (the evaluator's rule: the DK parcels); everything else is non-cortical. `pair_dice`
(all unordered pairs) and `tmpl_dice_loo` (each subject vs the leave-one-out majority vote) are
averaged per pair / subject over the label subset (NaN-aware), then over the group, then over the
groups; the JSON holds them overall, `_cortical` and `_noncortical`, the same for the unwarped
labels (`_identity`), per label (mean and counts over all pairs / subjects) and per group.
`slurm/val_parcel_dice.sh` runs it for a list of checkpoints.

### Scaling benchmark (time and memory against group size)

```bash
python scripts/scaling_bench.py lists --export-root $EXPORT --out-dir $LISTS [--sizes 101 202 404 708] [--seed 0]
python scripts/scaling_bench.py run --checkpoint $RUNS/x2_svf2_nores/ckpt/best.pt --export-root $EXPORT \
    --subjects-file $LISTS/group_N101.txt --config x2_fine_rc2 [--path stream|predict|export] [--fields-only] \
    [--svf-integration-grid fine] [--recenter 2] [--two-pass] [--reps 2] [--export-dir DIR] [--keep-export] \
    [--label-set train18] [--write-workers 2] [--no-pin-store] [--spill-dir DIR] --out $OUT/ours_x2_fine_rc2_N101.json
python scripts/scaling_bench.py summarize --dir $OUT      # summary.md / summary.json
python scripts/scaling_bench.py estimate [--checkpoint CKPT] [--sizes ...] [--n-labels 19]   # memory estimates per N
```

Nested, deterministic groups of the export's train split (sorted cases, one seeded permutation,
group N = its first N cases). One configuration and group per process; timed (rep 0 cold, reps
>= 1 warm, images in memory, model loaded once): the full-resolution fwd and inv fields of the
whole group (+ re-centring), no warps, atlas or writes, the sibling's paper definition. Per phase:
wall time, torch GPU peaks, host RSS; per process: host peak RSS and the nvidia-smi peak.
Out-of-memory is a result (status `oom_gpu` / `oom_host`, exit 3). `--path predict` runs the
`inrgroup.predict` code; `--path stream` (svf_coarse without a residual) uses `inrgroup/stream.py`,
which releases encoder activations after use and integrates and drops the fields per subject chunk,
so nothing of size N x field is kept. `--path export` runs the streamed exporter of
`predict --stream-export` (`inrgroup/stream_export.py`; svf_coarse without a residual, plain,
`--two-pass` and recursive / frozen cascade checkpoints, which `stream` and `predict` refuse with
exit 2). With `--fields-only` it times the same definition (final fwd + inv per subject, checked
and dropped; bit-identical to `--path predict`'s fields). Without it the full export (fwd, inv,
moved, moved_seg per subject, atlas, atlas_seg, predict.json; labels `labels_<--label-set>.npy`
read per subject) is written to `<--export-dir>/<config>_N<n>_rep<r>` (default `$TMPDIR`), timed
until the last file is closed, sized (`export_bytes`, `export_mb_per_subject`) and deleted unless
`--keep-export`; the record keeps the exporter's `stream` info per rep (staging, spill, phase
timings, writer busy seconds, sampled host peaks). The cpu store of `stream` / `export` copies
through a ring of 4 pinned 32 MiB staging buffers and reuses released host chunks;
`--no-pin-store` uses plain pageable copies (both bit-identical). `--spill-dir DIR` (export, when
the store is cpu) keeps the images, velocities and encoder store in scratch files under DIR
instead of host memory; with `--store-device auto` choosing the cuda store the spill is not
applied (record keys `spill_requested`, `spill_applied`). `estimate` lists the export path for K 1 / 2 passes (`export` full,
`export_s` full with `--spill-dir`, `export_f` fields only). `scripts/sibling_scaling_bench.py` (Python 3.8, TF 2.10)
times the sibling's model on the same lists, importing its code read only. SLURM:
`slurm/scaling_bench.sh` (ours), `slurm/scaling_bench_sibling.sh` (sibling);
`tests/check_sibling_wrapper_tf.py <brain-group-rad>` checks the wrapper in a TF environment.
`slurm/scaling_bench.sh` configurations: `x2_coarse`, `x2_fine_rc2`, `x2_2pass_fine_rc2` (stream
path), `x2_fine_rc2_cpu` / `x2_fine_rc2_cpu_pageable` (stream path with the cpu store at every N,
staged vs pageable copies), `v2_fine_rc2` (V2 checkpoint `V2_CKPT`, export `--fields-only`), `x2_fine_rc2_export` and
`v2_fine_rc2_export` (full exports to `EXPORT_DIR`, default `$TMPDIR/export` on node-local disk,
removed after every N; ~160 MB per subject compressed, so ~110 GB at N 708; `EXPORT_REPS` 1,
`LABEL_SET` train18, `WRITE_WORKERS` 2; `--spill-dir SPILL_DIR`, default `$TMPDIR/spill`, `none`
= off, which takes effect where the store goes to the host, i.e. at N 708), plus `x2_fine_rc2_predict` / `x3b_fine_rc2_predict` on
request; time limit 12 h. For N in the thousands (host store larger than host memory): `x2_fine_rc2_spill` /
`v2_fine_rc2_spill` (export `--fields-only` with `--spill-dir SPILL_DIR`, `REPS` reps, spill removed after every N).
MultiMorph baseline: `scripts/multimorph_scaling_bench.py` (one process per N; times MultiMorph's own build_atlas
region: fields, warped group, atlas; an out-of-memory N is a result) imports a MultiMorph clone read only;
SLURM `slurm/multimorph_scaling_bench.sh` (`SIZES`, `DEVICE` cuda | cpu, `MM`, `PROCESSED`; stops at the first N that
does not run; 3 h).

### Export (predict)

```bash
python -m inrgroup.predict --checkpoint $RUNS/v0_fourier_n16/ckpt/best.pt \
    --processed-dir $PROCESSED --out $RUNS/predict/v0_fourier_n16 \
    [--subjects-file F] [--encoder-chunk 8] [--store-device cuda|cpu] [--point-chunk 131072] \
    [--subject-chunk 32] [--inverse-iters 50] [--inverse-tol 1e-4] [--device cuda] [--overwrite] \
    [--recenter 0] [--svf-integration-grid coarse|fine] [--svf-integration-steps T] \
    [--svf-velocity-scale 1.0] [--two-pass] [--stream-export] [--field-chunk 4] [--write-workers 2] \
    [--no-pin-store] [--spill-dir DIR]
```

All subjects are registered as one group. Their images must share shape and affine, the shape
must equal the checkpoint's `grid_shape` and the spacing must be 1 mm (else exit status 2).
The encoder streams over subject chunks (exact), the displacements are decoded over chunks of
template voxel centers on the GPU, and the inverse fields come from the deformation model's
`invert` on the GPU (`centered_disp`: a fixed-point iteration on the full field; `svf_coarse`:
exp(-v_i) on the coarse grid composed with the fixed-point inverse of the residual, which keeps
the dense residual in host RAM as well). A rerun with an existing `predict.json` exits 0 without work unless `--overwrite`.

`--recenter K` (default 0 = off) removes the remaining group mean of the forward fields
(`svf_coarse` centres the velocities, not the integrated maps) after prediction, with one common
diffeomorphism psi = exp(-w) for every subject: fwd_i' = T_i o psi and inv_i' = psi^-1 o T_i^-1,
both formed from the original pair, so the subject-to-subject maps are kept. w starts at the
group mean m_0 and K rounds update it by the remaining mean (psi and psi^-1 by scaling and
squaring, 7 steps, on the 1 mm grid; `inrgroup/recenter.py`). Moved images, labels and the atlas
use fwd_i'. The per-subject `residual_*` values then describe the written pair and
`pre_recenter_residual_*` the original one. `--svf-integration-grid fine` (svf_coarse only)
upsamples the centred velocity to the template grid and integrates it there (forward and inverse),
which lowers the inverse error of the trilinearly upsampled 2 mm fields; `--svf-integration-steps`
overrides the checkpoint's `svf_steps`. The defaults reproduce the trained setting; on other
deformation models the svf flags are ignored with a warning.

`--svf-velocity-scale ALPHA` (default 1) integrates ALPHA x the group-centred velocity, forward
exp(ALPHA (v_i - vbar)) and inverse exp(-ALPHA (v_i - vbar)), on the grid chosen by
`--svf-integration-grid`; `--recenter` then acts on the resulting fields as usual. It is a probe
of whether the network under-scales its displacements. It exists only for `svf_coarse` without a
residual: with a residual (r_i is decoded at the unscaled psi_i(x)) and on other deformation
models any ALPHA != 1 exits with status 2.

`--two-pass` registers the group, encodes the pass-1 moved images (trilinear, in the pass-1
template space) with the same model and composes the two passes in-process: fwd_i = T1_i o T2_i,
u(x) = u2(x) + u1(x + u2(x)), and inv_i = T2_i^-1 o T1_i^-1, e(y) = e1(y) + e2(y + e1(y)), where
e1, e2 are the per-pass inverses of the deformation model (trilinear composition with border
clamping). `--recenter` acts once on the composed fields; the svf flags apply to both passes. The
written moved images, labels and atlas come from one warp of the original image and labels
through the composed fwd. Per subject, `residual_*` describe the written composed pair and
`pass1_residual_*` / `pass2_residual_*` the per-pass inverses. It keeps the pass-1 fwd, inverse
and moved images in host RAM and doubles the encode / decode / inverse compute; the NIfTI writes
happen once.

Cascade checkpoints (`--cascade frozen|recursive` in training) are detected from the checkpoint's
`cascade` record (`--cascade-passes K`, 2..4, runs K passes of a recursive checkpoint's shared model
instead of the trained count, e.g. an untrained third pass; other checkpoints exit 2; the `cascade` record
keeps `trained_passes`). The passes run as with `--two-pass` (pass k encodes
the moved images of passes 1..k-1; the frozen stage 1 comes from the embedded, fingerprint-checked
copy), fwd_i = T1_i o ... o TK_i and inv_i = TK_i^-1 o ... o T1_i^-1, and `--recenter` acts once
on the composed fields. The svf integration flags apply to every stage. `--two-pass`,
`--svf-velocity-scale` != 1, `--svf-integration-steps 0` and a missing or corrupt embedded stage
exit 2 before anything is written. Per subject, `pass<k>_residual_*` (k = 1..K) describe the
per-pass inverses; predict.json adds `cascade` (mode, passes, gradient mode, stage-1 fingerprint
/ source / step / config, integration per stage, `diffeomorphic_by_construction`, the records
of passes 1..K-1). Plain checkpoints write no `cascade` key. For K >= 3, predict (default and
`--stream-export`) composes the forward fields in the exact association of training and validation,
compose(... compose(compose(d_K, d_{K-1}), d_{K-2}) ..., d_1), sampling only the per-pass fields
(`predict.compose_exact`; the default path keeps the per-pass fields on the host, ~83 MB per subject and
pass at 1 mm); K = 2 is compose(d_2, d_1) everywhere.
`scripts/diagnose_folds.py` exits 2 for cascade checkpoints.

Implicit-stage checkpoints (`--implicit-stage 1` in training; single pass or recursive cascade,
also with `--cascade-passes K`) are detected from the checkpoint's model config, including its
`stage_features`: with `pass2` the first pass is encoded without the feature heads and pass 2
with them (its heads feed only the stage; with `--cascade-passes K` the stage still reads pass 2,
at T_2 o ... o T_K(x)); a `pass2` checkpoint without its recursive `cascade` record exits 2 before
anything is written. Predict computes
the coarse fields as usual, then the aligned context and the stage velocity w_i on the 1 mm
template grid (subject chunks of `--subject-chunk`, point chunks of `--point-chunk`) and writes
fwd_i = T_i = phi_i o exp(w_i) and inv_i = exp(-w_i) o phi_i^-1; `--recenter` acts once on these
final fields, and `--svf-integration-grid` applies to the coarse fields (the stage is always
integrated on the 1 mm grid). `--two-pass`, `--svf-velocity-scale` != 1 and
`--svf-integration-steps 0` exit 2 before anything is written. Per subject, `coarse_residual_*`
describe the coarse pair, `stage_residual_*` the stage pair (exp(w), exp(-w)) and `residual_*`
the written pair; predict.json adds `stage` (context, steps, train mode, margin,
`diffeomorphic_by_construction`, timing of the aligned field / decode / pairs, GPU peak, decoder
rows, non-finite counts, residual summary; `null` for every other checkpoint).
Paths that do not run the stage exit 2 for stage checkpoints before writing anything:
`predict --stream-export`, frozen cascades with a stage model as either stage (training and
predict), `--lambda-pair-fold`, `scripts/scaling_bench.py` (every `--path` and `estimate
--checkpoint`), `scripts/diagnose_folds.py` and `scripts/val_parcel_dice.py` (the training run's
`--val-parcels` gives the parcel keys).

`--stream-export` (opt-in; without it the export is unchanged) writes the same files and the same
predict.json statistics with memory bounded for large groups (`inrgroup/stream_export.py`). It
supports `svf_coarse` without a residual and with >= 1 integration step: plain checkpoints,
`--two-pass`, recursive cascades and frozen cascades whose two stages both qualify, with
`--recenter`, `--svf-integration-grid fine` and `--svf-velocity-scale`. At the same device, store
device and `--encoder-chunk` / `--point-chunk` / `--subject-chunk` the outputs are bit-identical
to the default export (`scripts/compare_exports.py A B [--atol 0]` checks two folders). Only the
velocities of every pass and their group mean are kept per subject; the dense fields are
recomputed per chunk of `--field-chunk` subjects (once per later-pass encode, once for the
re-centring mean, once for the final pass), the moved images that feed a later pass are generated
per encoder chunk, labels are read per subject, the atlas is a float64 running sum and atlas_seg
comes from per-label count planes on the device. With `--store-device cpu` the GPU peak does not
depend on N; the store copies then go through a ring of 4 pinned 32 MiB staging buffers
(`--no-pin-store`: plain pageable copies) and host RAM grows by about 27.5 MB (image) + 10.3 MB
per pass (velocity) per subject at 1 mm, plus the encoder store (~73 MB per subject) while an
encode runs. `--spill-dir DIR` (with `--store-device cpu`) moves these into scratch files in a new
folder under DIR (node-local disk such as `$TMPDIR`; memory-mapped images and velocities,
encoder-store chunks written and read with file I/O, all unlinked at once and removed at the end),
so the anonymous host memory does not grow with N either; it needs ~110-120 MB of disk per
subject and made the encode ~1.4x slower locally. With the default `--store-device cuda` the
encoder store is on the GPU: predict warns when it is estimated above half of the GPU memory
(for groups of several hundred subjects use `--store-device cpu --spill-dir $TMPDIR/spill`). `--write-workers W` writes the NIfTI files on W
background threads (0 = synchronous; at most 2 W subjects queued). Residual and `centered_disp`
models, residual stages, `--svf-integration-steps 0` and `--encoder-chunk 0` exit 2 before
anything is written; so does `--spill-dir` with a cuda store (`--spill-dir` without
`--stream-export` is a usage error). predict.json then also holds `stream` (settings, whether the
store copies were staged, pinned bytes, spill bytes, sweeps, vote planes, per-phase seconds and GPU
peaks, writer seconds, host peak RSS and the sampled peaks of anonymous / resident memory).

Output layout (the MultiMorph layout of the sibling evaluator):

| File | Content |
|---|---|
| `<subject_dir>_fwd.nii.gz` | fwd_i on the template grid, `[X, Y, Z, 3]` float32 mm: voxel p of the template maps to voxel p + fwd_i(p) / s of subject i |
| `<subject_dir>_inv.nii.gz` | inv_i on subject i's grid (p + inv_i(p) / s is the template voxel) |
| `<subject_dir>_moved.nii.gz` | image i pulled into template space (trilinear, 0 outside the grid) |
| `<subject_dir>_moved_seg.nii.gz` | labels i pulled into template space (nearest neighbour, int32) |
| `atlas.nii.gz`, `atlas_seg.nii.gz` | mean of the moved images; majority vote of the moved labels (ties to the smaller label) |
| `predict.json` | written last (done marker): convention, deformation, checkpoint and step, model config, subjects, timing per phase, GPU peak memory, inverse residuals per subject and summary, non-finite counts, `recenter` (`{"rounds": 0}` when off; else status, centrality per round and of the written fields on the evaluator's atlas mask, timing), `svf_integration` (grid, steps, checkpoint steps, factor; null for other models), `svf_velocity_scale` (alpha; null for other models), `two_pass` (null when off; else the convention, the pass-1 inverse stats, non-finite counts, timing incl. the pass-2 encode and the composition, GPU peak of pass 1), git sha |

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

`slurm/` holds the SLURM jobs (smoke test, memory probe, training, fold diagnostic, val parcel
Dice, Mindboggle prediction and full evaluation). Each script documents its resources and environment overrides in its header.

## Conventions

| Item | Convention |
|---|---|
| Array layout | torch volumes `[N, C, X, Y, Z]`; numpy / NIfTI `[X, Y, Z]` and `[X, Y, Z, 3]`. Array axis a is world axis a (RAS-aligned grid, affine diag(+1, +1, +1)). |
| Template coordinates | centered mm: voxel index p maps to x = (p - (n - 1)/2) * s per axis (s = spacing). |
| Normalized coordinates | x_n = x / ((n - 1)/2 * s) in [-1, 1]; with the components reversed (z, y, x) these are the `grid_sample(..., align_corners=True)` coordinates. |
| Map T_i | template -> image i in centered mm: T_i(x) = x + d_i(x); image i in template space is the pull I_i(T_i(x)). |
| Centered displacements | d_i(x) = u_i(x) - mean_j u_j(x) at the same template points, so sum_i d_i(x) = 0 at every point (`centered_disp`). |
| svf_coarse centring | the velocities are centred on the coarse grid (sum_i v_i = 0) and the residuals at every point (sum_i r_i(x) = 0); the composed maps T_i = psi_i(x + r_i(x)) are not centred exactly (`exact_center` False). |
| Sampling | images: trilinear, zero padding; labels: trilinear interpolation of the one-hot (zero outside the grid); feature grids: trilinear, border padding. A feature grid with factor f (shape ceil(n / f)) has its voxel q on fine voxel f q. |
| Output fields | `<subject_dir>_fwd.nii.gz` on the template grid (fwd_i(p) = d_i(x(p)) in mm) and `<subject_dir>_inv.nii.gz` on the subject grid, `[X, Y, Z, 3]` float32, convention `--components xyz --signs +++ --units mm`. |
| Units and dtypes | displacements in mm; coordinates, fields, decoder and losses in float32 (AMP only for the CNN). |
| Pairwise map (evaluator) | subject i moved into subject j: u_ij(y) = inv_j(y) + fwd_i(y + inv_j(y)). |

## Deformation-model interface

Losses, regularisers, validation and export use only the `DeformationModel` interface
(`inrgroup/deformation.py`):

```python
class DeformationModel(nn.Module):
    name: str            # registry key, stored in the checkpoint's ModelConfig.deformation
    exact_center: bool   # True if sum_i d_i(x) = 0 holds exactly at every point
    has_coarse: bool     # True if forward_parts returns a coarse displacement grid

    def maps(self, feats, x_mm, subject_chunk=None):
        """x_mm [K, 3] template points -> T_i(x) [N, K, 3] in centered mm (template -> image i)."""

    def forward_parts(self, feats, x_mm, subject_chunk=None):
        """DeformationParts(maps, reg_disp, coarse_disp, coarse_spacing): the maps plus the parts
        the regularisers act on (default: reg_disp = maps - x, no coarse field)."""

    def invert(self, feats, i, fwd_mm, reg_mm, grid, iters, tol, mask):
        """Dense inverse of subject i at export (default: fixed point of the full field)."""
```

`feats` is the encoder output (`GroupFeatures`: per-scale subject feature grids and their group
means, plus the velocity grid for svf_coarse). Models register a class in `DEFORMATION_MODELS`
and are selected with `--deformation <name>` (`ModelConfig.deformation`):

| Model | Status | T_i(x) | Regularised parts | Inverse at export |
|---|---|---|---|---|
| `centered_disp` (variant a, default) | implemented | x + u_i(x) - mean_j u_j(x), u_i decoded by the MLP | the full displacement d (lattice smoothness, fold penalty) | fixed point of the full field |
| `svf_coarse` (variant b) | implemented | psi_i(x + r_i(x)): psi_i = exp(v_i - mean_j v_j) by scaling and squaring of the encoder's coarse velocity grid (factor `--svf-factor`, `--svf-steps` steps), r_i the centred INR residual (optional) | r (lattice smoothness, fold penalty) and the coarse displacement psi_i - id (`--lambda-smooth-coarse`) | exp(-v_i) composed with the fixed-point inverse of r; predict.json adds `residual_inverse_iters` per subject |
| `svf_points` (variant c) | planned | the decoder predicts velocities at arbitrary points, integrated by Euler steps | | |

The training step calls `forward_parts` only for models with `has_coarse`; `centered_disp` keeps
the plain `maps` path. Every parameter receives a gradient in a training step for every
`svf_coarse` configuration (without a residual the model builds neither feature heads nor a point
decoder) and for `centered_disp` with the default `--feature-scales 2,4,8`; `centered_disp`
with feature scales that omit 2 keeps the unused 2 mm decoder stage `encoder.dec.0` (gradient
None) so that existing checkpoints load with the same state_dict keys.
