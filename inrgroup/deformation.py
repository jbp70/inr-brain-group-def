"""Deformation models: template points -> every subject's image space for one group (design 4.4, 5.4).

Losses, regularisers, validation and export only use the `DeformationModel` interface: `maps`
(and d = maps - x), `forward_parts` (the maps plus the parts the regularisers act on, as
`DeformationParts`) and `invert` (the dense inverse at export). Deformation variants are drop-in
replacements selected by `ModelConfig.deformation` through the `DEFORMATION_MODELS` registry.

Implemented:
* ``centered_disp`` (model a, `CenteredDisplacement`): T_i(x) = x + d_i(x) with
  d_i(x) = u_i(x) - (1/N) sum_j u_j(x), all u_j decoded at the same template points, so
  sum_i d_i(x) = 0 exactly at every point. Its inverse is the fixed point of the full field.
* ``svf_coarse`` (variant b, `SVFCoarse`): the encoder's velocity head gives a coarse stationary
  velocity v_i per subject (grid factor ``factor``), centred over the group on the coarse grid and
  integrated by scaling and squaring to psi_i = exp(v_i); an optional centred INR residual r_i
  acts first, in template space: T_i(x) = psi_i(x + r_i(x)). ``exact_center`` False (the
  velocities and residuals are centred, not the composed maps). The regularisers see r (lattice
  smoothness and folds) and the coarse displacement u_i = psi_i - id. At inference
  `SVFCoarse.set_integration` can integrate on the template grid instead ("fine": the centred
  velocity upsampled to 1 mm) and / or with another number of squaring steps; the default is the
  trained setting.

Planned (not implemented):
* ``svf_points`` (c): the decoder predicts a velocity v_i(y) at arbitrary points; `maps`
  integrates the points with explicit Euler steps y <- y + v_i(y) / n_steps, decoding at the
  moving points (centred velocities per step). ``exact_center`` False.
A new variant subclasses `DeformationModel`, implements `maps(feats, x_mm, subject_chunk)` (and
`forward_parts` / `invert` if it has more structure than a plain displacement) and registers here.
"""
import math
from dataclasses import dataclass
from typing import Any, Optional, Tuple

import torch
import torch.nn as nn

from . import compat
from . import fields as FL
from . import svf as SVF
from .coords import Grid, coarse_shape, mm_to_norm, sample_features, sample_features_points, voxel_center_points


@dataclass
class DeformationParts:
    """Output of `DeformationModel.forward_parts` for template points x [K, 3].

    ``maps``: T_i(x) [N, K, 3] mm; ``reg_disp``: the displacement the lattice regularisers act on
    [N, K, 3] mm (d = maps - x by default, the residual r for ``svf_coarse``, None if there is
    none); ``coarse_disp``: the integrated coarse displacement [N, 3, X', Y', Z'] mm (None if the
    model has no coarse field); ``coarse_spacing``: its grid spacing (mm per axis); ``inv_disp``: the
    displacement of the inverse stage map exp(-w) - id [N, K, 3] mm at the same points (implicit stage
    with the inverse fold term, set by `train.Trainer._stage_maps`; None otherwise); ``stage_ctx``: the
    stage lattice context of the composed stage fold term (`stagefold.StageComposedContext`, set by
    `train.Trainer._stage_maps` with the term on; None otherwise)."""
    maps: torch.Tensor
    reg_disp: Optional[torch.Tensor] = None
    coarse_disp: Optional[torch.Tensor] = None
    coarse_spacing: Optional[Tuple[float, float, float]] = None
    inv_disp: Optional[torch.Tensor] = None
    stage_ctx: Optional[Any] = None


class DeformationModel(nn.Module):
    """Maps template-space points to every subject's image space for one group."""
    name = None           # registry key, stored in the checkpoint config
    exact_center = False  # True if sum_i d_i(x) = 0 holds exactly at every point
    has_coarse = False    # True if forward_parts returns a coarse displacement grid

    def maps(self, feats, x_mm, subject_chunk=None):
        """x_mm [K, 3] template points -> T_i(x) [N, K, 3] in centered mm (template -> image i)."""
        raise NotImplementedError

    def displacements(self, feats, x_mm, subject_chunk=None):
        """d_i(x) = T_i(x) - x, [N, K, 3] mm."""
        return self.maps(feats, x_mm, subject_chunk) - x_mm

    def forward_parts(self, feats, x_mm, subject_chunk=None):
        """`DeformationParts` at x_mm [K, 3]; default: the maps and reg_disp = maps - x."""
        maps = self.maps(feats, x_mm, subject_chunk)
        return DeformationParts(maps, maps - x_mm)

    def invert(self, feats, i, fwd_mm, reg_mm, grid, iters=50, tol=1e-4, mask=None):
        """Dense inverse of subject i's forward field fwd_mm [X, Y, Z, 3] mm on ``grid``.
        ``reg_mm``: the dense reg_disp of subject i (unused here). Default: the fixed point of the
        full field, `fields.invert_fixed_point` (returns (inv_mm, stats))."""
        return FL.invert_fixed_point(fwd_mm, grid, iters, tol, mask)


class CenteredDisplacement(DeformationModel):
    """Model (a): decoded displacements u_i(x), centered over the group at every point.

    ``decoder``: a point decoder (`decoders.build_decoder`) with cond_dim = 2 x the summed feature
    channels; ``grid``: the template `coords.Grid` (feature alignment and x normalization)."""
    name = "centered_disp"
    exact_center = True

    def __init__(self, decoder, grid):
        super().__init__()
        self.decoder = decoder
        self.grid = grid

    def decode(self, feats, x_mm, subject_chunk=None):
        """Uncentered u_i(x) [N, K, 3] mm. The group-mean features are sampled from feats.means.
        With ``subject_chunk`` the subject grids are moved to x's device and decoded per chunk."""
        dev = x_mm.device
        x_n = mm_to_norm(x_mm, self.grid)
        m = sample_features([g.to(dev) for g in feats.means], feats.factors, x_mm, self.grid)[0]
        n = feats.n_subjects
        step = n if subject_chunk is None else int(subject_chunk)
        if step < 1:
            raise ValueError("subject_chunk must be >= 1, got {}".format(subject_chunk))
        us = []
        for s in range(0, n, step):
            f = sample_features([g[s:s + step].to(dev) for g in feats.grids], feats.factors, x_mm, self.grid)
            us.append(self.decoder(x_n, f, m))
        return us[0] if len(us) == 1 else torch.cat(us, dim=0)

    def displacements(self, feats, x_mm, subject_chunk=None):
        u = self.decode(feats, x_mm, subject_chunk)
        return u - u.mean(0, keepdim=True)

    def maps(self, feats, x_mm, subject_chunk=None):
        return x_mm + self.displacements(feats, x_mm, subject_chunk)


def _acc_dtype(t):
    return torch.float64 if t.dtype == torch.float64 else torch.float32


class SVFCoarse(DeformationModel):
    """Variant b (design 4.3): T_i(x) = psi_i(x + r_i(x)), psi_i = exp(v_i - mean_j v_j) on the
    coarse grid of ``factor``, r_i the centred INR residual (``residual`` True).

    ``decoder``: the residual's point decoder (required with ``residual``; stored as None without);
    ``grid``: the template `coords.Grid`; ``steps``: scaling-and-squaring steps (0: psi_i = id + v_i,
    no integration). The residual is decoded at the template point x, conditioned on subject i's
    features at the coarsely aligned position psi_i(x) (positions detached) and on their group mean
    m(x) = (1/N) sum_j f_j(psi_j(x)). Integration is checkpointed per squaring in training with
    grad (exact recomputation).

    ``factor`` 1 is the 1 mm velocity head (the velocity grid is the template grid); in training
    with grad its integration additionally runs per subject chunk of ``fullres_chunk``, each chunk
    one outer checkpoint around the per-squaring checkpoints. ``fullres_chunk`` is a runtime
    attribute (not part of the config or the state_dict) and unused for factors >= 2.

    Inference-only integration settings (`set_integration`; attributes, not part of the config or
    the state_dict): ``integration_grid`` "coarse" (default, the velocity grid) or "fine" (the
    centred velocity v_i - vbar is upsampled to the template grid with the `sample_features` rule
    and integrated there; u then lives on the template grid, factor 1),
    ``integration_steps`` (None: the checkpoint's ``steps``) and ``velocity_scale`` alpha (1.0:
    as trained; else exp(alpha (v_i - vbar)) forward and exp(-alpha (v_i - vbar)) in `invert`,
    on either grid; only without a residual, since r_i is decoded at the unscaled psi_i(x))."""
    name = "svf_coarse"
    exact_center = False
    has_coarse = True

    def __init__(self, decoder, grid, factor=2, steps=7, residual=True, fullres_chunk=4):
        super().__init__()
        if residual and decoder is None:
            raise ValueError("svf_coarse with a residual needs a point decoder")
        if int(fullres_chunk) < 1:
            raise ValueError("fullres_chunk must be >= 1, got {}".format(fullres_chunk))
        self.fullres_chunk = int(fullres_chunk)
        self.decoder = decoder if residual else None
        self.grid = grid
        self.factor = int(factor)
        self.steps = int(steps)
        self.residual = bool(residual)
        if self.factor < 1 or self.steps < 0:
            raise ValueError("bad svf_coarse factor {} / steps {}".format(factor, steps))
        self.coarse_grid_shape = coarse_shape(grid.shape, self.factor)
        self.coarse_spacing = tuple(self.factor * s for s in grid.spacing)
        self.integration_grid = "coarse"
        self.integration_steps = None
        self.velocity_scale = 1.0

    # ------------------------------------------------------------------ inference integration
    def set_integration(self, grid="coarse", steps=None, velocity_scale=1.0):
        """Inference integration settings: ``grid`` "coarse" (the velocity grid, as trained) or
        "fine" (the template grid), ``steps`` squaring steps (None: the checkpoint's ``steps``),
        ``velocity_scale`` alpha > 0 multiplying the centred velocity before integration (1.0: as
        trained; != 1 is rejected for models with a residual). Cached integrations of other
        settings stay in ``feats.cache`` under their own keys. A rejected call changes nothing."""
        if grid not in ("coarse", "fine"):
            raise ValueError("integration grid must be 'coarse' or 'fine', got {!r}".format(grid))
        if steps is not None and (isinstance(steps, bool) or not isinstance(steps, int) or steps < 0):
            raise ValueError("integration steps must be None or an int >= 0, got {!r}".format(steps))
        if (isinstance(velocity_scale, bool) or not isinstance(velocity_scale, (int, float))
                or not math.isfinite(velocity_scale) or velocity_scale <= 0):
            raise ValueError("velocity scale must be a finite number > 0, got {!r}".format(velocity_scale))
        if float(velocity_scale) != 1.0 and self.residual:
            raise ValueError("velocity scale {!r} is not defined for svf_coarse with a residual: the residual r_i is "
                             "decoded at the unscaled psi_i(x) and trained to complement it, so scaling v alone "
                             "has no defined meaning (use a model without a residual, or scale 1)".format(velocity_scale))
        self.integration_grid = grid
        self.integration_steps = steps
        self.velocity_scale = float(velocity_scale)

    def _scaled(self, v):
        """alpha * v (``v`` itself for alpha 1, no multiply)."""
        return v if self.velocity_scale == 1.0 else v * self.velocity_scale

    def _int_steps(self):
        return self.steps if self.integration_steps is None else int(self.integration_steps)

    def _int_factor(self):
        return self.factor if self.integration_grid == "coarse" else 1

    def _int_spacing(self):
        return self.coarse_spacing if self.integration_grid == "coarse" else tuple(self.grid.spacing)

    def _default_integration(self):
        return self.integration_grid == "coarse" and self.integration_steps is None and self.velocity_scale == 1.0

    def integration_info(self):
        """The inference integration settings (predict.json ``svf_integration``)."""
        return {"grid": self.integration_grid, "steps": self._int_steps(), "checkpoint_steps": self.steps,
                "factor": self.factor}

    def _upsample(self, v):
        """Velocity-grid field [B, 3, X', Y', Z'] -> template grid [B, 3, X, Y, Z] at the voxel
        centres (`sample_features` alignment: coarse voxel q at fine index factor * q, border
        values beyond)."""
        b = int(v.shape[0])
        x = voxel_center_points(self.grid, device=v.device, dtype=v.dtype)
        return sample_features([v], (self.factor,), x, self.grid).transpose(1, 2).reshape((b, 3) + self.grid.shape)

    # ------------------------------------------------------------------ coarse field
    def _velocity(self, feats):
        v = feats.velocity
        if v is None:
            raise ValueError("svf_coarse needs GroupFeatures.velocity (an encoder with a velocity head)")
        if int(feats.velocity_factor) != self.factor or tuple(v.shape[2:]) != self.coarse_grid_shape:
            raise ValueError("velocity {} at factor {} does not match the coarse grid {} at factor {}".format(
                tuple(v.shape), feats.velocity_factor, self.coarse_grid_shape, self.factor))
        return v

    def _vbar(self, feats):
        """Group-mean velocity [1, 3, ...] (float32 sum on the velocity's own device), cached
        under ("vbar", device, grad mode)."""
        v = self._velocity(feats)
        key = ("vbar", v.device, torch.is_grad_enabled())
        if key not in feats.cache:
            feats.cache[key] = SVF.velocity_mean(v)
        return feats.cache[key]

    def _integrate_ckpt(self, v):
        """Per-squaring checkpointed integration of one subject chunk (factor 1 training)."""
        return SVF.integrate_svf(v, self.coarse_spacing, self._int_steps(), checkpoint=True)

    def coarse(self, feats, device, subject_chunk=None):
        """Centred, integrated coarse displacements u [N, 3, X', Y', Z'] (mm, float32 or float64)
        on ``device``, integrated in subject chunks of ``subject_chunk`` (all N if None) and cached
        in ``feats.cache`` under ("u", device, grad mode): one integration per group and grad mode.

        With non-default `set_integration` settings the key is ("u", grid, steps, device, grad
        mode), with a velocity scale != 1 ("u", grid, steps, scale, device, grad mode); "fine"
        returns u on the template grid [N, 3, X, Y, Z] (preallocated, filled per subject chunk)."""
        device = torch.device(device)
        if self._default_integration():
            key = ("u", device, torch.is_grad_enabled())
        elif self.velocity_scale == 1.0:
            key = ("u", self.integration_grid, self._int_steps(), device, torch.is_grad_enabled())
        else:
            key = ("u", self.integration_grid, self._int_steps(), self.velocity_scale, device, torch.is_grad_enabled())
        if key in feats.cache:
            return feats.cache[key]
        v = self._velocity(feats)
        vbar = self._vbar(feats)
        n = int(v.shape[0])
        step = n if subject_chunk is None else int(subject_chunk)
        if step < 1:
            raise ValueError("subject_chunk must be >= 1, got {}".format(subject_chunk))
        ckpt = self.training and torch.is_grad_enabled()
        vb = vbar.to(device)
        if self.factor == 1 and self.integration_grid == "coarse" and ckpt:
            # 1 mm velocity in training: one outer checkpoint per subject chunk of fullres_chunk
            # around the per-squaring checkpointed integration (cascade design 6.2).
            c = self.fullres_chunk
            us = [compat.checkpoint(self._integrate_ckpt, self._scaled(v[s:s + c].to(device) - vb))
                  for s in range(0, n, c)]
            u = us[0] if len(us) == 1 else torch.cat(us, dim=0)
        elif self.integration_grid == "coarse":
            us = [SVF.integrate_svf(self._scaled(v[s:s + step].to(device) - vb), self.coarse_spacing,
                                    self._int_steps(), checkpoint=ckpt) for s in range(0, n, step)]
            u = us[0] if len(us) == 1 else torch.cat(us, dim=0)
        else:
            dt = torch.float64 if v.dtype == torch.float64 else torch.float32
            u = torch.empty((n, 3) + self.grid.shape, dtype=dt, device=device)
            for s in range(0, n, step):
                u[s:s + step] = SVF.integrate_svf(self._upsample(self._scaled(v[s:s + step].to(device) - vb)),
                                                  self.grid.spacing, self._int_steps(), checkpoint=ckpt)
        feats.cache[key] = u
        return u

    # ------------------------------------------------------------------ maps
    def _features_at(self, feats, pos, s, e, dev):
        return sample_features_points([g[s:e].to(dev) for g in feats.grids], feats.factors, pos[s:e], self.grid)

    def forward_parts(self, feats, x_mm, subject_chunk=None):
        dev = x_mm.device
        u = self.coarse(feats, dev, subject_chunk)
        x = x_mm.to(u.dtype)
        fac = (self._int_factor(),)
        if not self.residual:
            maps = x + sample_features([u], fac, x, self.grid)
            return DeformationParts(maps, None, u, self._int_spacing())
        n = int(u.shape[0])
        step = n if subject_chunk is None else int(subject_chunk)
        bounds = [(s, min(s + step, n)) for s in range(0, n, step)]
        with torch.no_grad():  # feature positions psi_i(x), detached (design 4.3)
            pos = x + sample_features([u], fac, x, self.grid)
        x_n = mm_to_norm(x, self.grid)
        if len(bounds) == 1:
            f = self._features_at(feats, pos, 0, n, dev)
            m = (f.sum(0, dtype=_acc_dtype(f)) / n).to(f.dtype)
            r = self.decoder(x_n, f, m)
        else:
            acc = None  # pass 1: sum_j f_j(psi_j(x)) over the chunks; pass 2: decode per chunk
            for s, e in bounds:
                f = self._features_at(feats, pos, s, e, dev)
                part = f.sum(0, dtype=_acc_dtype(f))
                acc = part if acc is None else acc + part
            m = (acc / n).to(f.dtype)
            del f
            r = torch.cat([self.decoder(x_n, self._features_at(feats, pos, s, e, dev), m) for s, e in bounds], dim=0)
        r = r - (r.sum(0, keepdim=True, dtype=_acc_dtype(r)) / n).to(r.dtype)
        y = x + r
        maps = y + sample_features_points([u], fac, y, self.grid)
        return DeformationParts(maps, r, u, self._int_spacing())

    def maps(self, feats, x_mm, subject_chunk=None):
        return self.forward_parts(feats, x_mm, subject_chunk).maps

    # ------------------------------------------------------------------ inverse
    def invert(self, feats, i, fwd_mm, reg_mm, grid, iters=50, tol=1e-4, mask=None):
        """T_i^-1 = (id + r_i)^-1 o exp(-v_i) on ``grid`` (the template grid), under no_grad.

        exp(-v_i) is integrated for subject i only (not cached) with the `set_integration` settings
        and sampled at the voxel centres (with "fine": integrated on the template grid itself);
        the residual ``reg_mm`` [X, Y, Z, 3] is inverted by the fixed point and composed. Without a
        residual (``reg_mm`` None) the inverse is exp(-v_i); with ``steps`` 0 the factorisation
        does not exist and the full ``fwd_mm`` is inverted by the fixed point. Stats: the
        end-to-end residual |e(p) + f(p + e(p))| (``residual_mean_mm``, ``residual_max_mm``,
        ``nonconverged_frac`` over ``mask``), ``iters`` / ``max_step`` / ``converged`` of the
        fixed point (0 / 0.0 / True without one) and ``residual_inverse_iters``."""
        grid = grid if isinstance(grid, Grid) else Grid(tuple(grid))
        if grid.shape != self.grid.shape:
            raise ValueError("invert works on the template grid {}, got {}".format(self.grid.shape, grid.shape))
        with torch.no_grad():
            if self._int_steps() == 0:
                inv, stats = FL.invert_fixed_point(fwd_mm, grid, iters, tol, mask)
                stats["residual_inverse_iters"] = stats["iters"]
                return inv, stats
            dev = fwd_mm.device
            vbar = self._vbar(feats)
            v = self._scaled(self._velocity(feats)[i:i + 1].to(dev) - vbar.to(dev))
            if self.integration_grid == "coarse":
                w = SVF.integrate_svf(-v, self.coarse_spacing, self._int_steps())
                x = voxel_center_points(self.grid, device=dev, dtype=w.dtype)
                w_mm = sample_features([w], (self.factor,), x, self.grid)[0].reshape(grid.shape + (3,)).float()
            else:  # exp(-up(v_i - vbar)) on the template grid, read at the voxel centres directly
                w = SVF.integrate_svf(-self._upsample(v), self.grid.spacing, self._int_steps())
                w_mm = w[0].permute(1, 2, 3, 0).float()
            s = torch.tensor(grid.spacing, dtype=torch.float32, device=dev)
            if reg_mm is None:
                inv_vox = w_mm / s
                fp = {"iters": 0, "max_step": 0.0, "converged": True}
            else:
                e_mm, rstats = FL.invert_fixed_point(reg_mm, grid, iters, tol, mask)
                inv_vox = FL.compose_grid(w_mm / s, e_mm / s)
                fp = {k: rstats[k] for k in ("iters", "max_step", "converged")}
            f = fwd_mm.float() / s
            p = FL._identity_vox(grid.shape, f)
            res = torch.linalg.vector_norm((inv_vox + FL._sample_border(f, p + inv_vox)) * s, dim=-1)
            m = torch.ones(grid.shape, dtype=torch.bool, device=dev) if mask is None else mask.bool().to(dev)
            r = res[m]
            if r.numel():
                stats = {"residual_mean_mm": float(r.mean()), "residual_max_mm": float(r.max()),
                         "nonconverged_frac": float((r > 0.1).float().mean())}
            else:
                stats = {"residual_mean_mm": float("nan"), "residual_max_mm": float("nan"),
                         "nonconverged_frac": float("nan")}
            stats.update(fp)
            stats["residual_inverse_iters"] = fp["iters"]
            return inv_vox * s, stats


DEFORMATION_MODELS = {"centered_disp": CenteredDisplacement, "svf_coarse": SVFCoarse}
