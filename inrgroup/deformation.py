"""Deformation models: template points -> every subject's image space for one group (design 4.4).

Losses, regularisers, validation and export only call `DeformationModel.maps` (and d = maps - x),
so deformation variants are drop-in replacements selected by `ModelConfig.deformation` through
the `DEFORMATION_MODELS` registry.

Implemented:
* ``centered_disp`` (model a, `CenteredDisplacement`): T_i(x) = x + d_i(x) with
  d_i(x) = u_i(x) - (1/N) sum_j u_j(x), all u_j decoded at the same template points, so
  sum_i d_i(x) = 0 exactly at every point.

Planned variants (not implemented) and how they plug in:
* ``svf_coarse`` (b): the encoder additionally outputs a coarse stationary velocity grid per
  subject (centered over the group). The model overrides `maps` with: integrate the velocity on
  the coarse grid (scaling and squaring), sample the resulting displacement at x, and compose it
  with a small INR residual decoded at the warped points. ``exact_center`` would be False
  (the velocities, not the maps, are centered).
* ``svf_points`` (c): the decoder predicts a velocity v_i(y) at arbitrary points; `maps`
  integrates the points with explicit Euler steps y <- y + v_i(y) / n_steps, decoding at the
  moving points (centered velocities per step). ``exact_center`` False.
Both register a class here and keep the `maps(feats, x_mm, subject_chunk)` signature.
"""
import torch
import torch.nn as nn

from .coords import mm_to_norm, sample_features


class DeformationModel(nn.Module):
    """Maps template-space points to every subject's image space for one group."""
    name = None           # registry key, stored in the checkpoint config
    exact_center = False  # True if sum_i d_i(x) = 0 holds exactly at every point

    def maps(self, feats, x_mm, subject_chunk=None):
        """x_mm [K, 3] template points -> T_i(x) [N, K, 3] in centered mm (template -> image i)."""
        raise NotImplementedError

    def displacements(self, feats, x_mm, subject_chunk=None):
        """d_i(x) = T_i(x) - x, [N, K, 3] mm."""
        return self.maps(feats, x_mm, subject_chunk) - x_mm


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


DEFORMATION_MODELS = {"centered_disp": CenteredDisplacement}
