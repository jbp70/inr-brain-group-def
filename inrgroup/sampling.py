"""Template-space point sampling (design 4.6): label one-hot sampler and patch lattices."""
import numpy as np
import torch

from inrgroup.coords import mm_to_vox

_CORNERS = [(dx, dy, dz) for dx in (0, 1) for dy in (0, 1) for dz in (0, 1)]


def sample_labels_onehot(labels, pts, grid, n_classes=19):
    """Trilinear interpolation of the one-hot labels at ``pts`` without building the one-hot.

    ``labels``: integer volume [N, X, Y, Z] (uint8, values < n_classes); ``pts``: [N, K, 3]
    centered mm on ``grid``. Returns [N, K, n_classes] in the points' dtype (float32): the 8
    corner labels are gathered from the flattened volume and scatter their trilinear weights
    into their class; corners outside [0, n - 1] contribute nothing (= grid_sample of the
    one-hot volume with zero padding). The gradient w.r.t. ``pts`` flows through the weights."""
    if tuple(labels.shape[1:]) != grid.shape:
        raise ValueError("label shape {} does not match the grid {}".format(tuple(labels.shape[1:]), grid.shape))
    n, k = pts.shape[0], pts.shape[1]
    v = mm_to_vox(pts, grid)
    base = torch.floor(v.detach())
    t = v - base                                   # in [0, 1), carries the gradient
    i0 = base.long()
    sx, sy, sz = grid.shape
    flat_lab = labels.reshape(n, -1)
    idx, wts = [], []
    for corner in _CORNERS:
        ix = i0[..., 0] + corner[0]
        iy = i0[..., 1] + corner[1]
        iz = i0[..., 2] + corner[2]
        valid = (ix >= 0) & (ix < sx) & (iy >= 0) & (iy < sy) & (iz >= 0) & (iz < sz)
        w = None
        for a in range(3):
            wa = t[..., a] if corner[a] else 1.0 - t[..., a]
            w = wa if w is None else w * wa
        flat = torch.where(valid, (ix * sy + iy) * sz + iz, torch.zeros_like(ix))
        lab = torch.gather(flat_lab, 1, flat).long()
        idx.append(lab)
        wts.append(w * valid.to(w.dtype))
    idx = torch.stack(idx, dim=-1)                 # [N, K, 8]
    wts = torch.stack(wts, dim=-1)
    out = torch.zeros((n, k, int(n_classes)), dtype=pts.dtype, device=pts.device)
    return out.scatter_add(-1, idx, wts)


def _step_seed(seed, step):
    return int(np.random.SeedSequence([int(seed), int(step)]).generate_state(1, dtype=np.uint64)[0]) >> 1  # Python int shift: numpy 1.26 rejects uint64 >> int


class PatchSampler:
    """Axis-aligned k^3 point lattices (patches) in template space, deterministic per (seed, step).

    ``grid``: the template `Grid`; ``n_patches`` P; ``patch_size`` k; ``patch_spacing`` lattice
    spacing h (mm); ``fg_mask``: optional bool [X, Y, Z] (numpy or tensor); a fraction
    ``fg_fraction`` of the centers is drawn uniformly (with replacement) from its voxels, the
    rest uniformly in the grid box. Every center gets a U[-0.5, 0.5) mm jitter per axis and is
    clamped so the whole patch lies inside [-(n - 1)/2 s, +(n - 1)/2 s]."""

    def __init__(self, grid, n_patches, patch_size, patch_spacing=1.0, fg_mask=None, fg_fraction=0.9, seed=0):
        self.grid = grid
        self.n_patches = int(n_patches)
        self.patch_size = int(patch_size)
        self.patch_spacing = float(patch_spacing)
        self.fg_fraction = float(fg_fraction)
        self.seed = int(seed)
        if self.n_patches < 1 or self.patch_size < 1 or self.patch_spacing <= 0:
            raise ValueError("invalid patch sampler settings")
        if not 0.0 <= self.fg_fraction <= 1.0:
            raise ValueError("fg_fraction must be in [0, 1], got {}".format(fg_fraction))
        self.half = torch.tensor(grid.half_extent_mm(), dtype=torch.float64)
        self.radius = (self.patch_size - 1) / 2.0 * self.patch_spacing
        if bool((self.half < self.radius).any()):
            raise ValueError("patch of {} x {} mm does not fit the grid {}".format(
                self.patch_size, self.patch_spacing, grid.shape))
        r = (torch.arange(self.patch_size, dtype=torch.float64) - (self.patch_size - 1) / 2.0) * self.patch_spacing
        self.offsets = torch.stack(torch.meshgrid(r, r, r, indexing="ij"), dim=-1).reshape(-1, 3)
        self.fg_mm = None
        if fg_mask is not None:
            mask = fg_mask.detach().cpu().numpy() if torch.is_tensor(fg_mask) else np.asarray(fg_mask)
            mask = mask.astype(bool)
            if tuple(mask.shape) != grid.shape:
                raise ValueError("fg_mask shape {} does not match the grid {}".format(mask.shape, grid.shape))
            vox = torch.from_numpy(np.argwhere(mask).astype(np.float64))
            if vox.shape[0] == 0:
                raise ValueError("fg_mask has no foreground voxel")
            self.fg_mm = (vox - torch.tensor(grid.center(), dtype=torch.float64)) * torch.tensor(
                grid.spacing, dtype=torch.float64)

    @property
    def patch_shape(self):
        k = self.patch_size
        return (self.n_patches, k, k, k)

    def sample(self, step, flip_axes=(False, False, False), device=None):
        """(x [P * k^3, 3] float32 mm on ``device``, patch_shape (P, k, k, k)).

        Points are ordered [P, k, k, k] in C order and every lattice axis increases with its
        world axis. ``flip_axes``: for a group flipped along axis a the template is mirrored,
        x_a -> -x_a; the patch centers are negated on those axes, which gives the point-wise
        negation of the unflipped sample with the lattice index reversed along the flipped
        axes (same point set, lattice still increasing, so finite differences need no sign)."""
        gen = torch.Generator().manual_seed(_step_seed(self.seed, step))
        p = self.n_patches
        n_fg = int(round(self.fg_fraction * p)) if self.fg_mm is not None else 0
        centers = []
        if n_fg > 0:
            pick = torch.randint(self.fg_mm.shape[0], (n_fg,), generator=gen)
            centers.append(self.fg_mm[pick])
        if p - n_fg > 0:
            u = torch.rand((p - n_fg, 3), generator=gen, dtype=torch.float64)
            centers.append((2.0 * u - 1.0) * self.half)
        c = torch.cat(centers, dim=0)
        c = c + torch.rand((p, 3), generator=gen, dtype=torch.float64) - 0.5
        lim = self.half - self.radius
        c = torch.maximum(torch.minimum(c, lim), -lim)
        sign = torch.tensor([-1.0 if f else 1.0 for f in flip_axes], dtype=torch.float64)
        x = (c * sign)[:, None, :] + self.offsets[None]
        return x.reshape(-1, 3).to(device=device, dtype=torch.float32), self.patch_shape
