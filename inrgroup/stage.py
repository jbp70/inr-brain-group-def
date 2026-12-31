"""Correspondence-aware implicit group stage for svf_coarse models without a residual
(implicit-group-stage design 3-5, 11.1).

A coarse diffeomorphic model (single pass or the recursive cascade) gives per subject the coarse map
phi_i = T1_i o ... o TK_i, T_k,i(z) = z + u_k,i(z), with u_k the centred, integrated coarse displacement
of pass k. The stage refines it with a group-conditioned neural velocity field:

  m(x)   = (1/N) sum_j f_j(a_j(x))                    context "aligned" (a_j: the lookup positions, detached)
         = (1/N) sum_j f_j(x)                          context "same_voxel" (GroupBlock-style)
         = no columns                                  context "none"
  w~_i(x) = decoder(gamma(x_n), f_i(a_i(x)), m(x)),   w_i = w~_i - (1/N) sum_j w~_j  (exact centring)
  T_i = phi_i o exp(w_i),                              T_i^-1 = exp(-w_i) o phi_i^-1

f_j are the encoder feature heads of subject j (`GroupFeatures.grids`) of the feature pass p, sampled with the
`coords.sample_features_points` rule: pass 1 (ModelConfig ``stage_features`` "pass1", the default) or, in a
recursive cascade, pass 2 ("pass2", stage-pass2-features design 3.1). Pass p encodes the moved images of passes
1..p-1, so its features are read at the lookup positions a_j = T_p,j o ... o T_K,j (x) (detached): phi_j(x) for
pass 1, T_2,j(x) for pass 2 of a K 2 cascade, the same anatomical point in both cases. exp(w) is integrated by
scaling and squaring with ``stage_steps``
squarings: in training on enlarged, voxel-aligned patch lattices (`lattice_exp`, inner points kept),
in dense evaluation on the template grid (`StageFields.pair`, `recenter.exp_pair`). Both paths decode
with the one formula `ImplicitStage._decode`. With the inverse stage fold term on (stage-inverse-fold
design 3.1), training also integrates exp(-w) on the same lattices from the same decoded w
(`inner_lattice_maps`, `ImplicitStage.train_maps_pair`); the composed stage fold term
(stage-composed-fold design 5, `inrgroup.stagefold`) reads both maps on the whole enlarged lattices
(`enlarged_lattice_maps`, `ImplicitStage.train_maps_enlarged`).

Conventions: points and displacements in centred mm (`coords`); lattice fields [B, 3, k', k', k']
with lattice axis a = world axis a (the `sampling.PatchSampler` order); dense fields [X, Y, Z, 3].
This module imports only compat, coords, decoders, fields, recenter and svf (model imports it)."""
import logging
import math
import time
from dataclasses import asdict, dataclass, fields
from typing import Optional

import torch
import torch.nn as nn

from . import compat
from . import fields as FL
from . import recenter as RC
from . import svf as SVF
from .coords import mm_to_norm, sample_features, sample_features_points
from .decoders import build_decoder

STAGE_CONTEXTS = ("aligned", "same_voxel", "none")
STAGE_TRAIN_MODES = ("stage", "all")
STAGE_FEATURES = ("pass1", "pass2")             # ModelConfig stage_features (stage-pass2-features design 4.1)
FEATURE_PASS = {"pass1": 1, "pass2": 2}         # the encoder pass whose feature heads the stage reads
DEFAULT_MARGIN = 3              # lattice enlargement E (lattice steps per side), design 4.4
MAX_MARGIN = 8
STAGE_DENSE_ROWS = 2 ** 21      # decoder rows per call in the dense sweeps (5.1)
STAGE_VAL_PATCHES = 32          # lattices of the validation stage keys (5.2)
STAGE_VAL_PATCH_SIZE = 11
TRAINABLE_PREFIXES = ("encoder.heads.", "stage.")   # parameters that train in mode "stage" (4.3)

log = logging.getLogger("inrgroup.stage")


def _acc_dtype(t):
    return torch.float64 if t.dtype == torch.float64 else torch.float32


def _is_int(v):
    return isinstance(v, int) and not isinstance(v, bool)


def _sync(device):
    if torch.device(device).type == "cuda":
        torch.cuda.synchronize(device)


def unsupported_message(cfg, what):
    """"<what> does not support implicit-stage models yet (ModelConfig implicit_stage true)" for a
    config with ``implicit_stage``, else None (design 8.4). Callers exit 2 (or raise) with it."""
    if getattr(cfg, "implicit_stage", False):
        return "{} does not support implicit-stage models yet (ModelConfig implicit_stage true)".format(what)
    return None


# ------------------------------------------------------------------ training settings
@dataclass
class StageTrainConfig:
    """Stage training settings stored in every stage checkpoint (``ck["stage"]``, design 6.2).

    ``train``: "stage" (coarse model frozen; only the feature heads and the stage decoder train) or
    "all" (joint); ``margin``: lattice enlargement E in [1, MAX_MARGIN] lattice steps per side;
    ``chunk``: subjects per checkpointed decode / aligned-field chunk (a memory knob)."""
    train: str = "stage"
    margin: int = DEFAULT_MARGIN
    chunk: int = 1

    def to_dict(self):
        return asdict(self)

    @classmethod
    def from_dict(cls, d):
        known = {f.name for f in fields(cls)}
        unknown = sorted(set(d) - known)
        if unknown:
            raise ValueError("unknown StageTrainConfig keys: {}".format(unknown))
        cfg = cls(**d)
        cfg.validate()
        return cfg

    def validate(self):
        """Raise ValueError for an inconsistent configuration."""
        def need(cond, msg):
            if not cond:
                raise ValueError("StageTrainConfig: " + msg)
        need(self.train in STAGE_TRAIN_MODES, "train must be one of {}, got {!r}".format(STAGE_TRAIN_MODES, self.train))
        need(_is_int(self.margin) and 1 <= self.margin <= MAX_MARGIN,
             "margin must be an int in [1, {}], got {!r}".format(MAX_MARGIN, self.margin))
        need(_is_int(self.chunk) and self.chunk >= 1, "chunk must be an int >= 1, got {!r}".format(self.chunk))


# ------------------------------------------------------------------ coarse maps and integration
def chain_points_from(us, factor, y, grid):
    """phi_i(y_i) = T1_i o ... o TK_i at per-subject points y [N, L, 3] mm (design 3.1): z = y, then
    z = z + u_j(z) for j = K .. 1, ``us`` the coarse displacements [N, 3, X', Y', Z'] (mm) of passes
    1..K at grid ``factor`` (1 for fields on the template grid). y is cast to ``us[-1].dtype``.
    At shared points (y = x[None].expand(N, -1, -1)) this gives `cascade.chain_points`' values."""
    z = y.to(us[-1].dtype)
    for j in range(len(us) - 1, -1, -1):
        z = z + sample_features_points([us[j]], (int(factor),), z, grid)
    return z


def lattice_exp(w, h, steps, checkpoint=False):
    """exp(w) on a batch of lattices by scaling and squaring: w [B, 3, k', k', k'] mm on lattices of
    spacing ``h`` mm -> (s [B, 3, k', k', k'] mm, the displacement of exp(w), and reach [B] mm, detached).

    The rule of `svf.integrate_svf` on every lattice (autocast off, float32 with float64 kept,
    u = w / h / 2^T, T squarings u <- u + u o (id + u) with trilinear sampling and border clamping at
    the lattice boundary; with ``checkpoint`` and grad enabled every squaring is checkpointed).
    reach_b = h x sum over the T squaring inputs u_k of max over the lattice nodes of max_a |u_k,a|
    (design 4.4): the integration of a node can read values at most that far away."""
    steps = int(steps)
    if steps < 1:
        raise ValueError("lattice_exp needs steps >= 1, got {}".format(steps))
    if w.dim() != 5 or w.shape[1] != 3:
        raise ValueError("lattice velocity must be [B, 3, k, k, k], got {}".format(tuple(w.shape)))
    h = float(h)
    if not h > 0:
        raise ValueError("lattice spacing must be > 0, got {}".format(h))
    with compat.autocast(False, device_type=w.device.type):
        v = w if w.dtype in (torch.float32, torch.float64) else w.float()
        s = torch.tensor((h, h, h), dtype=v.dtype, device=v.device).view(1, 3, 1, 1, 1)
        shape = tuple(v.shape[2:])
        half = torch.tensor([(m - 1) / 2.0 if m > 1 else 1.0 for m in shape], dtype=v.dtype, device=v.device)
        axes = [torch.arange(m, dtype=v.dtype, device=v.device) for m in shape]
        base = (torch.stack(torch.meshgrid(*axes, indexing="ij"), dim=-1) / half - 1.0)[None]
        u = v / s / float(2 ** steps)
        use_ckpt = bool(checkpoint) and torch.is_grad_enabled()
        reach = torch.zeros((int(v.shape[0]),), dtype=v.dtype, device=v.device)
        for _ in range(steps):
            with torch.no_grad():
                reach = reach + u.detach().abs().amax(dim=(1, 2, 3, 4))
            u = compat.checkpoint(SVF._square, u, base, half) if use_ckpt else SVF._square(u, base, half)
        return u * s, reach * h


def enlarged_lattice_maps(w, enl_shape, h, steps, inverse=False):
    """Stage maps on the whole enlarged lattices (stage-composed-fold design 6): ``w`` [N, P k'^3, 3] mm the
    centred stage velocity on the enlarged lattices (the order of `PatchSampler.sample_stage`'s x_enl),
    ``enl_shape`` (P, k', k', k'), lattice spacing ``h`` mm, ``steps`` squarings. Returns (s_enl, e_enl,
    reach_s, reach_e): s_enl = exp(w) - id [N P, 3, k', k', k'] mm (`lattice_exp` of w reshaped to
    [N P, 3, k', k', k'], row = subject x P + lattice, per-squaring checkpoints), e_enl = exp(-w) - id from
    `lattice_exp(-wl)` on the same lattices with the same rule (None unless ``inverse``), reach_s / reach_e
    [N P] mm (detached; reach_e None unless ``inverse``). The forward call is the same with and without
    ``inverse`` and runs first."""
    p, k2 = int(enl_shape[0]), int(enl_shape[1])
    n = int(w.shape[0])
    wl = w.reshape(n * p, k2, k2, k2, 3).permute(0, 4, 1, 2, 3)
    s_enl, reach_s = lattice_exp(wl, h, steps, checkpoint=True)
    e_enl = reach_e = None
    if inverse:
        e_enl, reach_e = lattice_exp(-wl, h, steps, checkpoint=True)
    return s_enl, e_enl, reach_s, reach_e


def crop_inner(f_enl, n, patch_shape, enl_shape):
    """The inner points of enlarged lattice maps f_enl [N P, 3, k', k', k'] -> [N, P k^3, 3] in the order of
    `PatchSampler.sample_stage`'s x (the inner k^3 block of every lattice, C order)."""
    p, k = int(patch_shape[0]), int(patch_shape[1])
    e_m = (int(enl_shape[1]) - k) // 2
    return f_enl[:, :, e_m:e_m + k, e_m:e_m + k, e_m:e_m + k].permute(0, 2, 3, 4, 1).reshape(int(n), p * k ** 3, 3)


def inner_lattice_maps(w, patch_shape, enl_shape, h, steps, inverse=False):
    """Stage maps at the inner lattice points (implicit-group-stage design 4.2; stage-inverse-fold design 3.1).

    ``w`` [N, P k'^3, 3] mm: the centred stage velocity on the enlarged lattices (the order of
    `PatchSampler.sample_stage`'s x_enl); ``patch_shape`` (P, k, k, k), ``enl_shape`` (P, k', k', k'),
    lattice spacing ``h`` mm, ``steps`` squarings. Returns (s, e, reach_s, reach_e): s = exp(w) - id
    [N, P k^3, 3] mm at the inner points in the order of x (`lattice_exp` of w reshaped to
    [N P, 3, k', k', k'], per-squaring checkpoints), e = exp(-w) - id from `lattice_exp(-wl)` on the same
    lattices with the same rule (None unless ``inverse``), reach_s / reach_e [N P] mm (detached; reach_e
    None unless ``inverse``). The forward call is the same with and without ``inverse``
    (`enlarged_lattice_maps` + `crop_inner`)."""
    n = int(w.shape[0])
    s_enl, e_enl, reach_s, reach_e = enlarged_lattice_maps(w, enl_shape, h, steps, inverse=inverse)
    s = crop_inner(s_enl, n, patch_shape, enl_shape)
    e = None if e_enl is None else crop_inner(e_enl, n, patch_shape, enl_shape)
    return s, e, reach_s, reach_e


def compose_forward(s, parts, grid):
    """Final dense forward displacement of one subject in training's association (design 5.1 step 4):
    c = s, then c = compose_mm(c, d) for d in reversed(parts), with ``parts`` = [d_1, ..., d_K] the
    per-pass dense coarse displacements [X, Y, Z, 3] mm (single pass [d]): compose_mm(s, d) for K 1,
    compose_mm(compose_mm(s, d_2), d_1) for K 2. Returns [X, Y, Z, 3] float32 mm."""
    c = s
    for d in reversed(list(parts)):
        c = RC.compose_mm(c, d, grid)
    return c


# ------------------------------------------------------------------ aligned group field
def train_aligned_field(gviews, aviews, factors, grid, n):
    """m = (1/n) sum_j f_j(a_j(x)) [L, C] in training (design 4.2): ``gviews`` per feature level the
    tuple of subject-chunk views (`torch.split`), ``aviews`` the matching chunks of the lookup positions
    [c, L, 3] mm. Each chunk's sum over its subjects (float32, float64 kept) runs through one
    `compat.checkpoint` while grad is enabled; the chunk sums are added and divided by n."""
    factors = tuple(int(f) for f in factors)

    def chunk_sum(*args):
        f = sample_features_points(list(args[:-1]), factors, args[-1], grid)
        return f.sum(0, dtype=_acc_dtype(f))

    grad = torch.is_grad_enabled()
    acc = None
    dtype = None
    for c in range(len(aviews)):
        args = [gv[c] for gv in gviews] + [aviews[c]]
        part = compat.checkpoint(chunk_sum, *args) if grad else chunk_sum(*args)
        dtype = gviews[0][c].dtype
        acc = part if acc is None else acc + part
    return (acc / int(n)).to(dtype)


def dense_aligned_field(feats1, coarse, grid, device, subject_chunk=None, point_chunk=131072):
    """m [V, C] on ``device`` at every voxel centre of ``grid`` (V = X Y Z, C order; design 5.1 sweep 1):
    m(x) = (1/N) sum_j f_j(x + coarse_j(x)), ``feats1`` the feature pass's `GroupFeatures` and ``coarse``
    [N, X, Y, Z, 3] mm its lookup displacements at the voxel centres (`ImplicitStage.lookup_displacements`;
    pass 1: the final coarse forward displacements), host or device. Subject chunks outermost (their feature grids
    moved to ``device`` once per chunk), point chunks from `fields.grid_points` (float32 voxel centres
    cast to the grid dtype); float32 sums (float64 kept). No grad."""
    device = torch.device(device)
    n = feats1.n_subjects
    sc = n if subject_chunk is None else int(subject_chunk)
    if sc < 1:
        raise ValueError("subject_chunk must be >= 1, got {}".format(subject_chunk))
    dtype = feats1.grids[0].dtype
    v_total = grid.shape[0] * grid.shape[1] * grid.shape[2]
    flat = coarse.reshape(n, v_total, 3)
    width = sum(int(g.shape[1]) for g in feats1.grids)
    acc_dtype = torch.float64 if dtype == torch.float64 else torch.float32
    with torch.no_grad():
        m_sum = torch.zeros((v_total, width), dtype=acc_dtype, device=device)
        for s in range(0, n, sc):
            e = min(s + sc, n)
            grids_c = [g[s:e].to(device) for g in feats1.grids]
            for start, x in FL.grid_points(grid, point_chunk, device=device):
                x = x.to(dtype)
                stop = start + x.shape[0]
                a = x[None] + flat[s:e, start:stop].to(device=device, dtype=dtype)
                f = sample_features_points(grids_c, feats1.factors, a, grid)
                m_sum[start:stop] += f.sum(0, dtype=acc_dtype)
            del grids_c
        return (m_sum / n).to(dtype)


# ------------------------------------------------------------------ dense stage fields
class StageFields:
    """Dense stage fields after sweeps 1-2 of design 5.1.

    ``w_tilde`` [N, V, 3] the uncentred decoder output at the voxel centres (parameter dtype, on the
    ``out_device`` of `ImplicitStage.dense_fields`), ``w_sum`` [V, 3] its sum over the subjects
    (float32, float64 kept; on ``device``); ``n``, ``grid``, ``steps`` (squarings of exp(w)),
    ``device``; ``timing`` {aligned_field_s, decode_s}, ``rows`` (decoder rows), ``nonfinite``
    (non-finite entries of w~)."""

    def __init__(self, w_tilde, w_sum, n, grid, steps, device, timing, rows, nonfinite):
        self.w_tilde = w_tilde
        self.w_sum = w_sum
        self.n = int(n)
        self.grid = grid
        self.steps = int(steps)
        self.device = torch.device(device)
        self.timing = timing
        self.rows = int(rows)
        self.nonfinite = int(nonfinite)

    def velocity(self, i):
        """The centred stage velocity w_i = w~_i - w_sum / N [X, Y, Z, 3] mm on ``device``."""
        w = self.w_tilde[int(i)].to(self.device)
        return (w - (self.w_sum / self.n).to(w.dtype)).reshape(tuple(self.grid.shape) + (3,))

    def pair(self, i):
        """(s_i, e_i) [X, Y, Z, 3] float32 mm on ``device``: the displacements of exp(+w_i) and exp(-w_i)
        (`recenter.exp_pair`, ``steps`` squarings on the template grid, border clamping)."""
        e, s = RC.exp_pair(self.velocity(i), self.grid, self.steps)
        return s, e


# ------------------------------------------------------------------ the stage module
class ImplicitStage(nn.Module):
    """The stage decoder and its two evaluation paths (training lattices, dense grid).

    ``cfg``: the `model.ModelConfig` (``implicit_stage`` true): the decoder is
    `decoders.build_decoder(cfg.decoder, cfg.stage_cond_dim, ...)` with the model's decoder settings and
    a zero output layer (w = 0, T_i = phi_i at initialisation); ``context`` = cfg.stage_context,
    ``steps`` = cfg.stage_steps, ``factors`` = cfg.feature_scales, ``feature_pass`` p =
    FEATURE_PASS[cfg.stage_features] (the encoder pass whose feature heads it reads; the features of
    pass p are looked up at T_p o ... o T_K (x)); ``grid`` the template `coords.Grid` (isotropic spacing
    h = the lattice spacing)."""

    def __init__(self, cfg, grid):
        super().__init__()
        if cfg.decoder == "fourier":
            kw = dict(hidden=cfg.hidden, layers=cfg.layers, n_freqs=cfg.n_freqs)
        else:
            kw = dict(hidden=cfg.hidden, layers=cfg.layers, omega0=cfg.omega0)
        self.decoder = build_decoder(cfg.decoder, cfg.stage_cond_dim, **kw)
        self.decoder.ckpt_chunk = None
        self.context = str(cfg.stage_context)
        self.steps = int(cfg.stage_steps)
        self.factors = tuple(int(f) for f in cfg.feature_scales)
        self.feature_pass = FEATURE_PASS[cfg.stage_features]
        self.grid = grid

    def _param_dtype(self):
        return next(self.decoder.parameters()).dtype

    def _check_feats(self, feats1):
        if not feats1.grids or tuple(feats1.factors) != self.factors:
            raise ValueError("the stage needs the pass-{} feature grids at factors {}, got {}".format(
                self.feature_pass, self.factors, tuple(feats1.factors)))

    def lookup_displacements(self, composed, parts, device=None):
        """The lookup displacements of the feature pass p at the voxel centres [N, X, Y, Z, 3] mm
        (stage-pass2-features design 5.2, 5.3): the displacement of T_p o ... o T_K. ``composed``: the final
        coarse forward displacements (all passes), ``parts``: the per-pass dense coarse fields [d_1, ..., d_K]
        (each [N, X, Y, Z, 3]; None is allowed for p = 1). p = 1 returns ``composed`` itself, p = K returns
        ``parts[-1]`` itself (no copy); 2 <= p < K returns a new tensor on ``parts[-1]``'s device with, per
        subject, `compose_forward`(d_K, [d_p, ..., d_(K-1)]) computed on ``device`` (default: the parts'
        device), the exact association of `cascade.CascadeRuntime.dense_fields`. ValueError for p > K or
        ``parts`` None with p > 1."""
        p = self.feature_pass
        if p == 1:
            return composed
        if parts is None:
            raise ValueError("stage_features pass{} needs the per-pass coarse fields (parts) for its lookup "
                             "positions".format(p))
        k = len(parts)
        if p > k:
            raise ValueError("stage_features pass{} reads pass {} of the coarse chain, got {} coarse pass{}".format(
                p, p, k, "" if k == 1 else "es"))
        if p == k:
            return parts[-1]
        last = parts[-1]
        dev = torch.device(device) if device is not None else last.device
        out = torch.empty_like(last)
        for i in range(int(last.shape[0])):
            out[i] = compose_forward(last[i].to(dev), [d[i].to(dev) for d in parts[p - 1:-1]], self.grid).to(
                out.device)
        return out

    def _decode(self, grids_c, a_c, m, x_n):
        """w~ [c, L, 3] = decoder(x_n [L, 3], f(a_c) [c, L, C], m [L, Cm]): subject features sampled at
        the lookup positions a_c [c, L, 3] mm; the one decode formula of both paths."""
        return self.decoder(x_n, sample_features_points(list(grids_c), self.factors, a_c, self.grid), m)

    def _decode_args(self, *args):
        return self._decode(args[:-3], args[-3], args[-2], args[-1])

    # -------------------------------------------------------------- training lattices
    def lattice_velocity(self, feats1, us, factor, x_enl, chunk):
        """(w~, w) [N, L, 3] mm at the shared points x_enl [L, 3] mm (design 4.2): ``feats1`` the feature
        pass's `GroupFeatures`, ``us`` the coarse displacements of passes 1..K; lookup positions
        a = T_p o ... o T_K (x_enl) (`chain_points_from` over us[p - 1:], under no_grad; phi(x_enl) for
        p = 1), subject-chunk views made once with `torch.split` (per feature level and for a) and shared by
        the aligned-field sweep and the decode, each decode chunk one `compat.checkpoint` while grad is
        enabled, w = w~ - (1/N) sum_j w~_j. ValueError if ``us`` has fewer than p passes."""
        p = self.feature_pass
        if p > 1 and len(us) < p:
            raise ValueError("stage_features pass{} reads pass {} of the coarse chain, got {} coarse pass{}".format(
                p, p, len(us), "" if len(us) == 1 else "es"))
        self._check_feats(feats1)
        if not _is_int(chunk) or chunk < 1:
            raise ValueError("stage chunk must be an int >= 1, got {!r}".format(chunk))
        n = feats1.n_subjects
        x_enl = x_enl.to(us[-1].dtype)
        with torch.no_grad():
            a = chain_points_from(us[p - 1:], factor, x_enl[None].expand(n, -1, -1), self.grid)
        gviews = [torch.split(g, chunk, dim=0) for g in feats1.grids]
        aviews = torch.split(a, chunk, dim=0)
        if self.context == "aligned":
            m = train_aligned_field(gviews, aviews, self.factors, self.grid, n)
        elif self.context == "same_voxel":
            m = sample_features(feats1.means, self.factors, x_enl, self.grid)[0]
        else:
            m = x_enl.new_zeros((int(x_enl.shape[0]), 0))
        x_n = mm_to_norm(x_enl, self.grid)
        grad = torch.is_grad_enabled()
        outs = []
        for c in range(len(aviews)):
            args = [gv[c] for gv in gviews] + [aviews[c], m, x_n]
            outs.append(compat.checkpoint(self._decode_args, *args) if grad else self._decode_args(*args))
        w_t = torch.cat(outs, dim=0)
        w = w_t - (w_t.sum(0, keepdim=True, dtype=_acc_dtype(w_t)) / n).to(w_t.dtype)
        return w_t, w

    def train_maps(self, feats1, us, factor, x, x_enl, patch_shape, enl_shape, chunk):
        """Stage displacement s = exp(w) - id [N, P k^3, 3] mm at the inner lattice points x [P k^3, 3]
        (in the order of x) and the logged stats (design 4.2, 4.7).

        ``x_enl`` [P k'^3, 3] the enlarged lattices (`PatchSampler.sample_stage`), k' = k + 2E;
        w is decoded on them, reshaped to [N P, 3, k', k', k'] and integrated by `lattice_exp`
        (per-squaring checkpoints) with the grid spacing h (`inner_lattice_maps`). Stats on detached
        tensors: stage_disp_mm (mean |s|), stage_w_max_mm (max |w|), stage_reach_mm (max reach),
        stage_reach_over_frac (share of (subject, lattice) pairs with reach > E h), stage_nonfinite
        (non-finite entries of w)."""
        s, _, stats, _, _ = self._train_lattice_maps(feats1, us, factor, x, x_enl, patch_shape, enl_shape, chunk,
                                                     False, False)
        return s, stats

    def train_maps_pair(self, feats1, us, factor, x, x_enl, patch_shape, enl_shape, chunk):
        """(s, e, stats) for the inverse stage fold term (stage-inverse-fold design 3.1): `train_maps`' s
        and stats (same ops, same values) plus e = exp(-w) - id [N, P k^3, 3] mm at the same inner points,
        integrated from the same decoded w on the same lattices (`inner_lattice_maps` with ``inverse``;
        one decode). Stats add stage_inv_reach_mm (max reach of the exp(-w) integration) and
        stage_inv_reach_over_frac (share of (subject, lattice) pairs whose inverse reach exceeds E h)."""
        s, e, stats, _, _ = self._train_lattice_maps(feats1, us, factor, x, x_enl, patch_shape, enl_shape, chunk,
                                                     True, False)
        return s, e, stats

    def train_maps_enlarged(self, feats1, us, factor, x, x_enl, patch_shape, enl_shape, chunk):
        """(s, e, stats, s_enl, e_enl) for the composed stage fold term (stage-composed-fold design 5):
        `train_maps_pair`' s, e and stats (same ops, same values; exp(-w) integrated, the 2 inverse reach
        stats) plus the whole enlarged lattice maps s_enl = exp(w) - id and e_enl = exp(-w) - id
        [N P, 3, k', k', k'] mm (`enlarged_lattice_maps`, row = subject x P + lattice; one decode)."""
        return self._train_lattice_maps(feats1, us, factor, x, x_enl, patch_shape, enl_shape, chunk, True, True)

    def _train_lattice_maps(self, feats1, us, factor, x, x_enl, patch_shape, enl_shape, chunk, inverse, enlarged):
        p, k = int(patch_shape[0]), int(patch_shape[1])
        k2 = int(enl_shape[1])
        if int(enl_shape[0]) != p or k2 < k or (k2 - k) % 2:
            raise ValueError("enlarged lattices {} do not match the patches {}".format(tuple(enl_shape),
                                                                                       tuple(patch_shape)))
        if int(x.shape[0]) != p * k ** 3 or int(x_enl.shape[0]) != p * k2 ** 3:
            raise ValueError("lattice points {} / {} do not match the shapes {} / {}".format(
                tuple(x.shape), tuple(x_enl.shape), tuple(patch_shape), tuple(enl_shape)))
        e_m = (k2 - k) // 2
        h = float(self.grid.spacing[0])
        _, w = self.lattice_velocity(feats1, us, factor, x_enl, chunk)
        n = int(w.shape[0])
        s_enl, e_enl, reach, reach_e = enlarged_lattice_maps(w, enl_shape, h, self.steps, inverse=inverse)
        s = crop_inner(s_enl, n, patch_shape, enl_shape)
        e = None if e_enl is None else crop_inner(e_enl, n, patch_shape, enl_shape)
        if not enlarged:                # the weight-0 paths keep only the inner crops (as before)
            s_enl = e_enl = None
        with torch.no_grad():
            wd, sd = w.detach(), s.detach()
            stats = {"stage_disp_mm": float(torch.linalg.vector_norm(sd, dim=-1).mean()),
                     "stage_w_max_mm": float(torch.linalg.vector_norm(wd, dim=-1).max()),
                     "stage_reach_mm": float(reach.max()),
                     "stage_reach_over_frac": float((reach > e_m * h).double().mean()),
                     "stage_nonfinite": float(int((~torch.isfinite(wd)).sum()))}
            if inverse:
                stats["stage_inv_reach_mm"] = float(reach_e.max())
                stats["stage_inv_reach_over_frac"] = float((reach_e > e_m * h).double().mean())
        return s, e, stats, s_enl, e_enl

    # -------------------------------------------------------------- dense grid
    def dense_fields(self, feats1, coarse, device, subject_chunk=None, point_chunk=131072, out_device=None):
        """`StageFields` at every voxel centre (design 5.1 sweeps 1-2), no grad.

        ``feats1`` the feature pass's `GroupFeatures`; ``coarse`` [N, X, Y, Z, 3] mm its lookup
        displacements (`lookup_displacements`; lookup positions x + coarse_j(x) = T_p,j o ... o T_K,j (x), for
        pass 1 the final coarse forward displacements, x + coarse_j(x) = phi_j(x)); aligned m from
        `dense_aligned_field` (dropped after the decode),
        same_voxel means sampled per point chunk; subject chunks outermost, decoder calls capped at
        STAGE_DENSE_ROWS rows (point chunk = min(point_chunk, 2^21 // subjects in the chunk)); w~ kept
        on ``out_device`` (default ``device``) in the parameter dtype, w_sum on ``device``."""
        self._check_feats(feats1)
        device = torch.device(device)
        out_device = torch.device(out_device) if out_device is not None else device
        grid = self.grid
        n = feats1.n_subjects
        sc = n if subject_chunk is None else int(subject_chunk)
        if sc < 1:
            raise ValueError("subject_chunk must be >= 1, got {}".format(subject_chunk))
        dtype = feats1.grids[0].dtype
        acc_dtype = torch.float64 if dtype == torch.float64 else torch.float32
        v_total = grid.shape[0] * grid.shape[1] * grid.shape[2]
        flat = coarse.reshape(n, v_total, 3)
        timing = {"aligned_field_s": 0.0, "decode_s": 0.0}
        rows = 0
        with torch.no_grad():
            nonfinite = torch.zeros((), dtype=torch.long, device=device)
            _sync(device)
            t0 = time.perf_counter()
            m_full = None
            if self.context == "aligned":
                m_full = dense_aligned_field(feats1, coarse, grid, device, sc, point_chunk)
                _sync(device)
            t1 = time.perf_counter()
            timing["aligned_field_s"] = t1 - t0
            means = [g.to(device) for g in feats1.means] if self.context == "same_voxel" else None
            w_t = torch.empty((n, v_total, 3), dtype=self._param_dtype(), device=out_device)
            w_sum = torch.zeros((v_total, 3), dtype=acc_dtype, device=device)
            for s in range(0, n, sc):
                e = min(s + sc, n)
                grids_c = [g[s:e].to(device) for g in feats1.grids]
                pc = max(1, min(int(point_chunk), STAGE_DENSE_ROWS // (e - s)))
                for start, x in FL.grid_points(grid, pc, device=device):
                    x = x.to(dtype)
                    stop = start + x.shape[0]
                    a = x[None] + flat[s:e, start:stop].to(device=device, dtype=dtype)
                    if self.context == "aligned":
                        m = m_full[start:stop]
                    elif self.context == "same_voxel":
                        m = sample_features(means, self.factors, x, grid)[0]
                    else:
                        m = x.new_zeros((int(x.shape[0]), 0))
                    w = self._decode(grids_c, a, m, mm_to_norm(x, grid))
                    rows += int(w.shape[0]) * int(w.shape[1])
                    nonfinite += (~torch.isfinite(w)).sum()
                    w_sum[start:stop] += w.sum(0, dtype=acc_dtype)
                    w_t[s:e, start:stop] = w.to(out_device)
                del grids_c
            del m_full
            _sync(device)
            timing["decode_s"] = time.perf_counter() - t1
        return StageFields(w_t, w_sum, n, grid, self.steps, device, timing, rows, int(nonfinite))


# ------------------------------------------------------------------ predict hook
class StageExport:
    """The stage in `predict.export_group` (design 5.3).

    ``stage``: the model's `ImplicitStage`; ``feats1``: the `GroupFeatures` of the feature pass (with the
    feature heads: pass 1, or pass 2 for ``stage_features`` "pass2"; released after `prepare`); ``options``:
    a `predict.ExportOptions` (only ``subject_chunk`` and ``point_chunk`` are read); ``device``: where the
    sweeps and the pairs run; ``train_record``: the checkpoint's ``stage`` record
    (`StageTrainConfig.to_dict`; None -> train / margin recorded as None, one WARNING).

    `prepare(comp_fwd, parts)` runs sweeps 1-2 of design 5.1 at the feature pass's lookup positions
    (`ImplicitStage.lookup_displacements` of the coarse forward fields comp_fwd [N, X, Y, Z, 3] mm and the
    per-pass fields ``parts``; w~ on the host); `pair(i)` gives (s_i, e_i) [X, Y, Z, 3] float32 on ``device``;
    `record(per_subject)` the predict.json ``stage`` record."""

    def __init__(self, stage, feats1, options, device, train_record=None):
        self.stage = stage
        self.feats1 = feats1
        self.subject_chunk = int(options.subject_chunk)
        self.point_chunk = int(options.point_chunk)
        self.device = torch.device(device)
        self.train_record = None if train_record is None else dict(train_record)
        if self.train_record is None:
            log.warning("the checkpoint has no 'stage' record: predict.json records stage train / margin as None")
        self.fields = None
        self.gpu_peak = None
        self.pairs_s = 0.0

    def prepare(self, comp_fwd, parts=None):
        """Dense stage fields of the group from the coarse forward fields ``comp_fwd`` and the per-pass
        fields ``parts`` [d_1, ..., d_K] (None only for pass-1 features) at the feature pass's lookup
        positions (`ImplicitStage.lookup_displacements`; design 5.1 sweeps 1-2; `ImplicitStage.dense_fields`
        with out_device cpu). Releases ``feats1`` (and a composed lookup field, 2 <= p < K)."""
        if self.feats1 is None:
            raise RuntimeError("StageExport.prepare runs once per group")
        lookup = self.stage.lookup_displacements(comp_fwd, parts, self.device)
        self.fields = self.stage.dense_fields(self.feats1, lookup, self.device, subject_chunk=self.subject_chunk,
                                              point_chunk=self.point_chunk, out_device="cpu")
        del lookup
        self.feats1 = None
        self.gpu_peak = compat.gpu_memory_stats(self.device)
        log.info("implicit stage (%s): aligned field %.1f s, decode %.1f s, %d decoder rows, %d non-finite",
                 self.stage.context, self.fields.timing["aligned_field_s"], self.fields.timing["decode_s"],
                 self.fields.rows, self.fields.nonfinite)

    def pair(self, i):
        """(s_i, e_i) = (exp(+w_i) - id, exp(-w_i) - id) [X, Y, Z, 3] float32 mm on ``device``."""
        if self.fields is None:
            raise RuntimeError("StageExport.pair before prepare")
        t = time.perf_counter()
        s, e = self.fields.pair(i)
        _sync(self.device)
        self.pairs_s += time.perf_counter() - t
        return s, e

    def record(self, per_subject):
        """The predict.json ``stage`` record: context, steps, train / margin (checkpoint record),
        diffeomorphic_by_construction, timing_s {aligned_field_s, decode_s, pairs_s}, gpu_peak (the
        export's peak after the sweeps), dense_rows, nonfinite (w~) and the stage-pair residual summary
        over the per-subject ``stage_residual_mean_mm`` / ``stage_residual_max_mm``."""
        def _agg(key, fn):
            v = [p[key] for p in per_subject if p.get(key) is not None and math.isfinite(p[key])]
            return fn(v) if v else float("nan")

        tr = self.train_record or {}
        f = self.fields
        return {"context": self.stage.context, "steps": self.stage.steps, "train": tr.get("train"),
                "margin": tr.get("margin"), "diffeomorphic_by_construction": True,
                "timing_s": {"aligned_field_s": None if f is None else f.timing["aligned_field_s"],
                             "decode_s": None if f is None else f.timing["decode_s"], "pairs_s": self.pairs_s},
                "gpu_peak": self.gpu_peak, "dense_rows": None if f is None else f.rows,
                "nonfinite": None if f is None else f.nonfinite,
                "residual": {"stage_residual_mean_mm": _agg("stage_residual_mean_mm",
                                                            lambda v: sum(v) / len(v)),
                             "stage_residual_max_mm": _agg("stage_residual_max_mm", max)}}
