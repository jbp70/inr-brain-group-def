"""Cascades of svf_coarse models: trained coarse-to-fine registration (cascade design 2-5, 9, 13).

A cascade registers a group in K passes. Pass k registers the moved images of passes 1..k-1, so
its map T_k sends template points of pass k to template points of pass k - 1, and the composed
map and its inverse are

  T_i = T1_i o T2_i o ... o TK_i          T_i^-1 = TK_i^-1 o ... o T1_i^-1

Two variants (`CascadeConfig.mode`):
* ``frozen`` (V1): a frozen stage 1 (`FrozenStage`, e.g. x2) pre-warps the group under no_grad
  in fp32; a trained stage 2 registers the pre-warped images. In training, T1 o T2 at the sampled
  points samples the dense stage-1 displacement d1 at T2(x) (`compose_dense_points`).
* ``recursive`` (V2): one shared svf_coarse model (no residual) runs K times; every pass's
  coarse field u_k is kept and the composed map is evaluated point-exactly through them
  (`chain_points`), so gradients reach every pass (``recursive_grad`` "full") or only the last
  ("detach").

Losses are computed on the ORIGINAL images and labels through the composed map (the caller,
`train.Trainer.train_step`). Every stage centres its own velocities (`SVFCoarse._vbar`); the
composed fields are not centred (inference re-centring acts once, after the composition).

Dense composition (`CascadeRuntime.dense_fields`): fwd_{1..k} = d_k + fwd_{1..k-1} o (id + d_k)
in the exact association compose_mm(... compose_mm(compose_mm(d_k, d_{k-1}), d_{k-2}) ..., d_1),
which samples only the per-pass fields d_j (trilinear interpolants of the coarse u_j, so the
voxel-centre values equal `chain_points` up to float rounding, design 3.3); for K = 2 it is
compose_mm(d2, d1), the `--two-pass` rule. Inverses fold as inv_{1..k} = compose_mm(inv_{1..k-1},
e_k), e_k = the pass-k inverse of the deformation model (mask: the pass-k input image > 0).

Implicit group stage (implicit-group-stage design 4.2, 5.2, 8.4): a recursive cascade of a stage
model trains through `CascadeRuntime.stage_coarse` (the feature pass keeps its feature heads, every
other pass is encoded without them: pass 1 by default, pass 2 for ModelConfig ``stage_features``
"pass2", stage-pass2-features design 5.1) and validates through ``dense_fields(..., keep_feats1=True)``;
frozen cascades reject stage models in either stage (`check_frozen_pair`).
"""
import hashlib
import math
import time
from dataclasses import asdict, dataclass, fields
from typing import Any, Optional

import torch
import torch.nn.functional as F

from . import compat
from . import fields as FL
from . import losses as LS
from . import recenter as RC
from . import stage as STG
from .coords import Grid, sample_features, sample_features_points, voxel_center_points
from .deformation import DeformationParts
from .model import ModelConfig, build_model

FROZEN_ENCODER_CHUNK = 8       # subjects per encoder chunk of the frozen stage (= predict's --encoder-chunk default)
FROZEN_SUBJECT_CHUNK = 8       # decoder / integration subject chunk of the frozen stage's dense maps
FROZEN_POINT_CHUNK = 131072    # template points per dense-maps chunk of the frozen stage
MAX_PASSES = 4
MODES = ("none", "frozen", "recursive")
GRAD_MODES = ("full", "detach")
_MIB = 1024.0 ** 2


class CascadeError(ValueError):
    """Invalid cascade configuration, stage combination or (embedded) stage checkpoint."""


# ------------------------------------------------------------------ configuration
@dataclass
class CascadeConfig:
    """Cascade settings stored in every cascade checkpoint (design 9.1). A checkpoint without a
    ``cascade`` key is mode "none".

    ``passes``: 2 for "frozen", 2..MAX_PASSES for "recursive", None for "none";
    ``recursive_grad``: "full" | "detach" for "recursive", None otherwise; ``stage1_source`` /
    ``stage1_step`` / ``stage1_fingerprint``: the frozen stage-1 checkpoint (absolute path at the
    first start), its step and the sha256 of its weights ("frozen" only; None otherwise)."""
    mode: str = "none"
    passes: Optional[int] = None
    recursive_grad: Optional[str] = None
    stage1_source: Optional[str] = None
    stage1_step: Optional[int] = None
    stage1_fingerprint: Optional[str] = None

    def to_dict(self):
        return asdict(self)

    @classmethod
    def from_dict(cls, d):
        known = {f.name for f in fields(cls)}
        unknown = sorted(set(d) - known)
        if unknown:
            raise ValueError("unknown CascadeConfig keys: {}".format(unknown))
        cfg = cls(**d)
        cfg.validate()
        return cfg

    def validate(self):
        """Raise ValueError for an inconsistent configuration."""
        def need(cond, msg):
            if not cond:
                raise ValueError("CascadeConfig: " + msg)

        def is_int(v):
            return isinstance(v, int) and not isinstance(v, bool)

        need(self.mode in MODES, "mode must be one of {}, got {!r}".format(MODES, self.mode))
        stage1 = (self.stage1_source, self.stage1_step, self.stage1_fingerprint)
        if self.mode == "none":
            need(self.passes is None and self.recursive_grad is None and stage1 == (None, None, None),
                 "mode 'none' takes no passes, recursive_grad or stage-1 settings")
        elif self.mode == "frozen":
            need(is_int(self.passes) and self.passes == 2, "mode 'frozen' has passes 2, got {!r}".format(self.passes))
            need(self.recursive_grad is None, "recursive_grad is only for mode 'recursive'")
            need(isinstance(self.stage1_fingerprint, str) and len(self.stage1_fingerprint) == 64,
                 "mode 'frozen' needs the sha256 stage1_fingerprint, got {!r}".format(self.stage1_fingerprint))
            need(self.stage1_source is None or isinstance(self.stage1_source, str),
                 "stage1_source must be a path or None, got {!r}".format(self.stage1_source))
            need(self.stage1_step is None or is_int(self.stage1_step),
                 "stage1_step must be an int or None, got {!r}".format(self.stage1_step))
        else:
            need(is_int(self.passes) and 2 <= self.passes <= MAX_PASSES,
                 "mode 'recursive' needs passes in [2, {}], got {!r}".format(MAX_PASSES, self.passes))
            need(self.recursive_grad in GRAD_MODES,
                 "recursive_grad must be one of {}, got {!r}".format(GRAD_MODES, self.recursive_grad))
            need(stage1 == (None, None, None), "stage-1 settings are only for mode 'frozen'")

    def same_run_settings(self, other):
        """True if (mode, passes, recursive_grad) agree (the resume check)."""
        return (self.mode, self.passes, self.recursive_grad) == (other.mode, other.passes, other.recursive_grad)


def fingerprint(state_dict):
    """sha256 hex digest over the state_dict in sorted key order of (key, dtype, shape, CPU
    contiguous bytes)."""
    h = hashlib.sha256()
    for k in sorted(state_dict):
        t = state_dict[k].detach().cpu().contiguous()
        h.update(repr((str(k), str(t.dtype), tuple(t.shape))).encode("utf-8"))
        h.update(t.reshape(-1).view(torch.uint8).numpy().tobytes())
    return h.hexdigest()


def _stage_grid(cfg):
    g = Grid(cfg.grid_shape, cfg.spacing)
    return g.shape, g.spacing


def check_frozen_pair(stage1_cfg, stage2_cfg):
    """Allowed V1 stage combination (design 4.2): both svf_coarse with svf_steps >= 1 and the
    same grid_shape / spacing; residual 0 or 1 in either stage; any valid stage-2 factor (1 or 2
    are the useful ones). Implicit-stage models are rejected in either stage first (design 8.4).
    Raises CascadeError."""
    for name, cfg in (("stage 1", stage1_cfg), ("stage 2", stage2_cfg)):
        msg = STG.unsupported_message(cfg, "--cascade frozen ({})".format(name))
        if msg is not None:
            raise CascadeError(msg)
    for name, cfg in (("stage 1", stage1_cfg), ("stage 2", stage2_cfg)):
        if cfg.deformation != "svf_coarse":
            raise CascadeError("cascade {} must be svf_coarse (exact inverse exp(-v)), got {}".format(
                name, cfg.deformation))
        if int(cfg.svf_steps) < 1:
            raise CascadeError("cascade {} needs svf_steps >= 1 (svf_steps 0 has no exp and no factorised "
                               "inverse), got {}".format(name, cfg.svf_steps))
    if _stage_grid(stage1_cfg) != _stage_grid(stage2_cfg):
        raise CascadeError("stage 1 grid {} / spacing {} differs from stage 2 grid {} / spacing {}".format(
            *(_stage_grid(stage1_cfg) + _stage_grid(stage2_cfg))))


def check_recursive(cfg):
    """Allowed V2 model (design 5.1): svf_coarse without a residual, svf_steps >= 1 and
    svf_factor >= 2. Raises CascadeError."""
    if cfg.deformation != "svf_coarse":
        raise CascadeError("--cascade recursive needs --deformation svf_coarse, got {}".format(cfg.deformation))
    if cfg.svf_residual:
        raise CascadeError("--cascade recursive needs --svf-residual 0 (the passes compose through the coarse "
                           "fields only)")
    if int(cfg.svf_steps) < 1:
        raise CascadeError("--cascade recursive needs svf_steps >= 1, got {}".format(cfg.svf_steps))
    if int(cfg.svf_factor) < 2:
        raise CascadeError("--cascade recursive needs svf_factor >= 2: a 1 mm recursive model (svf_factor {}) is "
                           "out of scope".format(cfg.svf_factor))


def diffeomorphic_by_construction(cfgs):
    """True if every stage is svf_coarse with svf_steps >= 1 and no residual (the composed
    inverse is the reverse composition of exp(-v), no fixed-point inversion)."""
    return all(c.deformation == "svf_coarse" and not c.svf_residual and int(c.svf_steps) >= 1 for c in cfgs)


# ------------------------------------------------------------------ frozen stage
class FrozenStage:
    """The frozen stage 1 of a V1 cascade (design 4.1, 13): a separate model (never a submodule
    of the trained model, so not in its parameters or the optimizer), in eval mode with
    requires_grad False; every call runs under no_grad in fp32.

    ``source`` / ``step`` / ``fingerprint``: where the weights came from (None if unknown).
    ``profile`` True makes `prewarp` cuda-synchronise and store ``last_s`` (wall time) and
    ``last_peak_mib`` (torch.cuda.max_memory_allocated after the phase; None on CPU)."""

    def __init__(self, model, source=None, step=None, fingerprint_hex=None):
        self.model = model
        self.model.eval()
        self.model.requires_grad_(False)
        self.source = source
        self.step = step
        self.fingerprint = fingerprint_hex
        self.profile = False
        self.last_s = None
        self.last_peak_mib = None

    @staticmethod
    def _build(model_config, state, device, what):
        try:
            cfg = ModelConfig.from_dict(model_config)
        except (TypeError, ValueError) as e:
            raise CascadeError("{}: invalid model_config: {}".format(what, e))
        model = build_model(cfg)
        try:
            model.load_state_dict(state)
        except (RuntimeError, TypeError, AttributeError) as e:
            raise CascadeError("{}: state_dict does not match its model_config: {}".format(what, e))
        return model.to(device)

    @classmethod
    def from_checkpoint(cls, path, device):
        """Stage 1 from a plain training checkpoint (``model_config`` + ``model``; a cascade
        checkpoint is rejected). Raises CascadeError."""
        what = "stage-1 checkpoint {}".format(path)
        try:
            ck = compat.torch_load(path)
        except Exception as e:  # unreadable or not a torch file
            raise CascadeError("{}: cannot load: {}".format(what, e))
        if not isinstance(ck, dict) or "model_config" not in ck or "model" not in ck:
            raise CascadeError("{}: needs the keys model_config and model".format(what))
        if ck.get("cascade") is not None:
            raise CascadeError("{}: is itself a cascade checkpoint (nested cascades are not supported)".format(what))
        model = cls._build(ck["model_config"], ck["model"], device, what)
        step = ck.get("step")
        return cls(model, source=str(path), step=None if step is None else int(step),
                   fingerprint_hex=fingerprint(ck["model"]))

    @classmethod
    def from_embedded(cls, d, device, source=None, step=None):
        """Stage 1 from the embedded copy of a cascade checkpoint (``frozen_stage``); the stored
        fingerprint must match the weights. Raises CascadeError ('corrupt')."""
        if not isinstance(d, dict) or any(k not in d for k in ("model_config", "model", "fingerprint")):
            raise CascadeError("embedded frozen stage is missing (needs model_config, model, fingerprint)")
        if fingerprint(d["model"]) != d["fingerprint"]:
            raise CascadeError("embedded frozen stage is corrupt: its weights do not match the stored fingerprint")
        model = cls._build(d["model_config"], d["model"], device, "embedded frozen stage")
        return cls(model, source=source, step=step, fingerprint_hex=d["fingerprint"])

    def embedded(self):
        """{'model_config', 'model' (CPU state_dict copy), 'fingerprint'} for the checkpoint."""
        return {"model_config": self.model.cfg.to_dict(),
                "model": {k: v.detach().cpu().clone() for k, v in self.model.state_dict().items()},
                "fingerprint": self.fingerprint}

    def _encode_dense(self, images, with_parts):
        """(feats, dense_maps output) of images [N, 1, X, Y, Z] with the frozen chunks."""
        dev = images.device
        if self.model.training:
            self.model.eval()
        feats = self.model.encode(images, chunk=FROZEN_ENCODER_CHUNK, store_device=dev)
        out = FL.dense_maps(self.model, feats, self.model.grid, point_chunk=FROZEN_POINT_CHUNK,
                            subject_chunk=FROZEN_SUBJECT_CHUNK, device=dev, with_parts=with_parts)
        return feats, out

    def prewarp(self, images):
        """images [N, 1, X, Y, Z] float32 on the device -> (d1 [N, 3, X, Y, Z] float32 mm, the
        dense stage-1 displacement channels first, J [N, 1, X, Y, Z] the moved images
        warp_linear(image, d1)); predict's `first_pass` rule (dense_maps + warp_linear)."""
        dev = images.device
        t0 = time.time()
        with torch.no_grad():
            feats, d1_cl = self._encode_dense(images, with_parts=False)
            J = FL.warp_linear(images[:, 0], d1_cl, self.model.grid)[:, None]
            n = int(d1_cl.shape[0])
            d1 = torch.empty((n, 3) + tuple(d1_cl.shape[1:4]), dtype=torch.float32, device=dev)
            for i in range(n):
                d1[i] = d1_cl[i].permute(3, 0, 1, 2)
            del d1_cl, feats
        if self.profile:
            if dev.type == "cuda":
                torch.cuda.synchronize(dev)
            self.last_s = time.time() - t0
            self.last_peak_mib = torch.cuda.max_memory_allocated(dev) / _MIB if dev.type == "cuda" else None
        return d1, J


# ------------------------------------------------------------------ point composition (training)
def compose_dense_points(d1, y, grid):
    """T1 o T2 at points: y [N, K, 3] (= T2_i(x)) + d1_i(y_i), d1 [N, 3, X, Y, Z] the dense
    stage-1 displacement (mm) at the voxel centres, trilinear with border clamping."""
    return y + sample_features_points([d1], (1,), y, grid)


def chain_points(us, factor, x, grid):
    """T1 o ... o TK at shared points x [K, 3]: z = x + u_K(x) (on the shared points), then
    z = z + u_j(z) for j = K-1 .. 1; ``us`` the coarse displacements [N, 3, X', Y', Z'] (mm) of
    passes 1..K at grid ``factor``. Returns [N, K, 3]."""
    x = x.to(us[-1].dtype)
    z = x + sample_features([us[-1]], (factor,), x, grid)
    for j in range(len(us) - 2, -1, -1):
        z = z + sample_features_points([us[j]], (factor,), z, grid)
    return z


def _pull_linear(images, disp, grid):
    """`fields.warp_linear` (zero outside [0, n - 1], trilinear inside) in the input dtype:
    float32 inputs run fields.warp_linear itself, float64 inputs the same rule in float64."""
    if images.dtype != torch.float64:
        return FL.warp_linear(images, disp, grid)
    half = torch.tensor([(n - 1) / 2.0 if n > 1 else 1.0 for n in grid.shape], dtype=disp.dtype,
                        device=disp.device)
    out = []
    for i in range(int(images.shape[0])):
        q = FL._voxel_coords(disp[i], grid)
        g = (q / half - 1.0).flip(-1)[None]
        v = F.grid_sample(images[i][None, None], g, mode="bilinear", padding_mode="zeros", align_corners=True)[0, 0]
        out.append(torch.where(FL._inside(q, grid), v, torch.zeros_like(v)))
    return torch.stack(out)


def prewarp_points(images, us, factor, grid, chunk, checkpoint):
    """Moved images I_i o T1_i o ... o Tk_i at the voxel centres, [N, 1, X, Y, Z], for the
    coarse displacements ``us`` of passes 1..k (`chain_points` on all voxel centres, then the
    warp_linear rule on the ORIGINAL images [N, 1, X, Y, Z]). Runs in subject chunks of
    ``chunk``; with ``checkpoint`` and grad enabled every chunk is one compat.checkpoint, so only
    the coarse u's and the output are kept."""
    grid = grid if isinstance(grid, Grid) else Grid(tuple(grid))
    chunk = int(chunk)
    if chunk < 1:
        raise ValueError("chunk must be >= 1, got {}".format(chunk))

    def _prewarp_chunk(img, *u):
        x = voxel_center_points(grid, device=img.device, dtype=u[-1].dtype)
        phi = chain_points(list(u), factor, x, grid)
        c = int(img.shape[0])
        return _pull_linear(img[:, 0], (phi - x).reshape((c,) + grid.shape + (3,)), grid)[:, None]

    ckpt = bool(checkpoint) and torch.is_grad_enabled()
    n = int(images.shape[0])
    outs = []
    for s in range(0, n, chunk):
        args = (images[s:s + chunk],) + tuple(u[s:s + chunk] for u in us)
        outs.append(compat.checkpoint(_prewarp_chunk, *args) if ckpt else _prewarp_chunk(*args))
    return outs[0] if len(outs) == 1 else torch.cat(outs, dim=0)


def _mean_norm(u, dim):
    with torch.no_grad():
        return float(torch.linalg.vector_norm(u.detach().float(), dim=dim).mean())


def _nonfinite(t):
    return int((~torch.isfinite(t.detach())).sum())


# ------------------------------------------------------------------ runtime
@dataclass
class CascadeFields:
    """`CascadeRuntime.dense_fields` output on the device: ``fwd`` / ``inv`` the composed dense
    displacements [N, X, Y, Z, 3] float32 mm (``inv`` None without inverses), ``pass1_fwd`` /
    ``pass1_inv`` those of pass 1 / stage 1 alone. With ``keep_feats1`` (implicit stage):
    ``feats1`` the `GroupFeatures` of the stage's feature pass (feature heads included; pass 1, or
    pass 2 for ``stage_features`` "pass2") and ``parts`` the per-pass dense fields [d_1, ..., d_K],
    each [N, X, Y, Z, 3]; None otherwise."""
    fwd: torch.Tensor
    inv: Optional[torch.Tensor]
    pass1_fwd: torch.Tensor
    pass1_inv: Optional[torch.Tensor]
    feats1: Optional[Any] = None
    parts: Optional[list] = None


class CascadeRuntime:
    """The object the trainer, validation, predict and the probe use for a cascade.

    ``mode`` "frozen" (``frozen``: a `FrozenStage`, ``model`` the trained stage 2) or
    "recursive" (``model`` the shared svf_coarse model, ``passes`` K, ``recursive_grad``);
    ``fullres_chunk``: subject chunk of the checkpointed V2 pre-warp; ``lambda_smooth_coarse``
    > 0 adds the coarse smoothness of the tracked passes k < K (V2) to the extra losses (the
    trainer weights them with its LossConfig's lambda_smooth_coarse). The stage combination is
    validated by `check_frozen_pair` / `check_recursive` at startup, not here."""

    def __init__(self, mode, model, frozen=None, passes=2, recursive_grad="full", fullres_chunk=4,
                 lambda_smooth_coarse=0.0):
        if mode not in ("frozen", "recursive"):
            raise CascadeError("cascade runtime mode must be 'frozen' or 'recursive', got {!r}".format(mode))
        if mode == "frozen":
            if frozen is None:
                raise CascadeError("mode 'frozen' needs a FrozenStage")
            passes, recursive_grad = 2, None
        else:
            if isinstance(passes, bool) or not isinstance(passes, int) or not 2 <= passes <= MAX_PASSES:
                raise CascadeError("passes must be an int in [2, {}], got {!r}".format(MAX_PASSES, passes))
            if recursive_grad not in GRAD_MODES:
                raise CascadeError("recursive_grad must be one of {}, got {!r}".format(GRAD_MODES, recursive_grad))
            frozen = None
        if isinstance(fullres_chunk, bool) or not isinstance(fullres_chunk, int) or fullres_chunk < 1:
            raise CascadeError("fullres_chunk must be an int >= 1, got {!r}".format(fullres_chunk))
        lam = float(lambda_smooth_coarse)
        if not math.isfinite(lam) or lam < 0:
            raise CascadeError("lambda_smooth_coarse must be finite and >= 0, got {!r}".format(lambda_smooth_coarse))
        self.mode = mode
        self.model = model
        self.frozen = frozen
        self.passes = int(passes)
        self.recursive_grad = recursive_grad
        self.fullres_chunk = int(fullres_chunk)
        self.lambda_smooth_coarse = lam

    def stages(self):
        """The models of passes 1..K: [frozen.model, model] (V1) or [model] * K (V2)."""
        if self.mode == "frozen":
            return [self.frozen.model, self.model]
        return [self.model] * self.passes

    def _stage_feature_pass(self):
        """The pass whose encode runs the feature heads for the implicit stage: ``model.stage.feature_pass``
        (stage-pass2-features design 5.1), 1 for a model without a stage."""
        stage = getattr(self.model, "stage", None)
        return 1 if stage is None else int(stage.feature_pass)

    # -------------------------------------------------------------- training
    def train_forward(self, images, x, amp, with_fields=False):
        """Composed maps of the training step at the shared points x [K, 3]: returns (phi
        [N, K, 3], parts `DeformationParts` (maps phi, the last stage's reg_disp / coarse_disp /
        coarse_spacing), extra_losses {name: tensor}, stats {name: float}). ``images``: the
        (flipped) group [N, 1, X, Y, Z] on the device.

        ``with_fields`` (recursive only; CascadeError for "frozen"): also return the per-pass
        `pairfold.PassFields` records (pass 1 first) as a fifth element, for the pair-map fold
        term; ValueError with non-default `set_integration` settings."""
        if self.mode == "frozen":
            if with_fields:
                raise CascadeError("with_fields needs --cascade recursive (the pair-map fold term does not support "
                                   "frozen cascades)")
            return self._train_frozen(images, x, amp)
        return self._train_recursive(images, x, amp, keep_fields=with_fields)

    def _train_frozen(self, images, x, amp):
        model = self.model
        d1, J = self.frozen.prewarp(images)
        feats2 = model.encode(J, amp=amp)
        p2 = model.maps_parts(feats2, x)
        phi = compose_dense_points(d1, p2.maps, model.grid)
        parts = DeformationParts(phi, p2.reg_disp, p2.coarse_disp, p2.coarse_spacing)
        stats = {"prewarp_nonfinite": _nonfinite(J), "pass1_disp_mm": _mean_norm(d1, 1),
                 "pass2_disp_mm": _mean_norm(p2.coarse_disp, 1)}
        return phi, parts, {}, stats

    def _train_recursive(self, images, x, amp, keep_fields=False):
        model = self.model
        dfm = model.deformation
        if keep_fields:
            from . import pairfold as PF        # lazy: pairfold must not depend on cascade
            if not dfm._default_integration():
                raise ValueError(PF._INTEGRATION_MSG)
            records = []
        grid = model.grid
        f = dfm._int_factor()
        k_last = self.passes
        grad = torch.is_grad_enabled()
        inp = images
        us, extra, stats = [], {}, {}
        nonfinite = 0
        for k in range(1, k_last + 1):
            track = grad and (self.recursive_grad == "full" or k == k_last)
            with torch.set_grad_enabled(track):
                feats = model.encode(inp, amp=amp)
                u = dfm.coarse(feats, images.device)
                us.append(u)
                if keep_fields:
                    records.append(PF.PassFields(feats.velocity, dfm._vbar(feats), u, dfm.factor,
                                                 tuple(dfm.coarse_spacing), dfm.steps, dfm))
                if k < k_last:
                    if track and self.lambda_smooth_coarse > 0:
                        extra["loss_smooth_coarse_pass%d" % k] = compat.checkpoint(LS.smoothness_grid, u,
                                                                                   dfm._int_spacing())
                    inp = prewarp_points(images, us, f, grid, self.fullres_chunk, checkpoint=track)
                    nonfinite += _nonfinite(inp)
            del feats
            stats["pass%d_disp_mm" % k] = _mean_norm(u, 1)
        phi = chain_points(us, f, x, grid)
        parts = DeformationParts(phi, None, us[-1], dfm._int_spacing())
        stats["prewarp_nonfinite"] = nonfinite
        if keep_fields:
            return phi, parts, extra, stats, records
        return phi, parts, extra, stats

    def stage_coarse(self, images, amp, frozen, keep_fields=False):
        """Coarse part of a training step of a recursive cascade with the implicit stage
        (implicit-group-stage design 4.2): returns (feats1, us, extra_losses, stats) with ``feats1``
        the `GroupFeatures` of the stage's feature pass p (`_stage_feature_pass`; feature heads included,
        encoded in the caller's grad mode: with a frozen model the trunk runs without grad, the heads with
        grad): pass 1 on the ORIGINAL images, or (``stage_features`` "pass2", stage-pass2-features design
        5.1) pass 2 on the images pre-warped by pass 1; ``us`` the coarse displacements
        [N, 3, X', Y', Z'] of passes 1..K and the extras / stats of `_train_recursive`
        (``loss_smooth_coarse_pass<k>``, ``pass<k>_disp_mm``, ``prewarp_nonfinite``). Every other pass is
        encoded without feature heads. A pass is tracked (grad) when grad is enabled, ``frozen`` is
        False and ``recursive_grad`` is "full" or it is the last pass; with ``frozen`` every u, the
        pre-warps and the extras carry no graph (no extras are built).

        ``keep_fields`` (composed stage fold term, stage-composed-fold design 6): also return the per-pass
        `pairfold.PassFields` records (pass 1 first; `stagefold.pass_record`, built in each pass's grad
        mode) as a fifth element; ValueError with non-default `set_integration` settings."""
        if self.mode != "recursive":
            raise CascadeError("stage_coarse needs --cascade recursive (frozen cascades do not support the stage)")
        model = self.model
        dfm = model.deformation
        if keep_fields:
            from . import stagefold as SF       # lazy: stagefold must not depend on cascade
            SF.check_integration(dfm)
            records = []
        grid = model.grid
        f = dfm._int_factor()
        k_last = self.passes
        fp = self._stage_feature_pass()
        grad = torch.is_grad_enabled()
        inp = images
        feats1 = None
        us, extra, stats = [], {}, {}
        nonfinite = 0
        for k in range(1, k_last + 1):
            track = grad and not frozen and (self.recursive_grad == "full" or k == k_last)
            if k == fp:
                feats = model.encode(inp, amp=amp)
                feats1 = feats
            with torch.set_grad_enabled(track):
                if k != fp:
                    feats = model.encode(inp, amp=amp, heads=False)
                u = dfm.coarse(feats, images.device)
                us.append(u)
                if keep_fields:
                    records.append(SF.pass_record(dfm, feats, u))
                if k < k_last:
                    if track and self.lambda_smooth_coarse > 0:
                        extra["loss_smooth_coarse_pass%d" % k] = compat.checkpoint(LS.smoothness_grid, u,
                                                                                   dfm._int_spacing())
                    inp = prewarp_points(images, us, f, grid, self.fullres_chunk, checkpoint=track)
                    nonfinite += _nonfinite(inp)
            del feats
            stats["pass%d_disp_mm" % k] = _mean_norm(u, 1)
        stats["prewarp_nonfinite"] = nonfinite
        if keep_fields:
            return feats1, us, extra, stats, records
        return feats1, us, extra, stats

    # -------------------------------------------------------------- dense (validation, tools)
    def dense_fields(self, images, encoder_chunk=None, point_chunk=131072, subject_chunk=None, inverses=False,
                     device=None, keep_feats1=False):
        """Composed dense fields of a group images [N, 1, X, Y, Z] (no grad, eval mode, no
        flips) as a `CascadeFields` on ``device`` (default: the images' device). Pass k is
        encoded on the moved images of passes 1..k-1 (warp_linear of the ORIGINAL images through
        the composed fwd); the frozen stage uses the FROZEN_* chunks (as `FrozenStage.prewarp`),
        trained passes ``encoder_chunk`` (None: the whole group), ``point_chunk`` and
        ``subject_chunk``. Composition: module docstring. With ``inverses`` the per-pass inverses
        e_k = deformation.invert(..., 50 iterations, tol 1e-4, mask = pass-k input image > 0) are
        folded as inv_{1..k} = compose_mm(inv_{1..k-1}, e_k).

        ``keep_feats1`` (implicit stage, recursive only): keep the `GroupFeatures` of the stage's feature
        pass p (`_stage_feature_pass`: pass 1, or pass 2 for ``stage_features`` "pass2"; with the feature
        heads), encode every other pass without heads, and return them as ``feats1`` with ``parts`` (the
        per-pass dense fields d_1 .. d_K); the composed fields are the same."""
        if keep_feats1 and self.mode != "recursive":
            raise CascadeError("keep_feats1 needs --cascade recursive (frozen cascades do not support the stage)")
        device = torch.device(device) if device is not None else images.device
        images = images.to(device)
        grid = self.model.grid
        stages = self.stages()
        k_last = len(stages)
        fp = self._stage_feature_pass() if keep_feats1 else 1
        modes = [(m, m.training) for m in {id(s): s for s in stages}.values()]
        for m, _ in modes:
            m.eval()
        try:
            with torch.no_grad():
                inp = images
                ds = []
                fwd = inv = pass1_fwd = pass1_inv = feats1 = None
                for k, stage in enumerate(stages, 1):
                    if self.mode == "frozen" and k == 1:
                        feats, (d, reg) = self.frozen._encode_dense(inp, with_parts=True)
                    elif keep_feats1:
                        feats = stage.encode(inp, chunk=encoder_chunk, store_device=device if encoder_chunk else None,
                                             heads=k == fp)
                        if k == fp:
                            feats1 = feats
                        d, reg = FL.dense_maps(stage, feats, grid, point_chunk=point_chunk,
                                               subject_chunk=subject_chunk, device=device, with_parts=True)
                    else:
                        feats = stage.encode(inp, chunk=encoder_chunk, store_device=device if encoder_chunk else None)
                        d, reg = FL.dense_maps(stage, feats, grid, point_chunk=point_chunk,
                                               subject_chunk=subject_chunk, device=device, with_parts=True)
                    ds.append(d)
                    n = int(d.shape[0])
                    if k == 1:
                        fwd = d
                    else:
                        fwd = torch.empty_like(d)
                        for i in range(n):
                            c = d[i]
                            for j in range(k - 2, -1, -1):
                                c = RC.compose_mm(c, ds[j][i], grid)
                            fwd[i] = c
                    if inverses:
                        inv_k = torch.empty_like(d)
                        for i in range(n):
                            reg_i = None if reg is None else reg[i]
                            e, _ = stage.deformation.invert(feats, i, d[i], reg_i, grid, 50, 1e-4,
                                                            mask=inp[i, 0] > 0)
                            inv_k[i] = e if k == 1 else RC.compose_mm(inv[i], e, grid)
                        inv = inv_k
                    if k == 1:
                        pass1_fwd, pass1_inv = d, inv
                    if k < k_last:
                        inp = FL.warp_linear(images[:, 0], fwd, grid)[:, None]
                    del feats, reg
        finally:
            for m, was in modes:
                m.train(was)
        if keep_feats1:
            return CascadeFields(fwd, inv, pass1_fwd, pass1_inv, feats1=feats1, parts=ds)
        return CascadeFields(fwd, inv, pass1_fwd, pass1_inv)


def load_runtime(ck, model, device, fullres_chunk=4, lambda_smooth_coarse=0.0):
    """CascadeRuntime of a checkpoint dict ``ck`` for its (loaded) ``model`` or None for a plain
    checkpoint (no ``cascade`` key or mode "none"). "frozen" restores the embedded stage 1
    (`FrozenStage.from_embedded`; missing / corrupt -> CascadeError)."""
    d = ck.get("cascade")
    if d is None:
        return None
    try:
        cfg = CascadeConfig.from_dict(d)
    except (TypeError, ValueError) as e:
        raise CascadeError("invalid cascade record in the checkpoint: {}".format(e))
    if cfg.mode == "none":
        return None
    if cfg.mode == "frozen":
        if "frozen_stage" not in ck:
            raise CascadeError("frozen cascade checkpoint without its embedded frozen_stage")
        frozen = FrozenStage.from_embedded(ck["frozen_stage"], device, source=cfg.stage1_source, step=cfg.stage1_step)
        if frozen.fingerprint != cfg.stage1_fingerprint:
            raise CascadeError("embedded frozen stage is corrupt: its fingerprint differs from the cascade record's")
        check_frozen_pair(frozen.model.cfg, model.cfg)
        return CascadeRuntime("frozen", model, frozen=frozen, fullres_chunk=fullres_chunk,
                              lambda_smooth_coarse=lambda_smooth_coarse)
    check_recursive(model.cfg)
    return CascadeRuntime("recursive", model, passes=cfg.passes, recursive_grad=cfg.recursive_grad,
                          fullres_chunk=fullres_chunk, lambda_smooth_coarse=lambda_smooth_coarse)
