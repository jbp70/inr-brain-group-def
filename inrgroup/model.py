"""ModelConfig and GroupRegNet = GroupUNet encoder + deformation model (design 4.5, 5.4).

Which modules exist depends on ``deformation``, ``svf_residual`` and ``implicit_stage``:
``centered_disp`` and ``svf_coarse`` with a residual build the encoder feature heads and the point
decoder; ``svf_coarse`` adds the velocity head; ``svf_coarse`` without a residual builds neither feature
heads nor a point decoder, unless ``implicit_stage`` is set: then the feature heads and the stage
(`stage.ImplicitStage`, state_dict keys ``stage.decoder.*``) are built on top (implicit-group-stage
design 6.1); both ``stage_features`` values build the same modules (they only choose the pass whose
encode runs the heads, stage-pass2-features design 3.3). Every parameter then receives a gradient in a
training step for all ``svf_coarse``
configurations without a stage and for ``centered_disp`` with the default ``feature_scales``
(2, 4, 8). ``centered_disp`` with feature scales that omit 2 keeps the original, unused 2 mm
decoder stage ``encoder.dec.0`` (gradient None) so that existing checkpoints load unchanged
(round-3 NIT). Stage models are evaluated by the stage paths (training, validation, predict), which
read the coarse part through ``deformation.coarse`` / `fields.dense_maps`; ``maps``, ``maps_parts``
and ``forward`` raise ValueError for them (design 8.4)."""
from dataclasses import asdict, dataclass, fields
from typing import Tuple

import torch.nn as nn

from . import compat
from . import stage as STG
from .coords import Grid, coarse_shape
from .decoders import DECODERS, build_decoder
from .deformation import DEFORMATION_MODELS
from .encoder import GROUP_BLOCKS, NORMS, GroupUNet

_TUPLE_FIELDS = ("grid_shape", "enc_widths", "feature_scales")


@dataclass
class ModelConfig:
    """Network configuration (stored in config.json and every checkpoint).

    ``grid_shape`` / ``spacing`` define the template grid (the coordinate normalization depends
    on them); ``feature_scales`` are downsampling factors of the feature heads relative to it."""
    grid_shape: Tuple[int, int, int] = (160, 224, 192)
    spacing: float = 1.0
    enc_widths: Tuple[int, ...] = (16, 32, 64, 96, 128)
    group_blocks: str = "decoder"
    norm: str = "instance"
    feature_scales: Tuple[int, ...] = (2, 4, 8)
    feature_dim: int = 32
    decoder: str = "fourier"
    hidden: int = 128
    layers: int = 4
    n_freqs: int = 6
    omega0: float = 30.0
    deformation: str = "centered_disp"
    # svf_coarse only (design 5.4); validated and used only for that deformation.
    svf_factor: int = 2                # velocity grid factor (2 mm at 1 mm spacing)
    svf_steps: int = 7                 # scaling-and-squaring steps (0 = no integration)
    svf_residual: bool = True          # centred INR residual on top of the coarse SVF
    # Implicit group stage (svf_coarse without residual only; implicit-group-stage design 6.1); the
    # three stage settings are validated and used only with implicit_stage.
    implicit_stage: bool = False       # correspondence-aware implicit group stage T_i = phi_i o exp(w_i)
    stage_context: str = "aligned"     # "aligned" | "same_voxel" | "none"
    stage_steps: int = 7               # scaling-and-squaring steps of exp(w), 1..12
    stage_features: str = "pass1"      # "pass1" | "pass2": the encoder pass whose feature heads the stage reads
                                       # (pass2: recursive cascades only; stage-pass2-features design 4.1)

    def to_dict(self):
        d = asdict(self)
        for k in _TUPLE_FIELDS:
            d[k] = list(d[k])
        if isinstance(d["spacing"], tuple):
            d["spacing"] = list(d["spacing"])
        return d

    @classmethod
    def from_dict(cls, d):
        known = {f.name for f in fields(cls)}
        unknown = sorted(set(d) - known)
        if unknown:
            raise ValueError("unknown ModelConfig keys: {}".format(unknown))
        d = dict(d)
        for k in _TUPLE_FIELDS:
            if k in d:
                d[k] = tuple(int(v) for v in d[k])
        if isinstance(d.get("spacing"), (list, tuple)):
            d["spacing"] = tuple(float(v) for v in d["spacing"])
        cfg = cls(**d)
        cfg.validate()
        return cfg

    def validate(self):
        """Raise ValueError for an inconsistent configuration."""
        def need(cond, msg):
            if not cond:
                raise ValueError("ModelConfig: " + msg)
        need(len(self.grid_shape) == 3 and all(int(n) >= 1 for n in self.grid_shape),
             "grid_shape must be 3 positive ints, got {}".format(self.grid_shape))
        Grid(self.grid_shape, self.spacing)  # validates the spacing
        need(len(self.enc_widths) >= 1 and all(int(w) >= 1 for w in self.enc_widths),
             "enc_widths must be positive, got {}".format(self.enc_widths))
        need(self.group_blocks in GROUP_BLOCKS, "group_blocks must be one of {}".format(GROUP_BLOCKS))
        need(self.norm in NORMS, "norm must be one of {}".format(NORMS))
        levels = [2 ** (l + 1) for l in range(len(self.enc_widths))]
        need(len(self.feature_scales) >= 1 and all(int(s) in levels for s in self.feature_scales),
             "feature_scales {} must be in {}".format(self.feature_scales, levels))
        if self.norm == "instance":
            m = coarse_shape(self.grid_shape, levels[-1])
            need(m[0] * m[1] * m[2] > 1, "instance norm needs > 1 voxel at the coarsest level, "
                 "got {} at factor {}".format(m, levels[-1]))
        need(int(self.feature_dim) >= 1 and int(self.hidden) >= 1, "feature_dim and hidden must be >= 1")
        need(self.decoder in DECODERS, "decoder must be one of {}".format(tuple(DECODERS)))
        need(int(self.layers) >= (2 if self.decoder == "siren" else 1), "too few decoder layers")
        need(int(self.n_freqs) >= 0 and float(self.omega0) > 0, "n_freqs must be >= 0 and omega0 > 0")
        need(self.deformation in DEFORMATION_MODELS,
             "deformation must be one of {}".format(tuple(DEFORMATION_MODELS)))
        if self.deformation == "svf_coarse":
            factors = [1] + levels  # 1 = the 1 mm velocity head (cascade design 6.1)
            need(isinstance(self.svf_factor, int) and not isinstance(self.svf_factor, bool)
                 and self.svf_factor in factors,
                 "svf_factor {!r} must be in {}".format(self.svf_factor, factors))
            need(isinstance(self.svf_steps, int) and 0 <= self.svf_steps <= 12,
                 "svf_steps must be an int in [0, 12], got {!r}".format(self.svf_steps))
            need(isinstance(self.svf_residual, bool), "svf_residual must be a bool, got {!r}".format(
                self.svf_residual))
        need(isinstance(self.implicit_stage, bool), "implicit_stage must be a bool, got {!r}".format(
            self.implicit_stage))
        if self.implicit_stage:
            need(self.deformation == "svf_coarse", "implicit_stage needs deformation 'svf_coarse', got {!r}".format(
                self.deformation))
            need(self.svf_residual is False, "implicit_stage needs svf_residual false (the stage replaces the "
                 "displacement residual)")
            need(self.svf_steps >= 1, "implicit_stage needs svf_steps >= 1 (a diffeomorphic coarse map), got "
                 "{!r}".format(self.svf_steps))
            need(self.svf_factor >= 2, "implicit_stage needs svf_factor >= 2 (the 1 mm velocity head is not "
                 "supported), got {!r}".format(self.svf_factor))
            need(self.stage_context in STG.STAGE_CONTEXTS, "stage_context must be one of {}, got {!r}".format(
                STG.STAGE_CONTEXTS, self.stage_context))
            need(isinstance(self.stage_steps, int) and not isinstance(self.stage_steps, bool)
                 and 1 <= self.stage_steps <= 12,
                 "stage_steps must be an int in [1, 12], got {!r}".format(self.stage_steps))
            need(isinstance(self.stage_features, str) and self.stage_features in STG.STAGE_FEATURES,
                 "stage_features must be one of {}, got {!r}".format(STG.STAGE_FEATURES, self.stage_features))
            sp = Grid(self.grid_shape, self.spacing).spacing
            need(sp[0] == sp[1] == sp[2], "implicit_stage needs an isotropic spacing, got {}".format(sp))

    @property
    def cond_dim(self):
        """Decoder conditioning width: subject + group-mean features over all scales."""
        return 2 * int(self.feature_dim) * len(self.feature_scales)

    @property
    def stage_cond_dim(self):
        """Stage decoder conditioning width: subject features (+ the group context m for the contexts
        "aligned" and "same_voxel") over all feature scales."""
        c = int(self.feature_dim) * len(self.feature_scales)
        return c if self.stage_context == "none" else 2 * c


class GroupRegNet(nn.Module):
    """Encoder + deformation model. ``ckpt_encoder``: per-block checkpointing of the encoder;
    ``ckpt_decoder``: point-chunk checkpointing of the decoder (rows of the flattened batch).

    For ``svf_coarse`` the encoder gets a velocity head at ``svf_factor``; without a residual
    (``svf_residual`` False) it gets no feature heads (the stored ``feature_scales`` are unused)
    and no point decoder is built, so no parameter is left without a gradient (module docstring).

    ``implicit_stage``: the feature heads are built as well and ``self.stage`` is a
    `stage.ImplicitStage` (else None, no state_dict keys). `freeze_coarse` freezes every parameter
    outside `stage.TRAINABLE_PREFIXES` (``coarse_frozen``); `encode` then runs the trunk and the
    velocity head without grad and only the feature heads with grad (design 4.3).

    ``fullres_chunk``: subject chunk of the checkpointed 1 mm velocity head and integration in
    training (``svf_factor`` 1 only; a runtime memory knob, not part of the config or state_dict)."""

    def __init__(self, cfg, ckpt_encoder=False, ckpt_decoder=None, fullres_chunk=4):
        super().__init__()
        if isinstance(fullres_chunk, bool) or not isinstance(fullres_chunk, int) or fullres_chunk < 1:
            raise ValueError("fullres_chunk must be an int >= 1, got {!r}".format(fullres_chunk))
        cfg.validate()
        self.cfg = cfg
        self.grid = Grid(cfg.grid_shape, cfg.spacing)
        svf = cfg.deformation == "svf_coarse"
        point_decoder = not svf or bool(cfg.svf_residual)
        heads = point_decoder or bool(cfg.implicit_stage)
        self.encoder = GroupUNet(in_ch=1, enc_widths=cfg.enc_widths, group_blocks=cfg.group_blocks,
                                 norm=cfg.norm, feature_scales=cfg.feature_scales if heads else (),
                                 feature_dim=cfg.feature_dim, ckpt=ckpt_encoder,
                                 velocity_factor=cfg.svf_factor if svf else 0, fullres_chunk=fullres_chunk)
        decoder = None
        if point_decoder:
            if cfg.decoder == "fourier":
                kw = dict(hidden=cfg.hidden, layers=cfg.layers, n_freqs=cfg.n_freqs)
            else:
                kw = dict(hidden=cfg.hidden, layers=cfg.layers, omega0=cfg.omega0)
            decoder = build_decoder(cfg.decoder, cfg.cond_dim, **kw)
            decoder.ckpt_chunk = ckpt_decoder
        extra = dict(factor=cfg.svf_factor, steps=cfg.svf_steps, residual=cfg.svf_residual,
                     fullres_chunk=fullres_chunk) if svf else {}
        self.deformation = DEFORMATION_MODELS[cfg.deformation](decoder, self.grid, **extra)
        self.stage = STG.ImplicitStage(cfg, self.grid) if cfg.implicit_stage else None
        self.coarse_frozen = False

    def _param_dtype(self):
        return self.encoder.stem.weight.dtype

    def freeze_coarse(self):
        """Mode "stage" (design 4.3): ``requires_grad_(False)`` on every parameter outside
        `stage.TRAINABLE_PREFIXES` (encoder feature heads, stage decoder) and ``coarse_frozen`` True,
        so `encode` runs the trunk and the velocity head without grad. ValueError without a stage."""
        if self.stage is None:
            raise ValueError("freeze_coarse needs a model with an implicit stage (ModelConfig implicit_stage)")
        for name, p in self.named_parameters():
            if not name.startswith(STG.TRAINABLE_PREFIXES):
                p.requires_grad_(False)
        self.coarse_frozen = True

    def encode(self, images, chunk=None, store_device=None, amp=False, heads=True):
        """images [N, 1, X, Y, Z] on the template grid -> GroupFeatures in the parameter dtype
        (float32; AMP runs the CNN under fp16 autocast on CUDA and casts the outputs, including
        the velocity, back). ``heads`` False skips the feature heads (`GroupUNet.forward`); with a
        frozen coarse model (`freeze_coarse`) the trunk and the velocity head run without grad."""
        if tuple(images.shape[2:]) != self.grid.shape:
            raise ValueError("image shape {} does not match grid_shape {}".format(
                tuple(images.shape[2:]), self.grid.shape))
        dev_type = self.encoder.stem.weight.device.type
        with compat.autocast(amp and dev_type == "cuda", device_type=dev_type):
            feats = self.encoder(images, chunk=chunk, store_device=store_device, heads=heads,
                                 trunk_grad=not self.coarse_frozen)
        return feats.to(dtype=self._param_dtype())

    def _coarse_only(self, name):
        if self.stage is not None:
            raise ValueError(STG.unsupported_message(self.cfg, "GroupRegNet." + name)
                             + "; the stage paths read the coarse part through deformation.coarse / "
                               "fields.dense_maps")

    def maps(self, feats, x_mm, subject_chunk=None):
        """x_mm [K, 3] template points -> T_i(x) [N, K, 3] mm."""
        self._coarse_only("maps")
        return self.deformation.maps(feats, x_mm, subject_chunk)

    def maps_parts(self, feats, x_mm, subject_chunk=None):
        """x_mm [K, 3] -> `deformation.DeformationParts` (maps plus the parts the regularisers use)."""
        self._coarse_only("maps_parts")
        return self.deformation.forward_parts(feats, x_mm, subject_chunk)

    def forward(self, images, x_mm):
        self._coarse_only("forward")
        feats = self.encode(images)
        return self.maps(feats, x_mm), feats

    def n_parameters(self):
        return int(sum(p.numel() for p in self.parameters()))


def build_model(cfg, **kw):
    return GroupRegNet(cfg, **kw)
