"""ModelConfig and GroupRegNet = GroupUNet encoder + deformation model (design 4.5)."""
from dataclasses import asdict, dataclass, fields
from typing import Tuple

import torch.nn as nn

from . import compat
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

    @property
    def cond_dim(self):
        """Decoder conditioning width: subject + group-mean features over all scales."""
        return 2 * int(self.feature_dim) * len(self.feature_scales)


class GroupRegNet(nn.Module):
    """Encoder + deformation model. ``ckpt_encoder``: per-block checkpointing of the encoder;
    ``ckpt_decoder``: point-chunk checkpointing of the decoder (rows of the flattened batch)."""

    def __init__(self, cfg, ckpt_encoder=False, ckpt_decoder=None):
        super().__init__()
        cfg.validate()
        self.cfg = cfg
        self.grid = Grid(cfg.grid_shape, cfg.spacing)
        self.encoder = GroupUNet(in_ch=1, enc_widths=cfg.enc_widths, group_blocks=cfg.group_blocks,
                                 norm=cfg.norm, feature_scales=cfg.feature_scales,
                                 feature_dim=cfg.feature_dim, ckpt=ckpt_encoder)
        if cfg.decoder == "fourier":
            kw = dict(hidden=cfg.hidden, layers=cfg.layers, n_freqs=cfg.n_freqs)
        else:
            kw = dict(hidden=cfg.hidden, layers=cfg.layers, omega0=cfg.omega0)
        decoder = build_decoder(cfg.decoder, cfg.cond_dim, **kw)
        decoder.ckpt_chunk = ckpt_decoder
        self.deformation = DEFORMATION_MODELS[cfg.deformation](decoder, self.grid)

    def _param_dtype(self):
        return self.encoder.stem.weight.dtype

    def encode(self, images, chunk=None, store_device=None, amp=False):
        """images [N, 1, X, Y, Z] on the template grid -> GroupFeatures in the parameter dtype
        (float32; AMP runs the CNN under fp16 autocast on CUDA and casts the outputs back)."""
        if tuple(images.shape[2:]) != self.grid.shape:
            raise ValueError("image shape {} does not match grid_shape {}".format(
                tuple(images.shape[2:]), self.grid.shape))
        dev_type = self.encoder.stem.weight.device.type
        with compat.autocast(amp and dev_type == "cuda", device_type=dev_type):
            feats = self.encoder(images, chunk=chunk, store_device=store_device)
        return feats.to(dtype=self._param_dtype())

    def maps(self, feats, x_mm, subject_chunk=None):
        """x_mm [K, 3] template points -> T_i(x) [N, K, 3] mm."""
        return self.deformation.maps(feats, x_mm, subject_chunk)

    def forward(self, images, x_mm):
        feats = self.encode(images)
        return self.maps(feats, x_mm), feats

    def n_parameters(self):
        return int(sum(p.numel() for p in self.parameters()))


def build_model(cfg, **kw):
    return GroupRegNet(cfg, **kw)
