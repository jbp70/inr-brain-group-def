"""CNN group encoder `GroupUNet` with exact chunked (streamed) forward (design 4.1).

Per subject the encoder sees the 1 mm image [N, 1, X, Y, Z]; a stride-2 stem brings it to
2 mm, then U-Net levels at 2, 4, ..., 2^L mm (L = len(enc_widths)) and a decoder back to 2 mm.
Group information enters through group blocks, which add the group mean (over the N subjects)
of their normalized, activated input to the convolution (sibling GroupConvBlock / MultiMorph
GroupBlock). Feature heads at ``feature_scales`` (downsampling factors relative to the input
grid, = mm at 1 mm spacing) produce the `GroupFeatures` the point decoder samples.

Streaming: ``forward(images, chunk=c)`` runs every op over subject chunks of size c and stores
the activations on ``store_device``. A group block makes two passes (pass 1 sums its
pre-activation over all chunks, pass 2 recomputes it per chunk and adds the conv of the mean).
Instance norm is per image, so the chunked output equals the unchunked one up to rounding.

Velocity head (``velocity_factor`` > 0, deformation ``svf_coarse``, design 5.4): a zero-initialised
norm -> act -> conv block on the decoder output of the level with that factor gives a 3-channel
stationary velocity (mm) per subject, `GroupFeatures.velocity`. With a velocity head the feature
heads may be omitted (``feature_scales=()``), and decoder stages below the lowest level that is
read are not built. ``velocity_factor`` 0 builds exactly the original modules.

1 mm velocity head (``velocity_factor`` 1, cascade design 6.1): the stem has stride 2, so a 1 mm
image stem ``full_stem`` (Conv3d(in_ch, FULLRES_WIDTH, 3)) is added and the zero-initialised head
reads concat(trilinear upsample of the 2 mm decoder output to the image size, full_stem(images)).
In training with grad and ``ckpt`` the head runs per subject chunk of ``fullres_chunk``, each
chunk one checkpoint; the streaming path runs it per encoder chunk.

Optional calls for the implicit group stage (implicit-group-stage design 4.2, 4.3):
``forward(..., heads=False)`` skips the feature heads (later cascade passes), ``trunk_grad=False``
runs everything but the feature heads without grad (frozen coarse model). The defaults run the
original code.
"""
import contextlib
from dataclasses import dataclass, field
from typing import List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from . import compat

GROUP_BLOCKS = ("decoder", "all", "none")
NORMS = ("instance", "none")
FULLRES_WIDTH = 8  # channels of the 1 mm image stem of the velocity_factor 1 head


class Block(nn.Module):
    """norm -> LeakyReLU -> [concat(x, group mean of x)] -> Conv3d (``kernel``, 'same' padding).

    With ``group`` the conv weight has 2 x in_ch input channels, but the block never builds the
    concatenated tensor: it computes conv_a(pre) + conv_b(mean) + bias with the two halves of the
    one weight (`conv_with_mean`), in the whole-group and the chunked path alike."""

    def __init__(self, in_ch, out_ch, stride=1, group=False, norm="instance", slope=0.2, kernel=3):
        super().__init__()
        if norm not in NORMS:
            raise ValueError("norm must be one of {}, got {!r}".format(NORMS, norm))
        self.in_ch = int(in_ch)
        self.group = bool(group)
        self.stride = int(stride)
        self.padding = int(kernel) // 2
        self.norm = nn.InstanceNorm3d(self.in_ch, affine=True) if norm == "instance" else nn.Identity()
        self.act = nn.LeakyReLU(slope)
        self.conv = nn.Conv3d(self.in_ch * (2 if self.group else 1), out_ch, kernel,
                              stride=self.stride, padding=self.padding)
        nn.init.kaiming_normal_(self.conv.weight, a=slope, nonlinearity="leaky_relu")
        nn.init.zeros_(self.conv.bias)

    def pre(self, x):
        """norm -> act (the part a group block averages over the subjects)."""
        return self.act(self.norm(x))

    def conv_with_mean(self, pre, mean):
        """conv(concat(pre, mean)) as conv_a(pre) + conv_b(mean) + bias; mean [1, C, ...]."""
        w = self.conv.weight
        c = self.in_ch
        y = F.conv3d(pre, w[:, :c], None, self.stride, self.padding)
        return y + F.conv3d(mean, w[:, c:], self.conv.bias, self.stride, self.padding)

    def forward(self, x):
        pre = self.pre(x)
        if self.group:
            return self.conv_with_mean(pre, pre.mean(0, keepdim=True))
        return self.conv(pre)


@dataclass
class GroupFeatures:
    """Encoder output for one group.

    ``grids``: per scale [N, C, ...] subject feature grids; ``means``: per scale [1, C, ...]
    group means of the grids; ``factors``: downsampling factors of the grids relative to the
    input grid (`coords.sample_features`); ``velocity``: [N, 3, ...] coarse velocities (mm) of
    the velocity head at ``velocity_factor`` (None without a head); ``cache``: per-group results
    of the deformation model (e.g. the integrated coarse field), dropped by `to`."""
    grids: List[torch.Tensor]
    means: List[torch.Tensor]
    factors: Tuple[int, ...]
    velocity: Optional[torch.Tensor] = None
    velocity_factor: int = 0
    cache: dict = field(default_factory=dict, repr=False, compare=False)

    @property
    def n_subjects(self):
        if self.grids:
            return int(self.grids[0].shape[0])
        if self.velocity is not None:
            return int(self.velocity.shape[0])
        raise ValueError("GroupFeatures holds no subject tensor (no grids and no velocity)")

    def to(self, device=None, dtype=None):
        kw = {}
        if device is not None:
            kw["device"] = device
        if dtype is not None:
            kw["dtype"] = dtype
        vel = self.velocity.to(**kw) if self.velocity is not None else None
        return GroupFeatures([g.to(**kw) for g in self.grids], [m.to(**kw) for m in self.means],
                             tuple(self.factors), velocity=vel, velocity_factor=int(self.velocity_factor))


class GroupUNet(nn.Module):
    """CNN group encoder (design 4.1).

    Args:
      in_ch: image channels (1).
      enc_widths: channel widths of the levels at 2, 4, ..., 2^L mm; the decoder mirrors them.
      group_blocks: 'decoder' (bottleneck and decoder stages are group blocks), 'all' (every
        block except the stem and the feature heads) or 'none'.
      norm: 'instance' or 'none'.
      feature_scales: downsampling factors of the feature heads, each 2^(l+1) for a level l.
      feature_dim: channels per feature head.
      ckpt: gradient checkpointing per block (whole-group path, training with grad only).
      velocity_factor: 0 = no velocity head; otherwise the factor 2^(l+1) of the level whose
        decoder output feeds the zero-initialised velocity head (3 channels, mm); 1 = the 1 mm head
        on the upsampled 2 mm decoder output and a 1 mm image stem (module docstring).
      fullres_chunk: subject chunk of the checkpointed 1 mm head (velocity_factor 1 only).
    """

    def __init__(self, in_ch=1, enc_widths=(16, 32, 64, 96, 128), group_blocks="decoder",
                 norm="instance", feature_scales=(2, 4, 8), feature_dim=32, ckpt=False, slope=0.2,
                 velocity_factor=0, fullres_chunk=4):
        super().__init__()
        if group_blocks not in GROUP_BLOCKS:
            raise ValueError("group_blocks must be one of {}, got {!r}".format(GROUP_BLOCKS, group_blocks))
        w = tuple(int(v) for v in enc_widths)
        n_levels = len(w)
        if n_levels < 1:
            raise ValueError("enc_widths must not be empty")
        level_of = {2 ** (l + 1): l for l in range(n_levels)}
        vf = int(velocity_factor)
        if vf not in (0, 1) and vf not in level_of:
            raise ValueError("velocity_factor {} must be 0, 1 or in {}".format(vf, sorted(level_of)))
        if int(fullres_chunk) < 1:
            raise ValueError("fullres_chunk must be >= 1, got {}".format(fullres_chunk))
        self.fullres_chunk = int(fullres_chunk)
        bad = [s for s in feature_scales if int(s) not in level_of]
        if bad or (not feature_scales and vf == 0):
            raise ValueError("feature_scales {} must be in {} and non-empty unless a velocity head is "
                             "built".format(tuple(feature_scales), sorted(level_of)))
        self.enc_widths = w
        self.feature_scales = tuple(int(s) for s in feature_scales)
        self.head_levels = tuple(level_of[s] for s in self.feature_scales)
        self.ckpt = bool(ckpt)
        self.velocity_factor = vf
        # The 1 mm head (vf 1) reads the 2 mm decoder output outs[0].
        self.vel_level = (0 if vf == 1 else level_of[vf]) if vf else None
        # Lowest level whose decoder output is read; stages below it are unused. Only pruned with a
        # velocity head, so velocity_factor 0 keeps the original modules (and checkpoint keys).
        self.min_level = min(self.head_levels + (self.vel_level,)) if vf else 0
        g_enc = group_blocks == "all"
        g_dec = group_blocks in ("all", "decoder")

        def block(i, o, stride=1, group=False, kernel=3):
            return Block(i, o, stride=stride, group=group, norm=norm, slope=slope, kernel=kernel)

        self.stem = nn.Conv3d(in_ch, w[0], 3, stride=2, padding=1)
        nn.init.kaiming_normal_(self.stem.weight, a=slope, nonlinearity="leaky_relu")
        nn.init.zeros_(self.stem.bias)
        # enc[l]: the block of level l (the last one is the bottleneck); down[l - 1]: level l-1 -> l.
        self.enc = nn.ModuleList([block(w[l], w[l], group=g_enc or (g_dec and l == n_levels - 1))
                                  for l in range(n_levels)])
        self.down = nn.ModuleList([block(w[l - 1], w[l], stride=2, group=g_enc) for l in range(1, n_levels)])
        # dec[l]: upsample level l+1, concat the level-l skip, block -> w[l] (l = 0 .. L-2);
        # nn.Identity placeholders (no parameters) below min_level.
        self.dec = nn.ModuleList([block(w[l + 1] + w[l], w[l], group=g_dec) if l >= self.min_level
                                  else nn.Identity() for l in range(n_levels - 1)])
        self.heads = nn.ModuleList([block(w[l], feature_dim, kernel=1) for l in self.head_levels])
        if vf == 1:
            self.full_stem = nn.Conv3d(in_ch, FULLRES_WIDTH, 3, padding=1)
            nn.init.kaiming_normal_(self.full_stem.weight, a=slope, nonlinearity="leaky_relu")
            nn.init.zeros_(self.full_stem.bias)
            self.vel_head = block(w[0] + FULLRES_WIDTH, 3, kernel=3)
            nn.init.zeros_(self.vel_head.conv.weight)  # identity deformation at initialisation
            nn.init.zeros_(self.vel_head.conv.bias)
        elif vf:
            self.vel_head = block(w[self.vel_level], 3, kernel=3)
            nn.init.zeros_(self.vel_head.conv.weight)  # identity deformation at initialisation
            nn.init.zeros_(self.vel_head.conv.bias)
        else:
            self.vel_head = None

    # ----------------------------------------------------------------------------------------
    @staticmethod
    def _up_cat(h, skip):
        up = F.interpolate(h, size=skip.shape[2:], mode="trilinear", align_corners=False)
        return torch.cat([up, skip], dim=1)

    def _call(self, fn, *args):
        if self.ckpt and self.training and torch.is_grad_enabled():
            return compat.checkpoint(fn, *args)
        return fn(*args)

    def _vel_fullres(self, out0, images):
        """1 mm velocity head: concat(upsampled 2 mm decoder output, full_stem(images)) -> vel_head."""
        up = F.interpolate(out0, size=images.shape[2:], mode="trilinear", align_corners=False)
        return self.vel_head(torch.cat([up, self.full_stem(images)], dim=1))

    def _vel_fullres_group(self, out0, images):
        """The 1 mm head over the whole group; per subject chunk of ``fullres_chunk``, each chunk
        one checkpoint, in training with grad and ``ckpt``."""
        if not (self.ckpt and self.training and torch.is_grad_enabled()):
            return self._vel_fullres(out0, images)
        n = int(images.shape[0])
        c = self.fullres_chunk
        return torch.cat([compat.checkpoint(self._vel_fullres, out0[s:s + c], images[s:s + c])
                          for s in range(0, n, c)], dim=0)

    def forward(self, images, chunk=None, store_device=None, heads=True, trunk_grad=True):
        """images [N, in_ch, X, Y, Z] -> GroupFeatures.

        ``chunk`` None: the whole group at once. ``chunk`` c: exact streaming over subject chunks
        of size c, activations and outputs stored on ``store_device`` (default: the parameters'
        device). The chunked path does not use autograd internals; wrap it in torch.no_grad().

        ``heads`` False: the feature heads are skipped and the result has the layout of a model
        without heads, GroupFeatures([], [], (), velocity, velocity_factor). ``trunk_grad`` False
        (whole-group path): stem .. decoder and the velocity head run under torch.no_grad(), the
        feature heads with grad (a frozen coarse model under the implicit stage, design 4.3)."""
        if images.dim() != 5:
            raise ValueError("images must be [N, C, X, Y, Z], got {}".format(tuple(images.shape)))
        if chunk is not None:
            return self._forward_chunked(images, int(chunk), store_device, heads=heads)
        no_grad = contextlib.nullcontext if trunk_grad else torch.no_grad
        with no_grad():
            n_levels = len(self.enc_widths)
            h = self._call(self.stem, images)
            skips = []
            for l in range(n_levels):
                if l > 0:
                    h = self._call(self.down[l - 1], h)
                h = self._call(self.enc[l], h)
                skips.append(h)
            outs = {n_levels - 1: h}
            for l in range(n_levels - 2, self.min_level - 1, -1):
                h = self._call(lambda a, b, blk=self.dec[l]: blk(self._up_cat(a, b)), h, skips[l])
                outs[l] = h
        grids = [self._call(head, outs[l]) for head, l in zip(self.heads, self.head_levels)] if heads else []
        with no_grad():
            if self.velocity_factor == 1:
                vel = self._vel_fullres_group(outs[0], images)
            else:
                vel = self._call(self.vel_head, outs[self.vel_level]) if self.velocity_factor else None
        return GroupFeatures(grids, [g.mean(0, keepdim=True) for g in grids], self.feature_scales if heads else (),
                             velocity=vel, velocity_factor=self.velocity_factor)

    def _forward_chunked(self, images, chunk, store_device, heads=True):
        if chunk < 1:
            raise ValueError("chunk must be >= 1, got {}".format(chunk))
        dev = self.stem.weight.device
        store = torch.device(store_device) if store_device is not None else dev
        n = int(images.shape[0])
        bounds = [(s, min(s + chunk, n)) for s in range(0, n, chunk)]

        def run(blk, make_input):
            """Apply ``blk`` to every chunk; make_input(i) gives chunk i's input on ``dev``."""
            if not getattr(blk, "group", False):
                return [blk(make_input(i)).to(store) for i in range(len(bounds))]
            acc = None
            for i in range(len(bounds)):  # pass 1: sum of the pre-activation over all subjects
                pre = blk.pre(make_input(i))
                acc_dtype = torch.float64 if pre.dtype == torch.float64 else torch.float32
                s = pre.sum(0, keepdim=True, dtype=acc_dtype)
                acc = s if acc is None else acc + s
            mean = (acc / n).to(pre.dtype)
            del pre
            return [blk.conv_with_mean(blk.pre(make_input(i)), mean).to(store)  # pass 2
                    for i in range(len(bounds))]

        def from_list(xs):
            return lambda i: xs[i].to(dev)

        n_levels = len(self.enc_widths)
        h = run(self.stem, lambda i: images[bounds[i][0]:bounds[i][1]].to(dev))
        skips = []
        for l in range(n_levels):
            if l > 0:
                h = run(self.down[l - 1], from_list(h))
            h = run(self.enc[l], from_list(h))
            skips.append(h)
        outs = {n_levels - 1: h}
        for l in range(n_levels - 2, self.min_level - 1, -1):
            h = run(self.dec[l], lambda i, a=h, b=skips[l]: self._up_cat(a[i].to(dev), b[i].to(dev)))
            outs[l] = h
        grids = [torch.cat(run(head, from_list(outs[l])), dim=0)
                 for head, l in zip(self.heads, self.head_levels)] if heads else []
        vel = None
        if self.velocity_factor == 1:
            vel = torch.cat([self._vel_fullres(outs[0][i].to(dev), images[s:e].to(dev)).to(store)
                             for i, (s, e) in enumerate(bounds)], dim=0)
        elif self.velocity_factor:
            vel = torch.cat(run(self.vel_head, from_list(outs[self.vel_level])), dim=0)
        return GroupFeatures(grids, [g.mean(0, keepdim=True) for g in grids], self.feature_scales if heads else (),
                             velocity=vel, velocity_factor=self.velocity_factor)
