"""Memory-lean streamed inference for large groups (scaling benchmark, scripts/scaling_bench.py
``--path stream``). Nothing here changes the default training / validation / predict code.

`inrgroup.predict` keeps, for the whole group at once: every stored activation of the chunked
encoder (all levels' skips and decoder outputs, ~142 MB per subject at 1 mm with the default
widths), the integrated displacement u of every subject on the device (`SVFCoarse.coarse`;
with ``--svf-integration-grid fine`` [N, 3, 160, 224, 192] float32 = 82.6 MB per subject) and
the dense forward fields in host RAM (82.6 MB per subject, more with --two-pass). At N = 708 the
GPU part alone is ~58 GB. This module provides the pieces of a path that keeps none of these:

* `encode_streamed`: the chunked GroupUNet forward of `encoder.GroupUNet._forward_chunked` with
  the same ops in the same order (bit-identical `GroupFeatures`), but every stored activation
  chunk is released after its last consumer, so the stored peak is about one 2 mm skip plus one
  2 mm decoder output per subject instead of all levels' activations (`store_bytes_per_subject`).
  With a cpu store and a cuda device the store copies are non-blocking into pinned host memory
  (same values, no per-chunk host synchronisation); the 1 mm velocity head (velocity factor 1) is
  supported; the images may come from a provider callable per encoder chunk (e.g. the moved
  images of an earlier cascade pass, generated on the fly instead of stored);
* `subset_features`: a GroupFeatures view of a subject chunk for ``svf_coarse`` without a
  residual whose cache holds the full-group mean velocity, so `fields.dense_maps` /
  `SVFCoarse.invert` on a chunk give the bits of the whole-group call;
* `SVFFieldStream`: dense forward / inverse fields [c, X, Y, Z, 3] (mm, template grid) of a
  subject chunk for ``svf_coarse`` without a residual, integrated from the group-centred
  velocities with the model's inference settings (`SVFCoarse.set_integration`): fwd = exp(v_i -
  vbar), inv = exp(-(v_i - vbar)), on the velocity grid read at the voxel centres ("coarse") or
  on the template grid ("fine"). These are the fields of `fields.dense_maps` / `SVFCoarse.invert`
  up to float rounding (dense_maps forms (x + u(x)) - x; tests compare within 1e-4 mm), without
  the whole-group cache.
"""
from collections import Counter

import torch

from . import svf as SVF
from .coords import coarse_shape, sample_features, voxel_center_points
from .deformation import SVFCoarse
from .encoder import GroupFeatures

FLOAT_BYTES = 4


# ------------------------------------------------------------------ encoder
def _bounds(n, chunk):
    return [(s, min(s + chunk, n)) for s in range(0, n, chunk)]


def encode_streamed(model, images, chunk, store_device=None, n=None, pin_memory=None, info=None):
    """GroupFeatures of a group by exact streaming over subject chunks of ``chunk`` (no grad),
    activations on ``store_device`` (default: the parameters' device), each released after its
    last use. Equal to ``model.encode(images, chunk=chunk, store_device=store_device)`` (fp32, no
    AMP) bit for bit, whatever ``pin_memory`` is.

    ``images``: a tensor [N, C, X, Y, Z], or a callable ``(i0, i1) -> [i1 - i0, C, X, Y, Z]``
    tensor on any device (then ``n`` = N is required); the callable is called once per encoder
    chunk for the stem and, with the 1 mm velocity head (velocity factor 1), once more for the
    head, and every returned chunk is shape-checked.

    ``pin_memory`` (None = True): with a cpu store and a cuda compute device, every store write is
    a non-blocking device-to-host copy into pinned memory and every store read a non-blocking
    host-to-device copy, all on the current stream (stream order keeps them safe); the device is
    synchronised before the host-side concatenation and the cached pinned blocks are released
    afterwards. PyTorch's host caching allocator rounds pinned blocks up to powers of two, so the
    host store can take up to ~2x its size while the encode runs. Otherwise (False, or any other
    store / device) the copies are blocking. ``info`` (dict, optional) receives ``pinned`` (bool)
    and ``chunks`` (number of encoder chunks)."""
    enc = model.encoder
    shape = tuple(model.grid.shape)
    chunk = int(chunk)
    if chunk < 1:
        raise ValueError("chunk must be >= 1, got {}".format(chunk))
    if callable(images):
        if n is None:
            raise ValueError("n (the group size) is required when images is a callable")
        n = int(n)
        if n < 1:
            raise ValueError("n must be >= 1, got {}".format(n))
        provider = images
        in_ch = int(enc.stem.in_channels)
    else:
        if images.dim() != 5:
            raise ValueError("images must be [N, C, X, Y, Z], got {}".format(tuple(images.shape)))
        if tuple(images.shape[2:]) != shape:
            raise ValueError("image shape {} does not match grid_shape {}".format(
                tuple(images.shape[2:]), shape))
        if n is not None and int(n) != int(images.shape[0]):
            raise ValueError("n {} does not match the {} images".format(n, int(images.shape[0])))
        n = int(images.shape[0])
        provider = None
    dev = enc.stem.weight.device
    store = torch.device(store_device) if store_device is not None else dev
    bounds = _bounds(n, chunk)
    nb = len(bounds)
    pin = (True if pin_memory is None else bool(pin_memory)) and store.type == "cpu" and dev.type == "cuda"
    if isinstance(info, dict):
        info["pinned"] = pin
        info["chunks"] = nb
    nbk = {"non_blocking": True} if pin else {}

    def put(t):
        return t.to(store, **nbk)

    def get(t):
        return t.to(dev, **nbk)

    def image_chunk(i):
        s, e = bounds[i]
        if provider is None:
            return images[s:e].to(dev)
        x = provider(s, e)
        want = (e - s, in_ch) + shape
        if not torch.is_tensor(x) or tuple(x.shape) != want:
            raise ValueError("the image provider returned {} for subjects [{}, {}), expected a tensor {}".format(
                tuple(x.shape) if torch.is_tensor(x) else type(x).__name__, s, e, want))
        return x.to(dev)

    def run(blk, make_input, release=None):
        """``blk`` over every chunk (two passes for a group block, as `_forward_chunked`);
        release(i) after chunk i's last read."""
        out = []
        if not getattr(blk, "group", False):
            for i in range(nb):
                out.append(put(blk(make_input(i))))
                if release is not None:
                    release(i)
            return out
        acc = None
        for i in range(nb):  # pass 1: sum of the pre-activation over all subjects
            pre = blk.pre(make_input(i))
            acc_dtype = torch.float64 if pre.dtype == torch.float64 else torch.float32
            s = pre.sum(0, keepdim=True, dtype=acc_dtype)
            acc = s if acc is None else acc + s
        mean = (acc / n).to(pre.dtype)
        del pre
        for i in range(nb):  # pass 2
            out.append(put(blk.conv_with_mean(blk.pre(make_input(i)), mean)))
            if release is not None:
                release(i)
        return out

    def from_list(xs):
        return lambda i: get(xs[i])

    def dropper(*lists):
        def release(i):
            for xs in lists:
                xs[i] = None
        return release

    with torch.no_grad():
        n_levels = len(enc.enc_widths)
        h = run(enc.stem, image_chunk)
        skips = []
        for l in range(n_levels):
            if l > 0:
                h = run(enc.down[l - 1], from_list(h))      # input skips[l - 1]: the decoder reads it later
            h = run(enc.enc[l], from_list(h), dropper(h))   # the stem / down output: last use
            skips.append(h)
        read = Counter(enc.head_levels)
        if enc.velocity_factor:
            read[enc.vel_level] += 1
        outs = {n_levels - 1: h}
        a = b = None
        for l in range(n_levels - 2, enc.min_level - 1, -1):
            a, b = h, skips[l]
            drop = (b,) if read[l + 1] else (a, b)          # level l + 1 output kept only if a head reads it
            h = run(enc.dec[l], lambda i, a=a, b=b: enc._up_cat(get(a[i]), get(b[i])), dropper(*drop))
            skips[l] = None
            if not read[l + 1]:
                outs.pop(l + 1, None)
            outs[l] = h
        del a, b, h
        skips = None
        left = Counter(read)

        def take(l):
            left[l] -= 1
            return dropper(outs[l]) if left[l] == 0 else None

        def cat(xs):
            if pin:
                torch.cuda.synchronize(dev)   # the non-blocking copies into the host store have landed
            return torch.cat(xs, dim=0)

        grids = [cat(run(head, from_list(outs[l]), take(l))) for head, l in zip(enc.heads, enc.head_levels)]
        vel = None
        if enc.velocity_factor == 1:   # the 1 mm head per encoder chunk, as GroupUNet._forward_chunked
            out0, release = outs[0], take(0)
            vel = []
            for i in range(nb):
                vel.append(put(enc._vel_fullres(get(out0[i]), image_chunk(i))))
                if release is not None:
                    release(i)
            del out0
            vel = cat(vel)
        elif enc.velocity_factor:
            vel = cat(run(enc.vel_head, from_list(outs[enc.vel_level]), take(enc.vel_level)))
        outs = None
        feats = GroupFeatures(grids, [g.mean(0, keepdim=True) for g in grids], enc.feature_scales,
                              velocity=vel, velocity_factor=enc.velocity_factor)
    if pin and hasattr(torch._C, "_host_emptyCache"):
        torch._C._host_emptyCache()       # release the cached pinned blocks
    return feats.to(dtype=model._param_dtype())


def subset_features(deformation, feats, i0, i1):
    """GroupFeatures view of subjects [i0, i1) of ``feats`` for an ``svf_coarse`` deformation
    without a residual: the velocity rows (a slice, no copy) and a cache that already holds the
    full-group mean velocity under ("vbar", device, False), so `fields.dense_maps` /
    `SVFCoarse.invert` on the view give the same bits as on the whole group (they centre with that
    vbar). The vbar is computed once (and cached in ``feats``) under no_grad; callers must run
    dense_maps / invert under no_grad too (both do) so the cache key matches."""
    if not isinstance(deformation, SVFCoarse) or deformation.residual:
        raise ValueError("subset_features needs an svf_coarse deformation without a residual, got {}{}".format(
            getattr(deformation, "name", type(deformation).__name__),
            " with a residual" if getattr(deformation, "residual", False) else ""))
    v = feats.velocity
    if v is None:
        raise ValueError("subset_features needs GroupFeatures.velocity")
    i0, i1 = int(i0), int(i1)
    if not 0 <= i0 < i1 <= int(v.shape[0]):
        raise ValueError("subjects [{}, {}) out of range for a group of {}".format(i0, i1, int(v.shape[0])))
    with torch.no_grad():
        vbar = deformation._vbar(feats)
    sub = GroupFeatures([], [], (), velocity=v[i0:i1], velocity_factor=feats.velocity_factor)
    sub.cache[("vbar", v.device, False)] = vbar
    return sub


def _level_shapes(model):
    enc = model.encoder
    return [coarse_shape(model.grid.shape, 2 ** (l + 1)) for l in range(len(enc.enc_widths))]


def _vox(shape):
    return int(shape[0]) * int(shape[1]) * int(shape[2])


def store_bytes_per_subject(model):
    """Per-subject bytes (float32) of the encoder activations kept on the store device:
    ``full`` = what `GroupUNet._forward_chunked` holds at its end (every skip, every decoder
    output, the heads and the velocity); ``streamed_peak`` = the `encode_streamed` peak at
    chunk granularity (max over the blocks of the activations still needed, a block's input
    released chunk by chunk as its output grows; one chunk's working memory not included);
    ``outputs`` = the returned feature grids + velocity."""
    enc = model.encoder
    shapes = _level_shapes(model)
    w = enc.enc_widths
    act = [w[l] * _vox(shapes[l]) * FLOAT_BYTES for l in range(len(w))]
    n_levels = len(w)
    heads = sum(enc.heads[k].conv.out_channels * _vox(shapes[l]) * FLOAT_BYTES
                for k, l in enumerate(enc.head_levels))
    vel = 3 * _vox(shapes[enc.vel_level]) * FLOAT_BYTES if enc.velocity_factor else 0
    full = sum(act) + sum(act[l] for l in range(enc.min_level, n_levels - 1)) + heads + vel
    # streamed, chunk granularity (a released input chunk makes room for the next output chunk):
    # encoder block at level l: the skips below l + max(input, output) = skips below l + act[l]
    peak, skips = 0, 0
    for l in range(n_levels):
        peak = max(peak, skips + act[l])
        skips += act[l]
    # decoder block at level l: the skips up to l + the previous output + outputs kept for a head
    # (skip l and the previous output shrink while the output, as large as skip l, grows)
    read = set(enc.head_levels) | ({enc.vel_level} if enc.velocity_factor else set())
    skips -= act[n_levels - 1]
    prev, kept = act[n_levels - 1], 0
    for l in range(n_levels - 2, enc.min_level - 1, -1):
        peak = max(peak, skips + prev + kept)
        skips -= act[l]
        if (l + 1) in read:
            kept += prev
        prev = act[l]
    peak = max(peak, kept + prev + heads + vel)       # heads / velocity (unread skips are dropped)
    return {"full": int(full), "streamed_peak": int(peak), "outputs": int(heads + vel)}


# ------------------------------------------------------------------ svf fields
class SVFFieldStream(object):
    """Dense fwd / inv fields of subject chunks for an ``svf_coarse`` deformation without a
    residual (module docstring), from ``feats.velocity`` and the group mean (`SVFCoarse._vbar`)
    under the deformation's `set_integration` settings. Fields are float32 [c, X, Y, Z, 3] mm on
    ``device``."""

    def __init__(self, deformation, feats, device):
        if not isinstance(deformation, SVFCoarse):
            raise ValueError("the streamed path needs an svf_coarse model, got {}".format(
                getattr(deformation, "name", type(deformation).__name__)))
        if deformation.residual:
            raise ValueError("the streamed path supports svf_coarse without a residual only (the residual needs "
                             "the whole group at every point); use --path predict")
        if deformation._int_steps() < 1:
            raise ValueError("the streamed path needs >= 1 integration step (steps 0 inverts by fixed point)")
        self.d = deformation
        self.grid = deformation.grid
        self.device = torch.device(device)
        self.v = deformation._velocity(feats)
        self.vbar = deformation._vbar(feats).to(self.device)
        self.n = int(self.v.shape[0])
        self._x = None

    def _points(self, dtype):
        if self._x is None or self._x.dtype != dtype:
            self._x = voxel_center_points(self.grid, device=self.device, dtype=dtype)
        return self._x

    def centred(self, i0, i1):
        """alpha (v_i - vbar) of subjects [i0, i1) on the device (velocity grid)."""
        return self.d._scaled(self.v[i0:i1].to(self.device) - self.vbar)

    def _integrate(self, vc, sign):
        d, c = self.d, int(vc.shape[0])
        if d.integration_grid == "coarse":
            u = SVF.integrate_svf(vc if sign > 0 else -vc, d.coarse_spacing, d._int_steps())
            s = sample_features([u], (d.factor,), self._points(u.dtype), self.grid)
            return s.reshape((c,) + self.grid.shape + (3,)).float()
        up = d._upsample(vc)
        u = SVF.integrate_svf(up if sign > 0 else -up, self.grid.spacing, d._int_steps())
        return u.permute(0, 2, 3, 4, 1).float()

    def forward(self, i0, i1):
        """fwd_i = exp(alpha (v_i - vbar)) - id at the voxel centres, subjects [i0, i1)."""
        with torch.no_grad():
            return self._integrate(self.centred(i0, i1), 1)

    def inverse(self, i0, i1):
        """inv_i = exp(-alpha (v_i - vbar)) - id at the voxel centres (`SVFCoarse.invert`)."""
        with torch.no_grad():
            return self._integrate(self.centred(i0, i1), -1)


def field_bytes(grid):
    """Bytes of one dense float32 [X, Y, Z, 3] field on ``grid``."""
    return 3 * _vox(grid.shape) * FLOAT_BYTES
