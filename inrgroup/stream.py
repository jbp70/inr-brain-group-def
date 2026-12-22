"""Memory-lean streamed inference for large groups (scaling benchmark, scripts/scaling_bench.py
``--path stream``). Nothing here changes the default training / validation / predict code.

`inrgroup.predict` keeps, for the whole group at once: every stored activation of the chunked
encoder (all levels' skips and decoder outputs, ~156 MB per subject at 1 mm with the default
widths), the integrated displacement u of every subject on the device (`SVFCoarse.coarse`;
with ``--svf-integration-grid fine`` [N, 3, 160, 224, 192] float32 = 82.6 MB per subject) and
the dense forward fields in host RAM (82.6 MB per subject, more with --two-pass). At N = 708 the
GPU part alone is ~58 GB. This module provides the pieces of a path that keeps none of these:

* `encode_streamed`: the chunked GroupUNet forward of `encoder.GroupUNet._forward_chunked` with
  the same ops on the same chunk values (bit-identical `GroupFeatures`), but every stored
  activation chunk is released after its last consumer, so the stored peak is about one 2 mm
  skip plus one 2 mm decoder output per subject instead of all levels' activations
  (`store_bytes_per_subject`). The leading non-group blocks run per encoder chunk on the device
  and store only the skips and the chain's last output; with a cpu store and no feature heads the
  velocity head runs right after its decoder block, so that block's output is never stored
  (x2 / V2 at default widths: ~311 instead of ~640 MB host <-> GPU per subject). With a cpu
  store and a cuda device the store copies go through a small ring of reusable pinned staging
  buffers (`StagedCopier`, 4 x 32 MiB, independent of N; same bytes) and released host
  chunks are reused for later chunks of the same shape; with a `SpillDir` the stored activations
  are scratch files on disk (explicit I/O) and the returned features memory-mapped files, so the
  host keeps no O(N) anonymous memory; the 1 mm velocity head (velocity factor 1) is supported; the
  images may come from a provider callable per encoder chunk (e.g. the moved images of an earlier
  cascade pass, generated on the fly instead of stored);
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
import contextlib
import os
import tempfile
from collections import Counter

import numpy as np
import torch

from . import svf as SVF
from .coords import coarse_shape, sample_features, voxel_center_points
from .deformation import SVFCoarse
from .encoder import GroupFeatures

FLOAT_BYTES = 4
STAGE_SLOT_BYTES = 32 * 2 ** 20     # pinned staging slot of StagedCopier
STAGE_SLOTS = 4                     # slots in the ring (pinned host memory = slots x slot bytes)
STAGE_MIN_BYTES = 2 ** 20           # smaller tensors are copied directly (blocking, pageable)
POOL_PER_SHAPE = 2                  # released host chunks kept for reuse per (shape, dtype) in encode_streamed


# ------------------------------------------------------------------ host <-> device copies
def _bytes_view(t):
    """Flat uint8 view of a contiguous tensor (no copy)."""
    return t.reshape(-1).view(torch.uint8)


class StagedCopier(object):
    """Host <-> cuda copies of large tensors through a ring of ``slots`` reusable pinned staging
    buffers of ``slot_bytes`` (pinned memory independent of the data size). Device-to-host:
    pieces are copied asynchronously into the slots and from there (CPU memcpy) into the
    destination while the next pieces are in flight; host-to-device: pieces are copied (CPU
    memcpy) into a slot and asynchronously from there to the device, a slot being reused only
    after its event has completed. All device work runs on the current stream, so stream order
    keeps the device tensors safe; ``to_host`` returns after its data has landed. The bytes are
    copied unchanged. Tensors below ``min_bytes`` use plain blocking ``.to``. Measured on a GTX
    1080 under WSL (110 MB chunks): device-to-host 2.5 -> ~4 GB/s (a fresh pageable destination
    is page-faulted while CUDA's internal staging waits), host-to-device 3.3 -> ~3.9 GB/s."""

    def __init__(self, device, slot_bytes=None, slots=None, min_bytes=None):
        self.device = torch.device(device)
        self.slot_bytes = int(STAGE_SLOT_BYTES if slot_bytes is None else slot_bytes)
        n_slots = int(STAGE_SLOTS if slots is None else slots)
        self.min_bytes = int(STAGE_MIN_BYTES if min_bytes is None else min_bytes)
        if self.slot_bytes < 1 or n_slots < 1:
            raise ValueError("slot_bytes and slots must be >= 1")
        self.slots = [torch.empty(self.slot_bytes, dtype=torch.uint8, pin_memory=True) for _ in range(n_slots)]
        self.events = [None] * n_slots
        self._next = 0
        self.staged_bytes = 0
        self.pinned_bytes = self.slot_bytes * n_slots

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()
        return False

    def _take(self):
        """Index of the next slot, after its last asynchronous copy has completed."""
        s = self._next
        self._next = (s + 1) % len(self.slots)
        if self.events[s] is not None:
            self.events[s].synchronize()
            self.events[s] = None
        return s

    def _record(self, s):
        ev = torch.cuda.Event()
        ev.record()
        self.events[s] = ev
        return ev

    def to_device(self, t):
        """``t`` (cpu) on the device; equal bytes."""
        nb = t.numel() * t.element_size()
        if nb < self.min_bytes or t.device.type != "cpu":
            return t.to(self.device)
        t = t.contiguous()
        out = torch.empty(t.shape, dtype=t.dtype, device=self.device)
        src, dst = _bytes_view(t), _bytes_view(out)
        for a in range(0, nb, self.slot_bytes):
            b = min(a + self.slot_bytes, nb)
            s = self._take()
            buf = self.slots[s][:b - a]
            buf.copy_(src[a:b])
            dst[a:b].copy_(buf, non_blocking=True)
            self._record(s)
        self.staged_bytes += nb
        return out

    def to_host(self, t, out=None):
        """``t`` (device) copied into ``out`` (a contiguous cpu tensor of the same shape and dtype,
        e.g. a `SpillDir` file) or a new pageable tensor; returns it after the copy has landed."""
        if out is None:
            out = torch.empty(t.shape, dtype=t.dtype)
        elif tuple(out.shape) != tuple(t.shape) or out.dtype != t.dtype or out.device.type != "cpu" \
                or not out.is_contiguous():
            raise ValueError("to_host destination %s %s does not match %s %s" % (
                tuple(out.shape), out.dtype, tuple(t.shape), t.dtype))
        nb = t.numel() * t.element_size()
        if nb < self.min_bytes or t.device.type == "cpu":
            out.copy_(t)
            return out
        dst = _bytes_view(out)
        self._d2h(t, lambda a, b, buf: dst[a:b].copy_(buf))
        return out

    def _d2h(self, t, sink):
        """The bytes of device tensor ``t`` piece by piece through the ring: ``sink(a, b, buf)``
        receives bytes [a, b) in the pinned cpu uint8 tensor ``buf`` (valid during the call)."""
        nb = t.numel() * t.element_size()
        src = _bytes_view(t.contiguous())
        pending = []        # (event, a, b, slot), oldest first; at most len(slots)

        def land(entry):
            ev, a, b, s = entry
            ev.synchronize()
            sink(a, b, self.slots[s][:b - a])
            self.events[s] = None

        for a in range(0, nb, self.slot_bytes):
            b = min(a + self.slot_bytes, nb)
            if len(pending) == len(self.slots):
                land(pending.pop(0))        # the oldest pending slot is the next one in the ring
            s = self._take()
            self.slots[s][:b - a].copy_(src[a:b], non_blocking=True)
            pending.append((self._record(s), a, b, s))
        for entry in pending:
            land(entry)
        self.staged_bytes += nb

    def to_file(self, t, f):
        """Write the bytes of ``t`` (device or cpu) to the binary file ``f`` at its position."""
        nb = t.numel() * t.element_size()
        if nb < self.min_bytes or t.device.type == "cpu":
            f.write(_bytes_view(t.detach().cpu().contiguous()).numpy())
            return
        self._d2h(t, lambda a, b, buf: f.write(buf.numpy()))

    def from_file(self, f, shape, dtype):
        """Device tensor [shape] of ``dtype`` read from the binary file ``f`` at its position
        (the bytes `to_file` wrote)."""
        out = torch.empty(shape, dtype=dtype, device=self.device)
        nb = out.numel() * out.element_size()
        if nb < self.min_bytes:
            host = torch.empty(shape, dtype=dtype)
            _readinto(f, _bytes_view(host).numpy())
            return host.to(self.device)
        dst = _bytes_view(out)
        for a in range(0, nb, self.slot_bytes):
            b = min(a + self.slot_bytes, nb)
            s = self._take()
            buf = self.slots[s][:b - a]
            _readinto(f, buf.numpy())
            dst[a:b].copy_(buf, non_blocking=True)
            self._record(s)
        self.staged_bytes += nb
        return out

    def close(self):
        """Wait for the copies in flight and release the pinned slots."""
        for ev in self.events:
            if ev is not None:
                ev.synchronize()
        self.events = [None] * len(self.slots)
        self.slots = []
        if hasattr(torch._C, "_host_emptyCache"):
            torch._C._host_emptyCache()       # return the cached pinned blocks to the system


# ------------------------------------------------------------------ disk spill
def _readinto(f, arr):
    """Fill the contiguous numpy array ``arr`` from the binary file ``f`` (EOFError if short)."""
    mv = memoryview(arr).cast("B")
    got = 0
    while got < len(mv):
        k = f.readinto(mv[got:])
        if not k:
            raise EOFError("spill file ended after %d of %d bytes" % (got, len(mv)))
        got += k


class SpillChunk(object):
    """One stored activation chunk in an unlinked scratch file of a `SpillDir`, written and read
    with explicit file I/O (through the page cache; no memory mapping, no anonymous memory)."""

    def __init__(self, spill, t, copier=None):
        self.shape = tuple(t.shape)
        self.dtype = t.dtype
        self.nbytes = t.numel() * t.element_size()
        self.f = spill.open_file(self.nbytes)
        if copier is not None:
            copier.to_file(t, self.f)
        else:
            self.f.write(_bytes_view(t.detach().cpu().contiguous()).numpy())
        self.f.flush()

    def load(self, device, copier=None):
        """The chunk as a tensor on ``device``."""
        self.f.seek(0)
        if copier is not None:
            return copier.from_file(self.f, self.shape, self.dtype)
        host = torch.empty(self.shape, dtype=self.dtype)
        _readinto(self.f, _bytes_view(host).numpy())
        return host.to(device)

    def close(self):
        if self.f is not None:
            self.f.close()
            self.f = None


class SpillDir(object):
    """Memory-mapped scratch files in a new directory under ``root`` (node-local disk, e.g.
    $TMPDIR): `new` returns a writable cpu tensor backed by a file that is unlinked at once (the
    mapping keeps the data; the disk space is freed when the tensor is freed), so a crash leaves no
    files. Data in the files lives in the page cache, which the kernel can write back and evict,
    instead of anonymous process memory. ``bytes`` / ``files``: totals allocated. `close` removes
    the directory (and files that could not be unlinked while mapped, e.g. on Windows)."""

    def __init__(self, root):
        os.makedirs(root, exist_ok=True)
        self.path = tempfile.mkdtemp(prefix="inr_spill_", dir=root)
        self.bytes = 0
        self.files = 0
        self._left = []

    def array(self, shape, dtype):
        """Writable numpy memmap [shape] of ``dtype`` (numpy dtype), zero-filled."""
        shape = tuple(int(v) for v in shape)
        dtype = np.dtype(dtype)
        if int(np.prod(shape)) == 0:
            return np.zeros(shape, dtype)
        fd, path = tempfile.mkstemp(prefix="spill_", suffix=".bin", dir=self.path)
        os.close(fd)
        arr = np.memmap(path, dtype=dtype, mode="w+", shape=shape)
        try:
            os.remove(path)
        except OSError:
            self._left.append(path)
        self.bytes += arr.nbytes
        self.files += 1
        return arr

    def new(self, shape, dtype=torch.float32):
        """Writable cpu tensor [shape] of torch ``dtype`` backed by a spill file."""
        return torch.from_numpy(self.array(shape, torch.empty(0, dtype=dtype).numpy().dtype))

    def open_file(self, nbytes=0):
        """A new unlinked binary scratch file (``w+b``) for `SpillChunk` (``nbytes`` counted)."""
        fd, path = tempfile.mkstemp(prefix="chunk_", suffix=".bin", dir=self.path)
        f = os.fdopen(fd, "w+b")
        try:
            os.remove(path)
        except OSError:
            self._left.append(path)
        self.bytes += int(nbytes)
        self.files += 1
        return f

    def close(self):
        for p in self._left:
            try:
                os.remove(p)
            except OSError:
                pass
        self._left = []
        try:
            os.rmdir(self.path)
        except OSError:
            pass


# ------------------------------------------------------------------ encoder
def _bounds(n, chunk):
    return [(s, min(s + chunk, n)) for s in range(0, n, chunk)]


def encode_streamed(model, images, chunk, store_device=None, n=None, pin_memory=None, info=None, spill=None):
    """GroupFeatures of a group by exact streaming over subject chunks of ``chunk`` (no grad),
    activations on ``store_device`` (default: the parameters' device), each released after its
    last use. Equal to ``model.encode(images, chunk=chunk, store_device=store_device)`` (fp32, no
    AMP) bit for bit, whatever ``pin_memory`` / ``spill`` are.

    Fewer store round trips, same ops per chunk: the leading chain of non-group blocks (stem ->
    enc[0] -> down[0] -> ... up to the first group block; for group_blocks "decoder" up to
    down[L - 2]) runs chunk by chunk on the device, and only the skips (enc[l] outputs) and the
    chain's last output go to the store. With a cpu store, no feature heads and a velocity head of
    factor >= 2 on the lowest decoder level built (x2, V2), the velocity head runs on each chunk of
    that decoder block's pass 2 as soon as it is produced, so the 2 mm decoder output is never
    stored (the [N, 3, ...] velocity is allocated when that block starts instead of after it;
    cpu pages are committed as it fills). A cuda store keeps the separate velocity-head sweep, so
    its stored peak is unchanged.

    ``images``: a tensor [N, C, X, Y, Z], or a callable ``(i0, i1) -> [i1 - i0, C, X, Y, Z]``
    tensor on any device (then ``n`` = N is required); the callable is called once per encoder
    chunk for the stem and, with the 1 mm velocity head (velocity factor 1), once more for the
    head, and every returned chunk is shape-checked.

    ``pin_memory`` (None = True): with a cpu store and a cuda compute device, the store copies go
    through a `StagedCopier` (pinned memory: 4 x 32 MiB, whatever N is); False (or any other store /
    device): plain blocking ``.to`` copies into pageable memory. ``spill`` (a `SpillDir` or a
    directory, cpu store only): every stored activation chunk is an unlinked scratch file written
    and read with explicit file I/O (`SpillChunk`, freed at its release) and the returned feature
    grids / velocity are memory-mapped spill files, instead of anonymous host memory. The returned feature
    grids and velocity are filled chunk by chunk into a preallocated tensor (no concatenation
    copy). With a cpu store from cuda (no spill) a host chunk released after its last read is
    reused as the destination of a later chunk of the same shape within the same block (no fresh,
    page-faulting allocation; unreused buffers are freed at the end of the block, so the stored
    peak is unchanged). ``info`` (dict, optional) receives ``pinned`` (bool: staged copies used),
    ``chunks`` (encoder chunks), ``pinned_bytes`` (staging ring), ``staged_bytes`` (bytes through
    it), ``spill`` (bool), ``spill_bytes`` (bytes of spill files created by this call),
    ``reused_buffers`` (host chunks reused), ``chain_blocks`` (blocks of the per-chunk leading
    chain, stem included) and ``fused_velocity`` (bool: velocity head run inside its decoder
    block)."""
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
    if spill is not None:
        if store.type != "cpu":
            raise ValueError("spill needs a cpu store, got store device {}".format(store))
        if not isinstance(spill, SpillDir):
            spill = SpillDir(spill)
    bounds = _bounds(n, chunk)
    nb = len(bounds)
    pin = (True if pin_memory is None else bool(pin_memory)) and store.type == "cpu" and dev.type == "cuda"
    copier = StagedCopier(dev) if pin else None
    spill_bytes0 = spill.bytes if spill is not None else 0
    # host chunks released by `dropper` are reused for later chunks of the same shape (cpu store
    # from cuda, no spill): already-touched pages instead of fresh, page-faulting allocations
    pool = {} if store.type == "cpu" and dev.type == "cuda" and spill is None else None
    reused = [0]

    def host_buffer(t):
        if pool is not None:
            free = pool.get((tuple(t.shape), t.dtype))
            if free:
                reused[0] += 1
                return free.pop()
            return torch.empty(t.shape, dtype=t.dtype)
        return None

    def put(t):
        if spill is not None:       # explicit file I/O through the page cache (no mapping)
            return SpillChunk(spill, t, copier)
        if copier is not None:
            return copier.to_host(t, host_buffer(t))
        o = host_buffer(t)
        if o is None:
            return t.to(store)
        o.copy_(t)
        return o

    def put_into(full, s, e, t):
        """chunk output ``t`` of subjects [s, e) into the preallocated ``full``."""
        if copier is not None:
            copier.to_host(t, full[s:e])
        else:
            full[s:e].copy_(t)

    def alloc_full(t):
        shape = (n,) + tuple(t.shape[1:])
        if spill is not None:
            return spill.new(shape, t.dtype)
        return torch.empty(shape, dtype=t.dtype, device=store)

    def get(t):
        if isinstance(t, SpillChunk):
            return t.load(dev, copier)
        return copier.to_device(t) if copier is not None else t.to(dev)

    def image_chunk(i):
        s, e = bounds[i]
        if provider is None:
            return get(images[s:e])
        x = provider(s, e)
        want = (e - s, in_ch) + shape
        if not torch.is_tensor(x) or tuple(x.shape) != want:
            raise ValueError("the image provider returned {} for subjects [{}, {}), expected a tensor {}".format(
                tuple(x.shape) if torch.is_tensor(x) else type(x).__name__, s, e, want))
        return x.to(dev)

    class Sink(object):
        """Chunk outputs as a list of stored chunks, or (``gather``) filled into one preallocated
        [N, ...] tensor on the store (the values of torch.cat of the chunks)."""

        def __init__(self, gather):
            self.gather = gather
            self.out = [] if not gather else None

        def add(self, i, t):
            if not self.gather:
                self.out.append(put(t))
                return
            if self.out is None:
                self.out = alloc_full(t)
            s, e = bounds[i]
            put_into(self.out, s, e, t)

    def end_block():
        if pool is not None:
            pool.clear()          # buffers not reused by this block's outputs are freed

    def run(blk, make_input, release=None, gather=False, then=None):
        """``blk`` over every chunk (two passes for a group block, as `_forward_chunked`);
        release(i) after chunk i's last read. Returns the list of stored chunks, or with
        ``gather`` the [N, ...] tensor. ``then``: a block applied to each output chunk on the
        device before it is stored (its output is stored instead)."""
        sink = Sink(gather)
        post = then if then is not None else (lambda y: y)
        if not getattr(blk, "group", False):
            for i in range(nb):
                sink.add(i, post(blk(make_input(i))))
                if release is not None:
                    release(i)
            end_block()
            return sink.out
        acc = None
        for i in range(nb):  # pass 1: sum of the pre-activation over all subjects
            pre = blk.pre(make_input(i))
            acc_dtype = torch.float64 if pre.dtype == torch.float64 else torch.float32
            s = pre.sum(0, keepdim=True, dtype=acc_dtype)
            acc = s if acc is None else acc + s
        mean = (acc / n).to(pre.dtype)
        del pre
        for i in range(nb):  # pass 2
            sink.add(i, post(blk.conv_with_mean(blk.pre(make_input(i)), mean)))
            if release is not None:
                release(i)
        end_block()
        return sink.out

    def from_list(xs):
        return lambda i: get(xs[i])

    def dropper(*lists):
        def release(i):
            for xs in lists:
                if isinstance(xs[i], SpillChunk):
                    xs[i].close()       # frees the disk space of the unlinked file
                elif pool is not None and xs[i] is not None:
                    free = pool.setdefault((tuple(xs[i].shape), xs[i].dtype), [])
                    if len(free) < POOL_PER_SHAPE:     # a released chunk is reused by the next output chunk
                        free.append(xs[i])
                xs[i] = None
        return release

    with torch.no_grad(), (copier if copier is not None else contextlib.nullcontext()):   # copier.close() at the end
        n_levels = len(enc.enc_widths)
        # encoder blocks in run order, with the level of each enc[l] (its output is skip l) or -1
        seq = [(enc.stem, -1)]
        for l in range(n_levels):
            if l > 0:
                seq.append((enc.down[l - 1], -1))
            seq.append((enc.enc[l], l))
        k = 1                                               # the stem is a plain conv
        while k < len(seq) and not getattr(seq[k][0], "group", False):
            k += 1
        chain = seq[:k]
        skips = [[] for _, l in chain if l >= 0]
        h = None if chain[-1][1] >= 0 else []
        for i in range(nb):     # the leading non-group chain per chunk on the device
            x = image_chunk(i)
            for j, (blk, l) in enumerate(chain):
                x = blk(x)
                if l >= 0:
                    skips[l].append(put(x))                 # skip l: read by down[l] and the decoder
                elif j == k - 1:
                    h.append(put(x))                        # the chain's last output: the next block's input
            del x
        end_block()
        if h is None:
            h = skips[-1]
        for blk, l in seq[k:]:
            if l < 0:
                h = run(blk, from_list(h))                  # input: the last skip, the decoder reads it later
            else:
                h = run(blk, from_list(h), dropper(h))      # the down output: last use
                skips.append(h)
        read = Counter(enc.head_levels)
        if enc.velocity_factor:
            read[enc.vel_level] += 1
        # velocity head inside its decoder block (cpu store, no feature heads; docstring)
        fuse_vel = (store.type == "cpu" and not enc.heads and enc.velocity_factor >= 2
                    and enc.vel_level == enc.min_level < n_levels - 1)
        vel = None
        outs = {n_levels - 1: h}
        a = b = None
        for l in range(n_levels - 2, enc.min_level - 1, -1):
            a, b = h, skips[l]
            drop = (b,) if read[l + 1] else (a, b)          # level l + 1 output kept only if a head reads it
            fused = fuse_vel and l == enc.vel_level
            h = run(enc.dec[l], lambda i, a=a, b=b: enc._up_cat(get(a[i]), get(b[i])), dropper(*drop),
                    gather=fused, then=enc.vel_head if fused else None)
            skips[l] = None
            if not read[l + 1]:
                outs.pop(l + 1, None)
            if fused:
                vel, h = h, None
            else:
                outs[l] = h
        del a, b, h
        skips = None
        left = Counter(read)

        def take(l):
            left[l] -= 1
            return dropper(outs[l]) if left[l] == 0 else None

        grids = [run(head, from_list(outs[l]), take(l), gather=True) for head, l in zip(enc.heads, enc.head_levels)]
        if enc.velocity_factor == 1:   # the 1 mm head per encoder chunk, as GroupUNet._forward_chunked
            out0, release = outs[0], take(0)
            sink = Sink(True)
            for i in range(nb):
                sink.add(i, enc._vel_fullres(get(out0[i]), image_chunk(i)))
                if release is not None:
                    release(i)
            del out0
            end_block()
            vel = sink.out
        elif enc.velocity_factor and not fuse_vel:     # fused: computed in its decoder block
            vel = run(enc.vel_head, from_list(outs[enc.vel_level]), take(enc.vel_level), gather=True)
        outs = None
        feats = GroupFeatures(grids, [g.mean(0, keepdim=True) for g in grids], enc.feature_scales,
                              velocity=vel, velocity_factor=enc.velocity_factor)
    if isinstance(info, dict):
        info.update(pinned=pin, chunks=nb, pinned_bytes=copier.pinned_bytes if copier is not None else 0,
                    staged_bytes=copier.staged_bytes if copier is not None else 0, spill=spill is not None,
                    spill_bytes=(spill.bytes - spill_bytes0) if spill is not None else 0, reused_buffers=reused[0],
                    chain_blocks=k, fused_velocity=fuse_vel)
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
    released chunk by chunk as its output grows; one chunk's working memory not included; with
    a cpu store and the fused velocity head the 2 mm decoder output is never stored, and the
    velocity, allocated when its decoder block starts, commits host pages only as it is written
    while that block's inputs are released chunk by chunk, so the committed host peak stays
    within this value);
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
