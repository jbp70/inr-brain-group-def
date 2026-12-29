"""Scaling benchmark: subject-list determinism, the streamed encoder / fields (inrgroup.stream) against
the default code, the timing records, OOM handling and the summary (scripts/scaling_bench.py,
scripts/bench_common.py, scripts/sibling_scaling_bench.py without TensorFlow)."""
import importlib.util
import json
import os
import random
import subprocess
import sys
import types

import numpy as np
import pytest
import torch

from inrgroup import fields as FL
from inrgroup import stream as ST
from inrgroup.model import ModelConfig, build_model
from inrgroup.synthetic import write_npy_export
from tests.test_export import (_cascade_checkpoint, _small_checkpoint, _small_stage_checkpoint, _small_svf_checkpoint,
                               _small_svf_nores_checkpoint)

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SCRIPTS = os.path.join(REPO, "scripts")
SCRIPT = os.path.join(SCRIPTS, "scaling_bench.py")
SHAPE = (24, 28, 24)


def _module(name):
    if SCRIPTS not in sys.path:
        sys.path.insert(0, SCRIPTS)
    spec = importlib.util.spec_from_file_location(name, os.path.join(SCRIPTS, name + ".py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


BC = _module("bench_common")
SB = _module("scaling_bench")
SIB = _module("sibling_scaling_bench")


@pytest.fixture(scope="module")
def export(tmp_path_factory):
    root = str(tmp_path_factory.mktemp("scale_export"))
    write_npy_export(root, n_train=9, n_val=2, shape=SHAPE, seed=5)
    d = tmp_path_factory.mktemp("scale_ckpt")
    cks = {"nores": str(d / "nores.pt"), "res": str(d / "res.pt"), "cd": str(d / "cd.pt")}
    _small_svf_nores_checkpoint(cks["nores"], SHAPE, coarse_mm=1.5)
    _small_svf_checkpoint(cks["res"], SHAPE)
    _small_checkpoint(cks["cd"], SHAPE)
    cks["v2k2"] = _cascade_checkpoint(str(d / "v2k2.pt"), cks["nores"], "recursive", 2)
    cks["stage"] = _small_stage_checkpoint(str(d / "stage.pt"), SHAPE)
    cks["stage_v2"] = _cascade_checkpoint(str(d / "stage_v2.pt"), cks["stage"], "recursive", 2)
    lists = str(d / "lists")
    BC.write_group_lists(root, lists, sizes=(3, 5, 7), seed=1)
    return {"root": root, "ckpt": cks, "lists": lists}


# ------------------------------------------------------------------ subject lists
def _rows(n_a=6, n_b=4):
    rows = [{"dataset": "lumir", "subject_dir": "c%03d" % i, "split": "train"} for i in range(n_a)]
    rows += [{"dataset": "other", "subject_dir": "c%03d" % i, "split": "train"} for i in range(n_b)]
    rows += [{"dataset": "lumir", "subject_dir": "v%03d" % i, "split": "val"} for i in range(3)]
    return rows


def test_draw_groups_deterministic_nested_and_order_free():
    rows = _rows()
    g = BC.draw_groups(rows, (2, 4, 8), seed=3)
    assert g == BC.draw_groups(rows, (8, 4, 2), seed=3)            # same draw, any size order
    shuffled = list(rows)
    random.Random(0).shuffle(shuffled)
    assert g == BC.draw_groups(shuffled, (2, 4, 8), seed=3)        # manifest row order does not matter
    assert g[4][:2] == g[2] and g[8][:4] == g[4]                   # nested
    assert len(set(g[8])) == 8 and all(k.split("/")[1].startswith("c") for k in g[8])  # train only
    assert g != BC.draw_groups(rows, (2, 4, 8), seed=4)
    only = BC.draw_groups(rows, (3,), seed=3, dataset="lumir")
    assert all(k.startswith("lumir/") for k in only[3])
    with pytest.raises(ValueError, match="exceeds"):
        BC.draw_groups(rows, (11,), seed=0)
    with pytest.raises(ValueError, match=">= 2"):
        BC.draw_groups(rows, (1,), seed=0)


def test_lists_cli_files_and_resolution(export, tmp_path):
    out = str(tmp_path / "lists")
    cmd = [sys.executable, SCRIPT, "lists", "--export-root", export["root"], "--out-dir", out, "--sizes", "3", "5",
           "--seed", "1"]
    res = subprocess.run(cmd, cwd=REPO, capture_output=True, text=True, timeout=300, stdin=subprocess.DEVNULL)
    assert res.returncode == 0, res.stderr[-2000:]
    meta = json.load(open(os.path.join(out, "groups.json")))
    assert meta["sizes"] == [3, 5] and meta["n_candidates"] == 9 and meta["seed"] == 1
    for n in (3, 5):   # identical to the fixture's lists (same seed), also through the CLI
        a = BC.read_group_list(os.path.join(out, "group_N%d.txt" % n))
        assert a == BC.read_group_list(os.path.join(export["lists"], "group_N%d.txt" % n))
        assert meta["lists"][str(n)]["sha256"] == BC.list_sha256(os.path.join(out, "group_N%d.txt" % n))
    keys = BC.read_group_list(os.path.join(out, "group_N5.txt"))
    cases = BC.resolve_cases(export["root"], keys)
    imgs = BC.load_images(cases, SHAPE)
    assert imgs.shape == (5,) + SHAPE and imgs.dtype == np.float32
    assert np.array_equal(imgs[2], np.load(cases[2][1]))
    with pytest.raises(ValueError, match="not in the manifest"):
        BC.resolve_cases(export["root"], keys + ["lumir_ants/nope"])
    with pytest.raises(ValueError, match="duplicated"):
        BC.resolve_cases(export["root"], keys + keys[:1])
    with pytest.raises(ValueError, match="expected"):
        BC.load_images(cases, (8, 8, 8))
    res = subprocess.run(cmd[:-5] + ["--sizes", "50"], cwd=REPO, capture_output=True, text=True, timeout=300,
                         stdin=subprocess.DEVNULL)
    assert res.returncode == 2 and "exceeds" in res.stderr


# ------------------------------------------------------------------ inrgroup.stream
def _model(kind, shape=SHAPE, seed=0, vel_scale=0.2):
    kw = dict(grid_shape=shape, enc_widths=(8, 16, 16), feature_scales=(2, 4, 8), feature_dim=8, hidden=16, layers=2)
    if kind == "nores":
        kw.update(deformation="svf_coarse", svf_residual=False)
    elif kind == "nores_f1":
        kw.update(deformation="svf_coarse", svf_residual=False, svf_factor=1)
    elif kind == "res":
        kw.update(deformation="svf_coarse", svf_residual=True)
    elif kind == "cd4":
        kw.update(feature_scales=(4, 8))
    elif kind == "nores_f4":
        kw.update(deformation="svf_coarse", svf_residual=False, svf_factor=4)
    elif kind in ("nores_all", "nores_none"):
        kw.update(deformation="svf_coarse", svf_residual=False, group_blocks=kind[6:])
    elif kind == "res_all":
        kw.update(deformation="svf_coarse", svf_residual=True, group_blocks="all")
    elif kind == "cd_none":
        kw.update(group_blocks="none")
    elif kind == "nores_l5":     # 5 levels (the x2 layout), needs a larger grid (KIND_SHAPE)
        kw.update(deformation="svf_coarse", svf_residual=False, enc_widths=(4, 8, 8, 8, 8))
    torch.manual_seed(seed)
    model = build_model(ModelConfig(**kw)).eval()
    if model.encoder.vel_head is not None:
        with torch.no_grad():
            w = model.encoder.vel_head.conv.weight
            w.copy_(torch.randn(w.shape, generator=torch.Generator().manual_seed(seed + 1)) * vel_scale)
    return model


KIND_SHAPE = {"nores_l5": (64, 72, 64)}
# blocks of the per-chunk leading chain (stem, enc0, down0, enc1, ...) up to the first group block
KIND_CHAIN = {"nores_all": 1, "res_all": 1, "nores_none": 6, "cd_none": 6, "nores_l5": 9}
FUSED_KINDS = ("nores", "nores_f4", "nores_all", "nores_none", "nores_l5")   # velocity head inside dec


@pytest.mark.parametrize("kind", ["nores", "nores_f1", "res", "cd", "cd4", "nores_f4", "nores_all", "nores_none",
                                  "res_all", "cd_none", "nores_l5"])
def test_encode_streamed_bit_identical(kind, device):
    """encode_streamed = model.encode(chunk=c) bit for bit for every model kind (velocity factors 1 /
    2 / 4, residual, centered_disp, group_blocks decoder / all / none, 5 levels), chunks and stores;
    the leading non-group chain and the fused velocity head (cpu store only) are engaged as
    expected."""
    shape = KIND_SHAPE.get(kind, SHAPE)
    model = _model(kind, shape=shape).to(device)
    x = torch.rand((5, 1) + shape, generator=torch.Generator().manual_seed(2))
    cpu = torch.device("cpu")
    for chunk, store in ((2, device), (3, cpu), (5, device), (2, cpu), (1, cpu)):
        with torch.no_grad():
            ref = model.encode(x, chunk=chunk, store_device=store)
        info = {}
        got = ST.encode_streamed(model, x, chunk, store, info=info)
        assert len(got.grids) == len(ref.grids) and got.factors == ref.factors
        for a, b in zip(got.grids + got.means, ref.grids + ref.means):
            assert a.device == b.device and torch.equal(a, b)
        assert (got.velocity is None) == (ref.velocity is None)
        if ref.velocity is not None:
            assert got.velocity.device == ref.velocity.device
            assert torch.equal(got.velocity, ref.velocity) and got.velocity_factor == ref.velocity_factor
        assert info["chain_blocks"] == KIND_CHAIN.get(kind, 5), (kind, info)
        assert info["fused_velocity"] is (kind in FUSED_KINDS and store.type == "cpu"), (kind, chunk, store)
    with pytest.raises(ValueError):
        ST.encode_streamed(model, x[:, :, :-1], 2)
    with pytest.raises(ValueError):
        ST.encode_streamed(model, x, 0)


def _assert_feats_equal(got, ref):
    assert len(got.grids) == len(ref.grids) and got.factors == ref.factors
    for a, b in zip(got.grids + got.means, ref.grids + ref.means):
        assert a.device == b.device and torch.equal(a, b)
    assert got.velocity_factor == ref.velocity_factor
    assert got.velocity.device == ref.velocity.device and torch.equal(got.velocity, ref.velocity)


def _nores_staged_bytes(model, n):
    """Host <-> GPU bytes of encode_streamed with a cpu store for the 3-level "nores" model (every
    tensor staged): H2D = image + enc[2] input twice (group block) + dec[1] / dec[0] inputs twice
    (up + skip); D2H = skips 0, 1 + down[1] output + enc[2] output + dec[1] output + velocity
    (stem / enc / down chain per chunk on the GPU, velocity head fused into dec[0])."""
    w = model.encoder.enc_widths
    vox = [ST._vox(s) for s in ST._level_shapes(model)]
    act = [w[l] * vox[l] * 4 for l in range(3)]
    img = ST._vox(model.grid.shape) * 4
    h2d = img + 2 * act[2] + 2 * (act[2] + act[1]) + 2 * (act[1] + act[0])
    d2h = act[0] + act[1] + act[2] + act[2] + act[1] + 3 * vox[0] * 4
    return n * (h2d + d2h)


@pytest.mark.parametrize("kind", ["nores", "nores_f1", "nores_none", "res"])
def test_encode_streamed_pinned_and_provider_cuda(kind, monkeypatch):
    """cpu store from cuda: staged pinned copies (a ring of 3 slots of 4 KiB, so every stored
    chunk is split into many pieces and slots are reused) and pageable copies, tensor input and an
    image provider, all bit-identical to model.encode; a cuda store is never pinned. For "nores"
    the staged bytes are exactly the reduced traffic (`_nores_staged_bytes`)."""
    if not torch.cuda.is_available():
        pytest.skip("CUDA not available")
    monkeypatch.setattr(ST, "STAGE_MIN_BYTES", 0)
    monkeypatch.setattr(ST, "STAGE_SLOT_BYTES", 4096)
    monkeypatch.setattr(ST, "STAGE_SLOTS", 3)
    dev = torch.device("cuda")
    model = _model(kind).to(dev)
    x = torch.rand((5, 1) + SHAPE, generator=torch.Generator().manual_seed(7))
    for c in (2, 3):
        with torch.no_grad():
            ref = model.encode(x, chunk=c, store_device="cpu")
        for pin in (True, False):
            for src in ("tensor", "provider"):
                info = {}
                if src == "tensor":
                    got = ST.encode_streamed(model, x, c, "cpu", pin_memory=pin, info=info)
                else:
                    got = ST.encode_streamed(model, lambda i0, i1: x[i0:i1], c, "cpu", n=5, pin_memory=pin,
                                             info=info)
                assert (info["pinned"], info["chunks"], info["spill"]) == (pin, -(-5 // c), False), (c, pin, src)
                assert (info["pinned_bytes"] > 0) is pin and (info["staged_bytes"] > 0) is pin, (c, pin, src)
                assert (info["reused_buffers"] > 0) is (c == 2), (c, pin, src)   # chunks 2, 2, 1: chunk 0 reused
                if kind == "nores" and pin:     # provider images: plain .to (not staged)
                    img = 5 * ST._vox(SHAPE) * 4 if src == "provider" else 0
                    assert info["staged_bytes"] == _nores_staged_bytes(model, 5) - img, (c, src)
                assert info["fused_velocity"] is (kind in ("nores", "nores_none")), (c, pin, src)
                _assert_feats_equal(got, ref)
        info = {}
        got = ST.encode_streamed(model, x, c, "cpu", info=info)    # default: pinned
        assert info["pinned"] is True
        _assert_feats_equal(got, ref)
    info = {}
    with torch.no_grad():
        ref = model.encode(x, chunk=2, store_device=dev)
    got = ST.encode_streamed(model, lambda i0, i1: x[i0:i1].to(dev), 2, dev, n=5, pin_memory=True, info=info)
    assert info["pinned"] is False
    _assert_feats_equal(got, ref)


@pytest.mark.parametrize("slots", [1, 2, 3])
def test_staged_copier_roundtrip_cuda(slots, tmp_path):
    """StagedCopier copies the bytes unchanged in both directions for several dtypes and sizes
    (not multiples of the slot, smaller than min_bytes, empty), into new and given destinations
    (incl. a spill file), with host-to-device copies still in flight when slots are reused."""
    if not torch.cuda.is_available():
        pytest.skip("CUDA not available")
    dev = torch.device("cuda")
    g = torch.Generator().manual_seed(3)
    cp = ST.StagedCopier(dev, slot_bytes=1000, slots=slots, min_bytes=64)
    assert cp.pinned_bytes == 1000 * slots and all(s.is_pinned() for s in cp.slots)
    spill = ST.SpillDir(str(tmp_path / "spill"))
    tensors = [torch.randn(3, 5, 7, 11, generator=g), torch.randn(4097, generator=g).double(),
               torch.randint(-2 ** 31, 2 ** 31 - 1, (333,), generator=g, dtype=torch.int64).to(torch.int32),
               torch.randint(0, 255, (2, 2501), generator=g, dtype=torch.int64).to(torch.uint8),
               torch.randn(5, generator=g), torch.zeros(0, 3)]
    on_dev = [cp.to_device(t) for t in tensors]     # several H2D in flight before the next use of a slot
    for t, d in zip(tensors, on_dev):
        assert d.device.type == "cuda" and d.dtype == t.dtype
        assert torch.equal(d.cpu(), t)
    for t in tensors:
        d = t.to(dev) * 1          # a fresh device tensor written by a kernel
        h = cp.to_host(d)
        assert h.device.type == "cpu" and torch.equal(h, t)
        o = spill.new(t.shape, t.dtype)
        assert cp.to_host(d, o) is o and torch.equal(o, t)
    for t in tensors:              # explicit file I/O of SpillChunk: device -> file -> device
        f = spill.open_file()
        cp.to_file(t.to(dev), f)
        f.flush()
        f.seek(0)
        assert torch.equal(cp.from_file(f, t.shape, t.dtype).cpu(), t)
        f.seek(0)
        c = ST.SpillChunk(spill, t.to(dev), cp)
        assert torch.equal(c.load(dev, cp).cpu(), t) and torch.equal(c.load(dev, cp).cpu(), t)  # read twice
        assert torch.equal(ST.SpillChunk(spill, t, None).load("cpu"), t)
        c.close()
        f.close()
    with pytest.raises(ValueError, match="destination"):
        cp.to_host(tensors[0].to(dev), torch.empty(3))
    assert cp.staged_bytes > 0
    cp.close()
    assert cp.slots == [] and cp.pinned_bytes == 1000 * slots
    spill.close()


def test_spill_dir(tmp_path):
    root = tmp_path / "root"
    sp = ST.SpillDir(str(root))
    assert os.path.dirname(sp.path) == str(root) and os.path.basename(sp.path).startswith("inr_spill_")
    t = sp.new((4, 6), torch.float32)
    a = sp.array((3, 2), np.int32)
    assert isinstance(a, np.memmap) and t.dtype == torch.float32 and tuple(t.shape) == (4, 6)
    assert float(t.abs().sum()) == 0.0
    t += 2.5
    a[:] = 7
    assert float(t.sum()) == 60.0 and int(a.sum()) == 42
    assert sp.bytes == 4 * 6 * 4 + 3 * 2 * 4 and sp.files == 2
    if sys.platform.startswith("linux"):
        assert os.listdir(sp.path) == []    # unlinked at once; the mappings keep the data
    assert tuple(sp.new((0, 3)).shape) == (0, 3) and sp.files == 2
    del t, a
    sp.close()
    assert not os.path.exists(sp.path) and os.listdir(root) == []


@pytest.mark.parametrize("kind", ["nores", "nores_f1", "res", "nores_f4", "nores_all", "nores_none"])
def test_encode_streamed_spill(kind, device, tmp_path, monkeypatch):
    """A SpillDir store (cpu) gives model.encode's features; the returned velocity / grids are
    spill files; a cuda store with a spill is refused."""
    monkeypatch.setattr(ST, "STAGE_MIN_BYTES", 0)
    monkeypatch.setattr(ST, "STAGE_SLOT_BYTES", 4096)
    model = _model(kind).to(device)
    x = torch.rand((5, 1) + SHAPE, generator=torch.Generator().manual_seed(9))
    with torch.no_grad():
        ref = model.encode(x, chunk=2, store_device="cpu")
    sp = ST.SpillDir(str(tmp_path / "s"))
    info = {}
    got = ST.encode_streamed(model, x, 2, "cpu", info=info, spill=sp)
    _assert_feats_equal(got, ref)
    assert info["spill"] is True and info["spill_bytes"] == sp.bytes > 0
    assert info["pinned"] is (device.type == "cuda")
    outputs = sum(int(t.numel()) * 4 for t in got.grids + [got.velocity])
    assert sp.bytes > outputs           # the stored activations were spilled too
    got2 = ST.encode_streamed(model, x, 3, "cpu", spill=str(tmp_path / "s2"))   # a directory path
    _assert_feats_equal(got2, model.encode(x, chunk=3, store_device="cpu"))
    if device.type == "cuda":
        with pytest.raises(ValueError, match="cpu store"):
            ST.encode_streamed(model, x, 2, device, spill=sp)
    del got, got2
    sp.close()


def test_encode_streamed_provider_cpu():
    model = _model("nores")
    x = torch.rand((5, 1) + SHAPE, generator=torch.Generator().manual_seed(8))
    ref = ST.encode_streamed(model, x, 2)
    calls = []

    def provider(i0, i1):
        calls.append((i0, i1))
        return x[i0:i1]

    info = {}
    got = ST.encode_streamed(model, provider, 2, n=5, info=info)
    _assert_feats_equal(got, ref)
    assert (info["pinned"], info["chunks"], info["pinned_bytes"]) == (False, 3, 0) and calls == [(0, 2), (2, 4), (4, 5)]
    with pytest.raises(ValueError, match="required"):
        ST.encode_streamed(model, provider, 2)
    with pytest.raises(ValueError, match="provider returned"):
        ST.encode_streamed(model, lambda i0, i1: x[i0:i1, :, :-1], 2, n=5)
    with pytest.raises(ValueError, match="provider returned"):
        ST.encode_streamed(model, lambda i0, i1: x[:1], 2, n=5)
    with pytest.raises(ValueError, match="provider returned"):
        ST.encode_streamed(model, lambda i0, i1: x[i0:i1].numpy(), 2, n=5)
    with pytest.raises(ValueError, match="does not match"):
        ST.encode_streamed(model, x, 2, n=4)


@pytest.mark.parametrize("grid_mode", ["coarse", "fine"])
@pytest.mark.parametrize("scale", [1.0, 1.3])
def test_subset_features_equals_full_group(grid_mode, scale, device):
    model = _model("nores").to(device)
    d = model.deformation
    d.set_integration(grid_mode, velocity_scale=scale)
    x = torch.rand((5, 1) + SHAPE, generator=torch.Generator().manual_seed(9))
    feats = ST.encode_streamed(model, x, 2)
    m = types.SimpleNamespace(deformation=d)
    kw = dict(point_chunk=4000, subject_chunk=2, device=device, out_device=device, with_parts=True)
    full = FL.dense_maps(m, feats, model.grid, **kw)[0]
    assert float(full.abs().max()) > 0.5
    for i0, i1 in ((0, 2), (2, 5)):
        sub = ST.subset_features(d, feats, i0, i1)
        assert sub.n_subjects == i1 - i0
        got = FL.dense_maps(m, sub, model.grid, **kw)[0]
        assert torch.equal(got, full[i0:i1]), (i0, i1)
        for j in range(i1 - i0):
            e1, s1 = d.invert(sub, j, got[j], None, model.grid)
            e2, s2 = d.invert(feats, i0 + j, full[i0 + j], None, model.grid)
            assert torch.equal(e1, e2) and s1 == s2, (i0, j)
    with pytest.raises(ValueError, match="out of range"):
        ST.subset_features(d, feats, 3, 6)
    res = _model("res").to(device)
    with pytest.raises(ValueError, match="without a residual"):
        ST.subset_features(res.deformation, ST.encode_streamed(res, x, 2), 0, 2)


def test_encode_streamed_store_per_subject_cuda():
    """GPU peak per extra subject (slope between N 6 and N 14, both >= 3 chunks, so the chunk-sized
    pass-1 buffers of the group blocks are in steady state) = the stored activations: the default
    chunked encoder holds `store_bytes_per_subject` full, the streamed one its streamed_peak
    (x2-like default widths, svf_coarse without residual)."""
    if not torch.cuda.is_available():
        pytest.skip("CUDA not available")
    dev = torch.device("cuda")
    shape = (64, 72, 64)
    m = build_model(ModelConfig(grid_shape=shape, deformation="svf_coarse", svf_residual=False)).to(dev).eval()
    est = ST.store_bytes_per_subject(m)
    assert est["outputs"] < est["streamed_peak"] < 0.6 * est["full"]
    peaks = {}
    for n in (6, 14):
        x = torch.rand((n, 1) + shape)
        for how in ("encode", "streamed"):
            torch.cuda.synchronize()
            torch.cuda.empty_cache()
            base = torch.cuda.memory_allocated()
            torch.cuda.reset_peak_memory_stats()
            with torch.no_grad():
                f = m.encode(x, chunk=2, store_device=dev) if how == "encode" else ST.encode_streamed(m, x, 2, dev)
            torch.cuda.synchronize()
            peaks[how, n] = torch.cuda.max_memory_allocated() - base
            del f
    slope = {how: (peaks[how, 14] - peaks[how, 6]) / 8.0 for how in ("encode", "streamed")}
    print("\nper-subject GPU store MB: measured %s, estimate full %.2f / streamed %.2f" % (
        {k: round(v / 1e6, 2) for k, v in slope.items()}, est["full"] / 1e6, est["streamed_peak"] / 1e6))
    assert abs(slope["encode"] - est["full"]) <= 0.1 * est["full"]
    assert abs(slope["streamed"] - est["streamed_peak"]) <= 0.15 * est["streamed_peak"]


@pytest.mark.parametrize("grid_mode", ["coarse", "fine"])
def test_svf_field_stream_equals_dense_maps_and_invert(grid_mode, device):
    model = _model("nores").to(device)
    model.deformation.set_integration(grid_mode)
    x = torch.rand((4, 1) + SHAPE, generator=torch.Generator().manual_seed(3))
    feats = model.encode(x.to(device))
    ref = FL.dense_maps(model, feats, model.grid, point_chunk=5000, subject_chunk=2, device=device)
    assert float(ref.abs().max()) > 0.5                        # non-trivial fields
    s = ST.SVFFieldStream(model.deformation, model.encode(x.to(device)), device)
    fwd = torch.cat([s.forward(0, 3), s.forward(3, 4)])
    inv = torch.cat([s.inverse(0, 1), s.inverse(1, 4)])
    assert fwd.shape == ref.shape and fwd.dtype == torch.float32
    assert float((fwd - ref).abs().max()) < 1e-4
    for i in range(4):
        e, _ = model.deformation.invert(feats, i, ref[i], None, model.grid)
        assert float((inv[i] - e).abs().max()) < 1e-4
    with pytest.raises(ValueError, match="without a residual"):
        res = _model("res").to(device)
        ST.SVFFieldStream(res.deformation, res.encode(x.to(device)), device)


# ------------------------------------------------------------------ the two bench paths
def _opt(device, **kw):
    o = dict(device=torch.device(device), store=torch.device(device), encoder_chunk=2, field_chunk=2,
             point_chunk=4000, subject_chunk=2, inverse_iters=50, inverse_tol=1e-4, recenter=0, two_pass=False,
             on_fields=None, pin_store=True, fields_only=False, mode="single", runtime=None, write_workers=2,
             export_dir=None, keep_export=False, config="t", checkpoint=None, rep=0, case_keys=None,
             label_paths=None)
    o.update(kw)
    return types.SimpleNamespace(**o)


def _collect(store):
    def on_fields(i0, f, e):
        for k in range(int(f.shape[0])):
            store[i0 + k] = (f[k].cpu().clone(), e[k].cpu().clone())
    return on_fields


@pytest.mark.parametrize("two_pass,recenter,grid_mode", [(False, 0, "coarse"), (False, 2, "fine"), (True, 2, "fine")])
def test_stream_path_equals_predict_path(two_pass, recenter, grid_mode, device):
    model = _model("nores").to(device)
    model.deformation.set_integration(grid_mode)
    images = torch.rand((5,) + SHAPE, generator=torch.Generator().manual_seed(4)).numpy()
    images[:, :2] = 0.0                                        # background (inverse masks)
    out = {}
    for path in ("stream", "predict"):
        got = {}
        ph = SB.Phases(device)
        res = SB.BENCH[path](model, images, _opt(device, recenter=recenter, two_pass=two_pass,
                                                  on_fields=_collect(got)), ph)
        assert res["nonfinite"] == {"fwd": 0, "inv": 0} and sorted(got) == list(range(5))
        assert all(v["s"] >= 0 and v["calls"] >= 1 for v in ph.data.values())
        if recenter:
            assert res["centrality"]["predicted_after"]["mean_mm"] < res["centrality"]["before"]["mean_mm"]
        out[path] = (got, res, ph.data)
    tol = 2e-4 if two_pass else 1e-4
    for i in range(5):
        for k in range(2):
            d = float((out["stream"][0][i][k] - out["predict"][0][i][k]).abs().max())
            assert d < tol, (i, k, d)
    ps = set(out["stream"][2])
    assert "encode" in ps and ("recenter_apply" in ps) == bool(recenter) and ("encode_pass2" in ps) == two_pass
    assert ("fwd_fields_final" in ps) == bool(recenter)
    pp = set(out["predict"][2])
    assert {"encode", "dense_maps", "inverse"} <= pp and ("pass1" in pp) == two_pass


@pytest.mark.parametrize("two_pass,recenter,grid_mode", [(False, 0, "coarse"), (False, 2, "fine"), (True, 2, "fine")])
def test_export_fields_only_equals_predict_path(two_pass, recenter, grid_mode, device):
    """--path export --fields-only gives bench_predict's final fields bit for bit (the streamed
    exporter calls the same primitives; chunks aligned to the subject chunk)."""
    model = _model("nores").to(device)
    model.deformation.set_integration(grid_mode)
    images = torch.rand((5,) + SHAPE, generator=torch.Generator().manual_seed(4)).numpy()
    images[:, :2] = 0.0
    ref, got = {}, {}
    rp = SB.bench_predict(model, images, _opt(device, recenter=recenter, two_pass=two_pass, on_fields=_collect(ref)),
                          SB.Phases(device))
    ph = SB.Phases(device)
    stages = [model, model] if two_pass else [model]
    re_ = SB.bench_export(stages, images, _opt(device, recenter=recenter, two_pass=two_pass, fields_only=True,
                                               mode="two_pass" if two_pass else "single", on_fields=_collect(got)), ph)
    assert sorted(got) == sorted(ref) == list(range(5))
    for i in range(5):
        for k in range(2):
            assert torch.equal(got[i][k], ref[i][k]), (i, k)
    assert re_["nonfinite"] == rp["nonfinite"] == {"fwd": 0, "inv": 0}
    assert ("centrality" in re_) == bool(recenter) and "untimed_s" not in re_
    if recenter:
        assert re_["centrality"] == rp["centrality"]
    names = set(ph.data)
    assert {"encode_pass1", "final"} <= names and ("encode_pass2" in names) == two_pass
    assert ("recenter_mean" in names) == bool(recenter) and "write_wait" not in names
    st = re_["stream"]
    assert st["passes"] == (2 if two_pass else 1) and st["pinned"] is False and st["field_chunk"] == 2
    assert st["timing_s"]["final_s"] > 0


def test_run_cli_export_cascade_fields_only(export, tmp_path):
    out = tmp_path / "v2.json"
    res = _run_cli(export, export["ckpt"]["v2k2"], 5, out, ["--path", "export", "--fields-only", "--svf-integration-grid",
                                                            "fine", "--recenter", "2", "--reps", "2"])
    assert res.returncode == 0, res.stdout[-3000:] + res.stderr[-3000:]
    rec = json.load(open(out))
    assert rec["status"] == "ok" and rec["export_mode"] == "cascade"
    assert rec["cascade"]["mode"] == "recursive" and rec["cascade"]["passes"] == 2
    assert all(s["grid"] == "fine" for s in rec["cascade"]["svf_integration"])
    assert rec["estimate"]["passes"] == 2 and "vote_planes" not in rec["estimate"]["gpu_gb"]
    for r in rec["reps"]:
        assert r["nonfinite"] == {"fwd": 0, "inv": 0} and r["total_s"] > 0
        assert {"encode_pass1", "encode_pass2", "recenter_mean", "recenter_plan", "final"} <= set(r["phases"])
        assert r["stream"]["passes"] == 2 and r["centrality"]["predicted_after"]["mean_mm"] >= 0
        assert "export_bytes" not in r
    assert rec["definition"] == SB.DEFINITION


def test_run_cli_full_export(export, tmp_path):
    exp = tmp_path / "exp"
    out = tmp_path / "x2.json"
    res = _run_cli(export, export["ckpt"]["nores"], 3, out, ["--path", "export", "--svf-integration-grid", "fine",
                                                             "--recenter", "2", "--export-dir", str(exp), "--reps", "1"])
    assert res.returncode == 0, res.stdout[-3000:] + res.stderr[-3000:]
    rec = json.load(open(out))
    assert rec["status"] == "ok" and rec["definition"] == SB.EXPORT_DEFINITION and rec["label_set"] == "train18"
    r = rec["reps"][0]
    assert r["export_bytes"] > 0 and r["export_files"] == 4 * 3 + 3 and r["kept"] is False
    assert r["export_mb_per_subject"] == pytest.approx(r["export_bytes"] / 1e6 / 3)
    assert r["untimed_s"] >= 0 and r["nonfinite"] == {"fwd": 0, "inv": 0}
    assert {"encode_pass1", "final", "atlas", "write_wait"} <= set(r["phases"])
    assert r["stream"]["write_workers"] == 2 and r["stream"]["vote_labels"] >= 2
    assert r["recenter"]["status"] == "ok" and r["inverse_summary"]["residual_mean_mm"] >= 0
    assert os.path.isdir(str(exp)) and os.listdir(str(exp)) == []
    assert rec["estimate"]["gpu_gb"]["vote_planes"] > 0 and rec["estimate"]["host_gb"]["writer_queue"] > 0
    # V2 cascade with --keep-export: the predict layout (4 files per subject, atlas, atlas_seg, predict.json)
    out2 = tmp_path / "v2.json"
    res = _run_cli(export, export["ckpt"]["v2k2"], 3, out2, ["--path", "export", "--export-dir", str(exp), "--reps",
                                                             "1", "--keep-export", "--write-workers", "0"])
    assert res.returncode == 0, res.stdout[-3000:] + res.stderr[-3000:]
    r = json.load(open(out2))["reps"][0]
    folder = os.path.join(str(exp), "t_N3_rep0")
    assert r["kept"] is True and r["export_dir"] == folder
    files = sorted(os.listdir(folder))
    keys = BC.read_group_list(os.path.join(export["lists"], "group_N3.txt"))
    want = sorted([k.replace("/", "_") + s for k in keys for s in ("_fwd.nii.gz", "_inv.nii.gz", "_moved.nii.gz",
                                                                   "_moved_seg.nii.gz")]
                  + ["atlas.nii.gz", "atlas_seg.nii.gz", "predict.json"])
    assert files == want
    pj = json.load(open(os.path.join(folder, "predict.json")))
    assert pj["cascade"]["passes"] == 2 and pj["stream"]["write_workers"] == 0 and pj["n"] == 3
    # the same with --spill-dir (images in a spill file, cpu store implied): identical arrays
    out3 = tmp_path / "v2s.json"
    sp = tmp_path / "spill"
    res = _run_cli(export, export["ckpt"]["v2k2"], 3, out3, ["--path", "export", "--export-dir", str(tmp_path / "e3"),
                                                             "--reps", "1", "--keep-export", "--write-workers", "0",
                                                             "--spill-dir", str(sp)])
    assert res.returncode == 0, res.stdout[-3000:] + res.stderr[-3000:]
    rec3 = json.load(open(out3))
    r3 = rec3["reps"][0]
    assert r3["stream"]["spill"] is True and r3["stream"]["spill_bytes"] > 0 and rec3["store"]["chosen"] == "cpu"
    assert rec3["spill_dir"].startswith(str(sp)) and os.listdir(str(sp)) == []
    assert rec3["spill_requested"] is True and rec3["spill_applied"] is True
    assert "disk_gb" in rec3["estimate"] and "images" not in rec3["estimate"]["host_gb"]
    CE = _module("compare_exports")
    assert CE.compare(folder, os.path.join(str(tmp_path / "e3"), "t_N3_rep0"), 0.0)["identical"]
    if torch.cuda.is_available():
        # --spill-dir with --store-device auto choosing the cuda store (as slurm/scaling_bench.sh at N <= 404):
        # the spill is not applied and the export runs normally
        out4 = tmp_path / "v2a.json"
        res = _run_cli(export, export["ckpt"]["v2k2"], 3, out4, ["--path", "export", "--device", "cuda",
                                                                 "--store-device", "auto", "--export-dir",
                                                                 str(tmp_path / "e4"), "--reps", "1",
                                                                 "--write-workers", "0", "--spill-dir", str(sp)])
        assert res.returncode == 0, res.stdout[-3000:] + res.stderr[-3000:]
        rec4 = json.load(open(out4))
        assert rec4["status"] == "ok" and rec4["store"]["chosen"] == "cuda"
        assert rec4["spill_requested"] is True and rec4["spill_applied"] is False and rec4["spill_dir"] is None
        assert rec4["reps"][0]["stream"]["spill"] is False and rec4["reps"][0]["export_bytes"] > 0
        assert "disk_gb" not in rec4["estimate"]
    # a label set the manifest does not list -> bad input
    res = _run_cli(export, export["ckpt"]["nores"], 3, tmp_path / "bad.json",
                   ["--path", "export", "--export-dir", str(exp), "--label-set", "nope", "--reps", "1"])
    assert res.returncode == 2 and "labels_nope.npy" in res.stderr


def test_run_cli_cascade_rejections(export, tmp_path):
    out = tmp_path / "rej.json"
    for path in ("stream", "predict"):
        res = _run_cli(export, export["ckpt"]["v2k2"], 3, out, ["--path", path, "--reps", "1"])
        assert res.returncode == 2 and "use --path export --fields-only" in res.stderr, res.stderr[-2000:]
        assert json.load(open(out))["status"] == "error"
    res = _run_cli(export, export["ckpt"]["v2k2"], 3, out, ["--path", "export", "--fields-only", "--two-pass"])
    assert res.returncode == 2 and "--two-pass" in res.stderr
    for ck in ("res", "cd"):
        res = _run_cli(export, export["ckpt"][ck], 3, out, ["--path", "export", "--fields-only", "--reps", "1"])
        assert res.returncode == 2 and "--path export runs the streamed exporter" in res.stderr
    res = _run_cli(export, export["ckpt"]["nores"], 3, out, ["--path", "stream", "--fields-only"])
    assert res.returncode == 2 and "--fields-only needs --path export" in res.stderr
    for extra in (["--path", "stream"], ["--path", "export", "--store-device", "cuda"]):
        res = _run_cli(export, export["ckpt"]["nores"], 3, out, extra + ["--spill-dir", str(tmp_path / "s")])
        assert res.returncode == 2 and "--spill-dir needs --path export" in res.stderr, res.stderr[-2000:]


def test_run_cli_stage_rejections(export, tmp_path):
    """Implicit-stage checkpoints (single pass and V2) exit 2 with an error record for every --path
    and in estimate --checkpoint (implicit-group-stage design 8.4, T19)."""
    msg = "scripts/scaling_bench.py does not support implicit-stage models yet"
    for ck in ("stage", "stage_v2"):
        for path, extra in (("predict", []), ("stream", []), ("export", ["--fields-only"])):
            out = tmp_path / ("stage_%s_%s.json" % (ck, path))
            res = _run_cli(export, export["ckpt"][ck], 3, out, ["--path", path, "--reps", "1"] + extra)
            assert res.returncode == 2 and msg in res.stderr, res.stderr[-2000:]
            rec = json.load(open(out))
            assert rec["status"] == "error" and msg in rec["message"]
        res = subprocess.run([sys.executable, SCRIPT, "estimate", "--checkpoint", export["ckpt"][ck], "--sizes", "101"],
                             cwd=REPO, capture_output=True, text=True, timeout=300, stdin=subprocess.DEVNULL)
        assert res.returncode == 2 and "scripts/scaling_bench.py estimate does not support implicit-stage" in res.stderr
        assert "per subject" not in res.stdout


def test_estimate_export_numbers():
    model = build_model(ModelConfig(deformation="svf_coarse", svf_residual=False)).eval()
    model.deformation.set_integration("fine")
    vox = 160 * 224 * 192
    for fo in (False, True):
        for k in (1, 2):
            e = {n: SB.estimate(model, n, "export", store="cpu", passes=k, fields_only=fo) for n in (101, 202, 404, 708)}
            host = [e[n]["host_total_gb"] for n in (101, 202, 404, 708)]
            slope = (host[3] - host[0]) / (708 - 101)
            for n, h in zip((202, 404), host[1:3]):
                assert h == pytest.approx(host[0] + slope * (n - 101), rel=1e-9)
            per = e[101]["per_subject_mb"]
            assert slope * 1e3 == pytest.approx(per["image"] + k * per["velocity"] + per["store_streamed_peak"], rel=1e-6)
            assert len({round(e[n]["gpu_total_gb"], 12) for n in e}) == 1     # GPU independent of N
            assert e[101]["passes"] == k
        assert ("vote_planes" in e[101]["gpu_gb"]) != fo
    full = SB.estimate(model, 708, "export", store="cpu", passes=2)
    assert full["gpu_gb"]["vote_planes"] == pytest.approx(SB.DEFAULT_N_LABELS * vox * 2 / 1e9)
    assert full["per_subject_mb"]["velocity"] == pytest.approx(3 * 4 * 80 * 112 * 96 / 1e6)
    assert SB.estimate(model, 708, "export", two_pass=True)["passes"] == 2
    cuda = SB.estimate(model, 708, "export", store="cuda", passes=2)
    assert cuda["gpu_gb"]["velocities"] == pytest.approx(full["host_gb"]["velocities"])
    assert "velocities" not in cuda["host_gb"] and cuda["gpu_total_gb"] > full["gpu_total_gb"]
    assert full["host_gb"]["pinned_staging"] == pytest.approx(ST.STAGE_SLOTS * ST.STAGE_SLOT_BYTES / 1e9)
    sp = {n: SB.estimate(model, n, "export", store="cpu", passes=2, spill=True) for n in (101, 708)}
    assert sp[101]["host_total_gb"] == pytest.approx(sp[708]["host_total_gb"])      # host independent of N
    assert sp[708]["disk_total_gb"] == pytest.approx(full["host_gb"]["images"] + full["host_gb"]["velocities"]
                                                     + full["host_gb"]["encoder_store"])
    res = subprocess.run([sys.executable, SCRIPT, "estimate", "--sizes", "101", "708"], cwd=REPO,
                         capture_output=True, text=True, timeout=300, stdin=subprocess.DEVNULL)
    assert res.returncode == 0 and " export " in res.stdout and "export_f" in res.stdout and "K=2" in res.stdout
    assert "export_s" in res.stdout


def test_resolve_cases_label_set(export):
    keys = BC.read_group_list(os.path.join(export["lists"], "group_N3.txt"))
    plain = BC.resolve_cases(export["root"], keys)
    assert all(len(c) == 3 for c in plain)
    for ls in ("train18", "synthfine"):
        cases = BC.resolve_cases(export["root"], keys, label_set=ls)
        assert [c[:3] for c in cases] == plain
        for c in cases:
            assert c[3].endswith(os.path.join(c[0].split("/")[1], "labels_%s.npy" % ls)) and os.path.isfile(c[3])
    assert BC.load_images(cases, SHAPE).shape == (3,) + SHAPE      # 4-tuples are accepted
    with pytest.raises(ValueError, match="labels_nope.npy"):
        BC.resolve_cases(export["root"], keys, label_set="nope")


# ------------------------------------------------------------------ CLI records, OOM, summary
def _run_cli(export, ckpt, n, out, extra=()):
    cmd = [sys.executable, SCRIPT, "run", "--checkpoint", ckpt, "--export-root", export["root"],
           "--subjects-file", os.path.join(export["lists"], "group_N%d.txt" % n), "--config", "t",
           "--device", "cpu", "--encoder-chunk", "2", "--field-chunk", "2", "--point-chunk", "4000",
           "--subject-chunk", "2", "--out", str(out)] + list(extra)
    return subprocess.run(cmd, cwd=REPO, capture_output=True, text=True, timeout=900, stdin=subprocess.DEVNULL)


def test_run_cli_records(export, tmp_path):
    out = tmp_path / "ours_x_N5.json"
    res = _run_cli(export, export["ckpt"]["nores"], 5, out,
                   ["--svf-integration-grid", "fine", "--recenter", "2", "--two-pass", "--reps", "2"])
    assert res.returncode == 0, res.stdout[-3000:] + res.stderr[-3000:]
    rec = json.load(open(out))
    assert rec["status"] == "ok" and rec["tool"] == "ours" and rec["n"] == 5 and rec["config"] == "t"
    assert [r["rep"] for r in rec["reps"]] == [0, 1] and [r["warm"] for r in rec["reps"]] == [False, True]
    for r in rec["reps"]:
        assert r["nonfinite"] == {"fwd": 0, "inv": 0} and r["total_s"] > 0
        assert abs(r["per_subject_s"] * 5 - r["total_s"]) < 1e-9
        assert sum(p["s"] for p in r["phases"].values()) <= r["total_s"] * 1.01 + 0.05
        assert {"encode", "pass1_warp", "encode_pass2", "recenter_plan", "recenter_apply"} <= set(r["phases"])
        assert all(p["rss_peak_gb"] > 0 for p in r["phases"].values())
    assert rec["warm_total_s"] == rec["reps"][1]["total_s"]
    assert rec["host_peak_rss_gb"] > 0 and rec["load_images_s"] >= 0 and rec["model_load_s"] >= 0
    assert rec["store"]["chosen"] == "cpu" and rec["svf_integration"]["grid"] == "fine"
    assert rec["subjects_sha256"] == BC.list_sha256(os.path.join(export["lists"], "group_N5.txt"))
    assert rec["estimate"]["host_gb"]["pass1_moved_images"] == pytest.approx(5 * 4 * np.prod(SHAPE) / 1e9)
    # predict path on a residual model works; the streamed path refuses it (exit 2, record error)
    out2 = tmp_path / "res.json"
    res = _run_cli(export, export["ckpt"]["res"], 3, out2, ["--path", "predict", "--recenter", "1", "--reps", "1"])
    assert res.returncode == 0, res.stderr[-3000:]
    assert json.load(open(out2))["status"] == "ok"
    for ck in ("res", "cd"):
        res = _run_cli(export, export["ckpt"][ck], 3, out2, ["--path", "stream", "--reps", "1"])
        assert res.returncode == 2 and "--path stream needs" in res.stderr
        assert json.load(open(out2))["status"] == "error"


@pytest.mark.parametrize("exc,status,phase", [
    (lambda: torch.cuda.OutOfMemoryError("CUDA out of memory. Tried to allocate 2.00 GiB"), "oom_gpu", "encode"),
    (lambda: MemoryError(), "oom_host", "encode"),
    (lambda: RuntimeError("[enforce fail at alloc_cpu.cpp:118] DefaultCPUAllocator: can't allocate memory"),
     "oom_host", "encode"),
    (lambda: RuntimeError("something else broke"), "error", "encode")])
def test_run_oom_is_a_result(export, tmp_path, monkeypatch, exc, status, phase):
    calls = {"n": 0}
    real = SB.ST.encode_streamed

    def boom(*a, **k):
        calls["n"] += 1
        if calls["n"] == 2:            # rep 0 completes, rep 1 fails in its encode phase
            raise exc()
        return real(*a, **k)

    monkeypatch.setattr(SB.ST, "encode_streamed", boom)
    out = tmp_path / ("oom_%s.json" % status)
    code = SB.main(["run", "--checkpoint", export["ckpt"]["nores"], "--export-root", export["root"],
                    "--subjects-file", os.path.join(export["lists"], "group_N3.txt"), "--config", "oom",
                    "--device", "cpu", "--encoder-chunk", "2", "--reps", "2", "--out", str(out)])
    rec = json.load(open(out))
    assert rec["status"] == status and rec["phase_failed"] == phase and rec["failed_rep"] == 1
    assert len(rec["reps"]) == 1 and rec["reps"][0]["nonfinite"] == {"fwd": 0, "inv": 0}
    assert "encode" in rec["failed_rep_phases"] or rec["failed_rep_phases"] == {}
    assert code == (BC.EXIT_ERROR if status == "error" else BC.EXIT_OOM)
    if status == "error":
        assert "something else broke" in rec["message"] and "Traceback" in rec["traceback"]


def test_run_real_cuda_oom(export, tmp_path):
    if not torch.cuda.is_available():
        pytest.skip("CUDA not available")
    big = tmp_path / "big.pt"
    shape = (96, 112, 96)
    root = str(tmp_path / "exp")
    write_npy_export(root, n_train=4, n_val=0, shape=shape, seed=1, max_disp_vox=1.0)
    _small_svf_nores_checkpoint(str(big), shape)
    BC.write_group_lists(root, str(tmp_path / "l"), sizes=(4,), seed=0)
    out = tmp_path / "cuda_oom.json"
    cmd = [sys.executable, SCRIPT, "run", "--checkpoint", str(big), "--export-root", root,
           "--subjects-file", str(tmp_path / "l" / "group_N4.txt"), "--config", "oom", "--device", "cuda",
           "--svf-integration-grid", "fine", "--store-device", "cuda", "--gpu-mem-limit-gb", "0.01", "--reps", "1",
           "--out", str(out)]
    res = subprocess.run(cmd, cwd=REPO, capture_output=True, text=True, timeout=600, stdin=subprocess.DEVNULL,
                         env=dict(os.environ, CUDA_VISIBLE_DEVICES=os.environ.get("CUDA_VISIBLE_DEVICES", "0")))
    assert res.returncode == 3, res.stdout[-2000:] + res.stderr[-2000:]
    rec = json.load(open(out))
    assert rec["status"] == "oom_gpu" and rec["phase_failed"] == "encode" and "out of memory" in rec["message"]
    assert rec["gpu_mem_fraction"] < 0.01 and rec["gpu_name"]


def test_summarize_statuses(tmp_path):
    d = tmp_path / "recs"
    d.mkdir()

    def rec(name, **kw):
        base = {"tool": "ours", "config": "c", "n": 4, "status": "ok", "reps": []}
        base.update(kw)
        with open(d / (name + ".json"), "w") as f:
            json.dump(base, f)

    reps = [{"rep": 0, "total_s": 10.0, "phases": {"encode": {"s": 6.0}}},
            {"rep": 1, "total_s": 4.0, "phases": {"encode": {"s": 3.0}, "inv_fields": {"s": 1.0}}}]
    rec("ours_c_N4", reps=reps, gpu_peak_alloc_mib=2048.0, host_peak_rss_gb=3.5)
    rec("ours_c_N8", n=8, status="running", phase="fwd_fields")
    (d / "ours_c_N8.rc").write_text("137\n")
    rec("ours_c_N16", n=16, status="oom_gpu", phase_failed="encode", message="CUDA out of memory")
    (d / "ours_c_N16.rc").write_text("3\n")
    rec("sibling_s_N4", tool="sibling", config="s", status="skipped", message="disk")
    with open(d / "groups.json", "w") as f:
        json.dump({"sizes": [4]}, f)
    assert SB.main(["summarize", "--dir", str(d)]) == 0
    rows = {(r["tool"], r["n"]): r for r in json.load(open(d / "summary.json"))["rows"]}
    assert len(rows) == 4
    ok = rows["ours", 4]
    assert ok["status"] == "ok" and ok["warm_total_s"] == 4.0 and ok["per_subject_s"] == 1.0
    assert ok["warm_phases_s"] == {"encode": 3.0, "inv_fields": 1.0} and ok["gpu_peak_alloc_gib"] == 2.0
    assert rows["ours", 8]["status"].startswith("killed") and rows["ours", 8]["phase_failed"] == "fwd_fields"
    assert rows["ours", 16]["status"] == "oom_gpu" and rows["ours", 16]["phase_failed"] == "encode"
    assert rows["sibling", 4]["status"] == "skipped"
    text = (d / "summary.md").read_text()
    assert "killed (SIGKILL" in text and "oom_gpu (encode)" in text


def test_estimate_cli_and_numbers():
    res = subprocess.run([sys.executable, SCRIPT, "estimate", "--sizes", "101", "708"], cwd=REPO,
                         capture_output=True, text=True, timeout=300, stdin=subprocess.DEVNULL)
    assert res.returncode == 0, res.stderr[-2000:]
    assert "per subject (MB)" in res.stdout and " 708 " in res.stdout
    model = build_model(ModelConfig(deformation="svf_coarse", svf_residual=False)).eval()
    model.deformation.set_integration("fine")
    e = SB.estimate(model, 708, "predict", store="cuda")
    assert e["per_subject_mb"]["field"] == pytest.approx(82.575, abs=0.01)
    assert e["gpu_gb"]["svf_u_cache"] == pytest.approx(708 * 0.082575, rel=1e-3)
    s = SB.estimate(model, 708, "stream", two_pass=True, store="cpu")
    assert "svf_u_cache" not in s["gpu_gb"] and s["host_gb"]["encoder_store"] < e["gpu_gb"]["encoder_store"]


# ------------------------------------------------------------------ sibling wrapper (no TensorFlow)
def test_sibling_wrapper_memory_plan_and_inputs(export, tmp_path):
    shape = (160, 224, 192)
    small = SIB.plan_memory(101, shape, 37.0, 2, "auto", "auto", 128.0, 500.0)
    assert small["field_store"] == "ram" and small["store"] == "ram" and small["disk_need_gb"] == 0
    assert small["fields_gb"] == pytest.approx(101 * 2 * 82.575e6 / 1e9, rel=1e-3)
    big = SIB.plan_memory(708, shape, 270.0, 2, "auto", "auto", 128.0, 500.0)
    assert big["field_store"] == "disk" and big["store"] == "disk"
    assert big["disk_need_gb"] == pytest.approx(270.0 + big["fields_gb"]) and big["disk_ok"]
    tight = SIB.plan_memory(708, shape, 270.0, 2, "auto", "auto", 128.0, 300.0)
    assert not tight["disk_ok"]
    none = SIB.plan_memory(708, shape, 270.0, 0, "auto", "auto", 128.0, None)
    assert none["field_store"].startswith("none") and none["fields_gb"] == 0 and none["disk_ok"]
    # store RAM budget is reduced by the fields kept in RAM
    mid = SIB.plan_memory(202, shape, 75.0, 2, "ram", "auto", 128.0, 500.0)
    assert mid["store"] == "disk" and SIB.plan_memory(202, shape, 75.0, 0, "ram", "auto", 128.0, 500.0)["store"] == "ram"
    # bad sibling repo -> exit 2 before any TensorFlow import, record written
    out = tmp_path / "sib.json"
    code = SIB.main(["--sibling-repo", str(tmp_path), "--checkpoint", "x", "--export-root", export["root"],
                     "--subjects-file", os.path.join(export["lists"], "group_N3.txt"), "--config", "s",
                     "--out", str(out)])
    rec = json.load(open(out))
    assert code == 2 and rec["status"] == "error" and "not a brain-group-rad clone" in rec["message"]
    assert rec["tool"] == "sibling" and rec["n"] == 3 and "tensorflow" not in sys.modules


def test_gpu_sampler_and_rss():
    assert BC.rss_gb() > 0 and BC.peak_rss_gb() >= BC.rss_gb() * 0.5
    s = BC.GpuSampler(0.05).start()
    if torch.cuda.is_available():
        x = torch.ones(64 * 2 ** 20, device="cuda")     # 256 MiB
        torch.cuda.synchronize()
        import time
        time.sleep(1.5)
        del x
    m = s.stop()
    if torch.cuda.is_available() and s.samples:
        assert m is None or m >= 256     # None: nvidia-smi does not list the pid (e.g. WSL)
    budget, src = BC.mem_budget_gb({"SLURM_MEM_PER_NODE": "131072"})
    assert budget == pytest.approx(131072 * 2 ** 20 / 1e9) and src == "SLURM_MEM_PER_NODE"
