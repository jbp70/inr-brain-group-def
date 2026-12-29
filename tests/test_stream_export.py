"""Streamed export (python -m inrgroup.predict --stream-export, inrgroup/stream_export.py): the
same files and statistics as the default export, bounded GPU memory, rejections, helpers."""
import json
import os
import shutil
import sys

import nibabel as nib
import numpy as np
import pytest
import torch

from inrgroup import fields as FL
from inrgroup import predict as PR
from inrgroup import stream as ST
from inrgroup import stream_export as SE
from inrgroup.dataio import find_subjects
from inrgroup.evaluator import find_bgr_repo
from inrgroup.model import ModelConfig, build_model
from inrgroup.synthetic import write_processed
from tests.test_export import (SHAPE, _cascade_checkpoint, _convention_best, _expected_files, _small_checkpoint,
                               _small_stage_checkpoint, _small_svf_checkpoint, _small_svf_nores_checkpoint,
                               _template_eval, processed)  # noqa: F401

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(REPO, "scripts"))
import compare_exports as CE  # noqa: E402

RC2_FINE = ["--recenter", "2", "--svf-integration-grid", "fine"]
RUN_SPECIFIC = {"timing_s", "gpu_peak", "gpu_peak_encode", "git_sha", "stream", "checkpoint", "compose_s"}


def _nores_ckpt(path, factor, coarse_mm=0.5, vel_seed=3):
    """`_small_svf_nores_checkpoint` with a velocity factor (1 = the 1 mm head)."""
    cfg = ModelConfig(grid_shape=SHAPE, enc_widths=(8, 16, 16), feature_scales=(2, 4, 8), feature_dim=8,
                      hidden=16, layers=2, deformation="svf_coarse", svf_factor=factor, svf_steps=7,
                      svf_residual=False)
    torch.manual_seed(0)
    model = build_model(cfg).eval()
    vel = model.encoder.vel_head.conv
    with torch.no_grad():
        vel.weight.copy_(torch.randn(vel.weight.shape, generator=torch.Generator().manual_seed(vel_seed)))
        images = torch.rand((3, 1) + SHAPE, generator=torch.Generator().manual_seed(2))
        feats = model.encode(images)
        vel.weight.mul_(coarse_mm / max(float(feats.velocity.abs().max()), 1e-8))
    torch.save({"model": model.state_dict(), "model_config": cfg.to_dict(), "step": 4}, path)
    return path


@pytest.fixture(scope="module")
def ckpts(tmp_path_factory):
    d = tmp_path_factory.mktemp("se_ckpt")
    p = lambda name: str(d / (name + ".pt"))  # noqa: E731
    nores = p("nores")
    _small_svf_nores_checkpoint(nores, SHAPE)
    s1 = p("stage1")
    _small_svf_nores_checkpoint(s1, SHAPE, vel_seed=5)
    res, cd = p("res"), p("cd")
    _small_svf_checkpoint(res, SHAPE)
    _small_checkpoint(cd, SHAPE)
    f1 = _nores_ckpt(p("nores_f1"), 1, vel_seed=7)
    stg = _small_stage_checkpoint(p("stage"), SHAPE)
    return {"nores": nores, "stage1": s1, "res": res, "cd": cd, "stage": stg,
            "stage_v2": _cascade_checkpoint(p("stage_v2"), stg, "recursive", 2),
            "v1": _cascade_checkpoint(p("v1"), nores, "frozen", stage1=s1),
            "v2k2": _cascade_checkpoint(p("v2k2"), nores, "recursive", 2),
            "v2k3": _cascade_checkpoint(p("v2k3"), nores, "recursive", 3),
            "v1f1": _cascade_checkpoint(p("v1f1"), f1, "frozen", stage1=s1),
            "v1res": _cascade_checkpoint(p("v1res"), nores, "frozen", stage1=res)}


def _args(ck, processed_dir, device="cpu", store="cpu"):
    return ["--checkpoint", ck, "--processed-dir", processed_dir, "--device", device, "--store-device", store,
            "--encoder-chunk", "3", "--point-chunk", "20000", "--subject-chunk", "3"]


def _strip(rec):
    if isinstance(rec, dict):
        return {k: _strip(v) for k, v in rec.items() if k not in RUN_SPECIFIC}
    if isinstance(rec, list):
        return [_strip(v) for v in rec]
    return rec


def _done(out):
    with open(os.path.join(out, "predict.json")) as f:
        return json.load(f)


def _assert_same(a, b, stream_b=True):
    res = CE.compare(a, b, 0.0)
    bad = {k: r for k, r in res["files"].items() if r.get("max_abs_diff", 0.0) or r.get("diff_voxels", 0)
           or not r["same_layout"]}
    assert res["identical"], (bad, {k: s for k, s in res["stats"].items() if not s["equal"]})
    ra, rb = _done(a), _done(b)
    assert set(rb) == set(ra) | ({"stream"} if stream_b else set()), set(ra) ^ set(rb)
    assert _strip(ra) == _strip(rb)
    return ra, rb


def _run(argv):
    rc = PR.run(argv)
    assert rc == 0, argv
    return argv[argv.index("--out") + 1]


def run_pair(ck, flags, processed_dir, tmp, name, device="cpu", store="cpu", stream_flags=()):
    """Default export A and streamed export B with the same flags; asserts identical outputs."""
    a = _run(_args(ck, processed_dir, device, store) + ["--out", str(tmp / (name + "_A"))] + list(flags))
    b = _run(_args(ck, processed_dir, device, store) + ["--out", str(tmp / (name + "_B")), "--stream-export"]
             + list(flags) + list(stream_flags))
    ra, rb = _assert_same(a, b)
    assert set(os.listdir(b)) == _expected_files(find_subjects(processed_dir))
    st = rb["stream"]
    assert st["store_device"] == str(torch.device(store)) and st["passes"] >= 1 and st["vote_labels"] >= 2
    return a, b, ra, rb


CPU_CASES = {
    "nores_default": ("nores", []),
    "nores_rc2_fine": ("nores", RC2_FINE),
    "nores_two_pass_rc2_fine": ("nores", ["--two-pass"] + RC2_FINE),
    "nores_scale13_rc2": ("nores", ["--svf-velocity-scale", "1.3", "--recenter", "2"]),
    "v2k2_rc2_fine": ("v2k2", RC2_FINE),
    "v2k3_rc2_fine": ("v2k3", RC2_FINE),
    "v1_rc2_fine": ("v1", RC2_FINE),
    "v1_rc0_coarse": ("v1", []),
    "v1f1_rc2_fine": ("v1f1", RC2_FINE),
}


@pytest.mark.parametrize("case", sorted(CPU_CASES))
def test_stream_equals_default_cpu(case, ckpts, processed, tmp_path):
    ck, flags = CPU_CASES[case]
    _, _, ra, rb = run_pair(ckpts[ck], flags, processed, tmp_path, case)
    passes = {"v2k3": 3}.get(ck, 1 if ck == "nores" and "--two-pass" not in flags else 2)
    assert rb["stream"]["passes"] == passes
    assert rb["nonfinite"] == {"fwd": 0, "inv": 0}
    if "--recenter" in flags:
        assert rb["recenter"]["status"] == "ok"
    if ck.startswith("v"):
        assert rb["cascade"]["passes"] == passes and len(rb["cascade"]["pass_records"]) == passes - 1


def test_stream_chunking_and_writers_identical(ckpts, processed, tmp_path):
    """--field-chunk 1 / 3 and --write-workers 0 / 2 give the same folder (v2k2, rc2 fine)."""
    outs = []
    for fc, ww in ((1, 0), (3, 2)):
        out = str(tmp_path / ("fc%d_ww%d" % (fc, ww)))
        _run(_args(ckpts["v2k2"], processed) + ["--out", out, "--stream-export", "--field-chunk", str(fc),
                                                "--write-workers", str(ww)] + RC2_FINE)
        outs.append(out)
    _assert_same(outs[0], outs[1], stream_b=False)
    s0, s1 = _done(outs[0])["stream"], _done(outs[1])["stream"]
    assert (s0["field_chunk"], s0["write_workers"], s1["field_chunk"], s1["write_workers"]) == (1, 0, 3, 2)


CUDA_CASES = {"nores": ("nores", RC2_FINE), "v2k2": ("v2k2", RC2_FINE), "v1": ("v1", RC2_FINE)}


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA not available")
@pytest.mark.parametrize("store", ["cuda", "cpu"])
@pytest.mark.parametrize("case", sorted(CUDA_CASES))
def test_stream_equals_default_cuda(case, store, ckpts, processed, tmp_path, monkeypatch):
    ck, flags = CUDA_CASES[case]
    monkeypatch.setattr(ST, "STAGE_MIN_BYTES", 0)       # stage every store copy through a small ring
    monkeypatch.setattr(ST, "STAGE_SLOT_BYTES", 8192)
    _, b, _, rb = run_pair(ckpts[ck], flags, processed, tmp_path, case, device="cuda", store=store)
    assert rb["stream"]["pinned"] is (store == "cpu")
    assert (rb["stream"]["pinned_bytes"] > 0) is (store == "cpu") and rb["stream"]["spill"] is False
    assert rb["gpu_peak"]["peak_allocated_mib"] > 0 and "final" in rb["stream"]["gpu_peak_by_phase"]
    if store == "cpu":   # pageable store: same folder
        c = _run(_args(ckpts[ck], processed, "cuda", "cpu") + ["--out", str(tmp_path / (case + "_C")),
                                                                "--stream-export", "--no-pin-store"] + flags)
        _assert_same(b, c, stream_b=False)
        assert _done(c)["stream"]["pinned"] is False


REJECT = {
    "res": ("res", [], "svf_coarse with a residual"),
    "cd": ("cd", [], "centered_disp"),
    "v1res": ("v1res", RC2_FINE, "stage 1: svf_coarse with a residual"),
    "steps0": ("nores", ["--svf-integration-steps", "0"], "integration steps 0"),
    "enc0": ("nores", ["--encoder-chunk", "0"], "--encoder-chunk"),
    "stage": ("stage", [], "does not support implicit-stage models yet (ModelConfig implicit_stage true); run "
                           "without --stream-export"),
    "stage_v2": ("stage_v2", RC2_FINE, "does not support implicit-stage models yet"),
}


@pytest.mark.parametrize("case", sorted(REJECT))
def test_stream_rejections(case, ckpts, processed, tmp_path, capsys):
    ck, extra, needle = REJECT[case]
    bad = str(tmp_path / "bad")
    rc = PR.run(_args(ckpts[ck], processed) + ["--out", bad, "--stream-export"] + extra)
    err = capsys.readouterr().err
    assert rc == 2, err[-2000:]
    assert "--stream-export" in err and needle in err, err[-2000:]
    assert not os.path.exists(bad)


@pytest.mark.parametrize("extra", [["--field-chunk", "0"], ["--write-workers", "-1"]])
def test_stream_parser_rejections(extra, ckpts, processed, tmp_path, capsys):
    bad = str(tmp_path / "bad")
    with pytest.raises(SystemExit) as e:
        PR.run(_args(ckpts["nores"], processed) + ["--out", bad, "--stream-export"] + extra)
    assert e.value.code == 2
    err = capsys.readouterr().err
    assert "--stream-export" in err and extra[0] in err, err
    assert not os.path.exists(bad)


# ------------------------------------------------------------------ disk spill (--spill-dir)
SPILL_CASES = {"nores_rc2_fine": ("nores", RC2_FINE), "v2k2_rc2_fine": ("v2k2", RC2_FINE),
               "v1_rc0_coarse": ("v1", [])}


@pytest.mark.parametrize("case", sorted(SPILL_CASES))
def test_stream_spill_equals_default(case, ckpts, processed, tmp_path, device):
    """--spill-dir (images, velocities and encoder store in memory-mapped files, store cpu) gives
    the default path's folder; the spill directory is empty and removed afterwards."""
    ck, flags = SPILL_CASES[case]
    root = tmp_path / "spill_root"
    _, _, _, rb = run_pair(ckpts[ck], flags, processed, tmp_path, case, device=device.type, store="cpu",
                           stream_flags=["--spill-dir", str(root)])
    st = rb["stream"]
    assert st["spill"] is True and st["spill_bytes"] > 0 and st["spill_dir"].startswith(str(root))
    assert os.path.isdir(root) and os.listdir(root) == []
    if sys.platform.startswith("linux"):
        assert st["host_peak_anon_gb"] > 0 and st["host_peak_rss_sampled_gb"] >= st["host_peak_anon_gb"]


def test_stream_spill_rejections(ckpts, processed, tmp_path, capsys):
    bad = str(tmp_path / "bad")
    rc = PR.run(_args(ckpts["nores"], processed, "cpu", "cpu") + ["--out", bad, "--stream-export", "--spill-dir",
                                                              str(tmp_path / "s")])
    assert rc == 0      # sanity: cpu store accepted
    shutil.rmtree(bad)
    if torch.cuda.is_available():
        rc = PR.run(_args(ckpts["nores"], processed, "cuda", "cuda") + ["--out", bad, "--stream-export",
                                                                         "--spill-dir", str(tmp_path / "s")])
        err = capsys.readouterr().err
        assert rc == 2 and "--spill-dir needs --store-device cpu" in err, err[-2000:]
        assert not os.path.exists(bad)
    with pytest.raises(SystemExit) as e:
        PR.run(_args(ckpts["nores"], processed) + ["--out", bad, "--spill-dir", str(tmp_path / "s")])
    assert e.value.code == 2 and "--spill-dir needs --stream-export" in capsys.readouterr().err
    assert not os.path.exists(bad)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA not available")
@pytest.mark.parametrize("ck", ["nores", "v2k2", "v1"])
@pytest.mark.parametrize("sc,fc", [(6, 1), (6, 4), (4, 3)])
def test_stream_equals_default_cuda_misaligned_chunks(ck, sc, fc, ckpts, tmp_path):
    """cuda, N 6: several field chunks, --field-chunk not aligned with --subject-chunk (the cluster
    confirmation compares field chunk 4 with a SUBJECT_CHUNK 32 reference): bit-identical."""
    root = str(tmp_path / "proc6")
    write_processed(root, 6, SHAPE, seed=11)
    base = _args(ckpts[ck], root, "cuda", "cuda")
    base[base.index("--subject-chunk") + 1] = str(sc)
    a = _run(base + ["--out", str(tmp_path / "A")] + RC2_FINE)
    b = _run(base + ["--out", str(tmp_path / "B"), "--stream-export", "--field-chunk", str(fc)] + RC2_FINE)
    _assert_same(a, b)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA not available")
def test_gpu_store_warning(ckpts, caplog):
    model = _load_model(ckpts["nores"], "cuda")
    cuda = torch.device("cuda")
    assert PR._gpu_store_warning([model], 1, cuda) is None
    assert PR._gpu_store_warning([model], 10 ** 9, torch.device("cpu")) is None
    with caplog.at_level("WARNING"):
        msg = PR._gpu_store_warning([model, model], 10 ** 9, cuda)
    assert msg and "--store-device cpu" in msg and "--spill-dir" in msg and msg in caplog.text


def test_stream_evaluator(ckpts, processed, tmp_path):
    bgr = find_bgr_repo()
    if bgr is None:
        pytest.skip("sibling evaluator (brain-group-rad/evaluation/evaluate.py) not found; set BGR_REPO")
    out = _run(_args(ckpts["v2k2"], processed) + ["--out", str(tmp_path / "v2k2_stream"), "--stream-export"]
               + RC2_FINE)
    _convention_best(bgr, processed, out, tmp_path, "stream_v2k2")
    ev = _template_eval(bgr, processed, out, tmp_path, "stream_v2k2")
    print("\nstreamed v2k2 (rc2 fine): evaluator %s" % ev)
    assert ev["centrality"] <= 2e-3 and ev["inv_inv"] < 0.05


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA not available")
def test_stream_gpu_memory_bounded(ckpts, tmp_path):
    """Streamed nores rc2 fine with --store-device cpu: the GPU peak at N 12 is within 2 % of N 4
    (the default path's peaks are printed for contrast). --field-chunk 2 gives N 4 more than one
    chunk: the label count planes exist from the first subject on, so a one-chunk group would peak
    without them."""
    root = str(tmp_path / "proc12")
    names = write_processed(root, 12, SHAPE, seed=9)
    peaks = {}
    for n in (4, 12):
        sf = tmp_path / ("subjects%d.txt" % n)
        sf.write_text("\n".join(names[:n]) + "\n")
        for kind, extra in (("stream", ["--stream-export", "--field-chunk", "2"]), ("default", [])):
            out = _run(_args(ckpts["nores"], root, "cuda", "cpu") + ["--subjects-file", str(sf), "--out",
                                                                     str(tmp_path / ("%s%d" % (kind, n)))]
                       + RC2_FINE + extra)
            peaks[kind, n] = _done(out)["gpu_peak"]["peak_allocated_mib"]
    print("\nGPU peak allocated MiB: streamed N4 %.1f / N12 %.1f; default N4 %.1f / N12 %.1f"
          % (peaks["stream", 4], peaks["stream", 12], peaks["default", 4], peaks["default", 12]))
    assert peaks["stream", 12] <= 1.02 * peaks["stream", 4]


# ------------------------------------------------------------------ helpers
@pytest.mark.parametrize("big_n", [False, True])
def test_label_vote_equals_majority_vote(device, big_n):
    g = torch.Generator().manual_seed(4)
    n, shape = 6, (7, 5, 4)
    labels = torch.randint(0, 4, (n,) + shape, generator=g).to(torch.int32) * 3   # labels 0, 3, 6, 9
    labels[:3, 0] = 9           # ties at x = 0: 9 x 3 vs 2 x 3 -> the smaller label wins
    labels[3:, 0] = 2
    labels[:, 1, 0] = torch.tensor([5, 5, 7, 7, 1, 2], dtype=torch.int32)[:, None]
    labels[1, 2] = 11           # a label present in one subject only
    labels = labels.to(device)
    vote = SE.LabelVote(shape, 40000 if big_n else n, device)
    assert vote.dtype == (torch.int32 if big_n else torch.int16)
    for i in range(n):
        vote.add(labels[i])
    got = vote.result()
    want = FL.majority_vote(labels)
    assert got.dtype == torch.int32 and torch.equal(got, want)
    assert int(got[0, 0, 0]) == 2 and int(got[1, 0, 0]) == 5
    assert vote.nbytes == len(vote.planes) * int(np.prod(shape)) * (4 if big_n else 2)


@pytest.mark.parametrize("workers", [0, 2])
def test_writer_pool_reraises(tmp_path, workers):
    pool = SE.NiftiWriterPool(workers)
    ok = str(tmp_path / "ok.nii.gz")
    bad = str(tmp_path / "missing_dir" / "x.nii.gz")
    arr = np.zeros((3, 3, 3), np.float32)
    pool.submit([(ok, arr, np.eye(4))])
    if workers == 0:
        with pytest.raises(OSError):
            pool.submit([(bad, arr, np.eye(4))])
        pool.close()
    else:
        pool.submit([(bad, arr, np.eye(4))])
        with pytest.raises(OSError):
            pool.close()
    assert os.path.exists(ok) and pool.busy_s > 0


def test_stream_write_failure_leaves_no_done_marker(ckpts, processed, tmp_path, monkeypatch):
    real = PR.write_nifti

    def failing(path, array, affine):
        if path.endswith("_moved_seg.nii.gz"):
            raise OSError("disk full (test)")
        return real(path, array, affine)

    monkeypatch.setattr(PR, "write_nifti", failing)
    out = str(tmp_path / "fail")
    with pytest.raises(OSError):
        PR.run(_args(ckpts["nores"], processed) + ["--out", out, "--stream-export"])
    assert not os.path.exists(os.path.join(out, "predict.json"))


def _load_model(ck, device="cpu"):
    from inrgroup import compat
    d = compat.torch_load(ck)
    model = build_model(ModelConfig.from_dict(d["model_config"])).to(device).eval()
    model.load_state_dict(d["model"])
    return model


@pytest.mark.parametrize("two_pass", [False, True])
def test_fields_only_equals_written(ckpts, processed, tmp_path, two_pass):
    flags = (["--two-pass"] if two_pass else []) + RC2_FINE
    out = _run(_args(ckpts["nores"], processed) + ["--out", str(tmp_path / "full"), "--stream-export"] + flags)
    subjects = find_subjects(processed)
    images, affine = PR.load_images_checked(subjects, SHAPE, 1.0)
    model = _load_model(ckpts["nores"])
    model.deformation.set_integration("fine")
    got = {}
    opt = PR.ExportOptions(point_chunk=20000, subject_chunk=3, device="cpu", recenter=2)
    res = SE.export_streamed([model, model] if two_pass else [model], images, None, None, affine, model.grid, None,
                             opt, SE.StreamOptions(), {}, 3, "cpu", "two_pass" if two_pass else "single",
                             fields_only=True, on_fields=lambda i, f, e: got.__setitem__(i, (f.numpy().copy(),
                                                                                              e.numpy().copy())))
    assert sorted(got) == list(range(len(subjects)))
    assert res["nonfinite"] == {"fwd": 0, "inv": 0} and res["centrality"]["before"]["mean_mm"] > 0
    for i, s in enumerate(subjects):
        fwd = np.asanyarray(nib.load(os.path.join(out, s["dir"] + "_fwd.nii.gz")).dataobj)
        inv = np.asanyarray(nib.load(os.path.join(out, s["dir"] + "_inv.nii.gz")).dataobj)
        assert np.array_equal(fwd, got[i][0]) and np.array_equal(inv, got[i][1])


def test_compare_exports_cli(ckpts, processed, tmp_path):
    a = _run(_args(ckpts["nores"], processed) + ["--out", str(tmp_path / "A"), "--stream-export"])
    b = str(tmp_path / "B")
    shutil.copytree(a, b)
    rep = str(tmp_path / "cmp.json")
    assert CE.main([a, b, "--out", rep]) == 0
    with open(rep) as f:
        assert json.load(f)["identical"] is True
    s = find_subjects(processed)[1]
    path = os.path.join(b, s["dir"] + "_moved.nii.gz")
    img = nib.load(path)
    arr = np.asanyarray(img.dataobj).copy()
    arr[5, 5, 5] += 1e-3
    nib.save(nib.Nifti1Image(arr, img.affine), path)
    assert CE.main([a, b]) == 1
    assert CE.main([a, b, "--atol", "1e-2"]) == 0
    os.remove(path)
    assert CE.main([a, b]) == 2
