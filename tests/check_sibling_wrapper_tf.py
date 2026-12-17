"""Check of scripts/sibling_scaling_bench.py in the sibling's TF 2.10 environment (not collected by
pytest: needs TensorFlow and a brain-group-rad clone, read only).

    PYTHONDONTWRITEBYTECODE=1 CUDA_VISIBLE_DEVICES= python tests/check_sibling_wrapper_tf.py <brain-group-rad>

1. every sibling internal the wrapper uses exists (the API of scripts/timing/time_ours.py);
2. inference.cli.parse_args accepts the wrapper's argument list (deform, TTA none, check off);
3. `fields_rep` with a fake StreamedRunner (random smooth fields through the real sink:
   canonical.to_canonical, and the real inference.recenter rounds) on a small grid, with the RAM
   and the disk field store and without re-centring: no non-finite values, the re-centring
   record, the disk store's temporary files removed.
Prints CHECK OK at the end.
"""
import os
import sys
import tempfile

sys.dont_write_bytecode = True
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(HERE), "scripts"))


def main(bgr):
    bgr = os.path.abspath(bgr)
    sys.path.insert(0, bgr)
    import numpy as np
    import sibling_scaling_bench as SIB
    from inference import cli
    from inference import predict as PR
    import tensorflow as tf
    from inference import canonical as CN
    from inference import recenter as RC
    from inference import runner as RN
    from inference import store as SToR

    for mod, names in ((cli, ("parse_args",)),
                       (PR, ("setup_device", "_new_record", "_peek_config", "_setup_levels", "_setup_tta", "_load",
                             "_slice")),
                       (CN, ("to_canonical", "GRID_SHAPE", "GRID_SPACING", "write_nifti")),
                       (RC, ("Recenterer",)), (RN, ("StreamedRunner",)),
                       (SToR, ("estimate_store_gb", "choose_store"))):
        missing = [n for n in names if not hasattr(mod, n)]
        assert not missing, (mod.__name__, missing)
    print("sibling API ok; GRID_SHAPE", CN.GRID_SHAPE, "TF", tf.__version__, "python", sys.version.split()[0])

    tmp = tempfile.mkdtemp(prefix="sibcheck_")
    ck = os.path.join(tmp, "ckpt")
    os.makedirs(ck)
    subj = os.path.join(tmp, "group.txt")
    with open(subj, "w") as f:
        f.write("a/b\n")
    out = os.path.join(tmp, "out")
    args = cli.parse_args(["run", "--checkpoint", ck, "--processed-dir", tmp, "--branches", "deform", "--out", out,
                           "--overwrite", "--tta", "none", "--check-internal", "0", "--subjects-file", subj,
                           "--precision", "checkpoint", "--recenter", "2"])
    assert args.branches == "deform" and args.recenter == 2 and args.tta == "none"
    print("cli.parse_args ok: chunks", args.chunk_l1, args.chunk_l2, args.chunk_l4)

    shape, spacing, n = (16, 20, 16), (1.0, 1.0, 1.0), 5
    rng = np.random.default_rng(0)
    images = rng.random((n,) + shape).astype(np.float32)

    def smooth(scale):
        from scipy import ndimage
        f = np.stack([ndimage.gaussian_filter(rng.standard_normal(shape), 3.0) for _ in range(3)], -1)
        return (f * scale / np.abs(f).max()).astype(np.float32)

    class FakeRunner(object):
        def run(self, imgs, branches, sink):
            assert branches == "deform"
            for i0, i1 in ((0, 2), (2, 4), (4, 5)):
                u = np.stack([smooth(1.5) for _ in range(i1 - i0)])
                sink(i0, i1, {"A": None, "U1": tf.constant(u), "U1_inv": tf.constant(-u)})
            return {"timing_s": {"l1": 0.1}, "gpu_peak_mb": None}

    for rc, fs in ((2, "ram"), (2, "disk"), (0, "none")):
        d = tempfile.mkdtemp(prefix="fs_", dir=tmp)
        e = SIB.fields_rep(PR, CN, RC, FakeRunner(), images, shape, spacing, rc, fs, d)
        assert e["nonfinite"] == {"fwd": 0, "inv": 0}, e["nonfinite"]
        assert set(e["phases"]) == {"model_and_fields", "sink_host", "recenter"}
        if rc:
            cen = e["recenter"]["centrality_by_round"]
            assert e["recenter"]["status"] == "ok" and cen[-1]["mean_mm"] < cen[0]["mean_mm"], cen
            print("recenter %s: centrality %.4f -> %.4f mm, tmp %.4f GB" % (
                fs, cen[0]["mean_mm"], cen[-1]["mean_mm"], e["recenter"]["tmp_gb"]))
        assert os.listdir(d) == [], os.listdir(d)       # Recenterer.close removed its files
    plan = SIB.plan_memory(708, CN.GRID_SHAPE, 270.0, 2, "auto", "auto", 128.0, 1000.0)
    print("plan N 708:", {k: plan[k] for k in ("field_store", "store", "disk_need_gb", "fields_gb")})
    print("CHECK OK")


if __name__ == "__main__":
    main(sys.argv[1])
