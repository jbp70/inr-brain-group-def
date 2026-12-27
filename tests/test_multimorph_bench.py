"""scripts/multimorph_scaling_bench.py with a fake MultiMorph clone (the real one is not local)."""
import json
import os
import subprocess
import sys
import textwrap

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SCRIPT = os.path.join(REPO, "scripts", "multimorph_scaling_bench.py")

FAKE_BAI = '''
import torch
class Net(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.w = torch.nn.Parameter(torch.ones(1))
    def forward(self, x):
        b, g = x.shape[:2]
        f = torch.zeros((b, g, 3) + tuple(x.shape[-3:])) * self.w
        return f, -f
def load_model(path, img_size):
    if str(path).endswith("oom.pt"):
        raise RuntimeError("CUDA out of memory. Tried to allocate 2.00 GiB")
    return Net()
'''
FAKE_DL = '''
import torch
class SubGroupLoader3D:
    def __init__(self, data, labels, segmentations, file_names, segmentation_to_one_hot):
        assert segmentations is not None and len(segmentations) == len(data)
        self.n = len(data)
    def _get_img_size(self):
        return [4, 6, 5]
    def __getitem__(self, i):
        return {"image": torch.rand(self.n, 1, 4, 6, 5), "segmentation": torch.zeros(self.n, 1, 4, 6, 5)}
'''
FAKE_GROUP = '''
import torch
class Warp3d(torch.nn.Module):
    def __init__(self, size, mode="bilinear"):
        super().__init__()
    def forward(self, x, f):
        return x
'''


def _fake_clone(tmp_path):
    src = tmp_path / "mm" / "src"
    (src / "layers").mkdir(parents=True)
    (src / "build_atlas_inference.py").write_text(textwrap.dedent(FAKE_BAI))
    (src / "dataloader.py").write_text(textwrap.dedent(FAKE_DL))
    (src / "layers" / "__init__.py").write_text("")
    (src / "layers" / "group.py").write_text(textwrap.dedent(FAKE_GROUP))
    proc = tmp_path / "proc"
    for s in ("a", "b", "c"):
        (proc / (s + "_T1w")).mkdir(parents=True)
        (proc / (s + "_T1w") / "image.nii.gz").write_bytes(b"")
    (tmp_path / "list.txt").write_text("a\nb_T1w\nc\n")
    return str(tmp_path / "mm"), str(proc)


def _run(*args):
    return subprocess.run([sys.executable, SCRIPT] + list(args), capture_output=True, text=True, timeout=120)


def test_run_ok_oom_and_summarize(tmp_path):
    mm, proc = _fake_clone(tmp_path)
    common = ["run", "--multimorph-dir", mm, "--processed-dir", proc, "--subjects-file", str(tmp_path / "list.txt"),
              "--device", "cpu", "--reps", "3"]
    res = _run(*common, "--n", "2", "--out", str(tmp_path / "r" / "multimorph_N2.json"))
    assert res.returncode == 0, res.stderr
    rec = json.loads((tmp_path / "r" / "multimorph_N2.json").read_text())
    assert rec["status"] == "ok" and rec["n"] == 2 and len(rec["times_s"]) == 3
    assert rec["input_shape"] == [1, 2, 1, 4, 6, 5] and rec["warm_s"] == min(rec["times_s"][1:])
    assert rec["model"].endswith(os.path.join("trained_models", "model_cvpr.pt"))
    # out of memory is a result (exit 0)
    res = _run(*common, "--n", "3", "--model", str(tmp_path / "oom.pt"), "--out", str(tmp_path / "r" / "multimorph_N3.json"))
    assert res.returncode == 0, res.stderr
    rec = json.loads((tmp_path / "r" / "multimorph_N3.json").read_text())
    assert rec["status"] == "oom" and "out of memory" in rec["error"]
    # too few subjects listed -> error record, exit 1
    res = _run(*common, "--n", "4", "--out", str(tmp_path / "r" / "multimorph_N4.json"))
    assert res.returncode == 1
    assert json.loads((tmp_path / "r" / "multimorph_N4.json").read_text())["status"] == "error"
    res = _run("summarize", "--dir", str(tmp_path / "r"))
    assert res.returncode == 0
    lines = res.stdout.splitlines()
    assert lines[0].startswith("| tool | device | N |") and len(lines) == 5
    assert "| multimorph | cpu | 2 | ok |" in res.stdout and "| multimorph | cpu | 3 | oom | - |" in res.stdout
