"""Mixed precision (--amp) and gradient checkpointing (--ckpt-encoder, --ckpt-decoder C) of the
train step.

* Gradient equality of the full train-step loss (encoder, deformation, sampling, all losses),
  plain vs checkpointed encoder / decoder (several chunk sizes), cpu and cuda, float32 and
  float64 (the exactness proof).
* AMP train steps (CUDA): fp16 encoder, finite losses, parameters updated, gradients close to
  fp32, GradScaler skip and back-off on non-finite gradients (reported as non-finite steps like
  the fp32 path), scaler state in the trainer state dict and on resume.
"""
import math

import pytest
import torch

from inrgroup import compat
from inrgroup.coords import sample_volume
from inrgroup.decoders import FiLMSiren
from inrgroup.losses import LossConfig, compute_losses
from inrgroup.model import ModelConfig, build_model
from inrgroup.sampling import PatchSampler, sample_labels_onehot
from inrgroup.synthetic import make_phantom_group
from inrgroup.train import Trainer

SHAPE = (24, 28, 24)
N = 3
N_CLASSES = 5
PATCHES, PATCH_SIZE = 2, 5                  # K = 250 points, N K = 750 decoder rows
ROWS = N * PATCHES * PATCH_SIZE ** 3
MODEL = dict(enc_widths=(8, 16, 16), feature_scales=(2, 4, 8), feature_dim=8, hidden=32, layers=3)
LOSS = LossConfig(ncc_window=5)
MLP_EXTRA = {"fourier": {}, "siren": {"omega0": 30.0}}

needs_cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA not available")


def _group(dtype=torch.float32):
    _, _, images, labels, _ = make_phantom_group(N, SHAPE, seed=0, max_disp_vox=2.0, n_classes=N_CLASSES - 1)
    return torch.from_numpy(images)[:, None].to(dtype), torch.from_numpy(labels)


def _model(mlp="fourier", **kw):
    """Same weights for every checkpointing option. The zero-initialized output layer (and FiLM)
    is perturbed, otherwise only the output layer would get a gradient at initialization."""
    compat.seed_all(0)
    model = build_model(ModelConfig(grid_shape=SHAPE, decoder=mlp, **MODEL, **MLP_EXTRA[mlp]), **kw)
    dec = model.deformation.decoder
    g = torch.Generator().manual_seed(1)
    with torch.no_grad():
        for lin in [dec.out] + ([dec.film] if isinstance(dec, FiLMSiren) else []):
            lin.weight.copy_(torch.randn(lin.weight.shape, generator=g) * 0.05)
    return model


def _points(model, device, dtype):
    sampler = PatchSampler(model.grid, PATCHES, PATCH_SIZE, 1.0, None, 0.0, seed=0)
    x, patch_shape = sampler.sample(0, device=device)
    return x.to(dtype), patch_shape


def _loss_and_grads(model, images, labels, x, patch_shape):
    """The train step's forward (inrgroup.train.Trainer.train_step without flips) and backward."""
    model.train()
    model.zero_grad(set_to_none=True)
    feats = model.encode(images)
    phi = model.maps(feats, x)
    w = sample_volume(images, phi, model.grid)[..., 0]
    s = sample_labels_onehot(labels, phi, model.grid, N_CLASSES)
    total = compute_losses(w, s, phi - x, patch_shape, 1.0, LOSS, torch.Generator().manual_seed(0))["total"]
    total.backward()
    return total.detach(), {k: (torch.zeros_like(p) if p.grad is None else p.grad.detach().clone())
                            for k, p in model.named_parameters()}


def _count_checkpoints(monkeypatch):
    calls = []
    real = compat.checkpoint

    def counting(fn, *args):
        calls.append(fn)
        return real(fn, *args)

    monkeypatch.setattr(compat, "checkpoint", counting)
    return calls


VARIANTS = [  # (ckpt_encoder, ckpt_decoder)
    (True, None),
    (False, ROWS),          # one chunk
    (False, 250),           # divides the rows
    (False, 128),           # does not divide them (5 x 128 + 110)
    (False, 1000),          # larger than the rows
    (True, 128),
]

# Max |g_ckpt - g_plain| over all parameters relative to the largest plain gradient. float32:
# the decoder chunks change the matmul batch sizes (rounding) and cuDNN backward kernels are not
# bitwise deterministic; float64 shows the checkpointed gradients are exact.
# Measured on the GTX 1080 / CPU: float32 <= 4.6e-6, float64 <= 2e-14.
GRAD_TOL = {torch.float32: 5e-5, torch.float64: 1e-11}


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64], ids=["f32", "f64"])
@pytest.mark.parametrize("mlp", ["fourier", "siren"])
@pytest.mark.parametrize("ckpt_encoder,ckpt_decoder", VARIANTS)
def test_checkpointing_keeps_gradients(device, dtype, mlp, ckpt_encoder, ckpt_decoder, monkeypatch):
    images, labels = _group(dtype)
    images, labels = images.to(device), labels.to(device)
    plain = _model(mlp).to(device=device, dtype=dtype)
    ckpt = _model(mlp, ckpt_encoder=ckpt_encoder, ckpt_decoder=ckpt_decoder).to(device=device, dtype=dtype)
    for k, v in plain.state_dict().items():
        assert torch.equal(v, ckpt.state_dict()[k]), k
    x, patch_shape = _points(plain, device, dtype)
    loss_ref, ref = _loss_and_grads(plain, images, labels, x, patch_shape)
    calls = _count_checkpoints(monkeypatch)
    loss, got = _loss_and_grads(ckpt, images, labels, x, patch_shape)
    n_dec = sum(1 for fn in calls if getattr(fn, "__func__", None) is type(ckpt.deformation.decoder)._mlp)
    assert n_dec == (math.ceil(ROWS / ckpt_decoder) if ckpt_decoder else 0)
    assert (len(calls) - n_dec > 0) == ckpt_encoder       # the encoder blocks were checkpointed
    scale = max(torch.max(torch.abs(g)).item() for g in ref.values())
    assert scale > 0
    for k in ("deformation.decoder.out.weight", "encoder.stem.weight", "encoder.heads.0.conv.weight"):
        assert torch.max(torch.abs(ref[k])).item() > 1e-3 * scale, k   # gradients reach the encoder
    worst = max(torch.max(torch.abs(got[k] - ref[k])).item() for k in ref) / scale
    print("\nckpt grads %s %s %s enc=%s dec=%s: loss %.6g, max rel diff %.2e" % (
        device.type, str(dtype)[6:], mlp, ckpt_encoder, ckpt_decoder, loss_ref.item(), worst))
    assert abs(loss.item() - loss_ref.item()) <= GRAD_TOL[dtype] * abs(loss_ref.item())
    assert worst <= GRAD_TOL[dtype], worst


# ------------------------------------------------------------------ AMP (CUDA)
def _trainer(amp, device="cuda", mlp="fourier", lr=1e-3, clip=10.0, **kw):
    model = _model(mlp, **kw).to(device)
    sampler = PatchSampler(model.grid, PATCHES, PATCH_SIZE, 1.0, None, 0.0, seed=0)
    return Trainer(model, LOSS, sampler, device, lr=lr, warmup=0, steps=1000, clip=clip, amp=amp, seed=0,
                   flip_prob=0.0, n_classes=N_CLASSES)


def _params(model):
    return {k: p.detach().clone() for k, p in model.named_parameters()}


def _finite_losses(out):
    return all(math.isfinite(v) for k, v in out.items() if k not in ("grad_norm", "flips"))


@needs_cuda
def test_amp_encoder_runs_fp16_and_returns_float32():
    tr = _trainer(True)
    assert tr.amp and tr.scaler.is_enabled()
    images, _ = _group()
    seen = []
    hook = tr.model.encoder.stem.register_forward_hook(lambda m, i, o: seen.append(o.dtype))
    feats = tr.model.encode(images.cuda(), amp=True)
    hook.remove()
    assert seen == [torch.float16]
    assert all(g.dtype == torch.float32 for g in feats.grids + feats.means)
    assert not _trainer(True, device="cpu").amp          # AMP is CUDA only; the CPU trainer ignores it


@needs_cuda
def test_amp_train_steps_finite_and_update():
    tr = _trainer(True)
    images, labels = _group()
    images, labels = images.cuda(), labels.cuda()
    p0 = _params(tr.model)
    steps = 10
    outs = [tr.train_step(images, labels, s) for s in range(steps)]
    for o in outs:
        assert o["nonfinite"] == 0 and _finite_losses(o) and math.isfinite(o["grad_norm"]), o
    p1 = _params(tr.model)
    for k in ("deformation.decoder.out.weight", "deformation.decoder.hidden.0.weight", "encoder.stem.weight",
              "encoder.dec.0.conv.weight", "encoder.heads.0.conv.weight"):
        assert torch.max(torch.abs(p1[k] - p0[k])).item() > 1e-5, k
    assert all(torch.isfinite(v).all() for v in p1.values())
    assert {int(s["step"]) for s in tr.optimizer.state.values()} == {steps}
    assert tr.scaler.get_scale() == 65536.0       # no back-off, no growth before 2000 good steps
    assert outs[-1]["total"] < outs[0]["total"]


@needs_cuda
@pytest.mark.parametrize("ckpt_encoder,ckpt_decoder", [(True, None), (False, 128), (True, 128)])
def test_amp_gradients_close_to_fp32_and_checkpointing(ckpt_encoder, ckpt_decoder):
    """One AMP train step's (unscaled) gradients vs fp32, and AMP with vs without checkpointing."""
    images, labels = _group()
    images, labels = images.cuda(), labels.cuda()
    grads = {}
    for name, amp, kw in (("fp32", False, {}), ("amp", True, {}),
                          ("amp_ckpt", True, dict(ckpt_encoder=ckpt_encoder, ckpt_decoder=ckpt_decoder))):
        tr = _trainer(amp, clip=0.0, **kw)
        out = tr.train_step(images, labels, 0)
        assert out["nonfinite"] == 0
        grads[name] = torch.cat([p.grad.flatten() for p in tr.model.parameters()])
    ref, amp = grads["fp32"], grads["amp"]
    cos = torch.nn.functional.cosine_similarity(ref, amp, dim=0).item()
    ratio = (amp.norm() / ref.norm()).item()
    ckpt_rel = (torch.max(torch.abs(grads["amp_ckpt"] - amp)) / torch.max(torch.abs(amp))).item()
    print("\namp vs fp32 grads: cos %.6f, norm ratio %.5f; amp ckpt vs amp max rel %.2e" % (cos, ratio, ckpt_rel))
    assert cos >= 0.999 and abs(ratio - 1.0) <= 1e-2       # unscaled correctly, fp16 rounding only
    # The recompute runs under the same autocast. GTX 1080 measurements: two plain AMP runs differ by
    # up to 5.6e-4 (fp16 CUDA nondeterminism), AMP ckpt vs AMP up to 1.9e-3 over 18 runs, while a
    # recompute in fp32 would differ at the fp32-vs-AMP scale (4.8e-2): 5e-3 separates the two.
    assert ckpt_rel <= 5e-3


@needs_cuda
@pytest.mark.parametrize("residual", [True, False], ids=["res", "nores"])
def test_amp_train_step_svf_coarse_all_parameters(residual):
    """The AMP train step of svf_coarse (fp16 encoder incl. the velocity head, float32 integration,
    coarse smoothness, parts-aware lattice terms): non-None, finite gradients for every parameter."""
    compat.seed_all(0)
    model = build_model(ModelConfig(grid_shape=SHAPE, deformation="svf_coarse", svf_residual=residual, **MODEL),
                        ckpt_encoder=True).cuda()
    g = torch.Generator().manual_seed(1)
    with torch.no_grad():
        mods = [model.encoder.vel_head.conv] + ([model.deformation.decoder.out] if residual else [])
        for lin in mods:
            lin.weight.copy_(torch.randn(lin.weight.shape, generator=g) * 0.05)
    sampler = PatchSampler(model.grid, PATCHES, PATCH_SIZE, 1.0, None, 0.0, seed=0)
    cmask = torch.ones((1, 1) + tuple(model.deformation.coarse_grid_shape), dtype=torch.bool)
    tr = Trainer(model, LossConfig(ncc_window=5, lambda_smooth_coarse=1.0), sampler, "cuda", lr=1e-3, warmup=0,
                 steps=1000, clip=0.0, amp=True, seed=0, flip_prob=0.0, n_classes=N_CLASSES, coarse_mask=cmask)
    assert tr.amp
    images, labels = _group()
    out = tr.train_step(images.cuda(), labels.cuda(), 0)
    assert out["nonfinite"] == 0 and _finite_losses(out), out
    assert "loss_smooth_coarse" in out and "smooth_coarse_fg" in out and ("loss_fold" in out) == residual
    grads = torch.cat([p.grad.flatten() for p in model.parameters()])
    assert bool(torch.isfinite(grads).all()) and grads.abs().sum() > 0
    assert model.encoder.vel_head.conv.weight.grad.abs().sum() > 0


def _svf_trainer(residual, device, ckpt_encoder, factor=2, **kw):
    """A float64 svf_coarse Trainer with identical weights for every checkpointing option."""
    compat.seed_all(0)
    model = build_model(ModelConfig(grid_shape=SHAPE, deformation="svf_coarse", svf_residual=residual,
                                    svf_factor=factor, **MODEL), ckpt_encoder=ckpt_encoder, **kw)
    g = torch.Generator().manual_seed(1)
    with torch.no_grad():
        mods = [model.encoder.vel_head.conv] + ([model.deformation.decoder.out] if residual else [])
        for lin in mods:
            lin.weight.copy_(torch.randn(lin.weight.shape, generator=g) * 0.05)
    model = model.to(device=device, dtype=torch.float64)
    sampler = PatchSampler(model.grid, PATCHES, PATCH_SIZE, 1.0, None, 0.0, seed=0)
    cmask = torch.ones((1, 1) + tuple(model.deformation.coarse_grid_shape), dtype=torch.bool, device=device)
    loss = LossConfig(ncc_window=5, lambda_smooth_coarse=1.0)
    return Trainer(model, loss, sampler, device, lr=1e-3, warmup=0, steps=1000, clip=0.0, amp=False, seed=0,
                   flip_prob=0.0, n_classes=N_CLASSES, coarse_mask=cmask)


@pytest.mark.parametrize("residual", [True, False], ids=["res", "nores"])
def test_svf_checkpointing_keeps_train_step_gradients(device, residual, monkeypatch):
    """svf_coarse adds three checkpointed computations: the velocity head inside the encoder's
    blocks (--ckpt-encoder), the per-squaring scaling-and-squaring checkpoint in training, and the
    checkpointed coarse smoothness. A full float64 Trainer.train_step with all of them must give
    the same loss and gradients as the same step with every compat.checkpoint call replaced by a
    direct call (and the encoder built without checkpointing)."""
    images, labels = _group(torch.float64)
    plain = _svf_trainer(residual, device, ckpt_encoder=False)
    ck = _svf_trainer(residual, device, ckpt_encoder=True)
    for k, v in plain.model.state_dict().items():   # before any optimizer step
        assert torch.equal(v, ck.model.state_dict()[k]), k
    real = compat.checkpoint
    monkeypatch.setattr(compat, "checkpoint", lambda fn, *args: fn(*args))
    out_ref = plain.train_step(images, labels, 0)
    ref = {k: p.grad.detach().clone() for k, p in plain.model.named_parameters()}
    calls = []

    def counting(fn, *args):
        calls.append(getattr(fn, "__name__", repr(fn)))
        return real(fn, *args)

    monkeypatch.setattr(compat, "checkpoint", counting)
    out = ck.train_step(images, labels, 0)
    got = {k: p.grad.detach().clone() for k, p in ck.model.named_parameters()}
    assert "_square" in calls and "smoothness_grid" in calls, calls     # S&S and smoothness checkpointed
    assert len(calls) > calls.count("_square") + calls.count("smoothness_grid"), calls  # encoder blocks too
    assert out_ref["nonfinite"] == 0 and out["nonfinite"] == 0
    assert set(got) == set(ref)
    scale = max(torch.max(torch.abs(g)).item() for g in ref.values())
    assert scale > 0 and torch.max(torch.abs(ref["encoder.vel_head.conv.weight"])).item() > 1e-3 * scale
    if residual:   # the residual decoder and its feature heads are part of the compared graph
        for k in ("deformation.decoder.out.weight", "encoder.heads.0.conv.weight"):
            assert torch.max(torch.abs(ref[k])).item() > 0, k
    worst = max(torch.max(torch.abs(got[k] - ref[k])).item() for k in ref) / scale
    print("\nsvf ckpt grads %s residual=%s: total %.6g, max rel diff %.2e" % (
        device.type, residual, out_ref["total"], worst))
    for key in ("total", "loss_smooth_coarse"):
        assert abs(out[key] - out_ref[key]) <= 1e-11 * max(1.0, abs(out_ref[key])), key
    assert worst <= GRAD_TOL[torch.float64], worst


@pytest.mark.parametrize("residual", [True, False], ids=["res", "nores"])
def test_svf_factor_1_chunk_checkpointing_keeps_train_step_gradients(device, residual, monkeypatch):
    """Factor 1 (1 mm velocity head): with --ckpt-encoder and fullres_chunk 1 the head and the
    integration run per subject, each one checkpoint (the integration around the per-squaring
    checkpoints). A float64 Trainer.train_step must give the same loss and gradients of every
    parameter as the unchunked, uncheckpointed step (encoder without checkpointing, fullres_chunk
    = N, every compat.checkpoint replaced by a direct call)."""
    images, labels = _group(torch.float64)
    plain = _svf_trainer(residual, device, ckpt_encoder=False, factor=1, fullres_chunk=N)
    ck = _svf_trainer(residual, device, ckpt_encoder=True, factor=1, fullres_chunk=1)
    assert "encoder.full_stem.weight" in plain.model.state_dict()
    for k, v in plain.model.state_dict().items():   # before any optimizer step
        assert torch.equal(v, ck.model.state_dict()[k]), k
    real = compat.checkpoint
    monkeypatch.setattr(compat, "checkpoint", lambda fn, *args: fn(*args))
    out_ref = plain.train_step(images, labels, 0)
    ref = {k: p.grad.detach().clone() for k, p in plain.model.named_parameters()}
    calls = []

    def counting(fn, *args):
        calls.append(getattr(fn, "__name__", repr(fn)))
        return real(fn, *args)

    monkeypatch.setattr(compat, "checkpoint", counting)
    out = ck.train_step(images, labels, 0)
    got = {k: p.grad.detach().clone() for k, p in ck.model.named_parameters()}
    assert calls.count("_vel_fullres") == N and calls.count("_integrate_ckpt") == N, calls
    assert "_square" in calls and "smoothness_grid" in calls, calls
    assert out_ref["nonfinite"] == 0 and out["nonfinite"] == 0
    assert set(got) == set(ref)
    scale = max(torch.max(torch.abs(g)).item() for g in ref.values())
    assert scale > 0
    for k in ("encoder.vel_head.conv.weight", "encoder.full_stem.weight", "encoder.stem.weight"):
        assert torch.max(torch.abs(ref[k])).item() > 0, k
    # Relative per parameter, over the parameters with a non-negligible gradient (conv biases in
    # front of an instance norm have a gradient of zero up to rounding, ~1e-16).
    worst = max((torch.max(torch.abs(got[k] - ref[k])) / torch.max(torch.abs(ref[k]))).item()
                for k in ref if torch.max(torch.abs(ref[k])).item() > 1e-8 * scale)
    worst_global = max(torch.max(torch.abs(got[k] - ref[k])).item() for k in ref) / scale
    print("\nsvf f1 chunk ckpt grads %s residual=%s: total %.6g, max rel diff per param %.2e, global %.2e" % (
        device.type, residual, out_ref["total"], worst, worst_global))
    for key in ("total", "loss_smooth_coarse"):
        assert abs(out[key] - out_ref[key]) <= 1e-11 * max(1.0, abs(out_ref[key])), key
    assert worst <= 1e-10 and worst_global <= 1e-10, (worst, worst_global)



def _inf_grad_hook(model):
    return model.deformation.decoder.out.weight.register_hook(lambda g: torch.full_like(g, float("inf")))


@pytest.mark.parametrize("amp", [False, True], ids=["fp32", "amp"])
def test_nonfinite_gradient_step_is_skipped(device, amp):
    """An inf gradient: no update, reported as non-finite (both paths); AMP halves the scale."""
    if amp and device.type != "cuda":
        pytest.skip("AMP is CUDA only")
    tr = _trainer(amp, device=device)
    images, labels = _group()
    images, labels = images.to(device), labels.to(device)
    tr.train_step(images, labels, 0)
    scale0 = tr.scaler.get_scale() if amp else None
    p0, opt_steps = _params(tr.model), {int(s["step"]) for s in tr.optimizer.state.values()}
    hook = _inf_grad_hook(tr.model)
    out = tr.train_step(images, labels, 1)
    hook.remove()
    assert out["nonfinite"] == 1 and not math.isfinite(out["grad_norm"])
    assert math.isfinite(out["total"])
    p1 = _params(tr.model)
    assert all(torch.equal(p0[k], p1[k]) for k in p0)
    assert {int(s["step"]) for s in tr.optimizer.state.values()} == opt_steps
    assert tr.scheduler.last_epoch == 2                       # the schedule advances as in the fp32 path
    if amp:
        assert tr.scaler.get_scale() == scale0 / 2
    out = tr.train_step(images, labels, 2)
    assert out["nonfinite"] == 0
    assert any(not torch.equal(p1[k], p) for k, p in _params(tr.model).items())


@pytest.mark.parametrize("amp", [False, True], ids=["fp32", "amp"])
def test_nonfinite_loss_step_is_skipped(device, amp):
    """A NaN in the images makes the loss non-finite: no backward, no update, scale unchanged."""
    if amp and device.type != "cuda":
        pytest.skip("AMP is CUDA only")
    tr = _trainer(amp, device=device)
    images, labels = _group()
    images[0, 0, 12, 14, 12] = float("nan")
    p0 = _params(tr.model)
    out = tr.train_step(images.to(device), labels.to(device), 0)
    assert out["nonfinite"] == 1 and not math.isfinite(out["total"])
    assert all(torch.equal(p0[k], p) for k, p in _params(tr.model).items())
    assert len(tr.optimizer.state) == 0                     # optimizer.step never ran
    if amp:
        assert tr.scaler.get_scale() == 65536.0


@needs_cuda
def test_amp_overflow_backs_off_until_finite():
    """A too large loss scale overflows the fp16 encoder gradients: the scaler skips those steps
    (reported non-finite, parameters untouched), halves the scale each time, then trains."""
    tr = _trainer(True)
    tr.scaler = torch.amp.GradScaler("cuda", init_scale=2.0 ** 40)
    images, labels = _group()
    images, labels = images.cuda(), labels.cuda()
    skipped = 0
    for step in range(40):
        p0, scale = _params(tr.model), tr.scaler.get_scale()
        out = tr.train_step(images, labels, step)
        assert _finite_losses(out)
        if not out["nonfinite"]:
            break
        skipped += 1
        assert all(torch.equal(p0[k], p) for k, p in _params(tr.model).items())
        assert tr.scaler.get_scale() == scale / 2
    print("\namp overflow: %d skipped steps from 2^40, scale now 2^%d" % (skipped, math.log2(tr.scaler.get_scale())))
    assert 1 <= skipped < 40 and out["nonfinite"] == 0
    assert any(not torch.equal(p0[k], p) for k, p in _params(tr.model).items())
    assert tr.scaler.get_scale() >= 2.0 ** 10       # the default 2^16 is safe for this model


@needs_cuda
def test_amp_scaler_state_roundtrip(tmp_path):
    """The scaler state (here a backed-off scale) is saved with the trainer and restored; AMP and
    fp32 state dicts load into each other's trainers."""
    images, labels = _group()
    images, labels = images.cuda(), labels.cuda()
    a = _trainer(True)
    a.train_step(images, labels, 0)
    hook = _inf_grad_hook(a.model)
    a.train_step(images, labels, 1)
    hook.remove()
    a.train_step(images, labels, 2)
    assert a.scaler.get_scale() == 32768.0
    path = str(tmp_path / "last.pt")
    torch.save(dict(a.state_dict(), step=3), path)
    st = compat.torch_load(path)
    assert st["scaler"]["scale"] == 32768.0
    b = _trainer(True)
    b.load_state_dict(st)
    assert b.scaler.get_scale() == 32768.0 and b.scaler.state_dict() == a.scaler.state_dict()
    pa, pb = _params(a.model), _params(b.model)
    assert all(torch.equal(pa[k], pb[k]) for k in pa)
    sa, sb = a.optimizer.state_dict()["state"], b.optimizer.state_dict()["state"]
    assert sa.keys() == sb.keys() and all(torch.equal(sa[i][n], sb[i][n]) for i in sa for n in sa[i])
    # The next step agrees up to CUDA atomics (grid_sample backward, scatter_add) and cuDNN; the
    # parameters are not compared after it: Adam turns the noise-only gradients of the conv biases
    # in front of instance norms into full-size updates of random sign.
    oa, ob = a.train_step(images, labels, 3), b.train_step(images, labels, 3)
    assert oa["nonfinite"] == ob["nonfinite"] == 0
    assert ob["total"] == pytest.approx(oa["total"], rel=1e-4)
    assert ob["lr"] == oa["lr"]
    assert a.scaler.state_dict() == b.scaler.state_dict()
    # Switching --amp on or off at resume: fp32 trainers ignore the scaler state, AMP trainers
    # start from the default scale after an fp32 checkpoint (empty scaler state).
    f = _trainer(False)
    f.load_state_dict(st)
    assert not f.scaler.is_enabled()
    assert f.state_dict()["scaler"] == {}
    c = _trainer(True)
    c.load_state_dict(f.state_dict())
    assert c.scaler.get_scale() == 65536.0
    assert c.train_step(images, labels, 4)["nonfinite"] == 0
