import math

import pytest
import torch

from inrgroup.decoders import FiLMSiren, FourierFeatures, FourierMLP, build_decoder

KINDS = ["fourier", "siren"]
CF, CM = 6, 6


def _inputs(device, n=3, k=50, seed=0):
    g = torch.Generator().manual_seed(seed)
    x_n = torch.rand(k, 3, generator=g) * 2 - 1
    f = torch.randn(n, k, CF, generator=g)
    m = torch.randn(k, CM, generator=g)
    return x_n.to(device), f.to(device), m.to(device)


def _decoder(kind, device):
    torch.manual_seed(0)
    return build_decoder(kind, CF + CM, hidden=32, layers=4).to(device)


def _perturb(dec, std=0.1, seed=1):
    g = torch.Generator().manual_seed(seed)
    mods = [dec.out] + ([dec.film] if isinstance(dec, FiLMSiren) else [])
    with torch.no_grad():
        for lin in mods:
            lin.weight.copy_(torch.randn(lin.weight.shape, generator=g) * std)


def test_fourier_features_values():
    x = torch.rand(7, 3, dtype=torch.float64) * 2 - 1
    out = FourierFeatures(3)(x)
    assert out.shape == (7, 21)
    assert torch.equal(out[:, :3], x)
    for l in range(3):
        for a in range(3):
            v = math.pi * 2 ** l * x[:, a]
            assert torch.allclose(out[:, 3 + 3 * l + a], torch.sin(v), atol=1e-12)
            assert torch.allclose(out[:, 12 + 3 * l + a], torch.cos(v), atol=1e-12)


@pytest.mark.parametrize("kind", KINDS)
def test_shapes_and_zero_init(device, kind):
    dec = _decoder(kind, device)
    assert isinstance(dec, FourierMLP if kind == "fourier" else FiLMSiren)
    x_n, f, m = _inputs(device)
    u = dec(x_n, f, m)
    assert u.shape == (3, 50, 3) and u.dtype == torch.float32
    assert torch.equal(u, torch.zeros_like(u))


@pytest.mark.parametrize("kind", KINDS)
def test_gradients_reach_every_parameter_after_one_step(device, kind):
    dec = _decoder(kind, device)
    x_n, f, m = _inputs(device)
    target = torch.randn(3, 50, 3, generator=torch.Generator().manual_seed(2)).to(device)
    opt = torch.optim.SGD(dec.parameters(), lr=0.1)
    for _ in range(2):
        opt.zero_grad()
        (dec(x_n, f, m) - target).square().mean().backward()
        if _ == 0:
            opt.step()
    for name, p in dec.named_parameters():
        assert p.grad is not None and p.grad.abs().sum().item() > 0, name


@pytest.mark.parametrize("kind", KINDS)
def test_features_change_output(device, kind):
    dec = _decoder(kind, device)
    x_n, f, m = _inputs(device)
    if kind == "siren":
        # FiLM starts at identity: with only the output layer trained, features have no effect.
        with torch.no_grad():
            dec.out.weight.normal_(0, 0.1)
            assert torch.equal(dec(x_n, f, m), dec(x_n, f + 1, m + 1))
    _perturb(dec)
    with torch.no_grad():
        u = dec(x_n, f, m)
        assert torch.max(torch.abs(u - dec(x_n, f + 1, m))).item() > 1e-4
        assert torch.max(torch.abs(u - dec(x_n, f, m + 1))).item() > 1e-4
        assert torch.max(torch.abs(u - dec(x_n * 0.5, f, m))).item() > 1e-4


@pytest.mark.parametrize("kind", KINDS)
def test_ckpt_chunk_matches(device, kind):
    dec = _decoder(kind, device).train()
    _perturb(dec)
    x_n, f, m = _inputs(device)
    outs, grads = [], []
    for c in (None, 7):
        dec.ckpt_chunk = c
        dec.zero_grad()
        u = dec(x_n, f, m)
        u.square().sum().backward()
        outs.append(u.detach())
        grads.append([p.grad.clone() for p in dec.parameters()])
    # Different batch sizes round differently in the matmuls (omega0 = 30 amplifies it in the
    # SIREN), so compare relative to the largest value.
    assert _rel(outs[1], outs[0]) <= 1e-5
    for a, b in zip(*grads):
        assert _rel(b, a) <= 1e-4


def _rel(a, b):
    return torch.max(torch.abs(a - b)).item() / max(torch.max(torch.abs(b)).item(), 1e-12)


def test_build_decoder_errors():
    with pytest.raises(ValueError):
        build_decoder("relu", 8)
    with pytest.raises(ValueError):
        FiLMSiren(8, layers=1)
    dec = FourierMLP(8, hidden=16, layers=2)
    with pytest.raises(ValueError):
        dec(torch.zeros(5, 3), torch.zeros(2, 5, 3), torch.zeros(5, 4))
