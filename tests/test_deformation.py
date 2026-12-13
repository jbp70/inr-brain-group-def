import json

import pytest
import torch

from inrgroup.coords import Grid
from inrgroup.decoders import FiLMSiren
from inrgroup.deformation import DEFORMATION_MODELS, CenteredDisplacement, DeformationModel
from inrgroup.model import GroupRegNet, ModelConfig, build_model

ODD = (21, 26, 19)
KINDS = ["fourier", "siren"]


def _cfg(decoder="fourier", **kw):
    base = dict(grid_shape=ODD, enc_widths=(8, 12, 16, 16), feature_scales=(2, 4, 8), feature_dim=8,
                decoder=decoder, hidden=32, layers=4)
    base.update(kw)
    return ModelConfig(**base)


def _model(decoder, device):
    torch.manual_seed(0)
    return build_model(_cfg(decoder)).to(device)


def _perturb(model, std=0.1, seed=1):
    """The output layer (and FiLM) are zero-initialized; give them random weights so u != 0."""
    dec = model.deformation.decoder
    g = torch.Generator().manual_seed(seed)
    mods = [dec.out] + ([dec.film] if isinstance(dec, FiLMSiren) else [])
    with torch.no_grad():
        for lin in mods:
            lin.weight.copy_(torch.randn(lin.weight.shape, generator=g) * std)


def _images(n, device, seed=0):
    g = torch.Generator().manual_seed(seed)
    return torch.rand((n, 1) + ODD, generator=g).to(device)


def _points(k, device, seed=3):
    """Random template points over the grid box extended by 10 % (border reads included)."""
    g = torch.Generator().manual_seed(seed)
    half = torch.tensor(Grid(ODD).half_extent_mm())
    return ((torch.rand(k, 3, generator=g) * 2 - 1) * 1.1 * half).to(device)


@pytest.mark.parametrize("kind", KINDS)
@pytest.mark.parametrize("n", [2, 5])
def test_exact_centering(device, kind, n):
    model = _model(kind, device).eval()
    _perturb(model)
    images, x = _images(n, device), _points(2000, device)
    with torch.no_grad():
        feats = model.encode(images)
        u = model.deformation.decode(feats, x)
        d = model.deformation.displacements(feats, x)
    umax = u.abs().max().item()
    assert umax > 1e-3
    assert d.sum(0).abs().max().item() <= 1e-6 * umax + 1e-7
    model = model.double()
    with torch.no_grad():
        feats = model.encode(images.double())
        d64 = model.deformation.displacements(feats, x.double())
    assert d64.dtype == torch.float64
    assert d64.sum(0).abs().max().item() <= 1e-12


@pytest.mark.parametrize("kind", KINDS)
def test_zero_init_identity_and_gradients(device, kind):
    model = _model(kind, device).train()
    images, x = _images(3, device), _points(500, device)
    phi, feats = model(images, x)
    assert phi.shape == (3, 500, 3)
    assert torch.equal(phi, x.unsqueeze(0).expand(3, -1, -1))
    _perturb(model)
    phi, _ = model(images, x)
    (phi - x).square().sum().backward()
    for name, p in model.named_parameters():
        assert p.grad is not None, name
    enc = sum(p.grad.abs().sum().item() for p in model.encoder.parameters())
    dec = sum(p.grad.abs().sum().item() for p in model.deformation.parameters())
    assert enc > 0 and dec > 0


@pytest.mark.parametrize("kind", KINDS)
def test_subject_chunked_maps_and_displacements(device, kind):
    model = _model(kind, device).eval()
    _perturb(model)
    images, x = _images(5, device), _points(800, device)
    with torch.no_grad():
        feats = model.encode(images)
        ref = model.maps(feats, x)
        chunked = model.maps(feats, x, subject_chunk=2)
        d = model.deformation.displacements(feats, x)
        streamed = model.maps(model.encode(images, chunk=2, store_device="cpu"), x, subject_chunk=2)
        u = model.deformation.decode(feats, x)
    # Chunks change the matmul batch sizes and so the float32 rounding (amplified by the SIREN's
    # omega0 = 30), and x + d - x rounds at the scale of |x|: bounds relative to max(|u|, |x|).
    scale = max(u.abs().max().item(), x.abs().max().item())
    assert d.abs().max().item() > 1e-4
    assert torch.max(torch.abs(chunked - ref)).item() <= 1e-5 * scale
    assert torch.max(torch.abs((ref - x) - d)).item() <= 1e-6 * scale
    # Streamed features differ from the whole-group ones by <= 1e-5 (test_encoder); the SIREN
    # amplifies feature differences, so this end-to-end check is a looser sanity bound.
    assert torch.max(torch.abs(streamed - ref)).item() <= 1e-4 * scale


def test_registry_and_interface():
    assert DEFORMATION_MODELS == {"centered_disp": CenteredDisplacement}
    assert CenteredDisplacement.name == "centered_disp" and CenteredDisplacement.exact_center
    assert issubclass(CenteredDisplacement, DeformationModel)
    model = build_model(_cfg())
    assert isinstance(model, GroupRegNet) and isinstance(model.deformation, CenteredDisplacement)
    with pytest.raises(ValueError):
        model.encode(torch.zeros(2, 1, 20, 26, 19))


def test_model_config_round_trip_and_validation():
    cfg = _cfg("siren", spacing=1.0)
    d = json.loads(json.dumps(cfg.to_dict()))
    back = ModelConfig.from_dict(d)
    assert back == cfg and isinstance(back.grid_shape, tuple) and isinstance(back.enc_widths, tuple)
    assert ModelConfig.from_dict(ModelConfig().to_dict()) == ModelConfig()
    with pytest.raises(ValueError):
        ModelConfig.from_dict(dict(d, extra=1))
    for bad in (dict(group_blocks="enc"), dict(norm="batch"), dict(decoder="relu"),
                dict(feature_scales=(3,)), dict(feature_scales=(32,)), dict(deformation="svf_points"),
                dict(enc_widths=(8, 8, 8, 8, 8)), dict(decoder="siren", layers=1)):
        with pytest.raises(ValueError):
            _cfg(**bad).validate()
