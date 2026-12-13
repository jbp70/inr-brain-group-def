import numpy as np
import pytest
import torch

if torch.cuda.is_available():
    # Keep each test process under ~6 GB on the 8 GB local GPUs.
    torch.cuda.set_per_process_memory_fraction(0.7, 0)
    # Full float32 convs on Ampere+ GPUs (cluster A6000 / A100): cuDNN defaults to TF32 there, which
    # breaks the float32 equality tolerances (e.g. streamed vs whole-group encoder, 1e-5).
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False


def pytest_configure(config):
    config.addinivalue_line("markers", "slow: long-running tests (overfit); still part of the default run")


@pytest.fixture(params=["cpu", "cuda"])
def device(request):
    if request.param == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA not available")
    return torch.device(request.param)


@pytest.fixture
def rng():
    return np.random.default_rng(0)
