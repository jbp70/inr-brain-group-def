"""Thin torch wrappers (autocast, GradScaler, checkpointing, loading), seeding and GPU memory stats.

Kept in one place so the rest of the code does not depend on torch-version details
(local torch 2.8.0+cu126, cluster container torch 2.8.0a0).
"""
import random

import numpy as np
import torch
import torch.utils.checkpoint


def autocast(enabled, device_type="cuda"):
    """Autocast context (fp16 on CUDA when ``enabled``; a no-op context otherwise)."""
    return torch.autocast(device_type=device_type, enabled=bool(enabled))


def grad_scaler(enabled):
    """torch.amp.GradScaler('cuda'); disabled scalers pass the loss and steps through."""
    return torch.amp.GradScaler("cuda", enabled=bool(enabled))


def checkpoint(fn, *args):
    """Activation checkpointing of ``fn(*args)`` (non-reentrant: recompute in the backward)."""
    return torch.utils.checkpoint.checkpoint(fn, *args, use_reentrant=False)


def torch_load(path, map_location="cpu"):
    """torch.load of our own checkpoints (they hold config dicts, so weights_only=False)."""
    return torch.load(path, map_location=map_location, weights_only=False)


def seed_all(seed):
    """Seed Python, numpy and torch (all devices)."""
    seed = int(seed)
    random.seed(seed)
    np.random.seed(seed % (2 ** 32))
    torch.manual_seed(seed)


def gpu_memory_stats(device):
    """dict(peak_allocated_mib, peak_reserved_mib) since the last peak reset; None on CPU."""
    device = torch.device(device)
    if device.type != "cuda":
        return None
    mib = 1024.0 ** 2
    return {"peak_allocated_mib": torch.cuda.max_memory_allocated(device) / mib,
            "peak_reserved_mib": torch.cuda.max_memory_reserved(device) / mib}


def is_oom(exc):
    """True if ``exc`` is a (CUDA) out-of-memory error."""
    if isinstance(exc, torch.cuda.OutOfMemoryError):
        return True
    return "out of memory" in str(exc).lower()
