"""
device_utils.py - single source of compute-device policy for the MSDA-UPGMA bundle.

ADDITIVE / portable-reuse layer. NEW entry points import this to run on either
infrastructure; the frozen as-ran scripts (CRESCO8 Intel-XPU/IPEX/SLURM and the
RTX-3090 CUDA scripts) are NOT refactored to use this module; with the release
edits described in README.md, they are the provenance record.

Device-selection ladder (mirrors the idiom already in extract_dinov2_giant_v1.1.py):

    explicit `prefer` -> torch.accelerator (torch>=2.6, guarded) -> xpu -> cuda -> mps -> cpu

Covers Intel GPU (xpu), NVIDIA (cuda), and Apple Silicon (mps / Metal). Intel GPUs are native
in PyTorch from 2.5 (device string "xpu"); intel_extension_for_
pytorch (IPEX) is an OPTIONAL perf add-on (repo archived) and is only
applied on an XPU device when installed - never a hard dependency.
"""
from __future__ import annotations

# IPEX is optional: native torch.xpu works without it on torch>=2.5.
try:
    import intel_extension_for_pytorch as _ipex  # noqa: F401
    _HAS_IPEX = True
except Exception:
    _ipex = None
    _HAS_IPEX = False


def has_ipex() -> bool:
    """True if intel_extension_for_pytorch is importable (optional perf add-on)."""
    return _HAS_IPEX


def _dev_type(device) -> str:
    return device.type if hasattr(device, "type") else str(device).split(":", 1)[0]


def _xpu_available(torch) -> bool:
    return getattr(torch, "xpu", None) is not None and torch.xpu.is_available()


def _mps_available(torch) -> bool:
    mps = getattr(torch.backends, "mps", None)
    return mps is not None and mps.is_available()


def get_device(prefer=None):
    """Return a ``torch.device``, auto-detecting the accelerator.

    Parameters
    ----------
    prefer : str or None
        Force a device string ('cpu'/'cuda'/'xpu'/'cuda:1'/...). If None, detect.

    Order: ``prefer`` -> ``torch.accelerator`` (guarded) -> xpu -> cuda -> mps -> cpu.
    Covers Intel GPU (xpu), NVIDIA (cuda), and Apple Silicon (mps, Metal). Never raises on a
    CPU-only host (guards the torch.accelerator.is_available bug, pytorch#144567).
    """
    import torch
    if prefer is not None:
        return torch.device(prefer)
    acc = getattr(torch, "accelerator", None)
    if acc is not None:                       # modern unified API (torch ~2.6+): xpu/cuda/mps/...
        try:
            if acc.is_available():
                return torch.device(acc.current_accelerator().type)
        except Exception:
            pass                              # fall through to the explicit ladder
    if _xpu_available(torch):
        return torch.device("xpu:0")
    if torch.cuda.is_available():
        return torch.device("cuda:0")
    if _mps_available(torch):
        return torch.device("mps")            # Apple Silicon (Metal)
    return torch.device("cpu")


def autocast_dtype(device):
    """Portable AMP dtype: bfloat16 on CUDA/XPU (avoids the Arc-A FP64/GradScaler trap),
    float16 on Apple MPS (safest - MPS bf16 support is limited), float32 on CPU."""
    import torch
    t = _dev_type(device)
    if t in ("cuda", "xpu"):
        return torch.bfloat16
    if t == "mps":
        return torch.float16
    return torch.float32


def synchronize(device) -> None:
    """Device-agnostic synchronize (no-op on CPU)."""
    import torch
    t = _dev_type(device)
    if t == "cuda":
        torch.cuda.synchronize(device)
    elif t == "xpu" and getattr(torch, "xpu", None) is not None:
        torch.xpu.synchronize(device)
    elif t == "mps" and getattr(torch, "mps", None) is not None:
        torch.mps.synchronize()


def empty_cache(device) -> None:
    """Device-agnostic cache clear (no-op on CPU)."""
    import torch
    t = _dev_type(device)
    if t == "cuda":
        torch.cuda.empty_cache()
    elif t == "xpu" and getattr(torch, "xpu", None) is not None:
        torch.xpu.empty_cache()
    elif t == "mps" and getattr(torch, "mps", None) is not None:
        torch.mps.empty_cache()


def maybe_ipex_optimize(model, device, **kwargs):
    """Apply ``ipex.optimize`` on an XPU device when IPEX is installed; otherwise
    return the model unchanged. IPEX is an optional perf add-on, never required."""
    if _dev_type(device) == "xpu" and _HAS_IPEX:
        return _ipex.optimize(model, **kwargs)
    return model


def device_report(device=None) -> dict:
    """Small dict for run logs / provenance."""
    import torch
    dev = device if device is not None else get_device()
    t = _dev_type(dev)
    name = None
    try:
        if t == "cuda":
            name = torch.cuda.get_device_name(dev)
        elif t == "xpu" and getattr(torch, "xpu", None) is not None:
            name = torch.xpu.get_device_name(dev)
        elif t == "mps":
            name = "Apple Silicon GPU (Metal/MPS)"
    except Exception:
        pass
    return {"device": str(dev), "type": t, "name": name,
            "torch": torch.__version__, "has_ipex": _HAS_IPEX}