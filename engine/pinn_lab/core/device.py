"""Device and precision selection utilities (CUDA -> Intel XPU -> MPS -> CPU)."""

from __future__ import annotations

import torch


def select_device(requested: str = "auto") -> torch.device:
    """Select the best available compute device.

    Priority when `requested == "auto"`:
      1. NVIDIA CUDA (`cuda`)
      2. Intel Arc / Lunar Lake (`xpu`, native in PyTorch 2.5+)
      3. Apple Silicon (`mps`)
      4. CPU (`cpu`)
    """
    req = requested.lower().strip()
    if req != "auto":
        if req == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("CUDA requested but not available.")
        if req == "xpu" and not (hasattr(torch, "xpu") and torch.xpu.is_available()):
            raise RuntimeError(
                "Intel XPU requested but not available. Install PyTorch XPU wheel from "
                "https://download.pytorch.org/whl/xpu."
            )
        return torch.device(req)

    if torch.cuda.is_available():
        return torch.device("cuda")
    if hasattr(torch, "xpu") and torch.xpu.is_available():
        return torch.device("xpu")
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def device_description(device: torch.device) -> str:
    """Return a human-readable hardware string for experiment metadata."""
    if device.type == "cuda":
        return f"cuda:{torch.cuda.get_device_name(device)}"
    if device.type == "xpu" and hasattr(torch, "xpu"):
        try:
            return f"xpu:{torch.xpu.get_device_name(device)}"
        except Exception:
            return "xpu"
    return str(device)


def resolve_dtype(dtype_name: str, device: torch.device) -> torch.dtype:
    """Resolve torch dtype, gracefully falling back to float32 on MPS."""
    mapping = {
        "float32": torch.float32,
        "fp32": torch.float32,
        "float64": torch.float64,
        "fp64": torch.float64,
    }
    dtype = mapping.get(dtype_name.lower(), torch.float32)
    if dtype == torch.float64 and device.type == "mps":
        return torch.float32
    return dtype
