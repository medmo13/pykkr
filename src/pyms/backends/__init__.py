"""Selectable CPU (NumPy/SciPy) and GPU (PyTorch CUDA) compute backends."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

try:
    import torch

    _HAS_TORCH = True
except ImportError:
    torch = None  # type: ignore[assignment]
    _HAS_TORCH = False


@dataclass(frozen=True)
class Backend:
    """Base compute backend descriptor."""

    name: str
    device: str

    def to_device(self, array: Any) -> Any:
        """Move an array onto this backend's compute device."""
        raise NotImplementedError

    def to_numpy(self, array: Any) -> np.ndarray:
        """Convert a backend array back to a host NumPy ndarray."""
        return np.asarray(array)


@dataclass(frozen=True)
class NumPyBackend(Backend):
    """Reference CPU backend powered by NumPy and SciPy."""

    name: str = "cpu"
    device: str = "cpu"

    def to_device(self, array: Any) -> np.ndarray:
        return np.asarray(array)

    def to_numpy(self, array: Any) -> np.ndarray:
        return np.asarray(array)


@dataclass(frozen=True)
class TorchGPUBackend(Backend):
    """GPU compute backend powered by PyTorch CUDA."""

    name: str = "gpu"
    device: str = "cuda"

    def __post_init__(self) -> None:
        if not _HAS_TORCH or not torch.cuda.is_available():
            raise RuntimeError("GPU backend requested, but PyTorch with CUDA is not available.")

    def to_device(self, array: Any) -> Any:
        return torch.as_tensor(array, device=self.device)

    def to_numpy(self, array: Any) -> np.ndarray:
        if _HAS_TORCH and isinstance(array, torch.Tensor):
            return array.detach().cpu().numpy()
        return np.asarray(array)


def available_backends() -> list[str]:
    """Return available backend names on the current machine."""
    modes = ["cpu"]
    if _HAS_TORCH and torch.cuda.is_available():
        modes.append("gpu")
    return modes


def get_backend(mode: str = "auto") -> Backend:
    """Select a compute backend ('cpu', 'gpu', or 'auto')."""
    if mode == "cpu":
        return NumPyBackend()
    if mode == "gpu":
        return TorchGPUBackend()
    if mode == "auto":
        if _HAS_TORCH and torch.cuda.is_available():
            return TorchGPUBackend()
        return NumPyBackend()
    raise ValueError(f"Unknown backend mode {mode!r}. Expected 'cpu', 'gpu', or 'auto'.")


def backend_info() -> dict[str, Any]:
    """Return human-readable hardware and library capability information."""
    cuda_ok = bool(_HAS_TORCH and torch.cuda.is_available())
    gpu_name = torch.cuda.get_device_name(0) if cuda_ok else None
    return {
        "available": available_backends(),
        "default": "gpu" if cuda_ok else "cpu",
        "numpy": np.__version__,
        "torch": torch.__version__ if _HAS_TORCH else None,
        "cuda_available": cuda_ok,
        "gpu_name": gpu_name,
    }
