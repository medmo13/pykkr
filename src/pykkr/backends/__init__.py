"""Selectable CPU (NumPy/SciPy) and GPU (PyTorch CUDA) compute backends."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable

import numpy as np

try:
    import torch

    _HAS_TORCH = True
except ImportError:
    torch = None  # type: ignore[assignment]
    _HAS_TORCH = False


@dataclass(frozen=True)
class Backend:
    """Base compute backend descriptor defining the plugin contract."""

    name: str
    device: str

    def to_device(self, array: Any) -> Any:
        """Move an array onto this backend's compute device."""
        raise NotImplementedError

    def to_numpy(self, array: Any) -> np.ndarray:
        """Convert a backend array back to a host NumPy ndarray."""
        return np.asarray(array)

    def dense_solve(
        self,
        A: np.ndarray,
        B: np.ndarray,
        dtype: str = "complex128",
    ) -> np.ndarray:
        """Solve A X = B exactly. Returns host NumPy ndarray matching B's shape."""
        raise NotImplementedError

    def gmres(
        self,
        matvec: Callable[[Any], Any],
        B: np.ndarray,
        tol: float = 1e-8,
        restart: int = 50,
        maxiter: int = 200,
        dtype: str = "complex128",
        return_info: bool = False,
    ) -> np.ndarray | tuple[np.ndarray, dict[str, Any]]:
        """Restarted Arnoldi GMRES supporting 1D [n] or 2D [n, nrhs] RHS."""
        raise NotImplementedError

    def rtr_matvec(
        self,
        x: np.ndarray,
        geo: dict[str, Any],
        pairs: tuple[np.ndarray, np.ndarray],
        n_atoms: int,
        tl: np.ndarray,
        tables: dict[str, Any],
        dtype: str = "complex128",
    ) -> np.ndarray:
        """Evaluate (I - T G) x using the exact Axial R-T-R factorization."""
        raise NotImplementedError

    def far_field_project(
        self,
        X_atoms: np.ndarray,
        Yk: np.ndarray,
        phases: np.ndarray,
        att: np.ndarray,
        t0_lf: np.ndarray,
        dtype: str = "complex128",
    ) -> np.ndarray:
        """Project atom wavefields onto detector directions: D[nd, nch]."""
        raise NotImplementedError


# Import concrete plugins after Backend is defined to avoid circular imports.
from .cpu import NumPyBackend, normalize_complex_dtype, rtr_matvec_cpu  # noqa: E402
from .gpu import TorchGPUBackend, TorchRTROperator, rtr_matvec_gpu  # noqa: E402


def available_backends() -> list[str]:
    """Return available backend names on the current machine."""
    modes = ["cpu"]
    if _HAS_TORCH and torch.cuda.is_available():
        modes.append("gpu")
    return modes


def get_backend(mode: str | Backend = "auto") -> Backend:
    """Select a compute backend ('cpu', 'gpu', 'auto', or an existing Backend)."""
    if isinstance(mode, Backend):
        return mode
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
    vram_gb = None
    if cuda_ok:
        props = torch.cuda.get_device_properties(0)
        vram_gb = round(props.total_memory / (1024**3), 2)
    return {
        "available": available_backends(),
        "default": "gpu" if cuda_ok else "cpu",
        "numpy": np.__version__,
        "torch": torch.__version__ if _HAS_TORCH else None,
        "cuda_available": cuda_ok,
        "gpu_name": gpu_name,
        "vram_gb": vram_gb,
    }


__all__ = [
    "Backend",
    "NumPyBackend",
    "TorchGPUBackend",
    "TorchRTROperator",
    "available_backends",
    "backend_info",
    "get_backend",
    "normalize_complex_dtype",
    "rtr_matvec_cpu",
    "rtr_matvec_gpu",
]
