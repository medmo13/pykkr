"""Tests for v0.5 linear solvers and v0.8 CPU/GPU backend plugins."""

from __future__ import annotations

import time
import numpy as np
import pytest

from pykkr.backends import (
    Backend,
    NumPyBackend,
    TorchGPUBackend,
    TorchRTROperator,
    available_backends,
    backend_info,
    get_backend,
    rtr_matvec_cpu,
    rtr_matvec_gpu,
)
from pykkr.solver import (
    SolveInfo,
    estimate_spectral_radius,
    relative_residual,
    solve_dense_lu,
    solve_gmres,
    solve_series,
)

try:
    import torch

    HAS_CUDA = bool(torch.cuda.is_available())
except ImportError:
    torch = None
    HAS_CUDA = False


def _make_scattering_problem(
    n: int,
    target_rho: float,
    nrhs: int = 6,
    seed: int = 42,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Build synthetic complex multiple-scattering system A = I - TG with exact rho(TG)."""
    rng = np.random.default_rng(seed)
    M = rng.standard_normal((n, n)) + 1j * rng.standard_normal((n, n))
    M[np.arange(n), np.arange(n)] = 0.0  # zero diagonal like G_{ii} = 0
    eigvals = np.linalg.eigvals(M)
    rho_raw = float(np.max(np.abs(eigvals)))
    TG = M * (target_rho / rho_raw)
    A = np.eye(n, dtype=np.complex128) - TG
    B = rng.standard_normal((n, nrhs)) + 1j * rng.standard_normal((n, nrhs))
    return TG, A, B


def _rel_err(x: np.ndarray, ref: np.ndarray) -> float:
    return float(np.linalg.norm(x - ref) / np.linalg.norm(ref))


def _max_rel_err(x: np.ndarray, ref: np.ndarray) -> float:
    return float(np.max(np.abs(x - ref)) / np.linalg.norm(ref))


def _synthetic_rtr_inputs(n_atoms: int = 6, lmax: int = 3, nrhs: int = 4, seed: int = 7):
    """Build valid unitary-structured RTR tables/geometry matching the frozen contract."""
    rng = np.random.default_rng(seed)
    nL = (lmax + 1) ** 2
    ls_list, ms_list = [], []
    for l in range(lmax + 1):
        for m in range(-l, l + 1):
            ls_list.append(l)
            ms_list.append(m)
    ls = np.array(ls_list, dtype=np.int64)
    ms = np.array(ms_list, dtype=np.int64)

    def _random_block_unitary():
        W = np.zeros((lmax + 1, 2 * lmax + 1, 2 * lmax + 1), dtype=np.complex128)
        for l in range(lmax + 1):
            dim = 2 * l + 1
            raw = rng.standard_normal((dim, dim)) + 1j * rng.standard_normal((dim, dim))
            q, _ = np.linalg.qr(raw)
            W[l, lmax - l : lmax + l + 1, lmax - l : lmax + l + 1] = q
        return W

    W0 = _random_block_unitary()
    WQ = _random_block_unitary()
    tables = {
        "lmax": lmax,
        "W0": W0,
        "W0h": np.conj(W0).transpose(0, 2, 1),
        "WQ": WQ,
        "WQh": np.conj(WQ).transpose(0, 2, 1),
        "ls": ls,
        "ms": ms,
    }
    i_idx, j_idx = np.where(~np.eye(n_atoms, dtype=bool))
    pairs = (i_idx.astype(np.int64), j_idx.astype(np.int64))
    p = i_idx.shape[0]
    mvec = np.arange(-lmax, lmax + 1)
    alpha = rng.uniform(-np.pi, np.pi, size=p)
    beta = rng.uniform(0.0, np.pi, size=p)
    geo = {
        "A": 0.05 * (rng.standard_normal((p, lmax + 1, lmax + 1, lmax + 1))
                     + 1j * rng.standard_normal((p, lmax + 1, lmax + 1, lmax + 1))),
        "ea": np.exp(-1j * mvec[None, :] * alpha[:, None]),
        "eb": np.exp(-1j * mvec[None, :] * beta[:, None]),
    }
    deltas = rng.uniform(-0.8, 0.8, size=(n_atoms, lmax + 1))
    tl = np.sin(deltas) * np.exp(1j * deltas)
    x = rng.standard_normal((n_atoms * nL, nrhs)) + 1j * rng.standard_normal((n_atoms * nL, nrhs))
    return x, geo, pairs, n_atoms, tl, tables


# ---------------------------------------------------------------------------
# 1. Backend plugin contract & v0.1.0 compatibility
# ---------------------------------------------------------------------------


def test_backend_exports_and_info():
    avail = available_backends()
    assert "cpu" in avail
    cpu = get_backend("cpu")
    assert isinstance(cpu, Backend) and isinstance(cpu, NumPyBackend)
    assert get_backend(cpu) is cpu

    info = backend_info()
    assert "available" in info and "default" in info and "cuda_available" in info
    assert info["cuda_available"] == HAS_CUDA

    if HAS_CUDA:
        assert "gpu" in avail
        gpu = get_backend("gpu")
        assert isinstance(gpu, TorchGPUBackend)
        assert get_backend("auto").name == "gpu"
    else:
        assert get_backend("auto").name == "cpu"

    with pytest.raises(ValueError):
        get_backend("tpu")
    with pytest.raises(ValueError):
        cpu.dense_solve(np.eye(2), np.ones(2), dtype="float64")


# ---------------------------------------------------------------------------
# 2. Spectral radius & Neumann / Born series vs Dense LU & GMRES
# ---------------------------------------------------------------------------


def test_spectral_radius_estimate():
    for target in (0.35, 0.95, 1.45):
        TG, _, _ = _make_scattering_problem(24, target_rho=target, seed=11)
        rho_exact = float(np.max(np.abs(np.linalg.eigvals(TG))))
        rho_est = estimate_spectral_radius(lambda v: TG @ v, n=24, n_iter=200, seed=0)
        assert abs(rho_est - rho_exact) / rho_exact < 0.05


def test_weak_scattering_series_matches_lu():
    TG, A, B = _make_scattering_problem(32, target_rho=0.45, nrhs=6, seed=1)
    X_lu = solve_dense_lu(A, B, backend="cpu", dtype="complex128")

    # Born / single scattering check
    X_born, born_info = solve_series(lambda v: TG @ v, B, max_order=1, return_orders=True)
    assert np.allclose(X_born, B + TG @ B)
    assert len(born_info["orders"]) == 2
    assert len(born_info["norms"]) == 2
    assert len(born_info["partial_sums"]) == 2

    # High-order series converges to exact LU within < 1e-8
    X_ser, ser_info = solve_series(lambda v: TG @ v, B, max_order=40, return_orders=True)
    err = _rel_err(X_ser, X_lu)
    assert err < 1e-8
    assert ser_info["norms"][-1] < ser_info["norms"][0] * 1e-8


def test_strong_scattering_series_diverges_gmres_converges():
    TG, A, B = _make_scattering_problem(48, target_rho=1.35, nrhs=6, seed=3)
    rho_est = estimate_spectral_radius(lambda v: TG @ v, n=48, n_iter=50, seed=0)
    assert rho_est >= 1.0

    # Series diverges
    _, ser_info = solve_series(lambda v: TG @ v, B, max_order=25, return_orders=True)
    assert ser_info["norms"][-1] > ser_info["norms"][0] * 10.0

    # Exact LU reference
    X_lu = solve_dense_lu(A, B, backend="cpu", dtype="complex128")

    # CPU GMRES converges even when rho(TG) >= 1 and Neumann series diverges
    X_gmres_cpu, info_cpu = solve_gmres(
        lambda v: A @ v,
        B,
        tol=1e-10,
        restart=48,
        maxiter=10,
        backend="cpu",
        dtype="complex128",
        return_info=True,
    )
    assert info_cpu["converged"] is True
    assert info_cpu["backend"] == "cpu"
    assert info_cpu["dtype"] == "complex128"
    assert info_cpu["residuals"].shape == (6,)
    assert np.all(info_cpu["residuals"] <= 1e-10)
    assert len(info_cpu["history"]) > 1
    assert _rel_err(X_gmres_cpu, X_lu) < 1e-8

    # Check relative_residual utility and 1D RHS path
    res_check = relative_residual(lambda v: A @ v, X_gmres_cpu, B)
    assert np.all(res_check <= 1e-10)

    x1d, info1d = solve_gmres(
        lambda v: A @ v, B[:, 0], tol=1e-10, backend="cpu", return_info=True
    )
    assert x1d.shape == (48,)
    assert info1d["converged"] and _rel_err(x1d, X_lu[:, 0]) < 1e-8


def test_gmres_edge_cases_and_solve_info():
    A = np.diag(np.array([2.0 + 1j, 3.0 - 0.5j, 1.5 + 0.2j], dtype=np.complex128))
    b_zero = np.zeros(3, dtype=np.complex128)
    x_zero, info = solve_gmres(lambda v: A @ v, b_zero, backend="cpu", return_info=True)
    assert np.all(x_zero == 0.0)
    assert info["converged"] and info["iterations"] == 0

    b_diag = np.array([1.0, 2.0j, -3.0], dtype=np.complex128)
    x_diag, info_d = solve_gmres(lambda v: A @ v, b_diag, tol=1e-12, backend="cpu", return_info=True)
    assert info_d["converged"] and _rel_err(x_diag, np.linalg.solve(A, b_diag)) < 1e-12

    si = SolveInfo(
        method="gmres",
        backend="cpu",
        dtype="complex128",
        converged=True,
        iterations=info_d["iterations"],
        residuals=info_d["residuals"],
        history=info_d["history"],
    )
    assert si.converged


# ---------------------------------------------------------------------------
# 3. CPU vs GPU parity (dense_solve, gmres, far_field_project, rtr_matvec)
# ---------------------------------------------------------------------------


@pytest.mark.skipif(not HAS_CUDA, reason="CUDA GPU not available")
def test_gpu_cpu_parity_dense_and_gmres():
    _, A, B = _make_scattering_problem(64, target_rho=1.25, nrhs=6, seed=9)
    cpu = NumPyBackend()
    gpu = TorchGPUBackend()

    # dense_solve f64 & f32
    X_cpu_64 = cpu.dense_solve(A, B, dtype="complex128")
    X_gpu_64 = gpu.dense_solve(A, B, dtype="complex128")
    X_gpu_32 = gpu.dense_solve(A, B, dtype="complex64")
    err_lu_64 = _max_rel_err(X_gpu_64, X_cpu_64)
    err_lu_32 = _max_rel_err(X_gpu_32, X_cpu_64)
    assert err_lu_64 < 1e-10
    assert err_lu_32 < 1e-4

    # solve_dense_lu wrapper
    assert _max_rel_err(solve_dense_lu(A, B, backend="gpu", dtype="complex128"), X_cpu_64) < 1e-10

    # GMRES with device-native CUDA matvec (zero host copies)
    A_t64 = torch.as_tensor(A, device="cuda", dtype=torch.complex128)
    A_t32 = torch.as_tensor(A, device="cuda", dtype=torch.complex64)
    X_gm_cpu_64, info_cpu = solve_gmres(
        lambda v: A @ v, B, tol=1e-11, restart=32, maxiter=30, backend="cpu",
        dtype="complex128", return_info=True
    )
    X_gm_gpu_64, info_gpu64 = solve_gmres(
        lambda v: A_t64 @ v, B, tol=1e-11, restart=32, maxiter=30, backend="gpu",
        dtype="complex128", return_info=True
    )
    X_gm_gpu_32, info_gpu32 = solve_gmres(
        lambda v: A_t32 @ v, B, tol=1e-5, restart=32, maxiter=30, backend="gpu",
        dtype="complex64", return_info=True
    )
    assert info_cpu["converged"] and info_gpu64["converged"] and info_gpu32["converged"]
    assert _max_rel_err(X_gm_gpu_64, X_gm_cpu_64) < 1e-10
    assert _max_rel_err(X_gm_gpu_32, X_gm_cpu_64) < 1e-4
    assert _rel_err(X_gm_gpu_64, X_cpu_64) < 1e-8

    # GMRES with host-bridged NumPy matvec on backend="gpu"
    X_gm_bridge = solve_gmres(
        lambda v: A @ v, B[:, :2], tol=1e-10, restart=32, maxiter=30, backend="gpu",
        dtype="complex128"
    )
    assert _max_rel_err(X_gm_bridge, X_cpu_64[:, :2]) < 1e-10

    print(
        f"\n[Parity dense_solve] f64={err_lu_64:.2e}, f32={err_lu_32:.2e} | "
        f"[Parity gmres] f64={_max_rel_err(X_gm_gpu_64, X_gm_cpu_64):.2e}, "
        f"f32={_max_rel_err(X_gm_gpu_32, X_gm_cpu_64):.2e}"
    )


@pytest.mark.skipif(not HAS_CUDA, reason="CUDA GPU not available")
def test_gpu_cpu_parity_far_field_project():
    rng = np.random.default_rng(17)
    n_atoms, nL, nd, nch = 25, 16, 400, 6
    X_atoms = rng.standard_normal((n_atoms, nL, nch)) + 1j * rng.standard_normal((n_atoms, nL, nch))
    Yk = rng.standard_normal((nd, nL)) + 1j * rng.standard_normal((nd, nL))
    phases = np.exp(1j * rng.uniform(-np.pi, np.pi, size=(nd, n_atoms)))
    att = np.exp(-rng.uniform(0.0, 2.0, size=(nd, n_atoms)))
    t0_lf = rng.standard_normal(nch) + 1j * rng.standard_normal(nch)

    # Independent direct reference via einsum
    D_ref = np.einsum("dj,dj,dL,jLc,c->dc", att, phases, Yk, X_atoms, t0_lf)

    cpu = NumPyBackend()
    gpu = TorchGPUBackend()
    D_cpu = cpu.far_field_project(X_atoms, Yk, phases, att, t0_lf, dtype="complex128")
    D_gpu_64 = gpu.far_field_project(X_atoms, Yk, phases, att, t0_lf, dtype="complex128")
    D_gpu_32 = gpu.far_field_project(X_atoms, Yk, phases, att, t0_lf, dtype="complex64")

    assert _max_rel_err(D_cpu, D_ref) < 1e-13
    assert _max_rel_err(D_gpu_64, D_cpu) < 1e-10
    assert _max_rel_err(D_gpu_32, D_cpu) < 1e-4


@pytest.mark.skipif(not HAS_CUDA, reason="CUDA GPU not available")
def test_gpu_cpu_parity_rtr_matvec_synthetic():
    x, geo, pairs, n_atoms, tl, tables = _synthetic_rtr_inputs(n_atoms=6, lmax=3, nrhs=4)

    y_cpu_2d = rtr_matvec_cpu(x, geo, pairs, n_atoms, tl, tables, dtype="complex128")
    y_gpu_64 = rtr_matvec_gpu(x, geo, pairs, n_atoms, tl, tables, dtype="complex128")
    y_gpu_32 = rtr_matvec_gpu(x, geo, pairs, n_atoms, tl, tables, dtype="complex64")

    err_64 = _max_rel_err(y_gpu_64, y_cpu_2d)
    err_32 = _max_rel_err(y_gpu_32, y_cpu_2d)
    assert err_64 < 1e-10
    assert err_32 < 1e-4

    # 1D input shape preservation
    y_cpu_1d = rtr_matvec_cpu(x[:, 0], geo, pairs, n_atoms, tl, tables, dtype="complex128")
    y_gpu_1d = rtr_matvec_gpu(x[:, 0], geo, pairs, n_atoms, tl, tables, dtype="complex128")
    assert y_gpu_1d.shape == y_cpu_1d.shape
    assert _max_rel_err(y_gpu_1d, y_cpu_1d) < 1e-10

    # Stateful TorchRTROperator inside solve_gmres (zero host copies)
    op_gpu = TorchRTROperator(geo, pairs, n_atoms, tl, tables, dtype="complex128")
    x_sol, info = solve_gmres(
        op_gpu, y_cpu_2d[:, :2], tol=1e-10, restart=40, maxiter=10, backend="gpu", return_info=True
    )
    assert info["converged"]
    assert _max_rel_err(x_sol, x[:, :2]) < 1e-8
    print(f"\n[Parity rtr_matvec synthetic] f64={err_64:.2e}, f32={err_32:.2e}")


@pytest.mark.skipif(not HAS_CUDA, reason="CUDA GPU not available")
def test_gpu_cpu_parity_real_rtr_operator():
    """If pykkr.operator.rtr is present, check TorchRTROperator against exact RTROperator."""
    try:
        from pykkr.operator.dense import build_A
        from pykkr.operator.rtr import RTROperator
    except ImportError:
        pytest.skip("pykkr.operator not yet available")

    rng = np.random.default_rng(21)
    pos = np.array([
        [0.0, 0.0, 0.0],
        [0.0, 0.0, 3.6],   # vertical +z bond (tests pole-safety!)
        [0.0, 0.0, -3.6],  # vertical -z bond
        [2.5, 2.5, 0.0],
        [2.5, -2.5, 3.6],
    ], dtype=np.float64)
    lmax = 3
    n_atoms = pos.shape[0]
    nL = (lmax + 1) ** 2
    deltas = rng.uniform(-0.7, 0.7, size=(n_atoms, lmax + 1))
    tl = np.sin(deltas) * np.exp(1j * deltas)
    k = 2.8 + 0.08j

    op_cpu = RTROperator(pos, tl, k, lmax, damping="complex")
    op_gpu64 = TorchRTROperator.from_rtr_operator(op_cpu, dtype="complex128")
    op_gpu32 = TorchRTROperator.from_rtr_operator(op_cpu, dtype="complex64")

    x = rng.standard_normal((n_atoms * nL, 4)) + 1j * rng.standard_normal((n_atoms * nL, 4))
    y_dense = build_A(pos, tl, k, lmax, damping="complex") @ x
    y_cpu = op_cpu.matvec(x)
    y_gpu64 = op_gpu64(x)
    y_gpu32 = op_gpu32(x)

    assert _max_rel_err(y_cpu, y_dense) < 1e-10
    assert _max_rel_err(y_gpu64, y_cpu) < 1e-10
    assert _max_rel_err(y_gpu32, y_cpu) < 1e-4

    print(
        f"\n[Parity real RTROperator] vs dense={_max_rel_err(y_cpu, y_dense):.2e}, "
        f"gpu64={_max_rel_err(y_gpu64, y_cpu):.2e}, gpu32={_max_rel_err(y_gpu32, y_cpu):.2e}"
    )


# ---------------------------------------------------------------------------
# 4. Real RTX A500 vs CPU timing comparison
# ---------------------------------------------------------------------------


@pytest.mark.skipif(not HAS_CUDA, reason="CUDA GPU not available")
def test_benchmark_cpu_vs_rtx_a500():
    n, nrhs = 512, 6
    _, A, B = _make_scattering_problem(n, target_rho=0.85, nrhs=nrhs, seed=99)
    cpu = NumPyBackend()
    gpu = TorchGPUBackend()

    # Warmup GPU
    _ = gpu.dense_solve(A, B, dtype="complex128")
    _ = gpu.dense_solve(A, B, dtype="complex64")
    torch.cuda.synchronize()

    t0 = time.perf_counter()
    X_cpu_64 = cpu.dense_solve(A, B, dtype="complex128")
    t_cpu_lu64 = (time.perf_counter() - t0) * 1e3

    torch.cuda.synchronize()
    t0 = time.perf_counter()
    X_gpu_64 = gpu.dense_solve(A, B, dtype="complex128")
    torch.cuda.synchronize()
    t_gpu_lu64 = (time.perf_counter() - t0) * 1e3

    torch.cuda.synchronize()
    t0 = time.perf_counter()
    X_gpu_32 = gpu.dense_solve(A, B, dtype="complex64")
    torch.cuda.synchronize()
    t_gpu_lu32 = (time.perf_counter() - t0) * 1e3

    assert _max_rel_err(X_gpu_64, X_cpu_64) < 1e-10
    assert _max_rel_err(X_gpu_32, X_cpu_64) < 1e-4

    # Far-field projection timing
    rng = np.random.default_rng(123)
    n_atoms, nL, nd, nch = 150, 64, 2000, 6
    X_at = rng.standard_normal((n_atoms, nL, nch)) + 1j * rng.standard_normal((n_atoms, nL, nch))
    Yk = rng.standard_normal((nd, nL)) + 1j * rng.standard_normal((nd, nL))
    ph = np.exp(1j * rng.uniform(-np.pi, np.pi, size=(nd, n_atoms)))
    at = np.exp(-rng.uniform(0.0, 2.0, size=(nd, n_atoms)))
    t0_lf = rng.standard_normal(nch) + 1j * rng.standard_normal(nch)

    _ = gpu.far_field_project(X_at, Yk, ph, at, t0_lf, dtype="complex128")
    torch.cuda.synchronize()

    t0 = time.perf_counter()
    D_cpu = cpu.far_field_project(X_at, Yk, ph, at, t0_lf, dtype="complex128")
    t_cpu_ff = (time.perf_counter() - t0) * 1e3

    torch.cuda.synchronize()
    t0 = time.perf_counter()
    D_gpu64 = gpu.far_field_project(X_at, Yk, ph, at, t0_lf, dtype="complex128")
    torch.cuda.synchronize()
    t_gpu_ff64 = (time.perf_counter() - t0) * 1e3

    torch.cuda.synchronize()
    t0 = time.perf_counter()
    D_gpu32 = gpu.far_field_project(X_at, Yk, ph, at, t0_lf, dtype="complex64")
    torch.cuda.synchronize()
    t_gpu_ff32 = (time.perf_counter() - t0) * 1e3

    assert _max_rel_err(D_gpu64, D_cpu) < 1e-10
    assert _max_rel_err(D_gpu32, D_cpu) < 1e-4

    # Large matrix-free GMRES timing (device-resident A_t vs CPU A)
    A_t64 = torch.as_tensor(A, device="cuda", dtype=torch.complex128)
    A_t32 = torch.as_tensor(A, device="cuda", dtype=torch.complex64)
    _ = gpu.gmres(lambda v: A_t64 @ v, B, tol=1e-8, restart=30, maxiter=10, dtype="complex128")
    torch.cuda.synchronize()

    t0 = time.perf_counter()
    Xg_cpu, ig_cpu = solve_gmres(
        lambda v: A @ v, B, tol=1e-8, restart=30, maxiter=10, backend="cpu",
        dtype="complex128", return_info=True
    )
    t_cpu_gm = (time.perf_counter() - t0) * 1e3

    torch.cuda.synchronize()
    t0 = time.perf_counter()
    Xg_gpu64, ig_gpu64 = solve_gmres(
        lambda v: A_t64 @ v, B, tol=1e-8, restart=30, maxiter=10, backend="gpu",
        dtype="complex128", return_info=True
    )
    torch.cuda.synchronize()
    t_gpu_gm64 = (time.perf_counter() - t0) * 1e3

    torch.cuda.synchronize()
    t0 = time.perf_counter()
    Xg_gpu32, ig_gpu32 = solve_gmres(
        lambda v: A_t32 @ v, B, tol=1e-5, restart=30, maxiter=10, backend="gpu",
        dtype="complex64", return_info=True
    )
    torch.cuda.synchronize()
    t_gpu_gm32 = (time.perf_counter() - t0) * 1e3

    assert ig_cpu["converged"] and ig_gpu64["converged"] and ig_gpu32["converged"]
    assert _max_rel_err(Xg_gpu64, Xg_cpu) < 1e-10
    assert _max_rel_err(Xg_gpu32, Xg_cpu) < 1e-4

    print(
        f"\n=== Timing Comparison (CPU vs {torch.cuda.get_device_name(0)}) ===\n"
        f"dense_solve (n={n}, nrhs={nrhs}): "
        f"CPU f64={t_cpu_lu64:.1f} ms | GPU f64={t_gpu_lu64:.1f} ms ({t_cpu_lu64/t_gpu_lu64:.2f}x) | "
        f"GPU f32={t_gpu_lu32:.1f} ms ({t_cpu_lu64/t_gpu_lu32:.2f}x)\n"
        f"gmres       (n={n}, nrhs={nrhs}, it={ig_cpu['iterations']}): "
        f"CPU f64={t_cpu_gm:.1f} ms | GPU f64={t_gpu_gm64:.1f} ms ({t_cpu_gm/t_gpu_gm64:.2f}x) | "
        f"GPU f32={t_gpu_gm32:.1f} ms ({t_cpu_gm/t_gpu_gm32:.2f}x)\n"
        f"far_field   (N={n_atoms}, nL={nL}, nd={nd}, nch={nch}): "
        f"CPU f64={t_cpu_ff:.1f} ms | GPU f64={t_gpu_ff64:.1f} ms ({t_cpu_ff/t_gpu_ff64:.2f}x) | "
        f"GPU f32={t_gpu_ff32:.1f} ms ({t_cpu_ff/t_gpu_ff32:.2f}x)\n"
    )
