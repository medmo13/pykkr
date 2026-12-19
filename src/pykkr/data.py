"""Loaders for curated real experimental PED/XPD/LEPD/PhD datasets.

All files live inside the package under ``pykkr/_data/experiments/`` and are
catalogued with full bibliographic provenance, source paths, SHA-256
checksums, array shapes, dtypes, and physical units in ``MANIFEST.json``.
"""

from __future__ import annotations

from importlib.resources import as_file, files
import json
from pathlib import Path
from typing import Any

import numpy as np

_DATA_RES = files("pykkr").joinpath("_data", "experiments")
DATA_DIR: Path = Path(str(_DATA_RES))


def _resolve_dir(data_dir: str | Path | None = None) -> Path:
    return Path(data_dir) if data_dir is not None else DATA_DIR


def _load_npz_dict(filename: str, data_dir: str | Path | None = None) -> dict[str, np.ndarray]:
    if data_dir is not None:
        path = Path(data_dir) / filename
        if not path.is_file():
            raise FileNotFoundError(f"Curated dataset file not found: {path}")
        with np.load(path, allow_pickle=False) as archive:
            return {key: np.array(archive[key], copy=True) for key in archive.files}
    res = _DATA_RES.joinpath(filename)
    if not res.is_file():
        raise FileNotFoundError(f"Curated dataset file not found: {DATA_DIR / filename}")
    with as_file(res) as path:
        with np.load(path, allow_pickle=False) as archive:
            return {key: np.array(archive[key], copy=True) for key in archive.files}


def _load_json(filename: str, data_dir: str | Path | None = None) -> dict[str, Any]:
    if data_dir is not None:
        path = Path(data_dir) / filename
        if not path.is_file():
            raise FileNotFoundError(f"Data file not found: {path}")
        return json.loads(path.read_text(encoding="utf-8"))
    res = _DATA_RES.joinpath(filename)
    if not res.is_file():
        raise FileNotFoundError(f"Data file not found: {DATA_DIR / filename}")
    return json.loads(res.read_text(encoding="utf-8"))


def load_manifest(data_dir: str | Path | None = None) -> dict[str, Any]:
    """Load bundled ``MANIFEST.json`` with full dataset provenance."""
    return _load_json("MANIFEST.json", data_dir)


def list_datasets(data_dir: str | Path | None = None) -> list[str]:
    """Return sorted dataset IDs registered in ``MANIFEST.json``."""
    manifest = load_manifest(data_dir)
    return sorted(manifest.get("datasets", {}).keys())


def dataset_path(dataset_id: str, data_dir: str | Path | None = None) -> Path:
    """Return the filesystem path for a dataset ID listed in ``MANIFEST.json``."""
    manifest = load_manifest(data_dir)
    datasets = manifest.get("datasets", {})
    if dataset_id not in datasets:
        available = ", ".join(sorted(datasets))
        raise KeyError(f"Unknown dataset ID {dataset_id!r}. Available: {available}")
    return _resolve_dir(data_dir) / datasets[dataset_id]["file"]


def load_co_adachi2012(
    energy_ev: float | None = None,
    geometry: str = "par",
    data_dir: str | Path | None = None,
) -> dict[str, np.ndarray]:
    """Load CO gas C 1s high-energy MFPADs from Adachi et al. (2012).

    Reference: Adachi et al., *J. Phys. B: At. Mol. Opt. Phys.* **45**(19), 194007 (2012),
    DOI: ``10.1088/0953-4075/45/19/194007``.
    Covers linear polarization parallel (50, 60, 75, 90, 120, 150 eV; Fig. 2),
    perpendicular (150 eV; Fig. 3b), and 135 deg tilted (150 eV; Fig. 3c).

    When ``energy_ev`` is ``None``, returns all arrays in ``co_adachi2012.npz``.
    Otherwise returns a focused dictionary for the requested ``(energy_ev, geometry)``
    with keys ``theta_grid_deg``, ``phi_exp_deg``, ``i_exp``, ``sigma_exp``,
    ``afp_gs``, ``afp_ch``, ``afp_mat``, ``fpms``, and ``mt``.
    """
    data = _load_npz_dict("co_adachi2012.npz", data_dir)
    if energy_ev is None:
        return data

    e_int = int(round(energy_ev))
    pfx = f"E{e_int}_{geometry}"
    required = f"{pfx}_i_exp"
    if required not in data:
        raise ValueError(
            f"Unsupported (energy_ev={energy_ev!r}, geometry={geometry!r}). "
            "Valid: energies {50,60,75,90,120,150} with geometry='par', "
            "or energy_ev=150 with geometry in {'perp', 'tilt135'}."
        )
    out = {"theta_grid_deg": data["theta_grid_deg"]}
    for suffix in ("phi_exp_deg", "i_exp", "sigma_exp", "afp_gs", "afp_ch", "afp_mat", "fpms", "mt"):
        out[suffix] = data[f"{pfx}_{suffix}"]
    return out


def load_sbag111(
    hv_ev: int | None = None,
    data_dir: str | Path | None = None,
) -> dict[str, np.ndarray]:
    """Load Sb/Ag(111) Sb 4d LEPD azimuthal scans from Cruguel et al. (1997).

    Reference: Cruguel et al., *Phys. Rev. B* **55**(24), R16061-R16064 (1997),
    DOI: ``10.1103/PhysRevB.55.R16061``. Polar angle ``theta = 40 deg``,
    photon energies ``hv = 80`` and ``90 eV``, azimuth ``phi in [-120, 120] deg``.

    If ``hv_ev`` is 80 or 90, returns a simplified dictionary for that photon energy
    (``phi_exp_deg``, ``i_exp``, ``theta_deg``, ``hv_ev``, ``gpu``, ``lu``, and ``se_n1..n8``).
    """
    data = _load_npz_dict("sbag111_cruguel1997.npz", data_dir)
    if hv_ev is None:
        return data
    if hv_ev not in (80, 90):
        raise ValueError(f"hv_ev must be 80, 90, or None; got {hv_ev!r}.")
    pfx = f"hv{hv_ev}_cfg1_"
    out: dict[str, np.ndarray] = {
        "phi_exp_deg": data["phi_exp_deg"],
        "i_exp": data[f"i{hv_ev}_exp"],
        "theta_deg": data["theta_deg"],
        "hv_ev": np.array(float(hv_ev), dtype=np.float64),
        "gpu": data[f"{pfx}gpu"],
        "lu": data[f"{pfx}lu"],
        "cfgstar_gpu": data[f"hv{hv_ev}_cfgstar_gpu"],
    }
    for n in (1, 2, 3, 4, 6, 8):
        out[f"se_n{n}"] = data[f"{pfx}se_n{n}"]
    return out


def load_phd_benchmark(
    system: str | None = None,
    data_dir: str | Path | None = None,
) -> dict[str, np.ndarray]:
    """Load normal-emission energy-scan PhD benchmarks.

    Includes:
    - ``"co_ni100"``: c(2x2)-CO/Ni(100) C 1s atop, 70-158 eV (23 energies),
      Hoeft et al., *Surf. Sci.* **540**(2-3), 441-456 (2003),
      DOI: ``10.1016/S0039-6028(03)00885-9``.
    - ``"hbn_ni111"``: h-BN/Ni(111) N 1s, 26-119 eV (31 energies),
      Auwärter et al., *Surf. Sci.* **429**(1-3), 229-236 (1999)
      (DOI: ``10.1016/S0039-6028(99)00381-7``) and Muntwiler et al.,
      *J. Synchrotron Radiat.* **24**(1), 354-366 (2017)
      (DOI: ``10.1107/S1600577516018646``); paired in the source cache with
      Osterwalder et al., *Surf. Sci.* **331-333**, 1002-1014 (1995)
      (DOI: ``10.1016/0039-6028(95)00076-3``), the general angle-scanned PED
      method paper.

    If ``system`` is ``None``, returns all arrays from
    ``phd_hoeft2003_osterwalder1995.npz``. Otherwise returns only the selected
    system's arrays with the prefix stripped.
    """
    data = _load_npz_dict("phd_hoeft2003_osterwalder1995.npz", data_dir)
    if system is None:
        return data
    norm = system.lower().strip()
    if norm not in ("co_ni100", "hbn_ni111"):
        raise ValueError(f"system must be 'co_ni100', 'hbn_ni111', or None; got {system!r}.")
    prefix = f"{norm}_"
    return {k[len(prefix) :]: v for k, v in data.items() if k.startswith(prefix)}


def load_mos2_bana2018(data_dir: str | Path | None = None) -> dict[str, np.ndarray]:
    """Load 2H-MoS2/Au(111) Mo 3d5/2 130 eV stereographic XPD (Bana et al. 2018).

    Reference: Bana et al., *2D Mater.* **5**(3), 035012 (2018),
    DOI: ``10.1088/2053-1583/aabb74``.
    Provides 38,999 raw experimental pixels (``theta_deg``, ``phi_deg``,
    ``r_disc``, ``chi_exp``), matched reference predictions (``pred_afp``,
    ``pred_fpms``, ``pred_mt``), regular simulation grids, and a binned
    experimental map (``chi_exp_binned`` with boolean mask ``chi_exp_binned_valid``).
    """
    return _load_npz_dict("mos2_bana2018.npz", data_dir)


def load_ag001_liang2018(data_dir: str | Path | None = None) -> dict[str, np.ndarray]:
    """Load Ag(001) Ag 3d5/2 1118.7 eV stereographic XPD (Liang et al. 2018).

    Reference: Liang, Lubin, Mathieu, & Barrett, *J. Appl. Cryst.* **51**(3),
    935-942 (2018), DOI: ``10.1107/S1600576718004314``.
    Contains 2,050 Shirley-background-subtracted spectra across
    ``theta in [0, 70] deg`` and ``phi in [30, 127] deg``, plus radius-sweep
    reference simulations and fine anti-aliased 2D maps.
    """
    return _load_npz_dict("ag001_liang2018.npz", data_dir)


def load_au2sn_hochhaus2025(data_dir: str | Path | None = None) -> dict[str, np.ndarray]:
    """Load Au2Sn/Au(111) Sn 4d 211.7 eV XPD map (Hochhaus et al. 2025).

    Reference: Hochhaus et al., *Sci. Rep.* **15**, 7953 (2025),
    DOI: ``10.1038/s41598-025-91733-2``; Dataset DOI:
    ``10.17877/TUDODATA-2026-3D1ERC`` (CC-BY-4.0).
    Full 360 deg azimuthal scan on a ``(71, 360)`` grid (``theta in [2, 72] deg``)
    with EDAC, GPU GMRES, Dense LU, and series-expansion comparison maps.
    """
    return _load_npz_dict("au2sn_hochhaus2025.npz", data_dir)


def load_community_benchmarks(data_dir: str | Path | None = None) -> dict[str, Any]:
    """Load curated community code benchmark metrics (JSON).

    Aggregates verified metrics for ``korringa``, ``MsSpec``, ``EDAC``, ``MSCD``,
    ``AFPMST``, ``FPMS``, and ``MT`` from PED-Bench v1.0, Suite 1/2 full-potential
    experimental validations, and Conv_EYE experimental benchmarks.
    """
    return _load_json("community_benchmarks.json", data_dir)


__all__ = [
    "DATA_DIR",
    "dataset_path",
    "list_datasets",
    "load_ag001_liang2018",
    "load_au2sn_hochhaus2025",
    "load_co_adachi2012",
    "load_community_benchmarks",
    "load_manifest",
    "load_mos2_bana2018",
    "load_phd_benchmark",
    "load_sbag111",
]
