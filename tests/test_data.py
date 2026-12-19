"""Tests for curated experimental datasets, MANIFEST.json integrity, and pykkr.data loaders."""

from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np
import pytest

from pykkr import data as pykkr_data


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def test_manifest_integrity_and_size_budget() -> None:
    manifest = pykkr_data.load_manifest()
    assert manifest["schema"] == "pykkr-experiments-manifest/1.0"
    assert manifest["total_bytes"] < 15 * 1024 * 1024

    ids = pykkr_data.list_datasets()
    expected_ids = {
        "ag001_liang2018",
        "au2sn_hochhaus2025",
        "co_adachi2012",
        "community_benchmarks",
        "mos2_bana2018",
        "phd_hoeft2003_osterwalder1995",
        "sbag111_cruguel1997",
    }
    assert set(ids) == expected_ids

    total = 0
    for ds_id in ids:
        entry = manifest["datasets"][ds_id]
        path = pykkr_data.dataset_path(ds_id)
        assert path.is_file(), f"Missing file for {ds_id}: {path}"
        assert path.stat().st_size == entry["size_bytes"]
        assert _sha256(path) == entry["sha256"]
        assert entry["status"] == "present"
        assert entry["source_paths"], f"Missing source_paths for {ds_id}"
        total += entry["size_bytes"]

        if path.suffix == ".npz":
            with np.load(path, allow_pickle=False) as archive:
                assert set(archive.files) == set(entry["arrays"].keys())
                for k, meta in entry["arrays"].items():
                    arr = archive[k]
                    assert list(arr.shape) == meta["shape"]
                    assert str(arr.dtype) == meta["dtype"]
                    if np.issubdtype(arr.dtype, np.number):
                        assert np.isfinite(arr).sum() + meta["n_nan"] == arr.size
                        assert not np.isinf(arr).any()

    assert total == manifest["total_bytes"]
    assert "exp_cu807" in manifest["skipped_or_absent"]


def test_load_co_adachi2012() -> None:
    full = pykkr_data.load_co_adachi2012()
    assert full["theta_grid_deg"].shape == (181,)
    assert np.all(np.isfinite(full["theta_grid_deg"]))
    assert np.allclose(full["energies_ev"], [50, 60, 75, 90, 120, 150])

    for k, arr in full.items():
        assert np.all(np.isfinite(arr)), f"Non-finite values in co_adachi2012:{k}"

    sub = pykkr_data.load_co_adachi2012(energy_ev=50, geometry="par")
    assert sub["phi_exp_deg"].shape == (36,)
    assert sub["i_exp"].shape == (36,)
    assert sub["sigma_exp"].shape == (36,)
    assert sub["afp_gs"].shape == (181,)

    perp = pykkr_data.load_co_adachi2012(energy_ev=150, geometry="perp")
    assert perp["i_exp"].shape == (36,)

    with pytest.raises(ValueError):
        pykkr_data.load_co_adachi2012(energy_ev=999, geometry="par")


def test_load_sbag111() -> None:
    full = pykkr_data.load_sbag111()
    assert full["phi_exp_deg"].shape == (81,)
    assert full["i80_exp"].shape == (81,)
    assert full["i90_exp"].shape == (81,)
    assert float(full["theta_deg"]) == pytest.approx(40.0)
    for k, arr in full.items():
        assert np.all(np.isfinite(arr)), f"Non-finite values in sbag111:{k}"

    h80 = pykkr_data.load_sbag111(hv_ev=80)
    assert h80["i_exp"].shape == (81,)
    assert h80["gpu"].shape == (81,)
    assert h80["se_n1"].shape == (81,)
    assert float(h80["hv_ev"]) == pytest.approx(80.0)
    assert float(h80["i_exp"].min()) >= 0.0
    assert float(h80["i_exp"].max()) <= 1.0 + 1e-12

    with pytest.raises(ValueError):
        pykkr_data.load_sbag111(hv_ev=100)


def test_load_phd_benchmark() -> None:
    full = pykkr_data.load_phd_benchmark()
    for k, arr in full.items():
        assert np.all(np.isfinite(arr)), f"Non-finite values in phd:{k}"

    co = pykkr_data.load_phd_benchmark("co_ni100")
    assert co["energy_ev"].shape == (23,)
    assert co["chi_exp"].shape == (23,)
    assert co["energy_21_ev"].shape == (21,)
    assert co["chi_fpms_21"].shape == (21,)
    assert float(co["energy_ev"][0]) == pytest.approx(70.0)
    assert float(co["energy_ev"][-1]) == pytest.approx(158.0)

    hbn = pykkr_data.load_phd_benchmark("hbn_ni111")
    assert hbn["energy_ev"].shape == (31,)
    assert hbn["chi_exp"].shape == (31,)
    assert hbn["chi_afp_scf"].shape == (31,)
    assert hbn["chi_fpms"].shape == (31,)
    assert hbn["chi_mt"].shape == (31,)
    assert float(hbn["energy_ev"][0]) == pytest.approx(26.0)
    assert float(hbn["energy_ev"][-1]) == pytest.approx(119.0)

    with pytest.raises(ValueError):
        pykkr_data.load_phd_benchmark("unknown")


def test_load_mos2_bana2018() -> None:
    d = pykkr_data.load_mos2_bana2018()
    assert d["theta_deg"].shape == (38999,)
    assert d["phi_deg"].shape == (38999,)
    assert d["chi_exp"].shape == (38999,)
    assert d["pred_afp"].shape == (38999,)
    assert d["pred_fpms"].shape == (38999,)
    assert d["pred_mt"].shape == (38999,)

    for k, arr in d.items():
        if k == "chi_exp_binned":
            mask = d["chi_exp_binned_valid"]
            assert mask.shape == (36, 180)
            assert int(mask.sum()) == 2667
            assert np.all(np.isfinite(arr[mask]))
        else:
            assert np.all(np.isfinite(arr)), f"Non-finite values in mos2:{k}"

    assert d["chi_afp_grid"].shape == (24, 181)
    assert float(d["theta_max_deg"]) == pytest.approx(79.3)


def test_load_ag001_liang2018() -> None:
    d = pykkr_data.load_ag001_liang2018()
    assert d["theta_deg"].shape == (2050,)
    assert d["phi_deg"].shape == (2050,)
    assert d["i_exp"].shape == (2050,)
    assert d["chi_exp"].shape == (2050,)
    assert d["chi2d_exp_fine_aa"].shape == (73, 361)
    assert d["chi2d_R10p5_fine_aa"].shape == (73, 361)
    for k, arr in d.items():
        assert np.all(np.isfinite(arr)), f"Non-finite values in ag001:{k}"


def test_load_au2sn_hochhaus2025() -> None:
    d = pykkr_data.load_au2sn_hochhaus2025()
    assert d["theta_deg"].shape == (71,)
    assert d["phi_deg"].shape == (360,)
    assert d["chi_exp"].shape == (71, 360)
    assert d["chi_edac"].shape == (71, 360)
    assert d["chi_gpu_R13p0"].shape == (71, 360)
    assert float(d["kinetic_energy_ev"]) == pytest.approx(211.7)
    for k, arr in d.items():
        assert np.all(np.isfinite(arr)), f"Non-finite values in au2sn:{k}"


def test_load_community_benchmarks() -> None:
    cb = pykkr_data.load_community_benchmarks()
    assert cb["schema"] == "pykkr-community-benchmarks/1.0"
    assert set(cb["ped_bench_v1"]["codes"]) == {"korringa", "MsSpec", "EDAC", "MSCD"}
    assert "full_potential_suite1" in cb
    assert "full_potential_suite2" in cb
    assert "conv_eye_experimental" in cb

    t6 = cb["ped_bench_v1"]["tracks"]["T6_solver_tournament_cu113_300eV"]
    assert t6["gpu_pair_rtr_s"] == pytest.approx(0.117)
    assert t6["n_dim"] == 13673

    suite2 = cb["full_potential_suite2"]["scorecard_markdown_table"]
    assert "hoeft_2003_co_ni100" in suite2
    assert "osterwalder_1995_hbn_ni111" in suite2


def test_dataset_path_unknown_raises() -> None:
    with pytest.raises(KeyError):
        pykkr_data.dataset_path("does_not_exist")


def test_data_dir_is_bundled_inside_package() -> None:
    assert pykkr_data.DATA_DIR.is_dir()
    assert pykkr_data.DATA_DIR.parts[-3:] == ("pykkr", "_data", "experiments")
    assert (pykkr_data.DATA_DIR / "MANIFEST.json").is_file()
