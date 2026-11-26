"""Verify displacement orientations and point slicing against real local NetCDFs."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

EXPLORER_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(EXPLORER_ROOT / "backend"))

from app.services.netcdf_reader import (  # noqa: E402
    detect_orientation,
    days_to_iso,
    inspect_product,
    read_point_series,
)

DATA = Path("/media/ashutoshtiwari/disk1/Ashutosh/Projects/InSAR_foundation_model/Data")

TIME_POINT = DATA / "Snow_NetCDF" / "ASC_P50_F187.nc"
POINT_TIME = DATA / "Galapagos" / "netcdf" / "nc_shards" / "Galapagos_T128_shard_0001.nc"
COMET = DATA / "COMET_AHB_netcdf" / "nc_shards" / "001A_04784_201818_shard_0001.nc"


@pytest.mark.skipif(not TIME_POINT.is_file(), reason="Snow sample NetCDF missing")
def test_wabinsar_time_point_orientation():
    meta = inspect_product(TIME_POINT)
    assert meta["orientation"] == "time_point"
    assert meta["n_epochs"] == 33
    assert meta["n_points"] == 213185
    assert meta["first_acquisition"] == "2024-09-10"
    series = read_point_series(TIME_POINT, 0, corpus_id="Snow")
    assert series["native_unit"] == "cm"
    assert series["n_epochs"] == 33
    assert abs(series["longitude"] + 138.2519) < 1e-3
    assert any(p["displacement"] is not None for p in series["series"])


@pytest.mark.skipif(not POINT_TIME.is_file(), reason="Galapagos sample NetCDF missing")
def test_mintpy_point_time_orientation():
    meta = inspect_product(POINT_TIME)
    assert meta["orientation"] == "point_time"
    assert meta["native_unit_attr"] == "mm"
    series = read_point_series(POINT_TIME, 0, corpus_id="Galapagos")
    assert series["native_unit"] == "mm"
    assert series["n_epochs"] == 98
    assert series["longitude"] < -90


@pytest.mark.skipif(not COMET.is_file(), reason="COMET sample NetCDF missing")
def test_comet_source_unit_not_inferred():
    series = read_point_series(COMET, 0, corpus_id="COMET_AHB")
    assert series["native_unit"] == "source_unit"
    assert "not inferred from magnitude" in series["unit_evidence"].lower() or "source_unit" in series["unit_evidence"]


def test_detect_orientation_helpers():
    assert detect_orientation((10, 100), 10, 100).name == "time_point"
    assert detect_orientation((100, 10), 10, 100).name == "point_time"
    with pytest.raises(ValueError):
        detect_orientation((3, 4), 10, 100)


def test_days_to_iso():
    assert days_to_iso(0) == "1970-01-01"
    assert days_to_iso(16938) == "2016-05-17"


@pytest.mark.skipif(not TIME_POINT.is_file(), reason="Snow sample NetCDF missing")
def test_reference_mode_and_display_conversion():
    raw = read_point_series(TIME_POINT, 10, corpus_id="Snow", reference_mode="raw")
    ref = read_point_series(TIME_POINT, 10, corpus_id="Snow", reference_mode="first_finite")
    mm = read_point_series(TIME_POINT, 10, corpus_id="Snow", display_unit="mm")
    finite_raw = [p["displacement"] for p in raw["series"] if p["displacement"] is not None]
    finite_ref = [p["displacement"] for p in ref["series"] if p["displacement"] is not None]
    assert finite_ref
    assert abs(finite_ref[0]) < 1e-6
    assert mm["display_unit"] == "mm"
    assert mm["display_scale_from_native"] == 10.0
    assert np.isclose(finite_raw[0] * 10.0, [p["displacement"] for p in mm["series"] if p["displacement"] is not None][0])
