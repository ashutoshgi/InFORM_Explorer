"""Read-only NetCDF/HDF5 helpers for orientation detection and point histories."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date, timedelta
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import h5py
import numpy as np

from .corpora import corpus_lookup


EPOCH = date(1970, 1, 1)


@dataclass
class DisplacementOrientation:
    name: str  # "time_point" or "point_time"
    n_points: int
    n_epochs: int


def _decode_attr(value: Any) -> Any:
    if isinstance(value, bytes):
        return value.decode("utf-8", errors="replace")
    if isinstance(value, np.ndarray):
        if value.dtype.kind in {"S", "O"}:
            return [_decode_attr(v) for v in value.tolist()]
        if value.size == 1:
            return value.item()
    if isinstance(value, np.generic):
        return value.item()
    return value


def read_attrs(obj) -> Dict[str, Any]:
    return {k: _decode_attr(v) for k, v in obj.attrs.items()}


def days_to_iso(days: int) -> str:
    return (EPOCH + timedelta(days=int(days))).isoformat()


def detect_orientation(disp_shape: Tuple[int, ...], n_time: int, n_points: int) -> DisplacementOrientation:
    if len(disp_shape) != 2:
        raise ValueError(f"Expected 2-D displacement, got shape {disp_shape}")
    if disp_shape == (n_time, n_points):
        return DisplacementOrientation("time_point", n_points, n_time)
    if disp_shape == (n_points, n_time):
        return DisplacementOrientation("point_time", n_points, n_time)
    # Fall back: match whichever axis equals n_time
    if disp_shape[0] == n_time:
        return DisplacementOrientation("time_point", disp_shape[1], n_time)
    if disp_shape[1] == n_time:
        return DisplacementOrientation("point_time", disp_shape[0], n_time)
    raise ValueError(
        f"Cannot determine orientation: displacement={disp_shape}, time={n_time}, points={n_points}"
    )


def inspect_product(path: Path) -> Dict[str, Any]:
    """Lightweight metadata inspection without loading full arrays."""
    with h5py.File(path, "r") as f:
        required = {"time", "longitude", "latitude", "displacement"}
        missing = required - set(f.keys())
        if missing:
            raise KeyError(f"{path}: missing datasets {sorted(missing)}")
        time = f["time"]
        lon = f["longitude"]
        lat = f["latitude"]
        disp = f["displacement"]
        orient = detect_orientation(disp.shape, time.shape[0], lon.shape[0])
        time_vals = time[:]
        first_day = int(time_vals[0])
        last_day = int(time_vals[-1])
        gattrs = read_attrs(f)
        dattrs = read_attrs(disp)
        unit = (
            dattrs.get("units")
            or gattrs.get("displacement_unit")
            or gattrs.get("original_displacement_unit")
        )
        return {
            "source_file": str(path),
            "n_points": orient.n_points,
            "n_epochs": orient.n_epochs,
            "orientation": orient.name,
            "first_acquisition": days_to_iso(first_day),
            "last_acquisition": days_to_iso(last_day),
            "native_unit_attr": unit,
            "global_attrs": {k: gattrs[k] for k in list(gattrs) if k != "_NCProperties"},
            "displacement_attrs": {
                k: dattrs[k]
                for k in ("units", "long_name", "source_variable", "original_orientation", "source_conversion")
                if k in dattrs
            },
        }


def resolve_native_unit(corpus_id: str | None, inspected: Dict[str, Any]) -> Tuple[str, str]:
    """Return (native_unit, evidence). Prefer NetCDF attributes, then corpus defaults."""
    attr_unit = inspected.get("native_unit_attr")
    corpus_meta = corpus_lookup().get(corpus_id or "", {})
    default_unit = corpus_meta.get("native_unit_default", "unknown")
    evidence = corpus_meta.get("unit_evidence", "No corpus unit evidence configured")

    if attr_unit in {"cm", "mm"}:
        return str(attr_unit), f"NetCDF attribute units={attr_unit}; {evidence}"
    if attr_unit == "source_unit":
        return "source_unit", (
            "NetCDF units=source_unit (COMET/LiCSBAS convention typically mm; "
            f"not inferred from magnitude). {evidence}"
        )
    if attr_unit:
        return str(attr_unit), f"NetCDF attribute units={attr_unit}; {evidence}"
    return str(default_unit), f"No displacement units attribute; using corpus default. {evidence}"


def read_point_series(
    path: Path,
    point_id: int,
    *,
    corpus_id: str | None = None,
    reference_mode: str = "raw",
    display_unit: str | None = None,
    embedding_window: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Slice one point's LOS displacement history. Never loads the full displacement matrix."""
    path = Path(path)
    with h5py.File(path, "r") as f:
        time = np.asarray(f["time"][:], dtype=np.int64)
        lon = f["longitude"]
        lat = f["latitude"]
        disp = f["displacement"]
        orient = detect_orientation(disp.shape, time.shape[0], lon.shape[0])
        if point_id < 0 or point_id >= orient.n_points:
            raise IndexError(f"point_id {point_id} out of range [0, {orient.n_points})")

        longitude = float(lon[point_id])
        latitude = float(lat[point_id])
        if orient.name == "time_point":
            series = np.asarray(disp[:, point_id], dtype=np.float64)
        else:
            series = np.asarray(disp[point_id, :], dtype=np.float64)

        gattrs = read_attrs(f)
        dattrs = read_attrs(disp)

    inspected = {
        "native_unit_attr": dattrs.get("units")
        or gattrs.get("displacement_unit")
        or gattrs.get("original_displacement_unit"),
    }
    native_unit, unit_evidence = resolve_native_unit(corpus_id, inspected)

    # Display conversion is plot-only; never used as checkpoint input scaling.
    target_unit = display_unit or native_unit
    scale = 1.0
    notes: List[str] = []
    if native_unit == "cm" and target_unit == "mm":
        scale = 10.0
        notes.append("Display conversion only: cm → mm (×10). Not applied to model inputs.")
    elif native_unit == "mm" and target_unit == "cm":
        scale = 0.1
        notes.append("Display conversion only: mm → cm (×0.1). Not applied to model inputs.")
    elif native_unit == "source_unit":
        target_unit = "source_unit"
        notes.append(
            "COMET source_unit retained as labeled; LiCSBAS cum is typically mm but not auto-converted."
        )
    else:
        target_unit = native_unit

    values = series * scale
    if reference_mode == "first_finite":
        finite_idx = np.flatnonzero(np.isfinite(values))
        if finite_idx.size:
            values = values - values[finite_idx[0]]
            notes.append("Referenced to first finite observation in the displayed series.")
        else:
            notes.append("No finite observations; reference skipped.")

    win_start = win_end = None
    if embedding_window:
        win_start = embedding_window.get("date_start")
        win_end = embedding_window.get("date_end")

    points = []
    for day, val in zip(time, values):
        iso = days_to_iso(int(day))
        in_window = False
        if win_start and win_end:
            in_window = win_start <= iso <= win_end
        points.append(
            {
                "date": iso,
                "days_since_epoch": int(day),
                "displacement": None if not np.isfinite(val) else float(val),
                "in_embedding_window": in_window,
            }
        )

    finite = sum(1 for p in points if p["displacement"] is not None)
    return {
        "source_file": str(path),
        "point_id": int(point_id),
        "longitude": longitude,
        "latitude": latitude,
        "orientation": orient.name,
        "native_unit": native_unit,
        "unit_evidence": unit_evidence,
        "display_unit": target_unit,
        "display_scale_from_native": scale,
        "reference_mode": reference_mode,
        "n_epochs": orient.n_epochs,
        "n_finite": finite,
        "first_acquisition": points[0]["date"] if points else None,
        "last_acquisition": points[-1]["date"] if points else None,
        "embedding_window": embedding_window,
        "series": points,
        "notes": notes,
    }


def sample_point_ids(n_points: int, k: int, seed: int) -> np.ndarray:
    """Deterministic sample of point indices."""
    rng = np.random.default_rng(seed)
    k = min(k, n_points)
    return np.sort(rng.choice(n_points, size=k, replace=False))


def read_point_coordinates(path: Path, point_ids: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    with h5py.File(path, "r") as f:
        lon = np.asarray(f["longitude"][point_ids], dtype=np.float64)
        lat = np.asarray(f["latitude"][point_ids], dtype=np.float64)
    return lon, lat
