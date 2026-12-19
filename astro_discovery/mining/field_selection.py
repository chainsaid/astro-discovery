"""Batch field selection for TESS moving-object mining pilots.

The selector intentionally runs before acquisition.  It samples an ecliptic
sky grid, queries TESScut only for sector coverage, and emits a declarative
field-centric pilot config plus a compact evidence artifact explaining why
those fields were selected.
"""
from __future__ import annotations

import copy
import hashlib
import json
import math
import os
import tempfile
import time
from pathlib import Path
from typing import Any, Callable

SELECTION_SCHEMA = "astro-mining-field-selection-v1"
SELECTION_RESULT_SCHEMA = "astro-mining-field-selection-result-v1"
SECTOR_CACHE_SCHEMA = "astro-mining-tesscut-sector-cache-v1"
PILOT_CONFIG_SCHEMA = "astro-mining-pilot-config-v1"


def sha256_file(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def write_json(path: str | Path, payload: dict) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, separators=(",", ":"), allow_nan=False) + "\n", encoding="utf-8")


def write_json_atomic(path: str | Path, payload: dict, validate=None) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary_name = tempfile.mkstemp(prefix=path.name + ".", suffix=".tmp", dir=path.parent)
    os.close(descriptor)
    temporary = Path(temporary_name)
    try:
        write_json(temporary, payload)
        if validate is not None:
            validate(temporary)
        os.replace(temporary, path)
    except Exception:
        temporary.unlink(missing_ok=True)
        raise


def read_json(path: str | Path) -> dict:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def axis_values(spec: dict[str, Any], name: str, wrap_longitude: bool = False) -> list[float]:
    if not isinstance(spec, dict):
        raise ValueError(f"grid.{name} must be an object")
    if "values" in spec:
        values = spec["values"]
        if not isinstance(values, list) or not values:
            raise ValueError(f"grid.{name}.values must be a non-empty array")
        values = [float(value) for value in values]
    else:
        try:
            start = float(spec["start"])
            stop = float(spec["stop"])
            step = float(spec["step"])
        except (KeyError, TypeError, ValueError) as exc:
            raise ValueError(f"grid.{name} requires values or numeric start/stop/step") from exc
        if step <= 0.0:
            raise ValueError(f"grid.{name}.step must be positive")
        if wrap_longitude and stop < start:
            stop += 360.0
        if stop < start:
            raise ValueError(f"grid.{name}.stop must be >= start")
        span = stop - start
        include_stop = not (wrap_longitude and math.isclose(span, 360.0, abs_tol=1e-9))
        ratio = span / step
        nearest_integer = round(ratio)
        integer_ratio = math.isclose(ratio, nearest_integer, rel_tol=1e-12, abs_tol=1e-12)
        if include_stop:
            step_count = nearest_integer if integer_ratio else math.floor(ratio)
            count = step_count + 1
        else:
            count = nearest_integer if integer_ratio else math.ceil(ratio)
        values = [start + index * step for index in range(int(count))]
        if include_stop and integer_ratio and values:
            values[-1] = stop
    if wrap_longitude:
        values = [value % 360.0 for value in values]
    if any(not math.isfinite(value) for value in values):
        raise ValueError(f"grid.{name} values must be finite")
    if len(set(values)) != len(values):
        raise ValueError(f"grid.{name} values must be unique")
    if not wrap_longitude and any(abs(value) > 90.0 for value in values):
        raise ValueError(f"grid.{name} latitude values must lie within +/-90 degrees")
    if len(values) > 1000:
        raise ValueError(f"grid.{name} produces too many axis values ({len(values)})")
    return values


def ecliptic_to_icrs(longitude_deg: float, latitude_deg: float) -> dict[str, float]:
    from astropy.coordinates import GeocentricMeanEcliptic, SkyCoord
    import astropy.units as u

    coordinate = SkyCoord(
        lon=float(longitude_deg) * u.deg,
        lat=float(latitude_deg) * u.deg,
        frame=GeocentricMeanEcliptic(),
    )
    icrs = coordinate.icrs
    galactic = coordinate.galactic
    return {
        "ra_deg": float(icrs.ra.deg),
        "dec_deg": float(icrs.dec.deg),
        "galactic_latitude_deg": float(galactic.b.deg),
    }


def angular_separation_deg(ra1: float, dec1: float, ra2: float, dec2: float) -> float:
    ra1 = math.radians(float(ra1))
    dec1 = math.radians(float(dec1))
    ra2 = math.radians(float(ra2))
    dec2 = math.radians(float(dec2))
    cosine = math.sin(dec1) * math.sin(dec2) + math.cos(dec1) * math.cos(dec2) * math.cos(ra1 - ra2)
    return math.degrees(math.acos(max(-1.0, min(1.0, cosine))))


def spread_sector_subset(sectors: list[int] | tuple[int, ...], max_count: int) -> list[int]:
    unique = sorted({int(sector) for sector in sectors})
    max_count = int(max_count)
    if max_count < 1:
        raise ValueError("max_epochs_per_field must be positive")
    if len(unique) <= max_count:
        return unique
    if max_count == 1:
        return [unique[len(unique) // 2]]
    indices = [round(index * (len(unique) - 1) / (max_count - 1)) for index in range(max_count)]
    return [unique[index] for index in indices]


def default_tesscut_sector_coverage(ra_deg: float, dec_deg: float) -> list[int]:
    from astropy.coordinates import SkyCoord
    import astropy.units as u
    from astroquery.mast import Tesscut

    coordinate = SkyCoord(float(ra_deg), float(dec_deg), unit=u.deg, frame="icrs")
    rows = Tesscut.get_sectors(coordinates=coordinate)
    return sorted({int(row) for row in rows["sector"]})


def coverage_key(ra_deg: float, dec_deg: float) -> str:
    return f"{float(ra_deg) % 360.0:.6f},{float(dec_deg):.6f}"


def load_sector_cache(path: Path | None) -> dict[str, Any]:
    if path is None or not path.exists():
        return {"schema": SECTOR_CACHE_SCHEMA, "entries": {}}
    payload = read_json(path)
    if payload.get("schema") != SECTOR_CACHE_SCHEMA or not isinstance(payload.get("entries"), dict):
        raise ValueError(f"{path} is not a valid TESScut sector cache")
    return payload


def load_selection_config(path: str | Path) -> dict[str, Any]:
    path = Path(path).expanduser().resolve()
    raw = read_json(path)
    if raw.get("schema") != SELECTION_SCHEMA:
        raise ValueError(f"selection schema must be {SELECTION_SCHEMA}")
    for key in ("name", "grid", "selection", "pilot"):
        if key not in raw:
            raise ValueError(f"selection config requires {key}")
    if not str(raw["name"]).strip():
        raise ValueError("selection config requires a non-empty name")
    if not isinstance(raw["grid"], dict) or not isinstance(raw["selection"], dict) or not isinstance(raw["pilot"], dict):
        raise ValueError("grid, selection, and pilot must be objects")
    if "fields" in raw["pilot"] or "epochs" in raw["pilot"]:
        raise ValueError("selection pilot template must not predefine fields or epochs")
    unknown_top = sorted(set(raw) - {"schema", "name", "grid", "selection", "coverage", "budget", "pilot"})
    unknown_grid = sorted(set(raw["grid"]) - {"ecliptic_longitude_deg", "ecliptic_latitude_deg"})
    unknown_selection = sorted(set(raw["selection"]) - {
        "min_epochs", "max_epochs_per_field", "max_fields", "max_grid_points", "cutout_size",
        "min_abs_ecliptic_latitude_deg", "max_abs_ecliptic_latitude_deg", "min_abs_galactic_latitude_deg",
        "min_field_separation_deg", "sectors", "min_sector", "max_sector", "allow_coverage_failures",
    })
    coverage = raw.get("coverage", {}) or {}
    if not isinstance(coverage, dict):
        raise ValueError("coverage must be an object")
    unknown_coverage = sorted(set(coverage) - {"cache", "query_delay_seconds", "query_retries"})
    unknown = unknown_top + [f"grid.{key}" for key in unknown_grid] + [f"selection.{key}" for key in unknown_selection] + [f"coverage.{key}" for key in unknown_coverage]
    if unknown:
        raise ValueError(f"unknown selection config keys: {unknown}")
    result = copy.deepcopy(raw)
    result["_path"] = path
    return result


def select_fields(config: dict[str, Any], coverage_query: Callable[[float, float], list[int]] | None = None) -> dict[str, Any]:
    coverage_query = coverage_query or default_tesscut_sector_coverage
    grid = config["grid"]
    selection = config["selection"]
    longitudes = axis_values(grid.get("ecliptic_longitude_deg"), "ecliptic_longitude_deg", wrap_longitude=True)
    latitudes = axis_values(grid.get("ecliptic_latitude_deg"), "ecliptic_latitude_deg")
    min_epochs = int(selection.get("min_epochs", 2))
    max_epochs = int(selection.get("max_epochs_per_field", min_epochs))
    if min_epochs < 2:
        raise ValueError("selection.min_epochs must be at least 2 for cross-epoch linking")
    if max_epochs < min_epochs:
        raise ValueError("selection.max_epochs_per_field must be >= min_epochs")
    max_fields = int(selection.get("max_fields", 10))
    if max_fields < 1:
        raise ValueError("selection.max_fields must be positive")
    max_grid_points = int(selection.get("max_grid_points", 500))
    grid_point_count = len(longitudes) * len(latitudes)
    if max_grid_points < 1 or grid_point_count > max_grid_points:
        raise ValueError(f"grid produces {grid_point_count} points, exceeding max_grid_points={max_grid_points}")
    size = int(selection.get("cutout_size", 85))
    if size < 21:
        raise ValueError("selection.cutout_size must be at least 21 pixels")
    scan_options = config["pilot"].get("scan_options", {}) or {}
    if not isinstance(scan_options, dict):
        raise ValueError("pilot.scan_options must be an object")
    scan_margin = int(scan_options.get("margin", 8))
    stages = config["pilot"].get("stages", {}) or {}
    scan_enabled = bool(stages.get("scan", False))
    injection_enabled = bool(stages.get("injection", False))
    if scan_enabled or injection_enabled:
        if scan_margin < 0 or size <= 2 * scan_margin:
            raise ValueError("selection.cutout_size must exceed twice the scan margin")
    if injection_enabled and size < 2 * scan_margin + 10:
        raise ValueError("selection.cutout_size is too small for scan-matched random injection positions")
    max_abs_beta = float(selection.get("max_abs_ecliptic_latitude_deg", 20.0))
    min_abs_beta = float(selection.get("min_abs_ecliptic_latitude_deg", 0.0))
    min_abs_galactic = float(selection.get("min_abs_galactic_latitude_deg", 0.0))
    min_separation = float(selection.get("min_field_separation_deg", 0.0))
    if not 0.0 <= min_abs_beta <= max_abs_beta <= 90.0:
        raise ValueError("ecliptic latitude limits must satisfy 0 <= min <= max <= 90")
    if not 0.0 <= min_abs_galactic <= 90.0 or min_separation < 0.0:
        raise ValueError("galactic latitude and separation limits must be non-negative angles")
    sector_whitelist = selection.get("sectors")
    sector_whitelist = None if sector_whitelist is None else {int(sector) for sector in sector_whitelist}
    min_sector = selection.get("min_sector")
    max_sector = selection.get("max_sector")
    min_sector = None if min_sector is None else int(min_sector)
    max_sector = None if max_sector is None else int(max_sector)
    if min_sector is not None and max_sector is not None and min_sector > max_sector:
        raise ValueError("selection.min_sector must be <= max_sector")
    allow_failures = bool(selection.get("allow_coverage_failures", False))
    coverage_options = config.get("coverage", {}) or {}
    if not isinstance(coverage_options, dict):
        raise ValueError("coverage must be an object")
    query_delay = float(coverage_options.get("query_delay_seconds", 0.0))
    query_retries = int(coverage_options.get("query_retries", 0))
    if query_delay < 0.0 or query_retries < 0:
        raise ValueError("coverage query delay/retries must be non-negative")
    cache_path = coverage_options.get("cache")
    cache_display_path = None if cache_path is None else str(cache_path)
    cache = None
    if cache_path and coverage_query is default_tesscut_sector_coverage:
        cache_path = Path(cache_path)
        if not cache_path.is_absolute():
            cache_path = (config["_path"].parent / cache_path).resolve()
        cache = load_sector_cache(cache_path)

    evaluated = []
    eligible = []
    errors = []
    for longitude in longitudes:
        for latitude in latitudes:
            coordinates = ecliptic_to_icrs(longitude, latitude)
            row = {
                "ecliptic_longitude_deg": float(longitude),
                "ecliptic_latitude_deg": float(latitude),
                **coordinates,
                "sectors": [],
                "epoch_count": 0,
                "rejection_reasons": [],
            }
            abs_beta = abs(float(latitude))
            if abs_beta > max_abs_beta or abs_beta < min_abs_beta:
                row["rejection_reasons"].append("ecliptic-latitude-outside-selection")
            if abs(coordinates["galactic_latitude_deg"]) < min_abs_galactic:
                row["rejection_reasons"].append("galactic-plane-crowding-risk")
            sectors = []
            if not row["rejection_reasons"]:
                key = coverage_key(coordinates["ra_deg"], coordinates["dec_deg"])
                try:
                    if cache is not None and key in cache["entries"]:
                        sectors = sorted({int(sector) for sector in cache["entries"][key]["sectors"]})
                    else:
                        for attempt in range(query_retries + 1):
                            try:
                                sectors = sorted({int(sector) for sector in coverage_query(coordinates["ra_deg"], coordinates["dec_deg"])})
                                break
                            except Exception:
                                if attempt >= query_retries:
                                    raise
                                time.sleep(max(query_delay, 0.1))
                        if query_delay:
                            time.sleep(query_delay)
                        if cache is not None:
                            cache["entries"][key] = {
                                "ra_deg": coordinates["ra_deg"],
                                "dec_deg": coordinates["dec_deg"],
                                "sectors": sectors,
                            }
                except Exception as exc:
                    if not allow_failures:
                        raise
                    errors.append({"ra_deg": coordinates["ra_deg"], "dec_deg": coordinates["dec_deg"], "error": str(exc)})
                    sectors = []
                    row["rejection_reasons"].append("coverage-query-failed")
                if sector_whitelist is not None:
                    sectors = [sector for sector in sectors if sector in sector_whitelist]
                if min_sector is not None:
                    sectors = [sector for sector in sectors if sector >= min_sector]
                if max_sector is not None:
                    sectors = [sector for sector in sectors if sector <= max_sector]
                if len(sectors) < min_epochs:
                    row["rejection_reasons"].append("insufficient-sector-coverage")
            row["sectors"] = sectors
            row["epoch_count"] = len(sectors)
            evaluated.append(row)
            if not row["rejection_reasons"]:
                eligible.append(row)

    def rank(row):
        sectors = row["sectors"]
        return (
            -int(row["epoch_count"]),
            -(max(sectors) - min(sectors)),
            abs(float(row["ecliptic_latitude_deg"])),
            float(row["ecliptic_longitude_deg"]),
        )

    selected_rows = []
    for row in sorted(eligible, key=rank):
        if len(selected_rows) >= max_fields:
            break
        if min_separation > 0.0 and any(
            angular_separation_deg(row["ra_deg"], row["dec_deg"], chosen["ra_deg"], chosen["dec_deg"]) < min_separation
            for chosen in selected_rows
        ):
            row["rejection_reasons"].append("too-close-to-higher-ranked-field")
            continue
        selected_rows.append(row)

    fields = []
    for index, row in enumerate(selected_rows, start=1):
        sectors = spread_sector_subset(row["sectors"], max_epochs)
        fields.append({
            "label": f"field-{index:03d}",
            "selection": {
                "ecliptic_longitude_deg": row["ecliptic_longitude_deg"],
                "ecliptic_latitude_deg": row["ecliptic_latitude_deg"],
                "galactic_latitude_deg": row["galactic_latitude_deg"],
                "available_sectors": row["sectors"],
                "selected_sectors": sectors,
            },
            "epochs": [
                {
                    "label": f"s{sector}",
                    "sector": int(sector),
                    "ra_deg": row["ra_deg"],
                    "dec_deg": row["dec_deg"],
                    "size": size,
                }
                for sector in sectors
            ],
        })
    if cache is not None:
        write_json(cache_path, cache)
    return {
        "schema": SELECTION_RESULT_SCHEMA,
        "name": config["name"],
        "grid": {
            "ecliptic_longitude_values_deg": longitudes,
            "ecliptic_latitude_values_deg": latitudes,
        },
        "constraints": {
            "min_epochs": min_epochs,
            "max_epochs_per_field": max_epochs,
            "max_fields": max_fields,
            "max_grid_points": max_grid_points,
            "cutout_size": size,
            "min_abs_ecliptic_latitude_deg": min_abs_beta,
            "max_abs_ecliptic_latitude_deg": max_abs_beta,
            "min_abs_galactic_latitude_deg": min_abs_galactic,
            "min_field_separation_deg": min_separation,
            "sectors": None if sector_whitelist is None else sorted(sector_whitelist),
            "min_sector": min_sector,
            "max_sector": max_sector,
        },
        "budget": copy.deepcopy(config.get("budget", {})),
        "evaluated_point_count": len(evaluated),
        "eligible_point_count": len(eligible),
        "selected_field_count": len(fields),
        "selected_epoch_count": sum(len(field["epochs"]) for field in fields),
        "coverage_errors": errors,
        "sector_coverage_cache": None if cache is None else cache_display_path,
        "fields": fields,
        "evaluated_points": evaluated,
        "ranking": "epoch count, then sector-number span, then proximity to the ecliptic plane; greedy minimum-separation filtering",
        "coverage_query": {
            "cache": None if cache is None else cache_display_path,
            "query_delay_seconds": query_delay,
            "query_retries": query_retries,
        },
        "limitations": [
            "TESScut sector coverage is geometric coverage only; it does not prove cutout quality, crowding, or download availability.",
            "Budget and stop criteria are selection-policy metadata until the runner acquires enforcement counters.",
        ],
    }


def rebase_relative_path(value: Any, template_base: Path, output_base: Path) -> Any:
    if not isinstance(value, str) or not value:
        return value
    path = Path(value).expanduser()
    if path.is_absolute():
        return value
    target = (template_base / path).resolve()
    return os.path.relpath(target, output_base)


def pilot_config_from_selection(
    result: dict[str, Any],
    pilot_template: dict[str, Any],
    template_base: str | Path | None = None,
    output_base: str | Path | None = None,
) -> dict[str, Any]:
    config = copy.deepcopy(pilot_template)
    if template_base is not None and output_base is not None and isinstance(config.get("paths"), dict):
        template_base = Path(template_base).resolve()
        output_base = Path(output_base).resolve()
        config["paths"] = {
            key: rebase_relative_path(value, template_base, output_base)
            for key, value in config["paths"].items()
        }
    config["schema"] = PILOT_CONFIG_SCHEMA
    config["fields"] = [
        {"label": field["label"], "epochs": copy.deepcopy(field["epochs"])}
        for field in result["fields"]
    ]
    return config


def resolve_output_path(path: str | Path, name: str) -> Path:
    raw = Path(path).expanduser()
    if raw.exists() and raw.is_dir():
        raise ValueError(f"{name} must be a file path, not a directory")
    for parent in raw.parents:
        if parent.exists() and not parent.is_dir():
            raise ValueError(f"{name} traverses non-directory path component {parent}")
    return raw.resolve()


def generate_pilot(selection_path: str | Path, out: str | Path, metrics_out: str | Path, coverage_query=None) -> dict[str, Any]:
    selection_input_path = Path(selection_path).expanduser().resolve()
    output_path = resolve_output_path(out, "pilot output path")
    metrics_path = resolve_output_path(metrics_out, "metrics output path")
    paths = {"selection": selection_input_path, "out": output_path, "metrics_out": metrics_path}
    duplicates = sorted(
        f"{first}/{second}"
        for first, first_path in paths.items()
        for second, second_path in paths.items()
        if first < second and first_path == second_path
    )
    if duplicates:
        raise ValueError(f"selection, pilot output, and metrics output paths must be distinct: {duplicates}")
    config = load_selection_config(selection_input_path)
    result = select_fields(config, coverage_query=coverage_query)
    try:
        source_path = os.path.relpath(config["_path"], metrics_path.parent)
    except ValueError:
        source_path = config["_path"].name
    result["source_selection"] = {"path": source_path, "sha256": sha256_file(config["_path"])}
    if not result["fields"]:
        result["pilot_config_status"] = "not-generated-no-selected-fields"
        write_json(metrics_path, result)
        return {"pilot_config": None, "selection_result": result}
    pilot = pilot_config_from_selection(
        result,
        config["pilot"],
        template_base=config["_path"].parent,
        output_base=output_path.parent,
    )
    from .config import load_config

    try:
        write_json_atomic(output_path, pilot, validate=load_config)
    except Exception as exc:
        # survey metrics are the primary product and must survive pilot validation
        # failures (e.g. configs that select epochs without FITS while disabling acquire)
        result["pilot_config_status"] = f"generated-invalid: {exc}"
        write_json(metrics_path, result)
        raise
    result["pilot_config_status"] = "generated-and-validated"
    write_json(metrics_path, result)
    return {"pilot_config": pilot, "selection_result": result}
