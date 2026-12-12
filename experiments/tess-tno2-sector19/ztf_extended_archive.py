"""Posterior-guided multi-season ZTF archive query and cube builder.

Exposure metadata and pixels are selected only from the frozen orbit posterior,
observation quality, and footprint geometry. Detection significance is measured
afterwards by ``ztf_posterior_scan.py`` with displaced-track controls.
"""
import argparse
import json
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

from artifact_manifest import sha256_file
from orbit_ephemeris import cartesian_posterior_states, dense_from_state
from orbit_fit import (
    PALOMAR_COORDINATES,
    SkyObservation,
    direction_light_time,
    json_ready,
    ra_dec,
    topocentric_observer_state_ecliptic,
)
from ztf_validate import (
    download_cutout,
    footprint_contains,
    palomar_night_key,
    query_ztf_metadata,
    ztf_obsjd_to_tdb,
    ztf_obsjds_to_tdb,
    query_ztf_metadata_tap,
    read_aligned_cutout,
    select_rows,
)

SEASON_WINDOWS = {
    2020: (2459155.0, 2459253.0),
    2021: (2459520.0, 2459618.0),
    2022: (2459885.0, 2459983.0),
    2023: (2460250.0, 2460348.0),
    2024: (2460615.0, 2460713.0),
    2025: (2460980.0, 2461078.0),
    2026: (2461345.0, 2461443.0),
}


def requested_season_windows(season_values, jd_range=None):
    seasons = {int(value): SEASON_WINDOWS[int(value)] for value in season_values}
    if jd_range is None:
        return seasons
    if len(seasons) != 1:
        raise ValueError("--jd-range can only be used with exactly one season")
    start, end = (float(value) for value in jd_range)
    if not end > start:
        raise ValueError("--jd-range end must be after its start")
    season = next(iter(seasons))
    return {season: (start, end)}


class PosteriorPositionPredictor:
    def __init__(self, posterior_path, jd_min, jd_max):
        data = json.loads(Path(posterior_path).read_text(encoding="utf-8"))
        self.light_time = bool(data["planetary_state_least_squares"].get("light_time", True))
        self.state = cartesian_posterior_states(data, 1)[0]
        self.dense, self.reference_jd = dense_from_state(
            self.state, [jd_min, jd_max], margin_days=2.0, planetary=True
        )
        self.observer_cache = {}

    def position(self, jd):
        key = round(float(jd), 8)
        if key not in self.observer_cache:
            position, velocity = topocentric_observer_state_ecliptic(key, *PALOMAR_COORDINATES)
            self.observer_cache[key] = SkyObservation(
                "ztf-palomar",
                key,
                0.0,
                0.0,
                0.0,
                0.0,
                observer_position_ecliptic_au=tuple(float(x) for x in position),
                observer_velocity_ecliptic_au_day=tuple(float(x) for x in velocity),
            )
        direction, distance = direction_light_time(
            self.dense, self.reference_jd, float(jd), observation=self.observer_cache[key]
        )
        ra, dec = ra_dec(direction)
        return float(ra), float(dec), float(distance)


def temporally_balanced_rows(rows, max_exposures):
    """Prefer the best exposure from each night before adding repeat exposures."""
    rows = sorted(rows, key=lambda row: (row["seeing"], -row["maglimit"], row["obsjd"]))
    best_by_night = {}
    for row in rows:
        night = palomar_night_key(row["obsjd"])
        best_by_night.setdefault(night, row)
    chosen = sorted(best_by_night.values(), key=lambda row: (row["seeing"], -row["maglimit"], row["obsjd"]))
    if len(chosen) >= int(max_exposures):
        return sorted(chosen[:int(max_exposures)], key=lambda row: row["obsjd"])
    chosen_keys = {(row["filefracday"], row["field"], row["ccdid"], row["qid"]) for row in chosen}
    for row in rows:
        key = (row["filefracday"], row["field"], row["ccdid"], row["qid"])
        if key not in chosen_keys:
            chosen.append(row)
            chosen_keys.add(key)
        if len(chosen) >= int(max_exposures):
            break
    return sorted(chosen, key=lambda row: row["obsjd"])


def best_rows_by_night(rows, max_exposures):
    quality_ordered = sorted(rows, key=lambda row: (row["seeing"], -row["maglimit"], row["obsjd"]))
    best_by_night = {}
    for row in quality_ordered:
        best_by_night.setdefault(palomar_night_key(row["obsjd"]), row)
    best_nights = sorted(
        best_by_night.values(),
        key=lambda row: (row["seeing"], -row["maglimit"], row["obsjd"]),
    )[:int(max_exposures)]
    return sorted(best_nights, key=lambda row: row["obsjd"])


def choose_season_rows(predictor, rows, jd_min, jd_max, filtercode, max_seeing, min_maglimit, max_exposures, one_per_night=False):
    selected = select_rows(
        rows, filtercode, jd_min, jd_max,
        max_seeing=max_seeing, min_maglimit=min_maglimit,
    )
    for row in selected:
        row.setdefault("jd_tdb", ztf_obsjd_to_tdb(row["obsjd"]))
        row["ra_pred"], row["dec_pred"], row["distance_au"] = predictor.position(row["jd_tdb"])
    in_footprint = [
        row for row in selected
        if footprint_contains(row, row["ra_pred"], row["dec_pred"])
    ]
    if one_per_night:
        chosen = best_rows_by_night(in_footprint, max_exposures)
    else:
        chosen = temporally_balanced_rows(in_footprint, max_exposures)
    return chosen, len(selected), len(in_footprint)


def write_stack_file(path, outputs):
    if path.exists():
        path.unlink()
    np.savez_compressed(path, **outputs)


def download_and_align(rows, cache_dir, size_arcsec, product, workers=2):
    shape = (int(size_arcsec) - 20, int(size_arcsec) - 20)

    def one(row):
        try:
            path = download_cutout(
                row, row["ra_pred"], row["dec_pred"], size_arcsec, cache_dir, product=product
            )
            aligned, meta = read_aligned_cutout(path, row["ra_pred"], row["dec_pred"], shape)
            return row, aligned, meta, None
        except Exception as exc:
            return row, None, None, str(exc)[:240]

    with ThreadPoolExecutor(max_workers=int(workers)) as executor:
        results = list(executor.map(one, rows))
    images = []
    used = []
    failures = []
    for row, aligned, meta, error in results:
        if error is not None:
            failures.append({"pid": row["pid"], "error": error})
            continue
        images.append(aligned)
        used.append({
            "pid": row["pid"],
            "obsjd": float(row["obsjd"]),
            "jd_tdb": float(row["jd_tdb"]),
            "obsdate": row["obsdate"],
            "ra_pred": float(row["ra_pred"]),
            "dec_pred": float(row["dec_pred"]),
            "distance_au": float(row["distance_au"]),
            "seeing": float(row["seeing"]),
            "maglimit": float(row["maglimit"]),
            "field": int(row["field"]),
            "ccdid": int(row["ccdid"]),
            "qid": int(row["qid"]),
            "filtercode": row.get("filtercode"),
            "filefracday": row.get("filefracday"),
            "expid": row.get("expid"),
            "infobits": int(row.get("infobits", 0)),
            "ipac_pub_date": row.get("ipac_pub_date"),
            "ipac_gid": row.get("ipac_gid"),
            "cd11": float(row["cd11"]),
            "cd12": float(row["cd12"]),
            "cd21": float(row["cd21"]),
            "cd22": float(row["cd22"]),
            **meta,
        })
    return images, used, failures


def build_archive(args):
    seasons = requested_season_windows(args.seasons, args.jd_range)
    jd_min = min(start for start, _ in seasons.values())
    jd_max = max(end for _, end in seasons.values())
    print("building planetary posterior predictor", flush=True)
    predictor = PosteriorPositionPredictor(args.posterior, jd_min, jd_max)
    args.out.mkdir(parents=True, exist_ok=True)
    args.metadata_cache.mkdir(parents=True, exist_ok=True)
    args.cache.mkdir(parents=True, exist_ok=True)

    groups = {}
    metadata_manifest = {}
    npz_outputs = {}
    for season, (start, end) in sorted(seasons.items()):
        mid = 0.5 * (start + end)
        center_ra, center_dec, center_distance = predictor.position(mid)
        metadata_path = args.metadata_cache / f"metadata-{season}.csv"
        if args.metadata_service == "tap":
            metadata_service_used = "tap"
            rows = query_ztf_metadata_tap(center_ra, center_dec, args.metadata_size_deg, start, end, metadata_path, fields=args.tap_fields)
        elif args.metadata_service == "auto":
            try:
                rows = query_ztf_metadata(center_ra, center_dec, args.metadata_size_deg, start, end, metadata_path)
                metadata_service_used = "ibe"
            except (OSError, RuntimeError) as exc:
                print(f"season {season}: IBE metadata failed ({str(exc)[:120]}); using TAP", flush=True)
                rows = query_ztf_metadata_tap(center_ra, center_dec, args.metadata_size_deg, start, end, metadata_path, fields=args.tap_fields)
                metadata_service_used = "tap"
        else:
            metadata_service_used = "ibe"
            rows = query_ztf_metadata(center_ra, center_dec, args.metadata_size_deg, start, end, metadata_path)
        metadata_manifest[str(season)] = {
            "path": str(metadata_path),
            "sha256": sha256_file(metadata_path) if metadata_path.exists() else None,
            "row_count": int(len(rows)),
            "service": metadata_service_used,
            "query_center": {"ra_deg": center_ra, "dec_deg": center_dec, "distance_au": center_distance},
            "jd_range": [float(start), float(end)],
            "metadata_size_deg": float(args.metadata_size_deg),
            "tap_fields": [int(x) for x in args.tap_fields] if metadata_service_used == "tap" else None,
        }
        for row, jd_tdb in zip(rows, ztf_obsjds_to_tdb([row["obsjd"] for row in rows])):
            row["jd_tdb"] = float(jd_tdb)
        chosen, selected_count, footprint_count = choose_season_rows(
            predictor, rows, start, end, args.filtercode,
            args.max_seeing, args.min_maglimit, args.max_exposures_per_season,
            one_per_night=args.one_per_night,
        )
        print(
            f"season {season}: metadata={len(rows)} selected={selected_count} "
            f"footprint={footprint_count} chosen={len(chosen)}",
            flush=True,
        )
        images, used, failures = download_and_align(
            chosen, args.cache, args.size_arcsec, args.product, workers=args.download_workers
        )
        print(f"season {season}: aligned={len(images)} failures={len(failures)}", flush=True)
        key = str(season)
        groups[key] = {
            "jd_range": [float(start), float(end)],
            "metadata_service": metadata_service_used,
            "query_center": {"ra_deg": center_ra, "dec_deg": center_dec, "distance_au": center_distance},
            "metadata_rows": int(len(rows)),
            "metadata_filter_counts": dict(sorted(Counter(row["filtercode"] for row in rows).items())),
            "quality_selected_rows": int(selected_count),
            "predicted_positions_in_footprints": int(footprint_count),
            "requested_exposures": int(len(chosen)),
            "exposure_count": int(len(used)),
            "failure_count": int(len(failures)),
            "failures": failures[:20],
            "used": used,
        }
        if len(images) >= int(args.min_exposures_per_season):
            npz_outputs[f"group_{season}_cube"] = np.array(images)
            npz_outputs[f"group_{season}_obsjd"] = np.array([row["obsjd"] for row in used])
            npz_outputs[f"group_{season}_jd_tdb"] = np.array([row["jd_tdb"] for row in used])

    output = {
        "schema": "tno2-ztf-extended-archive-v2-input-manifest",
        "mode": "posterior-guided multi-season ZTF archive cube builder; exposure selection frozen before signal measurement",
        "posterior": str(args.posterior),
        "filtercode": args.filtercode,
        "time_scales": {"obsjd": "UTC", "ephemeris_jd": "TDB"},
        "product": args.product,
        "metadata_service": args.metadata_service,
        "quality_cuts": {
            "max_seeing": float(args.max_seeing),
            "min_maglimit": float(args.min_maglimit),
            "max_exposures_per_season": int(args.max_exposures_per_season),
            "one_exposure_per_palomar_night": bool(args.one_per_night),
        },
        "size_arcsec": int(args.size_arcsec),
        "metadata_size_deg": float(args.metadata_size_deg),
        "seasons": sorted(seasons),
        "season_windows": {str(season): [float(start), float(end)] for season, (start, end) in sorted(seasons.items())},
        "input_manifest": {
            "posterior_path": str(args.posterior),
            "posterior_sha256": sha256_file(args.posterior),
            "filtercode": args.filtercode,
            "product": args.product,
            "metadata": metadata_manifest,
        },
        "groups": groups,
        "caveats": [
            "The posterior ephemeris is frozen before querying these ZTF exposures; no image residuals are used to select exposures.",
            "Public science-minus-reference difference images are used when available; failed or malformed products are recorded rather than counted as evidence.",
            "Cubes are inputs to posterior-orbit shift-and-stack validation and are not themselves a detection claim.",
        ],
    }
    (args.out / "ztf-extended-validation-metrics.json").write_text(
        json.dumps(json_ready(output), separators=(",", ":"), allow_nan=False) + "\n",
        encoding="utf-8",
    )
    write_stack_file(args.out / "ztf-extended-stacks.npz", npz_outputs)
    print(json.dumps(json_ready({
        "seasons": {
            key: {
                "exposures": group["exposure_count"],
                "failures": group["failure_count"],
                "quality_selected": group["quality_selected_rows"],
                "footprint": group["predicted_positions_in_footprints"],
            }
            for key, group in groups.items()
        }
    }), separators=(",", ":"), allow_nan=False), flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--posterior", type=Path, default=Path("orbit-state-posterior-joint-imagelevel.json"))
    parser.add_argument("--seasons", type=int, nargs="+", default=list(range(2020, 2026)))
    parser.add_argument("--jd-range", type=float, nargs=2, default=None, metavar=("START_JD", "END_JD"), help="override the observing window when requesting exactly one season")
    parser.add_argument("--out", type=Path, default=Path("ztf-extended-validation"))
    parser.add_argument("--cache", type=Path, default=Path("ztf-ext-cache"))
    parser.add_argument("--metadata-cache", type=Path, default=Path("ztf-ext-cache/metadata"))
    parser.add_argument("--filtercode", default="zr")
    parser.add_argument("--metadata-service", choices=["auto", "ibe", "tap"], default="auto")
    parser.add_argument("--tap-fields", type=int, nargs="+", default=[703, 704, 1701, 1702], help="fixed ZTF fields used for TAP metadata queries around the TNO-2 opposition track")
    parser.add_argument("--product", default="scimrefdiffimg.fits.fz", choices=["sciimg.fits", "scimrefdiffimg.fits.fz"])
    parser.add_argument("--metadata-size-deg", type=float, default=1.5)
    parser.add_argument("--size-arcsec", type=int, default=240)
    parser.add_argument("--max-exposures-per-season", type=int, default=40)
    parser.add_argument("--min-exposures-per-season", type=int, default=2)
    parser.add_argument("--max-seeing", type=float, default=2.5)
    parser.add_argument("--min-maglimit", type=float, default=20.0)
    parser.add_argument("--one-per-night", action="store_true", help="keep only the best-quality exposure from each Palomar observing night")
    parser.add_argument("--download-workers", type=int, default=2)
    args = parser.parse_args()
    started = time.time()
    build_archive(args)
    print(f"elapsed_seconds={time.time() - started:.2f}", flush=True)


if __name__ == "__main__":
    main()
