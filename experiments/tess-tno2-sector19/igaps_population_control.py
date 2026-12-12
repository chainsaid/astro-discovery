"""Empirical IGAPS duplicate-population false-alarm control.

The catalog validation itself uses only the small overlap of the four target
exposures.  This script uses a wider pinned cone query and the IGAPS exposure
metadata to estimate how much local sky was covered by at least two uniformly
calibrated r_U and g frames, then counts comparable strict non-recurring
duplicate catalog sources in that searchable area.
"""
import argparse
import json
from pathlib import Path

from artifact_manifest import sha256_file

import numpy as np
from astropy.io.votable import parse_single_table
from scipy.stats import chi2

from igaps_archive_probe import broad_rows, ensure_metadata
from igaps_catalog_validation import (
    G_COLUMNS,
    RU_COLUMNS,
    STATIC_DETECTION_COLUMNS,
    catalog_row_summary,
    canonical_votable_table_sha256,
    number_value,
    query_catalog,
    strict_nonrecurring_duplicate,
    tangent_offsets_arcsec,
    text_value,
    weighted_mean,
)
from orbit_fit import json_ready

CANONICAL_QUERY_RA_DEG = 75.25049086428928
CANONICAL_QUERY_DEC_DEG = 38.66208186924614
QUERY_RADIUS_DEG = 0.2
CATALOG_TABLE_SHA256 = "84dd2de0905c6cf1197275256d296a0280e79d666e53effcfb219ffbd9a8b1cc"
TARGET_FRAME_KEYS = {
    (1083939, 4, "r_u"),
    (1083942, 2, "r_u"),
    (1083941, 4, "g"),
    (1083944, 2, "g"),
}


def detection_frame_key(value):
    parts = str(value).split("-")
    if len(parts) < 3:
        return None
    try:
        return int(parts[0]), int(parts[1])
    except ValueError:
        return None


def frame_quality_lookup(rows):
    lookup = {}
    for row in rows:
        lookup[(int(row["run"]), int(row["ccd"]), str(row["band"]))] = (
            int(row["uni_cal"]),
            str(row["qcgrade"]),
        )
    return lookup


def detection_frames_are_uniform(row, columns, band, lookup):
    keys = []
    for column in columns:
        key = detection_frame_key(text_value(row, column))
        if key is None:
            return False
        if lookup.get((key[0], key[1], band)) != (1, "A++"):
            return False
        keys.append(key)
    return len(set(keys)) == len(keys) and len({key[0] for key in keys}) == len(keys)


def broad_nonrecurring_duplicate(row, lookup):
    static_hits = [text_value(row, column) for column in STATIC_DETECTION_COLUMNS]
    quality_ok = number_value(row, "errBits") == 0.0 and number_value(row, "ErrBits2") == 0.0
    stellar = number_value(row, "Class") == -1.0
    has_duplicate_bands = all(text_value(row, column) for column in RU_COLUMNS + G_COLUMNS)
    uniform_frames = (
        detection_frames_are_uniform(row, RU_COLUMNS, "r_u", lookup)
        and detection_frames_are_uniform(row, G_COLUMNS, "g", lookup)
    )
    return bool(has_duplicate_bands and not any(static_hits) and quality_ok and stellar and uniform_frames)


def collapse_coverages_by_run(frames, coverages):
    grouped = {}
    for frame, coverage in zip(frames, coverages):
        run = int(frame["run"])
        if run not in grouped:
            grouped[run] = {
                "coverage": np.asarray(coverage, dtype=bool).copy(),
                "time": float(frame["midpoint_jd"]),
            }
        else:
            grouped[run]["coverage"] |= np.asarray(coverage, dtype=bool)
    return list(grouped.values())


def frame_cover_mask(frame, ra_deg, dec_deg):
    return (
        (ra_deg >= float(frame["ra_min"]))
        & (ra_deg <= float(frame["ra_max"]))
        & (dec_deg >= float(frame["dec_min"]))
        & (dec_deg <= float(frame["dec_max"]))
    )


def simultaneous_duplicate_coverage(r_coverages, r_times_jd, g_coverages, g_times_jd, span_days):
    r_cover = np.asarray(r_coverages, dtype=bool)
    g_cover = np.asarray(g_coverages, dtype=bool)
    r_times = np.asarray(r_times_jd, dtype=float)
    g_times = np.asarray(g_times_jd, dtype=float)
    result = np.zeros(r_cover.shape[1], dtype=bool)
    for start in np.concatenate([r_times, g_times]):
        r_selected = (r_times >= start) & (r_times <= start + float(span_days))
        g_selected = (g_times >= start) & (g_times <= start + float(span_days))
        if np.count_nonzero(r_selected) >= 2 and np.count_nonzero(g_selected) >= 2:
            result |= (
                (np.count_nonzero(r_cover[r_selected], axis=0) >= 2)
                & (np.count_nonzero(g_cover[g_selected], axis=0) >= 2)
            )
    return result


def duplicate_coverage_grid(r_frames, g_frames, target_frames, center_ra, center_dec, radius_deg, step_arcsec, time_span_minutes):
    radius_arcsec = float(radius_deg) * 3600.0
    cos_dec = np.cos(np.radians(float(center_dec)))
    axis = np.arange(-radius_arcsec, radius_arcsec + 0.5 * step_arcsec, step_arcsec)
    east_grid, north_grid = np.meshgrid(axis, axis)
    inside = east_grid * east_grid + north_grid * north_grid <= radius_arcsec * radius_arcsec
    east = east_grid[inside]
    north = north_grid[inside]
    ra = float(center_ra) + east / 3600.0 / cos_dec
    dec = float(center_dec) + north / 3600.0

    r_coverages = [frame_cover_mask(frame, ra, dec) for frame in r_frames]
    g_coverages = [frame_cover_mask(frame, ra, dec) for frame in g_frames]
    span_days = float(time_span_minutes) / (24.0 * 60.0)
    r_grouped = collapse_coverages_by_run(r_frames, r_coverages)
    g_grouped = collapse_coverages_by_run(g_frames, g_coverages)
    duplicate = simultaneous_duplicate_coverage(
        [item["coverage"] for item in r_grouped],
        [item["time"] for item in r_grouped],
        [item["coverage"] for item in g_grouped],
        [item["time"] for item in g_grouped],
        span_days,
    )

    exact = np.ones(ra.shape, dtype=bool)
    for frame in target_frames:
        exact &= frame_cover_mask(frame, ra, dec)

    cell_area = float(step_arcsec) ** 2
    return {
        "cone_area_arcsec2": float(np.count_nonzero(inside) * cell_area),
        "duplicate_area_arcsec2": float(np.count_nonzero(duplicate) * cell_area),
        "duplicate_fraction_of_sampled_cone": float(np.count_nonzero(duplicate) / np.count_nonzero(inside)),
        "target_overlap_area_arcsec2": float(np.count_nonzero(exact) * cell_area),
        "max_target_overlap_radius_arcsec": float(np.max(np.hypot(east[exact], north[exact]))) if np.any(exact) else 0.0,
    }


def point_duplicate_coverage(ra, dec, r_frames, g_frames, time_span_minutes):
    r_cover = []
    for frame in r_frames:
        covered = (
            float(frame["ra_min"]) <= ra <= float(frame["ra_max"])
            and float(frame["dec_min"]) <= dec <= float(frame["dec_max"])
        )
        r_cover.append([bool(covered)])
    g_cover = []
    for frame in g_frames:
        covered = (
            float(frame["ra_min"]) <= ra <= float(frame["ra_max"])
            and float(frame["dec_min"]) <= dec <= float(frame["dec_max"])
        )
        g_cover.append([bool(covered)])
    span_days = float(time_span_minutes) / (24.0 * 60.0)
    r_grouped = collapse_coverages_by_run(r_frames, r_cover)
    g_grouped = collapse_coverages_by_run(g_frames, g_cover)
    duplicate = simultaneous_duplicate_coverage(
        [item["coverage"] for item in r_grouped],
        [item["time"] for item in r_grouped],
        [item["coverage"] for item in g_grouped],
        [item["time"] for item in g_grouped],
        span_days,
    )
    r_count = int(sum(bool(item["coverage"][0]) for item in r_grouped))
    g_count = int(sum(bool(item["coverage"][0]) for item in g_grouped))
    return r_count, g_count, bool(duplicate[0])


def weighted_ru_mag(row):
    value, _ = weighted_mean(
        [number_value(row, "rUmag"), number_value(row, "rUmag2")],
        [number_value(row, "e_rUmag"), number_value(row, "e_rUmag2")],
    )
    return float(value)


def density_control(row_count, area_arcsec2, separation_arcsec):
    upper_count = 0.5 * float(chi2.ppf(0.95, 2 * (int(row_count) + 1)))
    density_upper = upper_count / float(area_arcsec2)
    density_point = int(row_count) / float(area_arcsec2)
    expected_upper = density_upper * np.pi * float(separation_arcsec) ** 2
    expected_point = density_point * np.pi * float(separation_arcsec) ** 2
    return {
        "background_count": int(row_count),
        "area_arcsec2": float(area_arcsec2),
        "surface_density_per_arcsec2": float(density_point),
        "surface_density_upper95_per_arcsec2": float(density_upper),
        "upper95_count_in_area": float(upper_count),
        "expected_upper_at_observed_separation": float(expected_upper),
        "poisson_upper_at_observed_separation": float(1.0 - np.exp(-expected_upper)),
        "expected_point_at_observed_separation": float(expected_point),
        "poisson_point_at_observed_separation": float(1.0 - np.exp(-expected_point)),
    }


def validate(args):
    sqlite_path, metadata_source = ensure_metadata(args.cache_dir, cache_only=args.cache_only)
    center_ra = float(args.center_ra)
    center_dec = float(args.center_dec)
    prediction_center_ra = getattr(args, "prediction_center_ra", None)
    prediction_center_dec = getattr(args, "prediction_center_dec", None)
    if prediction_center_ra is None:
        prediction_center_ra = center_ra
    if prediction_center_dec is None:
        prediction_center_dec = center_dec
    prediction_center_ra = float(prediction_center_ra)
    prediction_center_dec = float(prediction_center_dec)
    canonical_query = (
        round(center_ra, 7) == round(CANONICAL_QUERY_RA_DEG, 7)
        and round(center_dec, 7) == round(CANONICAL_QUERY_DEC_DEG, 7)
        and float(args.radius_deg) == QUERY_RADIUS_DEG
    )
    expected_sha256 = args.catalog_table_sha256
    if expected_sha256 is None:
        if not canonical_query:
            raise RuntimeError(
                "non-canonical IGAPS population-control queries require --catalog-table-sha256 so the HTTP-only catalog response remains integrity-pinned"
            )
        expected_sha256 = CATALOG_TABLE_SHA256
    catalog_path, catalog_source = query_catalog(
        center_ra,
        center_dec,
        args.radius_deg,
        args.cache_dir,
        cache_only=args.cache_only,
        expected_sha256=expected_sha256,
    )
    table = parse_single_table(str(catalog_path)).to_table()

    metadata_padding_deg = 0.05
    ra_half_width = (float(args.radius_deg) + metadata_padding_deg) / np.cos(np.radians(center_dec))
    metadata_rows = broad_rows(
        sqlite_path,
        ra_range=(center_ra - ra_half_width, center_ra + ra_half_width),
        dec_range=(center_dec - args.radius_deg - metadata_padding_deg, center_dec + args.radius_deg + metadata_padding_deg),
    )
    uniform = [
        row for row in metadata_rows
        if int(row["uni_cal"]) == 1 and str(row["qcgrade"]) == "A++"
    ]
    r_frames = [row for row in uniform if str(row["band"]) == "r_u"]
    g_frames = [row for row in uniform if str(row["band"]) == "g"]
    if not r_frames or not g_frames:
        raise RuntimeError("duplicate-coverage control requires uniform A++ r_U and g metadata frames")
    lookup = frame_quality_lookup(metadata_rows)

    target_frames = [
        row for row in metadata_rows
        if (int(row["run"]), int(row["ccd"]), str(row["band"])) in TARGET_FRAME_KEYS
    ]
    if len(target_frames) != 4:
        raise RuntimeError("duplicate-coverage control could not reconstruct all four target exposure footprints")

    coverage = duplicate_coverage_grid(
        r_frames,
        g_frames,
        target_frames,
        center_ra,
        center_dec,
        args.radius_deg,
        args.grid_step_arcsec,
        args.time_span_minutes,
    )

    r_prefixes = ["1083939-4", "1083942-2"]
    g_prefixes = ["1083941-4", "1083944-2"]
    exact_rows = []
    broad_rows_accepted = []
    radius_arcsec = float(args.radius_deg) * 3600.0
    for row in table:
        east, north, separation = tangent_offsets_arcsec(row["RAJ2000"], row["DEJ2000"], center_ra, center_dec)
        if separation > radius_arcsec:
            continue
        if strict_nonrecurring_duplicate(row, r_prefixes, g_prefixes)["accepted"]:
            _, _, prediction_separation = tangent_offsets_arcsec(
                row["RAJ2000"], row["DEJ2000"], prediction_center_ra, prediction_center_dec
            )
            exact_rows.append((row, separation, prediction_separation))
        if broad_nonrecurring_duplicate(row, lookup):
            r_cover, g_cover, duplicate_covered = point_duplicate_coverage(
                float(row["RAJ2000"]), float(row["DEJ2000"]), r_frames, g_frames, args.time_span_minutes,
            )
            if duplicate_covered:
                broad_rows_accepted.append((row, separation, r_cover, g_cover))
    if not exact_rows:
        raise RuntimeError("no exact target-frame strict duplicate source was found in the population-control cone")
    exact_rows.sort(key=lambda item: item[2])
    candidate, candidate_separation, candidate_prediction_separation = exact_rows[0]
    exact_background = [row for row, _, _ in exact_rows[1:]]

    broad_all = []
    for row, separation, r_cover, g_cover in broad_rows_accepted:
        same_as_target = text_value(row, "Name") == text_value(candidate, "Name")
        broad_all.append({
            "row": row,
            "separation_arcsec": float(separation),
            "r_cover_count": int(r_cover),
            "g_cover_count": int(g_cover),
            "same_as_target": bool(same_as_target),
        })
    broad_background = [item for item in broad_all if not item["same_as_target"]]

    target_ru = weighted_ru_mag(candidate)
    magnitude_halfwidth = float(args.magnitude_halfwidth_mag)
    magnitude_matched = []
    for item in broad_background:
        row_mag = weighted_ru_mag(item["row"])
        item["weighted_ru_mag"] = row_mag
        if not np.isfinite(row_mag) or abs(row_mag - target_ru) <= magnitude_halfwidth:
            magnitude_matched.append(item)

    exact_control = density_control(
        len(exact_background),
        coverage["target_overlap_area_arcsec2"],
        candidate_prediction_separation,
    )
    broad_control = density_control(
        len(broad_background),
        coverage["duplicate_area_arcsec2"],
        candidate_prediction_separation,
    )
    magnitude_control = density_control(
        len(magnitude_matched),
        coverage["duplicate_area_arcsec2"],
        candidate_prediction_separation,
    )

    background_summaries = []
    for item in broad_background:
        summary = catalog_row_summary(item["row"])
        summary.update({
            "separation_from_query_center_arcsec": item["separation_arcsec"],
            "r_cover_count": item["r_cover_count"],
            "g_cover_count": item["g_cover_count"],
            "weighted_ru_mag": item.get("weighted_ru_mag", weighted_ru_mag(item["row"])),
            "magnitude_matched": item in magnitude_matched,
        })
        background_summaries.append(summary)

    if magnitude_matched:
        magnitude_sentence = (
            f"{len(magnitude_matched)} background source(s) lie within {magnitude_halfwidth:.1f} mag of the target in weighted r_U. "
        )
    else:
        magnitude_sentence = (
            f"None of the background sources lies within {magnitude_halfwidth:.1f} mag of the target in weighted r_U. "
        )
    conclusion = (
        f"The wider {args.radius_deg:.2f} deg IGAPS cone contains {len(broad_all)} strict non-recurring duplicate catalog sources "
        f"in metadata-derived duplicate r_U/g coverage: the target plus {len(broad_background)} background source(s). "
        + magnitude_sentence
        + "Even using the all-brightness upper-density diagnostic, the probability of an unrelated strict duplicate within the observed "
        f"nearest-neighbor distance is below {broad_control['poisson_upper_at_observed_separation']:.2e}; the magnitude-matched upper is "
        f"{magnitude_control['poisson_upper_at_observed_separation']:.2e}. This materially strengthens the empirical moving-population "
        "false-alarm control, but it is still not a complete forward-modelled asteroid/TNO population calculation."
    )

    output = {
        "schema": "tno2-igaps-population-control-v2-lineage",
        "mode": "IGAPS empirical duplicate-population false-alarm control",
        "input_manifest": {
            "catalog_metrics_sha256": sha256_file(args.center_from_catalog_metrics) if args.center_from_catalog_metrics else None,
            "metadata_sqlite_sha256": sha256_file(sqlite_path),
            "catalog_votable_sha256": sha256_file(catalog_path),
        },
        "metadata": {"path": str(sqlite_path), "source": metadata_source},
        "moving_prediction_center": {
            "center_ra_deg": prediction_center_ra,
            "center_dec_deg": prediction_center_dec,
        },
        "catalog_query": {
            "center_ra_deg": center_ra,
            "center_dec_deg": center_dec,
            "radius_deg": float(args.radius_deg),
            "path": str(catalog_path),
            "source": catalog_source,
            "row_count": int(len(table)),
            "canonical_table_sha256": canonical_votable_table_sha256(catalog_path),
        },
        "coverage": {
            **coverage,
            "grid_step_arcsec": float(args.grid_step_arcsec),
            "uniform_ru_frame_count": len(r_frames),
            "uniform_g_frame_count": len(g_frames),
            "time_span_minutes": float(args.time_span_minutes),
            "note": "Area is integrated numerically within the query cone where at least two uniform A++ r_U frames and two uniform A++ g frames cover the same metadata rectangle position within the same short time window. Metadata footprints are rectangular approximations.",
        },
        "candidate": {
            **catalog_row_summary(candidate),
            "separation_from_query_center_arcsec": float(candidate_separation),
            "separation_from_moving_prediction_arcsec": float(candidate_prediction_separation),
            "weighted_ru_mag": float(target_ru),
        },
        "magnitude_window": {
            "center_weighted_ru_mag": float(target_ru),
            "halfwidth_mag": magnitude_halfwidth,
            "note": "Rows without finite r_U magnitudes are conservatively counted as magnitude-matched.",
        },
        "exact_target_frame_control": exact_control,
        "broad_duplicate_control": {
            "strict_source_count_including_target": len(broad_all),
            "all_brightness": broad_control,
            "magnitude_matched": magnitude_control,
            "background_rows": background_summaries,
        },
        "conclusion": conclusion,
        "limitations": [
            "The control is empirical for strict IGAPS duplicate catalog sources; it is not a complete forward-modelled asteroid/TNO population false-alarm model.",
            "Metadata footprints are rectangular approximations, so the duplicate-coverage area is approximate.",
            f"Cadence, depth, linking efficiency, and ecliptic latitude vary across the cone; the control uses a {args.time_span_minutes:g}-minute multi-filter duplicate-coverage window but does not exactly reproduce the target exposure-pair selection everywhere.",
            "A source moving too fast to be linked as one catalog object may be missing from the strict duplicate class, making this control specific to the cataloged slow/non-recurring duplicate selection actually used for the association.",
        ],
    }
    args.out.write_text(json.dumps(json_ready(output), separators=(",", ":"), allow_nan=False) + "\n", encoding="utf-8")
    print(json.dumps(json_ready({
        "out": str(args.out),
        "strict_broad_sources": len(broad_all),
        "all_brightness_poisson_upper": broad_control["poisson_upper_at_observed_separation"],
        "magnitude_matched_poisson_upper": magnitude_control["poisson_upper_at_observed_separation"],
    }), separators=(",", ":"), allow_nan=False))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--cache-dir", type=Path, default=Path("igaps-validation"))
    parser.add_argument("--center-ra", type=float, default=CANONICAL_QUERY_RA_DEG)
    parser.add_argument("--center-dec", type=float, default=CANONICAL_QUERY_DEC_DEG)
    parser.add_argument("--center-from-catalog-metrics", type=Path, default=None)
    parser.add_argument("--radius-deg", type=float, default=QUERY_RADIUS_DEG)
    parser.add_argument("--catalog-table-sha256", default=None)
    parser.add_argument("--grid-step-arcsec", type=float, default=2.0)
    parser.add_argument("--magnitude-halfwidth-mag", type=float, default=1.0)
    parser.add_argument("--time-span-minutes", type=float, default=15.0)
    parser.add_argument("--out", type=Path, default=Path("igaps-population-control-metrics.json"))
    parser.add_argument("--cache-only", action="store_true")
    args = parser.parse_args()
    if args.center_from_catalog_metrics is not None:
        catalog_metrics = json.loads(args.center_from_catalog_metrics.read_text(encoding="utf-8"))
        query = catalog_metrics["catalog_query"]
        args.center_ra = float(query["center_ra_deg"])
        args.center_dec = float(query["center_dec_deg"])
        prediction_center = catalog_metrics.get("posterior_prediction_center") or {}
        if "ra_deg" in prediction_center and "dec_deg" in prediction_center:
            args.prediction_center_ra = float(prediction_center["ra_deg"])
            args.prediction_center_dec = float(prediction_center["dec_deg"])
    validate(args)


if __name__ == "__main__":
    main()
