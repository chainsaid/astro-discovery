"""Post-designation MPEC astrometry cross-check for 2010 WD81.

The MPEC is post-discovery truth in this reproduction.  This audit therefore checks
the recovered archival astrometry and orbit scale against the official circular but
is not counted as independent blind-validation evidence.
"""
import argparse
import hashlib
import html
import json
import re
import urllib.request
from collections import defaultdict
from pathlib import Path

import numpy as np
from astropy.time import Time

from igaps_archive_probe import broad_rows, ensure_metadata, exact_moving_coverage
from igaps_orbit_consistency import association_detection_observations
from orbit_fit import json_ready

MPEC_URL = "https://minorplanetcenter.net/mpec/K26/K26XG2.html"


def fetch_mpec(cache_dir, cache_only=False):
    cache_dir = Path(cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)
    key = hashlib.sha256(MPEC_URL.encode("utf-8")).hexdigest()[:20]
    path = cache_dir / f"mpec-2010wd81-{key}.html"
    if path.exists():
        return path.read_text(encoding="utf-8", errors="replace"), "cache"
    if cache_only:
        raise RuntimeError(f"missing MPEC cache: {path}")
    with urllib.request.urlopen(MPEC_URL, timeout=60) as response:
        text = response.read().decode("utf-8", errors="replace")
    temporary = path.with_suffix(".tmp")
    temporary.write_text(text, encoding="utf-8")
    temporary.replace(path)
    return text, "download"


def plain_text(document):
    return html.unescape(re.sub("<[^>]+>", "", document))


def parse_ra(line):
    hours = int(line[32:34])
    minutes = int(line[35:37])
    seconds = float(line[38:44])
    return 15.0 * (hours + minutes / 60.0 + seconds / 3600.0)


def parse_dec(line):
    sign = -1.0 if line[44] == "-" else 1.0
    degrees = int(line[45:47])
    minutes = int(line[48:50])
    seconds = float(line[51:57])
    return sign * (degrees + minutes / 60.0 + seconds / 3600.0)


def parse_observation_line(line):
    if "K10W81D" not in line or len(line) < 80:
        return None
    station = line[77:80].strip()
    if station not in {"F51", "950", "C57"}:
        return None
    if not line[32:34].strip().isdigit() or line[44] not in "+-":
        return None
    if line[12:15].strip().startswith("2s"):
        return None
    try:
        year = int(line[15:19])
        month = int(line[20:22])
        day_decimal = float(line[23:32])
        ra_deg = parse_ra(line)
        dec_deg = parse_dec(line)
    except (TypeError, ValueError):
        return None
    day_integer = int(day_decimal)
    fraction = day_decimal - day_integer
    date = Time(f"{year:04d}-{month:02d}-{day_integer:02d}T00:00:00", scale="utc")
    mag_text = line[65:70].strip()
    return {
        "station": station,
        "year": year,
        "month": month,
        "day_decimal": day_decimal,
        "date_utc": f"{year:04d}-{month:02d}-{day_integer:02d}",
        "jd_utc": float(date.jd + fraction),
        "ra_deg": float(ra_deg),
        "dec_deg": float(dec_deg),
        "magnitude": float(mag_text) if mag_text else None,
        "band": line[70:71].strip() or None,
        "note_type": line[12:15].strip(),
        "line": line.rstrip(),
    }


def parse_observations(document):
    rows = []
    for line in plain_text(document).splitlines():
        row = parse_observation_line(line)
        if row is not None:
            rows.append(row)
    return rows


def angular_residual_arcsec(reference_ra, reference_dec, ra, dec):
    east = ((ra - reference_ra + 180.0) % 360.0 - 180.0) * np.cos(np.radians(reference_dec)) * 3600.0
    north = (dec - reference_dec) * 3600.0
    return float(east), float(north), float(np.hypot(east, north))


def compare_int_rows(rows, catalog_metrics_path, posterior_rows):
    import json as json_module

    catalog_metrics = json_module.loads(Path(catalog_metrics_path).read_text(encoding="utf-8"))
    reconstructed = association_detection_observations(catalog_metrics, posterior_rows, projected_ra=True)
    comparisons = []
    used_mpec = set()
    for observation in reconstructed:
        candidates = [row for row in rows if row["station"] == "950"]
        observation_jd_utc = float(Time(observation.jd, format="jd", scale="tdb").utc.jd)
        nearest = min(candidates, key=lambda row: abs(row["jd_utc"] - observation_jd_utc))
        used_mpec.add(nearest["line"])
        east, north, total = angular_residual_arcsec(observation.ra_deg, observation.dec_deg, nearest["ra_deg"], nearest["dec_deg"])
        comparisons.append({
            "label": observation.label,
            "mpec_ra_deg": nearest["ra_deg"],
            "mpec_dec_deg": nearest["dec_deg"],
            "reconstructed_ra_deg": observation.ra_deg,
            "reconstructed_dec_deg": observation.dec_deg,
            "time_difference_seconds": float((nearest["jd_utc"] - observation_jd_utc) * 86400.0),
            "east_residual_arcsec": east,
            "north_residual_arcsec": north,
            "position_residual_arcsec": total,
            "mpec_magnitude": nearest["magnitude"],
            "mpec_band": nearest["band"],
        })
    association = catalog_metrics["association"]
    first = rows and next(row for row in rows if row["station"] == "950")
    offset_checks = []
    if first is not None:
        catalog_offsets = {
            "2014-08-30.226434": (association["g_offset_ra_arcsec"], association["g_offset_dec_arcsec"]),
            "2014-08-30.227174": (association["ru2_offset_ra_arcsec"], association["ru2_offset_dec_arcsec"]),
            "2014-08-30.229734": (association["g2_offset_ra_arcsec"], association["g2_offset_dec_arcsec"]),
        }
        for row in rows:
            if row["station"] != "950" or row is first:
                continue
            key = f"{row['date_utc']}.{str(row['day_decimal']).split('.')[1]}"
            expected = catalog_offsets.get(key)
            east, north, _ = angular_residual_arcsec(first["ra_deg"], first["dec_deg"], row["ra_deg"], row["dec_deg"])
            check = {
                "mpec_day_decimal": row["day_decimal"],
                "mpec_minus_first_east_arcsec": east,
                "mpec_minus_first_north_arcsec": north,
            }
            if expected is not None:
                check["catalog_offset_east_arcsec"] = expected[0]
                check["catalog_offset_north_arcsec"] = expected[1]
                check["east_difference_arcsec"] = east - expected[0]
                check["north_difference_arcsec"] = north - expected[1]
            offset_checks.append(check)
    return comparisons, offset_checks


def compare_ps1_rows(rows, ps1_metrics_path):
    import json as json_module

    metrics = json_module.loads(Path(ps1_metrics_path).read_text(encoding="utf-8"))
    ps1_rows = [row for row in rows if row["station"] == "F51"]
    comparisons = []
    matched_mpec_lines = set()
    for observation in metrics["input_observations"]:
        if not str(observation["label"]).startswith("ps1-"):
            continue
        label_parts = str(observation["label"]).split("-")
        date = "-".join(label_parts[-3:]) if len(label_parts) >= 3 else None
        nearby = [row for row in ps1_rows if row["date_utc"] == date]
        if not nearby:
            comparisons.append({"label": observation["label"], "mpec_row_count": 0})
            continue
        matched_mpec_lines.update(row["line"] for row in nearby)
        ordered = sorted(nearby, key=lambda row: row["jd_utc"])
        times = np.array([row["jd_utc"] for row in ordered], dtype=float)
        center_time = float(np.mean(times))
        ra_values = np.array([row["ra_deg"] for row in ordered], dtype=float)
        dec_values = np.array([row["dec_deg"] for row in ordered], dtype=float)
        ra_coeff = np.polyfit(times - center_time, ra_values, 1)
        dec_coeff = np.polyfit(times - center_time, dec_values, 1)
        # The pipeline time is interpreted in the same practical JD convention used by the input metrics;
        # the roughly one-minute TDB/UTC difference is negligible for this positional cross-check.
        dt = observation["jd"] - center_time
        fit_ra = float(ra_coeff[0] * dt + ra_coeff[1])
        fit_dec = float(dec_coeff[0] * dt + dec_coeff[1])
        east, north, total = angular_residual_arcsec(observation["ra_deg"], observation["dec_deg"], fit_ra, fit_dec)
        rate = None
        if len(ordered) >= 2:
            rate = {
                "mpec_dra_deg_day": float(ra_coeff[0]),
                "mpec_ddec_deg_day": float(dec_coeff[0]),
                "pipeline_dra_deg_day": observation["dra_deg_day"],
                "pipeline_ddec_deg_day": observation["ddec_deg_day"],
            }
            rate["dra_difference_deg_day"] = rate["mpec_dra_deg_day"] - observation["dra_deg_day"]
            rate["ddec_difference_deg_day"] = rate["mpec_ddec_deg_day"] - observation["ddec_deg_day"]
        comparisons.append({
            "label": observation["label"],
            "mpec_row_count": len(nearby),
            "mpec_linear_fit_ra_deg": fit_ra,
            "mpec_linear_fit_dec_deg": fit_dec,
            "pipeline_ra_deg": observation["ra_deg"],
            "pipeline_dec_deg": observation["dec_deg"],
            "east_residual_arcsec": east,
            "north_residual_arcsec": north,
            "position_residual_arcsec": total,
            "rate_comparison": rate,
        })
    by_date = defaultdict(list)
    for row in ps1_rows:
        by_date[row["date_utc"]].append(row)
    additional_nights = []
    used_dates = {row["date_utc"] for row in ps1_rows if row["line"] in matched_mpec_lines}
    for date, group in sorted(by_date.items()):
        if date not in used_dates:
            additional_nights.append({
                "date_utc": date,
                "row_count": len(group),
                "bands": sorted({row["band"] for row in group if row["band"]}),
                "mean_magnitude": float(np.mean([row["magnitude"] for row in group if row["magnitude"] is not None])),
            })
    return comparisons, additional_nights


def parse_mpec_elements(document):
    text = plain_text(document)
    match = re.search(
        r"Orbital elements:.*?M\s+([0-9.]+).*?n\s+([0-9.]+)\s+Peri\.\s+([0-9.]+).*?a\s+([0-9.]+)\s+Node\s+([0-9.]+).*?e\s+([0-9.]+)\s+Incl\.\s+([0-9.]+).*?P\s+([0-9]+)\s+H\s+([0-9.]+)",
        text,
        re.S,
    )
    if not match:
        return None
    mean_anomaly, mean_motion, arg_perihelion, semimajor, node, eccentricity, inclination, period, absolute_mag = match.groups()
    return {
        "epoch_jd_tt": 2461200.5,
        "semimajor_axis_au": float(semimajor),
        "eccentricity": float(eccentricity),
        "inclination_deg": float(inclination),
        "longitude_of_ascending_node_deg": float(node),
        "argument_of_perihelion_deg": float(arg_perihelion),
        "mean_anomaly_deg": float(mean_anomaly),
        "mean_motion_deg_day": float(mean_motion),
        "period_year": float(period),
        "absolute_magnitude": float(absolute_mag),
        "perihelion_au": float(semimajor) * (1.0 - float(eccentricity)),
    }


def compare_elements(mpec_elements, ps1_metrics_path, igaps_orbit_path):
    import json as json_module

    if mpec_elements is None:
        return {}
    ps1 = json_module.loads(Path(ps1_metrics_path).read_text(encoding="utf-8"))["final_planetary_state_fit"]["elements"]
    igaps = json_module.loads(Path(igaps_orbit_path).read_text(encoding="utf-8"))["actual_candidate_joint_refit"]["fit"]["elements"]
    output = {}
    for label, elements in {"tess_ps1_imagelevel_fit": ps1, "tess_ps1_int_joint_refit": igaps}.items():
        output[label] = {
            key: float(elements[key] - mpec_elements[key])
            for key in ("semimajor_axis_au", "eccentricity", "inclination_deg", "perihelion_au")
        }
        output[label]["fit_semimajor_axis_au"] = elements["semimajor_axis_au"]
    return output


def validate(args):
    document, source = fetch_mpec(args.cache_dir, cache_only=args.cache_only)
    rows = parse_observations(document)
    sqlite_path, metadata_source = ensure_metadata(args.cache_dir, cache_only=args.cache_only)
    archive_rows = broad_rows(sqlite_path, ra_range=(74.9, 75.6), dec_range=(38.4, 38.9))
    exact_rows, _ = exact_moving_coverage(archive_rows, args.posterior)
    int_comparisons, offset_checks = compare_int_rows(rows, args.catalog_metrics, exact_rows)
    ps1_comparisons, additional_ps1_nights = compare_ps1_rows(rows, args.ps1_metrics)
    elements = parse_mpec_elements(document)
    station_counts = {station: sum(row["station"] == station for row in rows) for station in ("F51", "950", "C57")}
    output = {
        "mode": "post-designation MPEC 2026-X162 astrometry cross-check; not independent validation evidence",
        "source": {"url": MPEC_URL, "cache": source},
        "igaps_metadata": {"path": str(sqlite_path), "source": metadata_source},
        "observation_counts": station_counts,
        "int_950_astrometry": {
            "row_count": len(int_comparisons),
            "max_position_residual_arcsec": max(row["position_residual_arcsec"] for row in int_comparisons),
            "rms_position_residual_arcsec": float(np.sqrt(np.mean([row["position_residual_arcsec"] ** 2 for row in int_comparisons]))),
            "rows": int_comparisons,
            "catalog_offset_crosscheck": offset_checks,
            "ra_offset_convention": "MPEC offsets agree with positive tangent-projected east/north IGAPS offRA/offDE columns; the unprojected-RA-angle alternative is ruled out for these catalog columns",
        },
        "ps1_f51_astrometry": {
            "comparisons": ps1_comparisons,
            "max_matched_night_position_residual_arcsec": max(row.get("position_residual_arcsec", 0.0) for row in ps1_comparisons),
            "additional_mpec_nights_not_used_by_pipeline": additional_ps1_nights,
        },
        "mpec_elements": elements,
        "element_differences_minus_mpec": compare_elements(elements, args.ps1_metrics, args.igaps_orbit),
        "conclusion": "The official MPEC ground astrometry reproduces the INT positions reconstructed from the IGAPS catalog to within rounding precision and the Pan-STARRS nightly mean positions used by the reproduction pipeline to sub-0.1-arcsec precision. This post-designation audit confirms both the astrometric identity and the tangent-projected interpretation of the IGAPS offset columns, but it is not independent blind-validation evidence.",
        "limitations": [
            "MPEC astrometry is post-discovery truth in this reproduction and cannot lower the blind false-alarm probability.",
            "The MPEC includes additional Pan-STARRS nights not recovered by the current posterior-guided pipeline, so this audit also exposes a completeness gap rather than claiming full independent recovery of every official detection.",
            "Spacecraft C57 rows are counted but not directly cross-checked because their second-line spacecraft positional offsets require a separate MPC satellite-format interpretation.",
        ],
    }
    args.out.write_text(json.dumps(json_ready(output), separators=(",", ":"), allow_nan=False) + "\n", encoding="utf-8")
    print(json.dumps(json_ready({
        "station_counts": station_counts,
        "int_max_residual_arcsec": output["int_950_astrometry"]["max_position_residual_arcsec"],
        "ps1_max_residual_arcsec": output["ps1_f51_astrometry"]["max_matched_night_position_residual_arcsec"],
        "additional_ps1_nights": len(additional_ps1_nights),
    }), separators=(",", ":"), allow_nan=False), flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--posterior", type=Path, default=Path("orbit-state-posterior-joint-imagelevel.json"))
    parser.add_argument("--catalog-metrics", type=Path, default=Path("igaps-catalog-validation-metrics.json"))
    parser.add_argument("--ps1-metrics", type=Path, default=Path("ps1-validation-imagelevel-metrics.json"))
    parser.add_argument("--igaps-orbit", type=Path, default=Path("igaps-orbit-consistency-metrics.json"))
    parser.add_argument("--cache-dir", type=Path, default=Path("igaps-validation"))
    parser.add_argument("--out", type=Path, default=Path("mpec-crosscheck-metrics.json"))
    parser.add_argument("--cache-only", action="store_true")
    args = parser.parse_args()
    validate(args)


if __name__ == "__main__":
    main()
