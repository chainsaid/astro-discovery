"""Extended posterior-guided Pan-STARRS seasonal validation.

The scan uses the frozen orbit from the original three-night PS1 validation, tiles
the predicted moving track through each opposition season, and searches the rows
without using MPEC positions.  MPEC is used only afterward to score recovery.
"""
import argparse
import hashlib
import json
import re
import urllib.parse
import urllib.request
from collections import defaultdict
from pathlib import Path

import numpy as np
from astropy.time import Time

from mpec_crosscheck import fetch_mpec, parse_observations
from orbit_fit import json_ready
from ps1_validate import (
    OrbitPredictor,
    assess_seed_track,
    find_opposition_jd,
    filtered_rows,
    followup_seeds,
    jd_from_mjd_tai,
    parse_detections,
    scan_moving_pairs,
    unique_rows,
)

TAP_SYNC = "https://mast.stsci.edu/vo-tap/api/v0.1/ps1dr2/sync"
TAP_COLUMNS = "objID,detectID,filterID,obsTime,ra,dec,raErr,decErr,zp,psfFlux,psfFluxErr,psfQfPerfect,psfChiSq,infoFlag2"


def normalize_tap_text(text):
    lines = text.splitlines()
    if not lines:
        return text
    header = lines[0].split(",")
    aliases = {
        "objid": "objID",
        "detectid": "detectID",
        "filterid": "filterID",
        "obstime": "obsTime",
        "raerr": "raErr",
        "decerr": "decErr",
        "psfflux": "psfFlux",
        "psffluxerr": "psfFluxErr",
        "psfqfperfect": "psfQfPerfect",
        "psfchisq": "psfChiSq",
        "infoflag2": "infoFlag2",
    }
    lines[0] = ",".join(aliases.get(column, column) for column in header)
    return "\n".join(lines) + "\n"


def parse_tap_detections(text):
    return parse_detections(normalize_tap_text(text))


class OffsetPredictor:
    def __init__(self, base, east_offset_arcsec=0.0, north_offset_arcsec=0.0):
        self.base = base
        self.east_offset_arcsec = float(east_offset_arcsec)
        self.north_offset_arcsec = float(north_offset_arcsec)

    def position(self, jd):
        ra, dec, distance = self.base.position(jd)
        ra = ra + self.east_offset_arcsec / 3600.0 / np.cos(np.radians(dec))
        dec = dec + self.north_offset_arcsec / 3600.0
        return float(ra), float(dec), distance

    def displacement_arcsec(self, jd0, jd1):
        return self.base.displacement_arcsec(jd0, jd1)


def offset_predictor(predictor, args):
    if args.control_east_arcsec == 0.0 and args.control_north_arcsec == 0.0:
        return predictor
    return OffsetPredictor(predictor, args.control_east_arcsec, args.control_north_arcsec)


def seasonal_opposition(state, season):
    start = jd_from_mjd_tai(Time(f"{season}-06-01T00:00:00", scale="utc").mjd)
    end = jd_from_mjd_tai(Time(f"{season + 1}-05-01T00:00:00", scale="utc").mjd)
    return find_opposition_jd(state, start, end, step_days=1.0)


def track_query_specifications(state, season, args):
    opposition_jd, alignment_dot = seasonal_opposition(state, season)
    offsets = np.arange(args.season_start_offset, args.season_end_offset + 1e-9, args.center_step_days)
    centers = []
    predictor = offset_predictor(OrbitPredictor(state, [opposition_jd + float(x) for x in offsets], margin_days=args.center_step_days / 2.0 + 1.0), args)
    for offset in offsets:
        center_jd = opposition_jd + float(offset)
        center_ra, center_dec, distance = predictor.position(center_jd)
        edge_positions = [
            predictor.position(center_jd - args.center_step_days / 2.0),
            predictor.position(center_jd + args.center_step_days / 2.0),
        ]
        max_motion_deg = 0.0
        for ra, dec, _ in edge_positions:
            cos_dec = np.cos(np.radians((dec + center_dec) / 2.0))
            east = ((ra - center_ra + 180.0) % 360.0 - 180.0) * cos_dec
            north = dec - center_dec
            max_motion_deg = max(max_motion_deg, float(np.hypot(east, north)))
        radius = max_motion_deg + args.orbital_margin_arcsec / 3600.0
        center_mjd = float(Time(center_jd, format="jd", scale="tdb").utc.mjd)
        centers.append({
            "season": int(season),
            "offset_days": float(offset),
            "center_jd": float(center_jd),
            "center_mjd": center_mjd,
            "ra_deg": float(center_ra),
            "dec_deg": float(center_dec),
            "radius_deg": float(radius),
            "mjd_min": center_mjd - args.center_step_days / 2.0,
            "mjd_max": center_mjd + args.center_step_days / 2.0,
            "opposition_jd": float(opposition_jd),
            "opposition_alignment_dot": float(alignment_dot),
        })
    return centers


def circle_query(spec):
    return (
        "SELECT " + TAP_COLUMNS + " FROM dbo.Detection WHERE "
        f"CONTAINS(POINT('ICRS',ra,dec),CIRCLE('ICRS',{spec['ra_deg']:.8f},{spec['dec_deg']:.8f},{spec['radius_deg']:.8f}))=1 "
        f"AND obsTime BETWEEN {spec['mjd_min']:.5f} AND {spec['mjd_max']:.5f} "
        "AND psfFlux > 3e-7 AND psfFlux < 5e-5"
    )


def query_tap(sql, cache_dir, cache_only=False, pause=0.1):
    import time

    cache_dir = Path(cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)
    key = hashlib.sha256(sql.encode("utf-8")).hexdigest()[:20]
    path = cache_dir / f"ps1-tap-{key}.csv"
    if path.exists():
        return parse_tap_detections(path.read_text(encoding="utf-8")), str(path), "cache"
    if cache_only:
        raise RuntimeError(f"missing PS1 TAP cache: {path}")
    payload = urllib.parse.urlencode({
        "REQUEST": "doQuery",
        "LANG": "ADQL",
        "QUERY": sql,
        "format": "csv",
    }).encode("utf-8")
    request = urllib.request.Request(TAP_SYNC, data=payload)
    with urllib.request.urlopen(request, timeout=180) as response:
        text = response.read().decode("utf-8")
    if text.lstrip().startswith("<"):
        raise RuntimeError(f"TAP query did not return CSV: {text[:300]}")
    temporary = path.with_suffix(".tmp")
    temporary.write_text(text, encoding="utf-8")
    temporary.replace(path)
    time.sleep(pause)
    return parse_tap_detections(text), str(path), "downloaded"


def mpec_ps1_truth(cache_dir, cache_only=False):
    document, _ = fetch_mpec(cache_dir, cache_only=cache_only)
    rows = [row for row in parse_observations(document) if row["station"] == "F51"]
    by_date = defaultdict(list)
    for row in rows:
        by_date[row["date_utc"]].append(row)
    return by_date


def match_track_to_mpec(result, truth_by_date):
    track = result["track"]
    center_date = Time(track["center_mjd"], format="mjd").iso[:10]
    candidates = []
    for date in (center_date, Time(track["center_mjd"] - 0.5, format="mjd").iso[:10], Time(track["center_mjd"] + 0.5, format="mjd").iso[:10]):
        candidates.extend((date, row) for row in truth_by_date.get(date, []))
    best = None
    for truth_date, truth in candidates:
        for detection in track["detections"]:
            dt_seconds = abs((truth["jd_utc"] - detection["mjd"] - 2400000.5) * 86400.0)
            if dt_seconds > 900.0:
                continue
            cos_dec = np.cos(np.radians(truth["dec_deg"]))
            east = ((detection["ra"] - truth["ra_deg"] + 180.0) % 360.0 - 180.0) * cos_dec * 3600.0
            north = (detection["dec"] - truth["dec_deg"]) * 3600.0
            separation = float(np.hypot(east, north))
            if best is None or separation < best["separation_arcsec"]:
                best = {
                    "date_utc": truth_date,
                    "separation_arcsec": separation,
                    "truth_ra_deg": truth["ra_deg"],
                    "truth_dec_deg": truth["dec_deg"],
                }
    return best


def relaxed_pair_accepted(result, residual_limit_arcsec):
    return bool(
        result["high_quality_pair"]
        and result["direction_dot"] > 0.7
        and 0.35 < result["rate_ratio"] < 2.5
        and result["rate_chi2"] < 16.0
        and result["residual_arcsec"] < residual_limit_arcsec
    )


def extended_track_priority(result):
    track = result["track"]
    rms_priority = -float(track["rms_arcsec"]) if len(track["detections"]) >= 3 else 0.0
    return (
        -float(result["residual_arcsec"]),
        int(result["well_sampled_track"]),
        len(track["detections"]),
        float(track["baseline_days"]),
        float(result["direction_dot"]),
        -abs(np.log(max(float(result["rate_ratio"]), 1e-12))),
        -float(result["rate_chi2"]),
        rms_priority,
    )


def validate(args):
    metrics = json.loads(args.ps1_metrics.read_text(encoding="utf-8"))
    state = metrics["final_planetary_state_fit"]["initial_state_ecliptic"]
    specifications = []
    for season in range(args.first_season, args.last_season + 1):
        specifications.extend(track_query_specifications(state, season, args))
    all_rows = []
    query_rows = []
    for index, spec in enumerate(specifications, 1):
        rows, cache, source = query_tap(circle_query(spec), args.cache_dir, cache_only=args.cache_only)
        query_rows.append({**spec, "row_count": len(rows), "cache": cache, "source": source})
        all_rows.extend(rows)
        if index % 20 == 0:
            print(json.dumps({"queries_completed": index, "queries_total": len(specifications)}), flush=True)
    all_rows = unique_rows(all_rows)
    input_ps1_dates = set()
    for row in metrics.get("input_observations", []):
        input_ps1_dates.update(re.findall(r"20\d\d-\d\d-\d\d", row.get("label", "")))
    season_outputs = {}
    all_accepted = []
    scanned_nights = set()
    candidate_count = 0
    assessed_count = 0
    for season in range(args.first_season, args.last_season + 1):
        season_specs = [row for row in query_rows if row["season"] == season]
        opposition_jd = season_specs[0]["opposition_jd"]
        opposition_mjd = float(Time(opposition_jd, format="jd", scale="tdb").utc.mjd)
        mjd_min = opposition_mjd + args.season_start_offset
        mjd_max = opposition_mjd + args.season_end_offset
        season_rows = [row for row in all_rows if mjd_min <= row["mjd"] <= mjd_max]
        nights = sorted({row["night"] for row in filtered_rows(season_rows)})
        scanned_nights.update(nights)
        if not season_rows:
            season_outputs[str(season)] = {"row_count": 0, "night_count": 0, "accepted_count": 0}
            continue
        predictor = offset_predictor(OrbitPredictor(state, [row["jd"] for row in season_rows], margin_days=2.0), args)
        candidates = scan_moving_pairs(season_rows, predictor, reference_rows=season_rows)
        candidate_count += len(candidates)
        seeds_by_night = defaultdict(list)
        for seed in followup_seeds(candidates):
            if seed["residual_arcsec"] > args.residual_limit_arcsec:
                continue
            if len(seeds_by_night[seed["night"]]) < args.max_seeds_per_night:
                seeds_by_night[seed["night"]].append(seed)
        accepted = []
        rows_by_night = defaultdict(list)
        for row in season_rows:
            rows_by_night[row["night"]].append(row)
        for night, seeds in seeds_by_night.items():
            for seed in seeds:
                assessed_count += 1
                result = assess_seed_track(seed, rows_by_night[night], predictor, args.residual_limit_arcsec)
                result["season"] = int(season)
                result["strong_accepted"] = bool(result["accepted"])
                result["relaxed_pair_accepted"] = bool(result["accepted"] or relaxed_pair_accepted(result, args.residual_limit_arcsec))
                if result["relaxed_pair_accepted"]:
                    accepted.append(result)
                    all_accepted.append(result)
        season_outputs[str(season)] = {
            "row_count": len(season_rows),
            "night_count": len(nights),
            "candidate_count": len(candidates),
            "assessed_seed_count": sum(len(rows) for rows in seeds_by_night.values()),
            "accepted_count": len(accepted),
            "strong_accepted_count": sum(row["strong_accepted"] for row in accepted),
            "accepted_nights": sorted({int(row["track"]["center_mjd"]) for row in accepted}),
        }
    deduplicated = {}
    for result in sorted(all_accepted, key=extended_track_priority, reverse=True):
        key = int(result["track"]["center_mjd"])
        deduplicated.setdefault(key, result)
    accepted = list(deduplicated.values())
    # Post-designation truth is loaded only after the scan and track selection
    # are complete.  It labels accepted tracks for diagnostics and is never an
    # input to query construction, pair scanning, or track acceptance.
    truth_by_date = mpec_ps1_truth(args.mpec_cache_dir, cache_only=args.cache_only)
    for result in accepted:
        result["mpec_match"] = match_track_to_mpec(result, truth_by_date)
    target_matches = [row for row in accepted if row["mpec_match"] and row["mpec_match"]["separation_arcsec"] < 1.0]
    matched_truth_dates = sorted({row["mpec_match"]["date_utc"] for row in target_matches})
    all_truth_dates = sorted(truth_by_date)
    output = {
        "mode": "extended posterior-guided Pan-STARRS seasonal moving-source validation; MPEC used only for post-scan scoring",
        "frozen_orbit_source": str(args.ps1_metrics),
        "control_offset_arcsec": {
            "east": float(args.control_east_arcsec),
            "north": float(args.control_north_arcsec),
        },
        "query": {
            "seasons": [args.first_season, args.last_season],
            "season_offset_days": [args.season_start_offset, args.season_end_offset],
            "center_step_days": args.center_step_days,
            "orbital_margin_arcsec": args.orbital_margin_arcsec,
            "query_count": len(query_rows),
            "downloaded_query_count": sum(row["source"] == "downloaded" for row in query_rows),
            "cached_query_count": sum(row["source"] == "cache" for row in query_rows),
            "unique_row_count": len(all_rows),
            "scanned_night_count": len(scanned_nights),
            "candidate_count": candidate_count,
            "assessed_seed_count": assessed_count,
        },
        "query_specifications_compact": [
            {
                key: row[key]
                for key in ("season", "offset_days", "center_mjd", "ra_deg", "dec_deg", "radius_deg", "row_count", "source")
            }
            for row in query_rows
        ],
        "seasons": season_outputs,
        "accepted_tracks": accepted,
        "accepted_track_count_before_dedupe": len(all_accepted),
        "post_scan_mpec_recovery": {
            "official_ps1_date_count": len(all_truth_dates),
            "official_ps1_dates": all_truth_dates,
            "matched_date_count": len(matched_truth_dates),
            "matched_dates": matched_truth_dates,
            "input_ps1_dates": sorted(input_ps1_dates),
            "matched_input_date_count": len(set(matched_truth_dates) & input_ps1_dates),
            "matched_input_dates": sorted(set(matched_truth_dates) & input_ps1_dates),
            "newly_matched_date_count": len(set(matched_truth_dates) - input_ps1_dates),
            "newly_matched_dates": sorted(set(matched_truth_dates) - input_ps1_dates),
            "unmatched_dates": sorted(set(all_truth_dates) - set(matched_truth_dates)),
            "non_target_accepted_track_count": len(accepted) - len(target_matches),
            "strong_target_match_count": sum(bool(row["strong_accepted"]) for row in target_matches),
            "relaxed_target_match_count": len(target_matches),
        },
        "limitations": [
            "The scan is posterior-guided along the frozen original orbit rather than an all-sky archival search.",
            "Accepted-track counts are benchmark diagnostics in a narrow moving corridor, not a formal false-alarm model.",
            "MPEC is used only after the scan to score recovery; it is not used to choose query centers, seeds, or tracks.",
        ],
    }
    args.out.write_text(json.dumps(json_ready(output), separators=(",", ":"), allow_nan=False) + "\n", encoding="utf-8")
    print(json.dumps(json_ready({
        "unique_rows": len(all_rows),
        "scanned_nights": len(scanned_nights),
        "accepted_tracks": len(accepted),
        "matched_mpec_dates": matched_truth_dates,
        "unmatched_mpec_dates": output["post_scan_mpec_recovery"]["unmatched_dates"],
        "non_target_accepted_tracks": output["post_scan_mpec_recovery"]["non_target_accepted_track_count"],
    }), separators=(",", ":"), allow_nan=False), flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--ps1-metrics", type=Path, default=Path("ps1-validation-imagelevel-metrics.json"))
    parser.add_argument("--cache-dir", type=Path, default=Path("ps1-cache"))
    parser.add_argument("--mpec-cache-dir", type=Path, default=Path("igaps-validation"))
    parser.add_argument("--out", type=Path, default=Path("ps1-extended-validation-metrics.json"))
    parser.add_argument("--first-season", type=int, default=2010)
    parser.add_argument("--last-season", type=int, default=2014)
    parser.add_argument("--season-start-offset", type=float, default=-45.0)
    parser.add_argument("--season-end-offset", type=float, default=80.0)
    parser.add_argument("--center-step-days", type=float, default=5.0)
    parser.add_argument("--orbital-margin-arcsec", type=float, default=45.0)
    parser.add_argument("--residual-limit-arcsec", type=float, default=60.0)
    parser.add_argument("--control-east-arcsec", type=float, default=0.0)
    parser.add_argument("--control-north-arcsec", type=float, default=0.0)
    parser.add_argument("--max-seeds-per-night", type=int, default=10)
    parser.add_argument("--cache-only", action="store_true")
    args = parser.parse_args()
    validate(args)


if __name__ == "__main__":
    main()
