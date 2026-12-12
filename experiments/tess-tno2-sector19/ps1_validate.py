"""Posterior-guided Pan-STARRS archival validation.

The search is deliberately catalog based: find within-night moving pairs that
match the TESS posterior's apparent direction and speed, use the best anchor to
refine the two-body orbit, then test later PS1 nights for linearly moving,
non-recurring detections near the posterior prediction.  Downloaded catalog
rows are treated as cache data and are not committed.
"""
import argparse
import csv
import hashlib
import io
import json
import time
import urllib.parse
import urllib.request
from collections import defaultdict
from pathlib import Path

import numpy as np
from astropy.time import Time

from fit_refined_orbit import load_refined_observations
from orbit_ephemeris import dense_from_state
from orbit_fit import (
    SkyObservation,
    HALEAKALA_COORDINATES,
    direction_light_time,
    earth_heliocentric_equatorial,
    topocentric_observer_state_ecliptic,
    json_ready,
    ra_dec,
)
from orbit_posterior import fit_orbit_parameters
from orbit_state_fit import fit_state_orbit

PS1_DETECTION_API = "https://catalogs.mast.stsci.edu/api/v0.1/panstarrs/dr2/detection.csv"
PS1_COLUMNS = "[objID,detectID,filterID,obsTime,ra,dec,raErr,decErr,zp,psfFlux,psfFluxErr,psfQfPerfect,psfChiSq,infoFlag2]"


def jd_from_mjd_tai(mjd):
    return float(Time(float(mjd), format="mjd", scale="tai").tdb.jd)


def parse_detections(text):
    rows = []
    for raw in csv.DictReader(io.StringIO(text)):
        if not raw.get("psfFlux"):
            continue
        try:
            flux = float(raw["psfFlux"])
        except ValueError:
            continue
        if not np.isfinite(flux) or flux <= 0.0:
            continue
        row = {
            "objID": raw["objID"],
            "detectID": raw["detectID"],
            "filter": int(float(raw["filterID"])),
            "mjd": float(raw["obsTime"]),
            "jd": jd_from_mjd_tai(float(raw["obsTime"])),
            "ra": float(raw["ra"]),
            "dec": float(raw["dec"]),
            "ra_err": float(raw.get("raErr") or 0.1),
            "dec_err": float(raw.get("decErr") or 0.1),
            "flux": flux,
            "flux_err": float(raw.get("psfFluxErr") or 0.0),
            "qf": float(raw.get("psfQfPerfect") or 0.0),
            "chi_sq": float(raw.get("psfChiSq") or np.nan),
        }
        row["mag"] = float(-2.5 * np.log10(flux) + 8.9)
        row["night"] = int(row["mjd"])
        rows.append(row)
    return rows


def cache_name(ra, dec, radius, min_flux, max_flux):
    payload = json.dumps({
        "ra": round(float(ra), 7),
        "dec": round(float(dec), 7),
        "radius": float(radius),
        "min_flux": float(min_flux),
        "max_flux": float(max_flux),
    }, sort_keys=True)
    return hashlib.sha256(payload.encode()).hexdigest()[:20] + ".csv"


def query_cone(ra, dec, radius, cache_dir, min_flux=3e-7, max_flux=5e-5, cache_only=False, pause=0.2):
    cache_dir = Path(cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)
    path = cache_dir / cache_name(ra, dec, radius, min_flux, max_flux)
    if path.exists():
        return parse_detections(path.read_text(encoding="utf-8")), str(path), "cache"
    if cache_only:
        return [], str(path), "missing-cache"
    params = {
        "ra": float(ra),
        "dec": float(dec),
        "radius": float(radius),
        "columns": PS1_COLUMNS,
        "psfFlux.min": float(min_flux),
        "psfFlux.max": float(max_flux),
    }
    url = PS1_DETECTION_API + "?" + urllib.parse.urlencode(params)
    text = urllib.request.urlopen(url, timeout=180).read().decode("utf-8")
    path.write_text(text, encoding="utf-8")
    time.sleep(pause)
    return parse_detections(text), str(path), "downloaded"


def unique_rows(rows):
    output = []
    seen = set()
    for row in rows:
        if row["detectID"] in seen:
            continue
        seen.add(row["detectID"])
        output.append(row)
    return output


class OrbitPredictor:
    def __init__(self, state, jd_values, margin_days=2.0, planetary=True, observer_coordinates=HALEAKALA_COORDINATES):
        self.dense, self.reference_jd = dense_from_state(state, jd_values, margin_days=margin_days, planetary=planetary)
        self.observer_coordinates = observer_coordinates
        self.cache = {}

    def position(self, jd):
        key = round(float(jd), 7)
        if key not in self.cache:
            observation = None
            if self.observer_coordinates is not None:
                position, velocity = topocentric_observer_state_ecliptic(key, *self.observer_coordinates)
                observation = SkyObservation(
                    "ps1-haleakala",
                    key,
                    0.0,
                    0.0,
                    0.0,
                    0.0,
                    observer_position_ecliptic_au=tuple(float(x) for x in position),
                    observer_velocity_ecliptic_au_day=tuple(float(x) for x in velocity),
                )
            direction, distance = direction_light_time(
                self.dense, self.reference_jd, float(jd), observation=observation
            )
            ra, dec = ra_dec(direction)
            self.cache[key] = (ra, dec, distance)
        return self.cache[key]

    def displacement_arcsec(self, jd0, jd1):
        ra0, dec0, _ = self.position(jd0)
        ra1, dec1, _ = self.position(jd1)
        cos_dec = np.cos(np.radians((dec0 + dec1) / 2.0))
        dra = ((ra1 - ra0 + 180.0) % 360.0 - 180.0) * cos_dec * 3600.0
        ddec = (dec1 - dec0) * 3600.0
        return float(dra), float(ddec)


def find_opposition_jd(state, start_jd, end_jd, step_days=1.0):
    jds = np.arange(float(start_jd), float(end_jd) + 1e-9, float(step_days))
    predictor = OrbitPredictor(state, jds, margin_days=2.0)
    best_jd = None
    best_dot = -np.inf
    for jd in jds:
        ra, dec, _ = predictor.position(float(jd))
        object_direction = np.array([
            np.cos(np.radians(dec)) * np.cos(np.radians(ra)),
            np.cos(np.radians(dec)) * np.sin(np.radians(ra)),
            np.sin(np.radians(dec)),
        ])
        earth = np.array(earth_heliocentric_equatorial(float(jd)), dtype=float)
        earth /= np.linalg.norm(earth)
        dot = float(np.dot(object_direction, earth))
        if dot > best_dot:
            best_dot = dot
            best_jd = float(jd)
    return best_jd, best_dot


def filtered_rows(rows, mag_min=20.2, mag_max=22.8, qf_min=0.5):
    return [
        row for row in rows
        if mag_min < row["mag"] < mag_max and row["qf"] >= qf_min
    ]


def object_nights(rows):
    result = defaultdict(set)
    for row in rows:
        result[row["objID"]].add(row["night"])
    return result


def pair_metrics(a, b, predictor):
    dt = b["mjd"] - a["mjd"]
    cos_dec = np.cos(np.radians((a["dec"] + b["dec"]) / 2.0))
    east = ((b["ra"] - a["ra"] + 180.0) % 360.0 - 180.0) * cos_dec * 3600.0
    north = (b["dec"] - a["dec"]) * 3600.0
    separation = float(np.hypot(east, north))
    jd0 = a["jd"]
    jd1 = b["jd"]
    pred_east, pred_north = predictor.displacement_arcsec(jd0, jd1)
    dot = float((east * pred_east + north * pred_north) / max(separation * np.hypot(pred_east, pred_north), 1e-12))
    observed_rate = separation / max(dt * 24.0 * 3600.0, 1e-12)
    predicted_rate = np.hypot(pred_east, pred_north) / max((jd1 - jd0) * 24.0 * 3600.0, 1e-12)
    rate_ratio = float(observed_rate / max(predicted_rate, 1e-12))
    mean_jd = (a["jd"] + b["jd"]) / 2.0
    mean_ra = mean_ra_pair(a["ra"], b["ra"])
    mean_dec = (a["dec"] + b["dec"]) / 2.0
    pred_ra, pred_dec, _ = predictor.position(mean_jd)
    pred_cos = np.cos(np.radians(pred_dec))
    residual = float(np.hypot(
        ((mean_ra - pred_ra + 180.0) % 360.0 - 180.0) * pred_cos * 3600.0,
        (mean_dec - pred_dec) * 3600.0,
    ))
    return {
        "dt_days": float(dt),
        "separation_arcsec": separation,
        "east_arcsec": float(east),
        "north_arcsec": float(north),
        "direction_dot": dot,
        "rate_ratio": rate_ratio,
        "residual_arcsec": residual,
        "mean_ra": float(mean_ra),
        "mean_dec": float(mean_dec),
        "mean_jd": float(mean_jd),
        "mean_mjd": float((a["mjd"] + b["mjd"]) / 2.0),
    }


def scan_moving_pairs(rows, predictor, max_dt_days=0.08, reference_rows=None):
    rows = filtered_rows(rows)
    nights = object_nights(filtered_rows(reference_rows) if reference_rows is not None else rows)
    grouped = defaultdict(list)
    for row in rows:
        grouped[row["night"]].append(row)
    candidates = []
    for night, group in grouped.items():
        group = sorted(group, key=lambda row: row["mjd"])
        for index, a in enumerate(group):
            for b in group[index + 1:]:
                if b["mjd"] - a["mjd"] < 0.004 or b["mjd"] - a["mjd"] > max_dt_days:
                    continue
                metrics = pair_metrics(a, b, predictor)
                if not 0.1 < metrics["separation_arcsec"] < 2.2:
                    continue
                static = len(nights[a["objID"]]) > 1 or len(nights[b["objID"]]) > 1
                min_qf = min(a["qf"], b["qf"])
                penalty = (
                    (1.0 - metrics["direction_dot"]) * 20.0
                    + abs(np.log(max(metrics["rate_ratio"], 1e-12))) * 10.0
                    + metrics["residual_arcsec"] / 100.0
                    + max(0.0, 0.8 - min_qf) * 5.0
                    + (20.0 if static else 0.0)
                )
                candidates.append({
                    "night": int(night),
                    "filter": int(a["filter"]),
                    "detections": [a, b],
                    "static": bool(static),
                    "score": float(penalty),
                    "mean_mag": float((a["mag"] + b["mag"]) / 2.0),
                    **metrics,
                })
    return sorted(candidates, key=lambda row: row["score"])


def wrap_ra_delta_deg(delta):
    return (float(delta) + 180.0) % 360.0 - 180.0


def unwrap_ra_series(values, reference=None):
    values = [float(value) for value in values]
    if reference is None:
        if not values:
            raise ValueError("cannot unwrap an empty RA series")
        reference = values[0]
    reference = float(reference)
    return reference, np.array([
        reference + wrap_ra_delta_deg(value - reference)
        for value in values
    ], dtype=float)


def mean_ra_pair(ra0, ra1):
    return (float(ra0) + 0.5 * wrap_ra_delta_deg(float(ra1) - float(ra0))) % 360.0


def row_position(row):
    return np.array([row["ra"], row["dec"]], dtype=float)


def fit_linear_track(points):
    times = np.array([row["mjd"] for row in points], dtype=float)
    center_time = float(np.mean(times))
    reference_ra, ra_unwrapped = unwrap_ra_series([row["ra"] for row in points])
    dec = np.array([row["dec"] for row in points], dtype=float)
    ra_slope, ra_mid_unwrapped = np.polyfit(times - center_time, ra_unwrapped, 1)
    dec_slope, dec_mid = np.polyfit(times - center_time, dec, 1)
    ra_mid = float(ra_mid_unwrapped) % 360.0
    residuals = []
    cos_dec = np.cos(np.radians(dec_mid))
    for row in points:
        pred_ra_unwrapped = ra_mid_unwrapped + ra_slope * (row["mjd"] - center_time)
        pred_ra = float(pred_ra_unwrapped) % 360.0
        pred_dec = dec_mid + dec_slope * (row["mjd"] - center_time)
        residuals.append(np.hypot(wrap_ra_delta_deg(row["ra"] - pred_ra) * cos_dec * 3600.0, (row["dec"] - pred_dec) * 3600.0))
    return {
        "points": points,
        "center_mjd": center_time,
        "center_jd": jd_from_mjd_tai(center_time),
        "ra": float(ra_mid),
        "dec": float(dec_mid),
        "dra_deg_day": float(ra_slope),
        "ddec_deg_day": float(dec_slope),
        "rms_arcsec": float(np.sqrt(np.mean(np.array(residuals) ** 2))),
        "max_residual_arcsec": float(np.max(residuals)),
        "mean_mag": float(np.mean([row["mag"] for row in points])),
        "position_sigma_arcsec": float(max(0.08, np.mean([max(row["ra_err"], row["dec_err"]) for row in points]))),
    }


def grow_track(seed, rows, match_radius_arcsec=0.4):
    night = seed["night"]
    candidates = [
        row for row in filtered_rows(rows)
        if row["night"] == night
    ]
    points = list(seed["detections"])
    for _ in range(4):
        track = fit_linear_track(points)
        matched = []
        by_time = defaultdict(list)
        cos_dec = np.cos(np.radians(track["dec"]))
        for row in candidates:
            pred_ra = track["ra"] + track["dra_deg_day"] * (row["mjd"] - track["center_mjd"])
            pred_dec = track["dec"] + track["ddec_deg_day"] * (row["mjd"] - track["center_mjd"])
            distance = np.hypot(wrap_ra_delta_deg(row["ra"] - pred_ra) * cos_dec * 3600.0, (row["dec"] - pred_dec) * 3600.0)
            if distance <= match_radius_arcsec:
                by_time[round(row["mjd"], 7)].append((distance, row))
        for time_key in sorted(by_time):
            matched.append(min(by_time[time_key], key=lambda item: item[0])[1])
        if {row["detectID"] for row in matched} == {row["detectID"] for row in points}:
            break
        points = matched
    return fit_linear_track(points)


def track_rate_noise_sigma(track):
    points = track.get("detections", track.get("points", []))
    times = [row["mjd"] for row in points]
    baseline = max(times) - min(times) if len(times) >= 2 else 0.01
    return (
        np.sqrt(2.0) * float(track["position_sigma_arcsec"]) / 3600.0 / max(baseline, 1e-6)
    )


def track_direction_metrics(track, predictor):
    times = [row["mjd"] for row in track["points"]]
    jd0 = jd_from_mjd_tai(min(times))
    jd1 = jd_from_mjd_tai(max(times))
    if jd1 <= jd0:
        jd0 = track["center_jd"] - 0.005
        jd1 = track["center_jd"] + 0.005
    pred_east, pred_north = predictor.displacement_arcsec(jd0, jd1)
    dt = jd1 - jd0
    cos_dec = np.cos(np.radians(track["dec"]))
    east = track["dra_deg_day"] * cos_dec * dt * 3600.0
    north = track["ddec_deg_day"] * dt * 3600.0
    observed_length = float(np.hypot(east, north))
    predicted_length = float(np.hypot(pred_east, pred_north))
    dot = float((east * pred_east + north * pred_north) / max(observed_length * predicted_length, 1e-12))
    ratio = float(observed_length / max(predicted_length, 1e-12))
    pred_ra, pred_dec, _ = predictor.position(track["center_jd"])
    pred_cos = np.cos(np.radians(pred_dec))
    residual = float(np.hypot(
        ((track["ra"] - pred_ra + 180.0) % 360.0 - 180.0) * pred_cos * 3600.0,
        (track["dec"] - pred_dec) * 3600.0,
    ))
    observed_east_rate = track["dra_deg_day"] * cos_dec
    observed_north_rate = track["ddec_deg_day"]
    predicted_east_rate = pred_east / 3600.0 / dt
    predicted_north_rate = pred_north / 3600.0 / dt
    noise_sigma = float(track_rate_noise_sigma(track))
    east_sigma = float((observed_east_rate - predicted_east_rate) / max(noise_sigma, 1e-12))
    north_sigma = float((observed_north_rate - predicted_north_rate) / max(noise_sigma, 1e-12))
    return {
        "direction_dot": dot,
        "rate_ratio": ratio,
        "residual_arcsec": residual,
        "rate_noise_sigma_deg_day": noise_sigma,
        "east_rate_residual_sigma": east_sigma,
        "north_rate_residual_sigma": north_sigma,
        "rate_chi2": float(east_sigma**2 + north_sigma**2),
    }


def haleakala_observer_fields(jd, rate_half_step_day=None):
    position, velocity = topocentric_observer_state_ecliptic(jd, *HALEAKALA_COORDINATES)
    fields = {
        "observer_position_ecliptic_au": tuple(float(x) for x in position),
        "observer_velocity_ecliptic_au_day": tuple(float(x) for x in velocity),
    }
    if rate_half_step_day is not None:
        fields["rate_half_step_day"] = float(rate_half_step_day)
        for prefix, offset in (("minus", -float(rate_half_step_day)), ("plus", float(rate_half_step_day))):
            endpoint_position, endpoint_velocity = topocentric_observer_state_ecliptic(
                float(jd) + offset, *HALEAKALA_COORDINATES
            )
            fields[f"observer_rate_{prefix}_position_ecliptic_au"] = tuple(float(x) for x in endpoint_position)
            fields[f"observer_rate_{prefix}_velocity_ecliptic_au_day"] = tuple(float(x) for x in endpoint_velocity)
    return fields


def track_observation(track, rate_sigma):
    noise_sigma = track_rate_noise_sigma(track)
    jd = float(track["center_jd"])
    half_step = float(track.get("baseline_days", 0.1)) / 2.0
    return SkyObservation(
        f"ps1-{Time(track['center_mjd'], format='mjd').iso[:10]}",
        jd,
        float(track["ra"]),
        float(track["dec"]),
        float(track["dra_deg_day"]),
        float(track["ddec_deg_day"]),
        position_sigma_arcsec=float(track["position_sigma_arcsec"]),
        rate_sigma_deg_day=float(max(rate_sigma, noise_sigma)),
        **haleakala_observer_fields(jd, half_step),
    )


def choose_anchor(candidates):
    for row in candidates:
        if row["static"]:
            continue
        if row["direction_dot"] < 0.7 or not 0.8 < row["rate_ratio"] < 1.25:
            continue
        return row
    return None


def followup_seeds(candidates, max_seeds=None):
    count = 0
    for row in candidates:
        if row["static"]:
            continue
        if row["direction_dot"] < 0.7 or not 0.4 < row["rate_ratio"] < 2.5:
            continue
        yield row
        count += 1
        if max_seeds is not None and count >= max_seeds:
            return


def choose_followup_seed(candidates):
    return next(followup_seeds(candidates), None)


def assess_seed_track(seed, rows, predictor, residual_limit_arcsec):
    track = grow_track(seed, rows)
    metrics = track_direction_metrics(track, predictor)
    baseline = max(row["mjd"] for row in track["points"]) - min(row["mjd"] for row in track["points"])
    mean_qf = float(np.mean([row["qf"] for row in track["points"]]))
    well_sampled_track = len(track["points"]) >= 3 and baseline > 0.03 and track["rms_arcsec"] < 0.15
    high_quality_pair = len(track["points"]) >= 2 and mean_qf >= 0.8 and track["rms_arcsec"] < 0.25
    accepted = (
        (well_sampled_track or high_quality_pair)
        and metrics["direction_dot"] > 0.7
        and 0.5 < metrics["rate_ratio"] < 2.0
        and metrics["rate_chi2"] < 9.0
        and metrics["residual_arcsec"] < residual_limit_arcsec
    )
    return {
        "accepted": bool(accepted),
        "reason": "accepted" if accepted else "moving sequence failed orbit-position, direction, rate, or linearity cuts",
        "well_sampled_track": bool(well_sampled_track),
        "high_quality_pair": bool(high_quality_pair),
        "seed_score": seed["score"],
        "track": {
            "center_mjd": track["center_mjd"],
            "center_jd": track["center_jd"],
            "ra": track["ra"],
            "dec": track["dec"],
            "dra_deg_day": track["dra_deg_day"],
            "ddec_deg_day": track["ddec_deg_day"],
            "rms_arcsec": track["rms_arcsec"],
            "mean_mag": track["mean_mag"],
            "position_sigma_arcsec": track["position_sigma_arcsec"],
            "mean_qf": mean_qf,
            "baseline_days": float(baseline),
            "detections": [
                {
                    "detectID": row["detectID"],
                    "objID": row["objID"],
                    "mjd": row["mjd"],
                    "ra": row["ra"],
                    "dec": row["dec"],
                    "mag": row["mag"],
                    "filter": row["filter"],
                    "qf": row["qf"],
                }
                for row in track["points"]
            ],
        },
        **metrics,
    }


def track_priority(result):
    track = result["track"]
    return (
        int(result["well_sampled_track"]),
        len(track["detections"]),
        float(track["baseline_days"]),
        -float(track["rms_arcsec"]),
        float(result["direction_dot"]),
        -abs(np.log(max(float(result["rate_ratio"]), 1e-12))),
        -float(result["rate_chi2"]),
        -float(result["residual_arcsec"]),
    )


def validate_night(rows, predictor, residual_limit_arcsec=60.0, reference_rows=None, night=None, max_seeds=10):
    if night is not None:
        rows = [row for row in rows if row["night"] == int(night)]
    candidates = scan_moving_pairs(rows, predictor, reference_rows=reference_rows)
    seeds = list(followup_seeds(candidates, max_seeds=max_seeds))
    if not seeds:
        return {"accepted": False, "reason": "no non-recurring within-night moving pair consistent with the predicted direction and rate"}
    assessments = [
        assess_seed_track(seed, rows, predictor, residual_limit_arcsec)
        for seed in seeds
    ]
    accepted = [row for row in assessments if row["accepted"]]
    if accepted:
        return max(accepted, key=track_priority)
    return assessments[0]

def observation_from_pair(pair, label_prefix="ps1-anchor"):
    a, b = pair["detections"]
    dt = b["mjd"] - a["mjd"]
    jd = float(pair["mean_jd"])
    return SkyObservation(
        f"{label_prefix}-{Time(pair['mean_mjd'], format='mjd').iso[:10]}",
        jd,
        float(pair["mean_ra"]),
        float(pair["mean_dec"]),
        float((b["ra"] - a["ra"]) / dt),
        float((b["dec"] - a["dec"]) / dt),
        position_sigma_arcsec=float(max(0.2, np.mean([max(a["ra_err"], a["dec_err"]), max(b["ra_err"], b["dec_err"])]))),
        rate_sigma_deg_day=float(max(0.002, np.sqrt(2.0) * max(0.2, np.mean([max(a["ra_err"], a["dec_err"]), max(b["ra_err"], b["dec_err"])])) / 3600.0 / max(dt, 1e-6))),
        **haleakala_observer_fields(jd, dt / 2.0),
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--posterior", type=Path, default=Path("orbit-posterior-metrics.json"))
    parser.add_argument("--cache-dir", type=Path, default=Path("ps1-cache"))
    parser.add_argument("--anchor-start-mjd", type=float, default=55197.0)
    parser.add_argument("--anchor-end-mjd", type=float, default=55600.0)
    parser.add_argument("--anchor-radius-deg", type=float, default=0.1)
    parser.add_argument("--anchor-offset-days", type=float, nargs="+", default=[-21.0])
    parser.add_argument("--followup-radius-deg", type=float, default=0.025)
    parser.add_argument("--residual-limit-arcsec", type=float, default=60.0)
    parser.add_argument("--max-followup-nights", type=int, default=40)
    parser.add_argument("--cache-only", action="store_true")
    parser.add_argument("--tess-observations-json", type=Path, default=None)
    parser.add_argument("--out", type=Path, default=Path("ps1-validation-metrics.json"))
    args = parser.parse_args()

    posterior = json.loads(args.posterior.read_text(encoding="utf-8"))
    if "planetary_state_least_squares" in posterior:
        initial_state = posterior["planetary_state_least_squares"]["initial_state_ecliptic"]
    else:
        initial_state = posterior["least_squares_fit"]["initial_state_ecliptic"]
    start_jd = jd_from_mjd_tai(args.anchor_start_mjd)
    end_jd = jd_from_mjd_tai(args.anchor_end_mjd)
    opposition_jd, opposition_dot = find_opposition_jd(initial_state, start_jd, end_jd, step_days=1.0)
    opposition_mjd = float(Time(opposition_jd, format="jd", scale="tdb").utc.mjd)
    anchor_queries = []
    anchor_rows = []
    for offset_days in args.anchor_offset_days:
        query_jd = opposition_jd + float(offset_days)
        initial_predictor = OrbitPredictor(initial_state, [query_jd], margin_days=2.0)
        query_ra, query_dec, _ = initial_predictor.position(query_jd)
        rows, cache_path, source = query_cone(
            query_ra,
            query_dec,
            args.anchor_radius_deg,
            args.cache_dir,
            cache_only=args.cache_only,
        )
        anchor_queries.append({
            "offset_days": float(offset_days),
            "ra_deg": query_ra,
            "dec_deg": query_dec,
            "radius_deg": args.anchor_radius_deg,
            "rows": len(rows),
            "source": source,
            "cache": cache_path,
        })
        anchor_rows.extend(rows)
    anchor_rows = unique_rows(anchor_rows)
    anchor_ra = float(np.mean([row["ra_deg"] for row in anchor_queries]))
    anchor_dec = float(np.mean([row["dec_deg"] for row in anchor_queries]))
    anchor_cache = ",".join(row["cache"] for row in anchor_queries)
    anchor_source = ",".join(sorted({row["source"] for row in anchor_queries}))
    broad_jds = [row["jd"] for row in anchor_rows] or [opposition_jd]
    initial_predictor = OrbitPredictor(initial_state, broad_jds, margin_days=2.0)
    anchor_candidates = scan_moving_pairs(anchor_rows, initial_predictor)
    anchor = choose_anchor(anchor_candidates)
    if anchor is None:
        raise RuntimeError("no acceptable PS1 moving-pair anchor in the posterior opposition cone")

    search_tess_observations = load_refined_observations([
        ("s19", "blind-curve-metrics-exact-s19.json", "curve-refine-exact-s19.json"),
        ("s59", "blind-curve-metrics-exact-s59.json", "curve-refine-exact-s59.json"),
        ("s73", "blind-curve-metrics-exact-s73.json", "curve-refine-exact-s73.json"),
    ])
    if args.tess_observations_json is not None:
        fit_tess_observations = [
            SkyObservation(**row)
            for row in json.loads(args.tess_observations_json.read_text(encoding="utf-8"))
        ]
    else:
        fit_tess_observations = search_tess_observations
    # Keep archive discovery frozen to the original compressed TESS astrometry.
    # Image-level measurements are substituted only after the archival tracks
    # have been selected, avoiding iterative search/refit circularity.
    tess_observations = search_tess_observations
    anchor_observation = observation_from_pair(anchor)
    first_joint_observations = sorted([anchor_observation, *tess_observations], key=lambda row: row.jd)
    first_fit, first_parameters = fit_orbit_parameters(
        first_joint_observations,
        [55.0, 55.0, 0.0, 0.0, 0.0, 0.0],
        offset_bound_arcsec=30.0,
        position_sigma_arcsec=10.5,
    )

    field_nights = sorted({row["night"] for row in anchor_rows if row["night"] > anchor["night"] + 30})
    field_nights = field_nights[:args.max_followup_nights]
    followup = {}
    all_followup_rows = []
    query_rows = []
    for night in field_nights:
        approximate_jd = jd_from_mjd_tai(night + 0.5)
        follow_predictor = OrbitPredictor(first_fit["initial_state_ecliptic"], [approximate_jd], margin_days=2.0)
        ra, dec, _ = follow_predictor.position(approximate_jd)
        rows, cache_path, source = query_cone(
            ra,
            dec,
            args.followup_radius_deg,
            args.cache_dir,
            cache_only=args.cache_only,
        )
        query_rows.append({"night": int(night), "ra": ra, "dec": dec, "rows": len(rows), "source": source, "cache": cache_path})
        if not rows:
            followup[str(night)] = {"accepted": False, "reason": "missing cached or downloadable cone data"}
            continue
        rows = unique_rows(rows)
        all_followup_rows.extend(rows)
        night_rows_for_predictor = [row for row in rows if row["night"] == int(night)]
        if not night_rows_for_predictor:
            followup[str(night)] = {"accepted": False, "reason": "no catalog detections on this night inside the predicted cone"}
            continue
        predictor = OrbitPredictor(first_fit["initial_state_ecliptic"], [row["jd"] for row in night_rows_for_predictor], margin_days=2.0)
        followup[str(night)] = validate_night(rows, predictor, residual_limit_arcsec=args.residual_limit_arcsec, reference_rows=rows, night=night)

    accepted_tracks = [row for row in followup.values() if row.get("accepted")]
    strong_tracks = [row for row in accepted_tracks if row.get("well_sampled_track")]
    # Multi-point, hour-scale tracks are much harder to imitate in this crowded
    # field than a single close pair.  When present, use only those tracks plus
    # the anchor in the orbit fit, then score pair-only nights as held-out
    # associations instead of letting them distort the orbit.
    orbit_tracks = strong_tracks or accepted_tracks
    orbit_track_observations = [
        track_observation(row["track"], rate_sigma=0.0015)
        for row in orbit_tracks
    ]
    final_observations = sorted([anchor_observation, *orbit_track_observations, *fit_tess_observations], key=lambda row: row.jd)
    final_fit, final_parameters = fit_orbit_parameters(
        final_observations,
        [55.0, 55.0, 0.0, 0.0, 0.0, 0.0],
        offset_bound_arcsec=30.0,
        position_sigma_arcsec=10.5,
    )
    planetary_state_fit, planetary_state_vector = fit_state_orbit(
        final_observations,
        final_fit["initial_state_ecliptic"],
        position_sigma_arcsec=10.5,
        planetary=True,
        max_nfev=150,
    )

    heldout_pair_assessments = {}
    if strong_tracks:
        pair_rows = [row for row in accepted_tracks if not row.get("well_sampled_track")]
        if pair_rows:
            final_predictor = OrbitPredictor(
                planetary_state_fit["initial_state_ecliptic"],
                [row["track"]["center_jd"] for row in pair_rows],
                margin_days=2.0,
                planetary=True,
            )
            for night_key, row in followup.items():
                if not row.get("accepted") or row.get("well_sampled_track"):
                    continue
                track = {**row["track"], "points": row["track"]["detections"]}
                heldout_pair_assessments[night_key] = track_direction_metrics(track, final_predictor)

    output = {
        "schema": "tno2-ps1-validation-v2-lineage",
        "mode": "posterior-guided Pan-STARRS moving-detection validation",
        "opposition": {"jd": opposition_jd, "mjd_utc_approx": opposition_mjd, "alignment_dot": opposition_dot},
        "anchor_query": {"ra_deg": anchor_ra, "dec_deg": anchor_dec, "radius_deg": args.anchor_radius_deg, "rows": len(anchor_rows), "source": anchor_source, "cache": anchor_cache},
        "anchor": {
            key: value for key, value in anchor.items()
            if key != "detections"
        },
        "anchor_detections": [
            {key: row[key] for key in ["detectID", "objID", "mjd", "ra", "dec", "mag", "filter", "qf"]}
            for row in anchor["detections"]
        ],
        "anchor_candidates_top5": [
            {
                key: row[key]
                for key in [
                    "night", "filter", "static", "score", "direction_dot", "rate_ratio",
                    "residual_arcsec", "separation_arcsec", "mean_ra", "mean_dec", "mean_mag",
                ]
            }
            for row in anchor_candidates[:5]
        ],
        "first_joint_fit": first_fit,
        "followup_queries": query_rows,
        "followup_nights": followup,
        "moving_track_count": len(accepted_tracks),
        "moving_track_nights": sorted(int(key) for key, row in followup.items() if row.get("accepted")),
        "accepted_followup_count": len(orbit_tracks),
        "accepted_followup_nights": sorted(int(row["track"]["center_mjd"]) for row in orbit_tracks),
        "heldout_pair_assessments": heldout_pair_assessments,
        "heldout_pair_note": "Pair-only moving candidates are not used in the orbit fit. Their offsets are diagnostics of the crowded-field false-match problem, not calibrated accept/reject decisions.",
        "final_joint_fit": final_fit,
        "final_planetary_state_fit": planetary_state_fit,
        "input_observations": [dict(row.__dict__) for row in final_observations],
        "uncertainty_model": {
            "tess_position_sigma_arcsec": 10.5,
            "tess_rate_sigma_deg_day": 5e-4,
            "ps1_position_sigma_arcsec": "per-night catalog astrometric error with a 0.15-0.2 arcsec floor",
            "ps1_rate_sigma_deg_day": "catalog-position noise propagated over each within-night baseline, with a 0.0015-0.002 deg/day floor",
        },
        "final_parameter_values": dict(zip([
            "rho1_au", "rho2_au", "east1_offset_arcsec", "north1_offset_arcsec", "east2_offset_arcsec", "north2_offset_arcsec"
        ], [float(x) for x in final_parameters])),
        "limitations": [
            "The orbit-chain initialization is two-body plus light-time; a Cartesian state refinement includes planetary perturbations, but the posterior itself remains astrometric rather than a full image-likelihood posterior.",
            "PS1 catalog astrometry is compressed to one linear moving track per night before orbit fitting; hour-scale multi-point tracks constrain the orbit, while pair-only nights are treated as held-out associations when such tracks exist.",
            "The initial broad cone is centered on a TESS-posterior opposition prediction, not on a published TNO-2 position.",
            "The default opposition-season anchor grid is a benchmark-scale validation search, not a full-sky archival survey.",
            "PS1 cone centers currently use the least-squares orbit rather than marginalizing over the full posterior cloud.",
        ],
    }
    args.out.write_text(json.dumps(json_ready(output), separators=(",", ":"), allow_nan=False) + "\n", encoding="utf-8")
    print(json.dumps(json_ready({
        "anchor_night": anchor["night"],
        "anchor_score": anchor["score"],
        "anchor_residual_arcsec": anchor["residual_arcsec"],
        "accepted_followup_nights": output["accepted_followup_nights"],
        "final_elements": final_fit["elements"],
        "final_chi2": final_fit["chi2"],
        "final_planetary_elements": planetary_state_fit["elements"],
        "final_planetary_chi2": planetary_state_fit["chi2"],
    }), separators=(",", ":"), allow_nan=False), flush=True)


if __name__ == "__main__":
    main()
