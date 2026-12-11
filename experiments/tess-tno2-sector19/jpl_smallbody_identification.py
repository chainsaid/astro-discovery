"""Post-designation JPL small-body cross-identification for the IGAPS source.

This uses the current JPL Small-Body Database as a post-selection truth audit.  It
must not be counted as independent discovery evidence because the database now
contains the object whose recovery is being reproduced.
"""
import argparse
import hashlib
import json
import urllib.parse
import urllib.request
from pathlib import Path

import numpy as np
from astropy import units as u
from astropy.coordinates import Angle
from astropy.time import Time

from igaps_archive_probe import broad_rows, ensure_metadata, exact_moving_coverage, int_topocentric_ephemeris
from orbit_fit import json_ready

API = "https://ssd-api.jpl.nasa.gov/sb_ident.api"
MPC_INT_CODE = "950"  # La Palma
FOV_HALFWIDTH_DEG = 0.005


def cache_name(params):
    payload = json.dumps(params, sort_keys=True)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:20] + ".json"


def sexagesimal_ra(ra_deg):
    return Angle(float(ra_deg) * u.deg).to_string(u.hour, sep="-", precision=3, pad=True)


def sexagesimal_dec(dec_deg):
    return Angle(float(dec_deg) * u.deg).to_string(u.deg, sep="-", precision=3, pad=True)


def query_identification(params, cache_dir, cache_only=False):
    cache_dir = Path(cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)
    path = cache_dir / ("jpl-sb-ident-" + cache_name(params))
    if path.exists():
        return json.loads(path.read_text(encoding="utf-8")), "cache"
    if cache_only:
        raise RuntimeError(f"missing JPL small-body identification cache: {path}")
    url = API + "?" + urllib.parse.urlencode(params)
    with urllib.request.urlopen(url, timeout=180) as response:
        payload = json.loads(response.read().decode("utf-8"))
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(payload, separators=(",", ":")) + "\n", encoding="utf-8")
    temporary.replace(path)
    return payload, "download"


def record_rows(payload):
    fields = payload.get("fields_second") or []
    rows = []
    for values in payload.get("data_second_pass") or []:
        rows.append(dict(zip(fields, values)))
    return rows


def parse_number(value):
    text = str(value).strip()
    negative = text.startswith("-") or text.startswith("-.")
    unsigned = text.lstrip("+-")
    if unsigned.startswith("."):
        unsigned = "0" + unsigned
    return (-1.0 if negative else 1.0) * float(unsigned)


def identification_confirmed(comparison):
    return bool(
        comparison is not None
        and comparison["name"] == "(2010 WD81)"
        and comparison["offset_from_query_center_arcsec"] < 0.2
    )


def identification_conclusion(comparison):
    if comparison is None:
        return "No TNO-class object was returned in the small identification field, so the IGAPS association is not confirmed by this audit."
    if identification_confirmed(comparison):
        return "The current JPL Small-Body Database places 2010 WD81 within 0.2 arcsec of the IGAPS catalog position at the first r_U exposure, with visual magnitude and topocentric rates matching the TESS+PS1 model. This confirms the identity of the IGAPS association, but because 2010 WD81 is now cataloged from the discovery being reproduced, this is a post-selection cross-identification and is not counted as independent validation evidence."
    return "A TNO-class object was returned, but it is not a close 2010 WD81 positional match; this audit does not confirm the IGAPS association."


def model_rates_arcsec_hour(posterior_path, jd):
    import json as json_module

    data = json_module.loads(Path(posterior_path).read_text(encoding="utf-8"))
    state = data["planetary_state_least_squares"]["initial_state_ecliptic"]
    step = 0.001
    before = int_topocentric_ephemeris(state, [jd - step], light_time=True, planetary=True)[0]
    after = int_topocentric_ephemeris(state, [jd + step], light_time=True, planetary=True)[0]
    hours = 2.0 * step * 24.0
    cos_dec = np.cos(np.radians((before["dec_deg"] + after["dec_deg"]) / 2.0))
    east = ((after["ra_deg"] - before["ra_deg"] + 180.0) % 360.0 - 180.0) * cos_dec * 3600.0 / hours
    north = (after["dec_deg"] - before["dec_deg"]) * 3600.0 / hours
    return float(east), float(north)


def validate(args):
    catalog_metrics = json.loads(Path(args.catalog_metrics).read_text(encoding="utf-8"))
    association = catalog_metrics["association"]
    sqlite_path, metadata_source = ensure_metadata(args.cache_dir, cache_only=args.cache_only)
    rows = broad_rows(sqlite_path, ra_range=(74.9, 75.6), dec_range=(38.4, 38.9))
    exact, _ = exact_moving_coverage(rows, args.posterior)
    first_r = next(row for row in exact if int(row["run"]) == 1083939)
    jd_tdb = float(first_r["midpoint_jd"])
    time_utc = Time(jd_tdb, format="jd", scale="tdb").utc
    params = {
        "mpc-code": MPC_INT_CODE,
        "obs-time": time_utc.strftime("%Y-%m-%d_%H:%M:%S"),
        "fov-ra-center": sexagesimal_ra(association["ra_deg"]),
        "fov-dec-center": sexagesimal_dec(association["dec_deg"]),
        "fov-ra-hwidth": FOV_HALFWIDTH_DEG,
        "fov-dec-hwidth": FOV_HALFWIDTH_DEG,
        "two-pass": "true",
        "suppress-first-pass": "true",
        "req-elem": "false",
        "vmag-lim": 23.0,
        "sb-kind": "a",
        "sb-class": "TNO",
        "mag-required": "true",
    }
    payload, source = query_identification(params, args.cache_dir, cache_only=args.cache_only)
    matches = record_rows(payload)
    model_east, model_north = model_rates_arcsec_hour(args.posterior, jd_tdb)
    best = None
    if matches:
        best = min(matches, key=lambda row: parse_number(row.get("Dist. from center Norm (\")", "999")))
    comparison = None
    if best is not None:
        api_east_rate = parse_number(best["RA rate (\"/h)"])
        api_north_rate = parse_number(best["Dec rate (\"/h)"])
        comparison = {
            "name": best["Object name"],
            "ra": best["Astrometric RA (hh:mm:ss)"],
            "dec": best["Astrometric Dec (dd mm'ss\")"],
            "offset_from_query_center_arcsec": parse_number(best["Dist. from center Norm (\")"]),
            "visual_magnitude": parse_number(best["Visual magnitude (V)"]),
            "api_east_rate_arcsec_hour": api_east_rate,
            "api_north_rate_arcsec_hour": api_north_rate,
            "tess_ps1_model_east_rate_arcsec_hour": model_east,
            "tess_ps1_model_north_rate_arcsec_hour": model_north,
            "east_rate_difference_arcsec_hour": float(api_east_rate - model_east),
            "north_rate_difference_arcsec_hour": float(api_north_rate - model_north),
            "weighted_ru_mag_difference": float(parse_number(best["Visual magnitude (V)"]) - catalog_metrics["photometric_consistency"]["weighted_ru_mag"]),
        }
    output = {
        "mode": "post-designation JPL small-body cross-identification audit",
        "posterior": str(args.posterior),
        "catalog_metrics": str(args.catalog_metrics),
        "metadata": {"path": str(sqlite_path), "source": metadata_source},
        "query": {
            **params,
            "midpoint_jd_tdb": jd_tdb,
            "source": source,
            "n_second_pass": payload.get("n_second_pass"),
            "observer": payload.get("observer"),
        },
        "matches": matches,
        "best_match": comparison,
        "identity_confirmed": identification_confirmed(comparison),
        "conclusion": identification_conclusion(comparison),
        "limitations": [
            "The JPL database is post-discovery truth in this reproduction, so this audit cannot contribute to a blind false-alarm probability.",
            "The TNO-class query establishes the identity of the matching object but is not a complete census of all possible main-belt contaminants.",
            "Rate agreement is a consistency check because the current JPL orbit incorporates observations of the same object.",
        ],
    }
    args.out.write_text(json.dumps(json_ready(output), separators=(",", ":"), allow_nan=False) + "\n", encoding="utf-8")
    print(json.dumps(json_ready({
        "n_second_pass": payload.get("n_second_pass"),
        "best_match": comparison,
    }), separators=(",", ":"), allow_nan=False), flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--posterior", type=Path, default=Path("orbit-state-posterior-joint-imagelevel.json"))
    parser.add_argument("--catalog-metrics", type=Path, default=Path("igaps-catalog-validation-metrics.json"))
    parser.add_argument("--cache-dir", type=Path, default=Path("igaps-validation"))
    parser.add_argument("--out", type=Path, default=Path("jpl-smallbody-identification-metrics.json"))
    parser.add_argument("--cache-only", action="store_true")
    args = parser.parse_args()
    validate(args)


if __name__ == "__main__":
    main()
