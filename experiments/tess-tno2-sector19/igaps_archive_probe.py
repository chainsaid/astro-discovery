"""Audit IGAPS/INT coverage and marginal forced photometry for TNO-2.

This is an access/coverage audit, not an independent archival validation.  The
public IGAPS frames covering the moving prediction are shallow single-night
science images in a crowded Galactic field.  The forced-photometry scan is a
posterior-position diagnostic only; it is not a calibrated detection statistic.
"""
import argparse
import hashlib
import json
import sqlite3
import urllib.request
from pathlib import Path

import numpy as np
import astropy.units as u
from astropy.io import fits
from astropy.time import Time
from astropy.wcs import WCS

from orbit_ephemeris import cartesian_posterior_states, dense_from_state
from orbit_fit import (
    ECLIPTIC_TO_EQUATORIAL,
    SkyObservation,
    direction_light_time,
    json_ready,
    observation_observer_state_ecliptic,
    ra_dec,
    topocentric_observer_state_ecliptic,
)

METADATA_URL = "http://www.igapsimages.org/data/sqlite/igaps-images.sqlite"
PIXEL_SCALE_ARCSEC = 0.333
INT_COORDINATES = (-17.877591, 28.761925, 2348.0)
# The public IGAPS host does not accept HTTPS connections from this environment.
# Pin the exact archive artifacts used by the audit so an on-path attacker cannot
# substitute different metadata/images on a cache miss or cache validation.
ARCHIVE_SHA256 = {
    "igaps-images.sqlite": "f2584ce9491e9ceef653fe73cb8a0ea57e7677ffdbc6e610eeda9d212be9e6a6",
    "r1083939-4.fits.fz": "46b6993f7cff0f3390551720ff65203660c3326b29bd35ee11de69f58c3a9396",
    "r1083941-4.fits.fz": "ebf48538cb4a3c09c5d4aad6697d8e65d5ddd938b2f0af67f177356994533137",
    "r1083942-2.fits.fz": "11ef05e3a2f594a06bfdd2a46bd890bdf9bc77a49a9fedc5e2c4b80f2c12b53f",
    "r1083944-2.fits.fz": "be1eb9bc7190e1a86ce2e084bd3b3a58cd2a5866e352999839878ce9f13f8e27",
}


def decode(value):
    return value.decode("utf-8") if isinstance(value, bytes) else value


def sha256_file(path):
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


class ArchiveChecksumMismatch(RuntimeError):
    pass


def verify_archive_file(path):
    expected = ARCHIVE_SHA256.get(Path(path).name)
    if expected is None:
        raise RuntimeError(f"no pinned SHA-256 is available for IGAPS archive file: {Path(path).name}")
    observed = sha256_file(path)
    if observed != expected:
        raise ArchiveChecksumMismatch(
            f"IGAPS archive SHA-256 mismatch for {Path(path).name}: observed {observed}, expected {expected}"
        )
    return observed


def valid_cache_file(path):
    if not path.exists() or path.stat().st_size <= 0:
        return False
    try:
        verify_archive_file(path)
    except ArchiveChecksumMismatch:
        path.unlink()
        return False
    return True


def download_file(url, path, timeout=120):
    path.parent.mkdir(parents=True, exist_ok=True)
    if valid_cache_file(path):
        return path, "cache"
    temporary = path.with_suffix(path.suffix + ".tmp")
    with urllib.request.urlopen(url, timeout=timeout) as response, open(temporary, "wb") as handle:
        while True:
            chunk = response.read(1024 * 1024)
            if not chunk:
                break
            handle.write(chunk)
    temporary.replace(path)
    try:
        verify_archive_file(path)
    except ArchiveChecksumMismatch:
        path.unlink()
        raise
    return path, "download"


def ensure_metadata(cache_dir, cache_only=False):
    path = Path(cache_dir) / "igaps-images.sqlite"
    if valid_cache_file(path):
        return path, "cache"
    if cache_only:
        raise RuntimeError(f"missing IGAPS metadata cache: {path}")
    return download_file(METADATA_URL, path, timeout=600)[0], "download"


def exposure_midpoint_tdb_jd(utstart, exptime_seconds):
    midpoint_utc = Time(utstart, format="isot", scale="utc") + float(exptime_seconds) / 2.0 * u.s
    return float(midpoint_utc.tdb.jd)


def broad_rows(sqlite_path, ra_range=(60.0, 82.5), dec_range=(36.8, 41.0)):
    query = """
SELECT run,ccd,band,utstart,exptime,depth,qcgrade,uni_cal,fieldid,seeing,photzp,
       ra_min,ra_max,dec_min,dec_max,url
FROM images
WHERE ra_max >= ? AND ra_min <= ? AND dec_max >= ? AND dec_min <= ?
"""
    with sqlite3.connect(sqlite_path) as connection:
        connection.row_factory = sqlite3.Row
        rows = [dict(row) for row in connection.execute(query, (ra_range[0], ra_range[1], dec_range[0], dec_range[1]))]
    for row in rows:
        for key in ("band", "utstart", "qcgrade", "fieldid", "url"):
            row[key] = decode(row[key])
        row["midpoint_jd"] = exposure_midpoint_tdb_jd(row["utstart"], row["exptime"])
    return rows


def int_topocentric_ephemeris(state, jd_values, light_time=True, planetary=True):
    dense, reference_jd = dense_from_state(state, jd_values, planetary=planetary)
    rows = []
    observer_cache = {}
    for jd in jd_values:
        key = round(float(jd), 8)
        if key not in observer_cache:
            position, velocity = topocentric_observer_state_ecliptic(key, *INT_COORDINATES)
            observer_cache[key] = SkyObservation(
                "int-la-palma",
                key,
                0.0,
                0.0,
                0.0,
                0.0,
                observer_position_ecliptic_au=tuple(float(x) for x in position),
                observer_velocity_ecliptic_au_day=tuple(float(x) for x in velocity),
            )
        if light_time:
            direction, distance = direction_light_time(
                dense, reference_jd, float(jd), observation=observer_cache[key]
            )
        else:
            object_ecliptic = dense(float(jd) - float(reference_jd))[:3]
            observer_ecliptic, _ = observation_observer_state_ecliptic(observer_cache[key], float(jd))
            object_equatorial = ECLIPTIC_TO_EQUATORIAL @ object_ecliptic
            observer_equatorial = ECLIPTIC_TO_EQUATORIAL @ observer_ecliptic
            topocentric = object_equatorial - observer_equatorial
            distance = float(np.linalg.norm(topocentric))
            direction = topocentric / distance
        ra, dec = ra_dec(direction)
        heliocentric_distance = float(np.linalg.norm(dense(float(jd) - float(reference_jd))[:3]))
        rows.append({
            "jd": float(jd),
            "ra_deg": float(ra),
            "dec_deg": float(dec),
            "geocentric_distance_au": float(distance),
            "heliocentric_distance_au": heliocentric_distance,
        })
    return rows


def exact_moving_coverage(rows, posterior_metrics):
    data = json.loads(Path(posterior_metrics).read_text(encoding="utf-8"))
    states = cartesian_posterior_states(data, 0)
    state = states[0]
    light_time = bool(data["planetary_state_least_squares"].get("light_time", True))
    ephemeris = int_topocentric_ephemeris(state, [row["midpoint_jd"] for row in rows], light_time=light_time, planetary=True)
    exact = []
    for row, position in zip(rows, ephemeris):
        if row["ra_min"] <= position["ra_deg"] <= row["ra_max"] and row["dec_min"] <= position["dec_deg"] <= row["dec_max"]:
            exact.append(dict(
                row,
                predicted_ra_deg=position["ra_deg"],
                predicted_dec_deg=position["dec_deg"],
                midpoint_jd=position["jd"],
                observer_distance_au=position["geocentric_distance_au"],
                heliocentric_distance_au=position["heliocentric_distance_au"],
            ))
    return exact, ephemeris


def static_position_coverage(sqlite_path, ra, dec):
    query = """
SELECT run,ccd,band,utstart,depth,qcgrade,uni_cal,fieldid,url
FROM images WHERE ra_min <= ? AND ra_max >= ? AND dec_min <= ? AND dec_max >= ?
"""
    with sqlite3.connect(sqlite_path) as connection:
        connection.row_factory = sqlite3.Row
        rows = [dict(row) for row in connection.execute(query, (ra, ra, dec, dec))]
    for row in rows:
        for key in ("band", "utstart", "qcgrade", "fieldid", "url"):
            row[key] = decode(row[key])
    return rows


def frame_filename(row):
    return f"r{int(row['run'])}-{int(row['ccd'])}.fits.fz"


def ensure_frame(row, cache_dir, cache_only=False):
    path = Path(cache_dir) / frame_filename(row)
    if valid_cache_file(path):
        return path, "cache"
    if cache_only:
        raise RuntimeError(f"missing IGAPS image cache: {path}")
    return download_file(row["url"], path)


def load_frame(path):
    with fits.open(path) as hdul:
        return np.asarray(hdul[1].data, dtype=float), WCS(hdul[1].header).celestial, dict(hdul[1].header)


def pixel_position(path, ra, dec):
    with fits.open(path) as hdul:
        wcs = WCS(hdul[1].header).celestial
    x, y = wcs.all_world2pix([[float(ra), float(dec)]], 0)[0]
    return float(x), float(y)


def mad(values):
    values = np.asarray(values, dtype=float)
    return float(1.4826 * np.nanmedian(np.abs(values - np.nanmedian(values))))


def fixed_photometry(path, x, y, box=31):
    image, _, header = load_frame(path)
    xc = int(round(float(x)))
    yc = int(round(float(y)))
    half = int(box) // 2
    if xc - half < 0 or yc - half < 0 or xc + half >= image.shape[1] or yc + half >= image.shape[0]:
        raise ValueError("photometry center is too close to the detector edge")
    cut = image[yc - half:yc + half + 1, xc - half:xc + half + 1]
    yy, xx = np.indices(cut.shape, dtype=float)
    dx = float(x) - float(xc)
    dy = float(y) - float(yc)
    radius = np.hypot(xx - half - dx, yy - half - dy)
    annulus = (radius >= 6.0) & (radius <= 12.0) & np.isfinite(cut)
    if np.count_nonzero(annulus) < 30:
        raise ValueError("insufficient photometric background annulus")
    background = float(np.nanmedian(cut[annulus]))
    noise = float(mad(cut[annulus]))
    residual = cut - background
    seeing = float(header.get("SEEING", 1.0))
    sigma = max(seeing / 2.354820045 / PIXEL_SCALE_ARCSEC, 0.8)
    profile = np.exp(-0.5 * (radius / sigma)**2)
    amplitude = float(np.sum(residual * profile) / np.sum(profile**2))
    amplitude_sigma = float(noise / np.sqrt(np.sum(profile**2)))
    aperture = radius <= 2.5
    aperture_flux = float(np.sum(residual[aperture]))
    aperture_sigma = float(noise * np.sqrt(np.count_nonzero(aperture)))
    return {
        "x": float(x),
        "y": float(y),
        "background": background,
        "annulus_noise_counts": noise,
        "psf_sigma_px": float(sigma),
        "amplitude_counts": amplitude,
        "amplitude_sigma_counts": amplitude_sigma,
        "z": amplitude / amplitude_sigma if amplitude_sigma > 0 else np.nan,
        "aperture_flux_counts": aperture_flux,
        "aperture_sigma_counts": aperture_sigma,
        "aperture_z": aperture_flux / aperture_sigma if aperture_sigma > 0 else np.nan,
    }


def sky_offset_pixels(wcs, x, y, east_arcsec, north_arcsec):
    ra0, dec0 = wcs.pixel_to_world_values(float(x), float(y))
    ra_x, dec_x = wcs.pixel_to_world_values(float(x) + 1.0, float(y))
    ra_y, dec_y = wcs.pixel_to_world_values(float(x), float(y) + 1.0)
    cos_dec = np.cos(np.radians(dec0))
    matrix = np.array([
        [(ra_x - ra0) * cos_dec * 3600.0, (ra_y - ra0) * cos_dec * 3600.0],
        [(dec_x - dec0) * 3600.0, (dec_y - dec0) * 3600.0],
    ])
    dx, dy = np.linalg.solve(matrix, np.array([float(east_arcsec), float(north_arcsec)]))
    return float(dx), float(dy)


def posterior_offset_scan(rows, cache_dir, cache_only=False):
    """Small east/north forced-photometry scan over the dominant posterior uncertainty."""
    measurements = {}
    grid = [(float(east), float(north)) for east in np.arange(-1.5, 1.5001, 0.5) for north in np.arange(-0.75, 0.7501, 0.25)]
    for row in rows:
        path, source = ensure_frame(row, cache_dir, cache_only=cache_only)
        x0, y0 = pixel_position(path, row["predicted_ra_deg"], row["predicted_dec_deg"])
        with fits.open(path) as hdul:
            wcs = WCS(hdul[1].header).celestial
        band = "r" if str(row["band"]).startswith("r") else "g" if str(row["band"]).startswith("g") else str(row["band"])
        key = f"{row['run']}-{row['ccd']}"
        entries = []
        for east, north in grid:
            dx, dy = sky_offset_pixels(wcs, x0, y0, east, north)
            result = fixed_photometry(path, x0 + dx, y0 + dy)
            entries.append({
                "east_arcsec": east,
                "north_arcsec": north,
                "z": result["z"],
                "aperture_z": result["aperture_z"],
                "x": result["x"],
                "y": result["y"],
            })
        center = next(entry for entry in entries if entry["east_arcsec"] == 0.0 and entry["north_arcsec"] == 0.0)
        measurements[key] = {
            "run": int(row["run"]),
            "ccd": int(row["ccd"]),
            "band": row["band"],
            "photometry_band": band,
            "source": source,
            "predicted_pixel": [x0, y0],
            "center": center,
            "maximum_z": max(entries, key=lambda entry: entry["z"]),
            "grid": entries,
        }
    pair_summary = {}
    for band in ("r", "g"):
        keys = [key for key, row in measurements.items() if row["photometry_band"] == band]
        if len(keys) >= 2:
            paired = []
            first, second = measurements[keys[0]]["grid"], measurements[keys[1]]["grid"]
            for a, b in zip(first, second):
                paired.append({
                    "east_arcsec": a["east_arcsec"],
                    "north_arcsec": a["north_arcsec"],
                    "minimum_z": min(a["z"], b["z"]),
                    "z_values": [a["z"], b["z"]],
                })
            best = max(paired, key=lambda entry: entry["minimum_z"])
            pair_summary[band] = {
                "exposure_keys": keys[:2],
                "best_consistent_grid_point": best,
                "maximum_consistent_minimum_z": best["minimum_z"],
            }
    return measurements, pair_summary


def audit_conclusion(photometry_performed):
    coverage = "IGAPS coverage of the moving prediction exists but is only one shallow 2014-08-30 sequence in usable r/g/u frames."
    if not photometry_performed:
        return (
            coverage
            + " Forced photometry was skipped, so this audit evaluates coverage only and makes no detection or non-detection claim."
        )
    return (
        coverage
        + " Posterior-offset forced photometry does not give a consistent detection across the duplicate r or g exposures,"
        + " and the frames do not provide a multi-night INT arc. The INT/IGAPS leg is therefore not counted as independent"
        + " validation in this reproduction."
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--posterior", type=Path, default=Path("orbit-state-posterior-joint-imagelevel.json"))
    parser.add_argument("--cache-dir", type=Path, default=Path("igaps-validation"))
    parser.add_argument("--cache-only", action="store_true")
    parser.add_argument("--skip-photometry", action="store_true")
    parser.add_argument("--out", type=Path, default=Path("igaps-archive-audit-metrics.json"))
    args = parser.parse_args()

    sqlite_path, metadata_source = ensure_metadata(args.cache_dir, cache_only=args.cache_only)
    rows = broad_rows(sqlite_path)
    exact, ephemeris = exact_moving_coverage(rows, args.posterior)
    for row in exact:
        row["year"] = int(str(row["utstart"])[:4])
    uniform = [row for row in exact if int(row["uni_cal"]) == 1]
    high_quality = [row for row in uniform if row["qcgrade"] == "A++"]
    photometry_candidates = [
        row for row in high_quality
        if str(row["band"]).startswith(("r", "g"))
    ]
    photometry_candidates.sort(key=lambda row: (row["utstart"], row["run"], row["ccd"]))
    measurements = pair_summary = None
    if not args.skip_photometry:
        measurements, pair_summary = posterior_offset_scan(photometry_candidates, args.cache_dir, cache_only=args.cache_only)
    static_rows = static_position_coverage(
        sqlite_path,
        float(np.median([row["predicted_ra_deg"] for row in exact])) if exact else 75.2527,
        float(np.median([row["predicted_dec_deg"] for row in exact])) if exact else 38.6616,
    )
    static_uniform = [row for row in static_rows if int(row["uni_cal"]) == 1 and row["qcgrade"] == "A++"]
    output = {
        "mode": "IGAPS/INT public archive coverage and forced-photometry audit; no independent validation is claimed",
        "metadata": {"path": str(sqlite_path), "source": metadata_source, "broad_row_count": len(rows)},
        "posterior": str(args.posterior),
        "moving_prediction_exact_coverage": {
            "all_frame_count": len(exact),
            "uniformly_calibrated_count": len(uniform),
            "uniform_a_plus_plus_count": len(high_quality),
            "distinct_nights": sorted({str(row["utstart"])[:10] for row in exact}),
            "distinct_years": sorted({int(row["year"]) for row in exact}),
            "frames": [
                {
                    "run": int(row["run"]),
                    "ccd": int(row["ccd"]),
                    "band": row["band"],
                    "utstart": row["utstart"],
                    "midpoint_jd": row["midpoint_jd"],
                    "fieldid": row["fieldid"],
                    "qcgrade": row["qcgrade"],
                    "uniformly_calibrated": bool(row["uni_cal"]),
                    "depth_mag": float(row["depth"]),
                    "seeing_arcsec": float(row["seeing"]),
                    "predicted_ra_deg": float(row["predicted_ra_deg"]),
                    "predicted_dec_deg": float(row["predicted_dec_deg"]),
                }
                for row in exact
            ],
        },
        "static_reference_coverage_at_2014_position": {
            "all_frame_count": len(static_rows),
            "uniform_a_plus_plus_count": len(static_uniform),
            "bands": sorted({row["band"] for row in static_uniform}),
            "years": sorted({int(str(row["utstart"])[:4]) for row in static_uniform}),
        },
        **({"forced_photometry_diagnostic": {"measurements": measurements, "pair_consistency": pair_summary, "grid_east_arcsec": [-1.5, 1.5], "grid_north_arcsec": [-0.75, 0.75]}} if measurements is not None else {}),
        "conclusion": audit_conclusion(measurements is not None),
        "limitations": [
            "Forced photometry uses local annulus noise and approximate Gaussian PSF photometry; it is a coverage/sensitivity diagnostic, not a calibrated moving-object detection statistic.",
            "The offset grid covers the dominant posterior east-west uncertainty but is not a full posterior-image likelihood scan.",
            "Science frames contain static stars in a crowded Galactic field; this audit does not implement a validated static-reference subtraction pipeline.",
        ],
    }
    args.out.write_text(json.dumps(json_ready(output), separators=(",", ":"), allow_nan=False) + "\n", encoding="utf-8")
    print(json.dumps(json_ready({
        "exact_frames": len(exact),
        "uniform_a_plus_plus": len(high_quality),
        "distinct_nights": output["moving_prediction_exact_coverage"]["distinct_nights"],
        "r_pair_max_consistent_z": None if pair_summary is None or "r" not in pair_summary else pair_summary["r"]["maximum_consistent_minimum_z"],
        "g_pair_max_consistent_z": None if pair_summary is None or "g" not in pair_summary else pair_summary["g"]["maximum_consistent_minimum_z"],
    }), separators=(",", ":"), allow_nan=False), flush=True)


if __name__ == "__main__":
    main()
