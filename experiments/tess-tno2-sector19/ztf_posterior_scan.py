"""Posterior-orbit ZTF shift-and-stack validation.

This scans independent ZTF difference-image cubes along posterior orbit samples.
It is closer to the archival validation in Han et al. than a single linearly
corrected track, while still using integer-pixel shifts for speed.
"""
import argparse
import json
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from scipy.ndimage import gaussian_filter

from orbit_ephemeris import dense_from_state, evenly_spaced_rows, sample_state
from orbit_fit import SkyObservation, direction_light_time, json_ready, ra_dec
from ztf_orbit_refine import prepare_cube, weighted_mean_stack
from ztf_validate import robust_mad

# ZTF cutouts in this benchmark use the same nearly north-up detector orientation.
# Columns/rows are pixel x/y; x positive is approximately west and y positive
# approximately south, as in the WCS CD matrix of the cached products.
ZTF_CD_DEG_PIXEL = np.array([
    [-0.000281209207615, 6.597879058503e-06],
    [-6.560287876307e-06, -0.0002812020302184],
])
ZTF_CD_INVERSE = np.linalg.inv(ZTF_CD_DEG_PIXEL)


def sky_offset_to_pixels(ra, dec, reference_ra, reference_dec):
    east_arcsec = ((float(ra) - float(reference_ra) + 180.0) % 360.0 - 180.0) * np.cos(np.radians(reference_dec)) * 3600.0
    north_arcsec = (float(dec) - float(reference_dec)) * 3600.0
    world = np.array([
        east_arcsec / 3600.0 / max(np.cos(np.radians(reference_dec)), 1e-12),
        north_arcsec / 3600.0,
    ])
    dx, dy = ZTF_CD_INVERSE @ world
    return float(dx), float(dy), float(east_arcsec), float(north_arcsec)


def integer_shift_image(image, dx, dy):
    """Shift image content by integer dx/dy pixels, filling exposed edges with NaN."""
    dx = int(round(dx))
    dy = int(round(dy))
    out = np.full_like(image, np.nan)
    height, width = image.shape
    src_x0 = max(0, -dx)
    src_x1 = min(width, width - dx) if dx >= 0 else width
    dst_x0 = max(0, dx)
    dst_x1 = dst_x0 + max(0, src_x1 - src_x0)
    src_y0 = max(0, -dy)
    src_y1 = min(height, height - dy) if dy >= 0 else height
    dst_y0 = max(0, dy)
    dst_y1 = dst_y0 + max(0, src_y1 - src_y0)
    if src_x1 > src_x0 and src_y1 > src_y0:
        out[dst_y0:dst_y1, dst_x0:dst_x1] = image[src_y0:src_y1, src_x0:src_x1]
    return out


def moving_frame_stack(cube, inverse_variance, dx, dy):
    shifted = np.array([
        integer_shift_image(image, -x, -y)
        for image, x, y in zip(cube, dx, dy)
    ])
    return weighted_mean_stack(shifted, inverse_variance)


def centered_detection_score(stacked, noise_radius=60.0, peak_radius=6.0):
    weight = gaussian_filter(np.isfinite(stacked).astype(float), 0.8)
    smoothed = gaussian_filter(np.nan_to_num(stacked, nan=0.0), 0.8)
    with np.errstate(invalid="ignore", divide="ignore"):
        normalized = smoothed / weight
    normalized[weight < 0.5] = np.nan
    yy, xx = np.indices(normalized.shape)
    cy = (normalized.shape[0] - 1) / 2.0
    cx = (normalized.shape[1] - 1) / 2.0
    r2 = (xx - cx) ** 2 + (yy - cy) ** 2
    background = normalized[(r2 <= noise_radius**2) & (r2 > peak_radius**2) & np.isfinite(normalized)]
    if len(background) < 100:
        return {"z": None, "x": None, "y": None, "center_z": None, "noise_mad": None}
    median = float(np.nanmedian(background))
    sigma = robust_mad(background)
    if not sigma or not np.isfinite(sigma):
        return {"z": None, "x": None, "y": None, "center_z": None, "noise_mad": None}
    zmap = (normalized - median) / sigma
    zmap[r2 > peak_radius**2] = np.nan
    if not np.any(np.isfinite(zmap)):
        return {"z": None, "x": None, "y": None, "center_z": None, "noise_mad": float(sigma)}
    peak_index = np.unravel_index(np.nanargmax(zmap), zmap.shape)
    center_z = float(zmap[int(round(cy)), int(round(cx))]) if np.isfinite(zmap[int(round(cy)), int(round(cx))]) else None
    return {
        "z": float(zmap[peak_index]),
        "x": float(peak_index[1] - cx),
        "y": float(peak_index[0] - cy),
        "center_z": center_z,
        "noise_mad": float(sigma),
    }


def load_exposures(stacks_npz, validation_metrics, groups=None):
    data = np.load(stacks_npz)
    metrics = json.loads(Path(validation_metrics).read_text(encoding="utf-8"))
    cubes = []
    rows = []
    for group in sorted(metrics["groups"], key=lambda value: int(value)):
        cube_key = f"group_{group}_cube"
        jd_key = f"group_{group}_obsjd"
        if cube_key not in data or jd_key not in data:
            continue
        if groups is not None and str(group) not in {str(item) for item in groups}:
            continue
        cube = data[cube_key]
        obsjd = data[jd_key]
        used = metrics["groups"][group]["used"]
        if len(used) != len(cube) or len(obsjd) != len(cube):
            raise ValueError(f"group {group} cube, epoch, and metadata lengths differ")
        for index, meta in enumerate(used):
            rows.append({
                "group": str(group),
                "index": int(index),
                "jd": float(meta["obsjd"]),
                "ra_pred": float(meta["ra_pred"]),
                "dec_pred": float(meta["dec_pred"]),
            })
        cubes.append(cube)
    if not cubes:
        raise ValueError("no requested ZTF groups are present in the stacks file")
    return np.concatenate(cubes, axis=0), rows


def posterior_states(posterior_metrics, sample_count):
    data = json.loads(Path(posterior_metrics).read_text(encoding="utf-8"))
    observations = [SkyObservation(**row) for row in data["input_observations"]]
    light_time = bool(data["least_squares_fit"].get("light_time", True))
    samples = evenly_spaced_rows(data["posterior"]["thinned_parameter_samples"], sample_count)
    states = [(
        "least_squares",
        None,
        data["least_squares_fit"]["initial_state_ecliptic"],
    )]
    for index, parameters in enumerate(samples):
        states.append((
            f"posterior_{index}",
            [float(x) for x in parameters],
            sample_state(observations, parameters, light_time=light_time),
        ))
    return states, light_time


def orbit_pixel_track(state, rows, light_time=True):
    jd_values = [row["jd"] for row in rows]
    dense, reference_jd = dense_from_state(state, jd_values)
    dx = []
    dy = []
    sky = []
    for row in rows:
        direction, _ = direction_light_time(dense, reference_jd, row["jd"])
        ra, dec = ra_dec(direction)
        x, y, east, north = sky_offset_to_pixels(ra, dec, row["ra_pred"], row["dec_pred"])
        dx.append(x)
        dy.append(y)
        sky.append({"jd": row["jd"], "ra_deg": ra, "dec_deg": dec, "dx_pixel": x, "dy_pixel": y,
                    "east_offset_arcsec": east, "north_offset_arcsec": north})
    return np.array(dx), np.array(dy), sky


def control_offsets_pixel():
    rows = []
    for radius_arcsec in [25.0, 40.0, 60.0, 80.0, 100.0, 140.0]:
        radius_pixels = radius_arcsec / abs(ZTF_CD_DEG_PIXEL[0, 0]) / 3600.0
        for degrees in range(0, 360, 45):
            rows.append({
                "radius_arcsec": radius_arcsec,
                "angle_deg": degrees,
                "dx": float(radius_pixels * np.cos(np.deg2rad(degrees))),
                "dy": float(radius_pixels * np.sin(np.deg2rad(degrees))),
            })
    return rows


_SCAN_CONTEXT = {}


def _initialize_scan(cube, inverse_variance, tracks, light_time):
    _SCAN_CONTEXT["cube"] = cube
    _SCAN_CONTEXT["inverse_variance"] = inverse_variance
    _SCAN_CONTEXT["tracks"] = tracks
    _SCAN_CONTEXT["light_time"] = light_time


def _scan_one(argument):
    state_index, state_name, dx, dy = argument
    cube = _SCAN_CONTEXT["cube"]
    inverse_variance = _SCAN_CONTEXT["inverse_variance"]
    target_stack = moving_frame_stack(cube, inverse_variance, dx, dy)
    target = centered_detection_score(target_stack)
    controls = []
    for control in control_offsets_pixel():
        stack = moving_frame_stack(cube, inverse_variance, dx + control["dx"], dy + control["dy"])
        score = centered_detection_score(stack)
        score.update(control)
        controls.append(score)
    finite_controls = [row["z"] for row in controls if row["z"] is not None]
    return {
        "state_index": int(state_index),
        "state_name": state_name,
        "target": target,
        "control_max_z": float(np.max(finite_controls)) if finite_controls else None,
        "control_median_z": float(np.median(finite_controls)) if finite_controls else None,
        "controls": controls,
        "mean_abs_dx_pixel": float(np.mean(np.abs(dx))),
        "mean_abs_dy_pixel": float(np.mean(np.abs(dy))),
    }


def scan_posterior(cube, inverse_variance, rows, states, light_time=True, workers=1):
    jobs = []
    tracks = {}
    for state_index, (name, parameters, state) in enumerate(states):
        dx, dy, sky = orbit_pixel_track(state, rows, light_time=light_time)
        tracks[state_index] = sky
        jobs.append((state_index, name, dx, dy))
    started = time.time()
    if workers > 1:
        with ProcessPoolExecutor(
            max_workers=workers,
            initializer=_initialize_scan,
            initargs=(cube, inverse_variance, tracks, light_time),
        ) as executor:
            results = list(executor.map(_scan_one, jobs))
    else:
        _initialize_scan(cube, inverse_variance, tracks, light_time)
        results = [_scan_one(job) for job in jobs]
    for result in results:
        result["track"] = tracks[result["state_index"]]
    return sorted(results, key=lambda row: -np.inf if row["target"]["z"] is None else row["target"]["z"], reverse=True), time.time() - started


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--stacks", type=Path, default=Path("ztf-validation-14d-all/ztf-stacks.npz"))
    parser.add_argument("--validation-metrics", type=Path, default=Path("ztf-validation-14d-all/ztf-validation-metrics.json"))
    parser.add_argument("--posterior", type=Path, default=Path("orbit-posterior-metrics.json"))
    parser.add_argument("--groups", nargs="*", default=None)
    parser.add_argument("--samples", type=int, default=40)
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--out", type=Path, default=Path("ztf-posterior-scan-metrics.json"))
    args = parser.parse_args()

    cube, rows = load_exposures(args.stacks, args.validation_metrics, groups=args.groups)
    clipped, inverse_variance, _ = prepare_cube(cube)
    states, light_time = posterior_states(args.posterior, args.samples)
    results, runtime = scan_posterior(clipped, inverse_variance, rows, states, light_time=light_time, workers=args.workers)
    best = results[0]
    finite_controls = [row["control_max_z"] for row in results if row["control_max_z"] is not None]
    output = {
        "mode": "ZTF shift-and-stack scan along TESS two-body posterior orbit samples; integer-pixel approximation",
        "exposure_count": int(len(rows)),
        "groups": sorted({row["group"] for row in rows}, key=int),
        "posterior_sample_count_including_least_squares": int(len(states)),
        "runtime_seconds": float(runtime),
        "best": best,
        "top10": results[:10],
        "scan_control_max_z": float(np.max(finite_controls)) if finite_controls else None,
        "scan_control_median_z": float(np.median(finite_controls)) if finite_controls else None,
        "limitations": [
            "Integer-pixel shifts are used for speed; subpixel centering is approximated by the 6-pixel peak window.",
            "This is an archival validation scan, not yet a joint TESS+ZTF image-likelihood posterior refit.",
        ],
    }
    args.out.write_text(json.dumps(json_ready(output), indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(json.dumps(json_ready({
        "best_state": best["state_name"],
        "best_z": best["target"]["z"],
        "best_peak": [best["target"]["x"], best["target"]["y"]],
        "best_control_max_z": best["control_max_z"],
        "scan_control_max_z": output["scan_control_max_z"],
        "exposures": len(rows),
        "runtime_seconds": runtime,
    }), indent=2, allow_nan=False), flush=True)


if __name__ == "__main__":
    main()
