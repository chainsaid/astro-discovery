"""Posterior-orbit ZTF shift-and-stack validation.

This scans independent ZTF difference-image cubes along posterior orbit samples.
It is closer to the archival validation in Han et al. than a single linearly
corrected track, with linear-interpolated subpixel shifts by default.
"""
import argparse
import json
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from artifact_manifest import sha256_file
from scipy.ndimage import gaussian_filter, median_filter, shift

from orbit_ephemeris import cartesian_posterior_states, dense_from_state, evenly_spaced_rows, sample_state
from orbit_fit import PALOMAR_COORDINATES, SkyObservation, direction_light_time, json_ready, ra_dec, topocentric_observer_state_ecliptic
from ztf_orbit_refine import prepare_cube, weighted_mean_stack
from ztf_validate import ZTF_OUTPUT_CD_DEG_PIXEL, robust_mad

# Validation images are resampled into this common tangent-plane orientation.
# The CD fallbacks below are only for legacy unresampled archive metrics.
ZTF_CD_DEG_PIXEL = ZTF_OUTPUT_CD_DEG_PIXEL
ZTF_CD_INVERSE = np.linalg.inv(ZTF_CD_DEG_PIXEL)
DEFAULT_POSTERIOR = Path("orbit-state-posterior-joint-imagelevel.json")


def row_cd_inverse(row):
    if row.get("resampled_to_common_tangent_frame"):
        return ZTF_CD_INVERSE
    keys = ("cd11", "cd12", "cd21", "cd22")
    if all(key in row and row[key] is not None for key in keys):
        return np.linalg.inv(np.array([[float(row["cd11"]), float(row["cd12"])], [float(row["cd21"]), float(row["cd22"])]]))
    return ZTF_CD_INVERSE


def sky_offset_to_pixels(ra, dec, reference_ra, reference_dec, cd_inverse=None):
    east_arcsec = ((float(ra) - float(reference_ra) + 180.0) % 360.0 - 180.0) * np.cos(np.radians(reference_dec)) * 3600.0
    north_arcsec = (float(dec) - float(reference_dec)) * 3600.0
    world = np.array([
        east_arcsec / 3600.0,
        north_arcsec / 3600.0,
    ])
    dx, dy = (ZTF_CD_INVERSE if cd_inverse is None else cd_inverse) @ world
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


def moving_frame_stack(cube, inverse_variance, dx, dy, subpixel=True):
    inverse_variance = np.asarray(inverse_variance, dtype=float)
    spatial_weights = inverse_variance.ndim == 3
    if subpixel:
        shifted = np.array([
            shift(image, (-y, -x), order=1, mode="constant", cval=np.nan, prefilter=False)
            for image, x, y in zip(cube, dx, dy)
        ])
        if spatial_weights:
            shifted_weights = np.array([
                shift(weight, (-y, -x), order=1, mode="constant", cval=0.0, prefilter=False)
                for weight, x, y in zip(inverse_variance, dx, dy)
            ])
        else:
            shifted_weights = inverse_variance
    else:
        shifted = np.array([
            integer_shift_image(image, -x, -y)
            for image, x, y in zip(cube, dx, dy)
        ])
        if spatial_weights:
            shifted_weights = np.array([
                np.nan_to_num(integer_shift_image(weight, -x, -y), nan=0.0)
                for weight, x, y in zip(inverse_variance, dx, dy)
            ])
        else:
            shifted_weights = inverse_variance
    return weighted_mean_stack(shifted, shifted_weights)


def static_artifact_mask(cube, sigma=5.0):
    """Mask pixels with strong time-persistent subtraction residuals."""
    with np.errstate(invalid="ignore"):
        persistent = np.nanmedian(cube, axis=0)
    finite = persistent[np.isfinite(persistent)]
    if len(finite) < 100:
        return np.zeros(cube.shape[1:], dtype=bool)
    center = float(np.nanmedian(finite))
    scatter = float(robust_mad(finite))
    if not np.isfinite(scatter) or scatter <= 0.0:
        return np.zeros(cube.shape[1:], dtype=bool)
    return np.abs(persistent - center) > float(sigma) * scatter


def strong_residual_mask(cube, noise, sigma=4.0):
    """Mask per-frame strong subtraction residuals.

    The validated TNO is below single-exposure detection depth, so pixels this
    bright in one difference image are artifacts rather than useful target flux.
    """
    noise = np.maximum(np.asarray(noise, dtype=float), 1e-12)
    scale = noise if getattr(noise, "ndim", 0) == 3 else noise[:, None, None]
    return np.abs(cube) > float(sigma) * scale


def local_noise_maps(cube, fallback_noise, size=11):
    """Estimate spatially varying robust noise in ZTF difference images.

    Scalar per-exposure MAD underestimates noise near dense subtraction-artifact
    regions. A local median-absolute-value map is robust to isolated residuals
    while still tracking spatially correlated noise amplification.
    """
    fallback_noise = np.maximum(np.asarray(fallback_noise, dtype=float), 1e-12)
    maps = []
    for image, scalar in zip(cube, fallback_noise):
        filled = np.nan_to_num(image, nan=0.0)
        local = median_filter(np.abs(filled), size=int(size), mode="nearest") / 0.6744897501960817
        invalid = ~np.isfinite(image)
        local[invalid] = np.nan
        finite = np.isfinite(local) & (local > 0.0)
        floor = 0.5 * float(scalar)
        local = np.where(finite, np.maximum(local, floor), np.nan)
        maps.append(local)
    return np.array(maps)


def repeated_residual_mask(cube, noise, sigma=3.0, min_count=2):
    """Mask pixels with repeated significant same-static-pixel residuals.

    A moving TNO is below single-exposure depth and does not repeatedly sit on
    the same detector pixel, while subtraction artifacts around stars often
    recur in a subset of exposures even when their time median is weak.
    """
    noise = np.maximum(np.asarray(noise, dtype=float), 1e-12)
    scale = noise if getattr(noise, "ndim", 0) == 3 else noise[:, None, None]
    significant = np.abs(cube) > float(sigma) * scale
    return np.count_nonzero(significant, axis=0) >= int(min_count)


def prediction_pixel_offsets(rows):
    """Pixel displacement of each exposure's prediction relative to the median epoch."""
    reference = rows[len(rows) // 2]
    offsets = []
    for row in rows:
        dx, dy, _, _ = sky_offset_to_pixels(
            row["ra_pred"], row["dec_pred"], reference["ra_pred"], reference["dec_pred"],
            cd_inverse=row_cd_inverse(row),
        )
        offsets.append((dx, dy))
    return offsets


def sky_aligned_static_mask(cube, noise, rows, repeated_sigma=3.0, min_count=2, min_shift_px=2.0):
    """Mask recurring static-sky residuals without masking an on-prediction mover.

    Validation cutouts are recentered on the moving prediction. Because the
    prediction moves by many cutout widths over the season, there is often no
    single reference frame overlapping all exposures. This routine therefore
    compares every pair of exposures after shifting the first into the second
    exposure's prediction-centered frame. Overlapping significant pixels are
    unioned as one static-sky artifact using the same pairwise integer shift
    that detected them. Once a component reaches ``min_count`` exposures, its
    positions are projected into every exposure and masked there,
    including weaker copies of the same artifact. Pairs separated by less than
    ``min_shift_px`` are skipped because an exactly predicted moving source is
    indistinguishable from a static residual on those pairs.
    """
    offsets = prediction_pixel_offsets(rows)
    noise_array = np.asarray(noise, dtype=float)
    if noise_array.ndim == 3:
        scale = np.maximum(noise_array, 1e-12)
    else:
        scale = np.maximum(noise_array, 1e-12)[:, None, None]
    significance = np.abs(cube) / scale
    significance[~np.isfinite(significance)] = 0.0

    parent = {}

    def find(node):
        parent.setdefault(node, node)
        root = node
        while parent[root] != root:
            root = parent[root]
        while parent[node] != node:
            following = parent[node]
            parent[node] = root
            node = following
        return root

    def union(first_node, second_node):
        first_root = find(first_node)
        second_root = find(second_node)
        if first_root != second_root:
            parent[second_root] = first_root

    height, width = cube.shape[1:]
    for first in range(len(cube)):
        for second in range(first + 1, len(cube)):
            dx = offsets[first][0] - offsets[second][0]
            dy = offsets[first][1] - offsets[second][1]
            if np.hypot(dx, dy) < float(min_shift_px):
                continue
            aligned_first = integer_shift_image(significance[first], dx, dy)
            overlap_second = (
                (aligned_first > float(repeated_sigma))
                & (significance[second] > float(repeated_sigma))
            )
            ys, xs = np.nonzero(overlap_second)
            shift_x = int(round(dx))
            shift_y = int(round(dy))
            for x_second, y_second in zip(xs, ys):
                x_first = int(x_second - shift_x)
                y_first = int(y_second - shift_y)
                if 0 <= x_first < width and 0 <= y_first < height:
                    union(
                        (first, x_first, y_first),
                        (second, int(x_second), int(y_second)),
                    )

    components = {}
    for node in parent:
        components.setdefault(find(node), set()).add(node)
    artifact_nodes = set()
    for nodes in components.values():
        if len({node[0] for node in nodes}) >= int(min_count):
            artifact_nodes.update(nodes)

    mask = np.zeros(cube.shape, dtype=bool)
    for first, x_first, y_first in artifact_nodes:
        mask[first, y_first, x_first] = True
        for second in range(len(cube)):
            if second == first:
                continue
            dx = offsets[first][0] - offsets[second][0]
            dy = offsets[first][1] - offsets[second][1]
            x_second = int(round(x_first + dx))
            y_second = int(round(y_first + dy))
            if 0 <= x_second < width and 0 <= y_second < height:
                mask[second, y_second, x_second] = True
    return mask


def interpolated_map_value(image, y, x):
    """Bilinearly interpolate one finite image position, requiring all contributing pixels."""
    y0 = int(np.floor(float(y)))
    x0 = int(np.floor(float(x)))
    wy = float(y) - y0
    wx = float(x) - x0
    total = 0.0
    weight_sum = 0.0
    for yy, yweight in ((y0, 1.0 - wy), (y0 + 1, wy)):
        for xx, xweight in ((x0, 1.0 - wx), (x0 + 1, wx)):
            weight = yweight * xweight
            if weight <= 0.0:
                continue
            if not (0 <= yy < image.shape[0] and 0 <= xx < image.shape[1]):
                return None
            value = image[yy, xx]
            if not np.isfinite(value):
                return None
            total += weight * float(value)
            weight_sum += weight
    return float(total / weight_sum) if weight_sum > 0.0 else None


def centered_detection_score(stacked, noise_radius=60.0, peak_radius=6.0, subpixel_center=False):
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
    if subpixel_center:
        center_z = interpolated_map_value(zmap, cy, cx)
    else:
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
            row = dict(meta)
            row.update({
                "group": str(group),
                "index": int(index),
                "jd": float(meta.get("jd_tdb", meta["obsjd"])),
                "ra_pred": float(meta["ra_pred"]),
                "dec_pred": float(meta["dec_pred"]),
            })
            rows.append(row)
        cubes.append(cube)
    if not cubes:
        raise ValueError("no requested ZTF groups are present in the stacks file")
    return np.concatenate(cubes, axis=0), rows


def posterior_states(posterior_metrics, sample_count):
    data = json.loads(Path(posterior_metrics).read_text(encoding="utf-8"))
    cartesian_states = cartesian_posterior_states(data, sample_count)
    if cartesian_states is not None:
        light_time = bool(data["planetary_state_least_squares"].get("light_time", True))
        states = [("least_squares", None, cartesian_states[0])]
        for index, state in enumerate(cartesian_states[1:]):
            states.append((f"posterior_{index}", None, state))
        return states, light_time, True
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
    return states, light_time, False


def orbit_pixel_track(state, rows, light_time=True, planetary=False, topocentric=True):
    jd_values = [row["jd"] for row in rows]
    dense, reference_jd = dense_from_state(state, jd_values, planetary=planetary)
    observer_cache = {}
    dx = []
    dy = []
    sky = []
    for row in rows:
        observation = None
        if topocentric:
            key = round(float(row["jd"]), 8)
            if key not in observer_cache:
                position, velocity = topocentric_observer_state_ecliptic(key, *PALOMAR_COORDINATES)
                observer_cache[key] = SkyObservation(
                    "ztf-palomar",
                    key,
                    0.0,
                    0.0,
                    0.0,
                    0.0,
                    observer_position_ecliptic_au=tuple(float(x) for x in position),
                    observer_velocity_ecliptic_au_day=tuple(float(x) for x in velocity),
                )
            observation = observer_cache[key]
        direction, _ = direction_light_time(dense, reference_jd, row["jd"], observation=observation)
        ra, dec = ra_dec(direction)
        x, y, east, north = sky_offset_to_pixels(
            ra, dec, row["ra_pred"], row["dec_pred"], cd_inverse=row_cd_inverse(row)
        )
        dx.append(x)
        dy.append(y)
        sky.append({"jd": row["jd"], "ra_deg": ra, "dec_deg": dec, "dx_pixel": x, "dy_pixel": y,
                    "east_offset_arcsec": east, "north_offset_arcsec": north})
    return np.array(dx), np.array(dy), sky


def posterior_track_spread_summary(results):
    rows = []
    for result in results:
        if result["state_name"] == "least_squares" or not result.get("track"):
            continue
        east = float(np.mean([point["east_offset_arcsec"] for point in result["track"]]))
        north = float(np.mean([point["north_offset_arcsec"] for point in result["track"]]))
        rows.append({
            "state_name": result["state_name"],
            "east_arcsec": east,
            "north_arcsec": north,
            "radius_arcsec": float(np.mean([
                np.hypot(point["east_offset_arcsec"], point["north_offset_arcsec"])
                for point in result["track"]
            ])),
        })
    if len(rows) < 2:
        return None
    east = np.array([row["east_arcsec"] for row in rows])
    north = np.array([row["north_arcsec"] for row in rows])
    radius = np.array([row["radius_arcsec"] for row in rows])
    best = min(rows, key=lambda row: row["radius_arcsec"])
    return {
        "sample_count": int(len(rows)),
        "east_arcsec_quantile05": float(np.quantile(east, 0.05)),
        "east_arcsec_quantile95": float(np.quantile(east, 0.95)),
        "north_arcsec_quantile05": float(np.quantile(north, 0.05)),
        "north_arcsec_quantile95": float(np.quantile(north, 0.95)),
        "radius_median_arcsec": float(np.median(radius)),
        "radius_q90_arcsec": float(np.quantile(radius, 0.9)),
        "radius_max_arcsec": float(np.max(radius)),
        "smallest_radius_state": best["state_name"],
        "smallest_radius_arcsec": float(best["radius_arcsec"]),
    }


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


def _initialize_scan(cube, inverse_variance, tracks, light_time, subpixel=True):
    _SCAN_CONTEXT["cube"] = cube
    _SCAN_CONTEXT["inverse_variance"] = inverse_variance
    _SCAN_CONTEXT["tracks"] = tracks
    _SCAN_CONTEXT["light_time"] = light_time
    _SCAN_CONTEXT["subpixel"] = bool(subpixel)


def _scan_one(argument):
    state_index, state_name, dx, dy = argument
    cube = _SCAN_CONTEXT["cube"]
    inverse_variance = _SCAN_CONTEXT["inverse_variance"]
    target_stack = moving_frame_stack(cube, inverse_variance, dx, dy, subpixel=_SCAN_CONTEXT.get("subpixel", True))
    target = centered_detection_score(target_stack)
    controls = []
    for control in control_offsets_pixel():
        stack = moving_frame_stack(
            cube, inverse_variance, dx + control["dx"], dy + control["dy"],
            subpixel=_SCAN_CONTEXT.get("subpixel", True),
        )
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


def scan_posterior(cube, inverse_variance, rows, states, light_time=True, workers=1, planetary=False, topocentric=True, subpixel=True, constant_offset_pixels=None):
    jobs = []
    tracks = {}
    offset = np.zeros(2, dtype=float) if constant_offset_pixels is None else np.asarray(constant_offset_pixels, dtype=float)
    for state_index, (name, parameters, state) in enumerate(states):
        dx, dy, sky = orbit_pixel_track(state, rows, light_time=light_time, planetary=planetary, topocentric=topocentric)
        tracks[state_index] = sky
        jobs.append((state_index, name, dx + offset[0], dy + offset[1]))
    started = time.time()
    if workers > 1:
        with ProcessPoolExecutor(
            max_workers=workers,
            initializer=_initialize_scan,
            initargs=(cube, inverse_variance, tracks, light_time, subpixel),
        ) as executor:
            results = list(executor.map(_scan_one, jobs))
    else:
        _initialize_scan(cube, inverse_variance, tracks, light_time, subpixel)
        results = [_scan_one(job) for job in jobs]
    for result in results:
        result["track"] = tracks[result["state_index"]]
    return sorted(results, key=lambda row: -np.inf if row["target"]["z"] is None else row["target"]["z"], reverse=True), time.time() - started


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--stacks", type=Path, default=Path("ztf-validation-14d-all/ztf-stacks.npz"))
    parser.add_argument("--validation-metrics", type=Path, default=Path("ztf-validation-14d-all/ztf-validation-metrics.json"))
    parser.add_argument("--posterior", type=Path, default=DEFAULT_POSTERIOR)
    parser.add_argument("--groups", nargs="*", default=None)
    parser.add_argument("--samples", type=int, default=40)
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--out", type=Path, default=Path("ztf-posterior-scan-metrics.json"))
    parser.add_argument("--earth-center-observer", action="store_true")
    parser.add_argument("--integer-pixel", action="store_true")
    parser.add_argument("--no-artifact-mask", action="store_true")
    parser.add_argument("--strong-residual-sigma", type=float, default=4.0)
    parser.add_argument("--repeated-residual-sigma", type=float, default=3.0)
    parser.add_argument("--repeated-residual-count", type=int, default=2)
    parser.add_argument("--local-noise-size", type=int, default=11)
    parser.add_argument("--local-inverse-variance", action="store_true", help="weight pixels by spatially varying local noise maps")
    args = parser.parse_args()

    cube, rows = load_exposures(args.stacks, args.validation_metrics, groups=args.groups)
    clipped, inverse_variance, noise = prepare_cube(cube)
    noise_for_mask = noise
    if args.local_noise_size > 1:
        noise_for_mask = local_noise_maps(cube, noise, size=args.local_noise_size)
    if args.local_inverse_variance:
        if getattr(noise_for_mask, "ndim", 0) != 3:
            noise_for_weights = local_noise_maps(cube, noise, size=max(args.local_noise_size, 2))
        else:
            noise_for_weights = noise_for_mask
        stack_inverse_variance = np.where(
            np.isfinite(noise_for_weights), 1.0 / np.maximum(noise_for_weights, 1e-12) ** 2, 0.0
        )
    else:
        stack_inverse_variance = inverse_variance
    if args.no_artifact_mask:
        artifact_mask = np.zeros(clipped.shape, dtype=bool)
    else:
        sky_static_mask = sky_aligned_static_mask(
            cube, noise_for_mask, rows,
            repeated_sigma=args.repeated_residual_sigma,
            min_count=args.repeated_residual_count,
        )
        artifact_mask = (
            strong_residual_mask(cube, noise_for_mask, sigma=args.strong_residual_sigma)
            | sky_static_mask
        )
    if np.any(artifact_mask):
        clipped[artifact_mask] = np.nan
    states, light_time, planetary = posterior_states(args.posterior, args.samples)
    results, runtime = scan_posterior(
        clipped, stack_inverse_variance, rows, states,
        light_time=light_time, workers=args.workers,
        planetary=planetary, topocentric=not args.earth_center_observer,
        subpixel=not args.integer_pixel,
    )
    best = results[0]
    least_squares = next((row for row in results if row["state_name"] == "least_squares"), None)
    finite_controls = [row["control_max_z"] for row in results if row["control_max_z"] is not None]
    output = {
        "schema": "tno2-ztf-posterior-scan-v2-input-timescale",
        "mode": "ZTF shift-and-stack scan along planetary Cartesian-state posterior orbit samples; linear-interpolated subpixel shifts" if planetary else "ZTF shift-and-stack scan along TESS two-body posterior orbit samples; linear-interpolated subpixel shifts",
        "time_scales": {
            "obsjd": "UTC",
            "ephemeris_jd": "TDB" if all("jd_tdb" in row for row in rows) else "legacy obsjd fallback",
        },
        "posterior": str(args.posterior),
        "input_manifest": {
            "posterior_sha256": sha256_file(args.posterior),
            "stacks": str(args.stacks),
            "stacks_sha256": sha256_file(args.stacks),
            "validation_metrics": str(args.validation_metrics),
            "validation_metrics_sha256": sha256_file(args.validation_metrics),
        },
        "observer_model": "topocentric Palomar observer states" if not args.earth_center_observer else "Earth-center observer approximation",
        "exposure_count": int(len(rows)),
        "groups": sorted({row["group"] for row in rows}, key=int),
        "posterior_sample_count_including_least_squares": int(len(states)),
        "runtime_seconds": float(runtime),
        "best": best,
        "least_squares": least_squares,
        "top10": results[:10],
        "posterior_track_spread": posterior_track_spread_summary(results),
        "state_results": [
            {
                "state_name": row["state_name"],
                "target": row["target"],
                "control_max_z": row["control_max_z"],
            }
            for row in results
        ],
        "scan_control_max_z": float(np.max(finite_controls)) if finite_controls else None,
        "scan_control_median_z": float(np.median(finite_controls)) if finite_controls else None,
        "artifact_masked_pixel_count": int(np.count_nonzero(np.any(artifact_mask, axis=0))),
        "artifact_masked_entry_fraction": float(np.count_nonzero(artifact_mask) / artifact_mask.size),
        "artifact_mask_model": (
            f"mask >{args.strong_residual_sigma} sigma per-frame strong residuals plus static-sky-aligned "
            f"pixels recurring in at least {args.repeated_residual_count} exposures "
            f"at >{args.repeated_residual_sigma} sigma, then masked in all overlapping exposures; "
            f"local noise size {args.local_noise_size}"
            if not args.no_artifact_mask else "disabled"
        ),
        "shift_model": "linear-interpolated subpixel shifts" if not args.integer_pixel else "integer-pixel shifts",
        "weight_model": "spatially varying local inverse variance" if args.local_inverse_variance else "scalar inverse variance per exposure",
        "limitations": [
            "This is an archival validation scan, not yet a joint TESS+ZTF image-likelihood posterior refit.",
        ] if not args.integer_pixel else [
            "Integer-pixel shifts are used for speed; subpixel centering is approximated by the 6-pixel peak window.",
            "This is an archival validation scan, not yet a joint TESS+ZTF image-likelihood posterior refit.",
        ],
    }
    args.out.write_text(json.dumps(json_ready(output), separators=(",", ":"), allow_nan=False) + "\n", encoding="utf-8")
    print(json.dumps(json_ready({
        "best_state": best["state_name"],
        "best_z": best["target"]["z"],
        "best_peak": [best["target"]["x"], best["target"]["y"]],
        "best_control_max_z": best["control_max_z"],
        "scan_control_max_z": output["scan_control_max_z"],
        "exposures": len(rows),
        "runtime_seconds": runtime,
    }), separators=(",", ":"), allow_nan=False), flush=True)


if __name__ == "__main__":
    main()
