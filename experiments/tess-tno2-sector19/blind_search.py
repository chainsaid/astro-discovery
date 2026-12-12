"""Blind linear-motion search of Gaia-subtracted TESS cutouts.

The scan itself has no access to the published TNO-2 track. For the benchmark,
the track is evaluated only after candidate selection as a post-selection check.
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np
from astropy.time import Time
from numba import njit, prange
from scipy.interpolate import CubicSpline
from scipy.ndimage import gaussian_filter
from scipy.optimize import brentq

import pilot
from orbit_fit import MU_SUN, earth_heliocentric_equatorial, unit_vector
from gaia_pilot import load_residuals, quality_bins


@njit(parallel=True, cache=True)
def scan_curved_velocities(data, weights, tau, vxs, vys, axs, ays, margin):
    """Weighted bilinear shift-and-stack maxima for quadratic curved velocities."""
    nt, ny, nx = data.shape
    nv = len(vxs)
    out = np.empty((nv, 4), dtype=np.float64)
    height = ny - 2 * margin
    width = nx - 2 * margin
    required_weight = 0.9 * np.sum(weights)
    for iv in prange(nv):
        acc = np.zeros((height, width), dtype=np.float64)
        coverage = np.zeros((height, width), dtype=np.float64)
        vx = vxs[iv]
        vy = vys[iv]
        for i in range(nt):
            dx = vx * tau[i] + 0.5 * axs[iv] * tau[i]**2
            dy = vy * tau[i] + 0.5 * ays[iv] * tau[i]**2
            wi = weights[i]
            for oy in range(height):
                y = oy + margin
                sy = y + dy
                y0 = int(np.floor(sy))
                fy = sy - y0
                if y0 < 0 or y0 + 1 >= ny:
                    continue
                for ox in range(width):
                    x = ox + margin
                    sx = x + dx
                    x0 = int(np.floor(sx))
                    fx = sx - x0
                    if x0 < 0 or x0 + 1 >= nx:
                        continue
                    v00 = data[i, y0, x0]
                    v01 = data[i, y0, x0 + 1]
                    v10 = data[i, y0 + 1, x0]
                    v11 = data[i, y0 + 1, x0 + 1]
                    val = ((1 - fy) * ((1 - fx) * v00 + fx * v01) +
                           fy * ((1 - fx) * v10 + fx * v11))
                    acc[oy, ox] += wi * val
                    coverage[oy, ox] += wi
        flat_acc = acc.ravel()
        flat_coverage = coverage.ravel()
        means = np.full(height * width, np.nan, dtype=np.float64)
        valid = np.empty(height * width, dtype=np.float64)
        nvalid = 0
        for ip in range(height * width):
            if flat_coverage[ip] >= required_weight:
                mean = flat_acc[ip] / flat_coverage[ip]
                means[ip] = mean
                valid[nvalid] = mean
                nvalid += 1
        zmax = np.nan
        best = 0
        if nvalid:
            observed = valid[:nvalid]
            med = np.median(observed)
            mad = 1.4826 * np.median(np.abs(observed - med))
            if mad != 0 and np.isfinite(mad):
                best_z = -np.inf
                for ip in range(height * width):
                    if np.isfinite(means[ip]):
                        z = (means[ip] - med) / mad
                        if z > best_z:
                            best_z = z
                            best = ip
                zmax = best_z
        out[iv, 0] = zmax
        out[iv, 1] = best % width + margin
        out[iv, 2] = best // width + margin
        out[iv, 3] = means[best] if nvalid else np.nan
    return out


@njit(parallel=True, cache=True)
def scan_exact_velocities(data, weights, tau, vxs, vys, dx_offsets, dy_offsets, margin):
    """Weighted bilinear shift-and-stack maxima for exact tabulated curved paths."""
    nt, ny, nx = data.shape
    nv = len(vxs)
    out = np.empty((nv, 4), dtype=np.float64)
    height = ny - 2 * margin
    width = nx - 2 * margin
    required_weight = 0.9 * np.sum(weights)
    for iv in prange(nv):
        acc = np.zeros((height, width), dtype=np.float64)
        coverage = np.zeros((height, width), dtype=np.float64)
        vx = vxs[iv]
        vy = vys[iv]
        for i in range(nt):
            dx = vx * tau[i] + dx_offsets[i, iv]
            dy = vy * tau[i] + dy_offsets[i, iv]
            wi = weights[i]
            for oy in range(height):
                y = oy + margin
                sy = y + dy
                y0 = int(np.floor(sy))
                fy = sy - y0
                if y0 < 0 or y0 + 1 >= ny:
                    continue
                for ox in range(width):
                    x = ox + margin
                    sx = x + dx
                    x0 = int(np.floor(sx))
                    fx = sx - x0
                    if x0 < 0 or x0 + 1 >= nx:
                        continue
                    v00 = data[i, y0, x0]
                    v01 = data[i, y0, x0 + 1]
                    v10 = data[i, y0 + 1, x0]
                    v11 = data[i, y0 + 1, x0 + 1]
                    val = ((1 - fy) * ((1 - fx) * v00 + fx * v01) +
                           fy * ((1 - fx) * v10 + fx * v11))
                    acc[oy, ox] += wi * val
                    coverage[oy, ox] += wi
        flat_acc = acc.ravel()
        flat_coverage = coverage.ravel()
        means = np.full(height * width, np.nan, dtype=np.float64)
        valid = np.empty(height * width, dtype=np.float64)
        nvalid = 0
        for ip in range(height * width):
            if flat_coverage[ip] >= required_weight:
                mean = flat_acc[ip] / flat_coverage[ip]
                means[ip] = mean
                valid[nvalid] = mean
                nvalid += 1
        zmax = np.nan
        best = 0
        if nvalid:
            observed = valid[:nvalid]
            med = np.median(observed)
            mad = 1.4826 * np.median(np.abs(observed - med))
            if mad != 0 and np.isfinite(mad):
                best_z = -np.inf
                for ip in range(height * width):
                    if np.isfinite(means[ip]):
                        z = (means[ip] - med) / mad
                        if z > best_z:
                            best_z = z
                            best = ip
                zmax = best_z
        out[iv, 0] = zmax
        out[iv, 1] = best % width + margin
        out[iv, 2] = best // width + margin
        out[iv, 3] = means[best] if nvalid else np.nan
    return out


@njit(parallel=True, cache=True)
def fixed_position_exact_path_values(data, weights, tau, x, y, vxs, vys, dx_offsets, dy_offsets):
    """Weighted path values at one position across the exact curved-velocity grid."""
    nt, ny, nx = data.shape
    nv = len(vxs)
    out = np.empty((nv, 2), dtype=np.float64)
    required_weight = 0.9 * np.sum(weights)
    for iv in prange(nv):
        total = 0.0
        coverage = 0.0
        vx = vxs[iv]
        vy = vys[iv]
        for i in range(nt):
            sx = x + vx * tau[i] + dx_offsets[i, iv]
            sy = y + vy * tau[i] + dy_offsets[i, iv]
            x0 = int(np.floor(sx))
            y0 = int(np.floor(sy))
            if x0 < 0 or y0 < 0 or x0 + 1 >= nx or y0 + 1 >= ny:
                continue
            fx = sx - x0
            fy = sy - y0
            value = ((1 - fy) * ((1 - fx) * data[i, y0, x0] + fx * data[i, y0, x0 + 1]) +
                     fy * ((1 - fx) * data[i, y0 + 1, x0] + fx * data[i, y0 + 1, x0 + 1]))
            total += weights[i] * value
            coverage += weights[i]
        out[iv, 0] = total / coverage if coverage >= required_weight else np.nan
        out[iv, 1] = coverage / np.sum(weights)
    return out


@njit(parallel=True, cache=True)
def scan_velocities(data, weights, tau, vxs, vys, margin):
    """Weighted bilinear shift-and-stack maxima for a grid of linear velocities."""
    return scan_curved_velocities(
        data, weights, tau, vxs, vys,
        np.zeros(len(vxs), dtype=np.float64), np.zeros(len(vxs), dtype=np.float64), margin
    )


def prepare_search_frames(residuals, tm):
    sub, scale, wt = pilot.clean(residuals, tm)
    clipped = np.clip(sub, -8 * scale, 8 * scale) / scale**1.25 * (np.abs(sub) < 20 * scale)
    data = gaussian_filter(clipped, (0, .8, .8))
    return np.ascontiguousarray(data.astype("f4")), np.ascontiguousarray(wt.astype("f8")), scale


def velocity_axis(vmin, vmax, step):
    if step <= 0 or vmax < vmin:
        raise ValueError("velocity grid requires positive step and vmax >= vmin")
    count = int(np.floor((vmax - vmin) / step + 1e-9)) + 1
    values = vmin + step * np.arange(count)
    if np.isclose(values[-1], vmax, rtol=0.0, atol=max(abs(step) * 1e-6, 1e-12)):
        values[-1] = vmax
    return values


def velocity_grid(vx_min, vx_max, vx_step, vy_min, vy_max, vy_step):
    vx = velocity_axis(vx_min, vx_max, vx_step)
    vy = velocity_axis(vy_min, vy_max, vy_step)
    vxs, vys = np.meshgrid(vx, vy)
    return (np.ascontiguousarray(vxs.ravel(), dtype="f8"),
            np.ascontiguousarray(vys.ravel(), dtype="f8"))



def oriented_velocity_grid(direction, min_speed, max_speed, cone_deg, step):
    """Velocity trials in a speed/transverse frame aligned to the parallax direction.

    The grid covers the same physical cone as the legacy rectangular westward
    half-plane without assuming a particular sky-plane orientation.
    """
    direction = np.asarray(direction, dtype=float)
    norm = np.linalg.norm(direction)
    if not np.isfinite(norm) or norm == 0.0:
        raise ValueError("parallax direction must be finite and nonzero")
    along = direction / norm
    perpendicular = np.array([-along[1], along[0]])
    cone = np.radians(float(cone_deg))
    along_min = max(float(step), float(min_speed) * np.cos(cone) - 0.5 * float(step))
    along_values = velocity_axis(along_min, float(max_speed), step)
    transverse_max = float(max_speed) * np.sin(cone) + 0.5 * float(step)
    transverse_values = velocity_axis(-transverse_max, transverse_max, step)
    speed_mesh, transverse_mesh = np.meshgrid(along_values, transverse_values)
    vxs = along[0] * speed_mesh + perpendicular[0] * transverse_mesh
    vys = along[1] * speed_mesh + perpendicular[1] * transverse_mesh
    return (np.ascontiguousarray(vxs.ravel(), dtype="f8"),
            np.ascontiguousarray(vys.ravel(), dtype="f8"))


def center_direction(wcs, shape):
    ny, nx = shape
    ra, dec = wcs.pixel_to_world_values((nx - 1) / 2.0, (ny - 1) / 2.0)
    return float(ra), float(dec), unit_vector(float(ra), float(dec))


def fixed_object_pixel(wcs, jd, object_heliocentric, observer_position=None):
    if observer_position is None:
        observer_position = earth_heliocentric_equatorial(float(jd))
    observer = np.array(observer_position, dtype=float)
    geocentric = np.asarray(object_heliocentric, dtype=float) - observer
    geocentric = geocentric / np.linalg.norm(geocentric)
    ra = float(np.degrees(np.arctan2(geocentric[1], geocentric[0])) % 360.0)
    dec = float(np.degrees(np.arcsin(np.clip(geocentric[2], -1.0, 1.0))))
    return np.array(wcs.world_to_pixel_values(ra, dec), dtype=float)


def fixed_object_path(wcs, reference_jd, rho, center_unit, offsets, observer_position_at=None):
    if observer_position_at is None:
        observer_position_at = lambda jd: earth_heliocentric_equatorial(float(jd))
    earth0 = np.array(observer_position_at(reference_jd), dtype=float)
    object_heliocentric = earth0 + float(rho) * np.asarray(center_unit, dtype=float)
    return np.array([
        fixed_object_pixel(
            wcs,
            float(reference_jd) + float(offset),
            object_heliocentric,
            observer_position=observer_position_at(float(reference_jd) + float(offset)),
        )
        for offset in offsets
    ])


class SectorObserverPath:
    """Exact nonlinear observer-parallax path residual for one TESS sector.

    The best-fitting linear component is intentionally removed because scan trial
    velocities already absorb all linear apparent motion.  The remaining tabulated
    displacement is the nonlinear spacecraft-parallax correction at the reference
    distance.  Parallax scales as inverse distance to very high accuracy here, so
    per-trial paths scale that residual by reference_rho / rho.
    """

    def __init__(self, wcs, reference_epoch_btjd, shape, tau, weights, observer_position_at=None, reference_rho=60.0):
        reference_jd = float(reference_epoch_btjd) + 2457000.0
        _, _, center_unit = center_direction(wcs, shape)
        tau = np.asarray(tau, dtype=float)
        weights = np.asarray(weights, dtype=float)
        nodes = np.union1d(tau, np.array([0.0]))
        path = fixed_object_path(
            wcs, reference_jd, float(reference_rho), center_unit, nodes,
            observer_position_at=observer_position_at,
        )
        node_spline_x = CubicSpline(nodes, path[:, 0], axis=0)
        node_spline_y = CubicSpline(nodes, path[:, 1], axis=0)
        actual = np.vstack([node_spline_x(tau), node_spline_y(tau)]).T
        center = np.array([node_spline_x(0.0), node_spline_y(0.0)], dtype=float)
        displacement = actual - center
        normalized_weights = weights / np.sum(weights)
        mean_t = float(np.sum(normalized_weights * tau))
        variance = float(np.sum(normalized_weights * (tau - mean_t)**2))
        slopes = []
        for dim in range(2):
            mean_d = float(np.sum(normalized_weights * displacement[:, dim]))
            covariance = float(np.sum(
                normalized_weights * (tau - mean_t) * (displacement[:, dim] - mean_d)
            ))
            slopes.append(covariance / variance if variance > 0.0 else 0.0)
        self.linear_slope_px_day = np.array(slopes, dtype=float)
        node_displacement = path - center
        residual_nodes = node_displacement - self.linear_slope_px_day[None, :] * nodes[:, None]
        self.residual_x_spline = CubicSpline(nodes, residual_nodes[:, 0], axis=0)
        self.residual_y_spline = CubicSpline(nodes, residual_nodes[:, 1], axis=0)
        self.reference_rho = float(reference_rho)
        observed_residual = np.vstack([
            self.residual_x_spline(tau),
            self.residual_y_spline(tau),
        ]).T
        magnitude = np.linalg.norm(observed_residual, axis=1)
        self.summary = {
            "reference_rho_au": self.reference_rho,
            "linear_slope_px_day": [float(x) for x in self.linear_slope_px_day],
            "nonlinear_residual_rms_px": float(np.sqrt(np.mean(magnitude**2))),
            "nonlinear_residual_max_px": float(np.max(magnitude)),
        }

    def trial_offsets(self, times, distances_au):
        times = np.asarray(times, dtype=float)
        distances = np.asarray(distances_au, dtype=float)
        scale = self.reference_rho / distances
        dx = self.residual_x_spline(times)[:, None] * scale[None, :]
        dy = self.residual_y_spline(times)[:, None] * scale[None, :]
        return np.ascontiguousarray(dx, dtype="f8"), np.ascontiguousarray(dy, dtype="f8")


def circular_distance_from_speed(speed_pix_day, pixel_scale_deg, min_rho=1.2, max_rho=500.0):
    """Infer circular-orbit distance from the opposition angular-rate approximation."""
    omega = float(speed_pix_day) * float(pixel_scale_deg) * np.pi / 180.0

    def rate(rho):
        return (np.sqrt(MU_SUN) - np.sqrt(MU_SUN / rho)) / (rho - 1.0)

    if omega >= rate(min_rho):
        return float(min_rho)
    if omega <= rate(max_rho):
        return float(max_rho)
    return float(brentq(lambda rho: rate(rho) - omega, min_rho, max_rho, xtol=1e-8))


def pixel_scale_deg(wcs, shape):
    ny, nx = shape
    x0 = (nx - 1) / 2.0
    y0 = (ny - 1) / 2.0
    ra0, dec0 = wcs.pixel_to_world_values(x0, y0)
    ra1, dec1 = wcs.pixel_to_world_values(x0 + 1.0, y0)
    ra2, dec2 = wcs.pixel_to_world_values(x0, y0 + 1.0)
    cos_dec = np.cos(np.radians(dec0))
    sx = np.hypot(((ra1 - ra0 + 180.0) % 360.0 - 180.0) * cos_dec, dec1 - dec0)
    sy = np.hypot(((ra2 - ra0 + 180.0) % 360.0 - 180.0) * cos_dec, dec2 - dec0)
    return float((sx + sy) / 2.0)


def fit_quadratic_path(path, offsets, weights=None):
    """Weighted quadratic coefficients [intercept, velocity, acceleration] for a pixel path."""
    offsets = np.asarray(offsets, dtype=float)
    design = np.vstack([np.ones_like(offsets), offsets, 0.5 * offsets**2]).T
    if weights is None:
        weighted_design = design
        weighted_x = path[:, 0]
        weighted_y = path[:, 1]
    else:
        norm = np.sqrt(np.asarray(weights, dtype=float) / np.sum(weights))
        weighted_design = design * norm[:, None]
        weighted_x = path[:, 0] * norm
        weighted_y = path[:, 1] * norm
    cx = np.linalg.lstsq(weighted_design, weighted_x, rcond=None)[0]
    cy = np.linalg.lstsq(weighted_design, weighted_y, rcond=None)[0]
    return cx, cy


def parallax_geometry(
    wcs,
    reference_epoch_btjd,
    shape,
    rho_grid=(20.0, 30.0, 45.0, 70.0, 110.0, 170.0),
    observer_position_at=None,
    fit_offsets=None,
    fit_weights=None,
):
    """Parallax direction and quadratic curved-path coefficients for circular-orbit distances.

    Without fit offsets this preserves the legacy local +/-1 day finite-difference
    approximation.  Scans of full TESS sectors should pass the frame-time offsets so
    coefficients represent the best quadratic approximation over the actual baseline;
    this matters for TESS because the spacecraft's highly eccentric Earth orbit is not
    locally quadratic over a whole sector.
    """
    reference_jd = float(reference_epoch_btjd) + 2457000.0
    ra, dec, center_unit = center_direction(wcs, shape)
    rho_grid = np.array(rho_grid, dtype=float)
    use_sector_fit = fit_offsets is not None
    ax_grid = []
    ay_grid = []
    if use_sector_fit:
        fit_offsets = np.asarray(fit_offsets, dtype=float)
        direction_path = fixed_object_path(
            wcs, reference_jd, 60.0, center_unit, fit_offsets,
            observer_position_at=observer_position_at,
        )
        cx, cy = fit_quadratic_path(direction_path, fit_offsets, weights=fit_weights)
        parallax_direction = np.array([cx[1], cy[1]], dtype=float)
    else:
        half_step = 0.5
        path = fixed_object_path(
            wcs, reference_jd, 60.0, center_unit, [-half_step, half_step],
            observer_position_at=observer_position_at,
        )
        parallax_direction = path[1] - path[0]
    norm = np.linalg.norm(parallax_direction)
    if not np.isfinite(norm) or norm == 0:
        raise ValueError("parallax direction is zero or non-finite")
    parallax_direction = parallax_direction / norm
    for rho in rho_grid:
        if use_sector_fit:
            path = fixed_object_path(
                wcs, reference_jd, float(rho), center_unit, fit_offsets,
                observer_position_at=observer_position_at,
            )
            cx, cy = fit_quadratic_path(path, fit_offsets, weights=fit_weights)
            ax_grid.append(float(cx[2]))
            ay_grid.append(float(cy[2]))
        else:
            plus, minus, center = fixed_object_path(
                wcs, reference_jd, float(rho), center_unit, [1.0, -1.0, 0.0],
                observer_position_at=observer_position_at,
            )
            acceleration = plus + minus - 2.0 * center
            ax_grid.append(float(acceleration[0]))
            ay_grid.append(float(acceleration[1]))
    return {
        "reference_ra_deg": ra,
        "reference_dec_deg": dec,
        "parallax_direction_px_day": [float(x) for x in parallax_direction],
        "rho_grid_au": [float(x) for x in rho_grid],
        "ax_grid_px_day2": ax_grid,
        "ay_grid_px_day2": ay_grid,
        "coefficient_fit": "sector-baseline weighted quadratic" if use_sector_fit else "local +/-1 day finite difference",
    }


def curved_coefficients(geometry, distances_au):
    inverse_grid = 1.0 / np.array(geometry["rho_grid_au"], dtype=float)
    order = np.argsort(inverse_grid)
    inverse_grid = inverse_grid[order]
    ax_grid = np.array(geometry["ax_grid_px_day2"], dtype=float)[order]
    ay_grid = np.array(geometry["ay_grid_px_day2"], dtype=float)[order]
    inverse = 1.0 / np.asarray(distances_au, dtype=float)
    return (
        np.ascontiguousarray(np.interp(inverse, inverse_grid, ax_grid), dtype="f8"),
        np.ascontiguousarray(np.interp(inverse, inverse_grid, ay_grid), dtype="f8"),
    )


def cone_domain(vxs, vys, direction, min_speed=1.0, max_speed=6.0, max_angle_deg=30.0):
    speeds = np.hypot(vxs, vys)
    direction = np.asarray(direction, dtype=float) / np.linalg.norm(direction)
    cos_angle = (vxs * direction[0] + vys * direction[1]) / np.maximum(speeds, 1e-12)
    return (
        (speeds >= float(min_speed))
        & (speeds <= float(max_speed))
        & (cos_angle >= np.cos(np.radians(float(max_angle_deg))))
    )


def physical_domain(vxs, vys, min_west_speed=1.0, max_speed=3.2, max_vy_ratio=0.1):
    speed = np.hypot(vxs, vys)
    return (vxs <= -min_west_speed) & (speed <= max_speed) & (np.abs(vys) <= max_vy_ratio * np.abs(vxs))


def rows_from_scan(out, vxs, vys, axs=None, ays=None):
    return [
        {
            "z": float(out[i, 0]),
            "x": int(out[i, 1]),
            "y": int(out[i, 2]),
            "vx": float(vxs[i]),
            "vy": float(vys[i]),
            "weighted_mean": float(out[i, 3]),
            **({"ax": float(axs[i]), "ay": float(ays[i])} if axs is not None and ays is not None else {}),
        }
        for i in range(len(out))
    ]


def scan_sort_key(row):
    z = row.get("z")
    return z if z is not None and np.isfinite(z) else -np.inf


def cluster_candidates(rows, max_candidates=10, position_radius=5.0):
    """Merge repeated finite velocity samples that land at the same reference position."""
    selected = []
    for row in sorted(rows, key=scan_sort_key, reverse=True):
        if row.get("z") is None or not np.isfinite(row.get("z")) or row.get("x") is None or row.get("y") is None:
            continue
        duplicate = any((row["x"] - kept["x"])**2 + (row["y"] - kept["y"])**2 <= position_radius**2
                        for kept in selected)
        if not duplicate:
            selected.append(dict(row, rank=len(selected) + 1))
            if len(selected) >= max_candidates:
                break
    return selected


def summarize_scan(out, vxs, vys, domain, max_candidates=10, axs=None, ays=None):
    rows = rows_from_scan(out, vxs, vys, axs=axs, ays=ays)
    domain_rows = [row for row, keep in zip(rows, domain) if keep]
    ordered = sorted(domain_rows, key=scan_sort_key, reverse=True)
    return {
        "trial_count": int(len(rows)),
        "domain_trial_count": int(len(domain_rows)),
        "top": ordered[:20],
        "clustered_candidates": cluster_candidates(domain_rows, max_candidates=max_candidates),
    }


def fitted_truth_track(tm, wcs, reference_epoch, observer_positions=None):
    """Benchmark-only comparison, evaluated after the blind candidate selection."""
    track = pilot.model(
        Time(tm + 2457000, format="jd", scale="tdb"), wcs,
        observer_positions=observer_positions,
    )
    design = np.vstack([tm - reference_epoch, np.ones_like(tm)]).T
    vx, x0 = np.linalg.lstsq(design, track[0], rcond=None)[0]
    vy, y0 = np.linalg.lstsq(design, track[1], rcond=None)[0]
    return {"vx": float(vx), "vy": float(vy), "x": float(x0), "y": float(y0)}


def match_truth(candidates, truth):
    matches = []
    for candidate in candidates:
        position_error = float(np.hypot(candidate["x"] - truth["x"], candidate["y"] - truth["y"]))
        candidate_vx, candidate_vy = candidate.get("mean_vx", candidate["vx"]), candidate.get("mean_vy", candidate["vy"])
        velocity_error = float(np.hypot(candidate_vx - truth["vx"], candidate_vy - truth["vy"]))
        matches.append(dict(candidate, position_error_px=position_error,
                            velocity_error_px_per_day=velocity_error))
    return matches


def nearest_truth_trial(out, vxs, vys, domain, truth, axs=None, ays=None, slope_offset=0.0, grid_truth=None):
    grid_truth = grid_truth or truth
    nearest = int(np.argmin((vxs - grid_truth["vx"])**2 + (vys - grid_truth["vy"])**2))
    row = {
        "z": float(out[nearest, 0]),
        "x": int(out[nearest, 1]),
        "y": int(out[nearest, 2]),
        "vx": float(vxs[nearest]),
        "vy": float(vys[nearest]),
        "weighted_mean": float(out[nearest, 3]),
        **({"ax": float(axs[nearest]), "ay": float(ays[nearest])} if axs is not None and ays is not None else {}),
    }
    row["in_domain"] = bool(domain[nearest])
    finite_z = np.isfinite(out[:, 0])
    row["rank_in_domain"] = int(np.count_nonzero((out[:, 0] > out[nearest, 0]) & domain & finite_z) + 1) if domain[nearest] and np.isfinite(out[nearest, 0]) else None
    row["mean_vx"], row["mean_vy"] = mean_motion_velocity(row, slope_offset)
    row["position_error_px"] = float(np.hypot(row["x"] - truth["x"], row["y"] - truth["y"]))
    row["velocity_error_px_per_day"] = float(np.hypot(row["mean_vx"] - truth["vx"], row["mean_vy"] - truth["vy"]))
    return row


def quadratic_slope_offset(tau, weights):
    """Time offset converting quadratic reference velocities to linear-regression mean rates."""
    tau = np.asarray(tau, dtype=float)
    weights = np.asarray(weights, dtype=float)
    weights = weights / np.sum(weights)
    mean_t = float(np.sum(weights * tau))
    moment2 = float(np.sum(weights * tau**2))
    moment3 = float(np.sum(weights * tau**3))
    variance = moment2 - mean_t**2
    if variance <= 0:
        return 0.0
    covariance_t_t2 = moment3 - mean_t * moment2
    return float(0.5 * covariance_t_t2 / variance)


def mean_motion_velocity(candidate, slope_offset):
    """Linear-regression mean velocity of a quadratic candidate over the sector."""
    ax = float(candidate.get("ax", candidate.get("quadratic_x_px_day2", 0.0)))
    ay = float(candidate.get("ay", candidate.get("quadratic_y_px_day2", 0.0)))
    return (
        float(candidate["vx"] + ax * slope_offset),
        float(candidate["vy"] + ay * slope_offset),
    )


def candidate_displacement(tau, candidate):
    ax = float(candidate.get("ax", candidate.get("quadratic_x_px_day2", 0.0)))
    ay = float(candidate.get("ay", candidate.get("quadratic_y_px_day2", 0.0)))
    return np.array([
        float(candidate["vx"]) * tau + 0.5 * ax * tau**2,
        float(candidate["vy"]) * tau + 0.5 * ay * tau**2,
    ])


def time_reversed_candidate(candidate):
    row = dict(candidate)
    row["ax"] = -float(candidate.get("ax", candidate.get("quadratic_x_px_day2", 0.0)))
    row["ay"] = -float(candidate.get("ay", candidate.get("quadratic_y_px_day2", 0.0)))
    return row


def fixed_trial_split_scores(data, weights, tau, candidate):
    """Fixed-pixel temporal-split score for a post-selected candidate."""
    yy, xx = np.indices(data.shape[1:])
    ann = ((xx - candidate["x"])**2 + (yy - candidate["y"])**2 >= 9**2) & \
          ((xx - candidate["x"])**2 + (yy - candidate["y"])**2 <= 20**2)
    displacement = candidate_displacement(tau, candidate)
    scores = []
    for label, use in [("first", tau <= 0), ("second", tau > 0)]:
        stacked = pilot.stack(data[use], weights[use], displacement[:, use])
        sigma = pilot.mad(stacked[ann])
        scores.append({
            "split": label,
            "fixed_pixel_score": float((stacked[candidate["y"], candidate["x"]] - np.nanmedian(stacked[ann])) / sigma),
        })
    return scores


def fixed_trial_scores(data, weights, tau, candidate):
    yy, xx = np.indices(data.shape[1:])
    ann = ((xx - candidate["x"])**2 + (yy - candidate["y"])**2 >= 9**2) & \
          ((xx - candidate["x"])**2 + (yy - candidate["y"])**2 <= 20**2)
    displacement = candidate_displacement(tau, candidate)
    stacked = pilot.stack(data, weights, displacement)
    sigma = pilot.mad(stacked[ann])
    return {
        "full_fixed_pixel_score": float((stacked[candidate["y"], candidate["x"]] - np.nanmedian(stacked[ann])) / sigma),
        "splits": fixed_trial_split_scores(data, weights, tau, candidate),
        "segments": segmented_fixed_trial_scores(data, weights, tau, candidate),
    }


def stacked_pixel_measurement(data, weights, tau, candidate, use):
    yy, xx = np.indices(data.shape[1:])
    ann = ((xx - candidate["x"])**2 + (yy - candidate["y"])**2 >= 9**2) & \
          ((xx - candidate["x"])**2 + (yy - candidate["y"])**2 <= 20**2)
    displacement = candidate_displacement(tau, candidate)
    stacked = pilot.stack(data[use], weights[use], displacement[:, use])
    local = stacked[ann]
    background = float(np.nanmedian(local))
    sigma = pilot.mad(local)
    flux = float(stacked[candidate["y"], candidate["x"]] - background)
    return {
        "flux": flux,
        "background": background,
        "local_mad": float(sigma),
        "score": float(flux / sigma) if sigma and np.isfinite(sigma) else None,
        "frames": int(np.count_nonzero(use)),
    }


def segment_masks(tau, count=6):
    order = np.argsort(tau)
    return [
        np.isin(np.arange(len(tau)), indices)
        for indices in np.array_split(order, count)
        if len(indices)
    ]


def segmented_fixed_trial_scores(data, weights, tau, candidate, count=6):
    masks = segment_masks(tau, count=count)
    rows = []
    for index, mask in enumerate(masks):
        rows.append(dict(segment=index, **stacked_pixel_measurement(data, weights, tau, candidate, mask)))
    measured_indices = [
        index for index, row in enumerate(rows)
        if np.isfinite(row["flux"]) and np.isfinite(row["local_mad"]) and row["local_mad"] > 0.0
    ]
    flux = np.array([rows[index]["flux"] for index in measured_indices])
    sigma = np.array([max(rows[index]["local_mad"], 1e-12) for index in measured_indices])
    if len(measured_indices) >= 2:
        inverse_variance = 1.0 / sigma**2
        mean = float(np.sum(flux * inverse_variance) / np.sum(inverse_variance))
        # Han et al. allow a 30% flux-scatter term in addition to the measurement
        # noise before applying the segment-consistency chi2 cut.  The scatter
        # allowance scales with the flux measured in each segment.
        effective_sigma = np.sqrt(sigma**2 + (0.30 * np.abs(flux))**2)
        chi2_dof = float(np.sum(((flux - mean) / effective_sigma)**2) / max(len(measured_indices) - 1, 1))
    else:
        chi2_dof = None
    if measured_indices:
        strongest = int(measured_indices[int(np.argmax(flux))])
        keep = np.ones(len(tau), dtype=bool)
        strongest_times = masks[strongest]
        keep[strongest_times] = False
        without = stacked_pixel_measurement(data, weights, tau, candidate, keep)
    else:
        strongest = None
        without = {"score": None}
    full = stacked_pixel_measurement(data, weights, tau, candidate, np.ones(len(tau), dtype=bool))
    full_score = full["score"] or 0.0
    return {
        "count": int(len(rows)),
        "measured_count": int(len(measured_indices)),
        "flux_chi2_per_dof": chi2_dof,
        "scatter_allowance_fraction": 0.30,
        "strongest_segment": strongest,
        "without_strongest_score": without["score"],
        "without_strongest_fraction_of_full": float((without["score"] or 0.0) / full_score) if full_score and without["score"] is not None else None,
        "rows": rows,
    }


def reversed_time_frames(data, weights, tau):
    """Reverse time while preserving the correspondence between frames and cadence."""
    return data[::-1].copy(), weights[::-1].copy(), np.ascontiguousarray(-tau[::-1])


def candidate_fixed_trial_scores(data, weights, tau, candidates, max_candidates=3):
    rows = []
    for candidate in candidates[:max_candidates]:
        stationary = dict(candidate, vx=0.0, vy=0.0, ax=0.0, ay=0.0)
        reversed_data, reversed_weights, reversed_tau = reversed_time_frames(data, weights, tau)
        rows.append({
            "rank": candidate["rank"],
            "x": candidate["x"],
            "y": candidate["y"],
            "vx": candidate["vx"],
            "vy": candidate["vy"],
            **{key: candidate[key] for key in ("z", "ax", "ay", "mean_vx", "mean_vy") if key in candidate},
            "forward_time": fixed_trial_scores(data, weights, tau, candidate),
            "reversed_time": fixed_trial_scores(reversed_data, reversed_weights, reversed_tau, time_reversed_candidate(candidate)),
            "stationary_velocity": fixed_trial_scores(data, weights, tau, stationary),
        })
    return rows


def json_ready(value):
    if isinstance(value, float):
        return value if np.isfinite(value) else None
    if isinstance(value, dict):
        return {key: json_ready(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_ready(item) for item in value]
    return value


def scan_one(data, weights, tau, vxs, vys, margin, label):
    started = time.time()
    out = scan_velocities(data, weights, tau, vxs, vys, margin)
    print(f"{label}: scanned {len(vxs)} velocities in {time.time() - started:.1f}s", flush=True)
    return out


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("fits", type=Path)
    parser.add_argument("--gaia-cache", type=Path, default=Path("gaia-dr3-cache.ecsv"))
    parser.add_argument("--residual-cache", type=Path, default=Path("gaia-residual-cache.npz"))
    parser.add_argument("--out", type=Path, default=Path("blind-results"))
    parser.add_argument("--bin-hours", type=float, default=3.0)
    parser.add_argument("--background-outlier-sigma", type=float, default=3.0)
    parser.add_argument("--vx-min", type=float, default=-3.0)
    parser.add_argument("--vx-max", type=float, default=3.0)
    parser.add_argument("--vx-step", type=float, default=0.03)
    parser.add_argument("--vy-min", type=float, default=-0.75)
    parser.add_argument("--vy-max", type=float, default=0.75)
    parser.add_argument("--vy-step", type=float, default=0.03)
    parser.add_argument("--margin", type=int, default=8)
    parser.add_argument("--min-west-speed", type=float, default=1.0)
    parser.add_argument("--max-speed", type=float, default=3.2)
    parser.add_argument("--max-vy-ratio", type=float, default=0.1,
                        help="ecliptic-like path prior; pure ecliptic-longitude motion has |Dec/RA| rate ratio about 0.061 for this field")
    parser.add_argument("--no-time-controls", action="store_true")
    parser.add_argument("--seed", type=int, default=4)
    args = parser.parse_args()

    args.out.mkdir(exist_ok=True, parents=True)
    source, wcs, meta, residuals, coefficients = load_residuals(
        args.fits, args.gaia_cache, args.residual_cache, bin_hours=args.bin_hours
    )
    use_bins, rejection_meta = quality_bins(
        residuals, coefficients, background_sigma=args.background_outlier_sigma
    )
    tm = source.time[use_bins]
    data, weights, _ = prepare_search_frames(residuals[use_bins], tm)
    reference_epoch = float(np.median(source.time))
    tau = tm - reference_epoch
    vxs, vys = velocity_grid(args.vx_min, args.vx_max, args.vx_step,
                             args.vy_min, args.vy_max, args.vy_step)
    domain = physical_domain(vxs, vys, args.min_west_speed, args.max_speed, args.max_vy_ratio)

    forward = scan_one(data, weights, tau, vxs, vys, args.margin, "forward-time")
    result = {
        "mode": "blind linear-motion scan; benchmark truth compared only after selection",
        "search_domain": {
            "vx_min": args.vx_min, "vx_max": args.vx_max, "vx_step": args.vx_step,
            "vy_min": args.vy_min, "vy_max": args.vy_max, "vy_step": args.vy_step,
            "physical_selection": f"vx <= {-args.min_west_speed}, hypot(vx, vy) <= {args.max_speed}, |vy| <= {args.max_vy_ratio}|vx|",
        },
        "input_bins": int(len(source.time)),
        "retained_bins": int(len(tm)),
        "reference_epoch_btjd": reference_epoch,
        **rejection_meta,
        **meta,
    }
    result["forward_time"] = summarize_scan(forward, vxs, vys, domain)

    domain_index = np.flatnonzero(domain)
    domain_vxs = np.ascontiguousarray(vxs[domain_index])
    domain_vys = np.ascontiguousarray(vys[domain_index])
    controls = {}
    if not args.no_time_controls:
        reversed_data, reversed_weights, reversed_tau = reversed_time_frames(data, weights, tau)
        reversed_out = scan_one(reversed_data, reversed_weights, reversed_tau, domain_vxs, domain_vys,
                                args.margin, "reversed-time control")
        rng = np.random.default_rng(args.seed)
        scrambled_tau = np.ascontiguousarray(tau[rng.permutation(len(tau))])
        permuted_out = scan_one(data, weights, scrambled_tau,
                                domain_vxs, domain_vys, args.margin, "scrambled-time control")
        full_domain = np.ones(len(domain_vxs), dtype=bool)
        controls = {
            "reversed_time": summarize_scan(reversed_out, domain_vxs, domain_vys, full_domain),
            "permuted_time": summarize_scan(permuted_out, domain_vxs, domain_vys, full_domain),
            "note": "Time controls destroy the correspondence between frames and linearly increasing displacement while retaining frame noise/systematic content; they are diagnostics, not calibrated false-alarm probabilities.",
        }
        result["time_controls"] = controls

    truth = fitted_truth_track(tm, wcs, reference_epoch)
    result["post_selection_benchmark_truth"] = truth
    result["post_selection_candidate_matches"] = match_truth(
        result["forward_time"]["clustered_candidates"], truth
    )
    result["post_selection_nearest_truth_trial"] = nearest_truth_trial(forward, vxs, vys, domain, truth)
    result["post_selection_candidate_fixed_trial_scores"] = candidate_fixed_trial_scores(
        data, weights, tau, result["forward_time"]["clustered_candidates"]
    )
    nearest = result["post_selection_nearest_truth_trial"]
    stationary = dict(nearest, vx=0.0, vy=0.0, ax=0.0, ay=0.0)
    reversed_data, reversed_weights, reversed_tau = reversed_time_frames(data, weights, tau)
    result["post_selection_nearest_truth_fixed_trial_scores"] = {
        "forward_time": fixed_trial_scores(data, weights, tau, nearest),
        "reversed_time": fixed_trial_scores(reversed_data, reversed_weights, reversed_tau, time_reversed_candidate(nearest)),
        "stationary_velocity": fixed_trial_scores(data, weights, tau, stationary),
    }

    (args.out / "blind-metrics.json").write_text(json.dumps(json_ready(result), separators=(",", ":"), allow_nan=False) + "\n", encoding="utf-8")
    np.savez_compressed(args.out / "blind-scan-rows.npz", forward=forward, vxs=vxs, vys=vys, domain=domain)
    print(json.dumps(json_ready({
        "top_domain_candidate": result["forward_time"]["top"][0],
        "benchmark_truth": truth,
        "top_match": result["post_selection_candidate_matches"][0],
        "nearest_truth_trial": result["post_selection_nearest_truth_trial"],
    }), separators=(",", ":"), allow_nan=False), flush=True)


if __name__ == "__main__":
    main()
