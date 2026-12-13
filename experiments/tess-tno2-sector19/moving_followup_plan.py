"""Deterministic moving-followup window planning."""

import numpy as np


def tangent_offsets(ra_deg, dec_deg, reference_ra_deg, reference_dec_deg):
    """Small-angle east/north tangent offsets in degrees."""
    delta_ra = (float(ra_deg) - float(reference_ra_deg) + 180.0) % 360.0 - 180.0
    return [
        delta_ra * float(np.cos(np.radians(float(reference_dec_deg)))),
        float(dec_deg) - float(reference_dec_deg),
    ]


def inverse_tangent_offsets(xi_deg, eta_deg, reference_ra_deg, reference_dec_deg):
    cos_dec = float(np.cos(np.radians(float(reference_dec_deg))))
    return [
        (float(reference_ra_deg) + float(xi_deg) / cos_dec) % 360.0,
        float(reference_dec_deg) + float(eta_deg),
    ]


def velocity_envelope_radius_deg(velocity_covariance_px_day2, pixel_scale_deg, elapsed_days, coverage_sigma=2.0):
    covariance = np.asarray(velocity_covariance_px_day2, dtype=float)
    if covariance.shape != (2, 2):
        raise ValueError("velocity covariance must be a 2x2 matrix")
    eigvals = np.linalg.eigvalsh(covariance)
    if np.min(eigvals) <= 0.0:
        raise ValueError("velocity covariance must be positive definite")
    return float(coverage_sigma) * float(np.sqrt(np.max(eigvals))) * abs(float(elapsed_days)) * float(pixel_scale_deg)


def tile_centers_1d(min_value, max_value, window_width):
    """Deterministic overlapping fixed-width centers covering an interval."""
    lo = float(min_value)
    hi = float(max_value)
    width = float(window_width)
    if width <= 0.0:
        raise ValueError("window width must be positive")
    if hi < lo:
        raise ValueError("interval maximum is below minimum")
    span = hi - lo
    if span <= width:
        return [0.5 * (lo + hi)]
    count = int(np.ceil(span / width))
    if count < 2:
        count = 2
    step = (span - width) / float(count - 1)
    return [lo + 0.5 * width + i * step for i in range(count)]


def plan_tangent_windows(points, radius_deg, window_width_deg, reference_ra_deg, reference_dec_deg):
    """Plan rectangular sky windows covering tangent points plus one radius.

    ``points`` is a list of dictionaries containing ``ra_deg`` and ``dec_deg``.
    The projection is a small-angle tangent approximation suitable for the
    degree-scale followup envelopes considered here.
    """
    if not points:
        raise ValueError("cannot plan windows without prediction points")
    offsets = np.array([
        tangent_offsets(point["ra_deg"], point["dec_deg"], reference_ra_deg, reference_dec_deg)
        for point in points
    ], dtype=float)
    radius = float(radius_deg)
    min_x = float(np.min(offsets[:, 0]) - radius)
    max_x = float(np.max(offsets[:, 0]) + radius)
    min_y = float(np.min(offsets[:, 1]) - radius)
    max_y = float(np.max(offsets[:, 1]) + radius)
    xs = tile_centers_1d(min_x, max_x, window_width_deg)
    ys = tile_centers_1d(min_y, max_y, window_width_deg)
    windows = []
    for yi, y in enumerate(ys):
        for xi, x in enumerate(xs):
            ra, dec = inverse_tangent_offsets(x, y, reference_ra_deg, reference_dec_deg)
            windows.append({
                "window_index": len(windows),
                "tile_x_index": xi,
                "tile_y_index": yi,
                "reference_ra_deg": float(reference_ra_deg),
                "reference_dec_deg": float(reference_dec_deg),
                "center_ra_deg": ra,
                "center_dec_deg": dec,
                "center_xi_deg": float(x),
                "center_eta_deg": float(y),
                "width_deg": float(window_width_deg),
                "height_deg": float(window_width_deg),
                "tangent_bounds_deg": {
                    "xi": [float(x - 0.5 * window_width_deg), float(x + 0.5 * window_width_deg)],
                    "eta": [float(y - 0.5 * window_width_deg), float(y + 0.5 * window_width_deg)],
                },
            })
    return {
        "reference_ra_deg": float(reference_ra_deg),
        "reference_dec_deg": float(reference_dec_deg),
        "radius_deg": radius,
        "point_count": len(points),
        "input_bounds_deg": {
            "xi": [float(np.min(offsets[:, 0])), float(np.max(offsets[:, 0]))],
            "eta": [float(np.min(offsets[:, 1])), float(np.max(offsets[:, 1]))],
        },
        "inflated_bounds_deg": {"xi": [min_x, max_x], "eta": [min_y, max_y]},
        "windows": windows,
    }


def plan_contiguous_track_window(points, radius_deg, pixel_scale_deg, reference_ra_deg,
                                 reference_dec_deg, *, max_size_px, border_px=8):
    """Fit the padded sampled track into one cutout without relying on CCD roll.

    The bounding rectangle's diagonal gives a safe square side under a
    rotation in the local tangent plane. Real FITS coverage can still be
    clipped by a chip edge; this is planning, not a completeness measurement.
    """
    if not points:
        raise ValueError("cannot plan a cutout without track samples")
    radius, scale = float(radius_deg), float(pixel_scale_deg)
    offsets = np.array([
        tangent_offsets(p["ra_deg"], p["dec_deg"], reference_ra_deg, reference_dec_deg)
        for p in points
    ])
    if (not np.isfinite(offsets).all() or not np.isfinite(radius) or radius < 0
            or not np.isfinite(scale) or scale <= 0 or border_px < 0 or max_size_px < 1
            or not -89.0 <= reference_dec_deg <= 89.0):
        raise ValueError("invalid track window geometry")
    lo, hi = offsets.min(axis=0) - radius, offsets.max(axis=0) + radius
    required = max(1, int(np.ceil(np.linalg.norm(hi - lo) / scale))) + 2 * border_px
    if required > max_size_px:
        raise ValueError(f"contiguous track needs {required}px; exceeds limit {max_size_px}px")
    result = plan_tangent_windows(
        points, radius, required * scale, reference_ra_deg, reference_dec_deg,
    )
    result.update({
        "cutout_size_px": required,
        "window_strategy": "contiguous-sampled-track",
        "border_px": border_px,
        "pixel_budget_per_epoch": required**2,
    })
    return result


def window_contains(window, ra_deg, dec_deg):
    if "reference_ra_deg" in window and "tangent_bounds_deg" in window:
        xi, eta = tangent_offsets(ra_deg, dec_deg, window["reference_ra_deg"], window["reference_dec_deg"])
        x_bounds = window["tangent_bounds_deg"]["xi"]
        y_bounds = window["tangent_bounds_deg"]["eta"]
        tolerance = 1e-12
        return bool(
            x_bounds[0] - tolerance <= xi <= x_bounds[1] + tolerance
            and y_bounds[0] - tolerance <= eta <= y_bounds[1] + tolerance
        )
    xi, eta = tangent_offsets(ra_deg, dec_deg, window["center_ra_deg"], window["center_dec_deg"])
    return bool(abs(xi) <= 0.5 * float(window["width_deg"]) and abs(eta) <= 0.5 * float(window["height_deg"]))
