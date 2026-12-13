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


def plan_tangent_rectangle(points, radius_deg, pixel_scale_deg, reference_ra_deg, reference_dec_deg,
                           scan_margin_px=8, edge_padding_px=1, rotation_guard_deg=10.0):
    """Plan one search-aware rectangular pixel window covering a tangent envelope.

    The sky envelope is defined in east/north tangent coordinates.  TESS pixel
    axes can be rotated relative to those coordinates, so the axis-aligned
    pixel dimensions include a configurable rotation guard before adding the
    scanner's integer-seed margin.
    """
    if not points:
        raise ValueError("cannot plan windows without prediction points")
    pixel_scale = float(pixel_scale_deg)
    if pixel_scale <= 0.0:
        raise ValueError("pixel scale must be positive")
    offsets = np.array([
        tangent_offsets(point["ra_deg"], point["dec_deg"], reference_ra_deg, reference_dec_deg)
        for point in points
    ], dtype=float)
    radius = float(radius_deg)
    min_x = float(np.min(offsets[:, 0]) - radius)
    max_x = float(np.max(offsets[:, 0]) + radius)
    min_y = float(np.min(offsets[:, 1]) - radius)
    max_y = float(np.max(offsets[:, 1]) + radius)
    center_x = 0.5 * (min_x + max_x)
    center_y = 0.5 * (min_y + max_y)
    span_x_px = (max_x - min_x) / pixel_scale
    span_y_px = (max_y - min_y) / pixel_scale
    guard = float(np.radians(float(rotation_guard_deg)))
    cos_guard = abs(float(np.cos(guard)))
    sin_guard = abs(float(np.sin(guard)))
    border_px = 2 * (int(scan_margin_px) + int(edge_padding_px))
    width_px = int(np.ceil(span_x_px * cos_guard + span_y_px * sin_guard)) + border_px
    height_px = int(np.ceil(span_x_px * sin_guard + span_y_px * cos_guard)) + border_px
    width_deg = float(width_px) * pixel_scale
    height_deg = float(height_px) * pixel_scale
    ra, dec = inverse_tangent_offsets(center_x, center_y, reference_ra_deg, reference_dec_deg)
    window = {
        "window_index": 0,
        "tile_x_index": 0,
        "tile_y_index": 0,
        "reference_ra_deg": float(reference_ra_deg),
        "reference_dec_deg": float(reference_dec_deg),
        "center_ra_deg": ra,
        "center_dec_deg": dec,
        "center_xi_deg": float(center_x),
        "center_eta_deg": float(center_y),
        "width_deg": width_deg,
        "height_deg": height_deg,
        "width_px": int(width_px),
        "height_px": int(height_px),
        "tangent_bounds_deg": {
            "xi": [float(center_x - 0.5 * width_deg), float(center_x + 0.5 * width_deg)],
            "eta": [float(center_y - 0.5 * height_deg), float(center_y + 0.5 * height_deg)],
        },
    }
    return {
        "layout": "search-aware-rectangle",
        "reference_ra_deg": float(reference_ra_deg),
        "reference_dec_deg": float(reference_dec_deg),
        "radius_deg": radius,
        "point_count": len(points),
        "input_bounds_deg": {
            "xi": [float(np.min(offsets[:, 0])), float(np.max(offsets[:, 0]))],
            "eta": [float(np.min(offsets[:, 1])), float(np.max(offsets[:, 1]))],
        },
        "inflated_bounds_deg": {"xi": [min_x, max_x], "eta": [min_y, max_y]},
        "scan_margin_px": int(scan_margin_px),
        "edge_padding_px": int(edge_padding_px),
        "rotation_guard_deg": float(rotation_guard_deg),
        "windows": [window],
    }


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
