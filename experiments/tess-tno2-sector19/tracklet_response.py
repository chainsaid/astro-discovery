"""Local scan-response diagnostics for moving tracklets.

These utilities measure how the production matched-filter response changes near
one detection.  They are diagnostics, not posterior machinery: the scan uses
correlated cleaned residuals, so quadratic widths and rho profiles must not be
read as calibrated Bayesian covariances without injection validation.
"""

import numpy as np


def quadratic_velocity_response(vxs, vys, snr, noise_scale_factor=1.0, fit_radius=0.06):
    """Fit a local quadratic response surface around the maximum S/N.

    Returns the positive-definite response curvature and a linearized width
    estimate.  The width uses the empirical random-path noise scale to convert
    nominal matched-filter units back to the scan noise scale; it is a local
    response diagnostic, not a posterior covariance.
    """
    vxs = np.asarray(vxs, dtype=float)
    vys = np.asarray(vys, dtype=float)
    snr = np.asarray(snr, dtype=float)
    finite = np.isfinite(vxs) & np.isfinite(vys) & np.isfinite(snr)
    if np.count_nonzero(finite) < 10:
        raise ValueError("not enough finite velocity-response samples")
    vxs = vxs[finite]
    vys = vys[finite]
    snr = snr[finite]
    imax = int(np.argmax(snr))
    center_vx = float(vxs[imax])
    center_vy = float(vys[imax])
    dx = vxs - center_vx
    dy = vys - center_vy
    select = dx**2 + dy**2 <= float(fit_radius)**2
    if np.count_nonzero(select) < 10:
        raise ValueError("not enough samples inside the quadratic fit radius")
    dx = dx[select]
    dy = dy[select]
    z = snr[select]
    design = np.column_stack([
        np.ones(len(dx)), dx, dy, 0.5 * dx**2, dx * dy, 0.5 * dy**2,
    ])
    coefficients, *_ = np.linalg.lstsq(design, z, rcond=None)
    peak, linear_x, linear_y, curve_xx, curve_xy, curve_yy = [float(v) for v in coefficients]
    curvature = -np.array([[curve_xx, curve_xy], [curve_xy, curve_yy]], dtype=float)
    eigvals = np.linalg.eigvalsh(curvature)
    if not np.all(np.isfinite(curvature)) or np.min(eigvals) <= 0.0 or peak <= 0.0:
        raise ValueError("local velocity response is not a positive quadratic peak")
    noise_scale = max(float(noise_scale_factor), 1e-12)
    covariance = noise_scale**2 * np.linalg.inv(float(peak + 0.5 * np.array([linear_x, linear_y]) @ np.linalg.solve(curvature, np.array([linear_x, linear_y]))) * curvature)
    eigvals_cov = np.linalg.eigvalsh(covariance)
    if np.min(eigvals_cov) <= 0.0:
        raise ValueError("linearized velocity covariance is not positive definite")
    linear = np.array([linear_x, linear_y], dtype=float)
    vertex_offset = -np.linalg.solve(curvature, linear)
    vertex_peak = float(peak + 0.5 * linear @ np.linalg.solve(curvature, linear))
    correlation = float(covariance[0, 1] / np.sqrt(covariance[0, 0] * covariance[1, 1]))
    return {
        "grid_peak_vx_px_day": center_vx,
        "grid_peak_vy_px_day": center_vy,
        "peak_vx_px_day": float(center_vx + vertex_offset[0]),
        "peak_vy_px_day": float(center_vy + vertex_offset[1]),
        "continuous_vertex_offset_px_day": vertex_offset.tolist(),
        "peak_raw_matched_filter_snr": float(snr[imax]),
        "quadratic_peak_snr": vertex_peak,
        "quadratic_grid_center_snr": peak,
        "linear_coefficients": [linear_x, linear_y],
        "curvature_snr_per_px_day2": curvature.tolist(),
        "curvature_eigenvalues": eigvals.tolist(),
        "noise_scale_factor": noise_scale,
        "linearized_covariance_px_day2": covariance.tolist(),
        "linearized_sigma_px_day": [float(np.sqrt(covariance[0, 0])), float(np.sqrt(covariance[1, 1]))],
        "linearized_correlation": correlation,
        "fit_radius_px_day": float(fit_radius),
        "fit_sample_count": int(len(z)),
    }


def physical_scan_velocity(raw_velocity, observer_linear_slope, reference_rho_au, distance_au):
    """Raw scan velocity implied by fixed physical linear velocity at one distance."""
    return np.asarray(raw_velocity, dtype=float) - np.asarray(observer_linear_slope, dtype=float) * (
        float(reference_rho_au) / float(distance_au)
    )


def raw_scan_velocity(physical_velocity, observer_linear_slope, reference_rho_au, distance_au):
    """Invert physical_scan_velocity for the scan coefficient at one distance."""
    return np.asarray(physical_velocity, dtype=float) + np.asarray(observer_linear_slope, dtype=float) * (
        float(reference_rho_au) / float(distance_au)
    )
