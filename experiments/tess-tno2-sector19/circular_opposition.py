"""Circular-opposition distance triage for scan tracklets.

The exact scan's linear observer-path term is degenerate with heliocentric
motion.  A circular-opposition triage prior breaks that degeneracy because the
object's transverse circular motion is a fixed fraction `1/sqrt(rho)` of the
opposition observer term along the same axis.  This is a model-dependent
triage estimate, not a general distance posterior.
"""

import numpy as np


def observer_axis(linear_slope_px_day):
    slope = np.asarray(linear_slope_px_day, dtype=float)
    norm = float(np.linalg.norm(slope))
    if not np.isfinite(norm) or norm <= 0.0:
        raise ValueError("observer linear slope must be finite and nonzero")
    return slope / norm, norm


def circular_opposition_scan_speed(distance_au, observer_linear_slope_px_day, reference_rho_au):
    """Signed scan speed along the observer-path direction under circular opposition."""
    rho = float(distance_au)
    if rho <= 1.0:
        raise ValueError("circular-opposition triage requires distance_au > 1")
    _, slope_norm = observer_axis(observer_linear_slope_px_day)
    observer_term = slope_norm * float(reference_rho_au) / rho
    return float(observer_term * (1.0 - rho**-0.5))


def solve_circular_opposition(scan_vx, scan_vy, observer_linear_slope_px_day, reference_rho_au,
                              min_distance_au=5.0, max_distance_au=500.0):
    """Solve scan speed for rho under the circular-opposition triage prior."""
    unit, _ = observer_axis(observer_linear_slope_px_day)
    velocity = np.array([scan_vx, scan_vy], dtype=float)
    signed_speed = float(np.dot(velocity, unit))
    perpendicular = np.array([-unit[1], unit[0]])
    perpendicular_speed = float(np.dot(velocity, perpendicular))
    if signed_speed <= 0.0:
        raise ValueError("scan velocity points opposite the observer-parallax direction")

    def residual(rho):
        return circular_opposition_scan_speed(rho, observer_linear_slope_px_day, reference_rho_au) - signed_speed

    lo = float(min_distance_au)
    hi = float(max_distance_au)
    flo = residual(lo)
    fhi = residual(hi)
    if flo < 0.0 or fhi > 0.0:
        raise ValueError("circular-opposition scan speed is outside the distance grid")
    for _ in range(100):
        mid = 0.5 * (lo + hi)
        value = residual(mid)
        if value > 0.0:
            lo = mid
        else:
            hi = mid
    rho = 0.5 * (lo + hi)
    return {
        "distance_au": float(rho),
        "signed_observer_axis_speed_px_day": signed_speed,
        "perpendicular_speed_px_day": perpendicular_speed,
        "model_speed_px_day": circular_opposition_scan_speed(rho, observer_linear_slope_px_day, reference_rho_au),
        "model": "circular coplanar opposition triage; object transverse speed is observer_term/sqrt(rho)",
    }


def circular_opposition_distance_covariance(distance_au, observer_linear_slope_px_day, reference_rho_au,
                                            velocity_covariance_px_day2):
    """Linearized distance width from scan velocity covariance along the observer axis."""
    unit, slope_norm = observer_axis(observer_linear_slope_px_day)
    covariance = np.asarray(velocity_covariance_px_day2, dtype=float)
    if covariance.shape != (2, 2):
        raise ValueError("velocity covariance must be a 2x2 matrix")
    speed_variance = float(unit @ covariance @ unit)
    if speed_variance <= 0.0 or not np.isfinite(speed_variance):
        raise ValueError("projected velocity variance must be positive")
    rho = float(distance_au)
    scale = slope_norm * float(reference_rho_au)
    derivative = scale * (-rho**-2 + 1.5 * rho**-2.5)
    sigma = float(np.sqrt(speed_variance) / abs(derivative))
    perpendicular = np.array([-unit[1], unit[0]])
    perpendicular_variance = float(perpendicular @ covariance @ perpendicular)
    return {
        "distance_sigma_au": sigma,
        "speed_derivative_px_day_per_au": float(derivative),
        "observer_axis_speed_sigma_px_day": float(np.sqrt(speed_variance)),
        "perpendicular_speed_sigma_px_day": float(np.sqrt(max(perpendicular_variance, 0.0))),
    }


def distance_grid(center_au, sigma_au, coverage_sigma=3.0, sample_count=5, minimum_au=5.0):
    """Evenly sampled explicit rho grid around a triage center."""
    if sample_count < 1:
        raise ValueError("sample_count must be positive")
    if sample_count == 1:
        return np.array([max(float(minimum_au), float(center_au))])
    half = float(coverage_sigma) * float(sigma_au)
    lo = max(float(minimum_au), float(center_au) - half)
    hi = float(center_au) + half
    return np.linspace(lo, hi, int(sample_count))
