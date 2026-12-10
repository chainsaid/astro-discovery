"""Two-body Lambert linking and orbit scoring for the TESS TNO benchmark.

This is a small-cutout reproduction implementation, not the full Han et al.
image-likelihood posterior.  It solves zero-revolution two-body Lambert arcs
from sky directions, then scores the implied positions and mean sky motions at
all linked epochs.  The first implementation uses heliocentric Earth rather
than a spacecraft-specific TESS ephemeris; that limitation is recorded in the
metrics and is important for precision comparisons.
"""
import argparse
import json
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import numpy as np
from astropy import units as u
from astropy.coordinates import get_body_barycentric
from astropy.io import fits
from astropy.time import Time
from astropy.wcs import WCS
from scipy.integrate import solve_ivp
from scipy.optimize import brentq, minimize

MU_SUN = 0.0002959122082855911  # au^3 day^-2
C_AU_DAY = 173.14463267424034
EARTH_OBLIQUITY = np.radians(23.4392911)
EQUATORIAL_TO_ECLIPTIC = np.array([
    [1.0, 0.0, 0.0],
    [0.0, np.cos(EARTH_OBLIQUITY), np.sin(EARTH_OBLIQUITY)],
    [0.0, -np.sin(EARTH_OBLIQUITY), np.cos(EARTH_OBLIQUITY)],
])
ECLIPTIC_TO_EQUATORIAL = EQUATORIAL_TO_ECLIPTIC.T


@dataclass(frozen=True)
class SkyObservation:
    label: str
    jd: float
    ra_deg: float
    dec_deg: float
    dra_deg_day: float
    ddec_deg_day: float
    position_sigma_arcsec: float | None = None
    rate_sigma_deg_day: float | None = None


def unit_vector(ra_deg, dec_deg):
    ra = np.radians(ra_deg)
    dec = np.radians(dec_deg)
    return np.array([
        np.cos(dec) * np.cos(ra),
        np.cos(dec) * np.sin(ra),
        np.sin(dec),
    ])


def tangent_basis(ra_deg, dec_deg):
    ra = np.radians(ra_deg)
    dec = np.radians(dec_deg)
    east = np.array([-np.sin(ra), np.cos(ra), 0.0])
    north = np.array([
        -np.cos(ra) * np.sin(dec),
        -np.sin(ra) * np.sin(dec),
        np.cos(dec),
    ])
    return east, north


def ra_dec(unit):
    x, y, z = unit
    return (
        float((np.degrees(np.arctan2(y, x)) + 360.0) % 360.0),
        float(np.degrees(np.arctan2(z, np.hypot(x, y)))),
    )


@lru_cache(maxsize=256)
def earth_heliocentric_equatorial(jd):
    time = Time(float(jd), format="jd", scale="tdb")
    earth = get_body_barycentric("earth", time)
    sun = get_body_barycentric("sun", time)
    return tuple((earth - sun).xyz.to_value(u.au).T)


def earth_state_ecliptic(jd):
    position = EQUATORIAL_TO_ECLIPTIC @ np.array(earth_heliocentric_equatorial(jd))
    plus = EQUATORIAL_TO_ECLIPTIC @ np.array(earth_heliocentric_equatorial(jd + 0.5))
    minus = EQUATORIAL_TO_ECLIPTIC @ np.array(earth_heliocentric_equatorial(jd - 0.5))
    return position, plus - minus  # au/day


def stumpff(z):
    if z > 1e-8:
        root = np.sqrt(z)
        return (1.0 - np.cos(root)) / z, (root - np.sin(root)) / root**3
    if z < -1e-8:
        root = np.sqrt(-z)
        return (np.cosh(root) - 1.0) / (-z), (np.sinh(root) - root) / root**3
    return 0.5 - z / 24.0 + z**2 / 720.0, 1.0 / 6.0 - z / 120.0 + z**2 / 5040.0


def lambert_zero_revolution(r1, r2, dt, mu=MU_SUN, prograde=True):
    """Solve a zero-revolution Lambert transfer in ecliptic Cartesian coordinates."""
    if dt <= 0:
        raise ValueError("Lambert dt must be positive")
    r1 = np.asarray(r1, dtype=float)
    r2 = np.asarray(r2, dtype=float)
    r1n = np.linalg.norm(r1)
    r2n = np.linalg.norm(r2)
    cos_transfer = np.clip(np.dot(r1, r2) / (r1n * r2n), -1.0, 1.0)
    cross_z = np.cross(r1, r2)[2]
    sin_magnitude = np.sqrt(max(0.0, 1.0 - cos_transfer**2))
    # For the short arc relevant to TESS links, a prograde transfer normally has
    # positive z angular momentum.  If the endpoint geometry is exactly opposite,
    # preserve the sign implied by the supplied positions.
    sin_transfer = sin_magnitude if (cross_z >= 0.0) == bool(prograde) else -sin_magnitude
    denominator = 1.0 - cos_transfer
    if denominator < 1e-14:
        raise ValueError("degenerate Lambert transfer angle")
    A = sin_transfer * np.sqrt(r1n * r2n / denominator)
    if abs(A) < 1e-14:
        raise ValueError("degenerate Lambert geometry")

    def parts(z):
        C, S = stumpff(z)
        if C <= 0.0:
            return np.nan, np.nan, np.nan
        y = r1n + r2n + A * (z * S - 1.0) / np.sqrt(C)
        if y <= 0.0:
            return np.nan, y, np.nan
        x = np.sqrt(y / C)
        tof = (x**3 * S + A * np.sqrt(y)) / np.sqrt(mu)
        return tof, y, x

    lower = -4.0 * np.pi**2 + 1e-6
    upper = 4.0 * np.pi**2 - 1e-6
    grid = np.concatenate([
        np.linspace(lower, -1e-5, 120),
        np.linspace(0.0, upper, 240),
    ])
    root = None
    previous_z = None
    previous_f = None
    for z in grid:
        tof, _, _ = parts(z)
        if not np.isfinite(tof):
            continue
        residual = tof - dt
        if residual == 0.0:
            root = z
            break
        if previous_f is not None and residual * previous_f < 0.0:
            root = brentq(
                lambda zz: parts(zz)[0] - dt,
                previous_z,
                z,
                xtol=1e-11,
                rtol=1e-11,
                maxiter=100,
            )
            break
        previous_z, previous_f = z, residual
    if root is None:
        raise ValueError("no zero-revolution Lambert time-of-flight solution")

    C, S = stumpff(root)
    y = r1n + r2n + A * (root * S - 1.0) / np.sqrt(C)
    f = 1.0 - y / r1n
    g = A * np.sqrt(y / mu)
    gdot = 1.0 - y / r2n
    if abs(g) < 1e-14:
        raise ValueError("singular Lambert transfer")
    v1 = (r2 - f * r1) / g
    v2 = (gdot * r2 - r1) / g
    return v1, v2


def propagate_two_body(r0, v0, dt, mu=MU_SUN, dense_output=False):
    if abs(dt) < 1e-12:
        return np.array(r0, dtype=float), np.array(v0, dtype=float)

    def rhs(_, state):
        r = state[:3]
        return np.concatenate([state[3:], -mu * r / np.linalg.norm(r)**3])

    solution = solve_ivp(
        rhs,
        [0.0, float(dt)],
        np.concatenate([r0, v0]),
        rtol=1e-9,
        atol=1e-11,
        dense_output=dense_output,
    )
    if not solution.success:
        raise ValueError(f"two-body propagation failed: {solution.message}")
    return solution.y[:3, -1], solution.y[3:, -1]


def orbit_elements(r, v, mu=MU_SUN):
    r = np.asarray(r, dtype=float)
    v = np.asarray(v, dtype=float)
    h = np.cross(r, v)
    eccentric_vector = np.cross(v, h) / mu - r / np.linalg.norm(r)
    eccentricity = float(np.linalg.norm(eccentric_vector))
    energy = float(np.dot(v, v) / 2.0 - mu / np.linalg.norm(r))
    semimajor = float("inf") if abs(energy) < 1e-15 else float(-mu / (2.0 * energy))
    inclination = float(np.degrees(np.arccos(np.clip(h[2] / np.linalg.norm(h), -1.0, 1.0))))
    perihelion = float(semimajor * (1.0 - eccentricity)) if np.isfinite(semimajor) else float("nan")
    return {
        "semimajor_axis_au": semimajor,
        "eccentricity": eccentricity,
        "inclination_deg": inclination,
        "perihelion_au": perihelion,
        "heliocentric_distance_au": float(np.linalg.norm(r)),
        "speed_au_day": float(np.linalg.norm(v)),
        "angular_momentum_z": float(h[2]),
    }


def physical_orbit(elements, min_perihelion=15.0, max_inclination=60.0, max_eccentricity=0.9):
    return (
        elements["angular_momentum_z"] > 0.0
        and elements["semimajor_axis_au"] > 0.0
        and elements["eccentricity"] < max_eccentricity
        and elements["perihelion_au"] > min_perihelion
        and elements["inclination_deg"] <= max_inclination
    )


def dense_two_body(r0, v0, dt_max, mu=MU_SUN):
    def rhs(_, state):
        r = state[:3]
        return np.concatenate([state[3:], -mu * r / np.linalg.norm(r)**3])

    solution = solve_ivp(
        rhs,
        [0.0, float(dt_max)],
        np.concatenate([r0, v0]),
        rtol=1e-10,
        atol=1e-12,
        dense_output=True,
    )
    if not solution.success:
        raise ValueError(f"two-body propagation failed: {solution.message}")
    return solution.sol


def dense_two_body_span(r0, v0, dt_min, dt_max, mu=MU_SUN):
    """Dense two-body interpolator covering negative and positive offsets."""
    def rhs(_, state):
        r = state[:3]
        return np.concatenate([state[3:], -mu * r / np.linalg.norm(r)**3])

    initial = np.concatenate([r0, v0])
    forward = backward = None
    if dt_max > 0.0:
        forward = solve_ivp(rhs, [0.0, float(dt_max)], initial, rtol=1e-10, atol=1e-12, dense_output=True)
        if not forward.success:
            raise ValueError(f"forward two-body propagation failed: {forward.message}")
    if dt_min < 0.0:
        backward = solve_ivp(rhs, [0.0, float(dt_min)], initial, rtol=1e-10, atol=1e-12, dense_output=True)
        if not backward.success:
            raise ValueError(f"backward two-body propagation failed: {backward.message}")

    def evaluate(dt):
        dt = float(dt)
        if dt >= 0.0:
            if forward is None or dt > forward.sol.t_max + 1e-9:
                raise ValueError("forward dense orbit evaluated outside its span")
            return forward.sol(dt)
        if backward is None or dt < backward.sol.t_min - 1e-9:
            raise ValueError("backward dense orbit evaluated outside its span")
        return backward.sol(dt)

    return evaluate


def light_time_state(dense_state, reference_emission_jd, observer_jd, tolerance=1e-10):
    """Evaluate the object state at the retarded emission time for an observation."""
    light_time = 55.0 / C_AU_DAY
    for _ in range(20):
        emission_jd = observer_jd - light_time
        state = dense_state(emission_jd - reference_emission_jd)
        r = state[:3]
        earth = EQUATORIAL_TO_ECLIPTIC @ np.array(earth_heliocentric_equatorial(observer_jd))
        updated = float(np.linalg.norm(r - earth) / C_AU_DAY)
        if abs(updated - light_time) < tolerance:
            light_time = updated
            break
        light_time = updated
    emission_jd = observer_jd - light_time
    state = dense_state(emission_jd - reference_emission_jd)
    return state[:3], state[3:], emission_jd, light_time


def direction_light_time(dense_state, reference_emission_jd, observer_jd):
    r, _, _, _ = light_time_state(dense_state, reference_emission_jd, observer_jd)
    earth_eq = np.array(earth_heliocentric_equatorial(observer_jd))
    object_eq = ECLIPTIC_TO_EQUATORIAL @ r
    geocentric = object_eq - earth_eq
    return geocentric / np.linalg.norm(geocentric), float(np.linalg.norm(geocentric))


def predict_observation_light_time(dense_state, reference_emission_jd, jd, rate_half_step_day=0.05):
    direction, distance = direction_light_time(dense_state, reference_emission_jd, jd)
    ra, dec = ra_dec(direction)
    east, north = tangent_basis(ra, dec)
    before, _ = direction_light_time(dense_state, reference_emission_jd, jd - rate_half_step_day)
    after, _ = direction_light_time(dense_state, reference_emission_jd, jd + rate_half_step_day)
    delta = after - before
    east_rate = float(np.degrees(np.dot(delta, east) / (2.0 * rate_half_step_day)))
    north_rate = float(np.degrees(np.dot(delta, north) / (2.0 * rate_half_step_day)))
    return {
        "ra_deg": ra,
        "dec_deg": dec,
        "east_rate_deg_day": east_rate,
        "north_rate_deg_day": north_rate,
        "geocentric_distance_au": distance,
    }


def predict_observation(r_ecl, v_ecl, jd):
    earth_eq = np.array(earth_heliocentric_equatorial(jd))
    earth_plus = np.array(earth_heliocentric_equatorial(jd + 0.5))
    earth_minus = np.array(earth_heliocentric_equatorial(jd - 0.5))
    earth_velocity_eq = earth_plus - earth_minus
    object_eq = ECLIPTIC_TO_EQUATORIAL @ r_ecl
    velocity_eq = ECLIPTIC_TO_EQUATORIAL @ v_ecl
    geocentric = object_eq - earth_eq
    distance = float(np.linalg.norm(geocentric))
    direction = geocentric / distance
    ra, dec = ra_dec(direction)
    east, north = tangent_basis(ra, dec)
    relative_velocity = velocity_eq - earth_velocity_eq
    east_rate = float(np.degrees(np.dot(relative_velocity, east) / distance))
    north_rate = float(np.degrees(np.dot(relative_velocity, north) / distance))
    return {
        "ra_deg": ra,
        "dec_deg": dec,
        "east_rate_deg_day": east_rate,
        "north_rate_deg_day": north_rate,
        "geocentric_distance_au": distance,
    }


def adjusted_direction(observation, east_offset_arcsec=0.0, north_offset_arcsec=0.0):
    direction = unit_vector(observation.ra_deg, observation.dec_deg)
    east, north = tangent_basis(observation.ra_deg, observation.dec_deg)
    adjusted = (
        direction
        + np.radians(east_offset_arcsec / 3600.0) * east
        + np.radians(north_offset_arcsec / 3600.0) * north
    )
    return adjusted / np.linalg.norm(adjusted)


def evaluate_chain(
    observations,
    rho1,
    rho2,
    position_sigma_arcsec=8.0,
    rate_sigma_deg_day=5e-4,
    light_time=True,
    direction_offsets=None,
):
    if len(observations) < 2:
        raise ValueError("at least two observations are required")
    input_observations = list(observations)
    order = sorted(range(len(input_observations)), key=lambda index: input_observations[index].jd)
    observations = [input_observations[index] for index in order]
    if direction_offsets is None:
        direction_offsets = [0.0, 0.0, 0.0, 0.0]
    # Offset pairs parameterize the first two chronological Lambert endpoints,
    # independently of the order in which the observations were supplied.
    first, second = observations[0], observations[1]
    earth1, _ = earth_state_ecliptic(first.jd)
    earth2, _ = earth_state_ecliptic(second.jd)
    u1 = EQUATORIAL_TO_ECLIPTIC @ adjusted_direction(first, direction_offsets[0], direction_offsets[1])
    u2 = EQUATORIAL_TO_ECLIPTIC @ adjusted_direction(second, direction_offsets[2], direction_offsets[3])
    r1 = earth1 + float(rho1) * u1
    r2 = earth2 + float(rho2) * u2
    if light_time:
        first_emission_jd = first.jd - float(rho1) / C_AU_DAY
        second_emission_jd = second.jd - float(rho2) / C_AU_DAY
    else:
        first_emission_jd = first.jd
        second_emission_jd = second.jd
    v1, _ = lambert_zero_revolution(r1, r2, second_emission_jd - first_emission_jd)

    dense_state = None
    if light_time:
        latest = max(observation.jd - float(max(rho1, rho2)) / C_AU_DAY for observation in observations)
        dense_state = dense_two_body(r1, v1, latest - first_emission_jd + 1.0)

    rows = []
    position_normalized = []
    rate_normalized = []
    for index, observation in enumerate(observations):
        if light_time:
            predicted = predict_observation_light_time(dense_state, first_emission_jd, observation.jd)
        else:
            if index == 0:
                r, v = r1, v1
            else:
                r, v = propagate_two_body(r1, v1, observation.jd - first.jd)
            predicted = predict_observation(r, v, observation.jd)
        observed_unit = unit_vector(observation.ra_deg, observation.dec_deg)
        predicted_unit = unit_vector(predicted["ra_deg"], predicted["dec_deg"])
        east, north = tangent_basis(observation.ra_deg, observation.dec_deg)
        delta = predicted_unit - observed_unit
        east_arcsec = float(np.degrees(np.dot(delta, east)) * 3600.0)
        north_arcsec = float(np.degrees(np.dot(delta, north)) * 3600.0)
        observed_east_rate = observation.dra_deg_day * np.cos(np.radians(observation.dec_deg))
        observed_north_rate = observation.ddec_deg_day
        east_rate_residual = predicted["east_rate_deg_day"] - observed_east_rate
        north_rate_residual = predicted["north_rate_deg_day"] - observed_north_rate
        observation_position_sigma = observation.position_sigma_arcsec or position_sigma_arcsec
        observation_rate_sigma = observation.rate_sigma_deg_day or rate_sigma_deg_day
        position_normalized.extend([east_arcsec / observation_position_sigma, north_arcsec / observation_position_sigma])
        rate_normalized.extend([east_rate_residual / observation_rate_sigma, north_rate_residual / observation_rate_sigma])
        rows.append({
            "label": observation.label,
            "position_residual_arcsec": [east_arcsec, north_arcsec],
            "rate_residual_deg_day": [float(east_rate_residual), float(north_rate_residual)],
            "predicted": predicted,
        })

    elements = orbit_elements(r1, v1)
    physical = physical_orbit(elements)
    normalized = np.array(position_normalized + rate_normalized)
    chi2 = float(np.sum(normalized**2))
    return {
        "rho1_au": float(rho1),
        "rho2_au": float(rho2),
        "chi2": chi2,
        "dof": int(len(normalized) - 2),
        "physical": bool(physical),
        "light_time": bool(light_time),
        "elements": elements,
        "epochs": rows,
        "normalized_residuals": [float(x) for x in normalized],
        "initial_state_ecliptic": {
            "jd": float(first_emission_jd),
            "observer_reference_jd": float(first.jd),
            "r_au": [float(x) for x in r1],
            "v_au_day": [float(x) for x in v1],
        },
    }


def scan_lambert_chain(
    observations,
    distance_min=25.0,
    distance_max=100.0,
    distance_step=5.0,
    position_sigma_arcsec=8.0,
    rate_sigma_deg_day=5e-4,
    light_time=True,
):
    first, second = observations[0], observations[1]
    grid = np.arange(distance_min, distance_max + 1e-9, distance_step)
    rows = []
    best_physical = None
    best_any = None
    for rho1 in grid:
        for rho2 in grid:
            try:
                result = evaluate_chain(
                    observations,
                    rho1,
                    rho2,
                    position_sigma_arcsec=position_sigma_arcsec,
                    rate_sigma_deg_day=rate_sigma_deg_day,
                    light_time=light_time,
                )
            except (ValueError, FloatingPointError):
                continue
            compact = {
                "rho1_au": result["rho1_au"],
                "rho2_au": result["rho2_au"],
                "chi2": result["chi2"],
                "physical": result["physical"],
                "elements": result["elements"],
            }
            rows.append(compact)
            if best_any is None or result["chi2"] < best_any["chi2"]:
                best_any = compact
            if result["physical"] and (best_physical is None or result["chi2"] < best_physical["chi2"]):
                best_physical = compact
    if best_physical is None:
        raise ValueError("no physically accepted Lambert grid solution")

    def objective(log_distances):
        rho1, rho2 = np.exp(log_distances)
        try:
            result = evaluate_chain(
                observations,
                rho1,
                rho2,
                position_sigma_arcsec=position_sigma_arcsec,
                rate_sigma_deg_day=rate_sigma_deg_day,
                light_time=light_time,
            )
        except (ValueError, FloatingPointError):
            return 1e12
        penalty = 0.0 if result["physical"] else 1e4
        return result["chi2"] + penalty

    start = np.log([best_physical["rho1_au"], best_physical["rho2_au"]])
    optimum = minimize(
        objective,
        start,
        method="Nelder-Mead",
        options={"maxiter": 300, "xatol": 1e-4, "fatol": 1e-4},
    )
    rho1, rho2 = np.exp(optimum.x)
    refined = evaluate_chain(
        observations,
        rho1,
        rho2,
        position_sigma_arcsec=position_sigma_arcsec,
        rate_sigma_deg_day=rate_sigma_deg_day,
        light_time=light_time,
    )
    return {
        "model": "zero-revolution two-body Lambert scan with heliocentric Earth observer approximation and retarded-light-time predictions" if light_time else "zero-revolution two-body Lambert scan with heliocentric Earth observer approximation; no light-time iteration",
        "distance_grid_au": [float(distance_min), float(distance_max), float(distance_step)],
        "position_sigma_arcsec": float(position_sigma_arcsec),
        "rate_sigma_deg_day": float(rate_sigma_deg_day),
        "grid_evaluations": int(len(rows)),
        "best_grid_physical": best_physical,
        "best_grid_any": best_any,
        "optimizer": {
            "success": bool(optimum.success),
            "message": str(optimum.message),
            "objective": float(optimum.fun),
            "evaluations": int(optimum.nfev),
        },
        "best": refined,
        "epoch_labels": [first.label, second.label] + [observation.label for observation in observations[2:]],
    }


def observation_from_candidate(label, fits_path, metrics_path, rank):
    metrics = json.loads(Path(metrics_path).read_text(encoding="utf-8"))
    candidate = next(
        row for row in metrics["forward_time"]["clustered_candidates"]
        if int(row["rank"]) == int(rank)
    )
    with fits.open(fits_path) as hdul:
        wcs = WCS(hdul[2].header).celestial
    ra, dec = wcs.pixel_to_world_values(candidate["x"], candidate["y"])
    ra1, dec1 = wcs.pixel_to_world_values(candidate["x"] + candidate["vx"], candidate["y"] + candidate["vy"])
    dra = (float(ra1) - float(ra) + 180.0) % 360.0 - 180.0
    ddec = float(dec1) - float(dec)
    return SkyObservation(
        label=label,
        jd=float(metrics["reference_epoch_btjd"]) + 2457000.0,
        ra_deg=float(ra),
        dec_deg=float(dec),
        dra_deg_day=float(dra),
        ddec_deg_day=float(ddec),
    )


def json_ready(value):
    if isinstance(value, float):
        return value if np.isfinite(value) else None
    if isinstance(value, dict):
        return {key: json_ready(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_ready(item) for item in value]
    if isinstance(value, (np.integer, np.floating)):
        return json_ready(float(value))
    return value


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--epoch", nargs=4, action="append", required=True,
                        metavar=("LABEL", "FITS", "METRICS", "RANK"))
    parser.add_argument("--out", type=Path, default=Path("orbit-fit-metrics.json"))
    parser.add_argument("--distance-min", type=float, default=25.0)
    parser.add_argument("--distance-max", type=float, default=100.0)
    parser.add_argument("--distance-step", type=float, default=5.0)
    parser.add_argument("--position-sigma-arcsec", type=float, default=8.0)
    parser.add_argument("--rate-sigma-deg-day", type=float, default=5e-4)
    parser.add_argument("--no-light-time", action="store_true")
    args = parser.parse_args()

    observations = [
        observation_from_candidate(label, Path(fits_path), Path(metrics_path), int(rank))
        for label, fits_path, metrics_path, rank in args.epoch
    ]
    result = scan_lambert_chain(
        observations,
        distance_min=args.distance_min,
        distance_max=args.distance_max,
        distance_step=args.distance_step,
        position_sigma_arcsec=args.position_sigma_arcsec,
        rate_sigma_deg_day=args.rate_sigma_deg_day,
        light_time=not args.no_light_time,
    )
    result["input_observations"] = [observation.__dict__ for observation in observations]
    args.out.write_text(json.dumps(json_ready(result), indent=2, allow_nan=False) + "\n", encoding="utf-8")
    best = result["best"]
    print(json.dumps(json_ready({
        "rho1": best["rho1_au"],
        "rho2": best["rho2_au"],
        "chi2": best["chi2"],
        "physical": best["physical"],
        "elements": best["elements"],
    }), indent=2, allow_nan=False), flush=True)


if __name__ == "__main__":
    main()
