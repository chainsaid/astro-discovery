"""Scan-tracklet propagation for hierarchical moving-followup acquisition.

The production scan's linear coefficients are not physical heliocentric rates:
the exact scan path deliberately removes the best-fitting linear component of
TESS observer parallax.  This module applies that inverse transform before
propagating a detection, so a later archival cutout can be centered on the
object rather than on the original fixed field center.
"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import blind_search
import link_epochs as le
from orbit_fit import propagate_two_body, unit_vector
from cross_epoch_injection_recovery import (
    pixel_from_tangent_position,
    tangent_position_from_pixel,
    tangent_rate_from_pixel_velocity,
)

AU_PER_RAD_TO_DEG = 57.29577951308232


def observer_projection(ephemeris, jd, tangent_reference):
    east, north = le.tangent_basis(tangent_reference["ra_deg"], tangent_reference["dec_deg"])
    position = ephemeris.position_equatorial(float(jd))
    return np.array([np.dot(position, east), np.dot(position, north)], dtype=float)


def observer_derivative(ephemeris, jd, tangent_reference):
    east, north = le.tangent_basis(tangent_reference["ra_deg"], tangent_reference["dec_deg"])
    velocity = ephemeris.velocity_equatorial(float(jd))
    return np.array([np.dot(velocity, east), np.dot(velocity, north)], dtype=float)


def scan_truth_from_detection(detection, scan_metrics, wcs, ephemeris, tangent_reference, distance_au=None):
    """Invert one production scan detection into a linear-plus-parallax track.

    ``distance_au`` can override the circular-opposition distance inferred from
    scan speed.  The inversion uses the scan's recorded observer-path linear
    slope; treating raw scan coefficients as physical rates is not correct.
    """
    pixel_scale = float(scan_metrics.get("pixel_scale_deg") or blind_search.pixel_scale_deg(wcs, scan_metrics["cutout_shape"]))
    speed = float(np.hypot(detection["vx"], detection["vy"]))
    inferred_distance = blind_search.circular_distance_from_speed(speed, pixel_scale)
    distance = float(inferred_distance if distance_au is None else distance_au)
    path = scan_metrics.get("exact_observer_path") or {}
    if "reference_rho_au" not in path or "linear_slope_px_day" not in path:
        raise ValueError("scan metrics lack exact_observer_path reference_rho_au/linear_slope_px_day; scan-corrected followup would silently use raw coefficients")
    reference_rho = float(path["reference_rho_au"])
    slope = np.asarray(path["linear_slope_px_day"], dtype=float) * reference_rho / distance
    heliocentric_vx = float(detection["vx"]) - float(slope[0])
    heliocentric_vy = float(detection["vy"]) - float(slope[1])
    reference_epoch = float(scan_metrics["reference_epoch_btjd"])
    reference_jd = reference_epoch + 2457000.0
    position = tangent_position_from_pixel(
        wcs, detection["x"], detection["y"], tangent_reference["ra_deg"], tangent_reference["dec_deg"],
    )
    vxi, veta = tangent_rate_from_pixel_velocity(
        wcs, detection["x"], detection["y"], heliocentric_vx, heliocentric_vy, tangent_reference["dec_deg"],
    )
    parallax = AU_PER_RAD_TO_DEG / distance
    ep = observer_projection(ephemeris, reference_jd, tangent_reference)
    return {
        "reference_epoch_btjd": reference_epoch,
        "heliocentric_reference_xi_deg": position["xi_deg"] + parallax * float(ep[0]),
        "heliocentric_reference_eta_deg": position["eta_deg"] + parallax * float(ep[1]),
        "heliocentric_rate_xi_deg_day": float(vxi),
        "heliocentric_rate_eta_deg_day": float(veta),
        "distance_au": distance,
        "parallax_deg": float(parallax),
        "scan_inversion": {
            "raw_vx_px_day": float(detection["vx"]),
            "raw_vy_px_day": float(detection["vy"]),
            "observer_linear_slope_correction_px_day": [float(slope[0]), float(slope[1])],
            "heliocentric_vx_px_day": float(heliocentric_vx),
            "heliocentric_vy_px_day": float(heliocentric_vy),
            "inferred_distance_au": float(inferred_distance),
            "model": "scan linear coefficient minus inverse-distance-scaled linear component of the exact TESS observer path",
        },
    }


def propagate_truth_at_epoch(truth, wcs, reference_epoch_btjd, ephemeris, tangent_reference):
    dt = float(reference_epoch_btjd) - float(truth["reference_epoch_btjd"])
    jd = float(reference_epoch_btjd) + 2457000.0
    ep = observer_projection(ephemeris, jd, tangent_reference)
    edot = observer_derivative(ephemeris, jd, tangent_reference)
    parallax = float(truth["parallax_deg"])
    xi = truth["heliocentric_reference_xi_deg"] + truth["heliocentric_rate_xi_deg_day"] * dt - parallax * float(ep[0])
    eta = truth["heliocentric_reference_eta_deg"] + truth["heliocentric_rate_eta_deg_day"] * dt - parallax * float(ep[1])
    vxi = truth["heliocentric_rate_xi_deg_day"] - parallax * float(edot[0])
    veta = truth["heliocentric_rate_eta_deg_day"] - parallax * float(edot[1])
    x, y, ra, dec = pixel_from_tangent_position(
        wcs, xi, eta, tangent_reference["ra_deg"], tangent_reference["dec_deg"],
    )
    return {
        "reference_epoch_btjd": float(reference_epoch_btjd),
        "x": float(x), "y": float(y), "ra_deg": float(ra), "dec_deg": float(dec),
        "xi_deg": float(xi), "eta_deg": float(eta),
        "apparent_vxi_deg_day": float(vxi), "apparent_veta_deg_day": float(veta),
    }


def propagate_detection(detection, scan_metrics, wcs, target_epochs, target_wcs, ephemeris, tangent_reference, distance_au=None):
    truth = scan_truth_from_detection(detection, scan_metrics, wcs, ephemeris, tangent_reference, distance_au=distance_au)
    return truth, {
        label: propagate_truth_at_epoch(truth, target_wcs[label], epoch, ephemeris, tangent_reference)
        for label, epoch in target_epochs.items()
    }


def circular_orbit_state_from_truth(truth, wcs, x, y, ephemeris):
    """Construct a zero-radial-velocity heliocentric state from scan angular rates.

    This is the dynamical counterpart of the scan's circular-opposition distance
    approximation.  It is a triage propagation model, not a fitted orbit.
    """
    ra, dec = wcs.pixel_to_world_values(float(x), float(y))
    direction = unit_vector(float(ra), float(dec))
    reference_jd = float(truth["reference_epoch_btjd"]) + 2457000.0
    observer = np.asarray(ephemeris.position_equatorial(reference_jd), dtype=float)
    distance = float(truth["distance_au"])
    position = observer + distance * direction
    heliocentric_distance = float(np.linalg.norm(position))
    heliocentric_direction = position / heliocentric_distance
    heliocentric_ra = float(np.degrees(np.arctan2(heliocentric_direction[1], heliocentric_direction[0])) % 360.0)
    heliocentric_dec = float(np.degrees(np.arcsin(np.clip(heliocentric_direction[2], -1.0, 1.0))))
    east, north = le.tangent_basis(heliocentric_ra, heliocentric_dec)
    velocity = heliocentric_distance * (
        east * np.radians(float(truth["heliocentric_rate_xi_deg_day"]))
        + north * np.radians(float(truth["heliocentric_rate_eta_deg_day"]))
    )
    radial_velocity = float(np.dot(position, velocity) / heliocentric_distance)
    return position, velocity, {
        "ra_deg": float(ra),
        "dec_deg": float(dec),
        "heliocentric_distance_au": heliocentric_distance,
        "radial_velocity_au_day": radial_velocity,
        "model": "zero heliocentric radial velocity; scan angular rates are applied perpendicular to the Sun-to-object direction",
    }


def propagate_orbit_at_epoch(position0, velocity0, reference_epoch_btjd, target_epoch_btjd, ephemeris, wcs):
    dt = float(target_epoch_btjd) - float(reference_epoch_btjd)
    position, _ = propagate_two_body(position0, velocity0, dt)
    observer = np.asarray(ephemeris.position_equatorial(float(target_epoch_btjd) + 2457000.0), dtype=float)
    geocentric = position - observer
    geocentric = geocentric / np.linalg.norm(geocentric)
    ra = float(np.degrees(np.arctan2(geocentric[1], geocentric[0])) % 360.0)
    dec = float(np.degrees(np.arcsin(np.clip(geocentric[2], -1.0, 1.0))))
    x, y = wcs.world_to_pixel_values(ra, dec)
    return {
        "reference_epoch_btjd": float(target_epoch_btjd),
        "x": float(x), "y": float(y), "ra_deg": float(ra), "dec_deg": float(dec),
    }


def propagate_detection_two_body(detection, scan_metrics, wcs, target_epochs, target_wcs, ephemeris, tangent_reference, distance_au=None):
    truth = scan_truth_from_detection(detection, scan_metrics, wcs, ephemeris, tangent_reference, distance_au=distance_au)
    position0, velocity0, state_meta = circular_orbit_state_from_truth(
        truth, wcs, detection["x"], detection["y"], ephemeris,
    )
    return truth, state_meta, {
        label: propagate_orbit_at_epoch(position0, velocity0, truth["reference_epoch_btjd"], epoch, ephemeris, target_wcs[label])
        for label, epoch in target_epochs.items()
    }


def angular_error_deg(prediction, actual_ra_deg, actual_dec_deg):
    cos_dec = np.cos(np.radians((prediction["dec_deg"] + float(actual_dec_deg)) / 2.0))
    return float(np.hypot(
        le.wrapped_delta_ra(prediction["ra_deg"], actual_ra_deg) * cos_dec,
        prediction["dec_deg"] - float(actual_dec_deg),
    ))


def prediction_envelope(detection, scan_metrics, wcs, target_epochs, target_wcs, ephemeris, tangent_reference,
                        velocity_sigma_px_day=0.08, distance_fraction=0.2, propagator="linear"):
    """Approximate target-center envelope from independent scan-rate/distance perturbations."""
    if propagator == "linear":
        truth, central = propagate_detection(
            detection, scan_metrics, wcs, target_epochs, target_wcs, ephemeris, tangent_reference,
        )
    elif propagator == "zero-radial-two-body":
        truth, _, central = propagate_detection_two_body(
            detection, scan_metrics, wcs, target_epochs, target_wcs, ephemeris, tangent_reference,
        )
    else:
        raise ValueError(f"unknown propagator {propagator!r}")
    base_distance = float(truth["distance_au"])
    rows = []
    variants = [(0.0, 0.0, base_distance)]
    for dx in (-velocity_sigma_px_day, velocity_sigma_px_day):
        variants.append((dx, 0.0, base_distance))
    for dy in (-velocity_sigma_px_day, velocity_sigma_px_day):
        variants.append((0.0, dy, base_distance))
    for scale in (1.0 - distance_fraction, 1.0 + distance_fraction):
        variants.append((0.0, 0.0, base_distance * scale))
    for dx, dy, distance in variants[1:]:
        varied = {**detection, "vx": float(detection["vx"]) + dx, "vy": float(detection["vy"]) + dy}
        if propagator == "linear":
            _, predictions = propagate_detection(
                varied, scan_metrics, wcs, target_epochs, target_wcs, ephemeris, tangent_reference,
                distance_au=distance,
            )
        else:
            _, _, predictions = propagate_detection_two_body(
                varied, scan_metrics, wcs, target_epochs, target_wcs, ephemeris, tangent_reference,
                distance_au=distance,
            )
        rows.append({
            "dvx_px_day": float(dx), "dvy_px_day": float(dy), "distance_au": float(distance),
            "offsets_deg": {
                label: angular_error_deg(predictions[label], central[label]["ra_deg"], central[label]["dec_deg"])
                for label in central
            },
        })
    envelope = {}
    velocity_envelope = {}
    distance_envelope = {}
    for label in central:
        envelope[label] = max((row["offsets_deg"][label] for row in rows), default=0.0)
        velocity_envelope[label] = max((
            row["offsets_deg"][label] for row in rows
            if row["distance_au"] == base_distance and (row["dvx_px_day"] != 0.0 or row["dvy_px_day"] != 0.0)
        ), default=0.0)
        distance_envelope[label] = max((
            row["offsets_deg"][label] for row in rows
            if row["distance_au"] != base_distance
        ), default=0.0)
    return {
        "velocity_sigma_px_day": float(velocity_sigma_px_day),
        "distance_fraction": float(distance_fraction),
        "max_radius_deg_by_epoch": envelope,
        "scan_rate_only_radius_deg_by_epoch": velocity_envelope,
        "distance_only_radius_deg_by_epoch": distance_envelope,
        "propagator": str(propagator),
        "model": "independent one-sigma scan-rate perturbations at fixed inferred distance plus independent distance scaling; not a posterior covariance",
    }
