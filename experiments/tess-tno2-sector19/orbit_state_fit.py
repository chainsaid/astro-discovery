"""Direct orbital-state refinement for joint TESS/ground astrometry.

The Lambert parameterization is useful for initialization, but it constrains the
reference velocity to a two-body transfer.  This module keeps that solution as a
starting point and then fits the Cartesian heliocentric state directly, which is
necessary once planetary perturbations are included in the force model.
"""
import numpy as np
from scipy.optimize import least_squares

from orbit_fit import (
    C_AU_DAY,
    MU_SUN,
    dense_two_body_span,
    direction_light_time,
    orbit_elements,
    physical_orbit,
    predict_observation,
    predict_observation_light_time,
    observation_rate_offsets,
    ra_dec,
    tangent_basis,
    unit_vector,
)


def evaluate_state(
    observations,
    state_jd,
    r0,
    v0,
    position_sigma_arcsec=8.0,
    rate_sigma_deg_day=5e-4,
    light_time=True,
    planetary=False,
):
    observations = sorted(observations, key=lambda row: row.jd)
    if light_time:
        emission_jds = [
            row.jd + offset - 65.0 / C_AU_DAY
            for row in observations
            for offset in observation_rate_offsets(
                row,
                row.rate_half_step_day if row.rate_half_step_day is not None else 0.05,
            )
        ]
        dense = dense_two_body_span(
            r0,
            v0,
            min(emission_jds) - state_jd - 1.0,
            max(emission_jds) - state_jd + 1.0,
            planetary=planetary,
            reference_jd=state_jd,
        )
    else:
        dense = dense_two_body_span(
            r0,
            v0,
            min(row.jd for row in observations) - state_jd - 1.0,
            max(row.jd for row in observations) - state_jd + 1.0,
            planetary=planetary,
            reference_jd=state_jd,
        )

    rows = []
    position_normalized = []
    rate_normalized = []
    for observation in observations:
        if light_time:
            predicted = predict_observation_light_time(
                dense, state_jd, observation.jd, observation=observation
            )
        else:
            state = dense(observation.jd - state_jd)
            predicted = predict_observation(
                state[:3], state[3:], observation.jd, observation=observation
            )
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
        if observation.measurement_covariance is not None:
            covariance = np.asarray(observation.measurement_covariance, dtype=float)
            residual = np.array([east_arcsec, north_arcsec, east_rate_residual, north_rate_residual], dtype=float)
            chol = np.linalg.cholesky(covariance)
            whitened = np.linalg.solve(chol, residual)
            position_normalized.extend(whitened[:2])
            rate_normalized.extend(whitened[2:])
            measured_rate_residual = [float(east_rate_residual), float(north_rate_residual)]
        else:
            position_normalized.extend([east_arcsec / observation_position_sigma, north_arcsec / observation_position_sigma])
            if observation.measure_rate:
                rate_normalized.extend([east_rate_residual / observation_rate_sigma, north_rate_residual / observation_rate_sigma])
                measured_rate_residual = [float(east_rate_residual), float(north_rate_residual)]
            else:
                measured_rate_residual = None
        rows.append({
            "label": observation.label,
            "position_residual_arcsec": [east_arcsec, north_arcsec],
            "rate_residual_deg_day": measured_rate_residual,
            "predicted": predicted,
        })

    elements = orbit_elements(r0, v0)
    normalized = np.array(position_normalized + rate_normalized)
    return {
        "chi2": float(np.sum(normalized**2)),
        "dof": int(len(normalized) - 6),
        "physical": bool(physical_orbit(elements)),
        "light_time": bool(light_time),
        "planetary_perturbations": bool(planetary),
        "elements": elements,
        "epochs": rows,
        "normalized_residuals": [float(x) for x in normalized],
        "initial_state_ecliptic": {
            "jd": float(state_jd),
            "observer_reference_jd": float(observations[0].jd),
            "r_au": [float(x) for x in r0],
            "v_au_day": [float(x) for x in v0],
        },
    }


def measurement_residual_count(observations):
    count = 0
    for observation in observations:
        if observation.measurement_covariance is not None or observation.measure_rate:
            count += 4
        else:
            count += 2
    return count


def fit_state_orbit(
    observations,
    initial_state,
    position_sigma_arcsec=8.0,
    rate_sigma_deg_day=5e-4,
    light_time=True,
    planetary=False,
    max_nfev=300,
    diff_step=1e-4,
):
    state_jd = float(initial_state["jd"])
    x0 = np.concatenate([initial_state["r_au"], initial_state["v_au_day"]]).astype(float)

    def residuals(parameters):
        try:
            result = evaluate_state(
                observations,
                state_jd,
                parameters[:3],
                parameters[3:],
                position_sigma_arcsec=position_sigma_arcsec,
                rate_sigma_deg_day=rate_sigma_deg_day,
                light_time=light_time,
                planetary=planetary,
            )
        except (ValueError, FloatingPointError):
            return np.full(measurement_residual_count(observations) + 2, 100.0)
        penalty = 0.0 if result["physical"] else 10.0
        return np.concatenate([result["normalized_residuals"], [penalty, penalty]])

    optimum = least_squares(
        residuals,
        x0,
        bounds=([-150.0, -150.0, -150.0, -0.03, -0.03, -0.03], [150.0, 150.0, 150.0, 0.03, 0.03, 0.03]),
        x_scale=np.array([10.0, 10.0, 10.0, 0.002, 0.002, 0.002]),
        diff_step=diff_step,
        method="trf",
        max_nfev=max_nfev,
    )
    result = evaluate_state(
        observations,
        state_jd,
        optimum.x[:3],
        optimum.x[3:],
        position_sigma_arcsec=position_sigma_arcsec,
        rate_sigma_deg_day=rate_sigma_deg_day,
        light_time=light_time,
        planetary=planetary,
    )
    result["optimizer"] = {
        "success": bool(optimum.success),
        "message": str(optimum.message),
        "cost": float(optimum.cost),
        "optimality": float(optimum.optimality),
        "evaluations": int(optimum.nfev),
    }
    result["state_vector"] = {
        "r_au": [float(x) for x in optimum.x[:3]],
        "v_au_day": [float(x) for x in optimum.x[3:]],
    }
    return result, optimum.x
