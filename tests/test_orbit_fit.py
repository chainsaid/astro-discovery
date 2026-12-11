import sys
import unittest
from pathlib import Path

EXPERIMENT = Path(__file__).resolve().parents[1] / "experiments" / "tess-tno2-sector19"
sys.path.insert(0, str(EXPERIMENT))

try:
    import numpy as np

    from orbit_fit import (
        SkyObservation,
        evaluate_chain,
        lambert_zero_revolution,
        orbit_elements,
        dense_two_body_span,
        predict_observation,
        propagate_two_body,
        planetary_acceleration,
        planetary_ephemeris,
        observation_observer_state_ecliptic,
        topocentric_observer_state_ecliptic,
        earth_state_ecliptic,
        PALOMAR_COORDINATES,
    )
except ImportError as exc:
    np = None
    IMPORT_ERROR = exc
else:
    IMPORT_ERROR = None


@unittest.skipIf(np is None, f"experiment dependencies unavailable: {IMPORT_ERROR}")
class OrbitFit(unittest.TestCase):
    def test_lambert_round_trip_recovers_endpoint_velocities(self):
        r1 = np.array([10.0, 45.0, 20.0])
        v1 = np.array([-0.0015, -0.0005, 0.0004])
        dt = 500.0
        r2, v2 = propagate_two_body(r1, v1, dt)
        recovered1, recovered2 = lambert_zero_revolution(r1, r2, dt)
        np.testing.assert_allclose(recovered1, v1, atol=1e-9)
        np.testing.assert_allclose(recovered2, v2, atol=1e-9)

    def test_evaluate_chain_recovers_synthetic_orbit_at_true_distances(self):
        jd1 = 2458827.85454125
        # A bound, inclined, prograde test particle well outside Neptune.
        r1_ecl = np.array([8.0, 43.0, 35.0])
        circular_speed = np.sqrt(0.0002959122082855911 / np.linalg.norm(r1_ecl))
        tangent = np.cross([0.0, 0.0, 1.0], r1_ecl)
        v1_ecl = tangent / np.linalg.norm(tangent) * circular_speed
        elements = orbit_elements(r1_ecl, v1_ecl)
        self.assertLess(elements["eccentricity"], 0.9)
        self.assertGreater(elements["perihelion_au"], 15.0)

        epochs = [jd1, jd1 + 1096.0, jd1 + 1468.0]
        states = [(r1_ecl, v1_ecl)]
        for jd in epochs[1:]:
            states.append(propagate_two_body(r1_ecl, v1_ecl, jd - jd1))
        observations = []
        rhos = []
        for index, (jd, (r, v)) in enumerate(zip(epochs, states)):
            predicted = predict_observation(r, v, jd)
            cosdec = np.cos(np.radians(predicted["dec_deg"]))
            observations.append(SkyObservation(
                label=str(index),
                jd=jd,
                ra_deg=predicted["ra_deg"],
                dec_deg=predicted["dec_deg"],
                dra_deg_day=predicted["east_rate_deg_day"] / cosdec,
                ddec_deg_day=predicted["north_rate_deg_day"],
            ))
            # rho is the observer-object distance used by the Lambert reconstruction.
            from orbit_fit import earth_state_ecliptic
            earth, _ = earth_state_ecliptic(jd)
            rhos.append(float(np.linalg.norm(r - earth)))

        result = evaluate_chain(
            observations,
            rhos[0],
            rhos[1],
            position_sigma_arcsec=1.0,
            rate_sigma_deg_day=1e-5,
            light_time=False,
        )
        self.assertTrue(result["physical"])
        self.assertLess(result["chi2"], 1e-4)
        self.assertAlmostEqual(result["rho1_au"], rhos[0], places=6)

    def test_direction_offsets_move_lambert_endpoint_positions(self):
        jd1 = 2458827.85454125
        observations = [
            SkyObservation("a", jd1, 80.0, 39.0, -0.02, -0.001),
            SkyObservation("b", jd1 + 1000.0, 82.0, 38.9, -0.02, -0.001),
        ]
        base = evaluate_chain(observations, 55.0, 55.0, light_time=False)
        shifted = evaluate_chain(
            observations,
            55.0,
            55.0,
            light_time=False,
            direction_offsets=[5.0, 0.0, 0.0, 0.0],
        )
        self.assertLess(abs(base["epochs"][0]["position_residual_arcsec"][0]), 1e-5)
        self.assertGreater(abs(shifted["epochs"][0]["position_residual_arcsec"][0]), 1.0)

    def test_evaluate_chain_canonicalizes_newest_first_epochs(self):
        jd1 = 2458827.85454125
        observations = [
            SkyObservation("early", jd1, 80.0, 39.0, -0.02, -0.001),
            SkyObservation("late", jd1 + 1000.0, 82.0, 38.9, -0.02, -0.001),
        ]
        forward = evaluate_chain(observations, 55.0, 55.0, light_time=False)
        reverse_input = list(reversed(observations))
        reverse = evaluate_chain(reverse_input, 55.0, 55.0, light_time=False)
        self.assertTrue(np.isfinite(forward["chi2"]))
        self.assertAlmostEqual(reverse["chi2"], forward["chi2"], places=10)
        self.assertEqual([row["label"] for row in reverse["epochs"]], ["early", "late"])

    def test_offsets_apply_to_chronological_endpoints_when_input_unsorted(self):
        jd1 = 2458827.85454125
        early = SkyObservation("early", jd1, 80.0, 39.0, -0.02, -0.001)
        late = SkyObservation("late", jd1 + 1000.0, 82.0, 38.9, -0.02, -0.001)
        middle = SkyObservation("middle", jd1 + 1200.0, 82.2, 38.88, -0.02, -0.001)
        result = evaluate_chain(
            [late, middle, early],
            55.0,
            55.0,
            light_time=False,
            direction_offsets=[5.0, 0.0, 0.0, 0.0],
        )
        self.assertGreater(abs(result["epochs"][0]["position_residual_arcsec"][0]), 1.0)


    def test_planetary_perturbation_is_finite_and_cancels_at_sun(self):
        jd = 2455500.0
        ephemeris = planetary_ephemeris(jd - 1.0, jd + 1.0)
        np.testing.assert_allclose(planetary_acceleration(np.zeros(3), jd, ephemeris), np.zeros(3), atol=1e-14)
        r1 = np.array([50.0, 0.0, 0.0])
        v1 = np.array([0.0, np.sqrt(0.0002959122082855911 / 50.0), 0.0])
        two_body, _ = propagate_two_body(r1, v1, 365.0)
        perturbed, _ = propagate_two_body(r1, v1, 365.0, planetary=True, reference_jd=jd)
        self.assertTrue(np.all(np.isfinite(perturbed)))
        self.assertGreater(np.linalg.norm(perturbed - two_body), 1e-5)


    def test_planet_ephemeris_is_ecliptic(self):
        _, positions = planetary_ephemeris(2455500.0, 2455502.0)
        ratios = np.abs(positions[:, :, 2]) / np.linalg.norm(positions, axis=2)
        self.assertLess(float(np.max(ratios)), 0.15)

    def test_planetary_dense_span_includes_reference_when_offsets_are_positive(self):
        jd = 2455500.0
        r1 = np.array([50.0, 0.0, 0.0])
        v1 = np.array([0.0, np.sqrt(0.0002959122082855911 / 50.0), 0.0])
        dense = dense_two_body_span(
            r1,
            v1,
            10.0,
            20.0,
            planetary=True,
            reference_jd=jd,
        )
        self.assertTrue(np.all(np.isfinite(dense(10.0))))
        self.assertTrue(np.all(np.isfinite(dense(20.0))))

    def test_predict_observation_uses_supplied_observer_state(self):
        jd = 2458827.85454125
        observation = SkyObservation(
            "tess",
            jd,
            0.0,
            0.0,
            0.0,
            0.0,
            observer_position_ecliptic_au=[0.1, 0.0, 0.0],
            observer_velocity_ecliptic_au_day=[0.0, 0.0, 0.0],
        )
        predicted = predict_observation(
            np.array([1.0, 0.0, 0.0]),
            np.zeros(3),
            jd,
            observation=observation,
        )
        self.assertAlmostEqual(predicted["ra_deg"], 0.0)
        self.assertAlmostEqual(predicted["dec_deg"], 0.0)
        self.assertAlmostEqual(predicted["geocentric_distance_au"], 0.9)

    def test_topocentric_observer_differs_from_earth_center_by_observatory_scale(self):
        jd = 2458827.85454125
        observer, observer_velocity = topocentric_observer_state_ecliptic(jd, *PALOMAR_COORDINATES)
        earth, earth_velocity = earth_state_ecliptic(jd)
        separation = np.linalg.norm(observer - earth)
        self.assertGreater(separation, 2e-5)
        self.assertLess(separation, 5e-5)
        self.assertGreater(np.linalg.norm(observer_velocity - earth_velocity), 1e-5)

    def test_observer_rate_endpoint_state_overrides_linear_extrapolation(self):
        jd = 2458827.85454125
        observation = SkyObservation(
            "tess",
            jd,
            0.0,
            0.0,
            0.0,
            0.0,
            observer_position_ecliptic_au=[0.1, 0.0, 0.0],
            observer_velocity_ecliptic_au_day=[0.01, 0.0, 0.0],
            rate_half_step_day=2.0,
            observer_rate_plus_position_ecliptic_au=[0.3, 0.2, 0.1],
            observer_rate_plus_velocity_ecliptic_au_day=[0.02, 0.0, 0.0],
        )
        position, velocity = observation_observer_state_ecliptic(observation, jd + 2.0)
        np.testing.assert_allclose(position, [0.3, 0.2, 0.1])
        np.testing.assert_allclose(velocity, [0.02, 0.0, 0.0])

    def test_asymmetric_rate_endpoint_offsets_select_matching_observer_states(self):
        jd = 2458827.85454125
        observation = SkyObservation(
            "tess",
            jd,
            0.0,
            0.0,
            0.0,
            0.0,
            observer_position_ecliptic_au=[0.1, 0.0, 0.0],
            rate_half_step_day=2.5,
            rate_minus_offset_day=-1.0,
            rate_plus_offset_day=4.0,
            observer_rate_minus_position_ecliptic_au=[-0.2, 0.0, 0.0],
            observer_rate_plus_position_ecliptic_au=[0.5, 0.0, 0.0],
        )
        minus, _ = observation_observer_state_ecliptic(observation, jd - 1.0)
        plus, _ = observation_observer_state_ecliptic(observation, jd + 4.0)
        np.testing.assert_allclose(minus, [-0.2, 0.0, 0.0])
        np.testing.assert_allclose(plus, [0.5, 0.0, 0.0])

    def test_dense_two_body_span_interpolates_backward_and_forward(self):
        r1 = np.array([8.0, 43.0, 35.0])
        circular_speed = np.sqrt(0.0002959122082855911 / np.linalg.norm(r1))
        tangent = np.cross([0.0, 0.0, 1.0], r1)
        v1 = tangent / np.linalg.norm(tangent) * circular_speed
        dense = dense_two_body_span(r1, v1, -100.0, 100.0)
        for dt in [-100.0, -37.5, 0.0, 42.0, 100.0]:
            expected_r, expected_v = propagate_two_body(r1, v1, dt)
            state = dense(dt)
            np.testing.assert_allclose(state[:3], expected_r, rtol=0.0, atol=1e-7)
            np.testing.assert_allclose(state[3:], expected_v, rtol=0.0, atol=1e-9)
        with self.assertRaises(ValueError):
            dense(101.0)
        with self.assertRaises(ValueError):
            dense(-101.0)


if __name__ == "__main__":
    unittest.main()
