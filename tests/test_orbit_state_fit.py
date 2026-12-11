import sys
import unittest
from pathlib import Path

EXPERIMENT = Path(__file__).resolve().parents[1] / "experiments" / "tess-tno2-sector19"
sys.path.insert(0, str(EXPERIMENT))

try:
    import numpy as np

    from orbit_fit import SkyObservation, predict_observation, propagate_two_body
    from orbit_state_fit import evaluate_state, fit_state_orbit
except ImportError as exc:
    np = None
    IMPORT_ERROR = exc
else:
    IMPORT_ERROR = None


@unittest.skipIf(np is None, f"experiment dependencies unavailable: {IMPORT_ERROR}")
class OrbitStateFit(unittest.TestCase):
    def synthetic_case(self):
        jd1 = 2458827.85454125
        r1 = np.array([8.0, 43.0, 35.0])
        circular_speed = np.sqrt(0.0002959122082855911 / np.linalg.norm(r1))
        tangent = np.cross([0.0, 0.0, 1.0], r1)
        v1 = tangent / np.linalg.norm(tangent) * circular_speed
        epochs = [jd1, jd1 + 400.0, jd1 + 800.0]
        observations = []
        for index, jd in enumerate(epochs):
            r, v = propagate_two_body(r1, v1, jd - jd1)
            predicted = predict_observation(r, v, jd)
            cosdec = np.cos(np.radians(predicted["dec_deg"]))
            observations.append(SkyObservation(
                str(index), jd, predicted["ra_deg"], predicted["dec_deg"],
                predicted["east_rate_deg_day"] / cosdec, predicted["north_rate_deg_day"],
            ))
        return jd1, r1, v1, observations

    def test_evaluate_state_recovers_synthetic_two_body_orbit(self):
        jd1, r1, v1, observations = self.synthetic_case()
        result = evaluate_state(
            observations, jd1, r1, v1,
            position_sigma_arcsec=1.0,
            rate_sigma_deg_day=1e-5,
            light_time=False,
        )
        self.assertLess(result["chi2"], 1e-4)
        self.assertTrue(result["physical"])

    def test_state_fit_improves_a_perturbed_synthetic_orbit(self):
        jd1, r1, v1, observations = self.synthetic_case()
        initial = {"jd": jd1, "r_au": r1 + np.array([2e-4, -1e-4, 1e-4]), "v_au_day": v1}
        result, _ = fit_state_orbit(
            observations, initial,
            position_sigma_arcsec=1.0,
            rate_sigma_deg_day=1e-5,
            light_time=False,
            max_nfev=80,
        )
        self.assertLess(result["chi2"], 1e-3)


if __name__ == "__main__":
    unittest.main()
