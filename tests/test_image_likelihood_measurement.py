import sys
import unittest
from pathlib import Path

EXPERIMENT = Path(__file__).resolve().parents[1] / "experiments" / "tess-tno2-sector19"
sys.path.insert(0, str(EXPERIMENT))

try:
    import numpy as np

    from image_likelihood_measurement import fit_score_quadratic, quadratic_design
except ImportError as exc:
    np = None
    IMPORT_ERROR = exc
else:
    IMPORT_ERROR = None


@unittest.skipIf(np is None, f"experiment dependencies unavailable: {IMPORT_ERROR}")
class ImageLikelihoodMeasurement(unittest.TestCase):
    def test_quadratic_fit_recovers_covariance_and_peak(self):
        offsets = quadratic_design(step_xy=0.5, step_v=0.04)
        hessian = np.array([
            [100.0, 10.0, 5.0, 0.0],
            [10.0, 120.0, 0.0, 6.0],
            [5.0, 0.0, 150.0, 8.0],
            [0.0, 6.0, 8.0, 180.0],
        ])
        covariance = np.linalg.inv(hessian)
        true_peak = np.array([0.1, -0.08, 0.01, -0.005])
        gradient = hessian @ true_peak
        negative_loglike = 50.0 + offsets @ gradient - 0.5 * np.sum((offsets @ hessian) * offsets, axis=1)
        scores = np.sqrt(2.0 * negative_loglike)
        fit = fit_score_quadratic(offsets, scores)
        self.assertTrue(fit["positive_definite_before_floor"])
        self.assertLess(np.max(np.abs(fit["covariance"] - covariance)), 1e-8)
        self.assertLess(np.max(np.abs(fit["peak_correction"] - true_peak)), 1e-8)


if __name__ == "__main__":
    unittest.main()
