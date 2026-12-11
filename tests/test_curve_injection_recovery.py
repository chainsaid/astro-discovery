import sys
import unittest
from pathlib import Path

EXPERIMENT = Path(__file__).resolve().parents[1] / "experiments" / "tess-tno2-sector19"
sys.path.insert(0, str(EXPERIMENT))

try:
    import numpy as np

    from curve_injection_recovery import best_injection_match, inject_curve_source, pixel_integrated_gaussian
except ImportError as exc:
    np = None
    IMPORT_ERROR = exc
else:
    IMPORT_ERROR = None


@unittest.skipIf(np is None, f"experiment dependencies unavailable: {IMPORT_ERROR}")
class CurveInjectionRecovery(unittest.TestCase):
    def test_pixel_integrated_gaussian_conserves_flux(self):
        image = pixel_integrated_gaussian((30, 30), np.array([15.2]), np.array([14.7]), 2.5)
        self.assertAlmostEqual(float(image[0].sum()), 2.5, places=10)
        peak = np.unravel_index(np.argmax(image[0]), image[0].shape)
        self.assertLess(np.hypot(peak[1] - 15.2, peak[0] - 14.7), 1.0)

    def test_curve_injection_uses_exact_nonlinear_path(self):
        raw = np.zeros((4, 30, 30))
        tau = np.array([-1.0, 0.0, 1.0, 2.0])
        context = {
            "tau": tau,
            "vxs": np.array([-2.0, -2.64]),
            "vys": np.array([0.0, 0.0]),
            "dx_offsets": np.array([[0.0, 0.0], [0.0, 0.2], [0.0, -0.2], [0.0, 0.4]]),
            "dy_offsets": np.zeros((4, 2)),
        }
        injected, meta = inject_curve_source(raw, context, 15.0, 15.0, -2.64, 0.0, 1.0)
        self.assertEqual(meta["velocity_grid_index"], 1)
        self.assertGreater(injected[1, 15, 15], injected[1, 14, 15])
        self.assertAlmostEqual(float(injected.sum(axis=(1, 2)).mean()), 1.0, places=7)

    def test_best_injection_match_respects_velocity_tolerance(self):
        candidates = [{"rank": 1, "x": 10, "y": 11, "vx": -2.0, "vy": 0.0, "z": 8.0}]
        truth = {"x": 10, "y": 11, "vx": -2.09, "vy": 0.0}
        match, _ = best_injection_match(candidates, truth, velocity_tolerance=0.1)
        self.assertIsNotNone(match)
        match, _ = best_injection_match(candidates, truth, velocity_tolerance=0.05)
        self.assertIsNone(match)


if __name__ == "__main__":
    unittest.main()
