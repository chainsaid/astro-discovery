import sys
import unittest
from pathlib import Path

EXPERIMENT = Path(__file__).resolve().parents[1] / "experiments" / "tess-tno2-sector19"
sys.path.insert(0, str(EXPERIMENT))

try:
    import numpy as np

    from injection_recovery import best_injection_match, inject_moving_source
except ImportError as exc:  # experiment dependencies are optional for the stdlib framework tests
    np = None
    IMPORT_ERROR = exc
else:
    IMPORT_ERROR = None


@unittest.skipIf(np is None, f"experiment dependencies unavailable: {IMPORT_ERROR}")
class InjectionRecovery(unittest.TestCase):
    def test_inject_moving_source_conserves_flux_and_moves_center(self):
        residuals = np.zeros((3, 30, 30), dtype="f4")
        tau = np.array([-1.0, 0.0, 1.0])
        injected = inject_moving_source(residuals, tau, 15.0, 15.0, 2.0, 0.0, 4.0)
        for frame in injected:
            self.assertAlmostEqual(float(frame.sum()), 4.0, places=5)
        center_first = np.unravel_index(np.argmax(injected[0]), injected[0].shape)
        center_last = np.unravel_index(np.argmax(injected[-1]), injected[-1].shape)
        self.assertLess(center_first[1], center_last[1])

    def test_edge_injection_loses_flux_instead_of_renormalizing_it(self):
        residuals = np.zeros((1, 30, 30), dtype="f4")
        injected = inject_moving_source(residuals, np.array([0.0]), -2.0, 15.0, 0.0, 0.0, 4.0)
        self.assertLess(float(injected[0].sum()), 0.2)
        interior = inject_moving_source(residuals, np.array([0.0]), 15.0, 15.0, 0.0, 0.0, 4.0)
        self.assertAlmostEqual(float(interior[0].sum()), 4.0, places=5)

    def test_best_injection_match_requires_position_and_velocity(self):
        candidates = [
            {"rank": 1, "x": 20, "y": 20, "vx": -2.0, "vy": 0.0, "z": 5.0},
            {"rank": 2, "x": 10, "y": 10, "vx": -2.0, "vy": 0.0, "z": 4.0},
        ]
        truth = {"x": 10, "y": 10, "vx": -2.02, "vy": 0.01}
        match, matches = best_injection_match(candidates, truth)
        self.assertEqual(match["rank"], 2)
        self.assertEqual(len(matches), 2)
        no_match, _ = best_injection_match(candidates, truth, position_tolerance=0.1, velocity_tolerance=0.01)
        self.assertIsNone(no_match)


if __name__ == "__main__":
    unittest.main()
