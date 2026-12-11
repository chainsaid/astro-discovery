import sys
import unittest
from pathlib import Path

EXPERIMENT = Path(__file__).resolve().parents[1] / "experiments" / "tess-tno2-sector19"
sys.path.insert(0, str(EXPERIMENT))

try:
    import numpy as np

    from curve_refine import path_mean, refine_candidate
except ImportError as exc:
    np = None
    IMPORT_ERROR = exc
else:
    IMPORT_ERROR = None


@unittest.skipIf(np is None, f"experiment dependencies unavailable: {IMPORT_ERROR}")
class CurveRefine(unittest.TestCase):
    def test_refines_quadratic_motion(self):
        nt = 25
        tau = np.linspace(-12.0, 12.0, nt)
        rng = np.random.default_rng(3)
        data = (0.002 * rng.normal(size=(nt, 50, 50))).astype("f4")
        truth = {"x": 25.0, "y": 25.0, "vx": -0.8, "vy": 0.15, "ax": -0.006, "ay": 0.004}
        yy, xx = np.indices(data.shape[1:])
        for i, dt in enumerate(tau):
            x = truth["x"] + truth["vx"] * dt + 0.5 * truth["ax"] * dt**2
            y = truth["y"] + truth["vy"] * dt + 0.5 * truth["ay"] * dt**2
            data[i] += 4.0 * np.exp(-((xx - x)**2 + (yy - y)**2) / (2 * 0.8**2))

        candidate = {"x": 25, "y": 25, "vx": -0.8, "vy": 0.15}
        linear = path_mean(
            data,
            np.ones(nt),
            tau,
            [candidate["x"], candidate["y"], candidate["vx"], candidate["vy"], 0.0, 0.0],
        )
        refined = refine_candidate(data, np.ones(nt), tau, candidate)
        self.assertGreater(refined["refined_path_mean"], linear)
        self.assertAlmostEqual(refined["quadratic_x_px_day2"], truth["ax"], delta=0.002)
        self.assertAlmostEqual(refined["quadratic_y_px_day2"], truth["ay"], delta=0.002)
        self.assertAlmostEqual(refined["vx"], truth["vx"], delta=0.03)
        self.assertAlmostEqual(refined["vy"], truth["vy"], delta=0.03)


if __name__ == "__main__":
    unittest.main()
