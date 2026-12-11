import sys
import unittest
from pathlib import Path

EXPERIMENT = Path(__file__).resolve().parents[1] / "experiments" / "tess-tno2-sector19"
sys.path.insert(0, str(EXPERIMENT))

try:
    import numpy as np

    from orbit_fit import SkyObservation
    from orbit_posterior import fit_orbit_parameters, thinned_flat_indices
except ImportError as exc:
    np = None
    IMPORT_ERROR = exc
else:
    IMPORT_ERROR = None


@unittest.skipIf(np is None, f"experiment dependencies unavailable: {IMPORT_ERROR}")
class OrbitPosterior(unittest.TestCase):
    def test_thinned_flat_indices_cover_all_walker_positions(self):
        # emcee's flattened chain stores walkers contiguously within each step.
        # A fixed stride must not collapse the stored posterior to a subset of
        # walker lanes, as happened for 16 walkers with a stride of four.
        walkers = 16
        steps = 600
        indices = thinned_flat_indices(walkers * steps, target_count=2000, seed=12)
        lanes = indices % walkers
        self.assertEqual(len(indices), 2000)
        self.assertEqual(len(np.unique(lanes)), walkers)
        self.assertEqual(indices[0] // walkers, 0)
        self.assertEqual(indices[-1] // walkers, steps - 1)

    def test_benchmark_like_fit_reaches_small_gradient(self):
        # This regression case is numerically stiff because Lambert finite
        # differences amplify roundoff in the universal-variable solver.  The
        # explicit finite-difference step should keep the optimizer from
        # declaring convergence with a large residual gradient.
        observations = [
            SkyObservation("s19", 2458827.85454125, 79.04855053039092, 38.93450674873658, -0.01955027580067419, -0.001042041985820985),
            SkyObservation("s59", 2459923.90429156, 82.07938552549728, 38.86476963269819, -0.0199498752689339, -0.0007633478566667684),
            SkyObservation("s73", 2460295.78410323, 82.97500122236805, 38.82349839259902, -0.01967455972431006, -0.001432462809921841),
        ]
        fit, _ = fit_orbit_parameters(
            observations,
            [57.87091193, 56.7712858, 0.0, 0.0, 0.0, 0.0],
        )
        self.assertLess(fit["optimizer"]["optimality"], 0.1)
        self.assertLess(fit["chi2"], 4.0)


if __name__ == "__main__":
    unittest.main()
