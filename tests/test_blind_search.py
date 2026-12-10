import sys
import unittest
from pathlib import Path

EXPERIMENT = Path(__file__).resolve().parents[1] / "experiments" / "tess-tno2-sector19"
sys.path.insert(0, str(EXPERIMENT))

try:
    import numpy as np

    from blind_search import cluster_candidates, scan_velocities
except ImportError as exc:  # experiment dependencies are optional for the stdlib framework tests
    np = None
    IMPORT_ERROR = exc
else:
    IMPORT_ERROR = None


@unittest.skipIf(np is None, f"experiment dependencies unavailable: {IMPORT_ERROR}")
class BlindSearch(unittest.TestCase):
    def test_scan_recovers_positive_linear_motion(self):
        nt = 9
        size = 25
        tau = np.arange(nt, dtype=float) - 4
        rng = np.random.default_rng(1)
        data = (0.001 * rng.normal(size=(nt, size, size))).astype("f4")
        for i in range(nt):
            data[i, 12, int(round(12 + tau[i]))] += 5
        out = scan_velocities(
            data,
            np.ones(nt),
            tau,
            np.array([0.0, 1.0, 2.0]),
            np.zeros(3),
            3,
        )
        self.assertEqual(int(np.argmax(out[:, 3])), 1)
        self.assertEqual(int(out[1, 1]), 12)
        self.assertEqual(int(out[1, 2]), 12)

    def test_cluster_candidates_merges_adjacent_velocity_samples(self):
        rows = [
            {"z": 6.0, "x": 20, "y": 20, "vx": -2.0, "vy": 0.0},
            {"z": 5.9, "x": 20, "y": 20, "vx": -2.02, "vy": 0.01},
            {"z": 5.5, "x": 40, "y": 20, "vx": -1.0, "vy": 0.0},
        ]
        clustered = cluster_candidates(rows)
        self.assertEqual(len(clustered), 2)
        self.assertEqual(clustered[0]["vx"], -2.0)
        self.assertEqual(clustered[1]["x"], 40)


if __name__ == "__main__":
    unittest.main()
