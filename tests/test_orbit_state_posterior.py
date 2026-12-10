import sys
import unittest
from pathlib import Path

EXPERIMENT = Path(__file__).resolve().parents[1] / "experiments" / "tess-tno2-sector19"
sys.path.insert(0, str(EXPERIMENT))

try:
    import numpy as np

    from orbit_state_posterior import summarize_state_samples
except ImportError as exc:
    np = None
    IMPORT_ERROR = exc
else:
    IMPORT_ERROR = None


@unittest.skipIf(np is None, f"experiment dependencies unavailable: {IMPORT_ERROR}")
class OrbitStatePosterior(unittest.TestCase):
    def test_summarize_state_samples_returns_orbital_element_percentiles(self):
        r = np.array([8.0, 43.0, 35.0])
        circular_speed = np.sqrt(0.0002959122082855911 / np.linalg.norm(r))
        tangent = np.cross([0.0, 0.0, 1.0], r)
        v = tangent / np.linalg.norm(tangent) * circular_speed
        state = np.concatenate([r, v])
        summary = summarize_state_samples([state, state])
        self.assertIn("semimajor_axis_au", summary)
        self.assertGreater(summary["semimajor_axis_au"]["median"], 0.0)
        self.assertGreaterEqual(summary["eccentricity"]["sigma68_high"], 0.0)


if __name__ == "__main__":
    unittest.main()
