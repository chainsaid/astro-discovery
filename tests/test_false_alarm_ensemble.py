import sys
import unittest
from pathlib import Path

EXPERIMENT = Path(__file__).resolve().parents[1] / "experiments" / "tess-tno2-sector19"
sys.path.insert(0, str(EXPERIMENT))

try:
    import numpy as np

    from false_alarm_ensemble import finite_scan_top
except ImportError as exc:
    np = None
    IMPORT_ERROR = exc
else:
    IMPORT_ERROR = None


@unittest.skipIf(np is None, f"experiment dependencies unavailable: {IMPORT_ERROR}")
class FalseAlarmEnsemble(unittest.TestCase):
    def test_finite_scan_top_skips_uncovered_placeholders(self):
        summary = {"top": [
            {"z": None, "x": None, "y": None, "vx": 0.0},
            {"z": float("nan"), "x": 4, "y": 5, "vx": 1.0},
            {"z": 4.5, "x": 6, "y": 7, "vx": 2.0},
        ]}
        self.assertEqual(finite_scan_top(summary)["vx"], 2.0)
        self.assertIsNone(finite_scan_top({"top": summary["top"][:2]}))


if __name__ == "__main__":
    unittest.main()
