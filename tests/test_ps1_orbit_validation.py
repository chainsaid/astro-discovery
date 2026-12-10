import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiments" / "tess-tno2-sector19"))

from ps1_orbit_validation import tangent_separation


class PS1OrbitValidation(unittest.TestCase):
    def test_tangent_separation_uses_sky_wrapping_and_cosine(self):
        east, north, separation = tangent_separation(359.999, 10.0, 0.001, 10.001)
        self.assertAlmostEqual(east, 7.0906, places=3)
        self.assertAlmostEqual(north, 3.6, places=6)
        self.assertAlmostEqual(separation, (east**2 + north**2) ** 0.5, places=8)


if __name__ == "__main__":
    unittest.main()
