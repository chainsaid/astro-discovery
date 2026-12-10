import sys
import unittest
from pathlib import Path

EXPERIMENT = Path(__file__).resolve().parents[1] / "experiments" / "tess-tno2-sector19"
sys.path.insert(0, str(EXPERIMENT))

try:
    import numpy as np

    from orbit_ephemeris import ephemeris_from_state, evenly_spaced_rows
    from orbit_fit import (
        ECLIPTIC_TO_EQUATORIAL,
        earth_heliocentric_equatorial,
        ra_dec,
    )
except ImportError as exc:
    np = None
    IMPORT_ERROR = exc
else:
    IMPORT_ERROR = None


@unittest.skipIf(np is None, f"experiment dependencies unavailable: {IMPORT_ERROR}")
class OrbitEphemeris(unittest.TestCase):
    def test_evenly_spaced_rows_cover_full_chain(self):
        rows = list(range(100))
        thinned = evenly_spaced_rows(rows, 10)
        self.assertEqual(thinned[0], 0)
        self.assertEqual(thinned[-1], 99)
        self.assertGreater(len(thinned), 5)
        self.assertLess(len(thinned), 15)

    def test_no_light_time_ephemeris_uses_instantaneous_geometry(self):
        r = np.array([8.0, 43.0, 35.0])
        circular_speed = np.sqrt(0.0002959122082855911 / np.linalg.norm(r))
        tangent = np.cross([0.0, 0.0, 1.0], r)
        v = tangent / np.linalg.norm(tangent) * circular_speed
        jd = 2459000.0
        state = {"jd": jd, "r_au": r.tolist(), "v_au_day": v.tolist()}
        row = ephemeris_from_state(state, [jd], light_time=False)[0]
        object_eq = ECLIPTIC_TO_EQUATORIAL @ r
        geocentric = object_eq - np.array(earth_heliocentric_equatorial(jd))
        expected_ra, expected_dec = ra_dec(geocentric / np.linalg.norm(geocentric))
        self.assertAlmostEqual(row["ra_deg"], expected_ra, places=9)
        self.assertAlmostEqual(row["dec_deg"], expected_dec, places=9)


if __name__ == "__main__":
    unittest.main()
