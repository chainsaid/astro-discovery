import sys
import tempfile
import unittest
from pathlib import Path

EXPERIMENT = Path(__file__).resolve().parents[1] / "experiments" / "tess-tno2-sector19"
sys.path.insert(0, str(EXPERIMENT))

try:
    import numpy as np

    import tess_ephemeris
    from tess_ephemeris import EphemerisSegment, TessEphemeris, cache_key, parse_vector_table
except ImportError as exc:
    np = None
    IMPORT_ERROR = exc
else:
    IMPORT_ERROR = None


@unittest.skipIf(np is None, f"experiment dependencies unavailable: {IMPORT_ERROR}")
class TessEphemerisTests(unittest.TestCase):
    def test_parse_vector_table_extracts_positions_and_velocities(self):
        text = """header
$$SOE
2458827.000000000 = A.D. 2019-Dec-09 12:00:00.0000 TDB
 X = 2.231734630666798E-01 Y = 9.595947195464343E-01 Z =-5.963830959526287E-04
 VX=-1.685652315744431E-02 VY= 3.112605345991973E-03 VZ= 3.382221784766289E-04
2458828.000000000 = A.D. 2019-Dec-10 12:00:00.0000 TDB
 X = 2.065756504587323E-01 Y = 9.624899648798573E-01 Z =-1.503906278101878E-04
 VX=-1.615456206156042E-02 VY= 2.760351648131878E-03 VZ= 5.715938367600898E-04
$$EOE
"""
        rows = parse_vector_table(text)
        self.assertEqual(len(rows), 2)
        self.assertEqual(rows[0]["jd"], 2458827.0)
        self.assertAlmostEqual(rows[0]["position_ecliptic_au"][0], 0.2231734630666798)
        self.assertAlmostEqual(rows[1]["velocity_ecliptic_au_day"][0], -0.01615456206156042)


    def test_load_queries_extra_steps_and_covers_unaligned_end(self):
        rows = [
            {
                "jd": 100.0,
                "position_ecliptic_au": [1.0, 2.0, 3.0],
                "velocity_ecliptic_au_day": [0.01, -0.02, 0.03],
            },
            {
                "jd": 102.0,
                "position_ecliptic_au": [1.02, 1.96, 3.06],
                "velocity_ecliptic_au_day": [0.01, -0.02, 0.03],
            },
        ]
        calls = []

        def fake_query(start_jd, end_jd, step_hours):
            calls.append((start_jd, end_jd, step_hours))
            return rows

        original = tess_ephemeris.query_horizons_vectors
        tess_ephemeris.query_horizons_vectors = fake_query
        try:
            with tempfile.TemporaryDirectory() as tmp:
                ephemeris = TessEphemeris.load(100.0, 101.5, cache_dir=tmp, step_hours=24.0)
                ephemeris.position_ecliptic(101.5)
        finally:
            tess_ephemeris.query_horizons_vectors = original
        self.assertEqual(calls, [(98.0, 103.5, 24.0)])


    def test_cache_only_accepts_existing_short_padding_cache(self):
        rows = [
            {
                "jd": 100.0,
                "position_ecliptic_au": [1.0, 2.0, 3.0],
                "velocity_ecliptic_au_day": [0.01, -0.02, 0.03],
            },
            {
                "jd": 101.0,
                "position_ecliptic_au": [1.01, 1.98, 3.03],
                "velocity_ecliptic_au_day": [0.01, -0.02, 0.03],
            },
        ]
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / cache_key(100.0, 101.5, 24.0)
            path.write_text('{"rows": ' + __import__("json").dumps(rows) + '}', encoding="utf-8")
            ephemeris = TessEphemeris.load(100.0, 101.5, cache_dir=tmp, step_hours=24.0, cache_only=True)
            ephemeris.position_ecliptic(101.0)


    def test_online_load_refreshes_short_cache(self):
        short_rows = [
            {
                "jd": 100.0,
                "position_ecliptic_au": [1.0, 2.0, 3.0],
                "velocity_ecliptic_au_day": [0.01, -0.02, 0.03],
            },
            {
                "jd": 101.0,
                "position_ecliptic_au": [1.01, 1.98, 3.03],
                "velocity_ecliptic_au_day": [0.01, -0.02, 0.03],
            },
        ]
        long_rows = short_rows + [{
            "jd": 103.5,
            "position_ecliptic_au": [1.035, 1.95, 3.075],
            "velocity_ecliptic_au_day": [0.01, -0.02, 0.03],
        }]
        calls = []

        def fake_query(start_jd, end_jd, step_hours):
            calls.append((start_jd, end_jd, step_hours))
            return long_rows

        original = tess_ephemeris.query_horizons_vectors
        tess_ephemeris.query_horizons_vectors = fake_query
        try:
            with tempfile.TemporaryDirectory() as tmp:
                path = Path(tmp) / cache_key(100.0, 101.5, 24.0)
                path.write_text('{"rows": ' + __import__("json").dumps(short_rows) + '}', encoding="utf-8")
                ephemeris = TessEphemeris.load(100.0, 101.5, cache_dir=tmp, step_hours=24.0)
                ephemeris.position_ecliptic(101.5)
        finally:
            tess_ephemeris.query_horizons_vectors = original
        self.assertEqual(calls, [(98.0, 103.5, 24.0)])

    def test_hermite_segment_preserves_position_derivative_for_linear_motion(self):
        rows = [
            {
                "jd": 100.0,
                "position_ecliptic_au": [1.0, 2.0, 3.0],
                "velocity_ecliptic_au_day": [0.01, -0.02, 0.03],
            },
            {
                "jd": 101.0,
                "position_ecliptic_au": [1.01, 1.98, 3.03],
                "velocity_ecliptic_au_day": [0.01, -0.02, 0.03],
            },
        ]
        segment = EphemerisSegment(rows)
        position, velocity = segment.state(100.4)
        np.testing.assert_allclose(position, [1.004, 1.992, 3.012], atol=1e-12)
        np.testing.assert_allclose(velocity, [0.01, -0.02, 0.03], atol=1e-12)


if __name__ == "__main__":
    unittest.main()
