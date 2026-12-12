import json
import sys
import unittest
from pathlib import Path

EXPERIMENT = Path(__file__).resolve().parents[1] / "experiments" / "tess-tno2-sector19"
sys.path.insert(0, str(EXPERIMENT))

try:
    import numpy as np
    from astropy.wcs import WCS

    import link_epochs as le
    from cross_epoch_injection_recovery import (
        best_chain_match,
        exact_track_centers,
        pixel_from_tangent_position,
        pixel_velocity_from_tangent_rate,
        propagate_truth_to_epochs,
        tangent_position_from_pixel,
        tangent_rate_from_pixel_velocity,
        tangent_truth_from_first_pixel,
    )
except ImportError as exc:
    np = None
    IMPORT_ERROR = exc
else:
    IMPORT_ERROR = None


def simple_wcs():
    wcs = WCS(naxis=2)
    wcs.wcs.crval = [80.0, 20.0]
    wcs.wcs.crpix = [1.0, 1.0]
    wcs.wcs.cdelt = [0.1, 0.1]
    wcs.wcs.ctype = ["RA---TAN", "DEC--TAN"]
    return wcs.celestial


@unittest.skipIf(np is None, f"experiment dependencies unavailable: {IMPORT_ERROR}")
class CrossEpochInjectionTest(unittest.TestCase):
    def test_tangent_pixel_position_round_trip(self):
        wcs = simple_wcs()
        x, y = 12.4, -3.2
        row = tangent_position_from_pixel(wcs, x, y, 80.0, 20.0)
        out_x, out_y, _, _ = pixel_from_tangent_position(wcs, row["xi_deg"], row["eta_deg"], 80.0, 20.0)
        self.assertAlmostEqual(out_x, x, places=5)
        self.assertAlmostEqual(out_y, y, places=5)

    def test_tangent_pixel_velocity_round_trip(self):
        wcs = simple_wcs()
        x, y = 12.4, -3.2
        vx, vy = 1.7, -0.4
        vxi, veta = tangent_rate_from_pixel_velocity(wcs, x, y, vx, vy, 20.0)
        out_vx, out_vy = pixel_velocity_from_tangent_rate(wcs, x, y, vxi, veta, 20.0)
        self.assertAlmostEqual(out_vx, vx, places=5)
        self.assertAlmostEqual(out_vy, vy, places=5)

    def test_zero_observer_motion_preserves_heliocentric_track(self):
        wcs = simple_wcs()
        state = {
            "label": "e0",
            "wcs": wcs,
            "reference_epoch_btjd": 100.0,
            "observer_projection_au": np.array([0.0, 0.0]),
            "observer_derivative_au_day": np.array([0.0, 0.0]),
        }
        truth = {
            "heliocentric_reference_xi_deg": 0.2,
            "heliocentric_reference_eta_deg": -0.1,
            "heliocentric_rate_xi_deg_day": 0.001,
            "heliocentric_rate_eta_deg_day": -0.0002,
            "parallax_deg": 0.8,
        }
        rows = propagate_truth_to_epochs(truth, [state], 80.0, 20.0)
        self.assertAlmostEqual(rows[0]["xi_deg"], 0.2, places=12)
        self.assertAlmostEqual(rows[0]["eta_deg"], -0.1, places=12)
        self.assertAlmostEqual(rows[0]["vxi_deg_day"], 0.001, places=12)
        self.assertAlmostEqual(rows[0]["veta_deg_day"], -0.0002, places=12)

    def test_parallax_offsets_apparent_position_opposite_observer(self):
        wcs = simple_wcs()
        state = {
            "label": "e0",
            "wcs": wcs,
            "reference_epoch_btjd": 100.0,
            "observer_projection_au": np.array([0.5, -0.25]),
            "observer_derivative_au_day": np.array([0.01, 0.02]),
        }
        truth = {
            "heliocentric_reference_xi_deg": 0.2,
            "heliocentric_reference_eta_deg": -0.1,
            "heliocentric_rate_xi_deg_day": 0.001,
            "heliocentric_rate_eta_deg_day": -0.0002,
            "parallax_deg": 0.8,
        }
        row = propagate_truth_to_epochs(truth, [state], 80.0, 20.0)[0]
        self.assertAlmostEqual(row["xi_deg"], 0.2 - 0.4, places=12)
        self.assertAlmostEqual(row["eta_deg"], -0.1 + 0.2, places=12)
        self.assertAlmostEqual(row["vxi_deg_day"], 0.001 - 0.008, places=12)
        self.assertAlmostEqual(row["veta_deg_day"], -0.0002 - 0.016, places=12)

    def test_fixed_field_geometry_artifact_records_zero_usable_tracks(self):
        path = EXPERIMENT / "mining-pilot-fixed-field-cross-epoch-geometry.json"
        artifact = json.loads(path.read_text(encoding="utf-8"))
        self.assertEqual(artifact["schema"], "astro-fixed-field-cross-epoch-geometry-v1")
        self.assertEqual(artifact["sample_count_per_field"], 200)
        for label in ("field-001", "field-006", "field-008"):
            row = artifact["fields"][label]
            self.assertEqual(row["sample_count"], 200)
            self.assertEqual(row["usable_count"], 0)
            self.assertEqual(row["usable_fraction"], 0.0)
            self.assertEqual(row["min_coverage_quantiles"]["p100"], 0.0)

    def test_inverted_truth_exact_center_recovers_first_pixel(self):
        wcs = simple_wcs()
        east, north = le.tangent_basis(80.0, 20.0)

        class FakeEphemeris:
            def position_equatorial(self, jd):
                return 0.5 * east - 0.25 * north

            def velocity_equatorial(self, jd):
                return 0.01 * east + 0.02 * north

        state = {
            "label": "e0",
            "wcs": wcs,
            "reference_epoch_btjd": 100.0,
            "tm": np.array([100.0]),
            "observer_projection_au": np.array([0.5, -0.25]),
            "observer_derivative_au_day": np.array([0.01, 0.02]),
            "observer_instant_derivative_au_day": np.array([0.01, 0.02]),
            "tess_ephemeris": FakeEphemeris(),
        }
        x, y, vx, vy = 12.4, -3.2, 1.7, -0.4
        truth = tangent_truth_from_first_pixel(state, x, y, vx, vy, 80.0, 20.0, 0.1)
        centers_x, centers_y = exact_track_centers(state, truth, {"ra_deg": 80.0, "dec_deg": 20.0})
        self.assertAlmostEqual(centers_x[0], x, places=5)
        self.assertAlmostEqual(centers_y[0], y, places=5)

    def test_best_chain_match_uses_worst_epoch_position(self):
        chain = {
            "chain_rank": 1,
            "physical_chain_rank": 1,
            "epoch_positions": {
                "a": {"x": 10.4, "y": 20.2},
                "b": {"x": 31.0, "y": 40.0},
            },
        }
        truth = [
            {"label": "a", "x": 10.0, "y": 20.0},
            {"label": "b", "x": 30.5, "y": 40.1},
        ]
        match = best_chain_match([chain], truth)
        self.assertEqual(match["chain_rank"], 1)
        self.assertAlmostEqual(match["max_position_error_px"], 0.5099019513592785)
        self.assertIsNone(best_chain_match([chain], truth, position_tolerance=0.4))


if __name__ == "__main__":
    unittest.main()
