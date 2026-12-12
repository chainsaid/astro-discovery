import json
import sys
import unittest
from pathlib import Path

import numpy as np
from astropy.wcs import WCS

EXPERIMENT = Path(__file__).resolve().parents[1] / "experiments" / "tess-tno2-sector19"
sys.path.insert(0, str(EXPERIMENT))

from moving_followup_validation import validate_chain_detection_lineage  # noqa: E402
from moving_followup import (  # noqa: E402
    circular_orbit_state_from_truth,
    propagate_orbit_at_epoch,
    scan_truth_from_detection,
)


class StaticEphemeris:
    def position_equatorial(self, jd):
        return np.zeros(3)

    def velocity_equatorial(self, jd):
        return np.zeros(3)


def simple_wcs():
    wcs = WCS(naxis=2)
    wcs.wcs.crpix = [0.0, 0.0]
    wcs.wcs.crval = [80.0, 20.0]
    wcs.wcs.cdelt = [-0.006, 0.006]
    wcs.wcs.ctype = ["RA---TAN", "DEC--TAN"]
    return wcs


class MovingFollowupTest(unittest.TestCase):
    def test_scan_truth_subtracts_inverse_distance_observer_slope(self):
        wcs = simple_wcs()
        metrics = {
            "reference_epoch_btjd": 100.0,
            "pixel_scale_deg": 0.006,
            "cutout_shape": [85, 85],
            "exact_observer_path": {"reference_rho_au": 60.0, "linear_slope_px_day": [-3.0, 0.012]},
        }
        detection = {"x": 10.0, "y": 20.0, "vx": -2.64, "vy": 0.0}
        truth = scan_truth_from_detection(
            detection, metrics, wcs, StaticEphemeris(), {"ra_deg": 80.0, "dec_deg": 20.0},
        )
        distance = truth["distance_au"]
        expected_x = -2.64 - (-3.0 * 60.0 / distance)
        expected_y = 0.0 - (0.012 * 60.0 / distance)
        inversion = truth["scan_inversion"]
        self.assertAlmostEqual(inversion["heliocentric_vx_px_day"], expected_x, places=12)
        self.assertAlmostEqual(inversion["heliocentric_vy_px_day"], expected_y, places=12)
        self.assertGreater(inversion["heliocentric_vx_px_day"], detection["vx"])

    def test_scan_truth_rejects_missing_observer_path_metadata(self):
        metrics = {"reference_epoch_btjd": 100.0, "pixel_scale_deg": 0.006, "cutout_shape": [85, 85]}
        detection = {"x": 10.0, "y": 20.0, "vx": -2.64, "vy": 0.0}
        with self.assertRaisesRegex(ValueError, "exact_observer_path"):
            scan_truth_from_detection(
                detection, metrics, simple_wcs(), StaticEphemeris(), {"ra_deg": 80.0, "dec_deg": 20.0},
            )

    def test_zero_radial_orbit_state_is_transverse_for_zero_observer(self):
        wcs = simple_wcs()
        truth = {
            "reference_epoch_btjd": 100.0,
            "distance_au": 50.0,
            "heliocentric_rate_xi_deg_day": 0.001,
            "heliocentric_rate_eta_deg_day": -0.0005,
        }
        position, velocity, meta = circular_orbit_state_from_truth(
            truth, wcs, 10.0, 20.0, StaticEphemeris(),
        )
        self.assertAlmostEqual(np.dot(position, velocity), 0.0, places=12)
        self.assertAlmostEqual(np.linalg.norm(position), 50.0, places=12)
        self.assertAlmostEqual(meta["radial_velocity_au_day"], 0.0, places=14)
        same = propagate_orbit_at_epoch(position, velocity, 100.0, 100.0, StaticEphemeris(), wcs)
        ra, dec = wcs.pixel_to_world_values(10.0, 20.0)
        self.assertAlmostEqual(same["ra_deg"], float(ra), places=10)
        self.assertAlmostEqual(same["dec_deg"], float(dec), places=10)

    def test_zero_radial_orbit_state_is_transverse_with_offset_observer(self):
        class OffsetEphemeris(StaticEphemeris):
            def position_equatorial(self, jd):
                return np.array([1.0, 0.2, -0.1])

        wcs = simple_wcs()
        truth = {
            "reference_epoch_btjd": 100.0,
            "distance_au": 50.0,
            "heliocentric_rate_xi_deg_day": 0.001,
            "heliocentric_rate_eta_deg_day": -0.0005,
        }
        position, velocity, meta = circular_orbit_state_from_truth(
            truth, wcs, 10.0, 20.0, OffsetEphemeris(),
        )
        self.assertAlmostEqual(np.dot(position, velocity) / np.linalg.norm(position), 0.0, places=14)
        self.assertAlmostEqual(meta["radial_velocity_au_day"], 0.0, places=14)

    def test_chain_override_rejects_mismatched_detection_position(self):
        chain_metrics = {"top_physical_chain": {"epoch_positions": {"s19": {"x": 40, "y": 43}}}}
        detection = {"x": 48, "y": 31}
        with self.assertRaisesRegex(ValueError, "position"):
            validate_chain_detection_lineage(
                chain_metrics, EXPERIMENT / "matched-filter-scan-metrics-s19.json", {}, detection,
            )

    def test_tno2_followup_validation_artifact(self):
        artifact = json.loads((EXPERIMENT / "moving-followup-tno2-validation.json").read_text(encoding="utf-8"))
        self.assertEqual(artifact["schema"], "astro-moving-followup-validation-v1")
        self.assertTrue(artifact["interpretation"]["corrected_orbit_geometry_feasible_for_85px_followup"])
        self.assertTrue(artifact["interpretation"]["corrected_linear_geometry_feasible_for_85px_followup"])
        self.assertTrue(artifact["interpretation"]["raw_scan_coefficients_are_not_followup_ephemerides"])
        comparisons = artifact["comparisons"]
        self.assertLess(max(comparisons["s59"]["corrected_orbit_abs_error_px"]), 42.5)
        self.assertLess(max(comparisons["s73"]["corrected_orbit_abs_error_px"]), 42.5)
        self.assertLess(max(comparisons["s73"]["corrected_linear_abs_error_px"]), 42.5)
        self.assertGreater(comparisons["s73"]["corrected_linear_error_px"], 42.5)
        self.assertGreater(comparisons["s73"]["raw_scan_error_px"], 1000.0)
        envelope = artifact["prediction_envelope"]
        self.assertGreater(
            envelope["distance_only_radius_deg_by_epoch"]["s73"],
            envelope["scan_rate_only_radius_deg_by_epoch"]["s73"],
        )


if __name__ == "__main__":
    unittest.main()
