import sys
import unittest
from unittest import mock
from pathlib import Path

EXPERIMENT = Path(__file__).resolve().parents[1] / "experiments" / "tess-tno2-sector19"
sys.path.insert(0, str(EXPERIMENT))

try:
    import numpy as np

    import curve_injection_recovery as ci
    from curve_injection_recovery import best_injection_match, inject_curve_source, injection_pairs, pixel_integrated_gaussian, random_injection_trials, reconstruction_settings, track_coverage_fraction
except ImportError as exc:
    np = None
    IMPORT_ERROR = exc
else:
    IMPORT_ERROR = None


@unittest.skipIf(np is None, f"experiment dependencies unavailable: {IMPORT_ERROR}")
class CurveInjectionRecovery(unittest.TestCase):
    def test_pixel_integrated_gaussian_conserves_flux(self):
        image = pixel_integrated_gaussian((30, 30), np.array([15.2]), np.array([14.7]), 2.5)
        self.assertAlmostEqual(float(image[0].sum()), 2.5, places=10)
        peak = np.unravel_index(np.argmax(image[0]), image[0].shape)
        self.assertLess(np.hypot(peak[1] - 15.2, peak[0] - 14.7), 1.0)

    def test_curve_injection_uses_exact_nonlinear_path(self):
        raw = np.zeros((4, 30, 30))
        tau = np.array([-1.0, 0.0, 1.0, 2.0])
        context = {
            "tau": tau,
            "vxs": np.array([-2.0, -2.64]),
            "vys": np.array([0.0, 0.0]),
            "dx_offsets": np.array([[0.0, 0.0], [0.0, 0.2], [0.0, -0.2], [0.0, 0.4]]),
            "dy_offsets": np.zeros((4, 2)),
        }
        injected, meta = inject_curve_source(raw, context, 15.0, 15.0, -2.64, 0.0, 1.0)
        self.assertEqual(meta["velocity_grid_index"], 1)
        self.assertGreater(injected[1, 15, 15], injected[1, 14, 15])
        self.assertAlmostEqual(float(injected.sum(axis=(1, 2)).mean()), 1.0, places=7)


    def test_reconstruction_settings_follow_scan_metrics(self):
        settings = reconstruction_settings.__wrapped__ if hasattr(reconstruction_settings, "__wrapped__") else reconstruction_settings
        import json, tempfile
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "scan.json"
            path.write_text(json.dumps({
                "bin_hours": 4.0,
                "margin_px": 7,
                "ephemeris_step_hours": 6.0,
                "search_domain": {"speed_range_px_day": [1.5, 4.5], "velocity_step_px_day": 0.08, "parallactic_cone_deg": 20.0, "velocity_plane": "oriented-parallax"},
                "scattered_light_rejection": {"sigma": 2.5},
                "matched_filter": {"filter_sigma_px": 0.7},
                "noise_calibration": {"noise_scale_factor": 1.7, "positions": [{}] * 25},
                "calibrate_candidates": 6,
                "epsf_solver": "fast-normal-equations-v1",
            }))
            row = settings(path)
        self.assertEqual(row["bin_hours"], 4.0)
        self.assertEqual(row["margin"], 7)
        self.assertEqual(row["velocity_step"], 0.08)
        self.assertEqual(row["min_speed"], 1.5)
        self.assertEqual(row["max_speed"], 4.5)
        self.assertEqual(row["parallactic_cone_deg"], 20.0)
        self.assertEqual(row["filter_sigma"], 0.7)
        self.assertEqual(row["ephemeris_step_hours"], 6.0)
        self.assertEqual(row["noise_grid_count"], 5)
        self.assertEqual(row["noise_scale_factor"], 1.7)
        self.assertEqual(row["calibrate_candidates"], 6)
        self.assertTrue(row["oriented_velocity_grid"])
        self.assertEqual(row["epsf_solver"], "fast-normal-equations-v1")


    def test_random_injection_count_selects_paired_trials_not_cross_product(self):
        pairs = injection_pairs([(1, 2), (3, 4), (5, 6), (7, 8)], [(-1, 0), (-2, 0), (-3, 0), (-4, 0)], paired=True)
        explicit = injection_pairs([(1, 2), (3, 4)], [(-1, 0), (-2, 0)], paired=False)
        self.assertEqual(len(pairs), 4)
        self.assertEqual(pairs[0], ((1, 2), (-1, 0)))
        self.assertEqual(len(explicit), 4)

    def test_random_injection_trials_are_in_bounds_and_on_scan_domain(self):
        velocities_flat = [(-2.0, 0.0), (-1.96, 0.04), (-1.92, -0.04)]
        context = {
            "vxs": np.array([row[0] for row in velocities_flat]),
            "vys": np.array([row[1] for row in velocities_flat]),
            "tau": np.array([0.0]),
            "weights": np.array([1.0]),
            "dx_offsets": np.zeros((1, 3)),
            "dy_offsets": np.zeros((1, 3)),
        }
        inverse_variance = np.ones((1, 80, 90))
        positions, velocities = random_injection_trials(context, inverse_variance, (80, 90), 5, 11, 8)
        self.assertEqual(len(positions), 5)
        self.assertEqual(len(velocities), 5)
        self.assertTrue(all(12 <= x <= 77 and 12 <= y <= 67 for x, y in positions))
        self.assertTrue(all(tuple(row) in velocities_flat for row in velocities))

    def test_random_injection_trials_reject_tracks_below_scan_coverage(self):
        context = {
            "vxs": np.array([100.0]),
            "vys": np.array([0.0]),
            "tau": np.array([-1.0, 1.0]),
            "weights": np.array([1.0, 1.0]),
            "dx_offsets": np.zeros((2, 1)),
            "dy_offsets": np.zeros((2, 1)),
        }
        inverse_variance = np.ones((2, 80, 90))
        self.assertEqual(track_coverage_fraction(context, inverse_variance, (80, 90), 45.0, 40.0, 0), 0.0)
        with self.assertRaisesRegex(ValueError, "unobservable tracks"):
            random_injection_trials(context, inverse_variance, (80, 90), 1, 11, 8)

    def test_track_coverage_requires_positive_inverse_variance(self):
        context = {
            "vxs": np.array([0.0]),
            "vys": np.array([0.0]),
            "tau": np.array([0.0, 1.0]),
            "weights": np.array([1.0, 1.0]),
            "dx_offsets": np.zeros((2, 1)),
            "dy_offsets": np.zeros((2, 1)),
        }
        inverse_variance = np.ones((2, 80, 90))
        inverse_variance[1] = 0.0
        self.assertEqual(track_coverage_fraction(context, inverse_variance, (80, 90), 45.0, 40.0, 0), 0.5)

    def test_best_injection_match_respects_velocity_tolerance(self):
        candidates = [{"rank": 1, "x": 10, "y": 11, "vx": -2.0, "vy": 0.0, "z": 8.0}]
        truth = {"x": 10, "y": 11, "vx": -2.09, "vy": 0.0}
        match, _ = best_injection_match(candidates, truth, velocity_tolerance=0.1)
        self.assertIsNotNone(match)
        match, _ = best_injection_match(candidates, truth, velocity_tolerance=0.05)
        self.assertIsNone(match)


    def test_scan_residuals_can_optionally_return_velocity_scan_rows(self):
        residuals = np.zeros((1, 2, 2))
        tm = np.array([0.0])
        context = {
            "domain": np.ones(1, dtype=bool),
            "tau": tm,
            "vxs": np.array([1.0]),
            "vys": np.array([0.0]),
            "dx_offsets": np.zeros((1, 1)),
            "dy_offsets": np.zeros((1, 1)),
        }
        numerator = np.ones((1, 2, 2))
        inverse_variance = np.ones((1, 2, 2))
        weights = np.ones(1)
        scan = np.array([[2.0, 1.0, 1.0, 1.0, 1.0, 1.0]])
        with mock.patch.object(ci, "prepare_matched_filter_frames", return_value=(numerator, inverse_variance, weights, None, {"meta": True})), \
             mock.patch.object(ci, "run_exact_scan", return_value=scan), \
             mock.patch.object(ci, "summarize_matched_scan", return_value={"clustered_candidates": []}):
            without_scan = ci.scan_residuals(residuals, tm, context)
            with_scan = ci.scan_residuals(residuals, tm, context, return_scan=True)
        self.assertEqual(len(without_scan), 5)
        self.assertEqual(len(with_scan), 5)
        self.assertIs(with_scan[-1], scan)
        self.assertIsNot(without_scan[-1], scan)


if __name__ == "__main__":
    unittest.main()
