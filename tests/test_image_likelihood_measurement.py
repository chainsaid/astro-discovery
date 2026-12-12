import sys
import unittest
from pathlib import Path

EXPERIMENT = Path(__file__).resolve().parents[1] / "experiments" / "tess-tno2-sector19"
sys.path.insert(0, str(EXPERIMENT))

try:
    import numpy as np

    from curve_refine import candidate_from_production_chain as curve_candidate_from_production_chain
    from image_likelihood_measurement import candidate_from_production_chain, candidate_near_truth, fit_score_quadratic, nonlinear_endpoint_rate_correction, quadratic_design, scan_reconstruction_settings, measurement_velocity_paths
except ImportError as exc:
    np = None
    IMPORT_ERROR = exc
else:
    IMPORT_ERROR = None


@unittest.skipIf(np is None, f"experiment dependencies unavailable: {IMPORT_ERROR}")
class ImageLikelihoodMeasurement(unittest.TestCase):
    def test_quadratic_fit_recovers_covariance_and_peak(self):
        offsets = quadratic_design(step_xy=0.5, step_v=0.04)
        hessian = np.array([
            [100.0, 10.0, 5.0, 0.0],
            [10.0, 120.0, 0.0, 6.0],
            [5.0, 0.0, 150.0, 8.0],
            [0.0, 6.0, 8.0, 180.0],
        ])
        covariance = np.linalg.inv(hessian)
        true_peak = np.array([0.1, -0.08, 0.01, -0.005])
        gradient = hessian @ true_peak
        negative_loglike = 50.0 + offsets @ gradient - 0.5 * np.sum((offsets @ hessian) * offsets, axis=1)
        scores = np.sqrt(2.0 * negative_loglike)
        fit = fit_score_quadratic(offsets, scores)
        self.assertTrue(fit["positive_definite_before_floor"])
        self.assertLess(np.max(np.abs(fit["covariance"] - covariance)), 1e-8)
        self.assertLess(np.max(np.abs(fit["peak_correction"] - true_peak)), 1e-8)

    def test_quadratic_fit_drops_nonfinite_neighbor_scores(self):
        offsets = quadratic_design(step_xy=0.5, step_v=0.04)
        scores = 8.0 + 0.2 * offsets[:, 0] - 0.1 * offsets[:, 1] + 0.05 * offsets[:, 2]
        scores[[3, 7, 19]] = np.nan
        fit = fit_score_quadratic(offsets, scores)
        self.assertEqual(fit["finite_score_count"], 18)
        self.assertEqual(fit["dropped_nonfinite_score_count"], 3)
        self.assertTrue(np.isfinite(fit["covariance"]).all())
        scores[0] = np.nan
        with self.assertRaisesRegex(ValueError, "center score"):
            fit_score_quadratic(offsets, scores)




    def test_scan_reconstruction_settings_follow_scan_metrics(self):
        settings = scan_reconstruction_settings({
            "bin_hours": 6.0,
            "ephemeris_step_hours": 1.5,
            "scattered_light_rejection": {"sigma": 4.0},
            "matched_filter": {"filter_sigma_px": 1.1},
            "epsf_solver": "fast-normal-equations-v1",
            "search_domain": {
                "speed_range_px_day": [0.5, 8.0],
                "parallactic_cone_deg": 20.0,
                "velocity_step_px_day": 0.08,
            },
        })
        self.assertEqual(settings["bin_hours"], 6.0)
        self.assertEqual(settings["background_outlier_sigma"], 4.0)
        self.assertEqual(settings["filter_sigma"], 1.1)
        self.assertEqual(settings["velocity_step"], 0.08)
        self.assertEqual(settings["min_speed"], 0.5)
        self.assertEqual(settings["max_speed"], 8.0)
        self.assertEqual(settings["parallactic_cone_deg"], 20.0)
        self.assertEqual(settings["ephemeris_step_hours"], 1.5)
        self.assertEqual(settings["epsf_solver"], "fast-normal-equations-v1")


    def test_measurement_velocity_paths_are_continuous_not_scan_grid_snapped(self):
        class FakeObserverPath:
            def trial_offsets(self, times, distances):
                self.distances = np.asarray(distances, dtype=float)
                return (
                    np.zeros((len(times), len(distances))),
                    np.zeros((len(times), len(distances))),
                )

        observer = FakeObserverPath()
        context = {
            "tau": np.array([-1.0, 0.0, 1.0]),
            "observer_path": observer,
            # Approximate TESS pixel scale in degrees; only monotonic distance
            # inference matters for this regression test.
            "pixel_scale_deg": 0.0058,
        }
        velocities = np.array([[-2.68, -0.04], [-2.56, -0.04]])
        vxs, vys, dx, dy, distances = measurement_velocity_paths(context, velocities)
        np.testing.assert_allclose(vxs, velocities[:, 0])
        np.testing.assert_allclose(vys, velocities[:, 1])
        self.assertEqual(dx.shape, (3, 2))
        self.assertNotAlmostEqual(float(distances[0]), float(distances[1]))

    def test_candidate_near_truth_reads_separate_score_artifact(self):
        candidate = candidate_near_truth({
            "candidate_matches": [{"rank": 3, "x": 40.0, "y": 42.0, "vx": -2.72, "vy": 0.04, "position_error_px": 0.5}],
            "two_stage_matches": [],
        })
        self.assertEqual((candidate["rank"], candidate["x"], candidate["y"]), (3, 40.0, 42.0))


    def test_curve_refinement_selects_candidate_by_chain_position(self):
        scan_metrics = {
            "sector": 59,
            "forward_time": {"clustered_candidates": [
                {"rank": 1, "x": 19.0, "y": 62.0, "vx": -1.16, "vy": 0.24},
                {"rank": 7, "x": 40.0, "y": 43.0, "vx": -2.68, "vy": -0.04},
            ]},
        }
        chain_metrics = {
            "top_physical_chain": {
                "epoch_ranks": {"s59": 2},
                "epoch_positions": {"s59": {"x": 40.0, "y": 43.0}},
                "physical_chain_rank": 1,
            }
        }
        candidate = curve_candidate_from_production_chain(scan_metrics, chain_metrics)
        self.assertEqual(candidate["rank"], 7)
        self.assertEqual(candidate["production_chain_epoch_rank"], 2)
        self.assertEqual(candidate["selection"], "blind-production-chain-position")

    def test_candidate_from_production_chain_uses_chain_rank_not_truth(self):
        scan_metrics = {
            "sector": 59,
            "post_selection_consistency_filtered_candidates": [
                {"rank": 1, "x": 19.0, "y": 62.0, "vx": -1.16, "vy": 0.24},
                {"rank": 2, "x": 40.0, "y": 43.0, "vx": -2.68, "vy": -0.04},
            ],
        }
        chain_metrics = {
            "top_physical_chain": {
                "epoch_ranks": {"s59": 2},
                "epoch_positions": {"s59": {"x": 40.0, "y": 43.0}},
                "chain_rank": 1,
                "physical_chain_rank": 1,
            }
        }
        candidate = candidate_from_production_chain(scan_metrics, chain_metrics)
        self.assertEqual((candidate["x"], candidate["y"], candidate["vx"], candidate["vy"]), (40.0, 43.0, -2.68, -0.04))
        self.assertEqual(candidate["selection"], "blind-production-chain")


    def test_candidate_from_production_chain_can_select_lower_physical_rank(self):
        scan_metrics = {
            "sector": 59,
            "post_selection_consistency_filtered_candidates": [
                {"rank": 2, "x": 40.0, "y": 43.0, "vx": -2.68, "vy": -0.04},
                {"rank": 4, "x": 20.0, "y": 44.0, "vx": -2.00, "vy": 0.10},
            ],
        }
        chain_metrics = {
            "top_physical_chains": [
                {
                    "epoch_ranks": {"s59": 2},
                    "epoch_positions": {"s59": {"x": 40.0, "y": 43.0}},
                    "chain_rank": 1,
                    "physical_chain_rank": 1,
                },
                {
                    "epoch_ranks": {"s59": 4},
                    "epoch_positions": {"s59": {"x": 20.0, "y": 44.0}},
                    "chain_rank": 5,
                    "physical_chain_rank": 2,
                },
            ]
        }
        candidate = candidate_from_production_chain(scan_metrics, chain_metrics, physical_chain_rank=2)
        self.assertEqual((candidate["rank"], candidate["x"], candidate["physical_chain_rank"]), (4, 20.0, 2))


    def test_candidate_from_production_chain_accepts_configured_epoch_label(self):
        scan_metrics = {
            "sector": 59,
            "post_selection_consistency_filtered_candidates": [
                {"rank": 2, "x": 40.0, "y": 43.0, "vx": -2.68, "vy": -0.04},
            ],
        }
        chain_metrics = {
            "top_physical_chain": {
                "epoch_ranks": {"second-visit": 2},
                "epoch_positions": {"second-visit": {"x": 40.0, "y": 43.0}},
                "chain_rank": 1,
                "physical_chain_rank": 1,
            }
        }
        candidate = candidate_from_production_chain(
            scan_metrics, chain_metrics, epoch_label="second-visit"
        )
        self.assertEqual((candidate["epoch"], candidate["rank"]), ("second-visit", 2))


    def test_missing_physical_chain_error_is_distinct(self):
        chain_metrics = {"top_physical_chains": []}
        with self.assertRaisesRegex(ValueError, "physical chain rank 3"):
            candidate_from_production_chain({"sector": 59}, chain_metrics, physical_chain_rank=3)

    def test_candidate_from_production_chain_rejects_scan_chain_mismatch(self):
        scan_metrics = {
            "sector": 59,
            "post_selection_consistency_filtered_candidates": [
                {"rank": 2, "x": 40.0, "y": 42.0, "vx": -2.68, "vy": -0.04},
            ],
        }
        chain_metrics = {
            "top_physical_chain": {
                "epoch_ranks": {"s59": 2},
                "epoch_positions": {"s59": {"x": 40.0, "y": 43.0}},
            }
        }
        with self.assertRaisesRegex(ValueError, "mismatch"):
            candidate_from_production_chain(scan_metrics, chain_metrics)

    def test_nonlinear_endpoint_rate_correction_uses_nearest_curved_path(self):
        tau = np.array([-2.0, -1.0, 0.0, 1.0, 2.0])
        context = {
            "tau": tau,
            "vxs": np.array([-3.0, -2.0]),
            "vys": np.array([0.0, 0.5]),
            "dx_offsets": np.column_stack([np.zeros_like(tau), tau**3]),
            "dy_offsets": np.column_stack([np.zeros_like(tau), -tau**3]),
        }
        correction = nonlinear_endpoint_rate_correction(context, -1.9, 0.4)
        self.assertAlmostEqual(float(correction[0]), 4.0)
        self.assertAlmostEqual(float(correction[1]), -4.0)
        correction = nonlinear_endpoint_rate_correction(context, -1.9, 0.4, rate_half_step_day=1.0)
        self.assertAlmostEqual(float(correction[0]), 1.0)
        self.assertAlmostEqual(float(correction[1]), -1.0)


if __name__ == "__main__":
    unittest.main()
