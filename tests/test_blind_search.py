import sys
import unittest
from pathlib import Path

EXPERIMENT = Path(__file__).resolve().parents[1] / "experiments" / "tess-tno2-sector19"
sys.path.insert(0, str(EXPERIMENT))

try:
    import numpy as np

    from blind_search import candidate_displacement, circular_distance_from_speed, cluster_candidates, json_ready, mean_motion_velocity, nearest_truth_trial, oriented_velocity_grid, quadratic_slope_offset, reversed_time_frames, scan_curved_velocities, scan_exact_velocities, scan_velocities, segmented_fixed_trial_scores, time_reversed_candidate, velocity_grid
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

    def test_curved_scan_recovers_quadratic_motion(self):
        nt = 11
        tau = np.arange(nt, dtype=float) - 5
        rng = np.random.default_rng(4)
        data = (0.001 * rng.normal(size=(nt, 28, 28))).astype("f4")
        vx, ax = -1.0, 0.04
        for i in range(nt):
            x = 16 + vx * tau[i] + 0.5 * ax * tau[i]**2
            data[i, 14, int(round(x))] += 5
        out = scan_curved_velocities(
            data,
            np.ones(nt),
            tau,
            np.array([vx]),
            np.zeros(1),
            np.array([ax]),
            np.zeros(1),
            3,
        )
        self.assertEqual(int(out[0, 1]), 16)
        self.assertEqual(int(out[0, 2]), 14)
        self.assertGreater(out[0, 3], 3.5)

    def test_exact_scan_recovers_tabulated_nonquadratic_motion(self):
        nt = 11
        tau = np.arange(nt, dtype=float) - 5
        rng = np.random.default_rng(5)
        data = (0.001 * rng.normal(size=(nt, 28, 28))).astype("f4")
        vx = -1.0
        nonlinear = 0.006 * tau**3 / 5.0
        for i in range(nt):
            x = 16 + vx * tau[i] + nonlinear[i]
            data[i, 14, int(round(x))] += 5
        out = scan_exact_velocities(
            data,
            np.ones(nt),
            tau,
            np.array([vx]),
            np.zeros(1),
            nonlinear[:, None],
            np.zeros((nt, 1)),
            3,
        )
        self.assertEqual(int(out[0, 1]), 16)
        self.assertEqual(int(out[0, 2]), 14)
        self.assertGreater(out[0, 3], 3.5)


    def test_oriented_velocity_grid_covers_rotated_parallax_direction(self):
        direction = np.array([0.36, 0.93])
        direction = direction / np.linalg.norm(direction)
        vxs, vys = oriented_velocity_grid(direction, 1.0, 6.0, 30.0, 0.5)
        target = 4.0 * direction
        distance = np.hypot(vxs - target[0], vys - target[1])
        index = int(np.argmin(distance))
        self.assertLess(float(distance[index]), 0.36)
        domain = __import__("blind_search").cone_domain(vxs, vys, direction, min_speed=1.0, max_speed=6.0, max_angle_deg=30.0)
        self.assertTrue(bool(domain[index]))
        self.assertLess(len(vxs), 2600)

    def test_velocity_grid_is_inclusive_without_overshoot(self):
        vxs, vys = velocity_grid(-3.0, 3.0, 0.03, -0.75, 0.75, 0.03)
        self.assertEqual(len(np.unique(vxs)), 201)
        self.assertEqual(len(np.unique(vys)), 51)
        self.assertEqual(max(vxs), 3.0)
        self.assertEqual(max(vys), 0.75)
        vx2, _ = velocity_grid(-3.0, 3.0, 0.07, -0.75, 0.75, 0.03)
        self.assertLessEqual(max(vx2), 3.0)

    def test_reversed_time_preserves_frame_cadence_mapping(self):
        data = np.arange(4 * 2 * 2, dtype=float).reshape(4, 2, 2)
        weights = np.array([1.0, 2.0, 3.0, 4.0])
        tau = np.array([-10.0, -3.0, 2.0, 10.0])
        rdata, rweights, rtau = reversed_time_frames(data, weights, tau)
        np.testing.assert_array_equal(rdata, data[::-1])
        np.testing.assert_array_equal(rweights, weights[::-1])
        np.testing.assert_array_equal(rtau, np.array([-10.0, -2.0, 3.0, 10.0]))

    def test_nearest_truth_rank_is_null_when_excluded_from_domain(self):
        out = np.array([[1.0, 8.0, 8.0, 0.1], [2.0, 8.0, 8.0, 0.2]])
        row = nearest_truth_trial(
            out,
            np.array([-0.5, -2.0]),
            np.zeros(2),
            np.array([False, True]),
            {"vx": -0.5, "vy": 0.0, "x": 8.0, "y": 8.0},
        )
        self.assertFalse(row["in_domain"])
        self.assertIsNone(row["rank_in_domain"])

    def test_circular_distance_speed_relation_matches_tno_range(self):
        scale = 21.0 / 3600.0
        self.assertAlmostEqual(circular_distance_from_speed(1.0, scale), 156.46, places=1)
        self.assertAlmostEqual(circular_distance_from_speed(6.0, scale), 23.33, places=1)

    def test_quadratic_mean_motion_uses_sector_time_distribution(self):
        tau = np.array([-2.0, 0.0, 3.0])
        weights = np.ones(3)
        offset = quadratic_slope_offset(tau, weights)
        candidate = {"vx": -2.0, "vy": 0.1, "ax": -0.01, "ay": -0.02}
        mean_vx, mean_vy = mean_motion_velocity(candidate, offset)
        slope = (tau - tau.mean()) ** 2
        expected_vx = -2.0 - 0.01 * np.sum((tau - tau.mean()) * (tau**2)) / (2 * np.sum(slope))
        expected_vy = 0.1 - 0.02 * np.sum((tau - tau.mean()) * (tau**2)) / (2 * np.sum(slope))
        self.assertAlmostEqual(mean_vx, expected_vx)
        self.assertAlmostEqual(mean_vy, expected_vy)

    def test_time_reversed_candidate_reverses_curved_displacement(self):
        tau = np.array([-2.0, 0.5, 3.0])
        candidate = {"vx": -2.0, "vy": 0.2, "ax": -0.01, "ay": -0.02}
        forward = candidate_displacement(tau, candidate)
        reversed_tau = -tau[::-1]
        reversed_back = candidate_displacement(reversed_tau, time_reversed_candidate(candidate))
        np.testing.assert_allclose(reversed_back, -forward[:, ::-1], atol=1e-12)

    def test_json_ready_converts_nonfinite_floats_to_null(self):
        self.assertEqual(json_ready({"a": float("nan"), "b": [float("inf"), 1.0]}), {"a": None, "b": [None, 1.0]})

    def test_segmented_scores_detect_consistent_moving_source(self):
        nt = 12
        tau = np.arange(nt, dtype=float) - 5.5
        rng = np.random.default_rng(2)
        data = (0.002 * rng.normal(size=(nt, 30, 30))).astype("f4")
        for i in range(nt):
            data[i, 15, int(round(15 + tau[i]))] += 4.0
        result = segmented_fixed_trial_scores(
            data,
            np.ones(nt),
            tau,
            {"x": 15, "y": 15, "vx": 1.0, "vy": 0.0},
            count=6,
        )
        self.assertEqual(result["count"], 6)
        self.assertLess(result["flux_chi2_per_dof"], 2.5)
        self.assertGreater(result["without_strongest_fraction_of_full"], 0.6)
        self.assertTrue(all(row["flux"] > 0 for row in result["rows"]))

    def test_segmented_scores_ignore_unmeasurable_strongest_segment(self):
        nt = 12
        tau = np.arange(nt, dtype=float) - 5.5
        rng = np.random.default_rng(3)
        data = (0.002 * rng.normal(size=(nt, 24, 24))).astype("f4")
        # Only some middle frames have in-frame target coverage.  Outside-coverage
        # segments move beyond the cutout and must not win the strongest test.
        for i in range(nt):
            x = int(round(12 + 3.0 * tau[i]))
            if 0 <= x < data.shape[2]:
                data[i, 12, x] += 4.0
        result = segmented_fixed_trial_scores(
            data,
            np.ones(nt),
            tau,
            {"x": 12, "y": 12, "vx": 3.0, "vy": 0.0},
            count=6,
        )
        strongest_row = result["rows"][result["strongest_segment"]]
        self.assertTrue(np.isfinite(strongest_row["flux"]))
        self.assertGreater(strongest_row["flux"], 0.0)
        self.assertLess(result["measured_count"], result["count"])

    def test_scan_normalizes_weighted_mean(self):
        nt = 9
        data = np.ones((nt, 20, 20), dtype="f4")
        tau = np.arange(nt, dtype=float) - 4
        out = scan_velocities(data, np.ones(nt), tau, np.array([0.0]), np.zeros(1), 3)
        self.assertAlmostEqual(out[0, 3], 1.0, places=5)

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

    def test_cluster_candidates_ignores_scan_placeholders_without_finite_scores(self):
        rows = [
            {"z": 6.0, "x": 20, "y": 20, "vx": -2.0, "vy": 0.0},
            {"z": None, "x": None, "y": None, "vx": -1.0, "vy": 0.0},
            {"z": float("nan"), "x": 30, "y": 20, "vx": -0.5, "vy": 0.0},
        ]
        clustered = cluster_candidates(rows)
        self.assertEqual(len(clustered), 1)
        self.assertEqual(clustered[0]["x"], 20)


if __name__ == "__main__":
    unittest.main()
