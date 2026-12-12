import sys
import unittest
from pathlib import Path

EXPERIMENT = Path(__file__).resolve().parents[1] / "experiments" / "tess-tno2-sector19"
sys.path.insert(0, str(EXPERIMENT))

try:
    import numpy as np

    from matched_filter_scan import (
        calibrate_path_measurement,
        fixed_position_exact_matched_values,
        fixed_positions_exact_matched_values_gpu,
        gaussian_kernel1d,
        matched_random_path_calibration,
        paper_consistency_verdict,
        prepare_matched_filter_frames,
        scan_exact_matched_cube_gpu,
        scan_exact_matched_velocities,
        scan_exact_matched_velocities_gpu,
        separable_convolve2d,
    )
except ImportError as exc:
    np = None
    IMPORT_ERROR = exc
else:
    IMPORT_ERROR = None


@unittest.skipIf(np is None, f"experiment dependencies unavailable: {IMPORT_ERROR}")
class MatchedFilterScan(unittest.TestCase):

    def test_paper_consistency_verdict_uses_flux_and_strongest_segment_cuts(self):
        calibration = {
            "fixed_trial": {
                "calibrated_matched_filter_snr": 7.2,
                "segments": {
                    "measured_count": 6,
                    "flux_chi2_per_dof": 2.49,
                    "without_strongest_fraction_of_full": 0.61,
                },
            }
        }
        self.assertTrue(paper_consistency_verdict(calibration)["passed"])
        calibration["fixed_trial"]["segments"]["flux_chi2_per_dof"] = 2.5
        self.assertFalse(paper_consistency_verdict(calibration)["passed"])
        calibration["fixed_trial"]["segments"]["flux_chi2_per_dof"] = 1.0
        calibration["fixed_trial"]["segments"]["without_strongest_fraction_of_full"] = 0.59
        self.assertFalse(paper_consistency_verdict(calibration)["passed"])

    def test_separable_convolution_matches_finite_gaussian_source(self):
        image = np.zeros((15, 15))
        image[7, 7] = 3.0
        kernel = gaussian_kernel1d(0.8)
        out = separable_convolve2d(image, kernel)
        self.assertAlmostEqual(out[7, 7], 3.0, places=12)
        self.assertGreater(out[7, 8], out[7, 10])
        self.assertAlmostEqual(out[7, 8], out[8, 7], places=12)

    def test_scan_recovers_injected_linear_motion(self):
        nt = 25
        size = 31
        tau = np.linspace(-4.0, 4.0, nt)
        rng = np.random.default_rng(3)
        residuals = 0.03 * rng.normal(size=(nt, size, size))
        yy, xx = np.indices((size, size))
        vx = 0.35
        sigma = 0.8
        for i, dt in enumerate(tau):
            x0 = 15.0 + vx * dt
            y0 = 15.0
            psf = np.exp(-((xx - x0)**2 + (yy - y0)**2) / (2 * sigma**2))
            psf /= psf.sum()
            residuals[i] += 2.0 * psf
        numerator, inverse_variance, weights, _, _ = prepare_matched_filter_frames(residuals, tau)
        velocities = np.array([-0.2, 0.35, 0.7])
        out = scan_exact_matched_velocities(
            numerator, inverse_variance, weights, tau,
            velocities, np.zeros_like(velocities),
            np.zeros((nt, len(velocities))), np.zeros((nt, len(velocities))), 4,
        )
        self.assertEqual(int(np.argmax(out[:, 0])), 1)
        self.assertLess(np.hypot(out[1, 1] - 15.0, out[1, 2] - 15.0), 1.1)
        self.assertGreater(out[1, 0], out[0, 0] + 1.0)

    def test_noise_calibration_scales_sigma_score_and_inverse_variance(self):
        row = {"flux": 2.0, "sigma": 0.1, "score": 20.0, "inverse_variance": 100.0, "frames": 4}
        out = calibrate_path_measurement(row, 2.0)
        self.assertAlmostEqual(out["sigma"], 0.2)
        self.assertAlmostEqual(out["score"], 10.0)
        self.assertAlmostEqual(out["inverse_variance"], 25.0)

    def test_zero_inverse_variance_frames_do_not_count_as_coverage(self):
        nt, ny, nx = 4, 15, 15
        numerator = np.ones((nt, ny, nx))
        inverse_variance = np.ones((nt, ny, nx))
        inverse_variance[0] = 0.0
        weights = np.ones(nt)
        tau = np.arange(nt, dtype=float)
        vxs = np.array([0.0])
        vys = np.array([0.0])
        dx = np.zeros((nt, 1))
        dy = np.zeros((nt, 1))
        cpu = fixed_position_exact_matched_values(numerator, inverse_variance, weights, tau, 7.0, 7.0, vxs, vys, dx, dy)
        self.assertAlmostEqual(cpu[0, 2], 0.75)
        try:
            import cupy  # noqa: F401
        except Exception:
            return
        gpu = fixed_positions_exact_matched_values_gpu(
            numerator, inverse_variance, weights, tau, np.array([[7.0, 7.0]]), vxs, vys, dx, dy
        )
        self.assertAlmostEqual(float(gpu[0, 0, 2]), 0.75)

    def test_random_path_calibration_retains_fixed_trial_with_sparse_velocity_coverage(self):
        nt, ny, nx = 10, 15, 15
        numerator = np.ones((nt, ny, nx))
        inverse_variance = np.ones((nt, ny, nx))
        weights = np.ones(nt)
        tau = np.linspace(-4.5, 4.5, nt)
        vxs = np.array([0.0, 100.0, -100.0])
        vys = np.zeros(3)
        dx = np.zeros((nt, 3))
        dy = np.zeros((nt, 3))
        candidate = {"x": 7.0, "y": 7.0, "vx": 0.0, "vy": 0.0}
        calibration = matched_random_path_calibration(
            candidate, numerator, inverse_variance, weights, tau, vxs, vys, dx, dy,
        )
        self.assertIsNone(calibration["random_path_score"])
        self.assertIsNotNone(calibration.get("fixed_trial"))
        self.assertTrue(np.isfinite(calibration["fixed_trial"]["raw_matched_filter_snr"]))

    def test_gpu_matches_cpu_when_available(self):
        try:
            import cupy  # noqa: F401
        except Exception as exc:
            self.skipTest(f"cupy unavailable: {exc}")
        nt, ny, nx = 5, 15, 15
        rng = np.random.default_rng(2)
        numerator = rng.normal(size=(nt, ny, nx))
        inverse_variance = np.ones((nt, ny, nx)) * 7.0
        weights = np.ones(nt)
        tau = np.linspace(-2.0, 2.0, nt)
        vxs = np.array([0.1, -0.2, 0.5])
        vys = np.array([0.0, 0.1, -0.3])
        dx = np.column_stack([
            0.03 * tau**2,
            -0.02 * tau**2 + 0.1 * tau,
            0.015 * tau**3,
        ])
        dy = np.column_stack([
            -0.025 * tau**2,
            0.04 * tau,
            -0.01 * tau**3 + 0.05 * tau,
        ])
        cpu = scan_exact_matched_velocities(
            numerator, inverse_variance, weights, tau, vxs, vys, dx, dy, 2
        )
        gpu = scan_exact_matched_velocities_gpu(
            numerator, inverse_variance, weights, tau, vxs, vys, dx, dy, 2, chunk_size=2
        )
        self.assertLess(np.nanmax(np.abs(cpu - gpu)), 2e-5)
        positions = np.array([[7.0, 7.0], [8.0, 9.0]])
        fixed_cpu = np.array([
            fixed_position_exact_matched_values(numerator, inverse_variance, weights, tau, x, y, vxs, vys, dx, dy)
            for x, y in positions
        ])
        fixed_gpu = fixed_positions_exact_matched_values_gpu(
            numerator, inverse_variance, weights, tau, positions, vxs, vys, dx, dy
        )
        self.assertLess(np.nanmax(np.abs(fixed_cpu - fixed_gpu)), 2e-5)

        margin = 2
        cube_gpu = scan_exact_matched_cube_gpu(
            numerator, inverse_variance, weights, tau, vxs, vys, dx, dy, margin, chunk_size=2
        ).get()
        interior_positions = np.array([
            [float(x), float(y)]
            for y in range(margin, ny - margin)
            for x in range(margin, nx - margin)
        ])
        cube_cpu = np.empty((len(vxs), len(interior_positions)))
        # Use the CPU scalar implementation as the independent reference here.
        for pos_index, (x, y) in enumerate(interior_positions):
            cube_cpu[:, pos_index] = fixed_position_exact_matched_values(
                numerator, inverse_variance, weights, tau, x, y, vxs, vys, dx, dy
            )[:, 0]
        self.assertEqual(cube_gpu.shape, cube_cpu.shape)
        self.assertLess(np.nanmax(np.abs(cube_cpu - cube_gpu)), 2e-5)


if __name__ == "__main__":
    unittest.main()
