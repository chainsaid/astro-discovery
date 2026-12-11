import sys
import unittest
from pathlib import Path

EXPERIMENT = Path(__file__).resolve().parents[1] / "experiments" / "tess-tno2-sector19"
sys.path.insert(0, str(EXPERIMENT))

try:
    import numpy as np

    import chain_false_alarm
    import ztf_orbit_refine
    import ztf_posterior_scan
    import ztf_validate
except ImportError as exc:
    np = None
    IMPORT_ERROR = exc
else:
    IMPORT_ERROR = None


@unittest.skipIf(np is None, f"experiment dependencies unavailable: {IMPORT_ERROR}")
class ArchivalValidationHelpers(unittest.TestCase):
    def test_ztf_science_and_difference_product_urls(self):
        row = {
            "obsdate": "2019-11-17 08:43:10.611+00",
            "filefracday": "20191117363287",
            "field": 703,
            "filtercode": "zr",
            "ccdid": 7,
            "qid": 4,
        }
        science = ztf_validate.ztf_product_url(row, 79.65, 38.91, 100, product="sciimg.fits")
        difference = ztf_validate.ztf_product_url(
            row, 79.65, 38.91, 100, product="scimrefdiffimg.fits.fz"
        )
        self.assertIn("/sci/2019/1117/363287/", science)
        self.assertTrue(science.split("?")[0].endswith("_sciimg.fits"))
        self.assertTrue(difference.split("?")[0].endswith("_scimrefdiffimg.fits.fz"))
        self.assertIn("size=100arcsec", difference)

    def test_integer_shift_image_moves_point_without_wrapping(self):
        image = np.full((7, 7), np.nan)
        image[3, 3] = 5.0
        moved = ztf_posterior_scan.integer_shift_image(image, 2, -1)
        self.assertEqual(moved[2, 5], 5.0)
        self.assertEqual(np.count_nonzero(np.isfinite(moved)), 1)
        moved_back = ztf_posterior_scan.integer_shift_image(moved, -2, 1)
        self.assertEqual(moved_back[3, 3], 5.0)

    def test_repeated_residual_mask_requires_multiple_significant_exposures(self):
        cube = np.zeros((4, 5, 5))
        noise = np.ones(4)
        cube[0, 2, 2] = 3.5
        cube[2, 2, 2] = -3.5
        cube[1, 1, 1] = 4.5
        mask = ztf_posterior_scan.repeated_residual_mask(cube, noise, sigma=3.0, min_count=2)
        self.assertTrue(mask[2, 2])
        self.assertFalse(mask[1, 1])
        self.assertEqual(np.count_nonzero(mask), 1)

    def test_local_noise_maps_track_spatially_varying_noise(self):
        rng = np.random.default_rng(8)
        image = rng.normal(0.0, 1.0, (31, 31))
        image[:, 20:] = rng.normal(0.0, 3.0, (31, 11))
        cube = image[None, :, :]
        local = ztf_posterior_scan.local_noise_maps(cube, np.array([1.0]), size=9)[0]
        self.assertLess(float(np.nanmedian(local[:, 5:15])), 1.8)
        self.assertGreater(float(np.nanmedian(local[:, 24:])), 1.8)

    def test_sky_aligned_static_mask_does_not_mask_on_prediction_mover(self):
        ref_ra, ref_dec = 80.0, 39.0

        def prediction_for_offset(dx, dy=0.0):
            world = ztf_posterior_scan.ZTF_CD_DEG_PIXEL @ np.array([dx, dy])
            return {"ra_pred": ref_ra + float(world[0]), "dec_pred": ref_dec + float(world[1])}

        rows = [prediction_for_offset(dx) for dx in (-4.0, 0.0, 4.0)]
        cube = np.zeros((3, 21, 21))
        # A source following the moving prediction remains centered.
        cube[:, 10, 10] = 4.0
        # A static-sky residual moves opposite the prediction in these
        # prediction-centered coordinates.
        for image, x in zip(cube, (14, 10, 6)):
            image[10, x] += 5.0
        noise = np.ones(3)
        mask = ztf_posterior_scan.sky_aligned_static_mask(
            cube, noise, rows, repeated_sigma=3.0, min_count=2
        )
        self.assertTrue(mask[0, 10, 14])
        self.assertTrue(mask[1, 10, 10])
        self.assertTrue(mask[2, 10, 6])
        self.assertFalse(mask[0, 9, 10])
        self.assertFalse(mask[2, 9, 10])
        # Center is masked in the middle exposure only because it coincides
        # with the static artifact there, not merely because the mover repeats.
        self.assertFalse(mask[0, 10, 10] and mask[2, 10, 10])

    def test_sky_aligned_mask_uses_pairwise_overlap_without_common_reference(self):
        ref_ra, ref_dec = 80.0, 39.0

        def prediction_for_offset(dx, dy=0.0):
            world = ztf_posterior_scan.ZTF_CD_DEG_PIXEL @ np.array([dx, dy])
            return {"ra_pred": ref_ra + float(world[0]), "dec_pred": ref_dec + float(world[1])}

        rows = [prediction_for_offset(dx) for dx in (0.0, 100.0, 104.0)]
        cube = np.zeros((3, 21, 21))
        # The first exposure has no overlap with the others in any single
        # reference-aligned frame, but the latter two overlap each other.
        cube[1, 10, 10] = 5.0
        cube[2, 10, 6] = 5.0
        noise = np.ones(3)
        mask = ztf_posterior_scan.sky_aligned_static_mask(
            cube, noise, rows, repeated_sigma=3.0, min_count=2
        )
        self.assertFalse(np.any(mask[0]))
        self.assertTrue(mask[1, 10, 10])
        self.assertTrue(mask[2, 10, 6])

    def test_sky_aligned_mask_removes_weak_copies_of_detected_static_artifacts(self):
        ref_ra, ref_dec = 80.0, 39.0

        def prediction_for_offset(dx, dy=0.0):
            world = ztf_posterior_scan.ZTF_CD_DEG_PIXEL @ np.array([dx, dy])
            return {"ra_pred": ref_ra + float(world[0]), "dec_pred": ref_dec + float(world[1])}

        rows = [prediction_for_offset(dx) for dx in (0.0, 0.4, 4.0, 8.0)]
        cube = np.zeros((4, 21, 21))
        # Strong in two distant exposures but below threshold in the later
        # distant copy and in a nearby exposure skipped during detection.
        cube[0, 10, 14] = 5.0
        cube[1, 10, 14] = 2.0
        cube[2, 10, 10] = 5.0
        cube[3, 10, 6] = 2.0
        noise = np.ones(4)
        mask = ztf_posterior_scan.sky_aligned_static_mask(
            cube, noise, rows, repeated_sigma=3.0, min_count=2
        )
        self.assertTrue(mask[0, 10, 14])
        self.assertTrue(mask[1, 10, 14])
        self.assertTrue(mask[2, 10, 10])
        self.assertTrue(mask[3, 10, 6])

    def test_sky_aligned_mask_preserves_first_copy_when_rounding_is_nonadditive(self):
        ref_ra, ref_dec = 80.0, 39.0

        def prediction_for_offset(dx, dy=0.0):
            world = ztf_posterior_scan.ZTF_CD_DEG_PIXEL @ np.array([dx, dy])
            return {"ra_pred": ref_ra + float(world[0]), "dec_pred": ref_dec + float(world[1])}

        rows = [prediction_for_offset(dx) for dx in (0.6, 4.4)]
        cube = np.zeros((2, 21, 21))
        cube[0, 10, 14] = 5.0
        cube[1, 10, 10] = 5.0
        noise = np.ones(2)
        mask = ztf_posterior_scan.sky_aligned_static_mask(
            cube, noise, rows, repeated_sigma=3.0, min_count=2
        )
        self.assertTrue(mask[0, 10, 14])
        self.assertTrue(mask[1, 10, 10])

    def test_ztf_sky_offset_sign_matches_detector_orientation(self):
        # x positive is west, y positive is south for the benchmark ZTF cutouts.
        dx, dy, east, north = ztf_posterior_scan.sky_offset_to_pixels(80.001, 39.0, 80.0, 39.0)
        self.assertGreater(east, 0.0)
        self.assertLess(dx, 0.0)
        self.assertLess(abs(dy), 0.1)
        dx, dy, east, north = ztf_posterior_scan.sky_offset_to_pixels(80.0, 39.001, 80.0, 39.0)
        self.assertGreater(north, 0.0)
        self.assertLess(dy, 0.0)

    def test_crop_or_pad_center_preserves_center_pixel(self):
        image = np.arange(100).reshape(10, 10)
        cropped = ztf_validate.crop_or_pad_center(image, (6, 6))
        self.assertEqual(cropped.shape, (6, 6))
        self.assertEqual(cropped[2, 2], image[4, 4])
        padded = ztf_validate.crop_or_pad_center(image, (14, 14))
        self.assertTrue(np.isnan(padded[0, 0]))
        self.assertEqual(padded[6, 6], image[4, 4])

    def test_ztf_rate_scan_recovers_injected_motion(self):
        rng = np.random.default_rng(4)
        shape = (70, 70)
        jd = np.array([0.0, 1.0, 2.0, 3.0, 4.0])
        true_vx, true_vy = 0.4, -0.3
        reference = np.median(jd)
        yy, xx = np.indices(shape)
        cube = []
        for epoch in jd:
            image = rng.normal(0.0, 0.05, shape)
            x = 35.0 + true_vx * (epoch - reference)
            y = 35.0 + true_vy * (epoch - reference)
            image += 3.0 * np.exp(-((xx - x) ** 2 + (yy - y) ** 2) / (2 * 0.9**2))
            cube.append(image)
        cube = np.array(cube)
        inverse_variance = np.ones(len(cube))
        best, _ = ztf_orbit_refine.scan_rate_correction(
            cube, inverse_variance, jd, scan_range=0.6, coarse_step=0.2
        )
        self.assertAlmostEqual(best["vx"], true_vx, delta=0.11)
        self.assertAlmostEqual(best["vy"], true_vy, delta=0.11)
        self.assertLess(abs(best["x"]), 2.0)
        self.assertLess(abs(best["y"]), 2.0)

    def test_chain_control_requires_saved_candidates(self):
        with self.assertRaises(ValueError):
            chain_false_alarm.prepare_epoch(
                "x",
                Path("missing.fits"),
                write_temp_json({"reference_epoch_btjd": 0.0}),
                write_temp_json({}),
            )


def write_temp_json(payload):
    import json
    import tempfile

    handle, name = tempfile.mkstemp(suffix=".json")
    Path(name).write_text(json.dumps(payload), encoding="utf-8")
    return Path(name)


if __name__ == "__main__":
    unittest.main()


class ZtfInjectionHelpers(unittest.TestCase):
    def test_inject_gaussian_track_conserves_flux_and_offsets(self):
        from ztf_injection_recovery import inject_gaussian_track

        cube = np.zeros((2, 21, 21))
        injected = inject_gaussian_track(cube, [1.25, -2.5], [0.5, 2.0], 40.0, sigma=1.0)
        self.assertAlmostEqual(float(np.sum(injected[0] - cube[0])), 40.0, places=5)
        self.assertAlmostEqual(float(np.sum(injected[1] - cube[1])), 40.0, places=5)
        yy, xx = np.indices(cube.shape[1:])
        centroid_x = float(np.sum(xx * injected[0]) / np.sum(injected[0]))
        centroid_y = float(np.sum(yy * injected[0]) / np.sum(injected[0]))
        self.assertAlmostEqual(centroid_x, 10.0 + 1.25, places=5)
        self.assertAlmostEqual(centroid_y, 10.0 + 0.5, places=5)
