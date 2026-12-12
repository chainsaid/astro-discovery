import sys
import unittest
from pathlib import Path

EXPERIMENT = Path(__file__).resolve().parents[1] / "experiments" / "tess-tno2-sector19"
sys.path.insert(0, str(EXPERIMENT))

try:
    import numpy as np

    import ps1_validate
    import ps1_false_match
except ImportError as exc:
    np = None
    IMPORT_ERROR = exc
else:
    IMPORT_ERROR = None


@unittest.skipIf(np is None, f"experiment dependencies unavailable: {IMPORT_ERROR}")
class PS1ValidationHelpers(unittest.TestCase):
    class Predictor:
        def position(self, jd):
            return 10.0, 20.0, 55.0

        def displacement_arcsec(self, jd0, jd1):
            # 50 arcsec/day eastward, no northward motion.
            return 50.0 * (jd1 - jd0), 0.0

    def detection(self, detect_id, obj_id, mjd, ra, dec, mag=21.2, filter_id=3):
        return {
            "objID": obj_id,
            "detectID": detect_id,
            "filter": filter_id,
            "mjd": mjd,
            "jd": mjd + 2400000.5,
            "ra": ra,
            "dec": dec,
            "ra_err": 0.05,
            "dec_err": 0.05,
            "flux": 1e-5,
            "flux_err": 1e-6,
            "qf": 0.99,
            "chi_sq": 1.0,
            "mag": mag,
            "night": int(mjd),
        }

    def moving_rows(self):
        rows = []
        # Rate is 50 arcsec/day east.  Convert RA to sky-angle using cos(dec).
        cos_dec = np.cos(np.radians(20.0))
        for index, mjd in enumerate([60000.400, 60000.412, 60000.424]):
            east_arcsec = 50.0 * (mjd - 60000.400)
            rows.append(self.detection(
                f"m{index}",
                "moving",
                mjd,
                10.0 + east_arcsec / 3600.0 / cos_dec,
                20.0,
            ))
        return rows

    def test_scan_moving_pairs_prefers_nonrecurring_orbit_consistent_pair(self):
        rows = self.moving_rows()
        # A recurring stationary source can make a chance close pair on one night,
        # but is penalized because the same object appears on another night.
        rows.append(self.detection("s1", "static", 60000.400, 10.0001, 20.0001))
        rows.append(self.detection("s2", "static", 60000.412, 10.00011, 20.0001))
        rows.append(self.detection("s3", "static", 60001.400, 10.0001, 20.0001))
        candidates = ps1_validate.scan_moving_pairs(rows, self.Predictor())
        best = ps1_validate.choose_anchor(candidates)
        self.assertIsNotNone(best)
        self.assertFalse(best["static"])
        self.assertEqual(best["detections"][0]["objID"], "moving")
        self.assertGreater(best["direction_dot"], 0.99)
        self.assertAlmostEqual(best["rate_ratio"], 1.0, places=5)

    def test_grow_track_recovers_additional_linear_detection(self):
        rows = self.moving_rows()
        candidates = ps1_validate.scan_moving_pairs(rows, self.Predictor())
        seed = ps1_validate.choose_anchor(candidates)
        track = ps1_validate.grow_track(seed, rows)
        self.assertEqual(len(track["points"]), 3)
        self.assertLess(track["rms_arcsec"], 0.01)
        self.assertAlmostEqual(track["ddec_deg_day"], 0.0, places=8)
        metrics = ps1_validate.track_direction_metrics(track, self.Predictor())
        self.assertGreater(metrics["direction_dot"], 0.99)
        self.assertAlmostEqual(metrics["rate_ratio"], 1.0, places=5)


    def test_cross_filter_track_is_grouped_within_one_night(self):
        rows = self.moving_rows()
        rows[1]["filter"] = 2
        rows[2]["filter"] = 1
        candidates = ps1_validate.scan_moving_pairs(rows, self.Predictor())
        seed = ps1_validate.choose_followup_seed(candidates)
        track = ps1_validate.grow_track(seed, rows)
        self.assertEqual(len(track["points"]), 3)
        self.assertEqual(sorted(row["filter"] for row in track["points"]), [1, 2, 3])

    def test_validate_night_prefers_well_sampled_track_over_isolated_pair(self):
        rows = []
        cos_dec = np.cos(np.radians(20.0))
        # An exactly rate-matched isolated pair sorts first, but cannot grow.
        for index, mjd in enumerate([60000.400, 60000.410]):
            east_arcsec = 50.0 * (mjd - 60000.400)
            rows.append(self.detection(
                f"d{index}", f"distractor{index}", mjd,
                10.0002 + east_arcsec / 3600.0 / cos_dec, 20.0002,
            ))
        # A slightly less perfect pair seed belongs to a three-point hour-scale track.
        for index, mjd in enumerate([60000.400, 60000.424, 60000.448]):
            east_arcsec = 51.0 * (mjd - 60000.400)
            rows.append(self.detection(
                f"m{index}", "moving", mjd,
                10.0 + east_arcsec / 3600.0 / cos_dec, 20.0,
            ))
        result = ps1_validate.validate_night(rows, self.Predictor(), night=60000)
        self.assertTrue(result["accepted"])
        self.assertTrue(result["well_sampled_track"])
        self.assertEqual(len(result["track"]["detections"]), 3)


    def test_fit_linear_track_handles_ra_wrap(self):
        cos_dec = np.cos(np.radians(20.0))
        rows = []
        unwrapped_rates = [359.9998, 360.0000, 360.0002]
        for index, (mjd, ra_unwrapped) in enumerate(zip([60000.400, 60000.412, 60000.424], unwrapped_rates)):
            rows.append(self.detection(f"w{index}", "wrap-moving", mjd, ra_unwrapped % 360.0, 20.0))
        track = ps1_validate.fit_linear_track(rows)
        self.assertAlmostEqual(track["dra_deg_day"], 0.0002 / 0.012, places=8)
        self.assertLess(track["rms_arcsec"], 1e-6)
        self.assertTrue(359.9999 < track["ra"] or track["ra"] < 0.0001)
        self.assertAlmostEqual(ps1_validate.mean_ra_pair(359.9999, 0.0001) % 360.0, 0.0, places=4)

    def test_grow_track_matches_detections_across_ra_wrap(self):
        rows = []
        for index, (mjd, ra_unwrapped) in enumerate(zip([60000.400, 60000.412, 60000.424], [359.9998, 360.0000, 360.0002])):
            rows.append(self.detection(f"w{index}", "wrap-moving", mjd, ra_unwrapped % 360.0, 20.0))
        seed = {"night": rows[0]["night"], "detections": rows[:2]}
        track = ps1_validate.grow_track(seed, rows)
        self.assertEqual(len(track["points"]), 3)
        self.assertLess(track["rms_arcsec"], 1e-6)

    def test_track_observation_rate_sigma_uses_positions_and_baseline(self):
        rows = self.moving_rows()
        candidates = ps1_validate.scan_moving_pairs(rows, self.Predictor())
        track = ps1_validate.grow_track(ps1_validate.choose_anchor(candidates), rows)
        serialized = {
            **track,
            "detections": rows,
        }
        observation = ps1_validate.track_observation(serialized, rate_sigma=0.001)
        expected = np.sqrt(2.0) * track["position_sigma_arcsec"] / 3600.0 / (rows[-1]["mjd"] - rows[0]["mjd"])
        self.assertAlmostEqual(observation.rate_sigma_deg_day, expected, places=8)
        self.assertGreater(observation.rate_sigma_deg_day, 0.001)

    def test_offset_predictor_shifts_position_but_not_motion(self):
        predictor = ps1_false_match.OffsetPredictor(self.Predictor(), east_arcsec=180.0, north_arcsec=-60.0)
        ra, dec, distance = predictor.position(60000.4)
        cos_dec = np.cos(np.radians(20.0))
        self.assertAlmostEqual((ra - 10.0) * cos_dec * 3600.0, 180.0, places=7)
        self.assertAlmostEqual((dec - 20.0) * 3600.0, -60.0, places=7)
        self.assertEqual(distance, 55.0)
        self.assertEqual(predictor.displacement_arcsec(1.0, 2.0), self.Predictor().displacement_arcsec(1.0, 2.0))


if __name__ == "__main__":
    unittest.main()
