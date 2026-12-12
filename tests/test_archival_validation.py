import json
import sys
import tempfile
import unittest
import urllib.parse
from pathlib import Path
from unittest import mock

EXPERIMENT = Path(__file__).resolve().parents[1] / "experiments" / "tess-tno2-sector19"
sys.path.insert(0, str(EXPERIMENT))

try:
    import numpy as np

    import artifact_manifest
    import chain_false_alarm
    import false_alarm_ensemble
    import production_chain_validation
    import run_lineage_downstream
    import lineage_audit
    import igaps_archive_probe
    import igaps_catalog_validation
    import igaps_orbit_consistency
    import igaps_population_control
    import ztf_extended_archive
    import ztf_orbit_refine
    import ztf_posterior_scan
    import ztf_subset_validation
    import ztf_ablation_validation
    import ztf_injection_recovery
    import ztf_cross_filter_check
    import ztf_official_track_audit
    import ztf_posterior_track_coverage
    import ztf_empirical_track_crossfilter
    import ztf_validate
    import jpl_smallbody_identification
    import mpec_crosscheck
    import ps1_extended_validation
    import ps1_extended_orbit_refit
    import ps1_orbit_sensitivity
    import ps1_extended_control_summary
    import joint_state_posterior
    import independent_posterior_convergence
    import orbit_fit
    import orbit_state_posterior
    import posterior_initial_covariance
    import ps1_detection_orbit_crosscheck
    import paper_level_summary
    import mpec_orbit_diagnostic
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

    def test_chain_summary_row_handles_empty_consistency_filtered_candidates(self):
        with mock.patch.object(chain_false_alarm, "link_trial_indices", return_value=[]):
            row = chain_false_alarm.chain_summary_row([], [], [0, 0], 80.0, 39.0, 0.003, 0.0002)
        self.assertIsNone(row["chi2"])
        self.assertFalse(row["physical_distance"])
        self.assertEqual(row["chain_count"], 0)
        self.assertEqual(chain_false_alarm.chi2_summary([row]), {"median": None, "min": None, "max": None})

    def test_production_chain_limitation_matches_production_candidate_selection(self):
        limitation = chain_false_alarm.control_family_limitation([
            {
                "control_generation": "random_block_time_permutation",
                "candidate_selection": "production raw-scan clustered candidates passing Han-style calibrated-S/N and segment-consistency cuts",
            }
        ])
        self.assertIn("same production raw-scan clustering", limitation)
        self.assertNotIn("Raw-cluster controls", limitation)


    def test_artifact_manifest_hashes_inputs_and_outputs(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            artifact = root / "artifact.json"
            artifact.write_text("{\"value\":1}\n", encoding="utf-8")
            out = root / "manifest.json"
            manifest = artifact_manifest.write_manifest(out, {"stage": "example"}, [Path("artifact.json")], root=root)
            self.assertEqual(manifest["schema"], "tno2-run-manifest-v1")
            self.assertEqual(manifest["artifacts"][0]["path"], "artifact.json")
            self.assertEqual(len(manifest["artifacts"][0]["sha256"]), 64)

    def test_lineage_audit_requires_truth_free_production_chain(self):
        chain = {"epoch_positions": {"s19": {"x": 1.0, "y": 2.0}}}
        self.assertEqual(lineage_audit.position_delta({"x": 1.0, "y": 2.0}, chain["epoch_positions"]["s19"]), 0.0)
        self.assertAlmostEqual(lineage_audit.position_delta({"x": 2.0, "y": 2.0}, chain["epoch_positions"]["s19"]), 1.0)


    def test_production_chain_benchmark_annotation_uses_sidecar_scores(self):
        linked = [{"epoch_positions": {"s19": {"x": 10.0, "y": 10.0}}}]
        out = production_chain_validation.annotate_benchmark(linked, {
            "s19": {"benchmark_quadratic_truth": {"x": 11.0, "y": 10.0}}
        })
        self.assertEqual(out[0]["post_selection_position_errors_px"]["s19"], 1.0)

    def test_production_chain_candidates_require_paper_consistency_pass(self):
        rows = production_chain_validation.production_consistency_candidates({
            "post_selection_candidate_matched_calibrations": [
                {
                    "rank": 1, "x": 4, "y": 5, "vx": -2.0, "vy": 0.1,
                    "paper_consistency": {"passed": True},
                    "fixed_trial": {"calibrated_matched_filter_snr": 8.1},
                },
                {
                    "rank": 2, "x": 6, "y": 7, "vx": -2.1, "vy": 0.2,
                    "paper_consistency": {"passed": False},
                    "fixed_trial": {"calibrated_matched_filter_snr": 8.2},
                },
            ]
        })
        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0]["rank"], 1)
        self.assertAlmostEqual(rows[0]["z"], 8.1)

    def test_permutation_control_reorders_time_without_changing_weights(self):
        numerator = np.arange(4 * 2 * 3, dtype=float).reshape(4, 2, 3)
        inverse_variance = numerator + 100.0
        weights = np.arange(4 * 2, dtype=float).reshape(4, 2)[:, :, None] + np.zeros((4, 2, 3))
        order = [2, 0, 3, 1]
        out_num, out_ivar, out_weights = false_alarm_ensemble.permutation_control(
            numerator, inverse_variance, weights, order, flip_x=False
        )
        np.testing.assert_array_equal(out_num, numerator[order])
        np.testing.assert_array_equal(out_ivar, inverse_variance[order])
        np.testing.assert_array_equal(out_weights, weights[order])

    def test_block_permutation_order_keeps_contiguous_blocks(self):
        rng = np.random.default_rng(3)
        order = false_alarm_ensemble.block_permutation_order(10, 4, rng)
        self.assertEqual(sorted(order), list(range(10)))
        order_list = list(order)
        for expected in ([0, 1, 2, 3], [4, 5, 6, 7], [8, 9]):
            start = order_list.index(expected[0])
            self.assertEqual(order_list[start:start + len(expected)], expected)

    def test_consistency_filtered_candidates_keep_only_han_style_passing_rows(self):
        summary = {"clustered_candidates": [
            {"rank": 1, "x": 10, "y": 11, "vx": -2.0, "vy": 0.1, "z": 7.6},
            {"rank": 2, "x": 20, "y": 21, "vx": -2.1, "vy": 0.2, "z": 6.6},
        ]}
        def fake_calibration(candidate, *args, **kwargs):
            z = 7.5 if candidate["rank"] == 1 else 6.5
            return {"fixed_trial": {
                "calibrated_matched_filter_snr": z,
                "coverage_fraction": 1.0,
                "segments": {
                    "measured_count": 4,
                    "flux_chi2_per_dof": 1.0,
                    "without_strongest_fraction_of_full": 0.8,
                },
            }}
        with mock.patch.object(false_alarm_ensemble, "matched_random_path_calibration", side_effect=fake_calibration):
            rows = false_alarm_ensemble.consistency_filtered_candidates(
                summary, None, None, None, None, None, None, None, None, 1.0,
                use_gpu=False, candidate_count=2,
            )
        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0]["rank"], 1)
        self.assertAlmostEqual(rows[0]["z"], 7.5)

    def test_production_consistency_summary_counts_lower_ranked_passing_candidates(self):
        summary = false_alarm_ensemble.production_consistency_control_summary([
            [],
            [{"z": 6.9}, {"z": 8.2}],
            [{"z": 7.1}],
        ], 8.0)
        self.assertEqual(summary["consistency_pass_count"], 2)
        self.assertEqual(summary["consistency_exceedances_ge_threshold"], 1)
        self.assertEqual(summary["consistency_passing_candidate_count"], 3)
        self.assertEqual(summary["consistency_exceeding_candidate_count"], 1)

    def test_consistency_summary_keeps_exported_production_scores_off_normalized_scale(self):
        rows = [{"passes_consistency": True, "max_z": 6.5}]
        production_candidates = [[{"z": 9.0}]]
        normalized = false_alarm_ensemble.consistency_control_summary(
            rows, production_candidates, 8.0, production_candidates_only=False
        )
        self.assertEqual(normalized["consistency_pass_count"], 1)
        self.assertEqual(normalized["consistency_exceedances_ge_threshold"], 0)
        production = false_alarm_ensemble.consistency_control_summary(
            rows, production_candidates, 8.0, production_candidates_only=True
        )
        self.assertEqual(production["consistency_exceedances_ge_threshold"], 1)

    def test_ztf_metadata_query_rejects_votable_error_without_caching(self):
        error_text = """<?xml version=\"1.0\"?><VOTABLE><INFO name=\"QUERY_STATUS\" value=\"ERROR\">UsageFault: backend unavailable</INFO></VOTABLE>"""
        self.assertEqual(
            ztf_validate.ztf_metadata_query_error(error_text),
            "UsageFault: backend unavailable",
        )
        with mock.patch.object(ztf_validate.urllib.request, "urlopen") as urlopen:
            urlopen.return_value.read.return_value.decode.return_value = error_text
            with self.assertRaisesRegex(RuntimeError, "backend unavailable"):
                ztf_validate.query_ztf_metadata(80.0, 38.0, 0.1, 1.0, 2.0, Path("unused-cache.csv"))

    def test_interpolated_map_value_uses_exact_subpixel_center(self):
        image = np.array([[1.0, 2.0], [3.0, 4.0]])
        self.assertAlmostEqual(
            ztf_posterior_scan.interpolated_map_value(image, 0.5, 0.5),
            2.5,
        )
        self.assertAlmostEqual(
            ztf_posterior_scan.interpolated_map_value(image, 0.0, 0.0),
            1.0,
        )
        self.assertIsNone(
            ztf_posterior_scan.interpolated_map_value(np.array([[1.0, np.nan], [3.0, 4.0]]), 0.5, 0.5)
        )

    def test_ztf_posterior_scan_defaults_to_imagelevel_cartesian_posterior(self):
        self.assertEqual(
            ztf_posterior_scan.DEFAULT_POSTERIOR.name,
            "orbit-state-posterior-joint-imagelevel.json",
        )

    def test_posterior_track_spread_summary_uses_posterior_samples_only(self):
        results = [
            {"state_name": "least_squares", "track": []},
            {
                "state_name": "posterior_0",
                "track": [
                    {"east_offset_arcsec": 0.0, "north_offset_arcsec": 0.0},
                    {"east_offset_arcsec": 2.0, "north_offset_arcsec": 0.0},
                ],
            },
            {
                "state_name": "posterior_1",
                "track": [
                    {"east_offset_arcsec": 4.0, "north_offset_arcsec": 0.0},
                    {"east_offset_arcsec": 6.0, "north_offset_arcsec": 0.0},
                ],
            },
        ]
        spread = ztf_posterior_scan.posterior_track_spread_summary(results)
        self.assertEqual(spread["sample_count"], 2)
        self.assertEqual(spread["smallest_radius_state"], "posterior_0")
        self.assertAlmostEqual(spread["smallest_radius_arcsec"], 1.0)
        self.assertAlmostEqual(spread["radius_max_arcsec"], 5.0)

    def test_injection_peak_localization_accepts_exactly_centered_peak(self):
        self.assertTrue(ztf_injection_recovery.peak_within_pixels({"x": 0.0, "y": 0.0}))
        self.assertTrue(ztf_injection_recovery.peak_within_pixels({"x": -2.0, "y": 1.5}))
        self.assertFalse(ztf_injection_recovery.peak_within_pixels({"x": 2.5, "y": 0.0}))
        self.assertFalse(ztf_injection_recovery.peak_within_pixels({"x": None, "y": 0.0}))

    def test_cross_filter_infers_scan_posterior_sample_count(self):
        self.assertEqual(
            ztf_cross_filter_check.posterior_sample_count_from_scan(
                {"posterior_sample_count_including_least_squares": 161}
            ),
            160,
        )
        self.assertEqual(ztf_cross_filter_check.posterior_sample_count_from_scan({}), 40)

    def test_date_filtered_exposure_selection(self):
        cube = np.arange(12).reshape(3, 2, 2)
        rows = [
            {"obsdate": "2023-11-03 08:00:00+00"},
            {"obsdate": "2023-11-05 08:00:00+00"},
            {"obsdate": "2023-11-13 08:00:00+00"},
        ]
        selected, selected_rows = ztf_cross_filter_check.select_exposures_by_date(
            cube, rows, end_date="2023-11-05"
        )
        self.assertEqual([row["obsdate"][:10] for row in selected_rows], ["2023-11-03", "2023-11-05"])
        self.assertTrue(np.array_equal(selected, cube[:2]))
        selected, selected_rows = ztf_cross_filter_check.select_exposures_by_date(
            cube, rows, end_date="2023-11-13", omit_date="2023-11-05"
        )
        self.assertEqual([row["obsdate"][:10] for row in selected_rows], ["2023-11-03", "2023-11-13"])
        self.assertTrue(np.array_equal(selected, cube[[0, 2]]))
        selected, selected_rows = ztf_injection_recovery.select_exposures_before_date(
            cube, rows, "2023-11-05"
        )
        self.assertEqual(len(selected_rows), 2)
        self.assertTrue(np.array_equal(selected, cube[:2]))

    def test_cross_filter_aperture_flux_recovers_injected_total_flux(self):
        shape = (1, 41, 41)
        yy, xx = np.indices(shape[1:])
        center_x = (shape[2] - 1) / 2.0
        center_y = (shape[1] - 1) / 2.0
        total_flux = 12.0
        image = total_flux / (2.0 * np.pi) * np.exp(-0.5 * ((xx - center_x) ** 2 + (yy - center_y) ** 2))
        cube = image.reshape(shape)
        profile = ztf_cross_filter_check.aperture_flux_profile(cube[0])
        self.assertAlmostEqual(profile["flux_by_radius"]["3"], total_flux, delta=0.2)
        self.assertAlmostEqual(profile["background_median_per_pixel"], 0.0, places=7)

    def test_fixed_track_scan_detects_central_point_source(self):
        rng = np.random.default_rng(1)
        shape = (2, 81, 81)
        yy, xx = np.indices(shape[1:])
        center_x = (shape[2] - 1) / 2.0
        center_y = (shape[1] - 1) / 2.0
        cube = rng.normal(0.0, 0.02, size=shape)
        cube += 3.0 * np.exp(-0.5 * ((xx - center_x) ** 2 + (yy - center_y) ** 2))[None, :, :]
        inverse_variance = np.ones(shape)
        result = ztf_official_track_audit.scan_fixed_track(
            cube, inverse_variance, np.zeros(shape[0]), np.zeros(shape[0])
        )
        self.assertGreater(result["target"]["center_z"], 10.0)
        self.assertGreater(result["target"]["center_z"], result["control_center_max_z"])

    def test_empirical_track_correction_is_linear_in_time(self):
        dx, dy = ztf_empirical_track_crossfilter.correction_track(
            np.array([1.0, 2.0]), np.array([-1.0, -2.0]), np.array([0.0, 10.0]), (5.5, -0.12, -0.5, 0.01)
        )
        self.assertTrue(np.allclose(dx, [6.5, 6.3]))
        self.assertTrue(np.allclose(dy, [-1.5, -2.4]))

    def test_empirical_correction_scan_recovers_linear_drift(self):
        rng = np.random.default_rng(3)
        shape = (3, 81, 81)
        yy, xx = np.indices(shape[1:])
        center_x = (shape[2] - 1) / 2.0
        center_y = (shape[1] - 1) / 2.0
        time_days = np.array([0.0, 10.0, 20.0])
        cube = rng.normal(0.0, 0.01, size=shape)
        for index, tval in enumerate(time_days):
            x0 = center_x + 2.0 + 0.1 * tval
            cube[index] += 3.0 * np.exp(-0.5 * ((xx - x0) ** 2 + (yy - center_y) ** 2))
        grid = [
            (ox, vx, 0.0, 0.0)
            for ox in (1.0, 2.0)
            for vx in (0.0, 0.1)
        ]
        result = ztf_empirical_track_crossfilter.scan_correction_family(
            cube, np.ones(shape), np.zeros(3), np.zeros(3), time_days, grid,
            workers=1, include_controls=False,
        )
        self.assertEqual(result["best_target"]["ox"], 2.0)
        self.assertAlmostEqual(result["best_target"]["vx"], 0.1)
        self.assertEqual(result["best_target"]["peak_xy"], [0.0, 0.0])

    def test_empirical_fixed_track_evaluation_detects_central_point_source(self):
        rng = np.random.default_rng(2)
        shape = (2, 81, 81)
        yy, xx = np.indices(shape[1:])
        center_x = (shape[2] - 1) / 2.0
        center_y = (shape[1] - 1) / 2.0
        cube = rng.normal(0.0, 0.02, size=shape)
        cube += 3.0 * np.exp(-0.5 * ((xx - center_x) ** 2 + (yy - center_y) ** 2))[None, :, :]
        inverse_variance = np.ones(shape)
        result = ztf_empirical_track_crossfilter.evaluate_fixed_track(
            cube, inverse_variance, np.zeros(shape[0]), np.zeros(shape[0])
        )
        self.assertGreater(result["target_center_z"], 10.0)
        self.assertGreater(result["target_center_z"], result["control_center_max_z"])

    def test_posterior_track_coverage_preserves_state_names(self):
        rows = [{"jd": 1.0}]
        with mock.patch.object(
            ztf_posterior_track_coverage, "official_pixel_track", return_value=(np.zeros(1), np.zeros(1), [])
        ), mock.patch.object(
            ztf_posterior_track_coverage, "posterior_states", return_value=([("least_squares", None, "state")], True, True)
        ), mock.patch.object(
            ztf_posterior_track_coverage, "orbit_pixel_track", return_value=(np.zeros(1), np.zeros(1), [])
        ):
            result = ztf_posterior_track_coverage.coverage(rows, "unused.json", 0)
        self.assertEqual(result["best_state"]["state_name"], "least_squares")
        self.assertEqual(result["best_state"]["rms_separation_pixel"], 0.0)

    def test_ztf_tap_metadata_query_parses_and_caches_rows(self):
        columns = ztf_validate.ZTF_TAP_COLUMNS.split(",")
        values = {name: "1" for name in columns}
        values.update({
            "infobits": "0", "field": "704", "ccdid": "8", "qid": "3", "rcid": "31",
            "fid": "2", "filtercode": "zr", "obsdate": "2025-12-11 06:17:32.634+00",
            "obsjd": "2461020.7621759", "exptime": "30.0", "filefracday": "20251211262176",
            "seeing": "1.8", "maglimit": "20.7", "ra": "84.7", "dec": "39.0",
        })
        text = ",".join(columns) + "\n" + ",".join(values[name] for name in columns) + "\n"
        with tempfile.TemporaryDirectory() as tmpdir:
            cache = Path(tmpdir) / "metadata-2025.csv"
            with mock.patch.object(ztf_validate.urllib.request, "urlopen") as urlopen:
                urlopen.return_value.read.return_value.decode.return_value = text
                rows = ztf_validate.query_ztf_metadata_tap(85.0, 38.7, 1.5, 2460980.0, 2461078.0, cache)
            self.assertEqual(len(rows), 1)
            self.assertEqual(rows[0]["filefracday"], "20251211262176")
            self.assertEqual(rows[0]["field"], 704)
            self.assertAlmostEqual(rows[0]["obsjd"], 2461020.7621759)
            query_url = urlopen.call_args[0][0]
            decoded_query = urllib.parse.unquote_plus(query_url)
            self.assertIn("ztf_current_meta_sci", decoded_query)
            self.assertIn("ra between", decoded_query)
            self.assertIn("dec between", decoded_query)
            self.assertNotIn("field in", decoded_query)
            with mock.patch.object(ztf_validate.urllib.request, "urlopen", side_effect=AssertionError("cache miss")):
                cached = ztf_validate.query_ztf_metadata_tap(85.0, 38.7, 1.5, 2460980.0, 2461078.0, cache)
            self.assertEqual(cached[0]["expid"], rows[0]["expid"])



    def test_ztf_manual_window_single_bound_uses_legacy_default_counterpart(self):
        self.assertEqual(ztf_validate.resolve_manual_jd_window(None, 2458880.0), (2458790.0, 2458880.0))
        self.assertEqual(ztf_validate.resolve_manual_jd_window(2458800.0, None), (2458800.0, 2458825.0))
        self.assertEqual(ztf_validate.resolve_manual_jd_window(None, None), (2458790.0, 2458825.0))

    def test_ztf_tap_spatial_query_wraps_ra_zero_meridian(self):
        columns = ztf_validate.ZTF_TAP_COLUMNS.split(",")
        text = ",".join(columns) + "\n"
        with tempfile.TemporaryDirectory() as tmpdir:
            cache = Path(tmpdir) / "metadata.csv"
            with mock.patch.object(ztf_validate.urllib.request, "urlopen") as urlopen:
                urlopen.return_value.read.return_value.decode.return_value = text
                ztf_validate.query_ztf_metadata_tap(359.8, 10.0, 1.0, 2460000.0, 2460001.0, cache)
            decoded = urllib.parse.unquote_plus(urlopen.call_args[0][0])
        self.assertIn("or ra <=", decoded)
        self.assertIn("ra >=", decoded)

    def test_ztf_tap_metadata_query_rejects_non_csv_without_caching(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            cache = Path(tmpdir) / "metadata-2025.csv"
            with mock.patch.object(ztf_validate.urllib.request, "urlopen") as urlopen:
                urlopen.return_value.read.return_value.decode.return_value = '<VOTABLE><INFO name="QUERY_STATUS" value="ERROR"/></VOTABLE>'
                with self.assertRaisesRegex(RuntimeError, "did not return CSV"):
                    ztf_validate.query_ztf_metadata_tap(85.0, 38.7, 1.5, 2460980.0, 2461078.0, cache)
            self.assertFalse(cache.exists())
            self.assertFalse(Path(str(cache) + ".query.json").exists())

    def test_ztf_metadata_query_error_is_not_limited_to_document_prefix(self):
        prefix = "<VOTABLE><RESOURCE>" + "<unused>" + "x" * 2000 + "</unused>"
        error_text = prefix + "<INFO value=\"ERROR\" name=\"QUERY_STATUS\">UsageFault: late backend error</INFO></RESOURCE></VOTABLE>"
        self.assertEqual(
            ztf_validate.ztf_metadata_query_error(error_text),
            "UsageFault: late backend error",
        )
        self_closing = prefix + "<INFO name=\"QUERY_STATUS\" value=\"ERROR\"/></RESOURCE></VOTABLE>"
        self.assertEqual(
            ztf_validate.ztf_metadata_query_error(self_closing),
            "IRSA returned a VOTable error document",
        )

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

    def test_moving_frame_stack_supports_spatial_inverse_variance(self):
        cube = np.zeros((2, 5, 5))
        cube[0, 2, 2] = 8.0
        cube[1, 2, 2] = 2.0
        inverse_variance = np.ones_like(cube)
        inverse_variance[0, 2, 2] = 9.0
        inverse_variance[1, 2, 2] = 1.0
        stacked = ztf_posterior_scan.moving_frame_stack(
            cube, inverse_variance, np.zeros(2), np.zeros(2), subpixel=False
        )
        self.assertAlmostEqual(stacked[2, 2], 7.4, places=8)
        inverse_variance[0, 2, 2] = 1.0
        inverse_variance[1, 2, 2] = 9.0
        reweighted = ztf_posterior_scan.moving_frame_stack(
            cube, inverse_variance, np.zeros(2), np.zeros(2), subpixel=False
        )
        self.assertAlmostEqual(reweighted[2, 2], 2.6, places=8)

    def test_weighted_mean_stack_requires_positive_weight_coverage(self):
        cube = np.ones((2, 3, 3))
        inverse_variance = np.ones_like(cube)
        inverse_variance[:, 1, 1] = 0.0
        inverse_variance[0, 1, 2] = 0.0
        stacked = ztf_orbit_refine.weighted_mean_stack(cube, inverse_variance)
        self.assertFalse(np.isfinite(stacked[1, 1]))
        self.assertFalse(np.isfinite(stacked[1, 2]))
        self.assertTrue(np.isfinite(stacked[0, 0]))

    def test_scan_posterior_constant_offset_recenters_injected_track(self):
        offset = np.array([5.0, -3.0])
        cube = np.zeros((2, 31, 31))
        yy, xx = np.indices(cube.shape[1:])
        cube[:] = 10.0 * np.exp(
            -((xx - (15.0 + offset[0])) ** 2 + (yy - (15.0 + offset[1])) ** 2) / (2.0 * 1.2**2)
        )
        rows = [{}, {}]
        states = [("state", {}, object())]
        zero_track = (np.zeros(2), np.zeros(2), [{"ra": 0.0, "dec": 0.0}, {"ra": 0.0, "dec": 0.0}])
        with mock.patch.object(ztf_posterior_scan, "orbit_pixel_track", return_value=zero_track):
            plain, _ = ztf_posterior_scan.scan_posterior(cube, np.ones(2), rows, states, workers=1)
            shifted, _ = ztf_posterior_scan.scan_posterior(
                cube, np.ones(2), rows, states, workers=1, constant_offset_pixels=offset
            )
        self.assertEqual([plain[0]["target"]["x"], plain[0]["target"]["y"]], [5.0, -3.0])
        self.assertEqual([shifted[0]["target"]["x"], shifted[0]["target"]["y"]], [0.0, 0.0])

    def test_sky_aligned_static_mask_does_not_mask_on_prediction_mover(self):
        ref_ra, ref_dec = 80.0, 39.0

        def prediction_for_offset(dx, dy=0.0):
            world = ztf_posterior_scan.ZTF_CD_DEG_PIXEL @ np.array([dx, dy])
            return {
                "ra_pred": ref_ra + float(world[0]) / np.cos(np.radians(ref_dec)),
                "dec_pred": ref_dec + float(world[1]),
            }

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
            return {
                "ra_pred": ref_ra + float(world[0]) / np.cos(np.radians(ref_dec)),
                "dec_pred": ref_dec + float(world[1]),
            }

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
            return {
                "ra_pred": ref_ra + float(world[0]) / np.cos(np.radians(ref_dec)),
                "dec_pred": ref_dec + float(world[1]),
            }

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
            return {
                "ra_pred": ref_ra + float(world[0]) / np.cos(np.radians(ref_dec)),
                "dec_pred": ref_dec + float(world[1]),
            }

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

    def test_ztf_sky_offset_roundtrips_tangent_plane_scaling(self):
        desired = np.array([10.0, -4.0])
        xi_eta = ztf_validate.ZTF_OUTPUT_CD_DEG_PIXEL @ desired
        ra = 80.0 + xi_eta[0] / np.cos(np.radians(39.0))
        dec = 39.0 + xi_eta[1]
        dx, dy, _, _ = ztf_posterior_scan.sky_offset_to_pixels(ra, dec, 80.0, 39.0)
        self.assertAlmostEqual(dx, desired[0], places=8)
        self.assertAlmostEqual(dy, desired[1], places=8)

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

    def test_exhaustive_chain_bootstrap_enumerates_cartesian_control_trials(self):
        prepared = [{"trials": [0, 1]}, {"trials": [0, 1, 2]}]
        jobs, method = chain_false_alarm.bootstrap_jobs(prepared, 100, 11, exhaustive=True)
        self.assertEqual(len(jobs), 6)
        self.assertEqual(len({tuple(indices) for _, indices in jobs}), 6)
        self.assertEqual(jobs[0], (0, [0, 0]))
        self.assertEqual(jobs[-1], (5, [1, 2]))
        self.assertIn("exhaustive", method)

    def test_paper_summary_best_finite_chain_tolerates_empty_controls(self):
        self.assertEqual(paper_level_summary.best_finite_chain({"bootstrap_best_finite_chains": []}), {})
        self.assertEqual(paper_level_summary.best_finite_chain({}), {})
        row = {"distance_au": 60.0}
        self.assertEqual(paper_level_summary.best_finite_chain({"bootstrap_best_finite_chains": [row]}), row)

    def test_chain_bootstrap_summary_streams_generator_jobs(self):
        jobs = ((index, [index]) for index in range(5))

        def fake_scan(job):
            chi2 = [None, 5.0, 1.0, 1.0, 3.0][job[0]]
            return {"trial": job[0], "source_trials": job[1], "chi2": chi2, "chain_count": int(chi2 is not None)}

        with mock.patch.object(chain_false_alarm, "_scan_chain_bootstrap", side_effect=fake_scan):
            summary = chain_false_alarm.summarize_chain_bootstrap(
                [], [], jobs, 5, 0.0, 0.0, 0.003, 0.0002,
                workers=1, observed_chi2=4.0,
            )
        self.assertEqual(summary["count"], 5)
        self.assertEqual(summary["empty_count"], 1)
        self.assertEqual(summary["finite_count"], 4)
        self.assertEqual(summary["exceedances"], 3)
        self.assertEqual([row["chi2"] for row in summary["best_finite_rows"]], [1.0, 1.0, 3.0, 5.0])
        self.assertEqual([row["trial"] for row in summary["best_finite_rows"]], [2, 3, 4, 1])
        self.assertEqual(chain_false_alarm.chi2_values_summary(summary["chi2_values"])["median"], 2.0)

        tie_jobs = ((index, [index]) for index in range(12))
        with mock.patch.object(
            chain_false_alarm,
            "_scan_chain_bootstrap",
            side_effect=lambda job: {"trial": job[0], "source_trials": job[1], "chi2": 1.0, "chain_count": 1},
        ):
            tie_summary = chain_false_alarm.summarize_chain_bootstrap(
                [], [], tie_jobs, 12, 0.0, 0.0, 0.003, 0.0002,
                workers=1, observed_chi2=0.0,
            )
        self.assertEqual([row["trial"] for row in tie_summary["best_finite_rows"]], list(range(10)))

    def test_two_exposure_group_retains_cube_without_robust_stack(self):
        rows = [
            {"obsjd": 10.0, "pid": "a", "obsdate": "2020-01-01", "seeing": 1.5, "maglimit": 21.0, "field": 1, "ccdid": 1, "qid": 1, "cd11": -0.00028, "cd12": 0.0, "cd21": 0.0, "cd22": -0.00028},
            {"obsjd": 11.0, "pid": "b", "obsdate": "2020-01-02", "seeing": 1.5, "maglimit": 21.0, "field": 1, "ccdid": 1, "qid": 1, "cd11": -0.00028, "cd12": 0.0, "cd21": 0.0, "cd22": -0.00028},
        ]
        image = np.zeros((20, 20))

        def fake_download(row, ra, dec, size_arcsec, cache_dir, product):
            return row, ra, dec, Path("unused.fits"), None

        with (
            mock.patch.object(ztf_validate, "predict_position", return_value=(80.0, 39.0)),
            mock.patch.object(ztf_validate, "footprint_contains", return_value=True),
            mock.patch.object(ztf_validate, "download_one", side_effect=fake_download),
            mock.patch.object(ztf_validate, "read_aligned_cutout", return_value=(image, {"magzp": 26.0})),
        ):
            result = ztf_validate.process_group(
                rows, None, Path("unused-cache"), 40, min_exposures=2
            )
        self.assertEqual(result["cube"].shape, (2, 20, 20))
        self.assertNotIn("stacked", result)
        self.assertEqual(len(result["used"]), 2)

    def test_temporally_balanced_rows_prefers_distinct_nights(self):
        rows = []
        for night in range(6):
            for copy in range(3):
                rows.append({
                    "obsjd": 100.2 + night + copy * 0.01,
                    "seeing": 1.0 + copy * 0.1,
                    "maglimit": 21.0,
                    "filefracday": f"night{night}copy{copy}",
                    "field": 1,
                    "ccdid": 1,
                    "qid": 1,
                })
        chosen = ztf_extended_archive.temporally_balanced_rows(rows, 4)
        nights = {int(np.floor(row["obsjd"])) for row in chosen}
        self.assertEqual(len(chosen), 4)
        self.assertEqual(len(nights), 4)
        self.assertTrue(all(row["seeing"] == 1.0 for row in chosen))

    def test_lineage_downstream_driver_builds_archives_before_scans(self):
        stages = run_lineage_downstream.stages()
        names = [name for name, _ in stages]
        self.assertLess(names.index("archive-2020-2024-zr"), names.index("scan-2023-zr"))
        scalar = dict(stages)["scan-2026-scalar"]
        self.assertNotIn("--local-inverse-variance", scalar)
        for _, command in stages:
            self.assertIn("--out", command)

    def test_ztf_scan_loader_prefers_tdb_ephemeris_time(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            npz_path = root / "stacks.npz"
            np.savez(
                npz_path,
                group_2026_cube=np.zeros((1, 5, 5)),
                group_2026_obsjd=np.array([2461268.0]),
                group_2026_jd_tdb=np.array([2461268.0008]),
            )
            metrics_path = root / "metrics.json"
            metrics_path.write_text(json.dumps({
                "groups": {"2026": {"used": [{"obsjd": 2461268.0, "jd_tdb": 2461268.0008, "ra_pred": 1.0, "dec_pred": 2.0}]}}
            }), encoding="utf-8")
            _, rows = ztf_posterior_scan.load_exposures(npz_path, metrics_path, groups=["2026"])
            self.assertEqual(rows[0]["jd"], 2461268.0008)
            self.assertEqual(rows[0]["obsjd"], 2461268.0)

    def test_ztf_obsjd_is_converted_from_utc_to_tdb(self):
        delta_days = ztf_validate.ztf_obsjd_to_tdb(2461268.0) - 2461268.0
        self.assertGreater(delta_days, 0.0007)
        self.assertLess(delta_days, 0.0009)

    def test_palomar_night_key_keeps_exposures_straddling_noon_utc_together(self):
        before_noon = 2461255.9976852
        after_noon = 2461256.001088
        self.assertNotEqual(int(np.floor(before_noon)), int(np.floor(after_noon)))
        self.assertEqual(
            ztf_extended_archive.palomar_night_key(before_noon),
            ztf_extended_archive.palomar_night_key(after_noon),
        )
        early_same_night = 2461255.625
        self.assertEqual(
            ztf_extended_archive.palomar_night_key(early_same_night),
            ztf_extended_archive.palomar_night_key(after_noon),
        )
        next_night = 2461256.9948495
        self.assertNotEqual(
            ztf_extended_archive.palomar_night_key(after_noon),
            ztf_extended_archive.palomar_night_key(next_night),
        )


    def test_ztf_orbit_refine_photometry_uses_palomar_night_key(self):
        rng = np.random.default_rng(1)
        image = 0.01 * rng.normal(size=(15, 15))
        image[7, 7] += 1.0
        jd_values = np.array([2461255.997, 2461256.001])
        data = {"group_0_cube": np.array([image, image]), "group_0_obsjd": jd_values}
        rows = ztf_orbit_refine.photometry_series(data, ["0"], 0.0, 0.0, 0.0, 0.0, 2461256.0)
        self.assertEqual(len(rows), 2)
        self.assertNotEqual(int(np.floor(jd_values[0])), int(np.floor(jd_values[1])))
        self.assertEqual(rows[0]["night"], rows[1]["night"])
        self.assertEqual(rows[0]["night"], ztf_validate.palomar_night_key(jd_values[0]))

    def test_best_rows_by_night_selects_best_exposure_per_palomar_night(self):
        rows = [
            {"obsjd": 2461255.997, "seeing": 1.8, "maglimit": 20.0, "name": "same-night-poor"},
            {"obsjd": 2461256.001, "seeing": 1.5, "maglimit": 20.5, "name": "same-night-best"},
            {"obsjd": 2461256.995, "seeing": 1.6, "maglimit": 20.2, "name": "next-night"},
        ]
        chosen = ztf_extended_archive.best_rows_by_night(rows, 10)
        self.assertEqual([row["name"] for row in chosen], ["same-night-best", "next-night"])

    def test_best_rows_by_night_cap_keeps_highest_quality_nights(self):
        rows = [
            {"obsjd": 2461255.995, "seeing": 2.2, "maglimit": 19.8, "name": "early-shallow"},
            {"obsjd": 2461256.995, "seeing": 1.5, "maglimit": 20.5, "name": "best-night"},
            {"obsjd": 2461257.995, "seeing": 1.7, "maglimit": 20.3, "name": "second-best-night"},
        ]
        chosen = ztf_extended_archive.best_rows_by_night(rows, 2)
        self.assertEqual([row["name"] for row in chosen], ["best-night", "second-best-night"])

    def test_requested_season_windows_supports_single_custom_range(self):
        windows = ztf_extended_archive.requested_season_windows([2026], [2461200.0, 2461279.0])
        self.assertEqual(windows, {2026: (2461200.0, 2461279.0)})
        self.assertEqual(ztf_extended_archive.requested_season_windows([2025])[2025], (2460980.0, 2461078.0))
        with self.assertRaisesRegex(ValueError, "exactly one season"):
            ztf_extended_archive.requested_season_windows([2025, 2026], [2461200.0, 2461279.0])
        with self.assertRaisesRegex(ValueError, "end must be after"):
            ztf_extended_archive.requested_season_windows([2026], [2461279.0, 2461200.0])

    def test_write_stack_file_removes_stale_groups_when_empty(self):
        import tempfile

        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "stacks.npz"
            np.savez_compressed(path, group_2020_cube=np.ones((1, 2, 2)))
            ztf_extended_archive.write_stack_file(path, {})
            with np.load(path) as data:
                self.assertEqual(list(data.files), [])

    def test_temporally_balanced_rows_returns_capped_rows_in_time_order(self):
        rows = []
        for obsjd, seeing in [(100.2, 1.0), (101.2, 2.0), (102.2, 1.5)]:
            rows.append({
                "obsjd": obsjd,
                "seeing": seeing,
                "maglimit": 21.0,
                "filefracday": str(obsjd),
                "field": 1,
                "ccdid": 1,
                "qid": 1,
            })
        chosen = ztf_extended_archive.temporally_balanced_rows(rows, 3)
        self.assertEqual([row["obsjd"] for row in chosen], [100.2, 101.2, 102.2])

    def test_scan_subset_reports_invariant_least_squares_orbit(self):
        cube = np.ones((2, 7, 7))
        noise = np.ones_like(cube)
        rows = [{"jd": 100.0}, {"jd": 101.0}]
        scan_results = [
            {
                "state_name": "posterior_0",
                "target": {"z": 3.0, "x": 1.0, "y": 0.0, "center_z": 2.0},
                "control_max_z": 2.0,
            },
            {
                "state_name": "least_squares",
                "target": {"z": 4.0, "x": 0.0, "y": 0.0, "center_z": 3.0},
                "control_max_z": 2.5,
            },
        ]
        with mock.patch.object(ztf_subset_validation, "prepare_cube", return_value=(cube.copy(), np.ones(2), noise)), \
                mock.patch.object(ztf_subset_validation, "local_noise_maps", return_value=noise), \
                mock.patch.object(ztf_subset_validation, "strong_residual_mask", return_value=np.zeros_like(cube, dtype=bool)), \
                mock.patch.object(ztf_subset_validation, "sky_aligned_static_mask", return_value=np.zeros_like(cube, dtype=bool)), \
                mock.patch.object(ztf_subset_validation, "scan_posterior", return_value=(scan_results, 0.1)):
            output = ztf_subset_validation.scan_subset(cube, rows, [], False, True, [0, 1], workers=1)
        self.assertNotIn("posterior_5", output)
        self.assertEqual(output["least_squares"]["target_z"], 4.0)
        self.assertEqual(output["least_squares"]["control_max_z"], 2.5)

    def test_leave_one_night_out_omits_repeat_exposures_together(self):
        rows = [{"jd": 2461255.95}, {"jd": 2461256.05}, {"jd": 2461256.95}]
        index_sets = ztf_subset_validation.leave_one_night_index_sets(rows)
        first_night = ztf_extended_archive.palomar_night_key(rows[0]["jd"])
        second_night = ztf_extended_archive.palomar_night_key(rows[2]["jd"])
        self.assertEqual(first_night, ztf_extended_archive.palomar_night_key(rows[1]["jd"]))
        self.assertNotEqual(first_night, second_night)
        self.assertEqual(index_sets[first_night], [2])
        self.assertEqual(index_sets[second_night], [0, 1])

        def fake_scan_subset(cube, rows, states, light_time, planetary, indices, **kwargs):
            return {"target_z": float(len(indices)), "scan_control_max_z": 0.5}

        with mock.patch.object(ztf_subset_validation, "scan_subset", side_effect=fake_scan_subset):
            output = ztf_subset_validation.leave_one_night_out_scan(
                np.zeros((3, 2, 2)), rows, ("least_squares", None, {}), False, True, workers=1
            )
        self.assertEqual(output["nights_tested"], 2)
        self.assertEqual(output["scans"][str(first_night)]["omitted_indices"], [0, 1])
        self.assertTrue(output["all_above_control"])

    def test_leave_one_night_out_single_night_archive_has_no_valid_scan(self):
        rows = [{"jd": 2461255.95}, {"jd": 2461256.05}]
        self.assertEqual(ztf_subset_validation.leave_one_night_index_sets(rows), {})

        def fail_scan_subset(*args, **kwargs):
            raise AssertionError("empty leave-one-night-out subsets must not be scanned")

        with mock.patch.object(ztf_subset_validation, "scan_subset", side_effect=fail_scan_subset):
            output = ztf_subset_validation.leave_one_night_out_scan(
                np.zeros((2, 2, 2)), rows, ("least_squares", None, {}), False, True, workers=1
            )
        self.assertEqual(output["nights_total"], 1)
        self.assertEqual(output["nights_tested"], 0)
        self.assertIsNone(output["min_target_z"])
        self.assertFalse(output["all_above_control"])

    def test_ztf_ablation_filters_selected_seasons_before_combined_scan(self):
        cube = np.arange(3 * 2 * 2).reshape(3, 2, 2)
        rows = [{"group": "2020"}, {"group": "2024"}, {"group": "2024"}]
        filtered, filtered_rows = ztf_ablation_validation.select_season_exposures(cube, rows, ["2024"])
        self.assertEqual(filtered.shape[0], 2)
        self.assertEqual([row["group"] for row in filtered_rows], ["2024", "2024"])
        np.testing.assert_array_equal(filtered, cube[1:])
        with self.assertRaisesRegex(ValueError, "fewer than two"):
            ztf_ablation_validation.select_season_exposures(cube, rows, ["2020"])

    def test_ztf_ablation_reports_control_margin(self):
        configurations = ztf_ablation_validation.ablation_configurations()
        self.assertEqual(len({row["name"] for row in configurations}), len(configurations))
        rows = [
            {"jd": 100.2, "group": "2024", "ra_pred": 80.0, "dec_pred": 39.0, "resampled_to_common_tangent_frame": True},
            {"jd": 101.2, "group": "2024", "ra_pred": 80.0, "dec_pred": 39.0, "resampled_to_common_tangent_frame": True},
        ]
        config = next(row for row in configurations if row["name"] == "no_artifact_mask")

        def fake_scan_posterior(*args, **kwargs):
            return ([{
                "target": {"z": 5.0, "x": 0.5, "y": -0.5, "center_z": 4.0},
                "control_max_z": 2.0,
            }], 0.1)

        with mock.patch.object(ztf_ablation_validation, "scan_posterior", side_effect=fake_scan_posterior):
            output = ztf_ablation_validation.scan_configuration(
                np.random.default_rng(4).normal(0.0, 1.0, (2, 12, 12)), rows, [("least_squares", None, {})], False, True, "combined", config
            )
        self.assertEqual(output["control_margin_z"], 3.0)
        self.assertTrue(output["above_control"])
        self.assertEqual(output["artifact_masked_entry_fraction"], 0.0)

    def test_igaps_decode_and_forced_photometry_recovers_synthetic_source(self):
        import tempfile
        from astropy.io import fits

        self.assertEqual(igaps_archive_probe.decode(b"r_u"), "r_u")
        rng = np.random.default_rng(12)
        image = 100.0 + rng.normal(0.0, 2.0, (41, 41))
        yy, xx = np.indices(image.shape, dtype=float)
        image += 150.0 * np.exp(-0.5 * ((xx - 20.0) ** 2 + (yy - 20.0) ** 2) / 1.4**2)
        header = fits.Header({"SEEING": 1.0})
        with tempfile.NamedTemporaryFile(suffix=".fits") as handle:
            fits.HDUList([fits.PrimaryHDU(), fits.ImageHDU(image, header)]).writeto(handle.name, overwrite=True)
            result = igaps_archive_probe.fixed_photometry(handle.name, 20.0, 20.0)
        self.assertGreater(result["amplitude_counts"], 100.0)
        self.assertGreater(result["z"], 10.0)
        self.assertGreater(result["aperture_z"], 10.0)


    def test_igaps_tangent_offsets_scale_ra_by_cos_dec(self):
        east, north, separation = igaps_catalog_validation.tangent_offsets_arcsec(
            10.0 + 1.0 / 3600.0, 60.0, 10.0, 60.0
        )
        self.assertAlmostEqual(east, 0.5, places=6)
        self.assertAlmostEqual(north, 0.0, places=6)
        self.assertAlmostEqual(separation, 0.5, places=6)

    def test_population_control_reads_moving_prediction_center_from_catalog_metrics(self):
        metrics = {
            "catalog_query": {"center_ra_deg": 10.0, "center_dec_deg": 20.0},
            "posterior_prediction_center": {"ra_deg": 10.001, "dec_deg": 20.002},
        }
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "catalog.json"
            path.write_text(json.dumps(metrics), encoding="utf-8")
            argv = [
                "igaps_population_control.py",
                "--center-from-catalog-metrics", str(path),
                "--out", str(Path(tmp) / "out.json"),
            ]
            with mock.patch.object(igaps_population_control, "validate") as validate, \
                 mock.patch.object(sys, "argv", argv):
                igaps_population_control.main()
        args = validate.call_args.args[0]
        self.assertEqual(args.center_ra, 10.0)
        self.assertEqual(args.center_dec, 20.0)
        self.assertEqual(args.prediction_center_ra, 10.001)
        self.assertEqual(args.prediction_center_dec, 20.002)

    def test_igaps_catalog_cone_reuses_pinned_cone_for_small_prediction_shift(self):
        ra, dec, canonical, offset = igaps_catalog_validation.igaps_catalog_cone_center(
            igaps_catalog_validation.CANONICAL_QUERY_RA_DEG + 0.0001,
            igaps_catalog_validation.CANONICAL_QUERY_DEC_DEG - 0.0001,
            igaps_catalog_validation.QUERY_RADIUS_DEG,
        )
        self.assertTrue(canonical)
        self.assertEqual(ra, igaps_catalog_validation.CANONICAL_QUERY_RA_DEG)
        self.assertEqual(dec, igaps_catalog_validation.CANONICAL_QUERY_DEC_DEG)
        self.assertLess(offset, 1.0)
        ra, dec, canonical, _ = igaps_catalog_validation.igaps_catalog_cone_center(
            igaps_catalog_validation.CANONICAL_QUERY_RA_DEG + 0.02,
            igaps_catalog_validation.CANONICAL_QUERY_DEC_DEG,
            igaps_catalog_validation.QUERY_RADIUS_DEG,
        )
        self.assertFalse(canonical)
        self.assertNotEqual(ra, igaps_catalog_validation.CANONICAL_QUERY_RA_DEG)

    def test_independent_convergence_optional_posterior_hash_is_none_when_missing(self):
        missing = Path("/tmp/definitely-missing-production-posterior.json")
        self.assertIsNone(independent_posterior_convergence.optional_file_sha256(missing))

    def test_false_alarm_target_matches_accept_truth_sidecar_without_scan_metrics(self):
        truth = {
            "candidate_matches": [{"position_error_px": 0.2, "z": 7.1}],
            "two_stage_matches": [{"position_error_px": 0.1, "z": 8.2}],
        }
        raw, normalized = false_alarm_ensemble.target_matches(None, truth)
        self.assertEqual(raw, truth["candidate_matches"])
        self.assertEqual(normalized, truth["two_stage_matches"])

    def test_lineage_downstream_paths_are_relative_to_experiment_root(self):
        self.assertEqual(
            run_lineage_downstream.experiment_path("lineage-audit-metrics.json"),
            run_lineage_downstream.ROOT / "lineage-audit-metrics.json",
        )
        absolute = Path("/tmp/example-output.json")
        self.assertEqual(run_lineage_downstream.experiment_path(absolute), absolute)
        self.assertEqual(
            run_lineage_downstream.experiment_relative_path(run_lineage_downstream.ROOT / "x.json"),
            Path("x.json"),
        )
        self.assertEqual(run_lineage_downstream.experiment_relative_path(absolute), absolute)

    def test_lineage_measurement_input_match_detects_stale_astrometry(self):
        measurement = {
            "observation": {
                "jd": 2459000.5,
                "ra_deg": 10.0,
                "dec_deg": 20.0,
                "dra_deg_day": -0.01,
                "ddec_deg_day": 0.002,
                "measurement_covariance": [[1.0, 0.0], [0.0, 2.0]],
            }
        }
        row = dict(measurement["observation"])
        self.assertTrue(lineage_audit.measurement_inputs_match(measurement, row))
        row["ra_deg"] += 1e-10
        self.assertFalse(lineage_audit.measurement_inputs_match(measurement, row))

    def test_lineage_audit_cli_fails_when_audit_fails(self):
        failed = {
            "all_passed": False,
            "sectors": [],
            "downstream_posterior_inputs": {"all_passed": False},
        }
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "audit.json"
            argv = ["lineage_audit.py", "--root", tmp, "--out", str(out)]
            with mock.patch.object(lineage_audit, "audit_lineage", return_value=failed), \
                 mock.patch.object(sys, "argv", argv), self.assertRaises(SystemExit) as caught:
                lineage_audit.main()
        self.assertEqual(caught.exception.code, 1)

    def test_igaps_predictive_cloud_includes_measurement_uncertainty(self):
        posterior = {"planetary_state_least_squares": {"light_time": True}}
        with tempfile.TemporaryDirectory() as tmp:
            posterior_path = Path(tmp) / "posterior.json"
            posterior_path.write_text(json.dumps(posterior), encoding="utf-8")
            states = list(range(6))
            positions = {
                0: (0.0, 0.0),
                1: (1e-7, 0.0),
                2: (-1e-7, 0.0),
                3: (0.0, 1e-7),
                4: (0.0, -1e-7),
                5: (5e-8, 5e-8),
            }

            def fake_ephemeris(state, jds, light_time=True, planetary=True):
                ra, dec = positions[state]
                return [{"ra_deg": ra, "dec_deg": dec} for _ in jds]

            with mock.patch.object(igaps_catalog_validation, "cartesian_posterior_states", return_value=states), \
                 mock.patch.object(igaps_catalog_validation, "int_topocentric_ephemeris", side_effect=fake_ephemeris):
                spread = igaps_catalog_validation.posterior_predictive_spread(
                    posterior_path, 2456899.0, 0.214 / 3600.0, 0.0, 6, measurement_sigma_arcsec=0.2
                )
        self.assertFalse(spread["candidate_within_central90_posterior_cloud"])
        self.assertTrue(spread["candidate_within_posterior_plus_measurement_90"])
        self.assertLess(
            spread["posterior_plus_measurement_mahalanobis_radius"],
            spread["central90_mahalanobis_radius_2d"],
        )

    def test_igaps_catalog_digest_ignores_votable_timestamps(self):
        import tempfile

        fields = "<FIELD name='x' datatype='int'/><FIELD name='source' datatype='char' arraysize='*'/>"
        table = fields + "<DATA><TABLEDATA><TR><TD>1</TD><TD>source</TD></TR></TABLEDATA></DATA>"
        first = f"<VOTABLE><INFO name='request_date' value='one'/><RESOURCE><TABLE>{table}</TABLE></RESOURCE></VOTABLE>"
        second = f"<VOTABLE><INFO name='request_date' value='two'/><RESOURCE><TABLE>{table}</TABLE></RESOURCE></VOTABLE>"
        tampered = f"<VOTABLE><RESOURCE><TABLE>{table.replace('int', 'double', 1)}</TABLE></RESOURCE></VOTABLE>"
        with tempfile.TemporaryDirectory() as directory:
            one = Path(directory) / "one.xml"
            two = Path(directory) / "two.xml"
            one.write_text(first, encoding="utf-8")
            two.write_text(second, encoding="utf-8")
            tampered_path = Path(directory) / "tampered.xml"
            tampered_path.write_text(tampered, encoding="utf-8")
            self.assertEqual(
                igaps_catalog_validation.canonical_votable_table_sha256(one),
                igaps_catalog_validation.canonical_votable_table_sha256(two),
            )
            self.assertNotEqual(
                igaps_catalog_validation.canonical_votable_table_sha256(one),
                igaps_catalog_validation.canonical_votable_table_sha256(tampered_path),
            )


    def test_igaps_cache_only_checksum_mismatch_preserves_cache(self):
        import tempfile

        xml = "<VOTABLE><RESOURCE><TABLE><FIELD name='x' datatype='int'/><DATA><TABLEDATA><TR><TD>1</TD></TR></TABLEDATA></DATA></TABLE></RESOURCE></VOTABLE>"
        with tempfile.TemporaryDirectory() as directory:
            cache_dir = Path(directory)
            path = cache_dir / igaps_catalog_validation.query_catalog_cache_name(10.0, 20.0, 0.1)
            path.write_text(xml, encoding="utf-8")
            with self.assertRaises(RuntimeError):
                igaps_catalog_validation.query_catalog(
                    10.0, 20.0, 0.1, cache_dir, cache_only=True, expected_sha256="0" * 64
                )
            self.assertTrue(path.exists())

    def test_igaps_weighted_mean_uses_inverse_variance(self):
        value, error = igaps_catalog_validation.weighted_mean([21.0, 22.0], [0.1, 0.5])
        self.assertAlmostEqual(value, 21.038461538461537)
        self.assertAlmostEqual(error, 0.09805806760209324)

    def test_igaps_posterior_cloud_note_distinguishes_inside_and_outside(self):
        outside_note, outside_within, outside_fraction = igaps_catalog_validation.posterior_cloud_note(
            1.5, [0.1, 0.2, 0.3]
        )
        self.assertFalse(outside_within)
        self.assertEqual(outside_fraction, 0.0)
        self.assertIn("does not include", outside_note)

        inside_note, inside_within, inside_fraction = igaps_catalog_validation.posterior_cloud_note(
            0.2, [0.1, 0.2, 0.3, 0.4]
        )
        self.assertTrue(inside_within)
        self.assertEqual(inside_fraction, 0.75)
        self.assertIn("lies within", inside_note)

    def test_paper_summary_rejects_recentered_population_control(self):
        reference = {"catalog_query": {"center_ra_deg": 75.25, "center_dec_deg": 38.66}}
        matching = {"catalog_query": {"center_ra_deg": 75.25, "center_dec_deg": 38.66}}
        paper_level_summary.require_matching_catalog_centers(matching, reference)
        shifted = {"catalog_query": {"center_ra_deg": 75.251, "center_dec_deg": 38.66}}
        with self.assertRaisesRegex(ValueError, "does not match"):
            paper_level_summary.require_matching_catalog_centers(shifted, reference)

    def test_igaps_population_control_density_uses_one_sided_upper_count(self):
        control = igaps_population_control.density_control(0, 1000.0, 1.0)
        self.assertEqual(control["background_count"], 0)
        self.assertAlmostEqual(control["surface_density_upper95_per_arcsec2"], 0.0029957322735539895)
        self.assertAlmostEqual(control["poisson_upper_at_observed_separation"], 0.009367222162698141)

    def test_igaps_broad_duplicate_requires_uniform_detection_frames(self):
        from astropy.table import Table

        data = {
            "DetIDrU": ["1083939-4-1"],
            "DetIDrU2": ["1083942-2-2"],
            "DetIDg": ["1083941-4-3"],
            "DetIDg2": ["1083944-2-4"],
            "errBits": [0.0],
            "ErrBits2": [0.0],
            "Class": [-1.0],
        }
        for column in igaps_population_control.STATIC_DETECTION_COLUMNS:
            data[column] = [""]
        row = Table(data)[0]
        lookup = {
            (1083939, 4, "r_u"): (1, "A++"),
            (1083942, 2, "r_u"): (1, "A++"),
            (1083941, 4, "g"): (1, "A++"),
            (1083944, 2, "g"): (1, "A++"),
        }
        self.assertTrue(igaps_population_control.broad_nonrecurring_duplicate(row, lookup))
        lookup[(1083944, 2, "g")] = (1, "B")
        self.assertFalse(igaps_population_control.broad_nonrecurring_duplicate(row, lookup))

        same_run_data = dict(data)
        same_run_data["DetIDg2"] = ["1083941-3-4"]
        same_run_row = Table(same_run_data)[0]
        lookup[(1083944, 2, "g")] = (1, "A++")
        lookup[(1083941, 3, "g")] = (1, "A++")
        self.assertFalse(igaps_population_control.broad_nonrecurring_duplicate(same_run_row, lookup))

    def test_igaps_duplicate_coverage_requires_one_common_time_window(self):
        frames = [
            {"run": 1, "midpoint_jd": 0.0},
            {"run": 1, "midpoint_jd": 0.0},
        ]
        grouped = igaps_population_control.collapse_coverages_by_run(frames, [[True], [True]])
        self.assertEqual(len(grouped), 1)

        r_cover = [[True], [True]]
        g_cover = [[True], [True]]
        span = 0.01
        separate = igaps_population_control.simultaneous_duplicate_coverage(
            r_cover, [0.0, 0.009], g_cover, [0.011, 0.020], span
        )
        self.assertFalse(bool(separate[0]))
        common = igaps_population_control.simultaneous_duplicate_coverage(
            r_cover, [0.0, 0.009], g_cover, [0.008, 0.0095], span
        )
        self.assertTrue(bool(common[0]))

    def test_igaps_multi_detection_positions_use_catalog_offsets(self):
        association = {
            "ra_deg": 10.0,
            "dec_deg": 60.0,
            "ru_offset_ra_arcsec": 0.0,
            "ru_offset_dec_arcsec": 0.0,
            "g_offset_ra_arcsec": 0.5,
            "g_offset_dec_arcsec": 0.25,
            "ru2_offset_ra_arcsec": 0.0,
            "ru2_offset_dec_arcsec": 0.0,
            "g2_offset_ra_arcsec": 0.0,
            "g2_offset_dec_arcsec": 0.0,
        }
        rows = [
            {"run": 1083939, "midpoint_jd": 2459000.0},
            {"run": 1083941, "midpoint_jd": 2459000.1},
            {"run": 1083942, "midpoint_jd": 2459000.2},
            {"run": 1083944, "midpoint_jd": 2459000.3},
        ]
        observations = igaps_orbit_consistency.association_detection_observations(
            {"association": association}, rows, projected_ra=True
        )
        g_observation = observations[1]
        self.assertAlmostEqual((g_observation.ra_deg - 10.0) * 3600.0, 1.0, places=5)
        self.assertAlmostEqual((g_observation.dec_deg - 60.0) * 3600.0, 0.25, places=7)
        self.assertFalse(g_observation.measure_rate)

    def test_igaps_orbit_offset_radec_uses_tangent_scaling(self):
        ra, dec = igaps_orbit_consistency.offset_radec(10.0, 60.0, 0.5, 0.25)
        self.assertAlmostEqual((ra - 10.0) * 3600.0, 1.0, places=5)
        self.assertAlmostEqual((dec - 60.0) * 3600.0, 0.25, places=7)

    def test_igaps_exposure_midpoint_uses_tdb_orbit_timescale(self):
        from astropy.time import Time
        import astropy.units as u

        utstart = "2014-08-30T05:22:11.7"
        exptime = 30.07
        expected_utc = Time(utstart, format="isot", scale="utc") + exptime / 2.0 * u.s
        jd = igaps_archive_probe.exposure_midpoint_tdb_jd(utstart, exptime)
        offset_seconds = (jd - expected_utc.jd) * 86400.0
        self.assertGreater(offset_seconds, 66.0)
        self.assertLess(offset_seconds, 68.5)

    def test_igaps_skipped_photometry_makes_no_detection_claim(self):
        skipped = igaps_archive_probe.audit_conclusion(False)
        measured = igaps_archive_probe.audit_conclusion(True)
        self.assertIn("makes no detection or non-detection claim", skipped)
        self.assertNotIn("does not give a consistent detection", skipped)
        self.assertIn("does not give a consistent detection", measured)

    def test_igaps_ephemeris_uses_int_topocentric_observer(self):
        state = {"jd": 2456899.7, "r_au": [50.0, 0.0, 0.0], "v_au_day": [0.0, 0.0002, 0.0]}
        with mock.patch.object(
            igaps_archive_probe,
            "topocentric_observer_state_ecliptic",
            return_value=(np.zeros(3), np.zeros(3)),
        ) as observer:
            igaps_archive_probe.int_topocentric_ephemeris(state, [2456899.72])
        self.assertEqual(observer.call_count, 1)
        args = observer.call_args.args
        self.assertAlmostEqual(args[0], 2456899.72)
        self.assertEqual(tuple(args[1:]), igaps_archive_probe.INT_COORDINATES)

    def test_igaps_ephemeris_honors_disabled_light_time(self):
        state = {"jd": 2456899.7, "r_au": [50.0, 0.0, 0.0], "v_au_day": [0.0, 0.0002, 0.0]}
        with mock.patch.object(
            igaps_archive_probe,
            "direction_light_time",
            side_effect=AssertionError("light-time solver must not be used"),
        ):
            rows = igaps_archive_probe.int_topocentric_ephemeris(state, [2456899.72], light_time=False)
        self.assertTrue(np.isfinite(rows[0]["ra_deg"]))
        self.assertTrue(np.isfinite(rows[0]["dec_deg"]))

    def test_igaps_unpinned_cache_file_is_not_deleted(self):
        import tempfile

        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "r9999999-1.fits.fz"
            path.write_bytes(b"intact but unpinned")
            with self.assertRaisesRegex(RuntimeError, "no pinned SHA-256"):
                igaps_archive_probe.valid_cache_file(path)
            self.assertTrue(path.exists())

    def test_igaps_invalid_cache_file_is_discarded_for_retry(self):
        import tempfile

        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "igaps-images.sqlite"
            path.write_bytes(b"corrupt")
            self.assertFalse(igaps_archive_probe.valid_cache_file(path))
            self.assertFalse(path.exists())

    def test_igaps_archive_integrity_rejects_modified_metadata(self):
        import tempfile

        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "igaps-images.sqlite"
            path.write_bytes(b"modified")
            with self.assertRaisesRegex(RuntimeError, "SHA-256 mismatch"):
                igaps_archive_probe.verify_archive_file(path)

    def test_igaps_sky_offset_pixels_uses_local_wcs_rotation(self):
        from astropy.wcs import WCS

        wcs = WCS(naxis=2)
        wcs.wcs.crpix = [100.0, 100.0]
        wcs.wcs.crval = [75.0, 38.0]
        scale = igaps_archive_probe.PIXEL_SCALE_ARCSEC / 3600.0
        wcs.wcs.cd = scale * np.array([[1.0, 0.0], [0.0, 1.0]])
        wcs.wcs.ctype = ["RA---TAN", "DEC--TAN"]
        x, y = wcs.all_world2pix([[75.01, 38.0]], 0)[0]
        dx, dy = igaps_archive_probe.sky_offset_pixels(wcs, x, y, 1.0, 0.0)
        self.assertAlmostEqual(dx, 1.0 / igaps_archive_probe.PIXEL_SCALE_ARCSEC, places=2)
        self.assertAlmostEqual(dy, 0.0, places=2)

    def test_subset_indices_keep_repeat_exposures_on_same_night_together(self):
        jds = [2461255.95, 2461256.05, 2461256.95, 2461257.05, 2461257.95]
        first = ztf_subset_validation.subset_indices(5, "first-half", jds=jds)
        second = ztf_subset_validation.subset_indices(5, "second-half", jds=jds)
        odd = ztf_subset_validation.subset_indices(5, "odd-nights", jds=jds)
        even = ztf_subset_validation.subset_indices(5, "even-nights", jds=jds)
        night = lambda indices: {ztf_extended_archive.palomar_night_key(jds[index]) for index in indices}
        self.assertFalse(night(first) & night(second))
        self.assertFalse(night(odd) & night(even))
        self.assertEqual(sorted(odd + even), [0, 1, 2, 3, 4])

    def test_read_aligned_cutout_resamples_rotated_wcs_to_common_frame(self):
        import tempfile
        from astropy.io import fits
        from astropy.wcs import WCS

        wcs = WCS(naxis=2)
        wcs.wcs.crpix = [16.0, 16.0]
        wcs.wcs.crval = [80.0, 39.0]
        wcs.wcs.cd = np.array([[-0.00028, 1.0e-5], [-1.0e-5, -0.00028]])
        wcs.wcs.ctype = ["RA---TAN", "DEC--TAN"]
        image = np.zeros((31, 31))
        image[15, 15] = 100.0
        image[10, 22] = 200.0
        with tempfile.NamedTemporaryFile(suffix=".fits") as handle:
            fits.writeto(handle.name, image, wcs.to_header(), overwrite=True)
            aligned, meta = ztf_validate.read_aligned_cutout(handle.name, 80.0, 39.0, (21, 21))
        peak = np.unravel_index(np.nanargmax(aligned), aligned.shape)
        offcenter_ra, offcenter_dec = wcs.pixel_to_world_values(22, 10)
        world = np.array([
            (offcenter_ra - 80.0) * np.cos(np.radians(39.0)),
            offcenter_dec - 39.0,
        ])
        expected_dx, expected_dy = np.linalg.inv(ztf_validate.ZTF_OUTPUT_CD_DEG_PIXEL) @ world
        self.assertLess(abs(peak[0] - (10.0 + expected_dy)), 0.5)
        self.assertLess(abs(peak[1] - (10.0 + expected_dx)), 0.5)
        self.assertTrue(meta["resampled_to_common_tangent_frame"])

    def test_row_cd_inverse_uses_exposure_specific_matrix(self):
        row = {"cd11": -0.00028, "cd12": 1.0e-5, "cd21": -1.0e-5, "cd22": -0.00028}
        specific = ztf_posterior_scan.row_cd_inverse(row)
        fallback = ztf_posterior_scan.row_cd_inverse({})
        self.assertFalse(np.allclose(specific, fallback))
        recovered = np.linalg.inv(specific)
        self.assertTrue(np.allclose(recovered[0, 0], row["cd11"], atol=1e-8))
        resampled = dict(row, resampled_to_common_tangent_frame=True)
        self.assertTrue(np.allclose(ztf_posterior_scan.row_cd_inverse(resampled), fallback))

    def test_ztf_subset_indices_are_disjoint_and_ordered(self):
        from ztf_subset_validation import subset_indices

        first = subset_indices(11, "first-half")
        second = subset_indices(11, "second-half")
        odd = subset_indices(11, "odd-nights")
        even = subset_indices(11, "even-nights")
        self.assertEqual(first + second, list(range(11)))
        self.assertEqual(sorted(odd + even), list(range(11)))
        self.assertFalse(set(odd) & set(even))

    def test_jpl_identification_rows_and_signed_offsets(self):
        payload = {
            "fields_second": ["Object name", "Dist. from center Norm (\")", "RA rate (\"/h)"],
            "data_second_pass": [["(2010 WD81)", ".1329", "6.479E-01"]],
        }
        rows = jpl_smallbody_identification.record_rows(payload)
        self.assertEqual(rows[0]["Object name"], "(2010 WD81)")
        self.assertAlmostEqual(jpl_smallbody_identification.parse_number("-.098"), -0.098)
        self.assertAlmostEqual(jpl_smallbody_identification.parse_number(".123"), 0.123)
        self.assertAlmostEqual(jpl_smallbody_identification.parse_number(rows[0]["RA rate (\"/h)"]), 0.6479)

    def test_jpl_identification_cache_roundtrip(self):
        import json
        import tempfile

        payload = {"n_second_pass": 1, "data_second_pass": []}
        with tempfile.TemporaryDirectory() as directory:
            params = {"mpc-code": "950", "obs-time": "2014-08-30_05:22:26"}
            path = Path(directory) / ("jpl-sb-ident-" + jpl_smallbody_identification.cache_name(params))
            path.write_text(json.dumps(payload), encoding="utf-8")
            loaded, source = jpl_smallbody_identification.query_identification(params, directory, cache_only=True)
        self.assertEqual(source, "cache")
        self.assertEqual(loaded, payload)

    def test_jpl_identity_requires_close_2010wd81_match(self):
        self.assertFalse(jpl_smallbody_identification.identification_confirmed(None))
        self.assertFalse(jpl_smallbody_identification.identification_confirmed({
            "name": "(other)",
            "offset_from_query_center_arcsec": 0.1,
        }))
        self.assertTrue(jpl_smallbody_identification.identification_confirmed({
            "name": "(2010 WD81)",
            "offset_from_query_center_arcsec": 0.1,
        }))

    def test_paper_summary_tolerates_negative_jpl_audit(self):
        import paper_level_summary

        summary = paper_level_summary.jpl_identity_summary({"best_match": None})
        self.assertFalse(summary["identity_confirmed"])
        self.assertIsNone(summary["name"])
        nonmatching = paper_level_summary.jpl_identity_summary({
            "identity_confirmed": False,
            "best_match": {"name": "(other)", "offset_from_query_center_arcsec": 0.1},
        })
        self.assertFalse(nonmatching["identity_confirmed"])
        self.assertEqual(nonmatching["name"], "(other)")

    def test_mpec_observation_parser_reads_ground_line(self):
        line = "     K10W81D FC2014 08 30.22388305 01 00.126+38 39 43.30         21.50rVEX162950"
        row = mpec_crosscheck.parse_observation_line(line)
        self.assertEqual(row["station"], "950")
        self.assertEqual(row["date_utc"], "2014-08-30")
        self.assertAlmostEqual(row["ra_deg"], 75.250525)
        self.assertAlmostEqual(row["dec_deg"], 38.66202777777777)
        self.assertEqual(row["magnitude"], 21.5)
        self.assertEqual(row["band"], "r")

    def test_mpec_observation_parser_skips_spacecraft_offset_line(self):
        line = "     K10W81D 2s2019 12 03.4359631 + 3470.7    +390553.2   +14780.4      EX162C57"
        self.assertIsNone(mpec_crosscheck.parse_observation_line(line))

    def test_ps1_tap_lowercase_header_is_normalized(self):
        text = "objid,detectid,filterid,obstime,ra,dec,raerr,decerr,zp,psfflux,psffluxerr,psfqfperfect,psfchisq,infoflag2\n1,2,3,55500.1,71.0,38.6,0.05,0.05,0,1e-6,1e-7,0.9,1.0,0\n"
        rows = ps1_extended_validation.parse_tap_detections(text)
        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0]["objID"], "1")
        self.assertEqual(rows[0]["filter"], 3)
        self.assertAlmostEqual(rows[0]["ra"], 71.0)

    def test_ps1_relaxed_pair_tier_accepts_marginal_rate_noise(self):
        result = {
            "high_quality_pair": True,
            "direction_dot": 0.71,
            "rate_ratio": 0.46,
            "rate_chi2": 10.8,
            "residual_arcsec": 6.4,
        }
        self.assertTrue(ps1_extended_validation.relaxed_pair_accepted(result, 60.0))
        result["rate_chi2"] = 20.0
        self.assertFalse(ps1_extended_validation.relaxed_pair_accepted(result, 60.0))

    def test_ps1_extended_priority_prefers_orbit_residual_over_pair_float_noise(self):
        base_track = {
            "detections": [{}, {}],
            "baseline_days": 0.01,
            "rms_arcsec": 1e-10,
        }
        close = {
            "well_sampled_track": False,
            "track": {**base_track, "rms_arcsec": 1e-10},
            "residual_arcsec": 1.0,
            "direction_dot": 0.9,
            "rate_ratio": 1.0,
            "rate_chi2": 1.0,
        }
        far = {
            "well_sampled_track": False,
            "track": {**base_track, "rms_arcsec": 1e-12},
            "residual_arcsec": 50.0,
            "direction_dot": 1.0,
            "rate_ratio": 1.0,
            "rate_chi2": 0.1,
        }
        self.assertGreater(ps1_extended_validation.extended_track_priority(close), ps1_extended_validation.extended_track_priority(far))

    def test_ps1_extended_orbit_refit_selects_close_tracks_by_date(self):
        scan = {
            "accepted_tracks": [
                {"residual_arcsec": 5.0, "track": {"center_mjd": 55517.5}},
                {"residual_arcsec": 50.0, "track": {"center_mjd": 55518.5}},
            ]
        }
        selected = ps1_extended_orbit_refit.select_extension_tracks(scan, 20.0)
        self.assertEqual(len(selected), 1)
        self.assertEqual(selected[0][0], "2010-11-17")

    def test_ps1_extended_orbit_refit_can_require_strong_tracks(self):
        scan = {
            "accepted_tracks": [
                {"residual_arcsec": 5.0, "strong_accepted": False, "track": {"center_mjd": 55517.5}},
                {"residual_arcsec": 6.0, "strong_accepted": True, "track": {"center_mjd": 55518.5}},
            ]
        }
        selected = ps1_extended_orbit_refit.select_extension_tracks(scan, 20.0, require_strong=True)
        self.assertEqual(len(selected), 1)
        self.assertEqual(selected[0][0], "2010-11-18")

    def test_ps1_detection_crosscheck_selects_only_refit_input_dates(self):
        scan = {
            "accepted_tracks": [
                {"residual_arcsec": 5.0, "track": {"center_mjd": 55517.5}},
                {"residual_arcsec": 5.0, "track": {"center_mjd": 55518.5}},
            ]
        }
        refit = {
            "input_observations": [
                {"label": "ps1-anchor-2010-11-17"},
                {"label": "s19"},
            ]
        }
        selected = ps1_detection_orbit_crosscheck.target_tracks(scan, refit)
        self.assertEqual(len(selected), 1)
        self.assertEqual(selected[0][0], "2010-11-17")

    def test_ps1_detection_observation_is_position_only_with_catalog_sigma(self):
        detection = {"detectID": "1", "mjd": 55517.5, "ra": 10.0, "dec": 20.0}
        row = {
            "jd": 2455518.0,
            "ra_err": 0.05,
            "dec_err": 0.04,
        }
        observation = ps1_detection_orbit_crosscheck.detection_observation("2010-11-17", detection, row)
        self.assertFalse(observation.measure_rate)
        self.assertAlmostEqual(observation.position_sigma_arcsec, 0.05)
        self.assertIsNotNone(observation.observer_position_ecliptic_au)
        self.assertEqual(observation.dra_deg_day, 0.0)

    def test_ps1_detection_position_sigma_rejects_invalid_inputs(self):
        row = {"ra_err": 0.05, "dec_err": 0.05}
        with self.assertRaisesRegex(ValueError, "positive"):
            ps1_detection_orbit_crosscheck.detection_position_sigma(row, error_scale=0.0)
        with self.assertRaisesRegex(ValueError, "positive"):
            ps1_detection_orbit_crosscheck.detection_position_sigma({"ra_err": -999.0, "dec_err": 0.05})
        with self.assertRaisesRegex(ValueError, "nonnegative"):
            ps1_detection_orbit_crosscheck.detection_position_sigma(row, error_floor_arcsec=-0.1)

    def test_ps1_detection_summary_separates_detection_chi2(self):
        observation = ps1_detection_orbit_crosscheck.detection_observation(
            "2010-11-17",
            {"detectID": "1", "mjd": 55517.5, "ra": 10.0, "dec": 20.0},
            {"jd": 2455518.0, "ra_err": 0.05, "dec_err": 0.05},
        )
        fit = {
            "chi2": 5.0,
            "dof": 1,
            "elements": {},
            "state_vector": {},
            "optimizer": {"success": True, "message": "", "evaluations": 1},
            "epochs": [{"label": observation.label, "position_residual_arcsec": [0.1, 0.0]}],
        }
        summary = ps1_detection_orbit_crosscheck.summarize_fit(fit, [observation])
        self.assertEqual(summary["detection_chi2"], 4.0)
        self.assertEqual(summary["non_detection_chi2"], 1.0)
        self.assertEqual(summary["detection_measurement_count"], 2)

    def test_ps1_detection_multistart_states_are_deterministic_and_perturbed(self):
        initial = {"jd": 2450000.5, "r_au": [1.0, 2.0, 3.0], "v_au_day": [0.1, 0.2, 0.3]}
        covariance = np.eye(6) * 1e-8
        first = ps1_detection_orbit_crosscheck.multistart_initial_states(initial, covariance, 2, seed=24)
        second = ps1_detection_orbit_crosscheck.multistart_initial_states(initial, covariance, 2, seed=24)
        self.assertEqual(len(first), 2)
        np.testing.assert_allclose(first[0]["r_au"], second[0]["r_au"])
        self.assertEqual(first[0]["jd"], initial["jd"])
        self.assertFalse(np.allclose(first[0]["r_au"], initial["r_au"]))

    def test_strong_refit_scan_posterior_payload_is_least_squares_only(self):
        fit = {
            "initial_state_ecliptic": {"jd": 2450000.5},
            "state_vector": {"r_au": [1.0, 2.0, 3.0], "v_au_day": [0.1, 0.2, 0.3]},
        }
        payload = ps1_extended_orbit_refit.least_squares_scan_posterior_payload(fit, [])
        self.assertEqual(payload["planetary_state_posterior"]["thinned_state_samples"], [])
        self.assertEqual(payload["planetary_state_posterior"]["best_state_vector"]["r_au"], [1.0, 2.0, 3.0])
        self.assertIs(payload["planetary_state_least_squares"], fit)

    def test_sensitivity_modes_do_not_overwrite_baseline_default_outputs(self):
        self.assertEqual(
            ps1_extended_orbit_refit.default_output_path(require_strong=True),
            Path("ps1-extended-orbit-refit-strong-metrics.json"),
        )
        self.assertEqual(
            ps1_extended_orbit_refit.default_output_path(require_strong=False),
            Path("ps1-extended-orbit-refit-metrics.json"),
        )
        self.assertEqual(
            joint_state_posterior.default_output_path(Path("ps1-extended-orbit-refit-metrics.json")),
            Path("orbit-state-posterior-joint-extendedps1-imagelevel.json"),
        )
        self.assertEqual(
            joint_state_posterior.default_output_path(),
            Path("orbit-state-posterior-joint-exact-final.json"),
        )

    def test_seeded_ensemble_sampler_reuses_seed_for_proposal_rng(self):
        first = orbit_state_posterior.seeded_ensemble_sampler(4, 2, 123)
        second = orbit_state_posterior.seeded_ensemble_sampler(4, 2, 123)
        different = orbit_state_posterior.seeded_ensemble_sampler(4, 2, 124)
        np.testing.assert_array_equal(first.random_state[1], second.random_state[1])
        self.assertFalse(np.array_equal(first.random_state[1], different.random_state[1]))

    def test_wide_seeded_ensemble_sampler_preserves_small_seed_compatibility(self):
        small = orbit_state_posterior.seeded_ensemble_sampler(4, 2, 123)
        np.testing.assert_array_equal(small.random_state[1], np.random.RandomState(123).get_state()[1])
        wide = orbit_state_posterior.seeded_ensemble_sampler(4, 2, 2**32 + 123)
        wide_repeat = orbit_state_posterior.seeded_ensemble_sampler(4, 2, 2**32 + 123)
        different_wide = orbit_state_posterior.seeded_ensemble_sampler(4, 2, 2**32 + 124)
        np.testing.assert_array_equal(wide.random_state[1], wide_repeat.random_state[1])
        self.assertFalse(np.array_equal(wide.random_state[1], different_wide.random_state[1]))

    def test_sampler_checkpoint_records_chain_state_and_rng(self):
        sampler = orbit_state_posterior.emcee.EnsembleSampler(
            4, 2, lambda row: -0.5 * float(np.sum(row * row))
        )
        sampler.random_state = orbit_state_posterior.proposal_random_state(9)
        initial = np.array([[0.1, 0.2], [0.2, 0.1], [-0.1, 0.1], [0.1, -0.1]])
        with tempfile.TemporaryDirectory() as tmp:
            checkpoint = Path(tmp) / "chain-checkpoint.npz"
            orbit_state_posterior.run_sampler_mcmc(
                sampler, initial, 6, checkpoint_path=checkpoint, checkpoint_interval=4
            )
            data = np.load(checkpoint)
        self.assertEqual(int(data["iteration"][0]), 6)
        self.assertEqual(data["chain"].shape, (6, 4, 2))
        self.assertEqual(data["log_prob"].shape, (6, 4))
        np.testing.assert_array_equal(data["last_coords"], data["chain"][-1])
        self.assertEqual(str(data["rng_name"][0]), "MT19937")
        self.assertEqual(data["accepted"].shape, (4,))
        self.assertGreater(float(data["runtime_seconds"][0]), 0.0)

    def test_sampler_checkpoint_resume_reproduces_continuous_chain(self):
        def log_probability(row):
            return -0.5 * float(np.sum(row * row))

        initial = np.array([[0.1, 0.2], [0.2, 0.1], [-0.1, 0.1], [0.1, -0.1]])

        def new_sampler():
            sampler = orbit_state_posterior.emcee.EnsembleSampler(4, 2, log_probability)
            sampler.random_state = orbit_state_posterior.proposal_random_state(9)
            return sampler

        reference_sampler = new_sampler()
        reference_chain, reference_log_prob, reference_metadata = orbit_state_posterior.run_sampler_mcmc(
            reference_sampler, initial, 6
        )
        with tempfile.TemporaryDirectory() as tmp:
            checkpoint = Path(tmp) / "chain-checkpoint.npz"
            first_sampler = new_sampler()
            orbit_state_posterior.run_sampler_mcmc(
                first_sampler, initial, 4, checkpoint_path=checkpoint, checkpoint_interval=4
            )
            resumed_sampler = new_sampler()
            resumed_chain, resumed_log_prob, resumed_metadata = orbit_state_posterior.run_sampler_mcmc(
                resumed_sampler, None, 6,
                checkpoint_path=checkpoint, checkpoint_interval=2, resume=True,
            )
        np.testing.assert_array_equal(resumed_chain, reference_chain)
        np.testing.assert_array_equal(resumed_log_prob, reference_log_prob)
        np.testing.assert_array_equal(resumed_metadata["accepted_counts"], reference_metadata["accepted_counts"])

    def test_sampler_checkpoint_rejects_mismatched_posterior_key(self):
        def log_probability(row):
            return -0.5 * float(np.sum(row * row))

        initial = np.array([[0.1, 0.2], [0.2, 0.1], [-0.1, 0.1], [0.1, -0.1]])
        with tempfile.TemporaryDirectory() as tmp:
            checkpoint = Path(tmp) / "chain-checkpoint.npz"
            sampler = orbit_state_posterior.emcee.EnsembleSampler(4, 2, log_probability)
            sampler.random_state = orbit_state_posterior.proposal_random_state(9)
            orbit_state_posterior.run_sampler_mcmc(
                sampler, initial, 4, checkpoint_path=checkpoint,
                checkpoint_interval=4, checkpoint_key="model-a",
            )
            resumed_sampler = orbit_state_posterior.emcee.EnsembleSampler(4, 2, log_probability)
            resumed_sampler.random_state = orbit_state_posterior.proposal_random_state(9)
            with self.assertRaisesRegex(ValueError, "different posterior inputs"):
                orbit_state_posterior.run_sampler_mcmc(
                    resumed_sampler, None, 4, checkpoint_path=checkpoint,
                    checkpoint_interval=2, resume=True, checkpoint_key="model-b",
                )

    def test_posterior_checkpoint_key_tracks_observations_and_prior_bounds(self):
        observation_a = orbit_fit.SkyObservation("a", 2459000.0, 10.0, 20.0, 0.01, -0.02)
        observation_b = orbit_fit.SkyObservation("b", 2459001.0, 10.1, 20.1, 0.01, -0.02)
        center = np.zeros(6)
        key = orbit_state_posterior.posterior_checkpoint_key(
            [observation_b, observation_a], 2458800.0, center, 16, 8.0, 5e-4, 0.03, 2e-5
        )
        reordered = orbit_state_posterior.posterior_checkpoint_key(
            [observation_a, observation_b], 2458800.0, center, 16, 8.0, 5e-4, 0.03, 2e-5
        )
        changed_width = orbit_state_posterior.posterior_checkpoint_key(
            [observation_a, observation_b], 2458800.0, center, 16, 8.0, 5e-4, 0.04, 2e-5
        )
        self.assertEqual(key, reordered)
        self.assertNotEqual(key, changed_width)

    def test_completed_checkpoint_resume_returns_saved_chain(self):
        def log_probability(row):
            return -0.5 * float(np.sum(row * row))

        initial = np.array([[0.1, 0.2], [0.2, 0.1], [-0.1, 0.1], [0.1, -0.1]])
        with tempfile.TemporaryDirectory() as tmp:
            checkpoint = Path(tmp) / "chain-checkpoint.npz"
            sampler = orbit_state_posterior.emcee.EnsembleSampler(4, 2, log_probability)
            sampler.random_state = orbit_state_posterior.proposal_random_state(9)
            chain, log_prob, _ = orbit_state_posterior.run_sampler_mcmc(
                sampler, initial, 4, checkpoint_path=checkpoint, checkpoint_interval=4
            )
            resumed_sampler = orbit_state_posterior.emcee.EnsembleSampler(4, 2, log_probability)
            resumed_sampler.random_state = orbit_state_posterior.proposal_random_state(9)
            resumed_chain, resumed_log_prob, _ = orbit_state_posterior.run_sampler_mcmc(
                resumed_sampler, None, 4,
                checkpoint_path=checkpoint, checkpoint_interval=2, resume=True,
            )
        np.testing.assert_array_equal(resumed_chain, chain)
        np.testing.assert_array_equal(resumed_log_prob, log_prob)

    def test_vectorized_planetary_acceleration_matches_direct_sum(self):
        rng = np.random.default_rng(7)
        times = np.array([100.0, 101.0, 102.0])
        positions = rng.normal(scale=30.0, size=(3, 8, 3)) + np.array([20.0, 0.0, 0.0])
        r = rng.normal(scale=40.0, size=3) + np.array([50.0, 1.0, 2.0])
        jd = 101.3
        step = float(times[1] - times[0])
        coordinate = (jd - float(times[0])) / step
        lower = int(np.floor(coordinate))
        fraction = float(coordinate - lower)
        planet_positions = (1.0 - fraction) * positions[lower] + fraction * positions[lower + 1]
        expected = np.zeros(3)
        for mu, planet_position in zip(orbit_fit.PLANET_MU_VECTOR, planet_positions):
            displacement = r - planet_position
            expected += -mu * displacement / np.linalg.norm(displacement) ** 3
            expected += -mu * planet_position / np.linalg.norm(planet_position) ** 3
        actual = orbit_fit.planetary_acceleration(r, jd, (times, positions))
        np.testing.assert_allclose(actual, expected, rtol=1e-12, atol=1e-15)

    def test_split_rhat_detects_walker_mean_offsets(self):
        rng = np.random.default_rng(4)
        stationary = rng.normal(size=(100, 4))
        offset = stationary + np.array([0.0, 0.0, 2.0, 2.0])
        stationary_rhat = orbit_state_posterior.split_rhat_1d(
            orbit_state_posterior.rank_normalized(stationary)
        )
        offset_rhat = orbit_state_posterior.split_rhat_1d(
            orbit_state_posterior.rank_normalized(offset)
        )
        self.assertLess(stationary_rhat, 1.1)
        self.assertGreater(offset_rhat, stationary_rhat + 0.1)

    def test_metropolis_chain_is_seed_reproducible(self):
        def log_probability(row):
            return -0.5 * float((row[0] - 1.0) ** 2 / 0.25)

        chol = np.array([[0.2]])
        first = independent_posterior_convergence.metropolis_chain(
            log_probability, np.array([0.0]), chol, 500, 123
        )
        repeat = independent_posterior_convergence.metropolis_chain(
            log_probability, np.array([0.0]), chol, 500, 123
        )
        different = independent_posterior_convergence.metropolis_chain(
            log_probability, np.array([0.0]), chol, 500, 124
        )
        np.testing.assert_array_equal(first[0], repeat[0])
        np.testing.assert_array_equal(first[1], repeat[1])
        self.assertEqual(first[2], repeat[2])
        self.assertFalse(np.array_equal(first[0], different[0]))
        self.assertGreater(first[2], 0)
        self.assertLess(first[2], 500)

    def test_independence_metropolis_accepts_exact_target_proposal(self):
        covariance = np.array([[0.04, 0.01], [0.01, 0.09]])
        chol = np.linalg.cholesky(covariance)
        inverse = np.linalg.inv(covariance)

        def log_probability(row):
            delta = np.asarray(row) - np.array([1.0, -2.0])
            return -0.5 * float(delta @ inverse @ delta)

        chain, log_prob, accepted = independent_posterior_convergence.independence_metropolis_chain(
            log_probability,
            np.array([1.0, -2.0]),
            np.array([1.0, -2.0]),
            chol,
            200,
            123,
        )
        repeat_chain, repeat_log_prob, repeat_accepted = independent_posterior_convergence.independence_metropolis_chain(
            log_probability,
            np.array([1.0, -2.0]),
            np.array([1.0, -2.0]),
            chol,
            200,
            123,
        )
        self.assertEqual(accepted, 200)
        self.assertEqual(repeat_accepted, accepted)
        np.testing.assert_array_equal(chain, repeat_chain)
        np.testing.assert_array_equal(log_prob, repeat_log_prob)

    def test_production_observation_input_matching_canonicalizes_order(self):
        from types import SimpleNamespace

        observations = [
            SimpleNamespace(label="b", jd=2.0, ra_deg=2.0),
            SimpleNamespace(label="a", jd=1.0, ra_deg=1.0),
        ]
        stored = [
            {"label": "a", "jd": 1.0, "ra_deg": 1.0},
            {"label": "b", "jd": 2.0, "ra_deg": 2.0},
        ]
        self.assertTrue(independent_posterior_convergence.observation_inputs_match(observations, stored))
        stored[0]["ra_deg"] = 1.1
        self.assertFalse(independent_posterior_convergence.observation_inputs_match(observations, stored))

    def test_default_independent_output_is_kernel_specific(self):
        self.assertEqual(
            independent_posterior_convergence.default_output_path("independence"),
            Path("independent-posterior-convergence-metrics.json"),
        )
        self.assertEqual(
            independent_posterior_convergence.default_output_path("random-walk"),
            Path("independent-posterior-convergence-randomwalk-metrics.json"),
        )

    def test_stratified_thinning_represents_every_chain(self):
        indices = independent_posterior_convergence.stratified_thin_indices(9990, 8, 1000)
        counts = np.bincount(indices % 8, minlength=8)
        np.testing.assert_array_equal(counts, np.full(8, 125))
        self.assertEqual(len(np.unique(indices)), len(indices))
        self.assertTrue(np.all(np.diff(indices) > 0))

    def test_covariance_comparison_is_zero_for_identical_samples(self):
        rng = np.random.default_rng(5)
        samples = rng.multivariate_normal([0.0, 1.0], [[1.0, 0.3], [0.3, 2.0]], size=200)
        comparison = independent_posterior_convergence.covariance_comparison(samples, samples)
        self.assertAlmostEqual(comparison["relative_covariance_frobenius_error"], 0.0)
        self.assertAlmostEqual(comparison["max_abs_correlation_delta"], 0.0)

    def test_independent_convergence_rejects_invalid_chain_layout(self):
        with self.assertRaisesRegex(ValueError, "at least two"):
            independent_posterior_convergence.run_independent_convergence(
                [], {"jd": 2458800.0}, np.zeros(6), np.eye(6), chains=1, steps=10, burn=5
            )
        with self.assertRaisesRegex(ValueError, "burn must be smaller"):
            independent_posterior_convergence.run_independent_convergence(
                [], {"jd": 2458800.0}, np.zeros(6), np.eye(6), chains=2, steps=10, burn=10
            )

    def test_orbital_summary_comparison_includes_width_ratios(self):
        candidate = {
            "semimajor_axis_au": {
                "median": 62.7,
                "sigma68_low": 0.018,
                "sigma68_high": 0.022,
            }
        }
        reference = {
            "semimajor_axis_au": {
                "median": 62.68,
                "sigma68_low": 0.019,
                "sigma68_high": 0.021,
            }
        }
        row = independent_posterior_convergence.compare_orbital_summaries(candidate, reference)["semimajor_axis_au"]
        self.assertAlmostEqual(row["median_delta"], 0.02)
        self.assertAlmostEqual(row["sigma68_ratio"], 1.0)
        self.assertAlmostEqual(row["abs_delta_over_reference_sigma68"], 1.0)

    def test_overdispersed_initial_states_are_finite_and_reproducible(self):
        center = np.zeros(2)
        covariance = np.eye(2) * 0.01
        lower = np.array([-1.0, -1.0])
        upper = np.array([1.0, 1.0])

        def log_probability(row):
            return -0.5 * float(np.sum(row * row) / 0.01)

        states, attempts = independent_posterior_convergence.overdispersed_initial_states(
            center, covariance, 9.0, 4, 99, lower, upper, log_probability
        )
        repeat, repeat_attempts = independent_posterior_convergence.overdispersed_initial_states(
            center, covariance, 9.0, 4, 99, lower, upper, log_probability
        )
        self.assertEqual(states.shape, (4, 2))
        self.assertEqual(attempts, repeat_attempts)
        np.testing.assert_array_equal(states, repeat)
        self.assertTrue(np.all(states >= lower))
        self.assertTrue(np.all(states <= upper))
        self.assertTrue(all(np.isfinite(log_probability(row)) for row in states))

    def test_odd_length_split_rhat_drops_midpoint_not_final_step(self):
        rng = np.random.default_rng(11)
        values = rng.normal(size=(101, 4))
        half = len(values) // 2
        split = np.concatenate([values[:half], values[len(values) - half:]], axis=1)
        chain_means = np.mean(split, axis=0)
        chain_variances = np.var(split, axis=0, ddof=1)
        within = float(np.mean(chain_variances))
        between = float(half * np.var(chain_means, ddof=1))
        marginal_variance = ((half - 1.0) / half) * within + between / half
        expected = float(np.sqrt(marginal_variance / within))
        self.assertAlmostEqual(orbit_state_posterior.split_rhat_1d(values), expected)

    def test_folded_split_rhat_detects_walker_scale_offsets(self):
        rng = np.random.default_rng(4)
        values = np.column_stack([
            rng.normal(scale=scale, size=200)
            for scale in (1.0, 1.0, 0.2, 0.2)
        ])
        entry = orbit_state_posterior.convergence_entry(values)
        self.assertLess(entry["rank_normalized_split_rhat"], 1.01)
        self.assertGreater(entry["folded_split_rhat"], 1.2)

    def test_posterior_sampling_diagnostics_keep_walker_and_step_axes(self):
        chain = np.zeros((4, 2, 6))
        for step in range(4):
            chain[step, 0, 0] = 1.0 + 0.01 * step
            chain[step, 1, 0] = 3.0 + 0.01 * step
        log_prob = np.zeros((4, 2))
        with mock.patch.object(
            orbit_state_posterior,
            "orbit_elements",
            side_effect=lambda r, v: {
                "semimajor_axis_au": float(r[0]),
                "eccentricity": 0.0,
                "inclination_deg": 1.0,
                "perihelion_au": float(r[0]),
                "heliocentric_distance_au": float(r[0]),
            },
        ):
            diagnostics = orbit_state_posterior.sampling_diagnostics_from_chain(chain, log_prob)
        np.testing.assert_allclose([row["semimajor_axis_au"] for row in diagnostics["walker_element_medians"]], [1.015, 3.015])
        np.testing.assert_allclose(
            [row["semimajor_axis_au"] for row in diagnostics["temporal_half_element_medians"]],
            [2.005, 2.025],
        )
        self.assertIn("r_x_au", diagnostics["parameter_convergence"])
        self.assertIn("semimajor_axis_au", diagnostics["orbital_element_convergence"])
        self.assertIn("rank_normalized_split_rhat", diagnostics["parameter_convergence"]["r_x_au"])
        self.assertIn("effective_sample_size", diagnostics["orbital_element_convergence"]["semimajor_axis_au"])
        self.assertFalse(diagnostics["autocorrelation_estimates_reliable"])
        self.assertFalse(diagnostics["passes_reference_convergence_thresholds"])

    def test_posterior_initial_covariance_scales_sample_covariance(self):
        rows = [
            [0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
            [1.0, 2.0, 1.0, 1.0, 2.0, 1.0],
            [2.0, 4.0, 0.5, 2.0, 4.0, 0.5],
        ]
        path = write_temp_json({"planetary_state_posterior": {"thinned_state_samples": rows}})
        covariance = posterior_initial_covariance.covariance_from_posterior(path, scale=1.5)
        np.testing.assert_allclose(covariance[0, 0], 1.5)
        np.testing.assert_allclose(covariance[0, 1], 3.0)
        with self.assertRaisesRegex(ValueError, "positive"):
            posterior_initial_covariance.covariance_from_posterior(path, scale=0.0)

    def test_joint_posterior_uses_extended_refit_observations(self):
        row = {"label": "base", "jd": 2450000.5, "ra_deg": 1.0, "dec_deg": 2.0, "dra_deg_day": 0.0, "ddec_deg_day": 0.0}
        extended_row = {**row, "label": "extension", "jd": 2450001.5}
        validation_path = write_temp_json({
            "input_observations": [row],
            "final_planetary_state_fit": {"initial_state_ecliptic": {"jd": 2450000.5, "r_au": [1, 2, 3], "v_au_day": [0, 0, 0]}},
        })
        extended_path = write_temp_json({
            "input_observations": [row, extended_row],
            "fit": {"initial_state_ecliptic": {"jd": 2450000.5, "r_au": [1, 2, 3], "v_au_day": [0, 0, 0]}},
        })
        _, extended, observations, fit = joint_state_posterior.load_joint_inputs(validation_path, extended_path)
        self.assertIsNotNone(extended)
        self.assertEqual(len(observations), 2)
        self.assertEqual(observations[1].label, "extension")
        self.assertIn("initial_state_ecliptic", fit)

    def test_ps1_orbit_position_only_strips_tess_covariance(self):
        from orbit_fit import SkyObservation
        obs = SkyObservation(
            "tess", 2450000.5, 71.0, 38.0, -0.01, 0.0,
            measurement_covariance=[[0.01, 0.0, 0.0, 0.0], [0.0, 0.04, 0.0, 0.0], [0.0, 0.0, 1.0, 0.0], [0.0, 0.0, 0.0, 1.0]],
        )
        converted = ps1_orbit_sensitivity.position_only(obs)
        self.assertIsNone(converted.measurement_covariance)
        self.assertFalse(converted.measure_rate)
        self.assertAlmostEqual(converted.position_sigma_arcsec, (0.025 ** 0.5))

    def test_ps1_offset_predictor_shifts_position_but_not_motion(self):
        class Base:
            def position(self, jd):
                return 71.0, 38.0, 60.0

            def displacement_arcsec(self, jd0, jd1):
                return 1.0, 2.0

        shifted = ps1_extended_validation.OffsetPredictor(Base(), 36.0, 36.0)
        ra, dec, distance = shifted.position(0.0)
        self.assertAlmostEqual(dec, 38.01)
        self.assertGreater(ra, 71.0)
        self.assertEqual(shifted.displacement_arcsec(0.0, 1.0), (1.0, 2.0))

    def test_ps1_extended_control_summary_counts_low_residuals(self):
        payload = {
            "control_offset_arcsec": {"east": 0.0, "north": 0.0},
            "query": {"scanned_night_count": 2},
            "accepted_track_count_before_dedupe": 3,
            "accepted_tracks": [
                {"residual_arcsec": 5.0, "strong_accepted": True, "well_sampled_track": False},
                {"residual_arcsec": 15.0, "strong_accepted": False, "well_sampled_track": True},
                {"residual_arcsec": 50.0, "strong_accepted": True, "well_sampled_track": False},
            ],
            "post_scan_mpec_recovery": {"matched_date_count": 1, "non_target_accepted_track_count": 2},
        }
        path = write_temp_json(payload)
        summary = ps1_extended_control_summary.summarize(path)
        self.assertEqual(summary["residual_lt_10_arcsec_count"], 1)
        self.assertEqual(summary["residual_lt_20_arcsec_count"], 2)
        self.assertEqual(summary["strong_accepted_count"], 2)

    def test_mpec_int_observer_fields_are_ecliptic_vectors(self):
        fields = mpec_orbit_diagnostic.int_observer_fields(2459000.5)
        self.assertEqual(len(fields["observer_position_ecliptic_au"]), 3)
        self.assertEqual(len(fields["observer_velocity_ecliptic_au_day"]), 3)

    def test_mpec_signed_fixed_width_accepts_space_after_sign(self):
        self.assertAlmostEqual(mpec_orbit_diagnostic.parse_signed_fixed_width("+ 3470.7   "), 3470.7)
        self.assertAlmostEqual(mpec_orbit_diagnostic.parse_signed_fixed_width("- 3770.7   "), -3770.7)

    def test_mpec_official_kepler_state_matches_reference_vector(self):
        r, v = mpec_orbit_diagnostic.official_mpec_state()
        self.assertTrue(np.allclose(r, [3.31760298, 53.30630688, 14.33808035], atol=2e-6))
        self.assertTrue(np.allclose(v, [-0.00224698, -0.0008353, -0.000524], atol=2e-7))


def write_temp_json(payload):
    import json
    import tempfile

    handle, name = tempfile.mkstemp(suffix=".json")
    Path(name).write_text(json.dumps(payload), encoding="utf-8")
    return Path(name)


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

    def test_mask_track_region_blanks_candidate_not_offset_copy(self):
        from ztf_injection_recovery import mask_track_region

        cube = np.ones((1, 21, 21))
        masked = mask_track_region(cube, [0.0], [0.0], radius=2.0)
        self.assertFalse(np.isfinite(masked[0, 10, 10]))
        self.assertTrue(np.isfinite(masked[0, 10, 17]))


if __name__ == "__main__":
    unittest.main()
