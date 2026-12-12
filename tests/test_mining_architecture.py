import hashlib
import json
import tempfile
import unittest
import unittest.mock
import sys
import zipfile
from pathlib import Path

EXPERIMENT = Path(__file__).resolve().parents[1] / "experiments" / "tess-tno2-sector19"
sys.path.insert(0, str(EXPERIMENT))

import chain_truth_scoring
import production_chain_validation
import ztf_validate

from astro_discovery.mining import build_plan, load_config
from astro_discovery.mining.archive import ARCHIVE_INDEX_SCHEMA, ZTF_ARCHIVE_SCHEMA, build_archive_index, screening_decision, summarize_ztf_metrics, ztf_archive_main
from astro_discovery.mining.planner import PLAN_SCHEMA, PilotPlan, PlannedStage, code_inputs_for_stages
import astro_discovery.mining.runner as runner
from astro_discovery.mining.runner import run_plan
from astro_discovery.mining.screening import SCREENED_TRIAGE_SCHEMA, artifact_assessment, known_object_assessment, scan_control_context, screen_triage, skybot_query_error
from astro_discovery.mining.tesscut import materialize_tesscut_download
from astro_discovery.mining.triage import TRIAGE_INDEX_SCHEMA, TRIAGE_SCHEMA, build_triage, build_triage_index


def write_config(root, overrides=None):
    payload = {
        "schema": "astro-mining-pilot-config-v1",
        "name": "unit-pilot",
        "paths": {"experiment_dir": ".", "work_root": "work"},
        "stages": {
            "acquire": False,
            "scan": True,
            "truth_score": False,
            "chain": True,
            "triage": True,
            "measurement": True,
        },
        "scan_options": {"velocity_step": 0.08, "margin": 8},
        "scan_flags": {"no_time_controls": True},
        "epochs": [
            {"label": "s19", "sector": 19, "fits": "a.fits"},
            {"label": "s59", "sector": 59, "fits": "b.fits"},
        ],
    }
    if overrides:
        payload.update(overrides)
    path = root / "pilot.json"
    path.write_text(json.dumps(payload), encoding="utf-8")
    return path


class MiningConfigTest(unittest.TestCase):
    def test_loads_scan_chain_measurement_config(self):
        with tempfile.TemporaryDirectory() as tmp:
            config = load_config(write_config(Path(tmp)))
            self.assertEqual(config.name, "unit-pilot")
            self.assertTrue(config.stage_enabled("scan"))
            self.assertFalse(config.benchmark.enabled)
            self.assertEqual(config.scan_options["velocity_step"], 0.08)

    def test_epsf_solver_scan_option_is_validated(self):
        with tempfile.TemporaryDirectory() as tmp:
            valid = write_config(Path(tmp), overrides={
                "scan_options": {"velocity_step": 0.08, "margin": 8, "epsf_solver": "fast-normal-equations-v1"},
            })
            config = load_config(valid)
            self.assertEqual(config.scan_options["epsf_solver"], "fast-normal-equations-v1")
            invalid = write_config(Path(tmp), overrides={
                "scan_options": {"velocity_step": 0.08, "margin": 8, "epsf_solver": "unsupported"},
            })
            with self.assertRaisesRegex(ValueError, "epsf_solver"):
                load_config(invalid)

    def test_truth_stage_requires_explicit_benchmark_namespace(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = write_config(Path(tmp), overrides={
                "stages": {"scan": True, "truth_score": True, "chain": True, "measurement": False}
            })
            with self.assertRaisesRegex(ValueError, "benchmark.enabled"):
                load_config(path)

    def test_benchmark_requires_truth_stage(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = write_config(Path(tmp), overrides={"benchmark": {"enabled": True}})
            with self.assertRaisesRegex(ValueError, "truth_score"):
                load_config(path)



    def test_benchmark_diagnostics_cannot_overwrite_production_chain(self):
        with tempfile.TemporaryDirectory() as tmp:
            payload = json.loads(write_config(Path(tmp)).read_text())
            payload["stages"]["truth_score"] = True
            payload["benchmark"] = {
                "enabled": True,
                "diagnostics_out": "production-chain-validation-metrics.json",
            }
            path = Path(tmp) / "bad-benchmark.json"
            path.write_text(json.dumps(payload), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "must not overwrite"):
                load_config(path)

    def test_chain_requires_at_least_two_epochs_per_field(self):
        with tempfile.TemporaryDirectory() as tmp:
            payload = json.loads(write_config(Path(tmp)).read_text())
            payload["epochs"] = payload["epochs"][:1]
            path = Path(tmp) / "short.json"
            path.write_text(json.dumps(payload), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "at least two epochs"):
                load_config(path)


    def test_missing_fits_requires_acquire_stage(self):
        with tempfile.TemporaryDirectory() as tmp:
            payload = json.loads(write_config(Path(tmp)).read_text())
            payload["stages"]["acquire"] = False
            payload["epochs"] = payload["epochs"][:1] + [{
                "label": "s73", "sector": 73, "ra_deg": 82.0, "dec_deg": 38.8, "size": 85
            }]
            path = Path(tmp) / "missing-fits.json"
            path.write_text(json.dumps(payload), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "acquire stage is disabled"):
                load_config(path)

    def test_triage_and_measurement_require_chain(self):
        with tempfile.TemporaryDirectory() as tmp:
            for stage in ("triage", "measurement"):
                payload = json.loads(write_config(Path(tmp)).read_text())
                payload["stages"] = {"scan": True, "chain": False, "triage": False, "measurement": False}
                payload["stages"][stage] = True
                path = Path(tmp) / f"{stage}.json"
                path.write_text(json.dumps(payload), encoding="utf-8")
                with self.assertRaisesRegex(ValueError, "requires the chain stage"):
                    load_config(path)

    def test_duplicate_labels_are_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            payload = json.loads(write_config(root).read_text())
            payload["epochs"][1]["label"] = "s19"
            path = root / "duplicate.json"
            path.write_text(json.dumps(payload), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "unique"):
                load_config(path)

    def test_acquisition_only_epoch_is_valid(self):
        with tempfile.TemporaryDirectory() as tmp:
            payload = json.loads(write_config(Path(tmp)).read_text())
            payload["stages"]["acquire"] = True
            payload["stages"]["chain"] = False
            payload["stages"]["triage"] = False
            payload["stages"]["measurement"] = False
            payload["epochs"] = [{
                "label": "s19", "sector": 19, "ra_deg": 82.0, "dec_deg": 38.8, "size": 85
            }]
            path = Path(tmp) / "acquire.json"
            path.write_text(json.dumps(payload), encoding="utf-8")
            config = load_config(path)
            self.assertTrue(config.epochs[0].needs_acquisition)


class MiningPlannerTest(unittest.TestCase):
    def test_production_plan_is_truth_free_and_ordered(self):
        with tempfile.TemporaryDirectory() as tmp:
            config = load_config(write_config(Path(tmp)))
            plan = build_plan(config, python="python-test")
            names = [stage.name for stage in plan.stages]
            self.assertEqual(names[:2], ["scan:s19", "scan:s59"])
            self.assertLess(names.index("chain"), names.index("triage"))
            self.assertLess(names.index("triage"), names.index("measurement:r1:s19"))
            scan = plan.stages[0]
            self.assertIn("--no-time-controls", scan.command)
            self.assertIn("--velocity-step", scan.command)
            chain = next(stage for stage in plan.stages if stage.name == "chain")
            self.assertIn("--ephemeris-step-hours", chain.command)
            chain_command = next(stage for stage in plan.stages if stage.name == "chain").command
            max_index = chain_command.index("--max-output-chains")
            self.assertEqual(chain_command[max_index + 1], "10")
            all_command_text = "\n".join(" ".join(stage.command) for stage in plan.stages)
            self.assertNotIn("scan_truth_scoring.py", all_command_text)
            self.assertNotIn("--truth-score", all_command_text)
            self.assertNotIn("--benchmark-truth-score", all_command_text)

    def test_chain_declares_fits_and_scan_inputs(self):
        with tempfile.TemporaryDirectory() as tmp:
            config = load_config(write_config(Path(tmp)))
            plan = build_plan(config, python="python-test")
            chain = next(stage for stage in plan.stages if stage.name == "chain")
            self.assertEqual(len(chain.inputs), 4)
            self.assertTrue(any(path.endswith("a.fits") for path in chain.inputs))
            self.assertTrue(any("matched-filter-scan-metrics-s19.json" in path for path in chain.inputs))




    def test_tangent_reference_ra_uses_circular_mean(self):
        ra = production_chain_validation.circular_mean_ra_deg([359.9, 0.1])
        self.assertTrue(ra < 0.01 or ra > 359.99)
        self.assertEqual(production_chain_validation.circular_mean_ra_deg([79.0, 82.0]), 80.5)

    def test_scan_metrics_fits_identity_is_validated(self):
        with tempfile.TemporaryDirectory() as tmp:
            fits = Path(tmp) / "cutout.fits"
            fits.write_bytes(b"replacement")
            metrics_path = Path(tmp) / "scan.json"
            metrics = {
                "fits_sha256": hashlib.sha256(b"original").hexdigest(),
                "reference_epoch_btjd": 0.0,
            }
            metrics_path.write_text(json.dumps(metrics), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "scan metrics were produced"):
                production_chain_validation.validate_scan_fits_identity(metrics, fits, metrics_path)

    def test_scanless_measurement_allows_missing_rebuildable_caches(self):
        with tempfile.TemporaryDirectory() as tmp:
            overrides = {
                "stages": {"scan": False, "chain": True, "triage": False, "measurement": True},
                "epochs": [
                    {"label": "s19", "sector": 19, "fits": "a.fits", "scan_metrics": "scan-a.json"},
                    {"label": "s59", "sector": 59, "fits": "b.fits", "scan_metrics": "scan-b.json"},
                ],
            }
            config = load_config(write_config(Path(tmp), overrides=overrides))
            plan = build_plan(config, python="python-test")
            measurement = next(stage for stage in plan.stages if stage.name.startswith("measurement"))
            self.assertFalse(any("gaia-dr3-cache" in path for path in measurement.inputs))
            self.assertFalse(any("gaia-residual-cache" in path for path in measurement.inputs))


    def test_scanless_shared_metric_directories_use_per_epoch_cache_paths(self):
        with tempfile.TemporaryDirectory() as tmp:
            overrides = {
                "stages": {"scan": False, "chain": True, "triage": False, "measurement": True},
                "epochs": [
                    {"label": "s19", "sector": 19, "fits": "a.fits", "scan_metrics": "scan-a.json"},
                    {"label": "s59", "sector": 59, "fits": "b.fits", "scan_metrics": "scan-b.json"},
                ],
            }
            config = load_config(write_config(Path(tmp), overrides=overrides))
            plan = build_plan(config, python="python-test")
            commands = {
                stage.metadata["epoch"]: " ".join(stage.command)
                for stage in plan.stages if stage.name.startswith("measurement")
            }
            self.assertIn("scans/s19/gaia-residual-cache.npz", commands["s19"])
            self.assertIn("scans/s59/gaia-residual-cache.npz", commands["s59"])
            self.assertNotIn("scan-a.json", commands["s59"])

    def test_benchmark_plan_isolated_to_post_selection_sidecars(self):
        with tempfile.TemporaryDirectory() as tmp:
            overrides = {
                "stages": {"scan": False, "truth_score": True, "chain": True, "measurement": True},
                "benchmark": {"enabled": True},
                "epochs": [
                    {"label": "s19", "sector": 19, "fits": "a.fits", "scan_metrics": "scan-a.json"},
                    {"label": "s59", "sector": 59, "fits": "b.fits", "scan_metrics": "scan-b.json"},
                ],
            }
            config = load_config(write_config(Path(tmp), overrides=overrides))
            cache_dir = Path(tmp) / "work" / "fields" / "default" / "scans" / "s19"
            cache_dir.mkdir(parents=True, exist_ok=True)
            (cache_dir / "gaia-dr3-cache.ecsv").write_text("cache", encoding="utf-8")
            (cache_dir / "gaia-residual-cache.npz").write_bytes(b"cache")
            plan = build_plan(config, python="python-test")
            names = [stage.name for stage in plan.stages]
            self.assertEqual(names[0], "chain")
            self.assertLess(names.index("chain"), names.index("truth-score"))
            self.assertLess(names.index("truth-score"), names.index("chain-truth-score"))
            truth = next(stage for stage in plan.stages if stage.name == "truth-score")
            self.assertIn("scan_truth_scoring.py", " ".join(truth.command))
            chain = next(stage for stage in plan.stages if stage.name == "chain")
            self.assertNotIn("--truth-score", chain.command)
            self.assertNotIn("--benchmark-diagnostics-out", chain.command)
            chain_truth = next(stage for stage in plan.stages if stage.name == "chain-truth-score")
            self.assertIn("chain_truth_scoring.py", " ".join(chain_truth.command))
            measurement = next(stage for stage in plan.stages if stage.name == "measurement:r1:s19")
            self.assertNotIn("--benchmark-truth-score", measurement.command)
            self.assertTrue(any(path.endswith("gaia-residual-cache.npz") for path in measurement.optional_inputs))


    def test_oriented_velocity_grid_scan_flag_is_plannable(self):
        with tempfile.TemporaryDirectory() as tmp:
            overrides = {"scan_flags": {"oriented_velocity_grid": True}}
            config = load_config(write_config(Path(tmp), overrides=overrides))
            plan = build_plan(config, python="python-test")
            scan = next(stage for stage in plan.stages if stage.name.startswith("scan"))
            self.assertIn("--oriented-velocity-grid", scan.command)

    def test_plan_serializes_versioned_schema(self):
        with tempfile.TemporaryDirectory() as tmp:
            plan = build_plan(load_config(write_config(Path(tmp))), python="python-test")
            encoded = json.loads(plan.dumps())
            self.assertEqual(encoded["schema"], PLAN_SCHEMA)
            self.assertIn("stages", encoded)

    def test_multi_field_plan_chains_within_fields_and_builds_index(self):
        with tempfile.TemporaryDirectory() as tmp:
            payload = {
                "schema": "astro-mining-pilot-config-v1",
                "name": "multi-field",
                "paths": {"experiment_dir": ".", "work_root": "work"},
                "stages": {"scan": False, "chain": True, "triage": True, "measurement": False},
                "fields": [
                    {"label": "field-a", "epochs": [
                        {"label": "s19", "sector": 19, "fits": "a19.fits", "scan_metrics": "a19.json"},
                        {"label": "s59", "sector": 59, "fits": "a59.fits", "scan_metrics": "a59.json"},
                    ]},
                    {"label": "field-b", "epochs": [
                        {"label": "s19", "sector": 19, "fits": "b19.fits", "scan_metrics": "b19.json"},
                        {"label": "s59", "sector": 59, "fits": "b59.fits", "scan_metrics": "b59.json"},
                    ]},
                ],
            }
            path = Path(tmp) / "multi.json"
            path.write_text(json.dumps(payload), encoding="utf-8")
            plan = build_plan(load_config(path), python="python-test")
            names = [stage.name for stage in plan.stages]
            self.assertIn("chain:field-a", names)
            self.assertIn("chain:field-b", names)
            self.assertIn("triage:field-a", names)
            self.assertEqual(names[-1], "triage-index")
            chain_a = next(stage for stage in plan.stages if stage.name == "chain:field-a")
            self.assertTrue(any("a19.fits" in item for item in chain_a.inputs))
            self.assertFalse(any("b19.fits" in item for item in chain_a.inputs))
            self.assertIn("fields/field-a/chain", " ".join(chain_a.command))
            index = plan.stages[-1]
            self.assertEqual(len(index.inputs), 2)



class ChainTruthScoringTest(unittest.TestCase):
    def test_annotates_frozen_truth_free_chain_without_rescanning(self):
        chain_metrics = json.loads((EXPERIMENT / "production-chain-validation-metrics.json").read_text())
        truth_scores = {
            label: json.loads((EXPERIMENT / f"scan-truth-score-{label}.json").read_text())
            for label in ("s19", "s59", "s73")
        }
        result = chain_truth_scoring.annotate_chain_artifact(
            chain_metrics, truth_scores,
            truth_score_files={label: f"truth-{label}.json" for label in truth_scores},
        )
        self.assertEqual(result["schema"], "tno2-production-chain-benchmark-diagnostics-v2-posthoc")
        errors = result["top_physical_chain"]["post_selection_position_errors_px"]
        self.assertLess(errors["s19"], 0.5)
        self.assertLess(errors["s59"], 1.0)
        self.assertLess(errors["s73"], 0.4)
        self.assertNotIn("post_selection_position_errors_px", chain_metrics["top_physical_chain"])
        self.assertEqual(result["truth_score_files"]["s19"], "truth-s19.json")

    def test_rejects_non_production_schema(self):
        with self.assertRaisesRegex(ValueError, "truth-free"):
            chain_truth_scoring.annotate_chain_artifact({"schema": "other"}, {})




class CandidateScreeningTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.chain_metrics = json.loads((EXPERIMENT / "production-chain-validation-metrics.json").read_text())
        cls.scan_metrics = {
            label: json.loads((EXPERIMENT / f"matched-filter-scan-metrics-{label}.json").read_text())
            for label in ("s19", "s59", "s73")
        }

    def test_candidate_specific_artifact_screen_accepts_tno_like_chain(self):
        candidate = self.chain_metrics["top_physical_chain"]
        result = artifact_assessment(candidate, self.scan_metrics)
        self.assertEqual(result["classification"], "moving-source-consistent")
        self.assertLess(result["max_stationary_fraction_of_raw"], 0.6)
        self.assertLess(result["max_reversed_time_fraction_of_raw"], 0.6)
        self.assertGreaterEqual(len(result["epochs"]), 3)

    def test_scan_control_context_compares_candidate_to_time_controls(self):
        candidate = self.chain_metrics["top_physical_chain"]
        result = scan_control_context(candidate, self.scan_metrics)
        self.assertIsNotNone(result["min_control_margin_z"])
        self.assertEqual(len(result["epochs"]), 3)
        self.assertIn("not matched local false-alarm", result["limitation"])


    def test_known_object_screen_does_not_weaken_configured_epoch_requirement(self):
        positions = {
            "a": {"ra_deg": 10.0, "dec_deg": 20.0},
            "b": {"ra_deg": 10.1, "dec_deg": 20.1},
        }
        metrics = {
            "a": {"reference_epoch_btjd": 1.0},
            "b": {"reference_epoch_btjd": 2.0},
        }
        row = {"num": "1", "name": "Ceres", "class": "MBA", "magV": 8.0, "errpos": 1.0, "angdist": 2.0, "dracosdec": 0.0, "ddec": 0.0, "dgeo": 2.0, "dhelio": 3.0, "_raj2000": 10.0, "_decj2000": 20.0}
        def queryer(**kwargs):
            return [row]
        result = known_object_assessment(positions, metrics, min_epoch_matches=3, queryer=queryer)
        self.assertEqual(result["status"], "insufficient-epochs")
        self.assertEqual(result["required_epoch_matches"], 3)

    def test_known_object_screen_requires_same_object_across_epochs(self):
        candidate = self.chain_metrics["top_physical_chain"]

        def queryer(ra, dec, epoch_jd, radius_arcsec, **kwargs):
            return [{
                "number": "12345", "name": "mock asteroid", "class": "MB>Inner",
                "magnitude_v": 20.0, "position_error_arcsec": 0.1,
                "center_distance_arcsec": 5.0, "ra_deg": ra, "dec_deg": dec,
                "ra_rate_arcsec_hour": 1.0, "dec_rate_arcsec_hour": 0.0,
                "geocentric_distance_au": 2.0, "heliocentric_distance_au": 3.0,
            }]

        result = known_object_assessment(
            candidate["epoch_positions"], self.scan_metrics, queryer=queryer,
        )
        self.assertEqual(result["status"], "known-object-match")
        self.assertEqual(result["consistent_matches"][0]["object_key"], "12345")
        self.assertEqual(result["consistent_matches"][0]["epoch_count"], 3)

    def test_known_object_screen_failure_is_explicit_not_clear(self):
        candidate = self.chain_metrics["top_physical_chain"]

        def failing_queryer(*args, **kwargs):
            raise TimeoutError("service unavailable")

        result = known_object_assessment(
            candidate["epoch_positions"], self.scan_metrics, queryer=failing_queryer,
        )
        self.assertEqual(result["status"], "unavailable")
        self.assertEqual(len(result["errors"]), 3)


    def test_skybot_error_response_is_detected_before_cache_use(self):
        text = '<vot:VOTABLE><vot:INFO ID="status" name="QUERY_STATUS" value="ERROR">backend failed</vot:INFO></vot:VOTABLE>'
        self.assertIn("backend failed", skybot_query_error(text))
        self.assertIsNone(skybot_query_error('<vot:INFO name="QUERY_STATUS" value="OK"/>'))

    def test_screen_triage_writes_screened_schema_and_flags(self):
        triage = build_triage(self.chain_metrics, EXPERIMENT / "production-chain-validation-metrics.json", max_chains=1, field_label="tno2")

        def empty_queryer(*args, **kwargs):
            return []

        result = screen_triage(
            triage, self.scan_metrics,
            {label: EXPERIMENT / f"matched-filter-scan-metrics-{label}.json" for label in self.scan_metrics},
            queryer=empty_queryer,
        )
        self.assertEqual(result["schema"], SCREENED_TRIAGE_SCHEMA)
        candidate = result["candidates"][0]
        self.assertEqual(candidate["screening"]["known_objects"], "clear")
        self.assertEqual(candidate["screening"]["artifact_classification"], "moving-source-consistent")
        self.assertNotIn("known-object-screen-not-run", candidate["flags"])
        with tempfile.TemporaryDirectory() as tmp:
            artifact_path = Path(tmp) / "screened.json"
            artifact_path.write_text(json.dumps(result), encoding="utf-8")
            index = build_triage_index([(artifact_path, result)])
        self.assertEqual(index["candidate_count"], 1)

    def test_planner_uses_screened_triage_for_index(self):
        with tempfile.TemporaryDirectory() as tmp:
            payload = json.loads(write_config(Path(tmp)).read_text())
            payload["stages"]["screen"] = True
            payload["stages"]["measurement"] = False
            path = Path(tmp) / "screened.json"
            path.write_text(json.dumps(payload), encoding="utf-8")
            plan = build_plan(load_config(path), python="python-test")
            names = [stage.name for stage in plan.stages]
            self.assertLess(names.index("triage"), names.index("screen"))
            self.assertLess(names.index("screen"), names.index("triage-index"))
            screen = next(stage for stage in plan.stages if stage.name == "screen")
            self.assertIn("--scan-metrics", screen.command)
            index = next(stage for stage in plan.stages if stage.name == "triage-index")
            self.assertTrue(any("candidate-triage-screened.json" in value for value in index.inputs))

    def test_screen_stage_requires_triage(self):
        with tempfile.TemporaryDirectory() as tmp:
            payload = json.loads(write_config(Path(tmp)).read_text())
            payload["stages"]["screen"] = True
            payload["stages"]["triage"] = False
            path = Path(tmp) / "bad-screen.json"
            path.write_text(json.dumps(payload), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "screen stage requires"):
                load_config(path)


class ArchiveValidationArchitectureTest(unittest.TestCase):
    def test_ztf_archive_selects_configured_physical_chain_rank(self):
        chain_metrics = json.loads((EXPERIMENT / "production-chain-validation-metrics.json").read_text())
        selected = ztf_validate.select_chain_for_archive(chain_metrics, physical_chain_rank=2)
        self.assertEqual(selected["physical_chain_rank"], 2)
        self.assertNotEqual(selected["chi2"], chain_metrics["top_physical_chain"]["chi2"])

    def test_ztf_automatic_window_uses_scan_time_offsets(self):
        epochs = [("s19", "unused.fits", str(EXPERIMENT / "matched-filter-scan-metrics-s19.json"))]
        jd_min, jd_max, meta = ztf_validate.automatic_jd_window(epochs, "s19", pad_days=2.0)
        scan = json.loads((EXPERIMENT / "matched-filter-scan-metrics-s19.json").read_text())
        reference = 2457000.0 + scan["reference_epoch_btjd"]
        offsets = scan["time_offset_range_days"]
        self.assertAlmostEqual(jd_min, reference + offsets[0] - 2.0)
        self.assertAlmostEqual(jd_max, reference + offsets[1] + 2.0)
        self.assertEqual(meta["epoch"], "s19")

    def test_archive_screening_skips_known_objects_and_artifact_risks(self):
        known = {"screening": {"known_objects": "known-object-match", "artifact_classification": "moving-source-consistent"}}
        artifact = {"screening": {"known_objects": "clear", "artifact_classification": "static-or-time-asymmetric-artifact-risk"}}
        clean = {"screening": {"known_objects": "clear", "artifact_classification": "moving-source-consistent"}}
        self.assertEqual(screening_decision(known)[0], "skip")
        self.assertEqual(screening_decision(artifact)[0], "skip")
        self.assertEqual(screening_decision(clean)[0], "run")
        self.assertEqual(screening_decision(None)[0], "skip")

    def test_ztf_summary_and_archive_index_are_compact(self):
        metrics = {
            "groups": {
                "0": {"exposure_count": 4, "scores": {"center_z": 2.0, "peak": {"z": 5.5, "x": 1.0, "y": -2.0}}},
                "1": {"exposure_count": 2},
            }
        }
        summary = summarize_ztf_metrics(metrics)
        self.assertEqual(summary["exposure_count"], 6)
        self.assertEqual(summary["best_peak"]["peak_z"], 5.5)
        payload = {
            "schema": ZTF_ARCHIVE_SCHEMA,
            "status": "completed",
            "physical_chain_rank": 1,
            "window_epoch_label": "s19",
            "summary": summary,
        }
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "archive.json"
            path.write_text(json.dumps(payload), encoding="utf-8")
            index = build_archive_index([(path, payload)])
        self.assertEqual(index["schema"], ARCHIVE_INDEX_SCHEMA)
        self.assertEqual(index["validations"][0]["best_peak_z"], 5.5)

    def test_archive_adapter_skips_known_object_without_invoking_ztf(self):
        chain_metrics = json.loads((EXPERIMENT / "production-chain-validation-metrics.json").read_text())
        triage = build_triage(chain_metrics, EXPERIMENT / "production-chain-validation-metrics.json", max_chains=1)
        triage["schema"] = SCREENED_TRIAGE_SCHEMA
        triage["candidates"][0]["screening"] = {
            "known_objects": "known-object-match",
            "artifact_classification": "moving-source-consistent",
        }
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            triage_path = root / "triage.json"
            triage_path.write_text(json.dumps(triage), encoding="utf-8")
            summary = root / "archive.json"
            rc = ztf_archive_main([
                "--screened-triage", str(triage_path),
                "--chain-metrics", str(EXPERIMENT / "production-chain-validation-metrics.json"),
                "--physical-chain-rank", "1",
                "--window-epoch-label", "s19",
                "--epoch", "s19", "unused.fits", str(EXPERIMENT / "matched-filter-scan-metrics-s19.json"),
                "--ztf-script", str(EXPERIMENT / "ztf_validate.py"),
                "--out", str(root / "ztf"),
                "--summary-out", str(summary),
                "--cache", str(root / "cache"),
                "--metadata-cache", str(root / "metadata.csv"),
            ])
            self.assertEqual(rc, 0)
            result = json.loads(summary.read_text())
        self.assertEqual(result["status"], "skipped")
        self.assertIn("known solar-system", result["status_reason"])


    def test_archive_validation_failure_is_explicit_and_does_not_erase_index_input(self):
        chain_metrics = json.loads((EXPERIMENT / "production-chain-validation-metrics.json").read_text())
        triage = build_triage(chain_metrics, EXPERIMENT / "production-chain-validation-metrics.json", max_chains=1)
        triage["schema"] = SCREENED_TRIAGE_SCHEMA
        triage["candidates"][0]["screening"] = {
            "known_objects": "clear",
            "artifact_classification": "moving-source-consistent",
        }
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            triage_path = root / "triage.json"
            triage_path.write_text(json.dumps(triage), encoding="utf-8")
            failing = root / "failing_ztf.py"
            failing.write_text("raise SystemExit(2)\n", encoding="utf-8")
            summary = root / "archive.json"
            rc = ztf_archive_main([
                "--screened-triage", str(triage_path),
                "--chain-metrics", str(EXPERIMENT / "production-chain-validation-metrics.json"),
                "--physical-chain-rank", "1",
                "--window-epoch-label", "s19",
                "--epoch", "s19", "unused.fits", str(EXPERIMENT / "matched-filter-scan-metrics-s19.json"),
                "--ztf-script", str(failing),
                "--out", str(root / "ztf"),
                "--summary-out", str(summary),
                "--cache", str(root / "cache"),
                "--metadata-cache", str(root / "metadata.csv"),
            ])
            self.assertEqual(rc, 0)
            result = json.loads(summary.read_text())
            index = build_archive_index([(summary, result)])
        self.assertEqual(result["status"], "failed")
        self.assertEqual(index["validations"][0]["status"], "failed")


    def test_archive_rejects_chain_rewritten_after_screening(self):
        chain_metrics = json.loads((EXPERIMENT / "production-chain-validation-metrics.json").read_text())
        triage = build_triage(chain_metrics, EXPERIMENT / "production-chain-validation-metrics.json", max_chains=1)
        triage["schema"] = SCREENED_TRIAGE_SCHEMA
        triage["candidates"][0]["screening"] = {
            "known_objects": "clear",
            "artifact_classification": "moving-source-consistent",
        }
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            triage_path = root / "triage.json"
            triage_path.write_text(json.dumps(triage), encoding="utf-8")
            rewritten_chain = root / "chain.json"
            rewritten = dict(chain_metrics)
            rewritten["chain_count"] = int(chain_metrics["chain_count"]) + 1
            rewritten_chain.write_text(json.dumps(rewritten), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "rerun triage and screening"):
                ztf_archive_main([
                    "--screened-triage", str(triage_path),
                    "--chain-metrics", str(rewritten_chain),
                    "--physical-chain-rank", "1",
                    "--window-epoch-label", "s19",
                    "--epoch", "s19", "unused.fits", str(EXPERIMENT / "matched-filter-scan-metrics-s19.json"),
                    "--ztf-script", str(EXPERIMENT / "ztf_validate.py"),
                    "--out", str(root / "ztf"),
                    "--summary-out", str(root / "archive.json"),
                    "--cache", str(root / "cache"),
                    "--metadata-cache", str(root / "metadata.csv"),
                ])

    def test_planner_orders_core_triage_before_archive_validation(self):
        with tempfile.TemporaryDirectory() as tmp:
            payload = json.loads(write_config(Path(tmp)).read_text())
            payload["stages"]["screen"] = True
            payload["stages"]["archive"] = True
            payload["stages"]["measurement"] = False
            path = Path(tmp) / "archive-plan.json"
            path.write_text(json.dumps(payload), encoding="utf-8")
            plan = build_plan(load_config(path), python="python-test")
            names = [stage.name for stage in plan.stages]
            self.assertLess(names.index("triage-index"), names.index("archive-ztf:r1:s19"))
            self.assertIn("archive-index", names)
            archive = next(stage for stage in plan.stages if stage.name == "archive-ztf:r1:s19")
            self.assertIn("--window-epoch-label", archive.command)
            self.assertIn("--physical-chain-rank", archive.command)
            self.assertIn("--min-exposures-per-group", archive.command)
            self.assertTrue(any("candidate-triage-screened.json" in value for value in archive.inputs))



    def test_archive_rank_must_be_present_in_triage_queue(self):
        with tempfile.TemporaryDirectory() as tmp:
            payload = json.loads(write_config(Path(tmp)).read_text())
            payload["stages"]["screen"] = True
            payload["stages"]["archive"] = True
            payload["triage"] = {"max_chains": 1}
            payload["archive"] = {"ztf_physical_chain_ranks": [2]}
            path = Path(tmp) / "bad-archive-rank.json"
            path.write_text(json.dumps(payload), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "triage.max_chains"):
                load_config(path)


    def test_archive_min_exposures_must_not_exceed_max(self):
        with tempfile.TemporaryDirectory() as tmp:
            payload = json.loads(write_config(Path(tmp)).read_text())
            payload["stages"]["screen"] = True
            payload["stages"]["archive"] = True
            payload["archive"] = {"ztf_min_exposures_per_group": 4, "ztf_max_exposures_per_group": 2}
            path = Path(tmp) / "bad-archive-exposures.json"
            path.write_text(json.dumps(payload), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "must not exceed"):
                load_config(path)

    def test_planner_adds_scan_metrics_matched_injection_calibration(self):
        with tempfile.TemporaryDirectory() as tmp:
            payload = json.loads(write_config(Path(tmp)).read_text())
            payload["stages"]["injection"] = True
            payload["injection"] = {"random_injection_count": 4, "random_seed": 13, "fluxes": [0.5, 1.0]}
            path = Path(tmp) / "injection-plan.json"
            path.write_text(json.dumps(payload), encoding="utf-8")
            plan = build_plan(load_config(path), python="python-test")
            names = [stage.name for stage in plan.stages]
            self.assertLess(names.index("scan:s19"), names.index("injection:s19"))
            self.assertLess(names.index("injection:s59"), names.index("chain"))
            stage = next(row for row in plan.stages if row.name == "injection:s19")
            self.assertIn("curve_injection_recovery.py", stage.command[1])
            self.assertIn("--scan-metrics", stage.command)
            self.assertIn(str(Path(tmp) / "work" / "fields" / "default" / "scans" / "s19" / "matched-filter-scan-metrics-s19.json"), stage.command)
            self.assertIn("--random-injection-count", stage.command)
            self.assertEqual(stage.command.count("--injection-flux"), 2)
            self.assertTrue(any("curve-injection-metrics-s19.json" in value for value in stage.outputs))

    def test_scanless_injection_requires_scan_metrics(self):
        with tempfile.TemporaryDirectory() as tmp:
            payload = json.loads(write_config(Path(tmp)).read_text())
            payload["stages"].update({"scan": False, "chain": False, "triage": False, "measurement": False, "injection": True})
            path = Path(tmp) / "bad-injection.json"
            path.write_text(json.dumps(payload), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "scan_metrics"):
                load_config(path)

    def test_archive_stage_requires_screening(self):
        with tempfile.TemporaryDirectory() as tmp:
            payload = json.loads(write_config(Path(tmp)).read_text())
            payload["stages"]["archive"] = True
            path = Path(tmp) / "bad-archive.json"
            path.write_text(json.dumps(payload), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "archive stage requires"):
                load_config(path)


class MiningCodeFingerprintTest(unittest.TestCase):
    def test_script_fingerprint_includes_transitive_flat_dependencies_only(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "main.py").write_text("import dep\nimport json\n", encoding="utf-8")
            (root / "dep.py").write_text("from transitive import VALUE\n", encoding="utf-8")
            (root / "transitive.py").write_text("VALUE = 1\n", encoding="utf-8")
            (root / "unrelated.py").write_text("VALUE = 2\n", encoding="utf-8")
            rows = code_inputs_for_stages((PlannedStage(
                name="script",
                command=(sys.executable, str(root / "main.py")),
            ),))
            names = {Path(row["path"]).name for row in rows}
            self.assertIn("main.py", names)
            self.assertIn("dep.py", names)
            self.assertIn("transitive.py", names)
            self.assertNotIn("unrelated.py", names)


class MiningRunnerTest(unittest.TestCase):
    def test_missing_declared_input_fails_before_execution(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            plan = PilotPlan(
                config_name="runner-test",
                config_path=root / "config.json",
                work_root=root / "work",
                stages=(PlannedStage(
                    name="needs-input",
                    command=("python", "-c", "raise SystemExit(0)"),
                    inputs=(str(root / "missing.fits"),),
                    outputs=(str(root / "work" / "out.json"),),
                ),),
            )
            result = run_plan(plan)
            self.assertEqual(result["status"], "failed")
            self.assertEqual(result["stages"][0]["status"], "failed-missing-inputs")
            self.assertFalse((root / "work" / "out.json").exists())

    def test_existing_output_is_skipped_for_resume(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            out = root / "work" / "out.json"
            command = (sys.executable, "-c", f"open({str(out)!r}, 'w').write('existing')")
            plan = PilotPlan(
                config_name="runner-test",
                config_path=root / "config.json",
                work_root=root / "work",
                stages=(PlannedStage(
                    name="already-done",
                    command=command,
                    outputs=(str(out),),
                ),),
            )
            first = run_plan(plan)
            self.assertEqual(first["status"], "completed")
            result = run_plan(plan)
            self.assertEqual(result["status"], "completed")
            self.assertEqual(result["stages"][0]["status"], "skipped-existing")
            self.assertEqual(out.read_text(encoding="utf-8"), "existing")

    def test_changed_plan_reexecutes_instead_of_reusing_stale_output(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            out = root / "work" / "out.txt"
            config = root / "config.json"
            config.write_text("{}", encoding="utf-8")
            def plan_for(text):
                return PilotPlan(
                    config_name="runner-test",
                    config_path=config,
                    work_root=root / "work",
                    stages=(PlannedStage(
                        name="write-output",
                        command=(sys.executable, "-c", f"open({str(out)!r}, 'w').write({text!r})"),
                        outputs=(str(out),),
                    ),),
                )
            first = run_plan(plan_for("first"))
            self.assertEqual(first["status"], "completed")
            self.assertEqual(out.read_text(encoding="utf-8"), "first")
            second = run_plan(plan_for("second"))
            self.assertEqual(second["status"], "completed")
            self.assertEqual(out.read_text(encoding="utf-8"), "second")


    def test_changed_external_input_reexecutes_instead_of_reusing_output(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            source = root / "input.txt"
            out = root / "work" / "out.txt"
            config = root / "config.json"
            config.write_text("{}", encoding="utf-8")
            source.write_text("first", encoding="utf-8")
            command = (
                sys.executable, "-c",
                f"import shutil; shutil.copyfile({str(source)!r}, {str(out)!r})",
            )
            plan = PilotPlan(
                config_name="runner-test",
                config_path=config,
                work_root=root / "work",
                stages=(PlannedStage(name="copy", command=command, inputs=(str(source),), outputs=(str(out),)),),
            )
            self.assertEqual(run_plan(plan)["status"], "completed")
            self.assertEqual(out.read_text(encoding="utf-8"), "first")
            source.write_text("second", encoding="utf-8")
            result = run_plan(plan)
            self.assertEqual(out.read_text(encoding="utf-8"), "second")


    def test_corrupted_output_invalidates_stage_fingerprint(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            out = root / "work" / "out.txt"
            config = root / "config.json"
            config.write_text("{}", encoding="utf-8")
            command = (sys.executable, "-c", f"open({str(out)!r}, 'w').write('clean')")
            plan = PilotPlan(
                config_name="runner-test",
                config_path=config,
                work_root=root / "work",
                stages=(PlannedStage(name="write", command=command, outputs=(str(out),)),),
            )
            self.assertEqual(run_plan(plan)["status"], "completed")
            out.write_text("corrupted-longer", encoding="utf-8")
            result = run_plan(plan)
            self.assertEqual(result["stages"][0]["status"], "completed")
            self.assertEqual(out.read_text(encoding="utf-8"), "clean")


    def test_repeated_input_is_hashed_once_per_runner_invocation(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            source = root / "large-input.bin"
            source.write_bytes(b"same-input" * 1024)
            config = root / "config.json"
            config.write_text("{}", encoding="utf-8")
            outputs = [root / "work" / "first.txt", root / "work" / "second.txt"]
            def copy_command(out):
                return (
                    sys.executable, "-c",
                    f"import shutil; shutil.copyfile({str(source)!r}, {str(out)!r})",
                )
            plan = PilotPlan(
                config_name="runner-test",
                config_path=config,
                work_root=root / "work",
                stages=tuple(
                    PlannedStage(
                        name=f"copy-{index}",
                        command=copy_command(out),
                        inputs=(str(source),),
                        outputs=(str(out),),
                    )
                    for index, out in enumerate(outputs)
                ),
            )
            original = runner.sha256_file
            calls = []
            def counting_sha256(path, *args, **kwargs):
                if Path(path) == source:
                    calls.append(str(path))
                return original(path, *args, **kwargs)
            with unittest.mock.patch.object(runner, "sha256_file", counting_sha256):
                result = run_plan(plan)
            self.assertEqual(result["status"], "completed")
            self.assertEqual(len(calls), 1)


    def test_large_input_fingerprint_uses_size_and_mtime_instead_of_full_hash(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            source = root / "large-input.bin"
            source.write_bytes(b"large-input")
            out = root / "work" / "out.txt"
            config = root / "config.json"
            config.write_text("{}", encoding="utf-8")
            command = (
                sys.executable, "-c",
                f"import shutil; shutil.copyfile({str(source)!r}, {str(out)!r})",
            )
            plan = PilotPlan(
                config_name="runner-test",
                config_path=config,
                work_root=root / "work",
                stages=(PlannedStage(name="copy", command=command, inputs=(str(source),), outputs=(str(out),)),),
            )
            original = runner.sha256_file
            calls = []
            def counting_sha256(path, *args, **kwargs):
                if Path(path) == source:
                    calls.append(str(path))
                return original(path, *args, **kwargs)
            with unittest.mock.patch.object(runner, "sha256_file", counting_sha256):
                with unittest.mock.patch.object(runner, "CONTENT_HASH_INPUT_MAX_BYTES", 1):
                    result = run_plan(plan)
            self.assertEqual(result["status"], "completed")
            self.assertEqual(calls, [])
            fingerprints = list((root / "work" / "state").glob("copy.fingerprint.json"))
            self.assertEqual(len(fingerprints), 1)
            state = json.loads(fingerprints[0].read_text(encoding="utf-8"))["input_states"][0]
            self.assertEqual(state["content_identity"], "size-mtime-ns")
            self.assertNotIn("sha256", state)


    def test_optional_side_effect_input_does_not_force_second_run(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            cache = root / "work" / "cache.txt"
            out = root / "work" / "out.txt"
            config = root / "config.json"
            config.write_text("{}", encoding="utf-8")
            command = (
                sys.executable, "-c",
                f"open({str(cache)!r}, 'w').write('cache'); open({str(out)!r}, 'w').write('done')",
            )
            plan = PilotPlan(
                config_name="runner-test",
                config_path=config,
                work_root=root / "work",
                stages=(PlannedStage(
                    name="optional-cache",
                    command=command,
                    optional_inputs=(str(cache),),
                    outputs=(str(out),),
                ),),
            )
            self.assertEqual(run_plan(plan)["status"], "completed")
            result = run_plan(plan)
            self.assertEqual(result["stages"][0]["status"], "skipped-existing")
            cache.write_text("changed", encoding="utf-8")
            result = run_plan(plan)
            self.assertEqual(result["stages"][0]["status"], "completed")



class CandidateTriageTest(unittest.TestCase):
    def test_triage_is_compact_truth_free_and_explicitly_unscreened(self):
        chain_path = EXPERIMENT / "production-chain-validation-metrics.json"
        chain_metrics = json.loads(chain_path.read_text())
        result = build_triage(chain_metrics, chain_path, max_chains=2)
        self.assertEqual(result["schema"], TRIAGE_SCHEMA)
        self.assertEqual(result["candidate_count"], 2)
        top = result["candidates"][0]
        self.assertEqual(top["review_state"], "pending")
        self.assertEqual(top["screening"]["known_objects"], "not-run")
        self.assertIn("known-object-screen-not-run", top["flags"])
        self.assertAlmostEqual(top["chi2"], 40.69988628607753)
        self.assertEqual(top["epoch_ranks"], {"s19": 1, "s59": 2, "s73": 1})
        self.assertNotIn("benchmark", result["mode"])

    def test_triage_rejects_truth_annotated_or_foreign_schema(self):
        with self.assertRaisesRegex(ValueError, "truth-free"):
            build_triage({"schema": "other"}, EXPERIMENT / "production-chain-validation-metrics.json")

    def test_triage_index_merges_fields_and_sorts_by_chi2(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            chain_path = EXPERIMENT / "production-chain-validation-metrics.json"
            chain_metrics = json.loads(chain_path.read_text())
            artifacts = []
            for label in ("field-b", "field-a"):
                path = root / f"{label}.json"
                payload = build_triage(chain_metrics, chain_path, max_chains=2, field_label=label)
                path.write_text(json.dumps(payload), encoding="utf-8")
                artifacts.append((path, payload))
            result = build_triage_index(artifacts)
            self.assertEqual(result["schema"], TRIAGE_INDEX_SCHEMA)
            self.assertEqual(result["candidate_count"], 4)
            self.assertEqual(result["candidates"][0]["triage_key"], "field-b:physical-chain-1")
            self.assertEqual(len(result["source_artifacts"]), 2)
            chi2_values = [row["chi2"] for row in result["candidates"]]
            self.assertEqual(chi2_values, sorted(chi2_values))


class TesscutMaterializationTest(unittest.TestCase):
    def test_extracts_first_fits_from_zip_to_deterministic_output(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            zip_path = root / "download.zip"
            with zipfile.ZipFile(zip_path, "w") as archive:
                archive.writestr("nested/cutout.fits", "fits-bytes")
            out = root / "deterministic.fits"
            result = materialize_tesscut_download([zip_path], out)
            self.assertEqual(result, out)
            self.assertEqual(out.read_bytes(), b"fits-bytes")


    def test_accepts_astroquery_table_local_path_column(self):
        class FakeTable:
            colnames = ["Local Path"]

            def __getitem__(self, key):
                return self.rows[key]

            def __init__(self, rows):
                self.rows = rows

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            source = root / "source.fits"
            source.write_bytes(b"fits")
            out = root / "out.fits"
            result = materialize_tesscut_download(FakeTable({"Local Path": [str(source)]}), out)
            self.assertEqual(result.read_bytes(), b"fits")

    def test_rejects_zip_path_traversal(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            zip_path = root / "download.zip"
            with zipfile.ZipFile(zip_path, "w") as archive:
                archive.writestr("../evil.fits", "bad")
            with self.assertRaisesRegex(ValueError, "unsafe path"):
                materialize_tesscut_download([zip_path], root / "out.fits")



if __name__ == "__main__":
    unittest.main()
