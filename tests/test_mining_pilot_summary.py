import json
import tempfile
import unittest
from pathlib import Path

import sys

EXPERIMENT = Path(__file__).resolve().parents[1] / "experiments" / "tess-tno2-sector19"
sys.path.insert(0, str(EXPERIMENT))

import mining_pilot_summary


class MiningPilotSummaryTest(unittest.TestCase):
    def test_summary_aggregates_scan_injection_chain_and_archive_states(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            payload = {
                "schema": "astro-mining-pilot-config-v1",
                "name": "unit-pilot",
                "paths": {"experiment_dir": ".", "work_root": "work"},
                "stages": {"acquire": False, "scan": True, "truth_score": False, "injection": True, "chain": True, "triage": True, "screen": True, "archive": True, "measurement": True},
                "scan_options": {"velocity_step": 0.08, "margin": 8},
                "scan_flags": {"no_time_controls": True},
                "archive": {"ztf_physical_chain_ranks": [2]},
                "epochs": [
                    {"label": "s19", "sector": 19, "fits": "a.fits", "size": 85},
                    {"label": "s59", "sector": 59, "fits": "b.fits", "size": 85},
                ],
            }
            config_path = root / "pilot.json"
            config_path.write_text(json.dumps(payload), encoding="utf-8")
            scan_dir = root / "work" / "fields" / "default" / "scans"
            for label, passed in [("s19", True), ("s59", False)]:
                out = scan_dir / label
                out.mkdir(parents=True)
                scan = {
                    "input_bins": 10,
                    "retained_bins": 9,
                    "pixel_scale_deg": 0.005,
                    "post_selection_consistency_filtered_count": int(passed),
                    "scattered_light_rejection": {"finite_fraction_min": 0.8},
                    "post_selection_candidate_matched_calibrations": [{
                        "rank": 1,
                        "x": 10,
                        "y": 11,
                        "vx": 1.0,
                        "vy": 0.2,
                        "coverage_fraction": 0.95,
                        "paper_consistency": {"passed": passed, "checks": {"calibrated_snr": passed, "flux_chi2_per_dof": passed}},
                        "fixed_trial": {"calibrated_matched_filter_snr": 7.5 if passed else 6.5},
                    }],
                }
                (out / f"matched-filter-scan-metrics-{label}.json").write_text(json.dumps(scan), encoding="utf-8")
            injection_dir = root / "work" / "fields" / "default" / "injections"
            injection_dir.mkdir(parents=True)
            for label, recovered in [("s19", 2), ("s59", 1)]:
                injection = {"flux_summary": {
                    "0.8": {"count": 2, "recovered": recovered, "recovery_fraction": recovered / 2, "consistency_filtered_recovered": recovered - 1, "consistency_filtered_recovery_fraction": (recovered - 1) / 2},
                    "1.5": {"count": 2, "recovered": 2, "recovery_fraction": 1.0},
                    "3.0": {"count": 2, "recovered": 2, "recovery_fraction": 1.0},
                }}
                (injection_dir / f"curve-injection-metrics-{label}.json").write_text(json.dumps(injection), encoding="utf-8")
            chain_dir = root / "work" / "fields" / "default" / "chain"
            chain_dir.mkdir(parents=True)
            (chain_dir / "production-chain-validation-metrics.json").write_text(json.dumps({
                "chain_count": 1,
                "physical_chain_count": 1,
                "top_physical_chain": {"chi2": 12.5},
            }), encoding="utf-8")
            triage_dir = root / "work" / "fields" / "default" / "triage"
            triage_dir.mkdir(parents=True)
            (triage_dir / "candidate-triage-screened.json").write_text(json.dumps({"candidate_count": 1}), encoding="utf-8")
            measurement_dir = root / "work" / "fields" / "default" / "measurements"
            measurement_dir.mkdir(parents=True)
            for label in ["s19", "s59"]:
                (measurement_dir / f"image-measurement-r1-{label}.json").write_text(json.dumps({"status": "measured"}), encoding="utf-8")
            for label in ["s19", "s59"]:
                archive_dir = root / "work" / "fields" / "default" / "archive" / "ztf" / "r2" / label
                archive_dir.mkdir(parents=True)
                (archive_dir / "archive-validation.json").write_text(json.dumps({"status": "skipped"}), encoding="utf-8")

            summary = mining_pilot_summary.build_summary(config_path)
            self.assertEqual(summary["schema"], "astro-mining-pilot-summary-v1")
            self.assertEqual(summary["scan"]["epoch_count"], 2)
            self.assertEqual(summary["scan"]["consistency_passing_candidate_count"], 1)
            self.assertEqual(summary["scan"]["consistency_failure_counts"], {"calibrated_snr": 1, "flux_chi2_per_dof": 1})
            self.assertEqual(summary["injection"]["by_flux"]["0.8"]["injection_count"], 4)
            self.assertEqual(summary["injection"]["by_flux"]["0.8"]["recovered_count"], 3)
            self.assertEqual(summary["injection"]["by_flux"]["0.8"]["consistency_filtered_recovered_count"], 1)
            self.assertEqual(summary["injection"]["by_flux"]["0.8"]["consistency_filtered_injection_count"], 4)
            joint = summary["injection"]["by_flux"]["0.8"]["independent_epoch_joint_recovery_estimate"]
            self.assertEqual(joint["by_field"], {"default": 0.0})
            self.assertEqual(joint["mean"], 0.0)
            self.assertEqual(summary["chain"]["physical_chain_count"], 1)
            self.assertEqual(summary["measurement_status_counts"], {"measured": 2})
            self.assertEqual(summary["archive_status_counts"], {"skipped": 2})
            self.assertAlmostEqual(summary["approximate_nonoverlapping_unique_area_deg2"], (85 * 0.005) ** 2)

    def test_disabled_injection_stage_ignores_stale_outputs(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            payload = {
                "schema": "astro-mining-pilot-config-v1",
                "name": "unit-pilot",
                "paths": {"experiment_dir": ".", "work_root": "work"},
                "stages": {"acquire": False, "scan": True, "injection": False, "truth_score": False, "chain": False, "triage": False, "measurement": False},
                "scan_options": {"velocity_step": 0.08, "margin": 8},
                "epochs": [
                    {"label": "s19", "sector": 19, "fits": "a.fits", "size": 85},
                    {"label": "s59", "sector": 59, "fits": "b.fits", "size": 85},
                ],
            }
            config_path = root / "pilot.json"
            config_path.write_text(json.dumps(payload), encoding="utf-8")
            scan_dir = root / "work" / "fields" / "default" / "scans" / "s19"
            scan_dir.mkdir(parents=True)
            (scan_dir / "matched-filter-scan-metrics-s19.json").write_text(json.dumps({
                "input_bins": 1,
                "retained_bins": 1,
                "pixel_scale_deg": 0.005,
                "post_selection_candidate_matched_calibrations": [],
            }), encoding="utf-8")
            injection_dir = root / "work" / "fields" / "default" / "injections"
            injection_dir.mkdir(parents=True)
            (injection_dir / "curve-injection-metrics-s19.json").write_text(json.dumps({
                "flux_summary": {"0.8": {"count": 99, "recovered": 99, "recovery_fraction": 1.0}},
            }), encoding="utf-8")
            index_dir = root / "work" / "fields" / "default" / "archive"
            index_dir.mkdir(parents=True)
            (index_dir / "archive-validation-index.json").write_text("{}", encoding="utf-8")
            summary = mining_pilot_summary.build_summary(config_path)
            self.assertFalse(summary["stage_enabled"]["injection"])
            self.assertEqual(summary["injection"]["missing_epochs"], [])
            self.assertEqual(summary["injection"]["by_flux"], {})
            self.assertFalse(summary["fields"][0]["archive_index_present"])


    def test_joint_injection_estimate_omits_fields_with_missing_epochs(self):
        metrics = {"flux_summary": {"0.8": {
            "count": 2,
            "recovered": 2,
            "recovery_fraction": 1.0,
            "consistency_filtered_recovered": 2,
            "consistency_filtered_recovery_fraction": 1.0,
        }}}
        summary = mining_pilot_summary.summarize_injections(
            [("field-a", "s1", metrics)], [0.8], {"field-a": 2},
        )
        joint = summary["by_flux"]["0.8"]["independent_epoch_joint_recovery_estimate"]
        self.assertEqual(joint["by_field"], {})
        self.assertEqual(joint["incomplete_fields"], ["field-a"])
        self.assertIsNone(joint["mean"])



if __name__ == "__main__":
    unittest.main()
