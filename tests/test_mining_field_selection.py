import json
import tempfile
import unittest
from pathlib import Path

import astro_discovery.mining.field_selection as field_selection
from astro_discovery.mining.config import load_config
from astro_discovery.mining.field_selection import (
    axis_values,
    ecliptic_to_icrs,
    generate_pilot,
    load_selection_config,
    select_fields,
    spread_sector_subset,
)


def selection_payload():
    return {
        "schema": "astro-mining-field-selection-v1",
        "name": "test-selection",
        "grid": {
            "ecliptic_longitude_deg": {"values": [0.0, 20.0]},
            "ecliptic_latitude_deg": {"values": [0.0]},
        },
        "selection": {
            "min_epochs": 2,
            "max_epochs_per_field": 3,
            "max_fields": 2,
            "cutout_size": 85,
            "max_abs_ecliptic_latitude_deg": 20.0,
            "min_abs_galactic_latitude_deg": 10.0,
        },
        "budget": {
            "max_scan_gpu_hours": 20.0,
            "stop_criteria": ["stop expansion if the first fields produce no physical chains"],
        },
        "pilot": {
            "name": "test-pilot",
            "paths": {"experiment_dir": ".", "work_root": "mining-runs/test-pilot"},
            "stages": {"acquire": True, "scan": True, "chain": True, "triage": True, "screen": True},
            "scan_flags": {"oriented_velocity_grid": True},
        },
    }


class MiningFieldSelectionTest(unittest.TestCase):
    def test_longitude_axis_wraps_and_full_circle_does_not_duplicate_zero(self):
        self.assertEqual(axis_values({"start": 350, "stop": 20, "step": 10}, "longitude", wrap_longitude=True), [350.0, 0.0, 10.0, 20.0])
        self.assertEqual(axis_values({"start": 0, "stop": 360, "step": 90}, "longitude", wrap_longitude=True), [0.0, 90.0, 180.0, 270.0])
        self.assertEqual(axis_values({"start": 0, "stop": 10, "step": 5}, "latitude"), [0.0, 5.0, 10.0])

    def test_ecliptic_origin_is_near_icrs_origin(self):
        row = ecliptic_to_icrs(0.0, 0.0)
        self.assertLess(row["ra_deg"], 0.01)
        self.assertLess(abs(row["dec_deg"]), 0.01)

    def test_spread_sector_subset_prefers_wide_temporal_span(self):
        self.assertEqual(spread_sector_subset([1, 2, 29, 30, 31, 59], 3), [1, 29, 59])
        self.assertEqual(spread_sector_subset([59, 1], 3), [1, 59])

    def test_selection_generates_valid_field_centric_pilot_config(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            selection_path = root / "selection.json"
            selection_path.write_text(json.dumps(selection_payload()), encoding="utf-8")
            calls = []

            def coverage(ra, dec):
                calls.append((ra, dec))
                return [1, 2, 29, 30, 31, 59] if ra < 5.0 else [1]

            config = load_selection_config(selection_path)
            result = select_fields(config, coverage_query=coverage)
            self.assertEqual(result["selected_field_count"], 1)
            self.assertEqual(result["evaluated_point_count"], 2)
            self.assertEqual(len(calls), 2)
            field = result["fields"][0]
            self.assertEqual(field["selection"]["selected_sectors"], [1, 29, 59])
            self.assertEqual([epoch["sector"] for epoch in field["epochs"]], [1, 29, 59])
            rejected = result["evaluated_points"][1]
            self.assertIn("insufficient-sector-coverage", rejected["rejection_reasons"])

            pilot_path = root / "pilot.json"
            metrics_path = root / "selection-metrics.json"
            generated = generate_pilot(selection_path, pilot_path, metrics_path, coverage_query=coverage)
            loaded = load_config(pilot_path)
            self.assertEqual(len(loaded.fields), 1)
            self.assertEqual(len(loaded.fields[0].epochs), 3)
            self.assertNotIn("selection", generated["pilot_config"]["fields"][0])
            metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
            self.assertEqual(metrics["budget"]["max_scan_gpu_hours"], 20.0)

    def test_generated_pilot_rebases_template_paths_to_output_directory(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            payload = selection_payload()
            payload["grid"]["ecliptic_longitude_deg"] = {"values": [0.0]}
            payload["pilot"]["paths"]["ephemeris_cache"] = "tess-ephemeris-cache"
            selection_path = root / "selection.json"
            selection_path.write_text(json.dumps(payload), encoding="utf-8")
            out_dir = root / "generated"
            out_dir.mkdir()
            out = out_dir / "pilot.json"
            metrics = root / "metrics.json"
            generate_pilot(selection_path, out, metrics, coverage_query=lambda ra, dec: [1, 2, 59])
            pilot = json.loads(out.read_text(encoding="utf-8"))
            self.assertEqual(pilot["paths"]["experiment_dir"], "..")
            self.assertEqual(pilot["paths"]["work_root"], "../mining-runs/test-pilot")
            self.assertEqual(pilot["paths"]["ephemeris_cache"], "../tess-ephemeris-cache")
            loaded = load_config(out)
            self.assertEqual(loaded.experiment_dir, root)
            self.assertEqual(loaded.work_root, root / "mining-runs/test-pilot")
            self.assertEqual(loaded.ephemeris_cache, root / "tess-ephemeris-cache")

    def test_metrics_path_through_regular_file_parent_is_rejected_without_overwrite(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            payload = selection_payload()
            payload["grid"]["ecliptic_longitude_deg"] = {"values": [0.0]}
            selection_path = root / "selection.json"
            selection_path.write_text(json.dumps(payload), encoding="utf-8")
            blocker = root / "blocker"
            blocker.write_text("not a directory", encoding="utf-8")
            target = root / "metrics.json"
            target.write_text("pre-existing", encoding="utf-8")
            traversal = root / "blocker" / ".." / "metrics.json"
            with self.assertRaisesRegex(ValueError, "non-directory"):
                generate_pilot(selection_path, root / "pilot.json", traversal, coverage_query=lambda ra, dec: [1, 2, 59])
            self.assertEqual(target.read_text(encoding="utf-8"), "pre-existing")

    def test_output_collisions_with_selection_or_metrics_are_rejected_before_writing(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            payload = selection_payload()
            payload["grid"]["ecliptic_longitude_deg"] = {"values": [0.0]}
            selection_path = root / "selection.json"
            selection_path.write_text(json.dumps(payload), encoding="utf-8")
            selection_link = root / "selection-output-link.json"
            selection_link.symlink_to(selection_path)
            with self.assertRaisesRegex(ValueError, "must be distinct"):
                generate_pilot(selection_path, selection_link, root / "metrics.json", coverage_query=lambda ra, dec: [1, 2, 59])
            self.assertEqual(json.loads(selection_path.read_text(encoding="utf-8"))["schema"], "astro-mining-field-selection-v1")

            metrics_target = root / "shared-output.json"
            metrics_link = root / "metrics-link.json"
            metrics_link.symlink_to(metrics_target)
            with self.assertRaisesRegex(ValueError, "must be distinct"):
                generate_pilot(selection_path, metrics_target, metrics_link, coverage_query=lambda ra, dec: [1, 2, 59])
            self.assertFalse(metrics_target.exists())

    def test_symlinked_output_updates_target_and_preserves_rebased_paths(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            payload = selection_payload()
            payload["grid"]["ecliptic_longitude_deg"] = {"values": [0.0]}
            selection_path = root / "selection.json"
            selection_path.write_text(json.dumps(payload), encoding="utf-8")
            target_dir = root / "generated" / "real"
            target_dir.mkdir(parents=True)
            target = target_dir / "pilot.json"
            link = root / "linked-pilot.json"
            link.symlink_to(target)
            generate_pilot(selection_path, link, root / "metrics.json", coverage_query=lambda ra, dec: [1, 2, 59])
            self.assertTrue(link.is_symlink())
            self.assertEqual(link.resolve(), target)
            self.assertTrue(target.is_file())
            loaded = load_config(link)
            self.assertEqual(loaded.experiment_dir, root)
            self.assertEqual(loaded.work_root, root / "mining-runs/test-pilot")

    def test_failed_regeneration_preserves_previous_valid_pilot(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            payload = selection_payload()
            payload["grid"]["ecliptic_longitude_deg"] = {"values": [0.0]}
            selection_path = root / "selection.json"
            selection_path.write_text(json.dumps(payload), encoding="utf-8")
            out = root / "pilot.json"
            metrics = root / "metrics.json"
            coverage = lambda ra, dec: [1, 2, 59]
            generate_pilot(selection_path, out, metrics, coverage_query=coverage)
            original = out.read_text(encoding="utf-8")
            payload["pilot"]["scan_options"] = {"velocity_step": "invalid"}
            selection_path.write_text(json.dumps(payload), encoding="utf-8")
            with self.assertRaises(ValueError):
                generate_pilot(selection_path, out, metrics, coverage_query=coverage)
            self.assertEqual(out.read_text(encoding="utf-8"), original)
            self.assertFalse(any(path.name.endswith(".tmp") for path in root.iterdir()))

    def test_no_selected_fields_writes_selection_evidence_without_invalid_pilot(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            payload = selection_payload()
            payload["grid"]["ecliptic_longitude_deg"] = {"values": [0.0]}
            selection_path = root / "selection.json"
            selection_path.write_text(json.dumps(payload), encoding="utf-8")
            out = root / "pilot.json"
            metrics = root / "metrics.json"
            result = generate_pilot(selection_path, out, metrics, coverage_query=lambda ra, dec: [1])
            self.assertIsNone(result["pilot_config"])
            self.assertFalse(out.exists())
            self.assertEqual(json.loads(metrics.read_text())["pilot_config_status"], "not-generated-no-selected-fields")

    def test_decimal_latitude_endpoint_is_exact_requested_stop(self):
        values = axis_values({"start": 0.2, "stop": 90.0, "step": 0.2}, "latitude")
        self.assertEqual(values[-1], 90.0)
        self.assertEqual(len(values), 450)

    def test_full_circle_decimal_step_does_not_create_duplicate_closing_meridian(self):
        values = axis_values({"start": 0, "stop": 360, "step": 7.2}, "longitude", wrap_longitude=True)
        self.assertEqual(len(values), 50)
        self.assertAlmostEqual(values[-1], 352.8)

    def test_acquisition_only_selection_does_not_apply_dormant_scan_margin(self):
        payload = selection_payload()
        payload["grid"]["ecliptic_longitude_deg"] = {"values": [0.0]}
        payload["selection"]["cutout_size"] = 21
        payload["pilot"]["stages"] = {"acquire": True}
        payload["pilot"]["scan_options"] = {"margin": 20}
        config = dict(payload)
        config["_path"] = Path("/tmp/selection.json")
        self.assertEqual(select_fields(config, coverage_query=lambda ra, dec: [1, 2])["selected_field_count"], 1)

    def test_injection_rejects_cutouts_without_valid_random_starting_positions(self):
        payload = selection_payload()
        payload["grid"]["ecliptic_longitude_deg"] = {"values": [0.0]}
        payload["selection"]["cutout_size"] = 25
        payload["pilot"]["stages"]["injection"] = True
        config = dict(payload)
        config["_path"] = Path("/tmp/selection.json")
        with self.assertRaisesRegex(ValueError, "random injection positions"):
            select_fields(config, coverage_query=lambda ra, dec: [1, 2])
        payload["selection"]["cutout_size"] = 26
        config = dict(payload)
        config["_path"] = Path("/tmp/selection.json")
        self.assertEqual(select_fields(config, coverage_query=lambda ra, dec: [1, 2])["selected_field_count"], 1)

    def test_grid_point_budget_rejects_accidentally_large_service_batches(self):
        payload = selection_payload()
        payload["grid"]["ecliptic_longitude_deg"] = {"start": 0, "stop": 360, "step": 1}
        payload["grid"]["ecliptic_latitude_deg"] = {"values": [-10, 0, 10]}
        payload["selection"]["max_grid_points"] = 500
        config = dict(payload)
        config["_path"] = Path("/tmp/selection.json")
        with self.assertRaisesRegex(ValueError, "exceeding max_grid_points"):
            select_fields(config, coverage_query=lambda ra, dec: [1, 2])

    def test_max_sector_excludes_future_coverage(self):
        payload = selection_payload()
        payload["grid"]["ecliptic_longitude_deg"] = {"values": [0.0]}
        payload["selection"]["max_sector"] = 50
        config = dict(payload)
        config["_path"] = Path("/tmp/selection.json")
        result = select_fields(config, coverage_query=lambda ra, dec: [1, 2, 59])
        self.assertEqual(result["selected_field_count"], 1)
        self.assertEqual(result["fields"][0]["selection"]["selected_sectors"], [1, 2])
        result = select_fields(config, coverage_query=lambda ra, dec: [51, 59])
        self.assertEqual(result["selected_field_count"], 0)

    def test_minimum_separation_is_greedy_after_ranking(self):
        payload = selection_payload()
        payload["selection"]["min_field_separation_deg"] = 30.0
        config = dict(payload)
        config["_path"] = Path("/tmp/selection.json")
        result = select_fields(config, coverage_query=lambda ra, dec: [1, 2, 29, 59])
        self.assertEqual(result["selected_field_count"], 1)

    def test_sector_cache_is_reused_for_default_queryer(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            payload = selection_payload()
            payload["grid"]["ecliptic_longitude_deg"] = {"values": [0.0]}
            payload["coverage"] = {"cache": "sector-cache.json"}
            selection_path = root / "selection.json"
            selection_path.write_text(json.dumps(payload), encoding="utf-8")
            config = load_selection_config(selection_path)
            calls = []
            original = field_selection.default_tesscut_sector_coverage
            try:
                def fake_default(ra, dec):
                    calls.append((ra, dec))
                    return [1, 2, 59]
                field_selection.default_tesscut_sector_coverage = fake_default
                first = select_fields(config)
                second = select_fields(config)
            finally:
                field_selection.default_tesscut_sector_coverage = original
            self.assertEqual(first["selected_field_count"], 1)
            self.assertEqual(second["selected_field_count"], 1)
            self.assertEqual(len(calls), 1)
            self.assertTrue((root / "sector-cache.json").exists())


if __name__ == "__main__":
    unittest.main()
