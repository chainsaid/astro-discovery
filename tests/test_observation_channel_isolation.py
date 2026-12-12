"""Regression tests for independent TESS observation channels."""
import hashlib
import json
import sys
import tempfile
import unittest
import zipfile
from pathlib import Path
from unittest.mock import patch

import numpy as np
from astropy.io import fits
from astropy.wcs import WCS

EXPERIMENT = Path(__file__).resolve().parents[1] / "experiments" / "tess-tno2-sector19"
sys.path.insert(0, str(EXPERIMENT))

import production_chain_validation as production
import image_likelihood_measurement as measurement
from astro_discovery.mining import build_plan, load_config
from astro_discovery.mining.planner import PilotPlan, PlannedStage
from astro_discovery.mining.runner import fingerprint_path, run_plan
from astro_discovery.mining.tesscut import materialize_tesscut_download


class ChannelIsolationTest(unittest.TestCase):
    def setUp(self):
        root = tempfile.TemporaryDirectory()
        self.addCleanup(root.cleanup)
        self.root = Path(root.name)

    def observation(self, label, start, sector, *, change_header=None):
        path = self.root / f"{label}.fits"
        primary = fits.PrimaryHDU()
        primary.header["SECTOR"] = sector
        primary.header["CAMERA"] = 1
        primary.header["CCD"] = 4
        primary.header["BJDREFI"] = 2457000
        primary.header["TIMESYS"] = "TDB"
        if change_header:
            primary.header["OBSERVER"] = change_header
        time = fits.Column(name="TIME", format="D", array=[start, start + 1, start + 2])
        wcs = WCS(naxis=2)
        wcs.wcs.ctype = ["RA---TAN", "DEC--TAN"]
        wcs.wcs.crval = [80.0, 39.0]
        wcs.wcs.crpix = [1.0, 1.0]
        wcs.wcs.cdelt = [-0.005, 0.005]
        aperture = fits.ImageHDU(np.zeros((2, 2), dtype=np.int16), header=wcs.to_header())
        fits.HDUList([primary, fits.BinTableHDU.from_columns([time]), aperture]).writeto(path)
        scan_path = self.root / f"{label}.json"
        scan_path.write_text(json.dumps({
            "schema": "tno2-matched-filter-scan-v2-truthfree",
            "sector": sector,
            "reference_epoch_btjd": start + 1,
            "fits_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        }), encoding="utf-8")
        return path, scan_path

    def config(self, epochs):
        path = self.root / "config.json"
        path.write_text(json.dumps({
            "schema": "astro-mining-pilot-config-v1", "name": "isolation",
            "paths": {"work_root": "work"},
            "stages": {"chain": True, "measurement": True},
            "epochs": epochs,
        }), encoding="utf-8")
        return path

    def test_plan_rejects_one_input_reused_under_two_labels(self):
        first = {"label": "first", "sector": 19, "fits": "same.fits", "scan_metrics": "a.json"}
        second = {"label": "second", "sector": 59, "fits": "same.fits", "scan_metrics": "b.json"}
        with self.assertRaisesRegex(ValueError, "same FITS"):
            load_config(self.config([first, second]))

    def test_precomputed_channels_do_not_write_caches_beside_input_metrics(self):
        first = {"label": "first", "sector": 19, "fits": "a.fits", "scan_metrics": "inputs/first/a.json"}
        second = {"label": "second", "sector": 59, "fits": "b.fits", "scan_metrics": "inputs/second/b.json"}
        plan = build_plan(load_config(self.config([first, second])))
        for stage in (stage for stage in plan.stages if stage.name.startswith("measurement:")):
            self.assertTrue(stage.optional_inputs)
            self.assertTrue(all(Path(path).is_relative_to(plan.work_root) for path in stage.optional_inputs))

    def test_epoch_label_cannot_escape_channel_directory(self):
        path = self.config([
            {"label": "..", "sector": 19, "fits": "a.fits", "scan_metrics": "a.json"},
            {"label": "valid", "sector": 59, "fits": "b.fits", "scan_metrics": "b.json"},
        ])
        with self.assertRaisesRegex(ValueError, "invalid epoch label"):
            load_config(path)

    def test_stage_state_does_not_collide_between_channels(self):
        stages = tuple(PlannedStage(name, ("python",)) for name in ("scan:a-b:c", "scan:a:b-c"))
        plan = PilotPlan("collision", self.root / "config.json", self.root / "work", stages)
        self.assertNotEqual(fingerprint_path(plan, stages[0]), fingerprint_path(plan, stages[1]))

    def test_production_link_rejects_benchmark_scan_artifact(self):
        image, metrics = self.observation("first", 1000, 19)
        payload = json.loads(metrics.read_text())
        metrics.write_text(json.dumps({**payload, "schema": "tno2-post-selection-truth-score"}))
        with self.assertRaisesRegex(ValueError, "truth-free"):
            production.prepare_production_epoch("first", image, metrics)

    def test_missing_image_hash_is_rejected(self):
        image, metrics = self.observation("first", 1000, 19)
        with self.assertRaisesRegex(ValueError, "fits_sha256"):
            production.validate_scan_fits_identity({}, image, metrics)

    def test_rewritten_fits_with_same_observations_cannot_be_linked(self):
        first = self.observation("first", 1000, 19)
        # Rewriting the header changes the bytes and hash, not the exposures.
        second = self.observation("second", 1000, 19, change_header="other")
        prepared = [
            production.prepare_production_epoch(label, *paths)
            for label, paths in (("first", first), ("second", second))
        ]
        with patch.object(production.le, "attach_observer_projection") as project:
            with self.assertRaisesRegex(ValueError, "overlap"):
                production.link_production_epochs(prepared)
            project.assert_not_called()

    def test_disjoint_observations_pass_the_check(self):
        first = self.observation("first", 1000, 19)
        second = self.observation("second", 1100, 20)
        prepared = [
            production.prepare_production_epoch(label, *paths)
            for label, paths in (("first", first), ("second", second))
        ]
        with patch.object(production.le, "attach_observer_projection") as project:
            linked, _ = production.link_production_epochs(prepared)
            self.assertEqual(linked, [])
            project.assert_called_once()

    def test_measurement_rejects_replaced_scan_before_image_processing(self):
        first = self.observation("first", 1000, 19)
        second = self.observation("second", 1100, 20)
        chain = self.root / "chain.json"
        with patch.object(production.le, "attach_observer_projection"), patch.object(sys, "argv", [
            "chain", "--epoch", "first", *map(str, first), "--epoch", "second", *map(str, second),
            "--out", str(chain),
        ]):
            production.main()
        original = json.loads(first[1].read_text(encoding="utf-8"))
        # Same image and position metadata, but not the scan that produced this chain.
        argv = [
            "measurement", str(first[0]), "--scan-metrics", str(first[1]),
            "--production-chain-metrics", str(chain), "--allow-missing-chain",
            "--chain-epoch-label", "first", "--out", str(self.root / "measurement.json"),
        ]
        with patch.object(sys, "argv", argv):
            measurement.main()  # No candidate is acceptable when the input binding matches.
            chain_original = chain.read_text(encoding="utf-8")
            chain.write_text(json.dumps({**json.loads(chain_original), "schema": "benchmark"}))
            with self.assertRaisesRegex(ValueError, "truth-free"):
                measurement.main()
            chain.write_text(chain_original, encoding="utf-8")
            first[1].write_text(json.dumps({**original, "new_scan": True}), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "scan metrics hash"):
                measurement.main()

    def test_second_archive_never_reuses_first_archives_fits(self):
        output = self.root / "cutout.fits"
        for name, member, data in (("old", "a.fits", b"old"), ("new", "z.fits", b"new")):
            archive = self.root / f"{name}.zip"
            with zipfile.ZipFile(archive, "w") as writer:
                writer.writestr(member, data)
            materialize_tesscut_download(archive, output)
        self.assertEqual(output.read_bytes(), b"new")

    def test_stale_output_is_not_accepted_after_noop_stage(self):
        old = self.root / "result.json"
        old.write_text("old", encoding="utf-8")
        stage = PlannedStage("write", (sys.executable, "-c", "pass"), outputs=(str(old),))
        plan = PilotPlan("rerun", self.root / "config.json", self.root / "work", (stage,))
        result = run_plan(plan, force=True)
        self.assertEqual(result["stages"][0]["status"], "failed-missing-outputs")
        self.assertEqual(old.read_text(encoding="utf-8"), "old")
