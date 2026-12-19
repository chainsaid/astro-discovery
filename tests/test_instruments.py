import json
import tempfile
import unittest
from pathlib import Path

from astro_discovery.mining.instruments import (
    INSTRUMENT_CONFIG_SCHEMA,
    load_instrument,
    read_instrument_config,
    tess,
    write_instrument_config,
    ztf,
)


class InstrumentConfigTest(unittest.TestCase):
    def test_tess_block_matches_production_constants(self):
        config = tess()
        self.assertEqual(config.name, "tess")
        self.assertEqual(config.pixel_scale_arcsec, 21.0)
        self.assertEqual(config.cutout_size, 85)
        self.assertEqual(config.cutout_size_unit, "px")
        self.assertEqual(config.observer, "spacecraft")
        self.assertEqual(config.filter_sigma_px, 0.8)
        self.assertEqual(config.background_outlier_sigma, 3.0)
        self.assertEqual(config.schema, INSTRUMENT_CONFIG_SCHEMA)

    def test_ztf_block_matches_confirmation_constants(self):
        config = ztf()
        self.assertEqual(config.name, "ztf")
        self.assertEqual(config.pixel_scale_arcsec, 1.01)
        self.assertEqual(config.cutout_size, 400)
        self.assertEqual(config.cutout_size_unit, "arcsec")
        self.assertEqual(config.observer, "geocentric")
        self.assertEqual(config.difference_image_product, "scimrefdiffimg.fits.fz")

    def test_roundtrip_through_json(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "instrument.json"
            write_instrument_config(ztf(), path)
            loaded = read_instrument_config(path)
            self.assertEqual(loaded, ztf())
            payload = json.loads(path.read_text(encoding="utf-8"))
            self.assertEqual(payload["schema"], INSTRUMENT_CONFIG_SCHEMA)

    def test_unknown_instrument_raises(self):
        with self.assertRaises(ValueError):
            load_instrument("decam-not-yet-registered")

    def test_new_instrument_needs_only_a_config_block(self):
        # Registration pattern: a factory returning an InstrumentConfig is sufficient
        # for the scan/confirmation constant surface; acquisition adapters remain
        # per-instrument code (documented gap in investigations/instrument-config-layer).
        from astro_discovery.mining.instruments import InstrumentConfig, REGISTRY

        REGISTRY["test-inst"] = lambda: InstrumentConfig(
            name="test-inst", pixel_scale_arcsec=0.5, cutout_size=200,
            cutout_size_unit="arcsec", observer="geocentric",
        )
        try:
            config = load_instrument("test-inst")
            self.assertEqual(config.pixel_scale_arcsec, 0.5)
        finally:
            del REGISTRY["test-inst"]


if __name__ == "__main__":
    unittest.main()
