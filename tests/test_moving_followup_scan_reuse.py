import json
import sys
from pathlib import Path
from unittest import mock

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiments" / "tess-tno2-sector19"))

from gaia_starfield import sha256_file
from moving_followup_scan_reuse import (
    evaluate_preexisting_scan_link,
    parse_target_scan_spec,
    scan_derived_target_epochs,
)


def test_parse_target_scan_spec_and_derive_epochs(tmp_path):
    scan = tmp_path / "scan.json"
    fits = tmp_path / "cutout.fits"
    scan.write_text(json.dumps({"sector": 61, "reference_epoch_btjd": 2975.5, "pixel_scale_deg": 0.005}))
    fits.write_text("fits")
    label, spec = parse_target_scan_spec(f"s61={scan},{fits}")
    assert label == "s61"
    assert spec == {"scan_path": scan, "fits_path": fits}
    assert scan_derived_target_epochs({"s61": spec}) == {
        "s61": {"sector": 61, "reference_epoch_btjd": 2975.5, "pixel_scale_deg": 0.005}
    }


def test_scan_reuse_rejects_target_duplicating_discovery_sector(tmp_path):
    fits = tmp_path / "discovery.fits"
    fits.write_text("discovery bytes")
    scan = tmp_path / "discovery-scan.json"
    scan.write_text(json.dumps({
        "sector": 88,
        "reference_epoch_btjd": 3705.0,
        "center_ra": 119.0,
        "center_dec": 5.5,
        "fits_sha256": sha256_file(fits),
        "post_selection_consistency_filtered_candidates": [{"rank": 1, "x": 1, "y": 2, "vx": 1.0, "vy": 0.0}],
    }))
    target_scan = tmp_path / "target-scan.json"
    target_fits = tmp_path / "target.fits"
    target_scan.write_text("{}")
    target_fits.write_text("target")
    duplicate_metrics = {"sector": 88, "reference_epoch_btjd": 3000.0}
    with mock.patch("moving_followup_scan_reuse.load_wcs", return_value=object()), mock.patch(
        "moving_followup_scan_reuse.load_existing_scan_epoch",
        return_value=(duplicate_metrics, object(), [], "0" * 64),
    ):
        with pytest.raises(ValueError, match="duplicates sector 88"):
            evaluate_preexisting_scan_link(
                scan, fits,
                {"s88b": {"scan_path": target_scan, "fits_path": target_fits}},
                tmp_path / "ephemeris", [100.0], candidate_rank=1,
            )
