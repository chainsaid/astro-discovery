import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiments" / "tess-tno2-sector19"))

from moving_followup_archive import write_ztf_chain_adapter


def test_write_ztf_chain_adapter_preserves_scan_state_lineage(tmp_path):
    validation = {
        "schema": "astro-moving-followup-scan-reuse-validation-v1",
        "inputs": {"candidate_rank": 1, "discovery_scan_sha256": "d" * 64},
        "candidate_counts": {"s61": 10, "s34": 8},
        "selected_chain": {
            "distance_au": 116.5,
            "score": 19.6,
            "epoch_matches": {
                "s61": {"candidate": {"rank": 1}},
                "s34": {"candidate": {"rank": 9}},
            },
        },
    }
    path = tmp_path / "joint.json"
    path.write_text(json.dumps(validation))
    out = tmp_path / "adapter.json"
    payload = write_ztf_chain_adapter(path, "s88", out)
    assert payload["schema"] == "astro-moving-followup-ztf-chain-adapter-v1"
    assert payload["epoch_ranks"] == {"s88": 1, "s34": 9, "s61": 1}
    assert payload["source_joint_validation"]["path"] == "joint.json"
    assert payload["top_physical_chain"]["scan_state_distance_au"] == 116.5
    assert json.loads(out.read_text()) == payload


def test_write_ztf_chain_adapter_requires_selected_chain(tmp_path):
    path = tmp_path / "joint.json"
    path.write_text(json.dumps({
        "schema": "astro-moving-followup-scan-reuse-validation-v1",
        "inputs": {"candidate_rank": 1},
        "selected_chain": None,
    }))
    with pytest.raises(ValueError, match="without a selected chain"):
        write_ztf_chain_adapter(path, "s88", tmp_path / "adapter.json")


def test_ztf_validate_rejects_adapter_scan_mismatch(tmp_path):
    import ztf_validate

    scan = tmp_path / "scan.json"
    fits = tmp_path / "image.fits"
    scan.write_bytes(b"scan")
    fits.write_bytes(b"fits")
    adapter = tmp_path / "adapter.json"
    adapter.write_text(json.dumps({
        "schema": "astro-moving-followup-ztf-chain-adapter-v1",
        "inputs": {
            "discovery_scan_sha256": "0" * 64,
            "discovery_fits_sha256": "0" * 64,
            "target_scan_sha256_by_epoch": {},
            "target_fits_sha256_by_epoch": {},
        },
    }))
    with pytest.raises(ValueError, match="scan metrics hash does not match"):
        ztf_validate.validate_moving_followup_adapter_lineage(adapter, [("s88", fits, scan)])


def test_ztf_validate_adapter_lineage_records_exact_hashes(tmp_path):
    import ztf_validate

    scan = tmp_path / "scan.json"
    fits = tmp_path / "image.fits"
    scan.write_bytes(b"scan")
    fits.write_bytes(b"fits")
    scan_hash = ztf_validate.sha256_file(scan)
    fits_hash = ztf_validate.sha256_file(fits)
    adapter = tmp_path / "adapter.json"
    adapter.write_text(json.dumps({
        "schema": "astro-moving-followup-ztf-chain-adapter-v1",
        "inputs": {
            "discovery_scan_sha256": scan_hash,
            "discovery_fits_sha256": fits_hash,
            "target_scan_sha256_by_epoch": {},
            "target_fits_sha256_by_epoch": {},
        },
    }))
    row = ztf_validate.validate_moving_followup_adapter_lineage(adapter, [("s88", fits, scan)])
    assert row["adapter_lineage_validated"] is True
    assert row["epochs"]["s88"] == {"role": "discovery", "scan_metrics_sha256": scan_hash, "fits_sha256": fits_hash}


def test_ztf_adapter_uses_unfiltered_scan_state_candidates():
    import ztf_validate

    assert ztf_validate.ephemeris_candidate_set({
        "schema": "astro-moving-followup-ztf-chain-adapter-v1",
    }) == "moving_followup_scan_state"
    assert ztf_validate.ephemeris_candidate_set({"candidate_set": "forward_time"}) == "forward_time"


def test_ztf_adapter_lineage_rejects_duplicate_epoch_labels(tmp_path):
    import ztf_validate

    scan = tmp_path / "scan.json"
    fits = tmp_path / "image.fits"
    scan.write_bytes(b"scan")
    fits.write_bytes(b"fits")
    scan_hash = ztf_validate.sha256_file(scan)
    fits_hash = ztf_validate.sha256_file(fits)
    adapter = tmp_path / "adapter.json"
    adapter.write_text(json.dumps({
        "schema": "astro-moving-followup-ztf-chain-adapter-v1",
        "inputs": {
            "discovery_scan_sha256": scan_hash,
            "discovery_fits_sha256": fits_hash,
            "target_scan_sha256_by_epoch": {},
            "target_fits_sha256_by_epoch": {},
        },
    }))
    with pytest.raises(ValueError, match="duplicate epoch labels"):
        ztf_validate.validate_moving_followup_adapter_lineage(adapter, [("s88", fits, scan), ("s88", fits, scan)])
