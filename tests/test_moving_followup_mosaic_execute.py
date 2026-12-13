import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiments" / "tess-tno2-sector19"))

from moving_followup_mosaic_execute import (
    group_acquisitions,
    mosaic_epoch_dirname,
    mosaic_manifest_filename,
    mosaic_sidecar_matches,
    write_stable_manifest,
)


def test_group_acquisitions_sorts_windows_by_epoch():
    manifest = {
        "acquisitions": [
            {"epoch_label": "s73", "window_index": 2, "fits_sha256": "c"},
            {"epoch_label": "s59", "window_index": 1, "fits_sha256": "b"},
            {"epoch_label": "s73", "window_index": 0, "fits_sha256": "a"},
        ]
    }
    groups = group_acquisitions(manifest)
    assert [row["window_index"] for row in groups["s73"]] == [0, 2]
    assert [row["fits_sha256"] for row in groups["s59"]] == ["b"]


def test_mosaic_sidecar_matches_current_inputs(tmp_path):
    mosaic_fits = tmp_path / "mosaic-binned.fits"
    mosaic_fits.write_bytes(b"mosaic")
    import hashlib

    mosaic_hash = hashlib.sha256(b"mosaic").hexdigest()
    sidecar = tmp_path / "mosaic-sidecar.json"
    sidecar.write_text(json.dumps({
        "bin_hours": 3.0,
        "mosaic_fits_sha256": mosaic_hash,
        "tiles": [{"sha256": "a"}, {"sha256": "b"}],
    }))
    acquisitions = [
        {"fits_sha256": "a"},
        {"fits_sha256": "b"},
    ]
    assert mosaic_sidecar_matches(sidecar, acquisitions, mosaic_fits, 3.0)
    assert not mosaic_sidecar_matches(sidecar, acquisitions, mosaic_fits, 2.0)
    acquisitions[1]["fits_sha256"] = "changed"
    assert not mosaic_sidecar_matches(sidecar, acquisitions, mosaic_fits, 3.0)


def test_validate_mosaic_scan_lineage_binds_metrics_to_mosaic_and_source(tmp_path):
    import hashlib
    import pytest
    from moving_followup_mosaic import validate_mosaic_scan_lineage

    mosaic_fits = tmp_path / "mosaic-binned.fits"
    mosaic_fits.write_bytes(b"mosaic")
    mosaic_hash = hashlib.sha256(b"mosaic").hexdigest()
    scan_metrics = tmp_path / "scan" / "matched-filter-scan-metrics.json"
    scan_metrics.parent.mkdir()
    scan_metrics.write_text(json.dumps({"fits_sha256": mosaic_hash}))
    metrics_hash = hashlib.sha256(scan_metrics.read_bytes()).hexdigest()
    sidecar = tmp_path / "mosaic-sidecar.json"
    sidecar.write_text(json.dumps({"mosaic_fits_sha256": mosaic_hash, "tiles": [{"sha256": "tile-a"}]}))
    source_manifest = tmp_path / "source.json"
    source_payload = {"acquisitions": [{"epoch_label": "s59", "window_index": 0, "fits_sha256": "tile-a"}]}
    source_manifest.write_text(json.dumps(source_payload))
    source_hash = hashlib.sha256(json.dumps(source_payload).encode()).hexdigest()
    scan_row = {"scan_metrics_sha256": metrics_hash, "fits_sha256": mosaic_hash, "epoch_label": "s59"}
    mosaic_info = {"mosaic_sidecar_path": str(sidecar)}
    mosaic_manifest = {"source_execution_manifest_sha256": source_hash}

    result = validate_mosaic_scan_lineage(
        scan_row, mosaic_info, scan_metrics,
        source_manifest_path=source_manifest, mosaic_manifest=mosaic_manifest,
    )
    assert result["mosaic_fits_sha256"] == mosaic_hash

    bad_manifest = dict(mosaic_manifest, source_execution_manifest_sha256="bad")
    with pytest.raises(ValueError, match="source execution manifest"):
        validate_mosaic_scan_lineage(
            scan_row, mosaic_info, scan_metrics,
            source_manifest_path=source_manifest, mosaic_manifest=bad_manifest,
        )


def test_mosaic_epoch_dirname_preserves_default_and_separates_other_binning():
    assert mosaic_epoch_dirname("s59", 3.0) == "s59-mosaic"
    assert mosaic_epoch_dirname("s59", 2.0) == "s59-mosaic-bin2h"
    assert mosaic_epoch_dirname("s59", 2.5) == "s59-mosaic-bin2p5h"


def test_mosaic_manifest_filename_separates_alternate_binning():
    assert mosaic_manifest_filename(3.0) == "moving-followup-mosaic-execution-manifest.json"
    assert mosaic_manifest_filename(2.5) == "moving-followup-mosaic-execution-bin2p5h-manifest.json"


def test_validate_mosaic_plan_lineage_rejects_unrelated_plan(tmp_path):
    import hashlib
    import pytest
    from moving_followup_mosaic import validate_mosaic_plan_lineage

    plan = tmp_path / "plan.json"
    plan.write_text(json.dumps({"rho_grid_au": [40.0]}))
    source = tmp_path / "source.json"
    source.write_text(json.dumps({"plan_sha256": hashlib.sha256(plan.read_bytes()).hexdigest()}))
    assert validate_mosaic_plan_lineage(plan, source) == hashlib.sha256(plan.read_bytes()).hexdigest()
    plan.write_text(json.dumps({"rho_grid_au": [50.0]}))
    with pytest.raises(ValueError, match="does not match the plan"):
        validate_mosaic_plan_lineage(plan, source)


def test_write_stable_manifest_preserves_cache_identity_across_runtime_changes(tmp_path):
    path = tmp_path / "manifest.json"
    first = {"artifact_type": "x", "scans": [{"epoch_label": "s59"}], "runtime_seconds": 1.0}
    second = {"artifact_type": "x", "scans": [{"epoch_label": "s59"}], "runtime_seconds": 99.0}
    written = write_stable_manifest(first, path)
    first_bytes = path.read_bytes()
    cached = write_stable_manifest(second, path)
    assert cached == written
    assert path.read_bytes() == first_bytes
    changed = write_stable_manifest({**second, "scans": [{"epoch_label": "s73"}]}, path)
    assert changed["scans"] == [{"epoch_label": "s73"}]
    assert path.read_bytes() != first_bytes
