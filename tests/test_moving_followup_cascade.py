import json
import sys
from pathlib import Path
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiments" / "tess-tno2-sector19"))

import moving_followup_cascade
from gaia_starfield import sha256_file
from moving_followup_cascade import (
    locate_mosaic_scan_inputs,
    ordered_cascade_targets,
    reseed_from_hop_payload,
    run_cascade,
)


def write_mosaic_fixture(root, epoch_label="s61"):
    mosaic_root = root / "mosaic-execution-test"
    mosaic_dir = mosaic_root / f"{epoch_label}-mosaic"
    scan_dir = mosaic_dir / "scan"
    scan_dir.mkdir(parents=True)
    scan_path = scan_dir / "matched-filter-scan-metrics.json"
    fits_path = mosaic_dir / "mosaic-binned.fits"
    scan_path.write_bytes(b"scan metrics")
    fits_path.write_bytes(b"mosaic fits")
    (mosaic_dir / "gaia-cache.ecsv").write_text("gaia")
    (mosaic_dir / "gaia-residual-cache.npz").write_bytes(b"residual")
    manifest_path = mosaic_root / "moving-followup-mosaic-execution-manifest.json"
    manifest = {
        "epochs": {epoch_label: {"mosaic_sidecar_path": str(mosaic_dir / "mosaic-sidecar.json")}},
        "scans": [{
            "epoch_label": epoch_label,
            "scan_metrics_path": str(scan_path),
            "scan_metrics_sha256": sha256_file(scan_path),
            "fits_sha256": sha256_file(fits_path),
        }],
    }
    manifest_path.write_text(json.dumps(manifest))
    return manifest_path, scan_path, fits_path


def test_ordered_cascade_targets_fill_scan_derived_scale(tmp_path):
    scan = tmp_path / "scan.json"
    fits = tmp_path / "cutout.fits"
    scan.write_text(json.dumps({"sector": 61, "reference_epoch_btjd": 10.0, "pixel_scale_deg": 0.0057}))
    fits.write_text("fits")
    rows, order = ordered_cascade_targets(["s61=61:10.0"], [f"s61={scan},{fits}"])
    assert order == ["s61"]
    assert rows["s61"] == {"sector": 61, "reference_epoch_btjd": 10.0, "pixel_scale_deg": 0.0057}


def test_locate_mosaic_scan_inputs_validates_exact_payloads(tmp_path):
    manifest_path, scan_path, fits_path = write_mosaic_fixture(tmp_path)
    validation = {"inputs": {"mosaic_execution_manifest_sha256": sha256_file(manifest_path)}}
    rows = locate_mosaic_scan_inputs(tmp_path, validation, "s61")
    assert rows["scan_path"] == scan_path
    assert rows["fits_path"] == fits_path
    fits_path.write_bytes(b"corrupted")
    with pytest.raises(Exception, match="hash mismatch"):
        locate_mosaic_scan_inputs(tmp_path, validation, "s61")


def test_reseed_from_hop_payload_extracts_match_rank_and_consistency():
    payload = {
        "selected_chain": {
            "epoch_matches": {
                "s61": {"candidate": {"rank": 3, "paper_consistency_passed": True, "raw_matched_filter_snr": 9.0}}
            }
        }
    }
    assert reseed_from_hop_payload(payload, "s61") == {
        "candidate_rank": 3,
        "paper_consistency_passed": True,
        "raw_matched_filter_snr": 9.0,
    }
    assert reseed_from_hop_payload({"selected_chain": None}, "s61") is None


def closed_loop_payload(epoch_label, rank=None, linked=True):
    selected = None
    if linked:
        selected = {"epoch_matches": {epoch_label: {"candidate": {"rank": rank, "paper_consistency_passed": False}}}}
    return {
        "inputs": {"candidate_rank": rank or 1},
        "chain_outcome": {"status": "linked" if linked else "no_complete_chain", "reason": None},
        "chain_quality": {"triage_status": "unconfirmed_or_rejected", "flags": ["fewer_than_two_independent_followup_epochs"]},
        "selected_chain": selected,
        "execution": {
            "scan_metrics_sha256_by_epoch": {epoch_label: ["0" * 64]},
            "acquisition_cost": {"window_count": 1, "requested_pixels_per_cadence": 7225},
        },
    }


def test_run_cascade_reseeds_and_preserves_positive_scan_evidence(tmp_path, monkeypatch):
    initial_scan = tmp_path / "discovery-scan.json"
    initial_fits = tmp_path / "discovery.fits"
    gaia = tmp_path / "gaia.ecsv"
    residual = tmp_path / "residual.npz"
    ephemeris = tmp_path / "ephemeris"
    for path in (initial_scan, initial_fits, gaia, residual):
        path.write_text("input")
    ephemeris.mkdir()
    target_epochs = {
        "s61": {"sector": 61, "reference_epoch_btjd": 10.0, "pixel_scale_deg": 0.005},
        "s34": {"sector": 34, "reference_epoch_btjd": 20.0, "pixel_scale_deg": 0.005},
    }
    calls = []
    mosaic_inputs = {
        "s61": {
            "scan_path": tmp_path / "s61-scan.json",
            "fits_path": tmp_path / "s61.fits",
            "gaia_cache_path": gaia,
            "residual_cache_path": residual,
            "cache_inputs_complete": True,
        },
        "s34": {
            "scan_path": tmp_path / "s34-scan.json",
            "fits_path": tmp_path / "s34.fits",
            "gaia_cache_path": gaia,
            "residual_cache_path": residual,
            "cache_inputs_complete": True,
        },
    }
    for rows in mosaic_inputs.values():
        rows["scan_path"].write_text("scan")
        rows["fits_path"].write_text("fits")

    def fake_closed_loop(**kwargs):
        epoch_label = next(iter(kwargs["target_epochs"]))
        rank = kwargs["candidate_rank"]
        assert kwargs["candidate_population"] == "scan_state"
        calls.append((epoch_label, rank, kwargs["discovery_scan_path"]))
        kwargs["output_root"].mkdir(parents=True, exist_ok=True)
        (kwargs["output_root"] / "moving-followup-closed-loop-validation.json").write_text("{}")
        if epoch_label == "s61":
            return closed_loop_payload(epoch_label, rank=3, linked=True)
        return closed_loop_payload(epoch_label, rank=None, linked=False)

    def fake_infer(*args, **kwargs):
        response_path = args[5]
        response_path.write_text('{"response":true}')
        return {}, [100.0]

    def fake_joint(*args, **kwargs):
        kwargs["out_path"].write_text('{"joint":true}')
        return {
            "chain_outcome": {"status": "linked", "reason": None, "missing_epochs": []},
            "chain_quality": {"triage_status": "reviewable_lead", "flags": []},
            "selected_chain": {"score": 1.0},
        }

    monkeypatch.setattr(moving_followup_cascade, "run_closed_loop", fake_closed_loop)
    monkeypatch.setattr(
        moving_followup_cascade,
        "locate_mosaic_scan_inputs",
        lambda hop_root, payload, epoch_label, extra_search_roots=None: mosaic_inputs[epoch_label],
    )
    monkeypatch.setattr(moving_followup_cascade, "infer_response_rho_grid", fake_infer)
    monkeypatch.setattr(moving_followup_cascade, "evaluate_preexisting_scan_link", fake_joint)

    payload = run_cascade(
        output_root=tmp_path / "cascade",
        discovery_scan_path=initial_scan,
        discovery_fits_path=initial_fits,
        gaia_cache_path=gaia,
        residual_cache_path=residual,
        ephemeris_cache_dir=ephemeris,
        target_epochs=target_epochs,
        target_order=["s61", "s34"],
        candidate_rank=1,
    )
    assert [(row[0], row[1]) for row in calls] == [("s61", 1), ("s34", 3)]
    assert calls[1][2] == mosaic_inputs["s61"]["scan_path"]
    assert payload["final_status"] == "cascade_reviewable_lead"
    assert payload["hop_outcomes"][0]["matched_candidate_rank"] == 3
    assert payload["hop_outcomes"][1]["status"] == "no_complete_chain"
    assert payload["inputs"]["acquired_scan_sha256_by_epoch"].keys() == {"s61", "s34"}


def test_parse_target_order():
    assert moving_followup_cascade.parse_target_order("s61,s34,s7") == ["s61", "s34", "s7"]
    assert moving_followup_cascade.parse_target_order("") is None


def test_locate_mosaic_scan_inputs_searches_extra_cache_roots(tmp_path):
    external = tmp_path / "external"
    hop_root = tmp_path / "empty-hop"
    hop_root.mkdir()
    manifest_path, scan_path, _ = write_mosaic_fixture(external / "hop-01-s61-rank-1")
    validation = {"inputs": {"mosaic_execution_manifest_sha256": sha256_file(manifest_path)}}
    with pytest.raises(Exception, match="no mosaic execution manifest"):
        locate_mosaic_scan_inputs(hop_root, validation, "s61")
    rows = locate_mosaic_scan_inputs(hop_root, validation, "s61", extra_search_roots=[external])
    assert rows["scan_path"] == scan_path


def test_ordered_cascade_targets_requires_pixel_scale(tmp_path):
    scan = tmp_path / "scan.json"
    fits = tmp_path / "cutout.fits"
    scan.write_text(json.dumps({"sector": 61, "reference_epoch_btjd": 10.0}))
    fits.write_text("fits")
    with pytest.raises(ValueError, match="missing pixel_scale_deg"):
        ordered_cascade_targets([], [f"s61={scan},{fits}"])



def test_scan_state_production_detection_accepts_consistency_failed_rank():
    from moving_followup_response import production_detection

    metrics = {
        "post_selection_consistency_filtered_candidates": [{"rank": 1, "x": 0, "y": 0, "vx": 0.0, "vy": 0.0}],
        "post_selection_candidate_matched_calibrations": [{"rank": 9, "x": 1, "y": 2, "vx": 0.1, "vy": 0.2}],
    }
    with pytest.raises(ValueError, match="consistency-filtered candidate rank 9"):
        production_detection(metrics, candidate_rank=9)
    assert production_detection(metrics, candidate_rank=9, candidate_population="scan_state") == {
        "rank": 9, "x": 1, "y": 2, "vx": 0.1, "vy": 0.2,
    }



def test_locate_mosaic_scan_inputs_preserves_scan_evidence_without_residual_cache(tmp_path):
    manifest_path, scan_path, _ = write_mosaic_fixture(tmp_path)
    (scan_path.parent.parent / "gaia-residual-cache.npz").unlink()
    validation = {"inputs": {"mosaic_execution_manifest_sha256": sha256_file(manifest_path)}}
    rows = locate_mosaic_scan_inputs(tmp_path, validation, "s61")
    assert rows["scan_path"] == scan_path
    assert rows["cache_inputs_complete"] is False



def test_main_preserves_explicit_order_for_default_targets(monkeypatch):
    captured = {}

    def fake_run_cascade(**kwargs):
        captured.update(kwargs)
        return {"final_status": "x", "status_counts": {}, "executed_target_epochs": []}

    monkeypatch.setattr(moving_followup_cascade, "run_cascade", fake_run_cascade)
    moving_followup_cascade.main(["--target-order", "s73,s59"])
    assert captured["target_epochs"] is None
    assert captured["target_order"] == ["s73", "s59"]


def test_incomplete_reseed_cache_is_error_in_strict_mode(tmp_path, monkeypatch):
    for name in ("scan.json", "fits.fits", "gaia.ecsv", "residual.npz"):
        (tmp_path / name).write_text("input")
    ephemeris = tmp_path / "ephemeris"
    ephemeris.mkdir()

    def fake_closed_loop(**kwargs):
        kwargs["output_root"].mkdir(parents=True, exist_ok=True)
        (kwargs["output_root"] / "moving-followup-closed-loop-validation.json").write_text("{}")
        return closed_loop_payload("s61", rank=1, linked=True)

    monkeypatch.setattr(moving_followup_cascade, "run_closed_loop", fake_closed_loop)
    monkeypatch.setattr(
        moving_followup_cascade,
        "locate_mosaic_scan_inputs",
        lambda *args, **kwargs: {
            "scan_path": tmp_path / "scan.json",
            "fits_path": tmp_path / "fits.fits",
            "gaia_cache_path": tmp_path / "gaia.ecsv",
            "residual_cache_path": tmp_path / "residual.npz",
            "cache_inputs_complete": False,
        },
    )
    with pytest.raises(moving_followup_cascade.CascadeEvidenceError, match="reseed cache evidence unavailable"):
        run_cascade(
            output_root=tmp_path / "cascade",
            discovery_scan_path=tmp_path / "scan.json",
            discovery_fits_path=tmp_path / "fits.fits",
            gaia_cache_path=tmp_path / "gaia.ecsv",
            residual_cache_path=tmp_path / "residual.npz",
            ephemeris_cache_dir=ephemeris,
            target_epochs={
                "s61": {"sector": 61, "reference_epoch_btjd": 10.0, "pixel_scale_deg": 0.005},
                "s34": {"sector": 34, "reference_epoch_btjd": 20.0, "pixel_scale_deg": 0.005},
            },
            target_order=["s61", "s34"],
            continue_on_error=False,
        )
