import json
import sys
from unittest import mock
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiments" / "tess-tno2-sector19"))

from moving_followup_closed_loop import (
    content_addressed_copy,
    execute_or_reuse_acquisitions,
    execute_or_reuse_mosaic,
    acquisition_cost_exceeds,
    execution_manifest_matches_plan,
    link_closed_loop,
    plan_acquisition_cost,
    parse_target_epoch_spec,
    planned_acquisition_inputs,
)
from moving_followup_link import NoCompleteChainError, evaluate_chain_quality, score_multiepoch_candidates
from moving_followup_replan import plan_response_followup, plan_tangent_reference
from moving_followup_response import emit_tracklet_response, response_input_identity, write_stable_response


def planned_window(window_index=0, ra=82.0, dec=39.0):
    return {
        "window_index": window_index,
        "center_ra_deg": ra,
        "center_dec_deg": dec,
    }


def test_planned_acquisition_inputs_and_execution_cache_matching(tmp_path):
    plan = {
        "epochs": {
            "s59": {
                "sector": 59,
                "cutout_size_px": 85,
                "windows": [planned_window(1, 82.1, 39.1), planned_window(0)],
            }
        }
    }
    rows = planned_acquisition_inputs(plan)
    assert [row["window_index"] for row in rows] == [1, 0]
    assert rows[0]["size_px"] == [85, 85]
    manifest = {"acquisitions": []}
    for row in sorted(rows, key=lambda item: item["window_index"]):
        fits_path = tmp_path / f"cutout-{row['window_index']}.fits"
        fits_path.write_bytes(b"fits")
        manifest["acquisitions"].append({
            "epoch_label": row["epoch_label"],
            "window_index": row["window_index"],
            "fits_path": str(fits_path),
            "fits_bytes": fits_path.stat().st_size,
            "inputs": {
                "sector": row["sector"],
                "ra_deg": row["ra_deg"],
                "dec_deg": row["dec_deg"],
                "size_px": row["size_px"][0],
            },
        })
    path = tmp_path / "execution.json"
    path.write_text(json.dumps(manifest))
    assert execution_manifest_matches_plan(path, plan)
    manifest["acquisitions"][0]["inputs"]["ra_deg"] += 1e-8
    path.write_text(json.dumps(manifest))
    assert not execution_manifest_matches_plan(path, plan)


def test_execution_manifest_reuses_only_when_fits_payload_exists(tmp_path):
    plan = {"epochs": {"s59": {"sector": 59, "cutout_size_px": 85, "windows": [planned_window(0)]}}}
    row = planned_acquisition_inputs(plan)[0]
    fits_path = tmp_path / "cutout.fits"
    fits_path.write_bytes(b"fits")
    manifest = {
        "acquisitions": [{
            "epoch_label": row["epoch_label"],
            "window_index": row["window_index"],
            "fits_path": str(fits_path),
            "fits_bytes": fits_path.stat().st_size,
            "inputs": {"sector": row["sector"], "ra_deg": row["ra_deg"], "dec_deg": row["dec_deg"], "size_px": 85},
        }]
    }
    path = tmp_path / "execution.json"
    path.write_text(json.dumps(manifest))
    assert execution_manifest_matches_plan(path, plan)
    fits_path.unlink()
    assert not execution_manifest_matches_plan(path, plan)


def test_plan_tangent_reference_uses_truth_free_window_midpoint():
    plan = {
        "epochs": {
            "s59": {"windows": [planned_window(0, 82.0, 38.8), planned_window(1, 82.2, 39.0)]},
            "s73": {"windows": [planned_window(0, 83.0, 39.2)]},
        }
    }
    assert plan_tangent_reference(plan) == {"ra_deg": 82.5, "dec_deg": 39.0}


def test_parse_target_epoch_spec():
    label, row = parse_target_epoch_spec("s59=59:2400.25:0.005")
    assert label == "s59"
    assert row == {"sector": 59, "reference_epoch_btjd": 2400.25, "pixel_scale_deg": 0.005}


def test_write_stable_response_preserves_semantically_equal_identity(tmp_path):
    path = tmp_path / "response.json"
    first = {"schema": "astro-moving-followup-tracklet-response-v1", "inputs": {"x": 1}, "runtime_seconds": 1.0}
    written, changed = write_stable_response(first, path)
    assert changed
    first_bytes = path.read_bytes()
    cached, changed = write_stable_response({**first, "runtime_seconds": 2.0}, path)
    assert not changed
    assert cached == written
    assert path.read_bytes() == first_bytes
    _, changed = write_stable_response({**first, "inputs": {"x": 2}}, path)
    assert changed


def test_committed_closed_loop_regression_artifact():
    root = Path(__file__).resolve().parents[1] / "experiments" / "tess-tno2-sector19" / "moving-followup-closed-loop"
    payload = json.loads((root / "moving-followup-closed-loop-validation.json").read_text())
    assert payload["schema"] == "astro-moving-followup-closed-loop-validation-v1"
    assert payload["execution"]["window_counts"] == {"s59": 3, "s73": 8}
    assert payload["execution"]["acquisition_cache_hit"]
    assert payload["execution"]["mosaic_cache_hit"]
    assert payload["execution"]["candidate_counts"] == {"s59": 10, "s73": 10}
    assert payload["execution"]["acquisition_cost"] == {
        "window_count": 11,
        "requested_pixels_per_cadence": 79475,
        "by_epoch": {
            "s59": {"window_count": 3, "requested_pixels_per_cadence": 21675},
            "s73": {"window_count": 8, "requested_pixels_per_cadence": 57800},
        },
    }
    assert payload["chain_outcome"] == {"status": "linked", "reason": None, "missing_epochs": []}
    assert payload["chain_quality"]["triage_status"] == "reviewable_lead"
    assert payload["chain_quality"]["flags"] == []
    assert payload["selected_chain"]["score"] == 5.745416625337004
    assert payload["selected_chain"]["distance_au"] == 56.37451387878778
    assert payload["selected_chain"]["nearest_alternative_chain_score_ratio"] == 9.431556678611758
    assert payload["post_selection_chain_scorecard"]["s59"]["position_error_px"] == 0.04141210401153697
    assert payload["post_selection_chain_scorecard"]["s73"]["position_error_px"] == 0.05701826679370805
    assert payload["post_selection_chain_scorecard"]["s59"]["velocity_error_px_day"] == 0.0
    assert payload["post_selection_chain_scorecard"]["s73"]["velocity_error_px_day"] == 0.040000000000000036
    assert all(len(value) == 64 for key, value in payload["inputs"].items() if key.endswith("sha256"))

    response = json.loads((root / payload["inputs"]["tracklet_response_file"]).read_text())
    assert response["schema"] == "astro-moving-followup-tracklet-response-v1"
    assert response["inputs"]["response_code_fingerprint"]
    assert response["velocity_response"]["linearized_sigma_px_day"] == [
        0.015173688600109347,
        0.01573871708530024,
    ]

    plan = json.loads((root / payload["inputs"]["response_plan_file"]).read_text())
    assert plan["schema"] == "astro-moving-followup-response-plan-v1"
    assert plan["observer_path_lineage"]["reference_rho_au"] == 60.0
    assert plan["rho_grid_au"] == [
        54.80892019767482,
        55.33078475804581,
        55.852649318416795,
        56.37451387878778,
        56.89637843915877,
    ]


def test_mosaic_cache_requires_matching_scan_args(tmp_path):
    import hashlib

    source = tmp_path / "source.json"
    source.write_text("{}")
    source_hash = hashlib.sha256(b"{}").hexdigest()
    cache = tmp_path / "cache"
    cache.mkdir()
    (cache / "moving-followup-mosaic-execution-manifest.json").write_text(json.dumps({
        "source_execution_manifest_sha256": source_hash,
        "scan_args": ["--epsf-solver", "fast-normal-equations-v1"],
    }))
    calls = []

    def fake_execute(source_manifest, output_root, experiment_dir=None, scan_workers=1, scan_args=None):
        calls.append((output_root, scan_args))
        return {"scans": [], "epochs": {}}

    with mock.patch("moving_followup_closed_loop.execute_mosaic_scans", side_effect=fake_execute):
        execute_or_reuse_mosaic(
            source, tmp_path / "out", cache_root=cache,
            scan_args=["--epsf-solver", "rank-revealing-gelsy"], scan_workers=1,
        )
    assert calls
    assert calls[0][0].name.startswith("mosaic-execution-")
    assert calls[0][1] == ["--epsf-solver", "rank-revealing-gelsy"]


def test_response_plan_rejects_duplicate_physical_target_epochs():
    class NoPropagation:
        pass

    targets = {
        "first": {"sector": 59, "reference_epoch_btjd": 2400.0},
        "second": {"sector": 59, "reference_epoch_btjd": 2400.0},
    }
    try:
        plan_response_followup(
            {"x": 0, "y": 0, "vx": 0, "vy": 0, "rank": 1},
            {"exact_observer_path": {"linear_slope_px_day": [0, 0], "reference_rho_au": 60}, "pixel_scale_deg": 0.005, "reference_epoch_btjd": 2000.0},
            None, {"velocity_response": {"linearized_covariance_px_day2": [[1, 0], [0, 1]]}}, None, None, targets,
        )
    except ValueError as exc:
        assert "double-count" in str(exc)
    else:
        raise AssertionError("duplicate physical target epochs were accepted")


def test_response_identity_uses_gaia_cache_after_loader_populates_it(tmp_path):
    scan = tmp_path / "scan.json"
    fits = tmp_path / "cutout.fits"
    gaia = tmp_path / "gaia.ecsv"
    residual = tmp_path / "residual.npz"
    ephemeris = tmp_path / "ephemeris"
    out = tmp_path / "response.json"
    scan.write_text("{}")
    fits.write_text("fits")
    residual.write_text("residual")

    def fake_load(*args):
        gaia.write_text("catalog")
        return ({"post_selection_consistency_filtered_candidates": []}, None, None, None, None, None, None)

    gaia.write_text("catalog")
    identity = response_input_identity(scan, fits, gaia, residual, 1, 0.005, 0.12, 20.0, 160.0, 5.0)
    out.write_text(json.dumps({
        "schema": "astro-moving-followup-tracklet-response-v1",
        "inputs": identity,
        "velocity_response": {"linearized_sigma_px_day": [1, 1]},
    }))
    gaia.unlink()
    assert not gaia.exists()
    with mock.patch("moving_followup_response.load_scan_inputs", side_effect=fake_load):
        payload, recomputed = emit_tracklet_response(scan, fits, gaia, residual, ephemeris, out)
    assert not recomputed
    assert payload["inputs"] == identity


def test_mosaic_cache_requires_current_scan_execution(tmp_path):
    import hashlib

    source = tmp_path / "source.json"
    source.write_text("{}")
    source_hash = hashlib.sha256(b"{}").hexdigest()
    cache = tmp_path / "cache"
    cache.mkdir()
    metrics = tmp_path / "matched-filter-scan-metrics.json"
    metrics.write_text("{}")
    (cache / "moving-followup-mosaic-execution-manifest.json").write_text(json.dumps({
        "source_execution_manifest_sha256": source_hash,
        "scan_args": [],
        "scans": [{"scan_metrics_path": str(metrics), "fits_sha256": "abc"}],
    }))
    calls = []

    def fake_execute(source_manifest, output_root, experiment_dir=None, scan_workers=1, scan_args=None):
        calls.append(output_root)
        return {"scans": [], "epochs": {}}

    with mock.patch("moving_followup_closed_loop.scan_execution_matches", return_value=False), \
            mock.patch("moving_followup_closed_loop.execute_mosaic_scans", side_effect=fake_execute):
        execute_or_reuse_mosaic(source, tmp_path / "out", cache_root=cache, scan_args=[], scan_workers=1)
    assert calls
    assert calls[0] != cache
    assert calls[0].name.startswith("mosaic-execution-")


def test_content_addressed_copy_preserves_immutable_input(tmp_path):
    source = tmp_path / "artifact.json"
    source.write_text('{"a":1}')
    first = content_addressed_copy(source, "artifact")
    assert first.name.startswith("artifact-")
    assert first.read_bytes() == source.read_bytes()
    source.write_text('{"a":2}')
    second = content_addressed_copy(source, "artifact")
    assert second != first
    assert first.read_text() == '{"a":1}'
    assert content_addressed_copy(first, "artifact").name.startswith("artifact-")


def test_score_multiepoch_candidates_identifies_missing_epoch():
    with pytest.raises(NoCompleteChainError, match="s73") as excinfo:
        score_multiepoch_candidates(
            None, None, None, {"s59": [{"rank": 1}], "s73": []}, {}, {}, None, {}, [50.0],
        )
    assert excinfo.value.missing_epochs == ("s73",)


def test_link_closed_loop_returns_explicit_no_complete_chain(tmp_path):
    fits = tmp_path / "discovery.fits"
    fits.write_text("fits-bytes")
    import hashlib
    scan = tmp_path / "scan.json"
    scan.write_text(json.dumps({
        "reference_epoch_btjd": 2000.0,
        "fits_sha256": hashlib.sha256(b"fits-bytes").hexdigest(),
    }))
    plan = tmp_path / "plan.json"
    plan.write_text(json.dumps({
        "rho_grid_au": [50.0],
        "epochs": {"s73": {"windows": [{"center_ra_deg": 82.0, "center_dec_deg": 39.0}]}},
    }))
    loaded = (
        {}, {"s73": []}, {"s73": {"reference_epoch_btjd": 2400.0}}, {"s73": object()},
        {"s73": ["scan-hash"]}, [], {"s73": [10, 10]}, {"s73": {}},
    )
    with mock.patch("moving_followup_closed_loop.load_mosaic_candidates", return_value=loaded),             mock.patch("moving_followup_closed_loop.load_wcs", return_value=object()),             mock.patch("moving_followup_closed_loop.production_detection", return_value={"rank": 1}) as detection_mock,             mock.patch("moving_followup_closed_loop.TessEphemeris.load_windows", return_value=object()):
        result = link_closed_loop(plan, tmp_path / "source.json", tmp_path / "mosaic.json",
                                  discovery_scan_path=scan, discovery_fits_path=fits,
                                  ephemeris_cache_dir=tmp_path, candidate_population="scan_state")
    assert detection_mock.call_args.kwargs["candidate_population"] == "scan_state"
    assert result["selected_chain"] is None
    assert result["post_selection_chain_scorecard"] is None
    assert result["chain_outcome"] == {
        "status": "no_complete_chain",
        "reason": "missing candidates in epoch(s) s73",
        "missing_epochs": ["s73"],
    }
    assert result["candidate_counts"] == {"s73": 0}


def test_plan_acquisition_cost_and_limits():
    plan = {
        "epochs": {
            "s59": {"sector": 59, "cutout_size_px": 85, "windows": [planned_window(0), planned_window(1)]},
            "s73": {"sector": 73, "cutout_height_px": 80, "cutout_width_px": 90,
                    "windows": [planned_window(0)]},
        }
    }
    cost = plan_acquisition_cost(plan)
    assert cost == {
        "window_count": 3,
        "requested_pixels_per_cadence": 2 * 85 * 85 + 80 * 90,
        "by_epoch": {
            "s59": {"window_count": 2, "requested_pixels_per_cadence": 2 * 85 * 85},
            "s73": {"window_count": 1, "requested_pixels_per_cadence": 80 * 90},
        },
    }
    assert acquisition_cost_exceeds(cost, max_windows=3, max_pixels_per_cadence=cost["requested_pixels_per_cadence"]) == []
    assert acquisition_cost_exceeds(cost, max_windows=2) == ["window_count 3 exceeds limit 2"]
    assert "requested_pixels_per_cadence" in acquisition_cost_exceeds(cost, max_pixels_per_cadence=1)[0]


def test_response_plan_rejects_discovery_epoch_reuse():
    targets = {
        "repeat": {"sector": 19, "reference_epoch_btjd": 2001.0},
    }
    with pytest.raises(ValueError, match="double-count"):
        plan_response_followup(
            {"x": 0, "y": 0, "vx": 0, "vy": 0, "rank": 1},
            {"sector": 19, "exact_observer_path": {"linear_slope_px_day": [0, 0], "reference_rho_au": 60}, "pixel_scale_deg": 0.005, "reference_epoch_btjd": 2000.0},
            None, {"velocity_response": {"linearized_covariance_px_day2": [[1, 0], [0, 1]]}}, None, None, targets,
        )


def test_chain_quality_positive_control_and_weak_single_epoch_flags():
    strong = {
        "distance_au": 56.0,
        "score": 5.7,
        "nearest_alternative_chain_score_ratio": 9.4,
        "tolerances": {"position_deg": 0.25, "rate_deg_day": 0.0003},
        "epoch_matches": {
            "s59": {"candidate": {"paper_consistency_passed": True}, "residual": {"position_norm_deg": 0.17, "rate_norm_deg_day": 0.00039}},
            "s73": {"candidate": {"paper_consistency_passed": True}, "residual": {"position_norm_deg": 0.24, "rate_norm_deg_day": 0.00049}},
        },
    }
    quality = evaluate_chain_quality(strong, [54.0, 56.0, 58.0])
    assert quality["triage_status"] == "reviewable_lead"
    assert quality["flags"] == []

    weak = {
        "distance_au": 58.0,
        "score": 73.0,
        "nearest_alternative_chain_score_ratio": 1.1,
        "tolerances": {"position_deg": 0.25, "rate_deg_day": 0.0003},
        "epoch_matches": {
            "s61": {"candidate": {"paper_consistency_passed": False}, "residual": {"position_norm_deg": 0.9, "rate_norm_deg_day": 0.002}},
        },
    }
    quality = evaluate_chain_quality(weak, [54.0, 56.0, 58.0])
    assert quality["triage_status"] == "unconfirmed_or_rejected"
    assert "fewer_than_two_independent_followup_epochs" in quality["flags"]
    assert any(flag.startswith("followup_consistency_failed:") for flag in quality["flags"])
    assert "distance_at_rho_grid_boundary" in quality["flags"]
    assert "weak_nearest_alternative_margin" in quality["flags"]
    assert "score_above_positive_control_triage_threshold" in quality["flags"]


def test_output_root_execution_manifest_reused_across_plan_hash(tmp_path, monkeypatch):
    plan = {
        "epochs": {
            "s61": {
                "sector": 61,
                "cutout_size_px": 85,
                "windows": [planned_window(0, 118.6, 6.7)],
            }
        }
    }
    row = planned_acquisition_inputs(plan)[0]
    fits_path = tmp_path / "cached-cutout.fits"
    fits_path.write_bytes(b"fits")
    manifest = {
        "acquisitions": [{
            "epoch_label": row["epoch_label"],
            "window_index": row["window_index"],
            "fits_path": str(fits_path),
            "fits_bytes": fits_path.stat().st_size,
            "inputs": {
                "sector": row["sector"],
                "ra_deg": row["ra_deg"],
                "dec_deg": row["dec_deg"],
                "size_px": row["size_px"],
            },
        }]
    }
    manifest_path = tmp_path / "moving-followup-execution-oldhash-manifest.json"
    manifest_path.write_text(json.dumps(manifest))

    def forbidden_execute(*args, **kwargs):
        raise AssertionError("matching output-root acquisition manifest was not reused")

    monkeypatch.setattr("moving_followup_closed_loop.execute_plan", forbidden_execute)
    loaded, path, cache_hit = execute_or_reuse_acquisitions(
        plan, tmp_path / "new-plan.json", tmp_path, cache_root=tmp_path / "missing-cache",
    )
    assert cache_hit
    assert path == manifest_path
    assert loaded == manifest


def test_output_root_mosaic_manifest_reused_across_plan_hash(tmp_path, monkeypatch):
    import hashlib

    source = tmp_path / "source.json"
    source.write_bytes(b"{}")
    source_hash = hashlib.sha256(b"{}").hexdigest()
    mosaic_root = tmp_path / "out" / "mosaic-execution-old"
    mosaic_root.mkdir(parents=True)
    manifest_path = mosaic_root / "moving-followup-mosaic-execution-manifest.json"
    manifest = {
        "source_execution_manifest_sha256": source_hash,
        "scan_args": ["--epsf-solver", "fast-normal-equations-v1"],
        "scans": [{"scan_metrics_path": str(mosaic_root / "scan" / "metrics.json")}],
    }
    manifest_path.write_text(json.dumps(manifest))
    monkeypatch.setattr("moving_followup_closed_loop.mosaic_cache_scans_current", lambda cached, args: True)

    def forbidden_execute(*args, **kwargs):
        raise AssertionError("fresh mosaic execution should not run")

    # execute_mosaic_scans is still invoked for cache validation/loading in the
    # reuse path, so only a fresh non-cache root would violate the contract.
    def reuse_execute(source_manifest, output_root, **kwargs):
        assert output_root == mosaic_root
        return manifest

    monkeypatch.setattr("moving_followup_closed_loop.execute_mosaic_scans", reuse_execute)
    loaded, path, cache_hit = execute_or_reuse_mosaic(
        source, tmp_path / "out", cache_root=tmp_path / "missing-cache",
        scan_args=["--epsf-solver", "fast-normal-equations-v1"],
    )
    assert cache_hit
    assert path == manifest_path
    assert loaded == manifest


def test_extra_execution_cache_root_reused(tmp_path, monkeypatch):
    plan = {"epochs": {"s61": {"sector": 61, "cutout_size_px": 85, "windows": [planned_window(0, 118.6, 6.7)]}}}
    row = planned_acquisition_inputs(plan)[0]
    external = tmp_path / "external"
    hop = external / "hop-01-s61-rank-1"
    hop.mkdir(parents=True)
    fits_path = external / "cutout.fits"
    fits_path.write_bytes(b"fits")
    manifest = {
        "acquisitions": [{
            "epoch_label": row["epoch_label"],
            "window_index": row["window_index"],
            "fits_path": str(fits_path),
            "fits_bytes": fits_path.stat().st_size,
            "inputs": {"sector": row["sector"], "ra_deg": row["ra_deg"], "dec_deg": row["dec_deg"], "size_px": row["size_px"]},
        }]
    }
    manifest_path = hop / "moving-followup-execution-shared-manifest.json"
    manifest_path.write_text(json.dumps(manifest))

    def forbidden_execute(*args, **kwargs):
        raise AssertionError("shared acquisition cache was not reused")

    monkeypatch.setattr("moving_followup_closed_loop.execute_plan", forbidden_execute)
    loaded, path, cache_hit = execute_or_reuse_acquisitions(
        plan, tmp_path / "plan.json", tmp_path / "out", cache_root=tmp_path / "missing-cache",
        extra_cache_roots=[external],
    )
    assert cache_hit
    assert path == manifest_path
    assert loaded == manifest


def test_extra_mosaic_cache_root_reused_from_external_namespace(tmp_path, monkeypatch):
    import hashlib

    source = tmp_path / "source.json"
    source.write_bytes(b"{}")
    source_hash = hashlib.sha256(b"{}").hexdigest()
    external = tmp_path / "external"
    mosaic_root = external / "hop-01-s61-rank-1" / "mosaic-execution-old"
    mosaic_root.mkdir(parents=True)
    manifest_path = mosaic_root / "moving-followup-mosaic-execution-manifest.json"
    manifest = {
        "source_execution_manifest_sha256": source_hash,
        "scan_args": ["scan-arg"],
        "scans": [{"scan_metrics_path": str(mosaic_root / "scan" / "metrics.json")}],
    }
    manifest_path.write_text(json.dumps(manifest))
    monkeypatch.setattr("moving_followup_closed_loop.mosaic_cache_scans_current", lambda cached, args: True)

    def reuse_execute(source_manifest, output_root, **kwargs):
        assert output_root == mosaic_root
        return manifest

    monkeypatch.setattr("moving_followup_closed_loop.execute_mosaic_scans", reuse_execute)
    loaded, path, cache_hit = execute_or_reuse_mosaic(
        source, tmp_path / "new-output", cache_root=tmp_path / "missing-cache",
        scan_args=["scan-arg"], extra_cache_roots=[external],
    )
    assert cache_hit
    assert path == manifest_path
    assert loaded == manifest
