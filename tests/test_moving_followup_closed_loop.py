import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiments" / "tess-tno2-sector19"))

from moving_followup_closed_loop import execution_manifest_matches_plan, planned_acquisition_inputs
from moving_followup_replan import plan_tangent_reference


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
    manifest = {
        "acquisitions": [
            {
                "epoch_label": row["epoch_label"],
                "window_index": row["window_index"],
                "inputs": {
                    "sector": row["sector"],
                    "ra_deg": row["ra_deg"],
                    "dec_deg": row["dec_deg"],
                    "size_px": row["size_px"][0],
                },
            }
            for row in sorted(rows, key=lambda item: item["window_index"])
        ]
    }
    path = tmp_path / "execution.json"
    path.write_text(json.dumps(manifest))
    assert execution_manifest_matches_plan(path, plan)
    manifest["acquisitions"][0]["inputs"]["ra_deg"] += 1e-8
    path.write_text(json.dumps(manifest))
    assert not execution_manifest_matches_plan(path, plan)


def test_plan_tangent_reference_uses_truth_free_window_midpoint():
    plan = {
        "epochs": {
            "s59": {"windows": [planned_window(0, 82.0, 38.8), planned_window(1, 82.2, 39.0)]},
            "s73": {"windows": [planned_window(0, 83.0, 39.2)]},
        }
    }
    assert plan_tangent_reference(plan) == {"ra_deg": 82.5, "dec_deg": 39.0}
