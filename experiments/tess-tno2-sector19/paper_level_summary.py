"""Collect the second-round validation metrics into one compact summary."""
import json
from pathlib import Path

from orbit_fit import json_ready

ROOT = Path(__file__).resolve().parent


def load(name):
    return json.loads((ROOT / name).read_text(encoding="utf-8"))


def main():
    scan = {sec: load(f"matched-filter-scan-metrics-s{sec}.json") for sec in (19, 59, 73)}
    injection = {sec: load(f"curve-injection-metrics-s{sec}.json") for sec in (19, 59, 73)}
    false_alarm = {sec: load(f"false-alarm-ensemble-s{sec}.json") for sec in (19, 59, 73)}
    validation = load("ps1-validation-imagelevel-metrics.json")
    posterior = load("orbit-state-posterior-joint-imagelevel.json")
    loo = load("ps1-orbit-validation-imagelevel-metrics.json")
    scaling = load("survey-scaling-metrics.json")
    ztf_inj = load("ztf-injection-later-localnoise-metrics.json")
    ztf_nov = load("ztf-posterior-scan-imagelevel-nov-metrics.json")
    ztf_late = load("ztf-posterior-scan-imagelevel-later-metrics.json")
    subaru = load("subaru-archive-access-metrics.json")
    output = {
        "matched_filter_scan": {
            f"s{sec}": {
                "target_rank": min(scan[sec]["post_selection_two_stage_matches"], key=lambda row: row["position_error_px"])["rank"],
                "target_z": min(scan[sec]["post_selection_two_stage_matches"], key=lambda row: row["position_error_px"])["z"],
                "position_error_px": min(scan[sec]["post_selection_two_stage_matches"], key=lambda row: row["position_error_px"])["position_error_px"],
                "consistency_filtered_count": scan[sec]["post_selection_consistency_filtered_count"],
            }
            for sec in (19, 59, 73)
        },
        "single_sector_control_ensembles": {
            f"s{sec}": {
                "controls": false_alarm[sec]["control_count"],
                "max_control_z": false_alarm[sec]["max_control_z"],
                "threshold_z": false_alarm[sec]["threshold_z"],
                "exceedances": false_alarm[sec]["empirical_exceedances"],
                "consistency_pass_count": false_alarm[sec]["consistency_pass_count"],
                "consistency_exceedances": false_alarm[sec]["consistency_exceedances_ge_threshold"],
            }
            for sec in (19, 59, 73)
        },
        "raw_frame_injection_recovery": {
            f"s{sec}": injection[sec]["flux_summary"] for sec in (19, 59, 73)
        },
        "image_level_joint_fit": {
            "chi2": validation["final_planetary_state_fit"]["chi2"],
            "dof": validation["final_planetary_state_fit"]["dof"],
            "elements": validation["final_planetary_state_fit"]["elements"],
        },
        "image_level_posterior": posterior["planetary_state_posterior"]["orbital_element_summary"],
        "posterior_acceptance_mean": posterior["planetary_state_posterior"]["acceptance_fraction_mean"],
        "posterior_sample_count": posterior["planetary_state_posterior"]["sample_count"],
        "ps1_leave_one_night_out": {
            "median_position_separation_arcsec": loo["summary"]["median_position_separation_arcsec"] if "summary" in loo else loo.get("median_position_separation_arcsec"),
            "max_position_separation_arcsec": loo["summary"]["max_position_separation_arcsec"] if "summary" in loo else loo.get("max_position_separation_arcsec"),
        },
        "image_level_posterior_ztf_scans": {
            "november": {
                "best_state": ztf_nov["best"]["state_name"],
                "target_z": ztf_nov["best"]["target"]["z"],
                "control_max_z": ztf_nov["scan_control_max_z"],
                "peak_xy": [ztf_nov["best"]["target"]["x"], ztf_nov["best"]["target"]["y"]],
            },
            "late_sparse": {
                "best_state": ztf_late["best"]["state_name"],
                "target_z": ztf_late["best"]["target"]["z"],
                "control_max_z": ztf_late["scan_control_max_z"],
                "peak_xy": [ztf_late["best"]["target"]["x"], ztf_late["best"]["target"]["y"]],
            },
        },
        "late_ztf_injection_recovery": {
            "flux_scales": [row["flux_scale"] for row in ztf_inj["results"]],
            "recovered": [row["recovered"] for row in ztf_inj["results"]],
            "target_z": [row["best_target_z"] for row in ztf_inj["results"]],
            "control_max_z": [row["scan_control_max_z"] for row in ztf_inj["results"]],
        },
        "all_sky_scaling": scaling["survey_extrapolation"],
        "subaru_access": {
            "cadc_matches": subaru["cadc_hsc_coordinate_match_count"],
            "smoka_reachable": subaru["smoka_https_probe"]["reachable"],
            "hsc_das_status": subaru["hsc_pdr3_das_probe"].get("status"),
        },
        "limitations": "Summary of benchmark-scale validation. The all-sky scan is an extrapolation rather than an executed survey; Subaru validation is access-blocked; single-sector scan false alarms remain contaminated by artifacts/asteroids.",
    }
    out = ROOT / "paper-level-validation-summary.json"
    out.write_text(json.dumps(json_ready(output), separators=(",", ":"), allow_nan=False) + "\n", encoding="utf-8")
    print(json.dumps({"out": str(out)}, separators=(",", ":")), flush=True)


if __name__ == "__main__":
    main()
