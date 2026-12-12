"""Collect validation metrics into one compact summary."""
import json
from pathlib import Path

from orbit_fit import json_ready

ROOT = Path(__file__).resolve().parent


def load(name):
    return json.loads((ROOT / name).read_text(encoding="utf-8"))


def load_optional(name):
    try:
        return load(name)
    except FileNotFoundError:
        return None


def best_finite_chain(metrics):
    rows = metrics.get("bootstrap_best_finite_chains") or []
    return rows[0] if rows else {}


def independent_chain_summary(metrics):
    return {
        "kernel": metrics["kernel"],
        "chains": metrics["chains"],
        "steps_per_chain": metrics["steps_per_chain"],
        "burn_per_chain": metrics["burn_per_chain"],
        "post_burn_sample_count": metrics["post_burn_sample_count"],
        "acceptance_fraction_mean": metrics["acceptance_fraction_mean"],
        "acceptance_fraction_min": min(metrics["acceptance_fraction_by_chain"]),
        "acceptance_fraction_max": max(metrics["acceptance_fraction_by_chain"]),
        "max_rank_normalized_split_rhat": metrics["sampling_diagnostics"]["max_rank_normalized_split_rhat"],
        "max_folded_split_rhat": metrics["sampling_diagnostics"]["max_folded_split_rhat"],
        "max_reference_split_rhat": metrics["sampling_diagnostics"]["max_reference_split_rhat"],
        "min_effective_sample_size": metrics["sampling_diagnostics"]["min_effective_sample_size"],
        "autocorrelation_estimates_reliable": metrics["sampling_diagnostics"]["autocorrelation_estimates_reliable"],
        "passes_reference_convergence_thresholds": metrics["sampling_diagnostics"]["passes_reference_convergence_thresholds"],
        "posterior_materially_shifted": metrics["posterior_materially_shifted"],
        "posterior_sigma68_ratio_range": metrics["posterior_sigma68_ratio_range"],
        "posterior_widths_materially_different": metrics["posterior_widths_materially_different"],
        "relative_covariance_frobenius_error": metrics["production_sample_covariance_comparison"]["relative_covariance_frobenius_error"],
        "max_abs_correlation_delta": metrics["production_sample_covariance_comparison"]["max_abs_correlation_delta"],
        "max_abs_element_delta_over_reference_sigma68": max(
            row["abs_delta_over_reference_sigma68"]
            for row in metrics["production_posterior_comparison"].values()
            if row["abs_delta_over_reference_sigma68"] is not None
        ),
    }


def require_matching_catalog_centers(population_metrics, reference_metrics, tolerance_deg=1e-9):
    population_center = population_metrics["catalog_query"]
    reference_center = reference_metrics["catalog_query"]
    delta_ra = abs(float(population_center["center_ra_deg"]) - float(reference_center["center_ra_deg"]))
    delta_dec = abs(float(population_center["center_dec_deg"]) - float(reference_center["center_dec_deg"]))
    if delta_ra > float(tolerance_deg) or delta_dec > float(tolerance_deg):
        raise ValueError(
            "IGAPS population-control center does not match the extended-posterior validation center; "
            "regenerate the census at the posterior prediction before summarizing it as target validation"
        )


def jpl_identity_summary(jpl_ident):
    best = jpl_ident.get("best_match") or {}
    return {
        "queried_database": "JPL Small-Body Identification API",
        "name": best.get("name"),
        "offset_from_query_center_arcsec": best.get("offset_from_query_center_arcsec"),
        "visual_magnitude": best.get("visual_magnitude"),
        "weighted_ru_mag_difference": best.get("weighted_ru_mag_difference"),
        "api_east_rate_arcsec_hour": best.get("api_east_rate_arcsec_hour"),
        "api_north_rate_arcsec_hour": best.get("api_north_rate_arcsec_hour"),
        "east_rate_difference_arcsec_hour": best.get("east_rate_difference_arcsec_hour"),
        "north_rate_difference_arcsec_hour": best.get("north_rate_difference_arcsec_hour"),
        "identity_confirmed": bool(jpl_ident.get("identity_confirmed")),
        "independent_validation_counted": False,
    }


def main():
    scan = {sec: load(f"matched-filter-scan-metrics-s{sec}.json") for sec in (19, 59, 73)}
    scan_truth = {sec: load(f"scan-truth-score-s{sec}.json") for sec in (19, 59, 73)}
    injection = {sec: load(f"curve-injection-metrics-s{sec}.json") for sec in (19, 59, 73)}
    false_alarm = {sec: load(f"false-alarm-ensemble-exhaustive-s{sec}.json") for sec in (19, 59, 73)}
    validation = load("ps1-validation-imagelevel-metrics.json")
    posterior = load("orbit-state-posterior-joint-imagelevel.json")
    loo = load("ps1-orbit-validation-imagelevel-metrics.json")
    scaling = load("survey-scaling-metrics.json")
    ztf_inj = load("ztf-injection-later-localnoise-metrics.json")
    ztf_nov = load("ztf-posterior-scan-imagelevel-nov-metrics.json")
    ztf_late = load("ztf-posterior-scan-imagelevel-later-metrics.json")
    ztf_extended = {str(year): load(f"ztf-extended-scan-{year}-metrics.json") for year in range(2020, 2025)}
    ztf_extended_all = load("ztf-extended-scan-all-metrics.json")
    ztf_extended_subsets = {str(year): load(f"ztf-extended-scan-{year}-subsets-metrics.json") for year in range(2020, 2025)}
    ztf_extended_all_subsets = load("ztf-extended-scan-all-subsets-metrics.json")
    ztf_extended_loo = {str(year): load(f"ztf-extended-scan-{year}-loo-metrics.json") for year in range(2020, 2025)}
    ztf_extended_all_loo = load("ztf-extended-scan-all-loo-metrics.json")
    ztf_extended_injections = {str(year): load(f"ztf-extended-injection-{year}-metrics.json") for year in range(2020, 2025)}
    ztf_extended_2023_injection = ztf_extended_injections["2023"]
    ztf_ablation = load("ztf-extended-ablation-metrics.json")
    ztf_2023_dense_scan = load("ztf-extended-scan-2023-s160-metrics.json")
    ztf_2023_coverage = load("ztf-2023-posterior-track-coverage-metrics.json")
    ztf_2023_official = {band: load(f"ztf-2023-official-track-{band}-metrics.json") for band in ("zr", "zg")}
    ztf_2023_cross_filter = load("ztf-2023-cross-filter-metrics.json")
    ztf_2023_cross_filter_early = load("ztf-2023-cross-filter-early-metrics.json")
    ztf_2023_empirical_crossfilter = load("ztf-2023-empirical-track-crossfilter-metrics.json")
    ztf_2023g_archive = load("ztf-2023g-archive-metrics.json")
    ztf_2023g_scan = load("ztf-2023g-scan-metrics.json")
    ztf_2023g_injection = load("ztf-2023g-local-injection-faint-metrics.json")
    ztf_2023g_injection_early = load("ztf-2023g-local-injection-early-metrics.json")
    ztf_2023r_injection = load("ztf-2023r-local-injection-faint-metrics.json")
    ztf_2023_extended_posterior = load("orbit-state-posterior-joint-extendedps1-imagelevel.json")
    independent_convergence = load("independent-posterior-convergence-metrics.json")
    independent_randomwalk_convergence = load("independent-posterior-convergence-randomwalk-metrics.json")
    ps1_extended_strong_refit = load("ps1-extended-orbit-refit-strong-metrics.json")
    ps1_detection_crosscheck = load("ps1-detection-orbit-crosscheck-metrics.json")
    ztf_2023_extended_scan = load("ztf-extendedps1-scan-2023-s160-metrics.json")
    ztf_2023_extended_coverage = load("ztf-extendedps1-posterior-track-coverage-2023-metrics.json")
    ztf_2023_extended_loo = load("ztf-extendedps1-2023-leave-one-night-out-metrics.json")
    ztf_2023_extended_subsets = load("ztf-extendedps1-2023-subsets-metrics.json")
    ztf_2023_extended_injection = load("ztf-extendedps1-2023r-local-injection-faint-metrics.json")
    ztf_2023_extended_zg_injection = load("ztf-extendedps1-2023g-local-injection-faint-metrics.json")
    ztf_2023_extended_zg_scan = load("ztf-extendedps1-2023g-scan-s160-metrics.json")
    ztf_2023_extended_crossfilter = load("ztf-extendedps1-2023-cross-filter-metrics.json")
    ztf_2023_strong_scan = load("ztf-strongps1-scan-2023-metrics.json")
    ztf_pre2025_extended_scan = load("ztf-extendedps1-scan-2020-2024-metrics.json")
    ztf_2025_extended_scans = {
        "zr": load("ztf-extendedps1-2025-scan-metrics.json"),
        "zg": load("ztf-extendedps1-2025g-scan-metrics.json"),
    }
    ztf_2025_extended_crossfilter = load("ztf-extendedps1-2025-cross-filter-metrics.json")
    ztf_2025_archives = {band: load(f"ztf-2025-archive-{band}-metrics.json") for band in ("zr", "zg")}
    ztf_2025_scans = ztf_2025_extended_scans
    ztf_2025_subsets = {band: load(f"ztf-extendedps1-2025{'g' if band == 'zg' else ''}-subsets-metrics.json") for band in ("zr", "zg")}
    ztf_2025_loo = {band: load(f"ztf-extendedps1-2025{'g' if band == 'zg' else ''}-leave-one-night-out-metrics.json") for band in ("zr", "zg")}
    ztf_2025_injections = {band: load(f"ztf-extendedps1-2025{'g' if band == 'zg' else ''}-injection-metrics.json") for band in ("zr", "zg")}
    ztf_2025_ablations = {band: load(f"ztf-2025{'g' if band == 'zg' else ''}-ablation-metrics.json") for band in ("zr", "zg")}
    ztf_2026pre_archive = load("ztf-2026pre-archive-zr-metrics.json")
    ztf_2026pre_nightly_archive = load("ztf-2026pre-nightly-archive-zr-metrics.json")
    ztf_2026pre_zg_archive = load("ztf-2026pre-archive-zg-metrics.json")
    ztf_2026pre_scan = load("ztf-extendedps1-scan-2026pre-s160-metrics.json")
    ztf_2026pre_scalar_scan = load("ztf-extendedps1-scan-2026pre-scalar-metrics.json")
    ztf_2026pre_nomask_scan = load("ztf-extendedps1-scan-2026pre-nomask-metrics.json")
    ztf_2026pre_nightly_scan = load("ztf-extendedps1-scan-2026pre-nightly-s160-metrics.json")
    ztf_2026pre_loo = load("ztf-extendedps1-2026pre-leave-one-night-out-metrics.json")
    ztf_2026pre_nightly_loo = load("ztf-extendedps1-2026pre-nightly-leave-one-night-out-metrics.json")
    ztf_2026pre_injection = load("ztf-extendedps1-2026pre-injection-metrics.json")
    ztf_2026pre_nightly_injection = load("ztf-extendedps1-2026pre-nightly-injection-metrics.json")
    ztf_2026pre_subsets = load("ztf-extendedps1-2026pre-subsets-metrics.json")
    ztf_2026pre_track_coverage = load("ztf-extendedps1-posterior-track-coverage-2026pre-metrics.json")
    subaru = load("subaru-archive-access-metrics.json")
    ps1_false_match = load("ps1-false-match-expanded-metrics.json")
    igaps = load("igaps-archive-audit-metrics.json")
    igaps_catalog = load("igaps-catalog-validation-metrics.json")
    igaps_orbit = load("igaps-orbit-consistency-metrics.json")
    igaps_extended_catalog = load("igaps-extendedps1-catalog-validation-metrics.json")
    igaps_extended_orbit = load("igaps-extendedps1-orbit-consistency-metrics.json")
    igaps_population = load("igaps-population-control-metrics.json")
    jpl_ident = load("jpl-smallbody-identification-metrics.json")
    mpec_crosscheck = load("mpec-crosscheck-metrics.json")
    ps1_extended = load("ps1-extended-validation-metrics.json")
    ps1_extended_refit = load("ps1-extended-orbit-refit-metrics.json")
    ps1_orbit_sensitivity = load("ps1-orbit-sensitivity-metrics.json")
    ps1_control_summary = load("ps1-extended-control-summary-metrics.json")
    mpec_orbit_diagnostic = load("mpec-orbit-diagnostic-metrics.json")
    production_chain = load("production-chain-validation-metrics.json")
    production_chain_benchmark = load("production-chain-benchmark-diagnostics.json")
    production_chain_control = load("production-chain-false-alarm-metrics.json")
    production_chain_control_exhaustive = load("production-chain-false-alarm-exhaustive-metrics.json")
    production_chain_control_best = best_finite_chain(production_chain_control_exhaustive)
    lineage_audit = load_optional("lineage-audit-metrics.json")
    posterior_lineage_comparison = load_optional("posterior-lineage-comparison-metrics.json")
    production_chain_candidates = {sec: load(f"false-alarm-chain-candidates-s{sec}-metrics.json") for sec in (19, 59, 73)}
    production_permutation_chain_control = load("production-permutation-chain-false-alarm-metrics.json")
    production_permutation_chain_control_exhaustive = load("production-permutation-chain-false-alarm-exhaustive-metrics.json")
    production_permutation_chain_control_best = best_finite_chain(production_permutation_chain_control_exhaustive)
    production_permutation_chain_candidates = {sec: load(f"false-alarm-permutation-candidates-s{sec}-metrics.json") for sec in (19, 59, 73)}
    igaps_posterior_spread = igaps_catalog.get("posterior_predictive_spread_at_first_r_exposure") or {}
    igaps_extended_spread = igaps_extended_catalog.get("posterior_predictive_spread_at_first_r_exposure") or {}
    igaps_extended_strong = igaps_extended_orbit.get("strong_ps1_prediction_sensitivity") or {}
    require_matching_catalog_centers(igaps_population, igaps_extended_catalog)
    igaps_population_broad = igaps_population["broad_duplicate_control"]

    def posterior_state(scan, name):
        row = next((item for item in scan.get("state_results", []) if item["state_name"] == name), None)
        if row is None:
            return None
        return {
            "target_z": row["target"]["z"],
            "center_z": row["target"]["center_z"],
            "peak_xy": [row["target"]["x"], row["target"]["y"]],
            "control_max_z": row["control_max_z"],
        }

    def subset_summary(metrics):
        return {
            subset: {
                "exposures": row["exposure_count"],
                "target_z": row["target_z"],
                "center_z": row["target_center_z"],
                "control_max_z": row["scan_control_max_z"],
                "least_squares": row.get("least_squares"),
            }
            for subset, row in metrics["subsets"].items()
        }

    def extended_ps1_summary(metrics):
        recovery = metrics["post_scan_mpec_recovery"]
        target_rows = [row for row in metrics["accepted_tracks"] if row["mpec_match"] and row["mpec_match"]["separation_arcsec"] < 1.0]
        non_target_rows = [row for row in metrics["accepted_tracks"] if not (row["mpec_match"] and row["mpec_match"]["separation_arcsec"] < 1.0)]
        return {
            "query_count": metrics["query"]["query_count"],
            "scanned_night_count": metrics["query"]["scanned_night_count"],
            "candidate_count": metrics["query"]["candidate_count"],
            "accepted_track_count_before_dedupe": metrics["accepted_track_count_before_dedupe"],
            "accepted_track_count": len(metrics["accepted_tracks"]),
            "official_ps1_mpec_date_count": recovery["official_ps1_date_count"],
            "matched_date_count": recovery["matched_date_count"],
            "matched_dates": recovery["matched_dates"],
            "matched_input_date_count": recovery.get("matched_input_date_count"),
            "newly_matched_date_count": recovery["matched_date_count"] - recovery.get("matched_input_date_count", 0),
            "unmatched_dates": recovery["unmatched_dates"],
            "strong_target_match_count": recovery["strong_target_match_count"],
            "relaxed_target_match_count": recovery["relaxed_target_match_count"],
            "non_target_accepted_track_count": recovery["non_target_accepted_track_count"],
            "target_max_orbit_residual_arcsec": max(row["residual_arcsec"] for row in target_rows),
            "non_target_min_orbit_residual_arcsec": min(row["residual_arcsec"] for row in non_target_rows),
        }

    def loo_summary(metrics):
        data = metrics["leave_one_night_out"]
        margins = {
            night: row["target_z"] - row["scan_control_max_z"]
            for night, row in data["scans"].items()
            if row["target_z"] is not None and row["scan_control_max_z"] is not None
        }
        worst_night = min(margins, key=margins.get) if margins else None
        worst = data["scans"].get(worst_night) if worst_night is not None else None
        return {
            "nights": data["nights_tested"],
            "min_target_z": data["min_target_z"],
            "min_control_margin_z": data["min_control_margin_z"],
            "all_above_control": data["all_above_control"],
            "pass_count": sum(margin > 0.0 for margin in margins.values()),
            "worst_night": int(worst_night) if worst_night is not None else None,
            "worst_target_z": worst["target_z"] if worst is not None else None,
            "worst_control_max_z": worst["scan_control_max_z"] if worst is not None else None,
        }

    def injection_summary(metrics):
        rows = metrics["results"]
        return {
            "injection_offset_pixels": metrics.get("injection_offset_pixels"),
            "candidate_mask_radius_pixels": metrics.get("candidate_mask_radius_pixels"),
            "flux_scales": [row["flux_scale"] for row in rows],
            "strictly_recovered": [row["recovered"] for row in rows],
            "injected_state_above_control": [
                bool(
                    row["injected_state_target_z"] is not None
                    and row["scan_control_max_z"] is not None
                    and row["injected_state_target_z"] > row["scan_control_max_z"]
                )
                for row in rows
            ],
            "best_target_z": [row["best_target_z"] for row in rows],
            "injected_state_recovered": [row.get("injected_state_recovered") for row in rows],
            "injected_state_target_z": [row["injected_state_target_z"] for row in rows],
            "injected_state_target_peak_xy": [row.get("injected_state_target_peak_xy") for row in rows],
            "scan_control_max_z": [row["scan_control_max_z"] for row in rows],
            "best_target_peak_xy": [row["best_target_peak_xy"] for row in rows],
        }

    def ztf_archive_summary(metrics, group_name):
        group = metrics["groups"][str(group_name)]
        return {
            "metadata_service": metrics.get("metadata_service"),
            "filtercode": metrics.get("filtercode"),
            "metadata_filter_counts": group.get("metadata_filter_counts"),
            "season_window": metrics.get("season_windows", {}).get(str(group_name)) or group.get("jd_range"),
            "one_exposure_per_palomar_night": metrics.get("quality_cuts", {}).get("one_exposure_per_palomar_night", False),
            "metadata_rows": group["metadata_rows"],
            "quality_selected_rows": group["quality_selected_rows"],
            "predicted_positions_in_footprints": group["predicted_positions_in_footprints"],
            "exposure_count": group["exposure_count"],
            "failure_count": group["failure_count"],
            "obsdates": [row["obsdate"] for row in group["used"]],
            "filefracdays": [row.get("filefracday") for row in group["used"]],
            "public_release_dates": [row.get("ipac_pub_date") for row in group["used"]],
            "all_rows_public_group1": all(str(row.get("ipac_gid")) == "1" for row in group["used"]) if group["used"] else None,
            "seeing_arcsec": [row["seeing"] for row in group["used"]],
            "maglimits": [row["maglimit"] for row in group["used"]],
        }

    def ztf2025_archive_summary(metrics):
        return ztf_archive_summary(metrics, "2025")

    def ztf2025_scan_summary(metrics):
        return {
            "exposures": metrics["exposure_count"],
            "best_state": metrics["best"]["state_name"],
            "best_target_z": metrics["best"]["target"]["z"],
            "best_center_z": metrics["best"]["target"]["center_z"],
            "best_peak_xy": [metrics["best"]["target"]["x"], metrics["best"]["target"]["y"]],
            "scan_control_max_z": metrics["scan_control_max_z"],
            "least_squares": posterior_state(metrics, "least_squares"),
            "posterior_sample_states_above_scan_control": sum(
                row["target"]["z"] is not None and row["target"]["z"] > metrics["scan_control_max_z"]
                for row in metrics["state_results"]
                if row["state_name"] != "least_squares"
            ),
            "posterior_sample_state_count": sum(row["state_name"] != "least_squares" for row in metrics["state_results"]),
            "least_squares_above_scan_control": bool(
                posterior_state(metrics, "least_squares")
                and posterior_state(metrics, "least_squares")["target_z"] is not None
                and posterior_state(metrics, "least_squares")["target_z"] > metrics["scan_control_max_z"]
            ),
            "state_result_count_including_least_squares": len(metrics["state_results"]),
            "artifact_masked_entry_fraction": metrics["artifact_masked_entry_fraction"],
            "posterior_track_radius_q90_arcsec": (metrics.get("posterior_track_spread") or {}).get("radius_q90_arcsec"),
            "posterior_track_radius_max_arcsec": (metrics.get("posterior_track_spread") or {}).get("radius_max_arcsec"),
        }

    def ztf2025_ablation_summary(metrics):
        rows = [row for row in metrics["results"] if row["group"] == "2025"]
        return {
            row["configuration"]: {
                "target_z": row["target_z"],
                "center_z": row["target_center_z"],
                "control_max_z": row["control_max_z"],
                "control_margin_z": row["control_margin_z"],
                "above_control": row["above_control"],
            }
            for row in rows
        }

    def ztf2023_official_summary(metrics):
        scan = metrics["scan"]
        return {
            "target_z": scan["target"]["z"],
            "target_center_z": scan["target"]["center_z"],
            "target_peak_xy": [scan["target"]["x"], scan["target"]["y"]],
            "control_max_z": scan["control_max_z"],
            "control_center_max_z": scan["control_center_max_z"],
            "track_first_xy": metrics["official_track_offset_pixels"]["first_xy"],
            "track_last_xy": metrics["official_track_offset_pixels"]["last_xy"],
            "track_x_span": metrics["official_track_offset_pixels"]["x_span"],
            "track_x_slope_per_day": metrics["official_track_offset_pixels"]["x_slope_per_day"],
            "track_y_slope_per_day": metrics["official_track_offset_pixels"]["y_slope_per_day"],
        }

    def ztf2023_cross_filter_band_summary(result):
        aperture = result["aperture_flux"]
        return {
            "target_center_z": result["target_center_z"],
            "control_center_max_z": result["control_center_max_z"],
            "target_peak_z": result["target_peak_z"],
            "control_peak_max_z": result["control_peak_max_z"],
            "aperture_flux_radius3": aperture["flux_by_radius"]["3"],
            "aperture_flux_radius5": aperture["flux_by_radius"]["5"],
            "control_aperture_flux_radius3_median": result["control_aperture_flux_radius3_median"],
            "control_aperture_flux_radius3_mad": result["control_aperture_flux_radius3_mad"],
            "control_aperture_flux_radius3_max": result["control_aperture_flux_radius3_max"],
            "exposure_count": result["exposure_count"],
        }

    def ztf2023_cross_filter_summary(metrics):
        loo = metrics.get("leave_one_shared_date_out", [])
        return {
            "end_date": metrics.get("end_date"),
            "fixed_offset_xy": metrics["fixed_offset_xy_from_reference_scan"],
            "fixed_offset_source": metrics.get("fixed_offset_source"),
            "reference_center_margin_z": metrics["reference_center_margin_z"],
            "comparison_center_margin_z": metrics["comparison_center_margin_z"],
            "comparison_confirms": metrics["comparison_confirms_fixed_position"],
            "shared_date_leave_one_out_pass_count": sum(row["comparison_passes_center_control"] for row in loo),
            "shared_date_leave_one_out_count": len(loo),
            "shared_date_leave_one_out_min_margin_z": min(
                (row["comparison_center_margin_z"] for row in loo if row["comparison_center_margin_z"] is not None),
                default=None,
            ),
            "bands": {
                band: ztf2023_cross_filter_band_summary(result)
                for band, result in sorted(metrics["results"].items())
            },
        }

    output = {
        "evidence_lineage": {
            "audit_schema": lineage_audit.get("schema") if lineage_audit else None,
            "audit_all_passed": lineage_audit.get("all_passed") if lineage_audit else None,
            "tess_measurement_selection": {
                row["sector"]: "blind-production-chain"
                for row in (lineage_audit or {}).get("sectors", [])
            },
            "posterior_comparison": {
                "least_squares_ephemeris_max_separation_arcsec": posterior_lineage_comparison["least_squares_ephemeris_separation_arcsec"]["max"],
                "least_squares_ephemeris_median_separation_arcsec": posterior_lineage_comparison["least_squares_ephemeris_separation_arcsec"]["median"],
                "posterior_sample_counts": posterior_lineage_comparison["posterior_samples"],
                "least_squares_elements": posterior_lineage_comparison["least_squares_elements"],
            } if posterior_lineage_comparison else None,
        },
        "matched_filter_scan": {
            f"s{sec}": {
                "target_rank": min(scan_truth[sec]["two_stage_matches"], key=lambda row: row["position_error_px"])["rank"],
                "target_z": min(scan_truth[sec]["two_stage_matches"], key=lambda row: row["position_error_px"])["z"],
                "position_error_px": min(scan_truth[sec]["two_stage_matches"], key=lambda row: row["position_error_px"])["position_error_px"],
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
        "production_chain_validation": {
            "candidate_counts": production_chain["candidate_counts"],
            "physical_chain_count": production_chain["physical_chain_count"],
            "top_chi2": production_chain["top_physical_chain"]["chi2"],
            "next_physical_chi2": production_chain["next_physical_chi2"],
            "physical_chi2_separation": production_chain["physical_chi2_separation"],
            "top_epoch_ranks": production_chain["top_physical_chain"]["epoch_ranks"],
            "top_post_selection_position_errors_px": production_chain_benchmark["top_physical_chain"]["post_selection_position_errors_px"],
            "control_candidate_generation": {
                f"s{sec}": {
                    "shift_count": production_chain_candidates[sec]["control_count"],
                    "nonempty_shift_count": sum(count > 0 for count in production_chain_candidates[sec]["production_candidate_export"]["passing_candidate_counts"]),
                    "candidate_count": sum(production_chain_candidates[sec]["production_candidate_export"]["passing_candidate_counts"]),
                    "max_raw_control_z": production_chain_candidates[sec]["production_candidate_export"]["max_raw_scan_z"],
                }
                for sec in (19, 59, 73)
            },
            "synchronized_controls": {
                "trial_count": production_chain_control["trial_count"],
                "finite_chain_count": production_chain_control["control_finite_chain_count"],
                "empty_chain_count": production_chain_control["control_empty_chain_count"],
                "chi2_min": production_chain_control["control_chi2_min"],
                "chi2_median": production_chain_control["control_chi2_median"],
                "chi2_max": production_chain_control["control_chi2_max"],
                "exceedances": production_chain_control["exceedances_chi2_le_observed"],
                "empirical_rate_plus_one": production_chain_control["empirical_exceedance_rate"],
            },
            "bootstrap_controls": {
                "bootstrap_count": production_chain_control["bootstrap_count"],
                "finite_chain_count": production_chain_control["bootstrap_finite_chain_count"],
                "empty_chain_count": production_chain_control["bootstrap_empty_chain_count"],
                "chi2_min": production_chain_control["bootstrap_chi2_min"],
                "chi2_median": production_chain_control["bootstrap_chi2_median"],
                "chi2_max": production_chain_control["bootstrap_chi2_max"],
                "exceedances": production_chain_control["bootstrap_exceedances_chi2_le_observed"],
                "empirical_rate_plus_one": production_chain_control["bootstrap_empirical_exceedance_rate"],
            },
            "exhaustive_control_index_mixtures": {
                "bootstrap_count": production_chain_control_exhaustive["bootstrap_count"],
                "expected_count": production_chain_control_exhaustive["bootstrap_expected_count"],
                "count_matches_expected": production_chain_control_exhaustive["bootstrap_count_matches_expected"],
                "finite_chain_count": production_chain_control_exhaustive["bootstrap_finite_chain_count"],
                "empty_chain_count": production_chain_control_exhaustive["bootstrap_empty_chain_count"],
                "chi2_min": production_chain_control_exhaustive["bootstrap_chi2_min"],
                "chi2_median": production_chain_control_exhaustive["bootstrap_chi2_median"],
                "chi2_max": production_chain_control_exhaustive["bootstrap_chi2_max"],
                "exceedances": production_chain_control_exhaustive["bootstrap_exceedances_chi2_le_observed"],
                "exact_control_ensemble_rate": production_chain_control_exhaustive["bootstrap_empirical_exceedance_rate"],
                "best_finite_chain_distance_au": production_chain_control_best.get("distance_au"),
                "best_finite_chain_physical_distance": production_chain_control_best.get("physical_distance"),
            },
            "statistical_interpretation": production_chain_control_exhaustive["limitation"],
            "block_permutation_control_candidate_generation": {
                f"s{sec}": {
                    "permutation_count": production_permutation_chain_candidates[sec]["control_count"],
                    "nonempty_permutation_count": sum(count > 0 for count in production_permutation_chain_candidates[sec]["production_candidate_export"]["passing_candidate_counts"]),
                    "candidate_count": sum(production_permutation_chain_candidates[sec]["production_candidate_export"]["passing_candidate_counts"]),
                    "max_raw_control_z": production_permutation_chain_candidates[sec]["production_candidate_export"]["max_raw_scan_z"],
                }
                for sec in (19, 59, 73)
            },
            "block_permutation_synchronized_controls": {
                "trial_count": production_permutation_chain_control["trial_count"],
                "finite_chain_count": production_permutation_chain_control["control_finite_chain_count"],
                "empty_chain_count": production_permutation_chain_control["control_empty_chain_count"],
                "chi2_min": production_permutation_chain_control["control_chi2_min"],
                "chi2_median": production_permutation_chain_control["control_chi2_median"],
                "chi2_max": production_permutation_chain_control["control_chi2_max"],
                "exceedances": production_permutation_chain_control["exceedances_chi2_le_observed"],
                "empirical_rate_plus_one": production_permutation_chain_control["empirical_exceedance_rate"],
            },
            "block_permutation_bootstrap_controls": {
                "bootstrap_count": production_permutation_chain_control["bootstrap_count"],
                "finite_chain_count": production_permutation_chain_control["bootstrap_finite_chain_count"],
                "empty_chain_count": production_permutation_chain_control["bootstrap_empty_chain_count"],
                "chi2_min": production_permutation_chain_control["bootstrap_chi2_min"],
                "chi2_median": production_permutation_chain_control["bootstrap_chi2_median"],
                "chi2_max": production_permutation_chain_control["bootstrap_chi2_max"],
                "exceedances": production_permutation_chain_control["bootstrap_exceedances_chi2_le_observed"],
                "empirical_rate_plus_one": production_permutation_chain_control["bootstrap_empirical_exceedance_rate"],
            },
            "block_permutation_exhaustive_control_index_mixtures": {
                "bootstrap_count": production_permutation_chain_control_exhaustive["bootstrap_count"],
                "expected_count": production_permutation_chain_control_exhaustive["bootstrap_expected_count"],
                "count_matches_expected": production_permutation_chain_control_exhaustive["bootstrap_count_matches_expected"],
                "finite_chain_count": production_permutation_chain_control_exhaustive["bootstrap_finite_chain_count"],
                "empty_chain_count": production_permutation_chain_control_exhaustive["bootstrap_empty_chain_count"],
                "chi2_min": production_permutation_chain_control_exhaustive["bootstrap_chi2_min"],
                "chi2_median": production_permutation_chain_control_exhaustive["bootstrap_chi2_median"],
                "chi2_max": production_permutation_chain_control_exhaustive["bootstrap_chi2_max"],
                "exceedances": production_permutation_chain_control_exhaustive["bootstrap_exceedances_chi2_le_observed"],
                "exact_control_ensemble_rate": production_permutation_chain_control_exhaustive["bootstrap_empirical_exceedance_rate"],
                "best_finite_chain_distance_au": production_permutation_chain_control_best.get("distance_au"),
                "best_finite_chain_physical_distance": production_permutation_chain_control_best.get("physical_distance"),
            },
            "block_permutation_statistical_interpretation": production_permutation_chain_control_exhaustive["limitation"],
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
        "image_level_posterior_lineage_status": "legacy pre-lineage three-PS1 comparison artifact; superseded by ztf_2023_extended_posterior_validation.posterior",
        "posterior_acceptance_mean": posterior["planetary_state_posterior"]["acceptance_fraction_mean"],
        "posterior_sample_count": posterior["planetary_state_posterior"]["sample_count"],
        "ps1_leave_one_night_out": {
            "median_position_separation_arcsec": loo["summary"]["median_position_separation_arcsec"] if "summary" in loo else loo.get("median_position_separation_arcsec"),
            "max_position_separation_arcsec": loo["summary"]["max_position_separation_arcsec"] if "summary" in loo else loo.get("max_position_separation_arcsec"),
        },
        "image_level_posterior_ztf_scans": {
            "lineage_status": "legacy pre-lineage scans using the superseded three-PS1 posterior; retained only as input-sensitivity context",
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
        "extended_ztf_validation": {
            "lineage_status": "legacy pre-lineage/pre-extension-posterior diagnostics; superseded for current evidence by ztf_2023_extended_posterior_validation continuity scans",
            "season_scan": {
                year: {
                    "exposures": scan_metrics["exposure_count"],
                    "best_state": scan_metrics["best"]["state_name"],
                    "target_z": scan_metrics["best"]["target"]["z"],
                    "control_max_z": scan_metrics["scan_control_max_z"],
                    "peak_xy": [scan_metrics["best"]["target"]["x"], scan_metrics["best"]["target"]["y"]],
                }
                for year, scan_metrics in sorted(ztf_extended.items())
            },
            "combined": {
                "exposures": ztf_extended_all["exposure_count"],
                "best_state": ztf_extended_all["best"]["state_name"],
                "target_z": ztf_extended_all["best"]["target"]["z"],
                "center_z": ztf_extended_all["best"]["target"]["center_z"],
                "control_max_z": ztf_extended_all["scan_control_max_z"],
                "peak_xy": [ztf_extended_all["best"]["target"]["x"], ztf_extended_all["best"]["target"]["y"]],
            },
            "fixed_least_squares_by_season": {
                year: posterior_state(scan_metrics, "least_squares")
                for year, scan_metrics in sorted(ztf_extended.items())
            },
            "subset_scan": {
                year: subset_summary(metrics)
                for year, metrics in sorted(ztf_extended_subsets.items())
            },
            "combined_all_seasons_subset_scan": subset_summary(ztf_extended_all_subsets),
            "leave_one_night_out": {
                year: loo_summary(metrics)
                for year, metrics in sorted(ztf_extended_loo.items())
            },
            "combined_all_seasons_leave_one_night_out": loo_summary(ztf_extended_all_loo),
            "season_injection_recovery": {
                year: injection_summary(metrics)
                for year, metrics in sorted(ztf_extended_injections.items())
            },
            "legacy_pre_lineage_preprocessing_ablation": {
                config["name"]: {
                    group: {
                        "target_z": row["target_z"],
                        "control_max_z": row["control_max_z"],
                        "control_margin_z": row["control_margin_z"],
                        "above_control": row["above_control"],
                    }
                    for group, row in sorted(
                        ((row["group"], row) for row in ztf_ablation["results"] if row["configuration"] == config["name"]),
                        key=lambda item: item[0],
                    )
                }
                for config in ztf_ablation["configurations"]
            },
            "season2023_injection_recovery": {
                "injection_offset_pixels": ztf_extended_2023_injection.get("injection_offset_pixels"),
                "candidate_mask_radius_pixels": ztf_extended_2023_injection.get("candidate_mask_radius_pixels"),
                "flux_scales": [row["flux_scale"] for row in ztf_extended_2023_injection["results"]],
                "recovered": [row["recovered"] for row in ztf_extended_2023_injection["results"]],
                "target_z": [row["best_target_z"] for row in ztf_extended_2023_injection["results"]],
                "control_max_z": [row["scan_control_max_z"] for row in ztf_extended_2023_injection["results"]],
            },
        },
        "ztf_2023_systematics_diagnostic": {
            "dense_posterior_scan": ztf2025_scan_summary(ztf_2023_dense_scan) | {
                "same_state_control_pass_count": sum(
                    row["target"]["z"] is not None
                    and row["control_max_z"] is not None
                    and row["target"]["z"] > row["control_max_z"]
                    for row in ztf_2023_dense_scan["state_results"]
                ),
                "same_state_control_test_count": len(ztf_2023_dense_scan["state_results"]),
                "closest_official_posterior_state": ztf_2023_coverage["coverage"]["best_state"],
            },
            "posterior_track_coverage": ztf_2023_coverage["coverage"],
            "empirical_reference_track_crossfilter": {
                "frozen_correction_xy_slope": ztf_2023_empirical_crossfilter["frozen_correction_xy_slope"],
                "reference_fit_center_z": ztf_2023_empirical_crossfilter["fit"]["best_target"]["center_z"],
                "reference_fit_control_max_center_z": ztf_2023_empirical_crossfilter["fit"]["control_max_center_z"],
                "reference_fit_grid_size": ztf_2023_empirical_crossfilter["fit"]["grid_size"],
                "comparison_track_first_last_xy": ztf_2023_empirical_crossfilter["comparison_track_first_last_xy"],
                "comparison_center_z": ztf_2023_empirical_crossfilter["comparison_fixed_track"]["target_center_z"],
                "comparison_control_center_max_z": ztf_2023_empirical_crossfilter["comparison_fixed_track"]["control_center_max_z"],
                "comparison_center_margin_z": ztf_2023_empirical_crossfilter["comparison_center_margin_z"],
                "comparison_passes_center_control": ztf_2023_empirical_crossfilter["comparison_passes_center_control"],
                "reference_night_leave_one_out_pass_count": sum(
                    row["comparison_passes_center_control"] for row in ztf_2023_empirical_crossfilter["reference_night_leave_one_out"]
                ),
                "reference_night_leave_one_out_count": len(ztf_2023_empirical_crossfilter["reference_night_leave_one_out"]),
                "reference_night_leave_one_out_min_margin_z": min(
                    (row["comparison_center_margin_z"] for row in ztf_2023_empirical_crossfilter["reference_night_leave_one_out"]),
                    default=None,
                ),
                "reference_night_leave_one_out_failures": [
                    row["omitted_reference_date"] for row in ztf_2023_empirical_crossfilter["reference_night_leave_one_out"]
                    if not row["comparison_passes_center_control"]
                ],
                "reference_fit_neighborhood_evaluated_count": ztf_2023_empirical_crossfilter["reference_fit_neighborhood"]["evaluated_count"],
                "reference_fit_neighborhood_comparison_pass_count": ztf_2023_empirical_crossfilter["reference_fit_neighborhood"]["comparison_pass_count"],
                "reference_fit_neighborhood_min_margin_z": ztf_2023_empirical_crossfilter["reference_fit_neighborhood"]["comparison_min_margin_z"],
                "comparison_fixed_track_injections": ztf_2023_empirical_crossfilter["comparison_fixed_track_injections"]["results"],
            },
            "official_track_post_designation_audit": {
                band: ztf2023_official_summary(metrics)
                for band, metrics in sorted(ztf_2023_official.items())
            },
            "cross_filter_fixed_position_full_window": ztf2023_cross_filter_summary(ztf_2023_cross_filter),
            "cross_filter_fixed_position_early_window": ztf2023_cross_filter_summary(ztf_2023_cross_filter_early),
            "zg_archive": {
                "footprint_exposures": ztf_2023g_archive["groups"]["2023"]["predicted_positions_in_footprints"],
                "used_exposures": ztf_2023g_archive["groups"]["2023"]["exposure_count"],
                "failure_count": ztf_2023g_archive["groups"]["2023"]["failure_count"],
                "obsdates": [row["obsdate"] for row in ztf_2023g_archive["groups"]["2023"]["used"]],
            },
            "zg_scan": ztf2025_scan_summary(ztf_2023g_scan),
            "zg_local_injection_recovery_full_window": injection_summary(ztf_2023g_injection),
            "zg_local_injection_recovery_early_window": injection_summary(ztf_2023g_injection_early),
            "zr_local_injection_recovery_full_window": injection_summary(ztf_2023r_injection),
            "interpretation": "Using the superseded three-PS1 posterior, the 2023 zr season was best characterized as orbit-extrapolation/systematics limited rather than a simple negative or artifact-only result. A denser 160-sample pre-2023 posterior scan found broad marginal signal (92/161 states exceed their own same-state controls), but none exceeded the conservative all-state/all-control maximum. Post-designation official-track auditing gave strong zr evidence (z=8.30 versus control 5.96), while the official track moved from +3.7 to -6.4 pixels relative to the frozen predictor across the season and the closest of 160 posterior samples was still 2.90 px RMS (4.76 px maximum) away. Thus fixed-orbit and sparse-posterior scans diluted real signal. The full-window constant-offset zg test was negative because the real track drifts away from that constant position. A reduced linear drift correction fitted only to zr pixels selected ox=+5.5 px and vx=-0.12 px/day; when frozen, zg followed the same drifted track with center z=4.27 versus center-control maximum z=3.56. Fixed-track injections in zg exceeded controls even at 0.05x reference flux, all 12 zr-night omission refits left zg positive, and 8/9 near-best correction parameter sets remained positive. These old-posterior diagnostics explain the systematics but are superseded by ztf_2023_extended_posterior_validation and are not independent validation.",
        },
        "ztf_2023_extended_posterior_validation": {
            "posterior": {
                "input_observation_count": len(ztf_2023_extended_posterior["input_observations"]),
                "panstarrs_observation_count": sum(row["label"].startswith("ps1-") for row in ztf_2023_extended_posterior["input_observations"]),
                "tess_observation_count": sum(row["label"] in {"s19", "s59", "s73"} for row in ztf_2023_extended_posterior["input_observations"]),
                "sample_count": ztf_2023_extended_posterior["planetary_state_posterior"]["sample_count"],
                "acceptance_fraction_mean": ztf_2023_extended_posterior["planetary_state_posterior"]["acceptance_fraction_mean"],
                "orbital_element_summary": ztf_2023_extended_posterior["planetary_state_posterior"]["orbital_element_summary"],
                "least_squares_chi2": ztf_2023_extended_posterior["planetary_state_least_squares"]["chi2"],
                "least_squares_dof": ztf_2023_extended_posterior["planetary_state_least_squares"]["dof"],
                "temporal_half_semimajor_axis_difference_au": abs(
                    ztf_2023_extended_posterior["planetary_state_posterior"]["sampling_diagnostics"]["temporal_half_element_medians"][1]["semimajor_axis_au"]
                    - ztf_2023_extended_posterior["planetary_state_posterior"]["sampling_diagnostics"]["temporal_half_element_medians"][0]["semimajor_axis_au"]
                ),
                "walker_semimajor_axis_median_range_au": max(
                    row["semimajor_axis_au"] for row in ztf_2023_extended_posterior["planetary_state_posterior"]["sampling_diagnostics"]["walker_element_medians"]
                ) - min(
                    row["semimajor_axis_au"] for row in ztf_2023_extended_posterior["planetary_state_posterior"]["sampling_diagnostics"]["walker_element_medians"]
                ),
                "max_rank_normalized_split_rhat": ztf_2023_extended_posterior["planetary_state_posterior"]["sampling_diagnostics"]["max_rank_normalized_split_rhat"],
                "max_folded_split_rhat": ztf_2023_extended_posterior["planetary_state_posterior"]["sampling_diagnostics"]["max_folded_split_rhat"],
                "max_reference_split_rhat": ztf_2023_extended_posterior["planetary_state_posterior"]["sampling_diagnostics"]["max_reference_split_rhat"],
                "min_effective_sample_size": ztf_2023_extended_posterior["planetary_state_posterior"]["sampling_diagnostics"]["min_effective_sample_size"],
                "autocorrelation_estimates_reliable": ztf_2023_extended_posterior["planetary_state_posterior"]["sampling_diagnostics"]["autocorrelation_estimates_reliable"],
                "passes_reference_convergence_thresholds": ztf_2023_extended_posterior["planetary_state_posterior"]["sampling_diagnostics"]["passes_reference_convergence_thresholds"],
                "independent_chain_validation": independent_chain_summary(independent_convergence),
                "independent_randomwalk_crosscheck": independent_chain_summary(independent_randomwalk_convergence) | {
                    "lineage_status": (
                        "exact posterior-input match"
                        if independent_randomwalk_convergence.get("posterior_input_key") == independent_convergence.get("posterior_input_key")
                        else "legacy pre-lineage algorithmic sensitivity artifact; not exact validation of the current posterior"
                    ),
                },
                "strong_only_extension_refit": {
                    "extension_dates": ps1_extended_strong_refit["extension_dates"],
                    "chi2": ps1_extended_strong_refit["fit"]["chi2"],
                    "dof": ps1_extended_strong_refit["fit"]["dof"],
                    "elements": ps1_extended_strong_refit["fit"]["elements"],
                    "extension_max_position_residual_arcsec": ps1_extended_strong_refit["fit"]["extension_max_position_residual_arcsec"],
                    "leave_one_extension_out_max_position_residual_arcsec": ps1_extended_strong_refit["leave_one_extension_out"]["max_position_residual_arcsec"],
                },
                "detection_level_crosscheck": {
                    "target_track_count": ps1_detection_crosscheck["target_track_count"],
                    "detection_count": ps1_detection_crosscheck["detection_count"],
                    "primary_chi2": ps1_detection_crosscheck["primary_fit"]["chi2"],
                    "primary_dof": ps1_detection_crosscheck["primary_fit"]["dof"],
                    "detection_chi2": ps1_detection_crosscheck["primary_fit"]["detection_chi2"],
                    "detection_measurement_count": ps1_detection_crosscheck["primary_fit"]["detection_measurement_count"],
                    "non_detection_chi2": ps1_detection_crosscheck["primary_fit"]["non_detection_chi2"],
                    "elements": ps1_detection_crosscheck["primary_fit"]["elements"],
                    "element_difference_from_compressed_fit": ps1_detection_crosscheck["element_difference_from_compressed_fit"],
                    "posterior_sigma68_pass_count": sum(
                        row["difference_within_sigma68"]
                        for row in ps1_detection_crosscheck["posterior_sigma68_comparison"].values()
                    ),
                    "posterior_sigma68_test_count": len(ps1_detection_crosscheck["posterior_sigma68_comparison"]),
                    "compressed_track_position_rms_arcsec": ps1_detection_crosscheck["compressed_track_position_check"]["rms_arcsec"],
                    "compressed_track_position_max_arcsec": ps1_detection_crosscheck["compressed_track_position_check"]["max_arcsec"],
                    "leave_one_night_out_count": ps1_detection_crosscheck["leave_one_ps1_night_out"]["count"],
                    "leave_one_night_out_max_center_prediction_arcsec": ps1_detection_crosscheck["leave_one_ps1_night_out"]["max_omitted_center_prediction_arcsec"],
                    "leave_one_night_out_max_individual_prediction_arcsec": ps1_detection_crosscheck["leave_one_ps1_night_out"]["max_omitted_prediction_arcsec"],
                    "initial_state_robustness_count": ps1_detection_crosscheck["initial_state_robustness"]["count"],
                    "initial_state_max_semimajor_axis_difference_au": ps1_detection_crosscheck["initial_state_robustness"]["max_semimajor_axis_difference_from_primary_au"],
                    "naive_independent_noise_inflation_factor": ps1_detection_crosscheck["naive_independent_noise_inflation_factor"],
                    "error_scale_semimajor_axis_au": {
                        str(row["error_scale"]): row["elements"]["semimajor_axis_au"]
                        for row in ps1_detection_crosscheck["error_scale_sensitivity"]
                    },
                },
            },
            "strong_track_least_squares_zr_scan": {
                "posterior": ztf_2023_strong_scan["posterior"],
                "exposure_count": ztf_2023_strong_scan["exposure_count"],
                "target_z": ztf_2023_strong_scan["least_squares"]["target"]["z"],
                "scan_control_max_z": ztf_2023_strong_scan["scan_control_max_z"],
                "target_above_scan_control": bool(ztf_2023_strong_scan["least_squares"]["target"]["z"] > ztf_2023_strong_scan["scan_control_max_z"]),
                "interpretation": "Direct 2023 zr scan using the strong-track-only least-squares orbit; it tests whether the relaxed 2013-01-18 association drives the positive result.",
            },
            "zr_dense_posterior_scan": ztf2025_scan_summary(ztf_2023_extended_scan) | {
                "same_state_control_pass_count": sum(
                    row["target"]["z"] is not None
                    and row["control_max_z"] is not None
                    and row["target"]["z"] > row["control_max_z"]
                    for row in ztf_2023_extended_scan["state_results"]
                ),
                "same_state_control_test_count": len(ztf_2023_extended_scan["state_results"]),
                "scan_control_pass_count": sum(
                    row["target"]["z"] is not None
                    and ztf_2023_extended_scan["scan_control_max_z"] is not None
                    and row["target"]["z"] > ztf_2023_extended_scan["scan_control_max_z"]
                    for row in ztf_2023_extended_scan["state_results"]
                ),
                "minimum_target_z": min(
                    row["target"]["z"] for row in ztf_2023_extended_scan["state_results"]
                    if row["target"]["z"] is not None
                ),
                "minimum_scan_control_margin_z": min(
                    row["target"]["z"] - ztf_2023_extended_scan["scan_control_max_z"]
                    for row in ztf_2023_extended_scan["state_results"]
                    if row["target"]["z"] is not None and ztf_2023_extended_scan["scan_control_max_z"] is not None
                ),
            },
            "posterior_track_coverage_post_designation": ztf_2023_extended_coverage["coverage"],
            "leave_one_night_out": loo_summary(ztf_2023_extended_loo),
            "night_disjoint_subsets": subset_summary(ztf_2023_extended_subsets),
            "zr_local_injection_recovery": injection_summary(ztf_2023_extended_injection),
            "zg_dense_posterior_scan": ztf2025_scan_summary(ztf_2023_extended_zg_scan),
            "zg_local_injection_recovery": injection_summary(ztf_2023_extended_zg_injection),
            "zg_fixed_position_cross_filter": ztf2023_cross_filter_summary(ztf_2023_extended_crossfilter),
            "cross_season_continuity": {
                "ztf_2020_2024_zr_scan": ztf2025_scan_summary(ztf_pre2025_extended_scan),
                "ztf_2025_scan": {
                    band: ztf2025_scan_summary(metrics)
                    for band, metrics in sorted(ztf_2025_extended_scans.items())
                },
                "ztf_2025_fixed_position_cross_filter": ztf2023_cross_filter_summary(ztf_2025_extended_crossfilter),
                "interpretation": "Continuity diagnostics using the same extended posterior outside the 2023 systematics window. They use the same lineage-corrected posterior as the regenerated season-specific validation suites below.",
            },
            "interpretation": "Including the independently recovered extended PS1 arc and lineage-valid TESS measurements keeps the 2023 zr assessment positive under the conservative posterior-scan control family: 159/160 sampled states exceed the all-state/all-control maximum, the least-squares orbit also passes, every zr leave-one-night-out scan remains positive, and zg is positive at the zr-frozen position in all shared-date omission tests. The conservative margin is narrower than in the pre-lineage run. This is independent ZTF evidence conditional on the extended TESS+PS1 arc, not a TESS-only prediction and not an all-sky archival search. The sparse chronological second half/even-night subsets remain control-limited, zg does not pass the conservative scan-family test by itself, and the interacting-ensemble posterior does not itself pass strict split-Rhat even though independent-chain validation is strict; therefore zg is supporting cross-filter evidence rather than an independent detection.",
        },
        "ztf_2025_validation": {
            "archive_availability": {
                band: ztf2025_archive_summary(metrics)
                for band, metrics in sorted(ztf_2025_archives.items())
            },
            "posterior_scan": {
                band: ztf2025_scan_summary(metrics)
                for band, metrics in sorted(ztf_2025_scans.items())
            },
            "night_disjoint_subsets": {
                band: subset_summary(metrics)
                for band, metrics in sorted(ztf_2025_subsets.items())
            },
            "leave_one_night_out": {
                band: loo_summary(metrics)
                for band, metrics in sorted(ztf_2025_loo.items())
            },
            "injection_recovery": {
                band: injection_summary(metrics)
                for band, metrics in sorted(ztf_2025_injections.items())
            },
            "legacy_pre_lineage_preprocessing_ablation": {
                band: ztf2025_ablation_summary(metrics)
                for band, metrics in sorted(ztf_2025_ablations.items())
            },
            "cross_filter_fixed_orbit_position_agreement_px": {
                "dx": abs(ztf_2025_extended_scans["zr"]["least_squares"]["target"]["x"] - ztf_2025_extended_scans["zg"]["least_squares"]["target"]["x"]),
                "dy": abs(ztf_2025_extended_scans["zr"]["least_squares"]["target"]["y"] - ztf_2025_extended_scans["zg"]["least_squares"]["target"]["y"]),
            },
            "interpretation": "The lineage-regenerated 2025 opposition-season zr scan is counted as positive independent archival evidence: all posterior states exceed the conservative scan-control family, all six leave-one-night-out scans remain positive, and strict scan-family injections are recoverable at 0.5x/1.0x reference flux. The zg scan is also positive and all six leave-one-night-out scans pass, but sparse subsets remain mixed and one large even-night peak is offset several pixels, so zg is counted as supporting same-survey cross-filter consistency rather than a stand-alone robust season. The preprocessing-ablation subfield is legacy pre-lineage context only. These remain narrow posterior-guided archival validations with empirical controls, not an all-sky archival search.",
        },
        "ztf_2026_preopposition_validation": {
            "archive_availability": {
                "primary_deep_quality_zr": ztf_archive_summary(ztf_2026pre_archive, "2026"),
                "one_per_local_night_sensitivity_zr": ztf_archive_summary(ztf_2026pre_nightly_archive, "2026"),
                "zg_unavailable": ztf_archive_summary(ztf_2026pre_zg_archive, "2026"),
            },
            "posterior_scan": ztf2025_scan_summary(ztf_2026pre_scan),
            "preprocessing_sensitivity": {
                "scalar_inverse_variance": {
                    "target_z": ztf_2026pre_scalar_scan["best"]["target"]["z"],
                    "scan_control_max_z": ztf_2026pre_scalar_scan["scan_control_max_z"],
                    "above_control": bool(ztf_2026pre_scalar_scan["best"]["target"]["z"] > ztf_2026pre_scalar_scan["scan_control_max_z"]),
                },
                "no_artifact_mask": {
                    "target_z": ztf_2026pre_nomask_scan["best"]["target"]["z"],
                    "scan_control_max_z": ztf_2026pre_nomask_scan["scan_control_max_z"],
                    "above_control": bool(ztf_2026pre_nomask_scan["best"]["target"]["z"] > ztf_2026pre_nomask_scan["scan_control_max_z"]),
                },
            },
            "one_per_local_night_sensitivity_scan": ztf2025_scan_summary(ztf_2026pre_nightly_scan) | {
                "same_state_control_pass_count": sum(
                    row["target"]["z"] is not None
                    and row["control_max_z"] is not None
                    and row["target"]["z"] > row["control_max_z"]
                    for row in ztf_2026pre_nightly_scan["state_results"]
                ),
                "same_state_control_test_count": len(ztf_2026pre_nightly_scan["state_results"]),
            },
            "leave_one_night_out": {
                "primary_deep_quality": loo_summary(ztf_2026pre_loo),
                "one_per_local_night_sensitivity": loo_summary(ztf_2026pre_nightly_loo),
            },
            "injection_recovery": {
                "primary_deep_quality": injection_summary(ztf_2026pre_injection),
                "one_per_local_night_sensitivity": injection_summary(ztf_2026pre_nightly_injection),
            },
            "two_exposure_night_disjoint_subsets": subset_summary(ztf_2026pre_subsets),
            "post_designation_track_coverage": {
                "best_state": ztf_2026pre_track_coverage["coverage"]["best_state"]["state_name"],
                "best_rms_separation_pixel": ztf_2026pre_track_coverage["coverage"]["best_state"]["rms_separation_pixel"],
                "best_max_separation_pixel": ztf_2026pre_track_coverage["coverage"]["best_state"]["max_separation_pixel"],
                "independent_validation_counted": False,
            },
            "interpretation": "Newly public pre-opposition 2026 zr data provide a positive posterior-guided ZTF consistency test. The four primary deep-quality exposures give a strong scan detection that remains positive under scalar inverse-variance and no-artifact-mask sensitivity scans, but two-exposure subsets are underpowered and one leave-one-night-out test fails its control family, so this small primary archive alone is not a uniform persistence demonstration. The expanded one-exposure-per-Palomar-night sensitivity archive (eleven distinct Palomar nights) is strongly positive and every leave-one-night-out scan remains positive; because it includes many shallower exposures and was added as a sensitivity extension, it strengthens but does not replace the primary deep-quality result. Reference-flux injections are recoverable while half-flux injections are not, so non-detections at lower flux would not be constraining. This is independent ZTF image evidence conditional on the TESS+extended-PS1 arc, not a TESS-only prediction, precision orbit refit, or all-sky archival search. No public zg target-field rows exist in the same pre-opposition metadata window, so 2026 cross-filter validation is presently unavailable.",
        },
        "late_ztf_injection_recovery": {
            "injection_offset_pixels": ztf_inj.get("injection_offset_pixels"),
            "candidate_mask_radius_pixels": ztf_inj.get("candidate_mask_radius_pixels"),
            "flux_scales": [row["flux_scale"] for row in ztf_inj["results"]],
            "recovered": [row["recovered"] for row in ztf_inj["results"]],
            "target_z": [row["best_target_z"] for row in ztf_inj["results"]],
            "control_max_z": [row["scan_control_max_z"] for row in ztf_inj["results"]],
        },
        "all_sky_scaling": scaling["survey_extrapolation"] | {"false_alarm_context": scaling["false_alarm_context"]},
        "ps1_false_match_controls": {
            "trial_count": ps1_false_match["trial_count"],
            "accepted_count": ps1_false_match["accepted_count"],
            "strong_accepted_count": ps1_false_match["strong_accepted_count"],
            "strong_accepted_rate_one_sided": ps1_false_match["strong_accepted_rate_one_sided"],
            "offset_radii_arcsec": ps1_false_match["offset_radii_arcsec"],
            "direction_count": ps1_false_match["direction_count"],
        },
        "igaps_int_audit": {
            "moving_prediction_exact_frames": igaps["moving_prediction_exact_coverage"]["all_frame_count"],
            "uniform_a_plus_plus_frames": igaps["moving_prediction_exact_coverage"]["uniform_a_plus_plus_count"],
            "distinct_nights": igaps["moving_prediction_exact_coverage"]["distinct_nights"],
            "r_pair_max_consistent_z": igaps.get("forced_photometry_diagnostic", {}).get("pair_consistency", {}).get("r", {}).get("maximum_consistent_minimum_z"),
            "g_pair_max_consistent_z": igaps.get("forced_photometry_diagnostic", {}).get("pair_consistency", {}).get("g", {}).get("maximum_consistent_minimum_z"),
            "validation_counted": False,
            "catalog_association": {
                "name": igaps_catalog["association"]["name"],
                "separation_arcsec": igaps_catalog["association"]["separation_arcsec"],
                "strict_background_count": igaps_catalog["selection"]["background_strict_source_count"],
                "uniform_poisson_upper_at_observed_separation": igaps_catalog["local_false_match_density"]["uniform_poisson_upper_at_observed_separation"],
                "forced_photometry_z": {
                    key: row["z"]
                    for key, row in igaps_catalog["forced_photometry_at_catalog_position"].items()
                },
                "weighted_ru_mag": igaps_catalog["photometric_consistency"]["weighted_ru_mag"],
                "expected_v_mag_no_phase": igaps_catalog["photometric_consistency"]["expected_v_mag_no_phase"],
                "posterior_max_separation_arcsec": igaps_posterior_spread.get("posterior_max_separation_arcsec"),
                "gaussian_mahalanobis_radius": igaps_posterior_spread.get("gaussian_mahalanobis_radius"),
                "extended_posterior_validation": {
                    "posterior": igaps_extended_catalog["posterior"],
                    "posterior_guided": True,
                    "separation_from_median_frame_prediction_arcsec": igaps_extended_catalog["association"]["separation_arcsec"],
                    "first_r_position_residual_arcsec": igaps_extended_spread.get("candidate_separation_arcsec"),
                    "strong_ps1_first_r_position_residual_arcsec": igaps_extended_strong.get("first_r_position_residual_arcsec"),
                    "strong_extended_prediction_separation_arcsec": igaps_extended_strong.get("strong_extended_prediction_separation_arcsec"),
                    "int_position_sigma_arcsec": igaps_extended_spread.get("measurement_sigma_arcsec"),
                    "posterior_sample_count": igaps_extended_spread.get("sample_count"),
                    "posterior_q90_separation_arcsec": igaps_extended_spread.get("posterior_q90_separation_arcsec"),
                    "sample_fraction_at_or_beyond_candidate": igaps_extended_spread.get("sample_fraction_at_or_beyond_candidate"),
                    "candidate_within_central90_posterior_cloud": igaps_extended_spread.get("candidate_within_central90_posterior_cloud"),
                    "candidate_within_posterior_plus_measurement_90": igaps_extended_spread.get("candidate_within_posterior_plus_measurement_90"),
                    "posterior_plus_measurement_mahalanobis_radius": igaps_extended_spread.get("posterior_plus_measurement_mahalanobis_radius"),
                    "strict_background_count": igaps_extended_catalog["selection"]["background_strict_source_count"],
                    "uniform_poisson_upper_at_observed_separation": igaps_extended_catalog["local_false_match_density"]["uniform_poisson_upper_at_observed_separation"],
                    "minimum_forced_photometry_z": min(
                        row["z"] for row in igaps_extended_catalog["forced_photometry_at_catalog_position"].values()
                    ),
                    "initial_chi2_excess_over_baseline": igaps_extended_orbit["initial_orbit_at_candidate"]["chi2_excess_over_baseline"],
                    "degrees_of_freedom_added": igaps_extended_orbit["initial_orbit_at_candidate"]["degrees_of_freedom_added"],
                    "initial_position_residual_sigma": igaps_extended_orbit["initial_orbit_at_candidate"]["int_position_residual_sigma"],
                    "joint_refit_chi2": igaps_extended_orbit["actual_candidate_joint_refit"]["fit"]["chi2"],
                    "same_radius_actual_chi2_rank_lowest_first": igaps_extended_orbit["same_radius_direction_controls"]["actual_chi2_rank_lowest_first"],
                    "direction_controls_discriminative": False,
                    "independent_position_photometry_evidence": True,
                    "empirical_duplicate_population_control": {
                        "cone_radius_deg": igaps_population["catalog_query"]["radius_deg"],
                        "duplicate_coverage_area_arcsec2": igaps_population["coverage"]["duplicate_area_arcsec2"],
                        "duplicate_coverage_time_span_minutes": igaps_population["coverage"]["time_span_minutes"],
                        "strict_source_count_including_target": igaps_population_broad["strict_source_count_including_target"],
                        "all_brightness_background_count": igaps_population_broad["all_brightness"]["background_count"],
                        "all_brightness_poisson_upper": igaps_population_broad["all_brightness"]["poisson_upper_at_observed_separation"],
                        "magnitude_matched_background_count": igaps_population_broad["magnitude_matched"]["background_count"],
                        "magnitude_matched_poisson_upper": igaps_population_broad["magnitude_matched"]["poisson_upper_at_observed_separation"],
                        "exact_target_frame_poisson_upper": igaps_population["exact_target_frame_control"]["poisson_upper_at_observed_separation"],
                    },
                    "moving_population_false_alarm_model_complete": False,
                    "complete_multi_night_orbit_confirmation": False,
                },
                "association_counted": False,
                "post_designation_identity_check": jpl_identity_summary(jpl_ident),
                "post_designation_mpec_crosscheck": {
                    "int_max_position_residual_arcsec": mpec_crosscheck["int_950_astrometry"]["max_position_residual_arcsec"],
                    "ps1_max_position_residual_arcsec": mpec_crosscheck["ps1_f51_astrometry"]["max_matched_night_position_residual_arcsec"],
                    "additional_ps1_mpec_nights_not_used": len(mpec_crosscheck["ps1_f51_astrometry"]["additional_mpec_nights_not_used_by_pipeline"]),
                    "ra_offset_convention_confirmed": True,
                    "independent_validation_counted": False,
                },
                "orbit_consistency": {
                    "initial_chi2_including_candidate": igaps_orbit["initial_orbit_at_candidate"]["chi2_including_candidate"],
                    "joint_refit_chi2": igaps_orbit["actual_candidate_joint_refit"]["fit"]["chi2"],
                    "joint_refit_candidate_residual_arcsec": igaps_orbit["actual_candidate_joint_refit"]["fit"]["epochs"]["igaps-rU-1083939"]["position_separation_arcsec"],
                    "joint_refit_semimajor_axis_au": igaps_orbit["actual_candidate_joint_refit"]["fit"]["elements"]["semimajor_axis_au"],
                    "paper_semimajor_axis_difference_au": igaps_orbit["paper_element_comparison"]["semimajor_axis_au"]["difference"],
                    "same_radius_control_count": igaps_orbit["same_radius_direction_controls"]["control_count"],
                    "actual_chi2_rank_lowest_first": igaps_orbit["same_radius_direction_controls"]["actual_chi2_rank_lowest_first"],
                    "best_control_minus_actual_chi2": -igaps_orbit["same_radius_direction_controls"]["actual_minus_best_control_chi2"],
                    "median_control_minus_actual_chi2": -igaps_orbit["same_radius_direction_controls"]["actual_minus_median_control_chi2"],
                    "actual_start_refit_max_abs_chi2_difference": igaps_orbit["same_radius_direction_controls"]["actual_start_refit_max_abs_chi2_difference"],
                    "independent_ps1_heldout_improvements_arcsec": {
                        label: row["position_improvement_arcsec"]
                        for label, row in igaps_orbit["leave_one_ps1_night_out"].items()
                        if label != "ps1-anchor-2010-11-17"
                    },
                    "multi_detection_joint_refits": {
                        interpretation: {
                            "chi2": row["fit"]["chi2"],
                            "dof": row["fit"]["dof"],
                            "max_igaps_position_residual_arcsec": row["max_igaps_position_residual_arcsec"],
                            "semimajor_axis_au": row["fit"]["elements"]["semimajor_axis_au"],
                        }
                        for interpretation, row in igaps_orbit["multi_detection_joint_refits"].items()
                    },
                    "consistency_supported": True,
                },
            },
        },
        "extended_ps1_validation": extended_ps1_summary(ps1_extended) | {
            "orbit_refit": {
                "extension_observation_count": ps1_extended_refit["extension_observation_count"],
                "extension_dates": ps1_extended_refit["extension_dates"],
                "extension_strong_accepted_count": ps1_extended_refit["extension_strong_accepted_count"],
                "chi2": ps1_extended_refit["fit"]["chi2"],
                "dof": ps1_extended_refit["fit"]["dof"],
                "semimajor_axis_au": ps1_extended_refit["fit"]["elements"]["semimajor_axis_au"],
                "eccentricity": ps1_extended_refit["fit"]["elements"]["eccentricity"],
                "inclination_deg": ps1_extended_refit["fit"]["elements"]["inclination_deg"],
                "official_semimajor_axis_difference_at_mpec_epoch_au": ps1_extended_refit["official_mpec_comparison_at_mpec_epoch"]["semimajor_axis_difference_au"],
                "extension_max_position_residual_arcsec": ps1_extended_refit["fit"]["extension_max_position_residual_arcsec"],
                "leave_one_extension_out_success_count": ps1_extended_refit["leave_one_extension_out"]["success_count"],
                "leave_one_extension_out_count": ps1_extended_refit["leave_one_extension_out"]["count"],
                "leave_one_extension_out_max_position_residual_arcsec": ps1_extended_refit["leave_one_extension_out"]["max_position_residual_arcsec"],
                "weighting_sensitivity": {
                    row["name"]: {
                        "semimajor_axis_at_mpec_epoch_au": row["elements_at_mpec_epoch"]["semimajor_axis_au"],
                        "official_semimajor_axis_difference_at_mpec_epoch_au": row["official_semimajor_axis_difference_at_mpec_epoch_au"],
                        "chi2": row["chi2"],
                        "dof": row["dof"],
                    }
                    for row in ps1_orbit_sensitivity["variants"]
                },
                "displaced_corridor_controls": {
                    "control_count": ps1_control_summary["control_totals"]["control_count"],
                    "target_residual_lt_10_arcsec_count": ps1_control_summary["target"]["residual_lt_10_arcsec_count"],
                    "target_residual_lt_20_arcsec_count": ps1_control_summary["target"]["residual_lt_20_arcsec_count"],
                    "newly_matched_residual_lt_10_arcsec_count": ps1_control_summary["target"]["newly_matched_residual_lt_10_arcsec_count"],
                    "newly_matched_max_residual_arcsec": ps1_control_summary["target"]["newly_matched_max_residual_arcsec"],
                    "control_accepted_track_count": ps1_control_summary["control_totals"]["accepted_track_count"],
                    "control_strong_accepted_count": ps1_control_summary["control_totals"]["strong_accepted_count"],
                    "control_residual_lt_10_arcsec_count": ps1_control_summary["control_totals"]["residual_lt_10_arcsec_count"],
                    "control_residual_lt_20_arcsec_count": ps1_control_summary["control_totals"]["residual_lt_20_arcsec_count"],
                    "control_matched_mpec_date_count": ps1_control_summary["control_totals"]["matched_mpec_date_count"],
                },
                "post_designation_mpec_orbit_diagnostic": {
                    row["name"]: {
                        "semimajor_axis_at_mpec_epoch_au": row["elements_at_mpec_epoch"]["semimajor_axis_au"],
                        "official_semimajor_axis_difference_at_mpec_epoch_au": row["official_semimajor_axis_difference_at_mpec_epoch_au"],
                        "chi2": row["chi2"],
                        "dof": row["dof"],
                    }
                    for row in mpec_orbit_diagnostic["variants"]
                },
                "post_designation_official_orbit_direct_evaluation": mpec_orbit_diagnostic["official_state_direct_evaluation"]["station_residuals"],
                "post_designation_official_orbit_at_reproduction_epoch": mpec_orbit_diagnostic["official_state_propagated_to_reproduction_epoch"]["elements"],
                "post_designation_common_epoch_orbit_comparison": {
                    "reproduction_start_semimajor_axis_at_mpec_epoch_au": next(row for row in mpec_orbit_diagnostic["variants"] if row["name"] == "mpec_all_including_c57_sigma_4")["elements_at_mpec_epoch"]["semimajor_axis_au"],
                    "official_start_semimajor_axis_at_mpec_epoch_au": next(row for row in mpec_orbit_diagnostic["variants"] if row["name"] == "mpec_all_including_c57_official_start")["elements_at_mpec_epoch"]["semimajor_axis_au"],
                    "reproduction_start_chi2": next(row for row in mpec_orbit_diagnostic["variants"] if row["name"] == "mpec_all_including_c57_sigma_4")["chi2"],
                    "official_start_chi2": next(row for row in mpec_orbit_diagnostic["variants"] if row["name"] == "mpec_all_including_c57_official_start")["chi2"],
                    "absolute_chi2_difference": abs(next(row for row in mpec_orbit_diagnostic["variants"] if row["name"] == "mpec_all_including_c57_sigma_4")["chi2"] - next(row for row in mpec_orbit_diagnostic["variants"] if row["name"] == "mpec_all_including_c57_official_start")["chi2"]),
                    "position_difference_at_mpec_epoch_km": next(row for row in mpec_orbit_diagnostic["variants"] if row["name"] == "mpec_all_including_c57_sigma_4")["position_difference_from_official_start_at_mpec_epoch_km"],
                },
            },
        },
        "subaru_access": {
            "cadc_matches": subaru["cadc_hsc_coordinate_match_count"],
            "smoka_reachable": subaru["smoka_https_probe"]["reachable"],
            "hsc_das_status": subaru["hsc_pdr3_das_probe"].get("status"),
        },
        "limitations": "Summary of benchmark-scale validation. The all-sky scan is an extrapolation rather than an executed survey; Subaru validation is access-blocked; the extended-posterior IGAPS/INT sequence is posterior-guided independent positional and photometric evidence, but it remains a single approximately eight-minute sequence that cannot measure the slow rate or provide a multi-night orbit confirmation, and its moving-population false-alarm model remains incomplete despite the strengthened empirical strict-duplicate control; post-designation JPL/MPEC checks confirm identity and astrometric consistency but are not counted as additional independent validation; the extended scan recovers all eight official MPEC PS1 nights but remains a narrow posterior-guided benchmark rather than an all-sky archival search; the August 2026 pre-opposition ZTF scan is positive but remains posterior-guided, flux/sensitivity limited below reference scale, and dependent on the one-per-night sensitivity archive for uniform night-omission persistence; single-sector scan false alarms remain contaminated by artifacts/asteroids; scan z values are empirical maxima rather than calibrated global false-alarm probabilities; production-chain circular-shift and block-permutation controls still reuse the same finite noise realizations rather than unlimited independent fresh-scramble trials, so their zero-exceedance bootstrap/exhaustive-mixture rates remain benchmark-scale diagnostics rather than a formal global false-alarm budget; ZTF spatial inverse-variance weighting is an interpolated empirical approximation; the extended-posterior 2023 zr assessment is positive under conservative controls, but uniform persistence in the sparse late-season subset and an independent zg detection remain missing; zg fixed-position cross-filter consistency is supporting same-survey evidence rather than an independent detection, and post-designation official-track audits explain residual systematics without counting as independent validation.",
    }
    out = ROOT / "paper-level-validation-summary.json"
    out.write_text(json.dumps(json_ready(output), separators=(",", ":"), allow_nan=False) + "\n", encoding="utf-8")
    print(json.dumps({"out": str(out)}, separators=(",", ":")), flush=True)


if __name__ == "__main__":
    main()
