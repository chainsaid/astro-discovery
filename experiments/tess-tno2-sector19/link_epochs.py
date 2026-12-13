"""Link blind TESS moving-object candidates across independent epochs.

The linker uses only blind-scan candidates. It fits a linear heliocentric
motion plus first-order Earth-parallax model jointly to each candidate chain's
three sky positions and three within-sector angular velocities. Benchmark truth
is compared only after ranking chains.
"""
import argparse
import json
from itertools import product
from pathlib import Path

import numpy as np
from astropy.coordinates import get_body_barycentric, solar_system_ephemeris
from astropy.io import fits
from astropy.time import Time
from astropy.wcs import WCS

from blind_search import json_ready, mean_motion_velocity
from gaia_pilot import sha256_file
from tess_ephemeris import TessEphemeris

solar_system_ephemeris.set("builtin")


def wrapped_delta_ra(ra_after, ra_before):
    return (ra_after - ra_before + 180.0) % 360.0 - 180.0


def local_wcs_jacobian(wcs, x, y, step=0.5):
    ra_x0, dec_x0 = wcs.pixel_to_world_values(x - step, y)
    ra_x1, dec_x1 = wcs.pixel_to_world_values(x + step, y)
    ra_y0, dec_y0 = wcs.pixel_to_world_values(x, y - step)
    ra_y1, dec_y1 = wcs.pixel_to_world_values(x, y + step)
    return {
        "dra_dx": wrapped_delta_ra(ra_x1, ra_x0) / (2 * step),
        "dra_dy": wrapped_delta_ra(ra_y1, ra_y0) / (2 * step),
        "ddec_dx": (dec_x1 - dec_x0) / (2 * step),
        "ddec_dy": (dec_y1 - dec_y0) / (2 * step),
    }


def moving_followup_candidate_rows(metrics):
    """Select all scan-state production candidates, including consistency failures.

    Moving-followup scan linking deliberately carries consistency state instead
    of deleting partial-track candidates.  Archive ephemeris adaptation needs the
    same ranked candidate set; consistency filtering is a quality diagnostic,
    not part of the geometric ephemeris input.
    """
    rows = metrics.get("post_selection_candidate_matched_calibrations")
    if rows is None:
        rows = metrics["forward_time"]["clustered_candidates"]
    return list(rows), "moving-followup-production-candidates"


def forward_candidate_rows(metrics):
    """Select the production forward candidates used for cross-epoch linking."""
    rows = metrics.get("post_selection_consistency_filtered_candidates")
    if rows is None:
        rows = metrics.get("consistent_candidates")
    if rows is not None:
        normalized = []
        for row in rows:
            row = dict(row)
            if "z" not in row and "calibrated_matched_filter_snr" in row:
                row["z"] = row["calibrated_matched_filter_snr"]
            normalized.append(row)
        return normalized, "consistency-filtered"
    return metrics["forward_time"]["clustered_candidates"], "raw-forward-clusters"


def load_epoch(label, fits_path, metrics_path, max_candidates, candidate_set="forward_time"):
    metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
    fits_hash = sha256_file(fits_path)
    exact_hash_match = metrics.get("fits_sha256") == fits_hash
    with fits.open(fits_path) as hdul:
        wcs = WCS(hdul[2].header).celestial
        primary_sector = hdul[0].header.get("SECTOR", hdul[1].header.get("SECTOR"))
        row_count = len(hdul[1].data)
        cutout_shape = [int(hdul[2].header["NAXIS2"]), int(hdul[2].header["NAXIS1"])]
    if "cutout_shape" not in metrics:
        raise ValueError(f"{label}: metrics lack the cutout pixel shape needed for safe linking")
    identity_match = (
        int(metrics.get("sector", -1)) == int(primary_sector or -2)
        and int(metrics.get("rows_read", -1)) == row_count
        and list(metrics["cutout_shape"]) == cutout_shape
        and np.isclose(metrics.get("center_ra", np.nan), wcs.wcs.crval[0], atol=2e-3)
        and np.isclose(metrics.get("center_dec", np.nan), wcs.wcs.crval[1], atol=2e-3)
    )
    if not exact_hash_match and not identity_match:
        raise ValueError(f"{label}: metrics were generated from a different FITS cutout")
    if candidate_set == "forward_time":
        # Curve-aware searches write consistency-vetted forward candidates.  Use
        # those when available; older linear-scan metrics only have raw clusters.
        candidate_rows, candidate_source = forward_candidate_rows(metrics)
    elif candidate_set == "moving_followup_scan_state":
        candidate_rows, candidate_source = moving_followup_candidate_rows(metrics)
    else:
        candidate_rows = metrics["time_controls"][candidate_set]["clustered_candidates"]
        candidate_source = f"time-control:{candidate_set}"
    slope_offset = float(metrics.get("quadratic_velocity_slope_offset_days", 0.0))
    candidates = []
    for candidate in candidate_rows[:max_candidates]:
        vx, vy = candidate.get("mean_vx", candidate["vx"]), candidate.get("mean_vy", candidate["vy"])
        if "mean_vx" not in candidate or "mean_vy" not in candidate:
            vx, vy = mean_motion_velocity(candidate, slope_offset)
        ra, dec = wcs.pixel_to_world_values(candidate["x"], candidate["y"])
        jacobian = local_wcs_jacobian(wcs, candidate["x"], candidate["y"])
        dra = jacobian["dra_dx"] * vx + jacobian["dra_dy"] * vy
        ddec = jacobian["ddec_dx"] * vx + jacobian["ddec_dy"] * vy
        candidates.append({
            **candidate,
            "mean_vx": float(vx),
            "mean_vy": float(vy),
            "ra_deg": float(ra),
            "dec_deg": float(dec),
            "dra_deg_day": float(dra),
            "ddec_deg_day": float(ddec),
        })
    return {
        "label": label,
        "fits_path": fits_path,
        "metrics_path": metrics_path,
        "fits_sha256": fits_hash,
        "fits_validation": "exact_sha256" if exact_hash_match else "observation_identity",
        "reference_epoch_btjd": float(metrics["reference_epoch_btjd"]),
        "time_offset_range_days": metrics.get("time_offset_range_days", [-12.5, 12.5]),
        "crval": [float(x) for x in wcs.wcs.crval],
        "candidates": candidates,
        "candidate_source": candidate_source,
    }


def tangent_basis(ra_deg, dec_deg):
    ra = np.radians(ra_deg)
    dec = np.radians(dec_deg)
    east = np.array([-np.sin(ra), np.cos(ra), 0.0])
    north = np.array([-np.sin(dec) * np.cos(ra), -np.sin(dec) * np.sin(ra), np.cos(dec)])
    return east, north


def earth_projection(btjd, east, north, offset_days=0.0):
    time = Time(btjd + 2457000.0 + offset_days, format="jd", scale="tdb")
    earth = get_body_barycentric("earth", time).xyz.to_value("au")
    sun = get_body_barycentric("sun", time).xyz.to_value("au")
    vector = earth - sun
    return np.array([np.dot(vector, east), np.dot(vector, north)])


def earth_projection_and_derivative(btjd, east, north, step_days=0.05):
    center = earth_projection(btjd, east, north)
    plus = earth_projection(btjd, east, north, step_days)
    minus = earth_projection(btjd, east, north, -step_days)
    return center, (plus - minus) / (2 * step_days)


def tess_projection_and_derivative(btjd, east, north, ephemeris, time_offset_range=(-12.5, 12.5)):
    """Reference position and sector-mean observer motion in the tangent plane."""
    jd = float(btjd) + 2457000.0
    start_offset, end_offset = [float(x) for x in time_offset_range]
    position = ephemeris.position_equatorial(jd)
    start = ephemeris.position_equatorial(jd + start_offset)
    end = ephemeris.position_equatorial(jd + end_offset)
    velocity = (end - start) / (end_offset - start_offset)
    return (
        np.array([np.dot(position, east), np.dot(position, north)]),
        np.array([np.dot(velocity, east), np.dot(velocity, north)]),
    )


def attach_observer_projection(epochs, east, north, use_tess=True, cache_dir="tess-ephemeris-cache", step_hours=3.0, cache_only=False):
    tess_ephemeris = None
    if use_tess:
        tess_ephemeris = TessEphemeris.load_windows([
            (epoch["reference_epoch_btjd"] + 2457000.0 + min(epoch.get("time_offset_range_days", [-12.5, 12.5])) - 0.25,
             epoch["reference_epoch_btjd"] + 2457000.0 + max(epoch.get("time_offset_range_days", [-12.5, 12.5])) + 0.25)
            for epoch in epochs
        ], cache_dir=cache_dir, step_hours=step_hours, cache_only=cache_only)
    for epoch in epochs:
        time_range = epoch.get("time_offset_range_days", [-12.5, 12.5])
        if tess_ephemeris is None:
            start_offset, end_offset = [float(x) for x in time_range]
            projection = earth_projection(epoch["reference_epoch_btjd"], east, north)
            derivative = (
                earth_projection(epoch["reference_epoch_btjd"], east, north, end_offset)
                - earth_projection(epoch["reference_epoch_btjd"], east, north, start_offset)
            ) / (end_offset - start_offset)
        else:
            projection, derivative = tess_projection_and_derivative(
                epoch["reference_epoch_btjd"], east, north, tess_ephemeris,
                time_offset_range=time_range,
            )
        epoch["earth_projection_au"] = projection
        epoch["earth_derivative_au_day"] = derivative
    return epochs


def add_tangent_coordinates(epochs, ra_ref, dec_ref):
    cos_dec = np.cos(np.radians(dec_ref))
    for epoch in epochs:
        for candidate in epoch["candidates"]:
            dra = (candidate["ra_deg"] - ra_ref + 180.0) % 360.0 - 180.0
            candidate["xi_deg"] = float(dra * cos_dec)
            candidate["eta_deg"] = float(candidate["dec_deg"] - dec_ref)
            candidate["vxi_deg_day"] = float(candidate["dra_deg_day"] * cos_dec)
            candidate["veta_deg_day"] = float(candidate["ddec_deg_day"])


def fit_chain(chain, epochs, position_sigma_deg=0.003, velocity_sigma_deg_day=0.0002):
    """Fit positions and velocities to linear heliocentric motion plus parallax."""
    ref0 = epochs[0]["reference_epoch_btjd"]
    rows = []
    values = []
    sigmas = []
    for candidate, epoch in zip(chain, epochs):
        dt = epoch["reference_epoch_btjd"] - ref0
        ep = epoch["earth_projection_au"]
        edot = epoch["earth_derivative_au_day"]
        for dim, pos_key, vel_key in [
            (0, "xi_deg", "vxi_deg_day"),
            (1, "eta_deg", "veta_deg_day"),
        ]:
            row = np.zeros(5)
            row[dim] = 1.0
            row[dim + 2] = dt
            row[4] = -ep[dim]
            rows.append(row)
            values.append(candidate[pos_key])
            sigmas.append(position_sigma_deg)

            row = np.zeros(5)
            row[dim + 2] = 1.0
            row[4] = -edot[dim]
            rows.append(row)
            values.append(candidate[vel_key])
            sigmas.append(velocity_sigma_deg_day)
    design = np.array(rows)
    values = np.array(values)
    sigmas = np.array(sigmas)
    weighted_design = design / sigmas[:, None]
    weighted_values = values / sigmas
    coefficients = np.linalg.lstsq(weighted_design, weighted_values, rcond=None)[0]
    residuals = (design @ coefficients - values) / sigmas
    chi2 = float(np.sum(residuals**2))
    parallax_deg = float(coefficients[4])
    distance_au = float(57.29577951308232 / parallax_deg) if parallax_deg > 0 else None
    return {
        "chi2": chi2,
        "dof": int(len(values) - len(coefficients)),
        "heliocentric_reference_xi_deg": float(coefficients[0]),
        "heliocentric_reference_eta_deg": float(coefficients[1]),
        "heliocentric_rate_xi_deg_day": float(coefficients[2]),
        "heliocentric_rate_eta_deg_day": float(coefficients[3]),
        "heliocentric_rate_xi_deg_year": float(coefficients[2] * 365.25),
        "heliocentric_rate_eta_deg_year": float(coefficients[3] * 365.25),
        "parallax_deg": parallax_deg,
        "distance_au": distance_au,
        "normalized_residuals": [float(x) for x in residuals],
    }


def link_candidates(epochs, position_sigma_deg=0.003, velocity_sigma_deg_day=0.0002,
                    min_distance_au=10.0, max_distance_au=300.0):
    linked = []
    labels = [epoch["label"] for epoch in epochs]
    for chain in product(*(epoch["candidates"] for epoch in epochs)):
        fit = fit_chain(chain, epochs, position_sigma_deg, velocity_sigma_deg_day)
        distance = fit["distance_au"]
        physical = distance is not None and min_distance_au <= distance <= max_distance_au
        linked.append({
            "epoch_ranks": {label: candidate["rank"] for label, candidate in zip(labels, chain)},
            "epoch_positions": {
                label: {
                    "x": candidate["x"],
                    "y": candidate["y"],
                    "ra_deg": candidate["ra_deg"],
                    "dec_deg": candidate["dec_deg"],
                    "z": candidate["z"],
                }
                for label, candidate in zip(labels, chain)
            },
            "physical_distance": bool(physical),
            **fit,
        })
    linked.sort(key=lambda row: row["chi2"])
    for rank, row in enumerate(linked, start=1):
        row["chain_rank"] = rank
    physical_rows = [row for row in linked if row["physical_distance"]]
    for rank, row in enumerate(physical_rows, start=1):
        row["physical_chain_rank"] = rank
    for row in linked:
        row.setdefault("physical_chain_rank", None)
    return linked


def attach_truth_benchmark(linked, epochs):
    """Benchmark-only check after chain ranking."""
    truth_positions = {}
    for epoch in epochs:
        metrics = json.loads(epoch["metrics_path"].read_text(encoding="utf-8"))
        truth_positions[epoch["label"]] = metrics["post_selection_benchmark_truth"]
    for row in linked:
        errors = {}
        for epoch in epochs:
            truth = truth_positions[epoch["label"]]
            position = row["epoch_positions"][epoch["label"]]
            errors[epoch["label"]] = float(np.hypot(position["x"] - truth["x"], position["y"] - truth["y"]))
        row["post_selection_position_errors_px"] = errors
    return linked


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--epoch", nargs=3, action="append", required=True,
                        metavar=("LABEL", "FITS", "METRICS"),
                        help="epoch label, FITS cutout, and blind metrics JSON; repeat three or more times")
    parser.add_argument("--candidate-set", choices=["forward_time", "reversed_time", "permuted_time"],
                        default="forward_time")
    parser.add_argument("--out", type=Path, default=None,
                        help="output directory; defaults to link-results for forward_time and link-results-<candidate-set> for controls")
    parser.add_argument("--max-candidates", type=int, default=10)
    parser.add_argument("--position-sigma-deg", type=float, default=0.003)
    parser.add_argument("--velocity-sigma-deg-day", type=float, default=0.0002)
    parser.add_argument("--min-distance-au", type=float, default=10.0)
    parser.add_argument("--max-distance-au", type=float, default=300.0)
    parser.add_argument("--ephemeris-cache", type=Path, default=Path("tess-ephemeris-cache"))
    parser.add_argument("--ephemeris-step-hours", type=float, default=3.0)
    parser.add_argument("--ephemeris-cache-only", action="store_true")
    parser.add_argument("--earth-center-observer", action="store_true")
    args = parser.parse_args()
    if len(args.epoch) < 2:
        parser.error("candidate-chain linking requires at least two epochs")
    if args.out is None:
        suffix = "" if args.candidate_set == "forward_time" else f"-{args.candidate_set}"
        args.out = Path(f"link-results{suffix}")

    epochs = [
        load_epoch(label, Path(fits_path), Path(metrics_path), args.max_candidates,
                   candidate_set=args.candidate_set)
        for label, fits_path, metrics_path in args.epoch
    ]
    ra_ref = float(np.mean([epoch["crval"][0] for epoch in epochs]))
    dec_ref = float(np.mean([epoch["crval"][1] for epoch in epochs]))
    east, north = tangent_basis(ra_ref, dec_ref)
    attach_observer_projection(
        epochs, east, north,
        use_tess=not args.earth_center_observer,
        cache_dir=args.ephemeris_cache,
        step_hours=args.ephemeris_step_hours,
        cache_only=args.ephemeris_cache_only,
    )
    add_tangent_coordinates(epochs, ra_ref, dec_ref)

    linked = link_candidates(
        epochs,
        position_sigma_deg=args.position_sigma_deg,
        velocity_sigma_deg_day=args.velocity_sigma_deg_day,
        min_distance_au=args.min_distance_au,
        max_distance_au=args.max_distance_au,
    )
    attach_truth_benchmark(linked, epochs)
    physical = [row for row in linked if row["physical_distance"]]
    result = {
        "mode": "blind candidate-chain linking; benchmark truth compared only after chain ranking",
        "candidate_set": args.candidate_set,
        "model": "linear heliocentric tangent-plane motion plus first-order Earth parallax" if args.earth_center_observer else "linear heliocentric tangent-plane motion plus first-order TESS-spacecraft parallax",
        "observer_ephemeris": None if args.earth_center_observer else "JPL Horizons TESS/-95 heliocentric ecliptic vectors; TDB; cubic Hermite interpolation",
        "epoch_count": len(epochs),
        "candidate_counts": {epoch["label"]: len(epoch["candidates"]) for epoch in epochs},
        "candidate_sources": {epoch["label"]: epoch["candidate_source"] for epoch in epochs},
        "tangent_reference": {"ra_deg": ra_ref, "dec_deg": dec_ref},
        "sigmas": {
            "position_deg": args.position_sigma_deg,
            "velocity_deg_day": args.velocity_sigma_deg_day,
        },
        "distance_prior_au": [args.min_distance_au, args.max_distance_au],
        "chain_count": len(linked),
        "top_chains": linked[:20],
        "top_physical_chain": physical[0] if physical else None,
        "epochs": [
            {
                "label": epoch["label"],
                "reference_epoch_btjd": epoch["reference_epoch_btjd"],
                "fits_sha256": epoch["fits_sha256"],
                "earth_projection_au": [float(x) for x in epoch["earth_projection_au"]],
                "earth_derivative_au_day": [float(x) for x in epoch["earth_derivative_au_day"]],
            }
            for epoch in epochs
        ],
    }
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "link-metrics.json").write_text(
        json.dumps(json_ready(result), separators=(",", ":"), allow_nan=False) + "\n", encoding="utf-8"
    )
    top = physical[0] if physical else linked[0]
    print(json.dumps(json_ready({
        "top_physical_chain": {
            "chain_rank": top.get("physical_chain_rank"),
            "overall_chain_rank": top["chain_rank"],
            "epoch_ranks": top["epoch_ranks"],
            "chi2": top["chi2"],
            "distance_au": top["distance_au"],
            "heliocentric_rate_deg_year": [
                top["heliocentric_rate_xi_deg_year"],
                top["heliocentric_rate_eta_deg_year"],
            ],
            "post_selection_position_errors_px": top["post_selection_position_errors_px"],
        },
        "next_physical_chi2": physical[1]["chi2"] if len(physical) > 1 else None,
    }), separators=(",", ":"), allow_nan=False), flush=True)


if __name__ == "__main__":
    main()
