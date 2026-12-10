"""Chain-level false-alarm diagnostic using synchronized scrambled-time scans."""
import argparse
import json
from pathlib import Path

import numpy as np
from astropy.io import fits
from astropy.wcs import WCS

from blind_search import json_ready, mean_motion_velocity
import link_epochs as le


def convert_candidates(fits_path, candidates, slope_offset=0.0):
    with fits.open(fits_path) as hdul:
        wcs = WCS(hdul[2].header).celestial
    converted = []
    for candidate in candidates:
        ra, dec = wcs.pixel_to_world_values(candidate["x"], candidate["y"])
        jacobian = le.local_wcs_jacobian(wcs, candidate["x"], candidate["y"])
        vx, vy = candidate.get("mean_vx", candidate["vx"]), candidate.get("mean_vy", candidate["vy"])
        if "mean_vx" not in candidate or "mean_vy" not in candidate:
            vx, vy = mean_motion_velocity(candidate, slope_offset)
        dra = jacobian["dra_dx"] * vx + jacobian["dra_dy"] * vy
        ddec = jacobian["ddec_dx"] * vx + jacobian["ddec_dy"] * vy
        converted.append({
            **candidate,
            "mean_vx": float(vx),
            "mean_vy": float(vy),
            "ra_deg": float(ra),
            "dec_deg": float(dec),
            "dra_deg_day": float(dra),
            "ddec_deg_day": float(ddec),
        })
    return converted, [float(x) for x in wcs.wcs.crval]


def prepare_epoch(label, fits_path, blind_metrics_path, control_metrics_path):
    blind_metrics = json.loads(Path(blind_metrics_path).read_text(encoding="utf-8"))
    control_metrics = json.loads(Path(control_metrics_path).read_text(encoding="utf-8"))
    trials = control_metrics.get("control_candidates")
    if not trials:
        raise ValueError(f"{control_metrics_path}: no saved control candidates")
    identity_keys = ["sector", "rows_read", "cutout_shape"]
    mismatched = [
        key for key in identity_keys
        if key in blind_metrics and key in control_metrics and blind_metrics[key] != control_metrics[key]
    ]
    if not np.isclose(
        blind_metrics.get("reference_epoch_btjd", np.nan),
        control_metrics.get("reference_epoch_btjd", np.nan),
        rtol=0.0,
        atol=1e-9,
    ):
        mismatched.append("reference_epoch_btjd")
    if blind_metrics.get("fits_sha256") != control_metrics.get("fits_sha256"):
        for key in ["center_ra", "center_dec"]:
            if not np.isclose(blind_metrics.get(key, np.nan), control_metrics.get(key, np.nan), atol=2e-3):
                mismatched.append(key)
        if mismatched:
            mismatched.append("fits_sha256")
    if mismatched:
        raise ValueError(
            f"{control_metrics_path}: control metadata do not match the blind epoch ({', '.join(mismatched)})"
        )
    converted = []
    crval = None
    for candidates in trials:
        epoch_candidates, crval = convert_candidates(
            fits_path, candidates,
            slope_offset=float(control_metrics.get("quadratic_velocity_slope_offset_days", 0.0)),
        )
        converted.append(epoch_candidates)
    return {
        "label": label,
        "reference_epoch_btjd": float(blind_metrics["reference_epoch_btjd"]),
        "crval": crval,
        "trials": converted,
    }


def link_trial(prepared, trial_index, ra_ref, dec_ref,
               position_sigma_deg=0.003, velocity_sigma_deg_day=0.0002):
    epochs = []
    for item in prepared:
        epoch = {
            "label": item["label"],
            "reference_epoch_btjd": item["reference_epoch_btjd"],
            "candidates": item["trials"][trial_index],
        }
        epochs.append(epoch)
    east, north = le.tangent_basis(ra_ref, dec_ref)
    for epoch in epochs:
        projection, derivative = le.earth_projection_and_derivative(
            epoch["reference_epoch_btjd"], east, north
        )
        epoch["earth_projection_au"] = projection
        epoch["earth_derivative_au_day"] = derivative
    le.add_tangent_coordinates(epochs, ra_ref, dec_ref)
    return le.link_candidates(
        epochs,
        position_sigma_deg=position_sigma_deg,
        velocity_sigma_deg_day=velocity_sigma_deg_day,
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--epoch", nargs=4, action="append", required=True,
                        metavar=("LABEL", "FITS", "BLIND_METRICS", "CONTROL_METRICS"))
    parser.add_argument("--out", type=Path, default=Path("chain-false-alarm-results"))
    parser.add_argument("--observed-chi2", type=float, required=True)
    parser.add_argument("--position-sigma-deg", type=float, default=0.003)
    parser.add_argument("--velocity-sigma-deg-day", type=float, default=0.0002)
    args = parser.parse_args()
    if len(args.epoch) < 2:
        parser.error("chain-level calibration requires at least two epochs")

    prepared = [
        prepare_epoch(label, Path(fits_path), Path(blind_path), Path(control_path))
        for label, fits_path, blind_path, control_path in args.epoch
    ]
    trial_count = min(len(item["trials"]) for item in prepared)
    ra_ref = float(np.mean([item["crval"][0] for item in prepared]))
    dec_ref = float(np.mean([item["crval"][1] for item in prepared]))

    rows = []
    for trial in range(trial_count):
        linked = link_trial(
            prepared, trial, ra_ref, dec_ref,
            position_sigma_deg=args.position_sigma_deg,
            velocity_sigma_deg_day=args.velocity_sigma_deg_day,
        )
        physical = [row for row in linked if row["physical_distance"]]
        top = physical[0] if physical else linked[0]
        rows.append({
            "trial": trial,
            "chi2": top["chi2"],
            "distance_au": top["distance_au"],
            "epoch_ranks": top["epoch_ranks"],
            "physical_distance": top["physical_distance"],
        })
        if (trial + 1) % 5 == 0:
            print(f"linked control trials: {trial + 1}/{trial_count}", flush=True)

    exceedances = int(np.count_nonzero([row["chi2"] <= args.observed_chi2 for row in rows]))
    result = {
        "mode": "chain-level scrambled-time false-alarm diagnostic",
        "limitation": "Trial indices pair independently generated within-sector time scrambles. This tests spurious cross-epoch geometrical/parallax coherence but is still an empirical diagnostic, not a formal global false-alarm probability. Forward scans may use consistency-vetted candidates while these controls use raw clusters, making the comparison conservative.",
        "trial_count": trial_count,
        "observed_chi2": args.observed_chi2,
        "sigmas": {
            "position_deg": args.position_sigma_deg,
            "velocity_deg_day": args.velocity_sigma_deg_day,
        },
        "control_chi2_median": float(np.median([row["chi2"] for row in rows])),
        "control_chi2_min": float(np.min([row["chi2"] for row in rows])),
        "control_chi2_max": float(np.max([row["chi2"] for row in rows])),
        "exceedances_chi2_le_observed": exceedances,
        "empirical_exceedance_rate": float((exceedances + 1) / (trial_count + 1)),
        "trials": rows,
    }
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "chain-false-alarm-metrics.json").write_text(
        json.dumps(json_ready(result), indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    print(json.dumps({k: result[k] for k in [
        "trial_count", "control_chi2_median", "control_chi2_min", "control_chi2_max",
        "exceedances_chi2_le_observed", "empirical_exceedance_rate"
    ]}, indent=2), flush=True)


if __name__ == "__main__":
    main()
