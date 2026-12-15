"""Blind-search injection–recovery campaign on Gaia-subtracted residuals.

Injections are added before temporal cleaning and velocity scanning, but after
the static Gaia/ePSF model fit. This measures moving-source recovery in the
real residual noise field; it is not yet a full raw-frame end-to-end injection
through the ePSF fit.
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np
from scipy.special import erf

import pilot
from blind_search import (
    cluster_candidates,
    json_ready,
    physical_domain,
    prepare_search_frames,
    scan_velocities,
    velocity_grid,
)
from gaia_pilot import load_residuals, quality_bins


def inject_moving_source(residuals, tau, x0, y0, vx, vy, total_flux, sigma_pix=0.8):
    yy, xx = np.indices(residuals.shape[1:])
    centers_x = x0 + vx * tau
    centers_y = y0 + vy * tau
    injected = residuals.copy()
    scale = np.sqrt(2) * sigma_pix
    for i in range(len(residuals)):
        px = 0.5 * (erf((xx + 0.5 - centers_x[i]) / scale) - erf((xx - 0.5 - centers_x[i]) / scale))
        py = 0.5 * (erf((yy + 0.5 - centers_y[i]) / scale) - erf((yy - 0.5 - centers_y[i]) / scale))
        injected[i] += total_flux * px * py
    return injected


def scan_injection(residuals, tm, vxs, vys, margin, reference_epoch):
    data, weights, _ = prepare_search_frames(residuals, tm)
    tau = tm - reference_epoch
    out = scan_velocities(data, weights, tau, vxs, vys, margin)
    rows = [
        {
            "z": float(out[i, 0]),
            "x": int(out[i, 1]),
            "y": int(out[i, 2]),
            "vx": float(vxs[i]),
            "vy": float(vys[i]),
            "weighted_mean": float(out[i, 3]),
        }
        for i in range(len(out))
    ]
    return cluster_candidates(rows, max_candidates=10)


def best_injection_match(candidates, truth, position_tolerance=2.0, velocity_tolerance=0.1):
    matches = []
    for candidate in candidates:
        position_error = float(np.hypot(candidate["x"] - truth["x"], candidate["y"] - truth["y"]))
        velocity_error = float(np.hypot(candidate["vx"] - truth["vx"], candidate["vy"] - truth["vy"]))
        matches.append({
            **candidate,
            "position_error_px": position_error,
            "velocity_error_px_per_day": velocity_error,
        })
    valid = [
        row for row in matches
        if row["position_error_px"] <= position_tolerance and row["velocity_error_px_per_day"] <= velocity_tolerance
    ]
    if not valid:
        return None, matches
    return min(valid, key=lambda row: row["rank"]), matches


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("fits", type=Path)
    parser.add_argument("--gaia-cache", type=Path, required=True)
    parser.add_argument("--residual-cache", type=Path, required=True)
    parser.add_argument("--out", type=Path, default=Path("injection-results"))
    parser.add_argument("--margin", type=int, default=8)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--fluxes", type=float, nargs="+", default=[0.8, 1.5, 3.0])
    parser.add_argument("--epsf-solver", default="fast-normal-equations-v1")
    args = parser.parse_args()

    started = time.time()
    source, wcs, meta, residuals, coefficients = load_residuals(
        args.fits, args.gaia_cache, args.residual_cache, epsf_solver=args.epsf_solver
    )
    use_bins, rejection_meta = quality_bins(residuals, coefficients)
    residuals = residuals[use_bins]
    tm = source.time[use_bins]
    reference_epoch = float(np.median(source.time))
    tau = tm - reference_epoch

    grid_vxs, grid_vys = velocity_grid(-3.0, 3.0, 0.03, -0.75, 0.75, 0.03)
    domain = physical_domain(grid_vxs, grid_vys)
    domain_index = np.flatnonzero(domain)
    vxs = np.ascontiguousarray(grid_vxs[domain_index])
    vys = np.ascontiguousarray(grid_vys[domain_index])

    null_candidates = scan_injection(residuals, tm, vxs, vys, args.margin, reference_epoch)
    positions = [(48, 42), (52, 36), (45, 55)]
    velocities = [(-2.70, 0.0), (-2.10, -0.06), (-1.50, 0.12)]
    fluxes = list(args.fluxes)
    rows = []
    for x0, y0 in positions:
        for vx, vy in velocities:
            for total_flux in fluxes:
                truth = {"x": x0, "y": y0, "vx": vx, "vy": vy}
                injected = inject_moving_source(residuals, tau, x0, y0, vx, vy, total_flux)
                candidates = scan_injection(injected, tm, vxs, vys, args.margin, reference_epoch)
                match, matches = best_injection_match(candidates, truth)
                rows.append({
                    "x": x0,
                    "y": y0,
                    "vx": vx,
                    "vy": vy,
                    "input_total_e_per_s": total_flux,
                    "recovered": match is not None and match["rank"] <= 5,
                    "match": match,
                    "top_candidates": candidates[:5],
                })
                print(
                    f"injection x{x0} y{y0} vx{vx} vy{vy} flux{total_flux}: "
                    f"recovered={rows[-1]['recovered']} rank={None if match is None else match['rank']}",
                    flush=True,
                )

    args.out.mkdir(parents=True, exist_ok=True)
    grouped = {}
    for flux in fluxes:
        subset = [row for row in rows if row["input_total_e_per_s"] == flux]
        grouped[str(flux)] = {
            "count": len(subset),
            "recovered": int(sum(row["recovered"] for row in subset)),
            "recovery_fraction": float(np.mean([row["recovered"] for row in subset])),
        }
    result = {
        "mode": "post-static-model blind injection–recovery in real residuals",
        "limitation": "Injections enter before temporal cleaning and blind scanning but after the Gaia/ePSF static-sky fit; raw-frame end-to-end injections through that fit remain future work.",
        "input_bins": int(len(source.time)),
        "retained_bins": int(len(tm)),
        "velocity_trials": int(len(vxs)),
        "null_top_candidates": null_candidates[:5],
        "flux_summary": grouped,
        "injections": rows,
        "elapsed_seconds": float(time.time() - started),
        **rejection_meta,
        **meta,
    }
    (args.out / "injection-metrics.json").write_text(
        json.dumps(json_ready(result), separators=(",", ":"), allow_nan=False) + "\n", encoding="utf-8"
    )
    print(json.dumps(json_ready({"flux_summary": grouped, "elapsed_seconds": result["elapsed_seconds"]}), indent=2), flush=True)


if __name__ == "__main__":
    main()
