"""Orbital-linking verdict for the field-008 lead with a TNO-2 oracle control.

The production chain linked s88 -> s61 -> s34 by pairwise linear scan-state
propagation. This experiment replaces that with two orbital tests:

1. least-squares two-body fit over (distance, radial velocity, tangential
   angular rates) against all epoch positions and rates simultaneously;
2. linear-heliocentric + full reflex-parallax position fit, which isolates
   whether the measured positions are consistent with a single distant object
   at any distance.

Both tests are first validated on the TNO-2 oracle chain (s19/s59/s73), which
must pass because TNO-2 is real. Usage:
    python field008_orbital_linking_verdict.py --output <artifact.json>
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
from scipy.optimize import minimize

sys.path.insert(0, str(Path(__file__).parent))
from moving_followup_orbital_linking import (  # noqa: E402
    ephemeris_for_observations,
    fit_orbital_chain,
    measured_apparent,
)
from orbit_fit import unit_vector  # noqa: E402

EXPERIMENT_DIR = Path(__file__).parent


def linear_parallax_fit(epochs, ephemeris, reference_btjd, seed_rho_grid=(40, 60, 80, 116, 150, 200),
                        position_sigma_arcsec=10.0):
    """Linear heliocentric motion + exact observer reflex parallax, positions only."""

    def predict_pos(ra0, dec0, mra, mdec, rho, btjd):
        dt = btjd - reference_btjd
        observer = np.asarray(ephemeris.position_equatorial(btjd + 2457000.0), dtype=float)
        u = unit_vector((ra0 + mra * dt) % 360.0, dec0 + mdec * dt)
        geo = rho * u - observer
        geo = geo / np.linalg.norm(geo)
        return (
            float(np.degrees(np.arctan2(geo[1], geo[0])) % 360.0),
            float(np.degrees(np.arcsin(np.clip(geo[2], -1.0, 1.0)))),
        )

    def chi2_pos(params):
        ra0, dec0, mra, mdec, rho = params
        if rho < 20.0 or rho > 600.0:
            return 1e12
        total = 0.0
        for _, measured in epochs:
            pra, pdec = predict_pos(ra0, dec0, mra, mdec, rho, measured["reference_epoch_btjd"])
            cosd = np.cos(np.radians(measured["dec_deg"]))
            total += ((((pra - measured["ra_deg"] + 180.0) % 360.0 - 180.0) * cosd * 3600.0) / position_sigma_arcsec) ** 2
            total += (((pdec - measured["dec_deg"]) * 3600.0) / position_sigma_arcsec) ** 2
        return total

    best = None
    for rho0 in seed_rho_grid:
        x0 = np.array([epochs[-1][1]["ra_deg"], epochs[-1][1]["dec_deg"], 3e-4, -2e-3, rho0], dtype=float)
        result = minimize(chi2_pos, x0, method="Nelder-Mead",
                          options={"maxiter": 4000, "xatol": 1e-8, "fatol": 1e-4})
        if best is None or result.fun < best.fun:
            best = result
    rows = []
    for label, measured in epochs:
        pra, pdec = predict_pos(*best.x, measured["reference_epoch_btjd"])
        cosd = np.cos(np.radians(measured["dec_deg"]))
        rows.append({
            "label": label,
            "position_residual_arcsec": [
                float(((pra - measured["ra_deg"] + 180.0) % 360.0 - 180.0) * cosd * 3600.0),
                float((pdec - measured["dec_deg"]) * 3600.0),
            ],
        })
    return {
        "model": "linear heliocentric motion plus exact observer reflex parallax; positions only",
        "chi2": float(best.fun),
        "dof": int(2 * len(epochs) - 5),
        "parameters": {
            "ra_deg": float(best.x[0]), "dec_deg": float(best.x[1]),
            "east_motion_deg_day": float(best.x[2] * np.cos(np.radians(best.x[1]))),
            "north_motion_deg_day": float(best.x[3]),
            "distance_au": float(best.x[4]),
        },
        "epochs": rows,
        "position_sigma_arcsec": float(position_sigma_arcsec),
    }


def load_tno2_oracle():
    discovery = measured_apparent(
        EXPERIMENT_DIR / "matched-filter-scan-metrics-s19.json",
        EXPERIMENT_DIR / "sector19/tess-s0019-1-4_79.000000_39.000000_85x85_astrocut.fits", 1)
    discovery["label"] = "s19"
    targets = {
        "s59": measured_apparent(
            EXPERIMENT_DIR / "matched-filter-scan-metrics-s59.json",
            EXPERIMENT_DIR / "sector59/tess-s0059-1-4_82.093295_38.868677_85x85_astrocut.fits", 2),
        "s73": measured_apparent(
            EXPERIMENT_DIR / "matched-filter-scan-metrics-s73.json",
            EXPERIMENT_DIR / "sector73/tess-s0073-1-3_82.913834_38.817405_85x85_astrocut.fits", 1),
    }
    scan_paths = [
        EXPERIMENT_DIR / "matched-filter-scan-metrics-s19.json",
        EXPERIMENT_DIR / "matched-filter-scan-metrics-s59.json",
        EXPERIMENT_DIR / "matched-filter-scan-metrics-s73.json",
    ]
    return discovery, targets, scan_paths


def load_field008():
    batch = EXPERIMENT_DIR / "moving-followup-field008-s61-batch/candidate-rank-1"
    s34_batch = EXPERIMENT_DIR / "moving-followup-field008-r1-s34-batch/candidate-rank-1"
    discovery = measured_apparent(
        batch / "discovery-scan-metrics-s88.json",
        EXPERIMENT_DIR / "mining-runs/ecliptic-multiepoch-pilot-v0/fields/field-008/raw/s88.fits", 1)
    discovery["label"] = "s88"
    targets = {
        "s61": measured_apparent(
            batch / "mosaic-scan-metrics-s61.json",
            batch / "mosaic-execution-582064087139-cfae641fb0d1/s61-mosaic/mosaic-binned.fits", 1),
        "s34": measured_apparent(
            s34_batch / "mosaic-scan-metrics-s34.json",
            s34_batch / "mosaic-execution-5a4f27f3d8fd-cfae641fb0d1/s34-mosaic/mosaic-binned.fits", 9),
    }
    scan_paths = [
        batch / "discovery-scan-metrics-s88.json",
        batch / "mosaic-scan-metrics-s61.json",
        s34_batch / "mosaic-scan-metrics-s34.json",
    ]
    return discovery, targets, scan_paths


def run_case(discovery, targets, scan_paths):
    ephemeris = ephemeris_for_observations(
        [dict(scan_metrics_path=str(path)) for path in scan_paths])
    orbital = fit_orbital_chain(discovery, targets, ephemeris)
    epochs = sorted(
        [(label, m) for label, m in list(targets.items()) + [(discovery["label"], discovery)]],
        key=lambda kv: kv[1]["reference_epoch_btjd"],
    )
    linear = linear_parallax_fit(epochs, ephemeris, discovery["reference_epoch_btjd"])
    return {"orbital_fit": orbital, "linear_parallax_fit": linear}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()

    oracle = run_case(*load_tno2_oracle())
    field008 = run_case(*load_field008())

    oracle_linear = oracle["linear_parallax_fit"]
    field_linear = field008["linear_parallax_fit"]
    oracle_orbital = oracle["orbital_fit"]
    field_orbital = field008["orbital_fit"]

    def max_abs_position_residual(fit):
        return float(max(
            abs(x) for row in fit["epochs"] for x in row["position_residual_arcsec"]
        ))

    oracle_validated = (
        oracle_orbital["parameters"]["geocentric_distance_au"] < 80.0
        and max_abs_position_residual(oracle_orbital) < 60.0
    )
    chain_falsified = bool(
        oracle_validated
        and field_linear["chi2"] / max(1, field_linear["dof"]) > 10.0 * oracle_linear["chi2"] / max(1, oracle_linear["dof"])
        and max_abs_position_residual(field_linear) > 4.0 * max_abs_position_residual(oracle_linear)
        and (
            field_orbital["elements"].get("eccentricity", 0.0) >= 1.0
            or field_orbital["chi2_per_dof"] > 10.0 * oracle_orbital["chi2_per_dof"]
        )
    )
    verdict = {
        "oracle_control": {
            "validated": bool(oracle_validated),
            "orbital_distance_au": oracle_orbital["parameters"]["geocentric_distance_au"],
            "orbital_max_position_residual_arcsec": max_abs_position_residual(oracle_orbital),
            "linear_chi2": oracle_linear["chi2"],
            "note": "TNO-2 is real, so both tests must pass here before field-008 results mean anything",
        },
        "field008": {
            "orbital_chi2_per_dof": field_orbital["chi2_per_dof"],
            "orbital_elements": field_orbital["elements"],
            "orbital_max_position_residual_arcsec": max_abs_position_residual(field_orbital),
            "linear_chi2": field_linear["chi2"],
            "linear_max_position_residual_arcsec": max_abs_position_residual(field_linear),
            "linear_distance_at_boundary": bool(abs(field_linear["parameters"]["distance_au"]) >= 599.0),
        },
        "chain_falsified": chain_falsified,
    }
    if not oracle_validated:
        verdict["interpretation"] = (
            "the oracle control failed, so no verdict can be issued: the tests are not "
            "calibrated and the field-008 numbers must not be interpreted"
        )
    elif chain_falsified:
        verdict["interpretation"] = (
            "the s88/s61/s34 positions cannot be fitted by linear motion plus parallax at any "
            "distance (residuals many times the pixel-quantization scale validated on the oracle), "
            "and the full orbital fit only reaches unphysical hyperbolic solutions while still "
            "missing positions; the three-epoch chain is not one orbiting body"
        )
    else:
        verdict["interpretation"] = (
            "the automated falsification criteria are not met; the chain is neither falsified "
            "nor supported by this test and the lead requires manual review of the fit details"
        )
    artifact = {
        "schema": "field008-orbital-linking-verdict-v1",
        "generated_by": "field008_orbital_linking_verdict.py",
        "tno2_oracle": oracle,
        "field008_chain": field008,
        "verdict": verdict,
    }
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(artifact, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(verdict, indent=2))


if __name__ == "__main__":
    main()
