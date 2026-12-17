"""Strict end-to-end oracle: TESS-only MCMC posterior + posterior-cloud ZTF scan.

Stage 1: fit a planetary Cartesian posterior to ONLY the three blind TESS chain
observations (s19/s59/s73), initialized at the TESS-only Lambert best fit.
Stage 2: scan the z2023zr cube along posterior orbit samples; recovery = some
sample exceeds the scan-control maximum, matching the production scan standard.
"""
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from orbit_fit import SkyObservation, json_ready
from orbit_state_posterior import run_state_posterior
from ztf_cross_filter_check import masked_local_inverse_variance
from ztf_posterior_scan import load_exposures, scan_posterior
from orbit_ephemeris import cartesian_posterior_states

BASE = Path(__file__).parent
POSTERIOR_OUT = BASE / "orbit-state-posterior-tess-only-oracle.json"
SCAN_OUT = BASE / "artifacts" / "ztf-oracle-tess-only-posterior-scan.json"


def main():
    started = time.time()
    joint = json.loads((BASE / "orbit-state-posterior-joint-imagelevel.json").read_text())
    tess_rows = [row for row in joint["input_observations"] if row["label"] in ("s19", "s59", "s73")]
    observations = [SkyObservation(**row) for row in tess_rows]
    lambert = json.loads((BASE / "artifacts" / "ztf-oracle-tess-only-recovery.json").read_text())

    # the Lambert best-fit state vector is stored in the recovery artifact chain elements only;
    # refit quickly is avoided: reuse scan_lambert_chain through the stashed artifact is not possible,
    # so read the state from the lambert artifact track metadata if present, else refit
    from orbit_fit import scan_lambert_chain
    chain = scan_lambert_chain(observations)
    best = chain["best"]
    initial_state = best["initial_state_ecliptic"]
    center_state = np.concatenate([initial_state["r_au"], initial_state["v_au_day"]]).astype(float)
    print("lambert initial state ready; starting TESS-only MCMC", flush=True)

    posterior = run_state_posterior(
        observations,
        initial_state,
        center_state,
        position_sigma_arcsec=10.5,
        walkers=16,
        steps=800,
        burn=150,
        seed=23,
        workers=8,
        position_half_width_au=0.3,
        velocity_half_width_au_day=1e-4,
        initial_position_scale_au=2e-3,
        initial_velocity_scale_au_day=2e-7,
    )
    posterior["model"] = (
        "planetary-perturbed Cartesian-state posterior; retarded light time; "
        "TESS spacecraft observer states; TESS-ONLY astrometric position/mean-motion likelihood "
        "(oracle strictness: no PS1/INT/MPEC inputs)"
    )
    result = {
        "schema": "tno2-tess-only-planetary-posterior-oracle-v1",
        "mode": "TESS-only planetary Cartesian posterior for the strict cross-archive oracle",
        "planetary_state_least_squares": {"initial_state_ecliptic": initial_state, "state_vector": {"r_au": initial_state["r_au"], "v_au_day": initial_state["v_au_day"]}, "light_time": True, "source": "scan_lambert_chain best"},
        "planetary_state_posterior": posterior,
        "input_observations": [observation.__dict__ for observation in observations],
    }
    POSTERIOR_OUT.write_text(json.dumps(json_ready(result), separators=(",", ":"), allow_nan=False) + "\n")
    print("posterior written; acceptance:", posterior.get("acceptance_fraction_mean"), flush=True)

    # stage 2: scan z2023zr along posterior samples
    cube_raw, rows = load_exposures(
        BASE / "ztf-extended-validation" / "ztf-extended-stacks.npz",
        BASE / "ztf-extended-validation" / "ztf-extended-validation-metrics.json",
        groups=["2023"],
    )
    cube, inverse_variance, mask = masked_local_inverse_variance(cube_raw, rows)
    states, light_time, planetary = posterior_states_from(result, 60)
    scan_results, scan_runtime = scan_posterior(cube, inverse_variance, rows, states, light_time=light_time, workers=8, planetary=planetary)
    finite_controls = [r["control_max_z"] for r in scan_results if r.get("control_max_z") is not None]
    scan = {"best": scan_results[0], "scan_control_max_z": max(finite_controls) if finite_controls else None, "runtime_seconds": scan_runtime}
    best_scan = scan["best"]
    artifact = {
        "schema": "ztf-oracle-tess-only-posterior-scan-v1",
        "posterior_runtime_seconds": posterior.get("runtime_seconds"),
        "scan": {k: v for k, v in scan.items() if k not in ("state_results",)},
        "verdict": "recovered" if (best_scan and best_scan.get("target", {}).get("z") is not None
                   and best_scan["target"]["z"] > (scan.get("scan_control_max_z") or 0)) else "not_recovered",
        "total_runtime_seconds": time.time() - started,
    }
    SCAN_OUT.write_text(json.dumps(json_ready(artifact), indent=2, allow_nan=True))
    print("scan verdict:", artifact["verdict"], "best z:", best_scan.get("target", {}).get("z") if best_scan else None,
          "control max:", scan.get("scan_control_max_z"), flush=True)


def posterior_states_from(data, sample_count):
    states = cartesian_posterior_states(data, sample_count)
    if states is not None:
        out = [("least_squares", None, states[0])]
        for index, state in enumerate(states[1:]):
            out.append((f"posterior_{index}", None, state))
        return out, True, True
    raise ValueError("posterior has no cartesian state samples")


if __name__ == "__main__":
    main()
