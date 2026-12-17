"""Measure posterior cloud growth vs extrapolation baseline — the pilot-defining geometry.

Fits TESS-only posteriors to truncated epoch sets (s19+s59 only, and s19 alone is
unfittable so also s19+s73) and evaluates cloud spread at the z2023 confirmation epoch.
TNO-2's full chain had s73 nearly contemporaneous with z2023; real pilot candidates
will often confirm at epochs years beyond their last chain epoch. This measures the cost.
"""
import json, sys, time
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from orbit_fit import (
    PALOMAR_COORDINATES, SkyObservation, dense_two_body_span, direction_light_time,
    json_ready, ra_dec, scan_lambert_chain, topocentric_observer_state_ecliptic,
)
from orbit_state_posterior import run_state_posterior

BASE = Path(__file__).parent
OUT = BASE / "artifacts" / "ztf-oracle-extrapolation-cloud.json"


def cloud_positions_at(states, jd):
    positions = []
    for s in states:
        jd0 = float(s["jd"]); r0 = np.array(s["r_au"]); v0 = np.array(s["v_au_day"])
        dense = dense_two_body_span(r0, v0, jd - jd0 - 1, jd - jd0 + 1, planetary=True, reference_jd=jd0)
        pos, vel = topocentric_observer_state_ecliptic(jd, *PALOMAR_COORDINATES)
        obs = SkyObservation("ztf-palomar", jd, 0, 0, 0, 0,
            observer_position_ecliptic_au=tuple(float(x) for x in pos),
            observer_velocity_ecliptic_au_day=tuple(float(x) for x in vel))
        direction, _ = direction_light_time(dense, jd0, jd, observation=obs)
        positions.append(ra_dec(direction))
    return positions


def cloud_geometry(positions, ra_true, dec_true, cosd):
    east = np.array([(ra - ra_true) * cosd * 3600 for ra, dec in positions])
    north = np.array([(dec - dec_true) * 3600 for ra, dec in positions])
    centroid_e = float(np.median(east)); centroid_n = float(np.median(north))
    about_centroid = np.hypot(east - centroid_e, north - centroid_n)
    return {
        "cloud_width_arcsec": {
            "median": float(np.median(about_centroid)),
            "q90": float(np.quantile(about_centroid, 0.9)),
            "max": float(about_centroid.max()),
        },
        "centroid_offset_from_truth_arcsec": float(np.hypot(centroid_e, centroid_n)),
    }


def fit_and_measure(labels, tag, truth):
    joint = json.loads((BASE / "orbit-state-posterior-joint-imagelevel.json").read_text())
    rows = [r for r in joint["input_observations"] if r["label"] in labels]
    observations = [SkyObservation(**row) for row in rows]
    chain = scan_lambert_chain(observations)
    initial_state = chain["best"]["initial_state_ecliptic"]
    center_state = np.concatenate([initial_state["r_au"], initial_state["v_au_day"]]).astype(float)
    posterior = run_state_posterior(
        observations, initial_state, center_state,
        position_sigma_arcsec=10.5, walkers=16, steps=800, burn=150, seed=23, workers=8,
        position_half_width_au=0.3, velocity_half_width_au_day=1e-4,
        initial_position_scale_au=2e-3, initial_velocity_scale_au_day=2e-7,
    )
    samples = posterior["thinned_state_samples"][::max(1, len(posterior["thinned_state_samples"]) // 60)]
    ref_jd = float(posterior["best_state_vector"]["jd"])
    states = [{"jd": ref_jd, "r_au": s[:3], "v_au_day": s[3:]} for s in samples]
    positions = cloud_positions_at(states, truth["jd"])
    geometry = cloud_geometry(positions, truth["ra"], truth["dec"], truth["cosd"])
    result = {
        "labels": labels,
        "baseline_days": truth["jd"] - max(r["jd"] for r in rows),
        **geometry,
        "acceptance": posterior.get("acceptance_fraction_mean"),
    }
    print(tag, geometry, flush=True)
    return result


def main():
    started = time.time()
    # truth at z2023 mid-season
    official = json.loads((BASE / "ztf-2023-official-track-zr-metrics.json").read_text())["official_track"]
    jds = np.array([p["jd"] for p in official])
    jd_mid = float(np.mean(jds))
    ra_true = float(np.interp(jd_mid, jds, [p["ra_deg"] for p in official]))
    dec_true = float(np.interp(jd_mid, jds, [p["dec_deg"] for p in official]))
    truth = {"jd": jd_mid, "ra": ra_true, "dec": dec_true, "cosd": float(np.cos(np.radians(dec_true)))}

    results = {}
    # contemporaneous baseline: full 3 epochs (s73 ~ z2023) — reference
    results["s19_s59_s73"] = fit_and_measure(["s19", "s59", "s73"], "3epoch-contemporaneous", truth)
    # extrapolation: s19+s59 only, z2023 is ~1.3yr beyond s59 — the realistic pilot case
    results["s19_s59"] = fit_and_measure(["s19", "s59"], "2epoch-extrapolated", truth)
    artifact = {
        "schema": "ztf-oracle-extrapolation-cloud-v2",
        "truth_epoch_jd": jd_mid,
        "results": results,
        "runtime_seconds": time.time() - started,
    }
    OUT.write_text(json.dumps(json_ready(artifact), indent=2, allow_nan=True))
    print("written", OUT, flush=True)


if __name__ == "__main__":
    main()
