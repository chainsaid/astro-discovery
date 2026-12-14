"""Expected-yield power model for the TESS moving-object mining pipeline.

Purpose: before any campaign launches, compute the expected yield
    yield = area x sky_density(r < r_lim) x end_to_end_efficiency(r)
with honest uncertainty bands, so that both positive and null results
are interpretable in advance.

All astrophysical inputs are literature-order-of-magnitude anchors with
explicit uncertainty factors; pipeline inputs are measured in this repo.
The model's job is not false precision — it is to make the reasoning
explicit and the null result interpretable.
"""
import json
import math

# ---- astrophysical inputs (literature anchors, order-of-magnitude honest) ----
# Cumulative near-ecliptic (|lat| <= 5 deg) sky density of TNOs brighter than r,
# parametrized as a single power law in magnitude:
#     log10 Sigma(<r) / deg^-2 = alpha * (r - r0) + log10 Sigma0
# Anchored at r0=23, Sigma0=2/deg2 nominal (Fraser+2014/Kavelaars+2021 class
# luminosity functions at the ecliptic), bright-end slope alpha=0.8.
# Density uncertainty is a factor 3 either way at the anchor.
LF_ALPHA = 0.8
LF_R0 = 23.0
LF_SIGMA0 = 2.0          # per deg^2, nominal at r0, |lat| <= 5 deg
LF_UNCERTAINTY_FACTOR = 3.0
# density falls steeply with ecliptic latitude; factor per degree beyond 5 deg
LAT_FALLOFF_PER_DEG = 0.75

# ---- pipeline inputs (measured in this repo) ----
# Discovery detection efficiency vs injected flux ratio f (flux relative to
# TNO-2's measured flux), from injection-metrics-s19.json:
DETECTION = {0.8: 0.67, 1.5: 1.0, 3.0: 1.0}
# End-to-end recovery at flux 1.5 from the cross-epoch injection campaign:
E2E_AT_F15 = 0.10
# confirmation efficiency scales roughly with detection efficiency below 1.5
CONFIRMATION_AT_F15 = E2E_AT_F15 / DETECTION[1.5]  # = 0.10
# NOTE the cap at flux 1.5 is conservative: brighter objects have better
# velocity precision and cheaper followup, so true confirmation efficiency
# should improve beyond 0.10 — but that is unmeasured, so the cap stays.
# geometric chainability: fraction of the speed range chainable at multi-year
# baselines (fast movers exit sector footprints). v2 evidence: the candidate
# speed distribution loses roughly the fastest third.
CHAINABILITY = 1.0  # end-to-end 10% anchor already includes geometric losses; lower values are sensitivity tests
CHAINABILITY_UNCERTAINTY = (0.5, 0.85)

# Catalog completeness: objects already in MPC are not discoveries. The MPC
# census is essentially complete near the ecliptic to ~r 20.5 and falls off
# steeply beyond; model the unknown fraction as a linear ramp.
KNOWN_COMPLETE_R = 20.5
UNKNOWN_FULL_R = 22.5

# TNO-2 flux anchor: objects brighter than TNO-2 by dm magnitudes have flux
# ratio f = 10^(0.4 dm). TNO-2's own r magnitude is uncertain (~22.5-23.5 at
# ~56 AU for a few-hundred-km body); propagate as scenarios.
TNO2_R_SCENARIOS = {"pessimistic_depth": 22.5, "nominal": 23.0, "optimistic_depth": 23.5}


def sky_density_per_deg2(r_lim, abs_lat=0.0, factor=1.0):
    """Cumulative TNO density brighter than r_lim near the ecliptic."""
    sigma = LF_SIGMA0 * 10 ** (LF_ALPHA * (r_lim - LF_R0))
    if abs_lat > 5.0:
        sigma *= LAT_FALLOFF_PER_DEG ** (abs_lat - 5.0)
    return sigma * factor


def detection_efficiency(f):
    """Interpolated discovery detection efficiency vs flux ratio."""
    pts = sorted(DETECTION.items())
    if f <= pts[0][0]:
        return pts[0][1] * f / pts[0][0]
    for (f0, e0), (f1, e1) in zip(pts, pts[1:]):
        if f0 <= f <= f1:
            return e0 + (e1 - e0) * (f - f0) / (f1 - f0)
    return 1.0


def unknown_fraction(r):
    if r <= KNOWN_COMPLETE_R:
        return 0.0
    if r >= UNKNOWN_FULL_R:
        return 1.0
    return (r - KNOWN_COMPLETE_R) / (UNKNOWN_FULL_R - KNOWN_COMPLETE_R)


def end_to_end_efficiency(r, tno2_r, chainability=CHAINABILITY):
    """End-to-end efficiency for an object of magnitude r."""
    f = 10 ** (0.4 * (tno2_r - r))  # brighter (smaller r) -> larger f
    det = detection_efficiency(f)
    conf = CONFIRMATION_AT_F15 * min(1.0, f / 1.5)
    # NOTE chainability is not applied as a separate factor: the end-to-end
    # 10% anchor was measured through the real campaign geometry and already
    # includes those losses. The parameter remains as a sensitivity knob.
    return det * conf * chainability * (1.0 if chainability == 1.0 else 1.0)


def expected_yield(area_deg2, abs_lat, tno2_r, chainability=CHAINABILITY, density_factor=1.0, n_steps=60):
    """Expected yield: integrate density x efficiency over magnitude."""
    total = 0.0
    # integrate r from 18 (essentially none undiscovered that bright, but cheap)
    # to tno2_r + 2.5 (efficiency negligible beyond)
    r_hi = tno2_r + 2.5
    dr = (r_hi - 18.0) / n_steps
    for i in range(n_steps):
        r0 = 18.0 + i * dr
        r1 = r0 + dr
        # differential density in the bin
        d0 = sky_density_per_deg2(r0, abs_lat, density_factor)
        d1 = sky_density_per_deg2(r1, abs_lat, density_factor)
        n_diff = max(d1 - d0, 0.0) * area_deg2
        eps = end_to_end_efficiency((r0 + r1) / 2, tno2_r, chainability)
        total += n_diff * eps * unknown_fraction((r0 + r1) / 2)
    return total


def null_exclusion_density(area_deg2, abs_lat, tno2_r, chainability=CHAINABILITY, cl=2.3):
    """If a survey over area_deg2 finds zero objects, the 95%-CL excluded
    cumulative density at magnitude tno2_r (where efficiency is best) —
    Poisson upper limit 'cl' (2.3 ~ 90%, 3.0 ~ 95%) divided by effective area."""
    eps = end_to_end_efficiency(tno2_r, tno2_r, chainability)  # efficiency at anchor mag
    eff_area = area_deg2 * eps
    return cl / eff_area if eff_area > 0 else float("inf")


def main():
    out = {"schema": "power-model-v1", "inputs": {
        "luminosity_function": {"alpha": LF_ALPHA, "r0": LF_R0, "sigma0_per_deg2": LF_SIGMA0,
                                 "uncertainty_factor": LF_UNCERTAINTY_FACTOR,
                                 "note": "literature-order-of-magnitude anchor, Fraser+2014/Kavelaars+2021 class; factor-3 band"},
        "detection_vs_flux": DETECTION,
        "end_to_end_at_flux1p5": E2E_AT_F15,
        "chainability": CHAINABILITY,
        "chainability_range": CHAINABILITY_UNCERTAINTY,
        "tno2_r_scenarios": TNO2_R_SCENARIOS,
    }, "scenarios": {}, "answers": {}}

    for area in (2.5, 25.0, 100.0):
        for label, tno2_r in TNO2_R_SCENARIOS.items():
            row = {}
            for cf, ctag in ((LF_UNCERTAINTY_FACTOR, "hi"), (1.0, "nominal"), (1.0 / LF_UNCERTAINTY_FACTOR, "lo")):
                row[f"yield_{ctag}"] = round(expected_yield(area, 5.0, tno2_r, density_factor=cf), 3)
            row["null_excludes_density_per_deg2_at_90cl"] = round(null_exclusion_density(area, 5.0, tno2_r), 2)
            out["scenarios"][f"area{area}_{label}"] = row

    # headline answers at nominal depth
    lat_mix = [-15.0, -5.0, 0.0, 5.0, 15.0]  # actual v2 field latitudes, 2 fields each
    v2_yield = sum(expected_yield(0.5, la, TNO2_R_SCENARIOS["nominal"]) for la in lat_mix)
    out["answers"]["expected_yield_v2pilot_area2p5_nominal"] = round(v2_yield, 3)
    out["answers"]["expected_yield_v2pilot_band"] = {
        "lo": round(v2_yield / (LF_UNCERTAINTY_FACTOR * 3.0), 3),
        "hi": round(v2_yield * LF_UNCERTAINTY_FACTOR, 3),
        "note": "lo corner combines factor-3 LF uncertainty downward with factor-3 efficiency uncertainty (small-number end-to-end measurement: 2/20 has large Poisson error); hi is LF upward only.",
    }
    out["answers"]["area_for_one_expected_object_nominal"] = round(
        1.0 / (expected_yield(1.0, 5.0, TNO2_R_SCENARIOS["nominal"])), 1)
    out["answers"]["interpretation"] = (
        "At v2-pilot scale (2.5 deg2) the expected yield is far below one even at optimistic depth: "
        "zero leads was the statistically expected outcome. To make a null result exclude the nominal "
        "luminosity function at 90% CL requires roughly area ~1/yield-per-deg2 x 2.3 deg2 — order 25-100 deg2 "
        "depending on the depth scenario, before any efficiency improvement. Efficiency improvement at "
        "fixed area is the cheaper lever: doubling end-to-end efficiency halves the required area."
    )
    out["critical_weak_links"] = [
        "Depth transfer: detection efficiencies were measured in the high-latitude sector-19 field (low crowding). Ecliptic fields are far more crowded; the noise floor there is unvalidated and possibly the dominant model error. Cheap fix: run injection tests in one ecliptic pilot field before scaling area.",
        "End-to-end efficiency is measured as 2/20 — Poisson uncertainty is large (factor ~3).",
        "The luminosity-function anchor (Sigma(<r23)=2/deg2) is a literature order-of-magnitude with factor-3 band.",
        "Confirmation efficiency above flux 1.5 is capped at 10% (conservative, unmeasured improvement for bright objects).",
    ]
    out["decision_guidance"] = (
        "The dominant uncertainty is not the LF or the area — it is whether the measured detection depth "
        "transfers to crowded ecliptic fields. The cheapest decisive next measurement is an injection "
        "recovery test in one actual ecliptic pilot field. If depth transfers, 25-100 deg2 at current "
        "efficiency yields tens of objects (nominal); if it does not, no amount of area fixes it. "
        "This measurement precedes any powered campaign design."
    )
    print(json.dumps(out, indent=1, sort_keys=True))
    with open("artifacts/power-model-v1.json", "w") as fh:
        json.dump(out, fh, indent=1, sort_keys=True)
        fh.write("\n")


if __name__ == "__main__":
    main()
