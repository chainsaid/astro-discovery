"""Noiseless pairwise chain-geometry acceptance measurement, binned by distance.

For each sampled scan-grid track: propagate the exact linear+parallax truth to
every epoch, measure pairwise sky displacement versus the fixed cutout width,
and report acceptance fractions in distance bins. Acceptance criterion per
epoch pair: displacement <= 2 x half-width of the cutout (generous; the object
must nominally remain inside the same small cutout in both epochs for the
production chain stage to link it).
"""
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

import blind_search  # noqa: E402
from cross_epoch_injection_recovery import (  # noqa: E402
    load_field_states, propagate_truth_to_epochs, random_injection_trials,
    tangent_truth_from_first_pixel,
)
from astro_discovery.mining.config import load_config  # noqa: E402

DISTANCE_BINS = [(25, 40), (40, 60), (60, 90), (90, 130), (130, 200)]


def main():
    config, field = sys.argv[1], sys.argv[2]
    samples = int(sys.argv[3]) if len(sys.argv) > 3 else 2000
    cfg = load_config(Path(config))
    matches = [f for f in cfg.fields if f.label == field]
    if len(matches) != 1:
        raise SystemExit(f'config must contain exactly one field named {field}')
    states, tangent_reference = load_field_states(cfg, matches[0], use_gpu=False)
    first = states[0]
    shape = first["raw_flux"].shape[1:]
    pixel_scale = blind_search.pixel_scale_deg(first["wcs"], shape)
    positions, velocities = random_injection_trials(
        first["context"], first["null_inverse_variance"], shape, samples, 11, 1.0,
        min_coverage=0.9,
    )
    half_cutout_deg = shape[1] * pixel_scale / 2.0
    width = 2.0 * half_cutout_deg
    pair_acc = {}
    any_acc = {}
    labels = [s["label"] for s in states]
    for (x, y), (vx, vy) in zip(positions, velocities):
        truth = tangent_truth_from_first_pixel(first, x, y, vx, vy, tangent_reference["ra_deg"], tangent_reference["dec_deg"], pixel_scale)
        rows = propagate_truth_to_epochs(truth, states, tangent_reference["ra_deg"], tangent_reference["dec_deg"])
        dist = float(truth["distance_au"])
        binned = next((f"{lo}-{hi}AU" for lo, hi in DISTANCE_BINS if lo <= dist < hi), None)
        if binned is None:
            continue
        pos = {r["label"]: (float(r["xi_deg"]), float(r["eta_deg"])) for r in rows}
        acc_any = any_acc.setdefault(binned, {"n": 0, "accept": 0})
        acc_any["n"] += 1
        accepted_pairs = 0
        for i in range(len(labels)):
            for j in range(i + 1, len(labels)):
                key = f"{labels[i]}_{labels[j]}"
                pb = pair_acc.setdefault(key, {})
                entry = pb.setdefault(binned, {"n": 0, "accept": 0})
                entry["n"] += 1
                d = float(np.hypot(pos[labels[i]][0] - pos[labels[j]][0], pos[labels[i]][1] - pos[labels[j]][1]))
                if d <= width:
                    entry["accept"] += 1
                    accepted_pairs += 1
        if accepted_pairs:
            acc_any["accept"] += 1
    out = {
        "field": field, "samples": int(samples), "half_cutout_deg": float(half_cutout_deg),
        "acceptance_criterion": "pairwise displacement <= 2x half-width (generous)",
        "pair_acceptance": {k: {b: {"n": e["n"], "accept_fraction": e["accept"] / max(e["n"], 1)} for b, e in v.items()} for k, v in pair_acc.items()},
        "any_pair_acceptance": {b: {"n": e["n"], "accept_fraction_any_pair": e["accept"] / max(e["n"], 1)} for b, e in any_acc.items()},
    }
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
