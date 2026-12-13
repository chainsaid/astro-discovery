"""Check cross-tile coverage on a split of one real Sector 19 TESScut.

This deliberately small CPU smoke check is not the multi-epoch physical
injection harness. A bright synthetic source is scanned over a small fixed
velocity bank before evaluating the known truth or the unchanged background.
"""
import argparse
import json
from pathlib import Path

import numpy as np

from cross_tile_followup import DetectorTile, assemble_union, prepare_union_likelihood, read_tile_lineage
from gaia_starfield import load_tess_cutout, sha256_file
from matched_filter_scan import exact_path_frame_measurements, scan_exact_matched_velocities


def run(path):
    flux, times, wcs, _ = load_tess_cutout(path)
    if len(times) < 90 or flux.shape[1:] != (85, 85):
        raise ValueError("expected an 85×85 cutout with at least 90 usable bins")
    selected = np.zeros(len(times), dtype=bool)
    selected[25:90] = True
    times = times[selected]
    detector, origin, groups = read_tile_lineage(path, 3.0, selected, times)
    if detector != (19, 1, 4):
        raise ValueError("this diagnostic is defined for Sector 19 Camera 1 CCD 4")
    tau = times - np.median(times)
    scene = flux[selected, 16:64, :].astype(float)
    x, y = np.meshgrid(np.arange(scene.shape[2]), np.arange(scene.shape[1]))
    cx, cy, vx = 42, 24, -5.0
    noise = np.nanmedian(np.abs(np.diff(scene, axis=0))) / (np.sqrt(2.0) * 0.6745)
    signal = 6 * noise * np.exp(-((x - cx - vx * tau[:, None, None])**2 + (y - cy)**2) / 1.28)
    velocities = np.array([-6.0, -5.0, -4.0])
    offsets = np.zeros((len(tau), len(velocities)))

    def tile(image, start, stop, key):
        wc = wcs.deepcopy()
        wc.wcs.crpix -= [start, 16]
        return DetectorTile(key, detector, (origin[0] + start, origin[1] + 16),
                            wc, groups, times, image[:, :, start:stop])

    results = {}
    for label, image in (("null", scene), ("injected", scene + signal)):
        left, right = tile(image, 0, 48, "left"), tile(image, 37, 85, "right")
        results[label] = {}
        for mode, tiles, offset in (
            ("left", [left], 0), ("right", [right], 37),
            ("cross_tile", [left, right], 0), ("intact", [tile(image, 0, 85, "full")], 0),
        ):
            built = assemble_union(tiles)
            num, ivar, weights, _ = prepare_union_likelihood(built.residuals, built.times, 0.8)
            rows = scan_exact_matched_velocities(
                num, ivar, weights, tau, velocities, velocities * 0, offsets, offsets, 1,
            )
            _, target_ivar, _ = exact_path_frame_measurements(
                num, ivar, tau, cx - offset + 1, cy + 1, vx, 0, offsets[:, 0], offsets[:, 0],
            )
            best = None
            if np.isfinite(rows[:, 0]).any():
                index = int(np.nanargmax(rows[:, 0]))
                best = {"raw_snr": float(rows[index, 0]),
                        "xy": [int(rows[index, 1]) + offset - 1, int(rows[index, 2]) - 1],
                        "vx": float(velocities[index])}
            results[label][mode] = {
                "true_track_coverage": float(weights[target_ivar > 0].sum() / weights.sum()),
                "top_candidate": best,
            }
    return {"input_sha256": sha256_file(path), "unique_bins": len(times),
            "injection_truth": {"xy": [cx, cy], "vx": vx}, "results": results,
            "note": "one archival background and one bright artificial track; not false-alarm calibration"}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("fits", type=Path)
    parser.add_argument("--out", type=Path, help="write machine-readable JSON to this file")
    options = parser.parse_args()
    payload = json.dumps(run(options.fits), indent=2, allow_nan=False) + "\n"
    if options.out is None:
        print(payload, end="")
    else:
        options.out.write_text(payload, encoding="utf-8")
