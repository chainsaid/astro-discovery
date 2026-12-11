"""Render the fixed-state multi-season ZTF moving-frame stacks used as a visual diagnostic."""
import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.ndimage import gaussian_filter

from ztf_orbit_refine import prepare_cube
from ztf_posterior_scan import (
    local_noise_maps,
    moving_frame_stack,
    orbit_pixel_track,
    posterior_states,
    sky_aligned_static_mask,
    strong_residual_mask,
)
from ztf_validate import robust_mad


def normalized_z_image(stack):
    weight = gaussian_filter(np.isfinite(stack).astype(float), 0.8)
    smoothed = gaussian_filter(np.nan_to_num(stack, nan=0.0), 0.8)
    with np.errstate(invalid="ignore", divide="ignore"):
        normalized = smoothed / weight
    normalized[weight < 0.5] = np.nan
    yy, xx = np.indices(normalized.shape)
    center_y = (normalized.shape[0] - 1) / 2.0
    center_x = (normalized.shape[1] - 1) / 2.0
    radius2 = (xx - center_x) ** 2 + (yy - center_y) ** 2
    background = normalized[(radius2 <= 60.0**2) & (radius2 > 36.0) & np.isfinite(normalized)]
    median = float(np.nanmedian(background))
    sigma = robust_mad(background)
    return (normalized - median) / sigma


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--stacks", type=Path, default=Path("ztf-extended-validation/ztf-extended-stacks.npz"))
    parser.add_argument("--validation-metrics", type=Path, default=Path("ztf-extended-validation/ztf-extended-validation-metrics.json"))
    parser.add_argument("--posterior", type=Path, default=Path("orbit-state-posterior-joint-imagelevel.json"))
    parser.add_argument("--state", default="least_squares")
    parser.add_argument("--groups", nargs="*", default=["2020", "2021", "2022", "2023", "2024"])
    parser.add_argument("--half-width", type=int, default=18)
    parser.add_argument("--out", type=Path, default=Path("ztf-extended-least-squares-panel.png"))
    parser.add_argument("--title", default=None)
    args = parser.parse_args()

    data = np.load(args.stacks)
    metrics = json.loads(args.validation_metrics.read_text(encoding="utf-8"))
    states, light_time, planetary = posterior_states(args.posterior, 40)
    state = next((item for item in states if item[0] == args.state), None)
    if state is None:
        raise ValueError(f"posterior state {args.state} is not present")

    groups = [str(group) for group in args.groups]
    figure, axes = plt.subplots(2, len(groups), figsize=(2.6 * len(groups), 5.6))
    if len(groups) == 1:
        axes = np.array([[axes[0]], [axes[1]]])
    for column, group in enumerate(groups):
        raw = data[f"group_{group}_cube"]
        rows = []
        for index, meta in enumerate(metrics["groups"][group]["used"]):
            row = dict(meta)
            row.update({"group": group, "index": index, "jd": float(meta["obsjd"])})
            rows.append(row)
        clipped, inverse_variance, noise = prepare_cube(raw)
        noise_for_mask = local_noise_maps(raw, noise, size=11)
        mask = (
            strong_residual_mask(raw, noise_for_mask, sigma=4.0)
            | sky_aligned_static_mask(raw, noise_for_mask, rows, repeated_sigma=3.0, min_count=2)
        )
        clipped[mask] = np.nan
        local_inverse_variance = np.where(
            np.isfinite(noise_for_mask), 1.0 / np.maximum(noise_for_mask, 1e-12) ** 2, 0.0
        )
        dx, dy, _ = orbit_pixel_track(state[2], rows, light_time=light_time, planetary=planetary, topocentric=True)
        stack = moving_frame_stack(clipped, local_inverse_variance, dx, dy, subpixel=True)
        z_image = normalized_z_image(stack)

        center_y = (stack.shape[0] - 1) / 2.0
        center_x = (stack.shape[1] - 1) / 2.0
        half = int(args.half_width)
        y0 = int(center_y - half)
        y1 = int(center_y + half + 1)
        x0 = int(center_x - half)
        x1 = int(center_x + half + 1)
        axes[0, column].imshow(z_image[y0:y1, x0:x1], origin="lower", vmin=-2, vmax=10, cmap="viridis")
        axes[0, column].set_title(f"{group} target z")
        flux_crop = stack[y0:y1, x0:x1]
        finite = flux_crop[np.isfinite(flux_crop)]
        axes[1, column].imshow(
            np.nan_to_num(flux_crop, nan=0.0), origin="lower", cmap="gray",
            vmin=np.nanpercentile(finite, 5), vmax=np.nanpercentile(finite, 99.8),
        )
        axes[1, column].set_title(f"{group} flux")
        for row in range(2):
            axes[row, column].set_xticks([])
            axes[row, column].set_yticks([])
    title = args.title or f"ZTF {args.state} moving-frame stacks (central {2 * args.half_width + 1} px)"
    figure.suptitle(title, fontsize=10 if len(groups) == 1 else 12)
    figure.tight_layout()
    figure.savefig(args.out, dpi=160)
    print(json.dumps({"out": str(args.out), "state": args.state, "groups": groups}, separators=(",", ":")), flush=True)


if __name__ == "__main__":
    main()
