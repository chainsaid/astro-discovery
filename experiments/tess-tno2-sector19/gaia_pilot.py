"""Sector 19 guided recovery with Gaia forward-model star subtraction."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from astropy.time import Time
from scipy.ndimage import gaussian_filter
from tglc.processing import background_outliers

import pilot
from gaia_starfield import (
    EPSF_SOLVERS,
    EPSF_SOLVER_RANK_REVEALING,
    STAR_MODEL_CACHE_VERSION,
    TGLC_VERSION,
    make_source,
    sha256_file,
    subtract_gaia_model,
)


def limited_source(source, limit_bins):
    if limit_bins is None:
        return source
    source.flux = source.flux[:limit_bins]
    source.time = source.time[:limit_bins]
    source.quality = source.quality[:limit_bins]
    return source


def evaluate(residuals, source, wcs, out, meta, use_bins=None):
    input_bins = len(source.time)
    if use_bins is not None:
        residuals = residuals[use_bins]
        tm = source.time[use_bins]
    else:
        tm = source.time
    retained_bins = len(tm)
    track = pilot.model(Time(tm + 2457000, format="jd", scale="tdb"), wcs)
    reference_epoch = float(np.median(source.time))
    reference_track = pilot.model(Time([reference_epoch + 2457000], format="jd", scale="tdb"), wcs)
    xy = reference_track[:, 0]
    norm = track - xy[:, None]
    print("track span", track.min(1), track.max(1), "mid", xy, flush=True)

    sub, scale, wt = pilot.clean(residuals, tm)
    good = np.abs(sub) < 20 * scale
    data = gaussian_filter(np.clip(sub, -8 * scale, 8 * scale) / scale**1.25 * good, (0, .8, .8))
    yy, xx = np.indices(scale.shape)
    near = (xx - xy[0])**2 + (yy - xy[1])**2 <= 8**2
    ann = ((xx - xy[0])**2 + (yy - xy[1])**2 >= 9**2) & ((xx - xy[0])**2 + (yy - xy[1])**2 <= 20**2)

    def summary_at(a, center_xy):
        cx, cy = center_xy
        local_near = (xx - cx)**2 + (yy - cy)**2 <= 8**2
        local_ann = ((xx - cx)**2 + (yy - cy)**2 >= 9**2) & ((xx - cx)**2 + (yy - cy)**2 <= 20**2)
        finite_ann = np.isfinite(a[local_ann])
        if np.count_nonzero(finite_ann) < 50:
            return None
        base = np.nanmedian(a[local_ann])
        sigma = pilot.mad(a[local_ann])
        if not np.isfinite(sigma) or sigma == 0:
            return None
        z = (a - base) / sigma
        if not np.isfinite(z[local_near]).any():
            return None
        peak = np.unravel_index(np.nanargmax(np.where(local_near, z, np.nan)), z.shape)
        return {
            "z": float(z[peak]),
            "x": int(peak[1]),
            "y": int(peak[0]),
            "ra_dec": list(map(float, wcs.pixel_to_world_values(peak[1], peak[0]))),
        }

    def summary(a):
        return summary_at(a, xy)

    rotations = {
        "Stationary": norm * 0,
        "Forward": norm,
        "Reversed": -norm,
        "Rotated +90": np.array([-norm[1], norm[0]]),
        "Rotated -90": np.array([norm[1], -norm[0]]),
    }
    panels = {key: pilot.stack(data, wt, displacement) for key, displacement in rotations.items()}
    metrics = {k: summary(v) for k, v in panels.items()}

    def paired_difference(other):
        diff = panels["Forward"] - panels[other]
        base = np.nanmedian(diff[ann])
        sigma = pilot.mad(diff[ann])
        z = (diff - base) / sigma
        fixed_x, fixed_y = int(np.round(xy[0])), int(np.round(xy[1]))
        peak = np.unravel_index(np.nanargmax(np.where(near, z, np.nan)), z.shape)
        return {
            "fixed_xy": [fixed_x, fixed_y],
            "fixed_z": float(z[fixed_y, fixed_x]),
            "peak_z": float(z[peak]),
            "peak_x": int(peak[1]),
            "peak_y": int(peak[0]),
        }

    paired_differences = {f"Forward minus {key}": paired_difference(key)
                          for key in ("Stationary", "Reversed", "Rotated +90", "Rotated -90")}

    position_controls = []
    for cx in range(24, 61, 12):
        for cy in range(24, 61, 12):
            if (cx - xy[0])**2 + (cy - xy[1])**2 <= 15**2:
                continue
            row = summary_at(panels["Forward"], (cx, cy))
            if row is not None:
                row["center_x"], row["center_y"] = cx, cy
                position_controls.append(row)
    control_z = np.array([row["z"] for row in position_controls])
    position_control_summary = {
        "count": int(len(control_z)),
        "median_z": float(np.median(control_z)) if len(control_z) else None,
        "mad_z": float(pilot.mad(control_z)) if len(control_z) else None,
        "max_z": float(np.max(control_z)) if len(control_z) else None,
        "ge_forward_z": int(np.count_nonzero(control_z >= metrics["Forward"]["z"])) if len(control_z) and metrics["Forward"] else 0,
        "samples": position_controls,
    }
    print("guided", metrics, "paired", paired_differences, "position controls", {k: v for k, v in position_control_summary.items() if k != "samples"}, flush=True)

    # Injection response uses the already fitted static-sky model. A faint moving
    # source should not materially change the global ePSF fit; this approximation
    # is recorded explicitly and is not a full end-to-end injection campaign.
    injection = []
    for x, y in [(35, 23), (42, 27), (48, 38), (44, 52), (41, 64)]:
        injected_track = np.array([float(x), float(y)])[:, None] + norm
        psf = np.exp(-((xx[None] - injected_track[0, :, None, None])**2 +
                       (yy[None] - injected_track[1, :, None, None])**2) / (2 * .8**2))
        psf /= psf.sum(axis=(1, 2), keepdims=True)
        for total in (.8, 2., 4.8):
            synth = residuals + total * psf.astype("f4")
            res, iscale, iwt = pilot.clean(synth, tm)
            inj = gaussian_filter(
                np.clip(res, -8 * iscale, 8 * iscale) / iscale**1.25 * (np.abs(res) < 20 * iscale),
                (0, .8, .8),
            )
            stacked = pilot.stack(inj, iwt, norm)
            ring = ((xx - x)**2 + (yy - y)**2 >= 5**2) & ((xx - x)**2 + (yy - y)**2 <= 14**2)
            delta = (stacked[y, x] - panels["Forward"][y, x]) / pilot.mad(panels["Forward"][ring])
            injection.append(dict(x=x, y=y, input_total_e_per_s=total, paired_local_mad_gain=float(delta)))
    print(
        "injection gains",
        {f: [round(k["paired_local_mad_gain"], 2) for k in injection if k["input_total_e_per_s"] == f]
         for f in [.8, 2., 4.8]},
        flush=True,
    )

    search = []
    tau = tm - reference_epoch
    for vx in np.arange(-.20, .201, .05):
        for vy in np.arange(-.20, .201, .05):
            displacement = norm + np.array([vx, vy])[:, None] * tau
            result = summary(pilot.stack(data, wt, displacement))
            if result:
                search.append(dict(vx=float(vx), vy=float(vy), **result))
    search.sort(key=lambda row: row["z"], reverse=True)
    grid_z = np.array([row["z"] for row in search])
    grid_summary = {
        "median_z": float(np.median(grid_z)),
        "mad_z": float(pilot.mad(grid_z)),
        "max_z": float(np.max(grid_z)),
        "velocity_rows": search,
    }
    top = search[0]
    best_displacement = norm + np.array([top["vx"], top["vy"]])[:, None] * tau
    splits = []
    for label, ix in [("first", tm <= reference_epoch), ("second", tm > reference_epoch)]:
        stacked = pilot.stack(data[ix], wt[ix], best_displacement[:, ix])
        sigma = pilot.mad(stacked[ann])
        splits.append({
            "split": label,
            "fixed_pixel_score": float((stacked[top["y"], top["x"]] - np.nanmedian(stacked[ann])) / sigma),
        })
    print("grid", top, "splits", splits, flush=True)

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axs = plt.subplots(1, 5, figsize=(16, 3.8), layout="constrained")
    for ax, (key, image) in zip(axs, panels.items()):
        sigma = pilot.mad(image[ann])
        z = (image - np.nanmedian(image[ann])) / sigma
        ax.imshow(z, origin="lower", cmap="gray", vmin=-2, vmax=5)
        ax.add_patch(plt.Circle(xy, 8, fill=False, color="tab:orange", lw=1))
        if metrics[key]:
            ax.plot(metrics[key]["x"], metrics[key]["y"], "+", color="deepskyblue")
        ax.set(xlim=(xy[0] - 17, xy[0] + 17), ylim=(xy[1] - 17, xy[1] + 17),
               title=key, xlabel="x (pixel)")
    axs[0].set_ylabel("y (pixel)")
    fig.suptitle("TESS Sector 19 | Gaia-subtracted guided search")
    fig.savefig(out / "sector19-gaia-controls.png", dpi=160)

    result = dict(
        mode="guided with Gaia forward-model subtraction; not blind",
        input_bins=int(input_bins),
        retained_bins=int(retained_bins),
        reference_xy=xy.tolist(),
        controls=metrics,
        paired_differences=paired_differences,
        forward_position_control=position_control_summary,
        trial_count=len(search),
        grid_best=top,
        grid_summary=grid_summary,
        splits=splits,
        injection=injection,
        injection_mode="post-static-model approximation",
        **meta,
    )
    (out / "gaia-metrics.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    return result


def load_residuals(fits_path, gaia_cache, residual_cache, bin_hours=3.0, limit_bins=None,
                   no_residual_cache=False, epsf_solver=EPSF_SOLVER_RANK_REVEALING):
    if epsf_solver not in EPSF_SOLVERS:
        raise ValueError(f"unknown ePSF solver {epsf_solver!r}")
    source, wcs, meta = make_source(fits_path, gaia_cache=gaia_cache, bin_hours=bin_hours)
    source = limited_source(source, limit_bins)
    fits_hash = sha256_file(fits_path)
    gaia_hash = sha256_file(gaia_cache) if gaia_cache.exists() else None
    cache_identity = {
        "fits_sha256": fits_hash,
        "gaia_cache_sha256": gaia_hash,
        "bin_hours": bin_hours,
        "limit_bins": limit_bins,
        "time_first_last": [float(source.time[0]), float(source.time[-1])],
        "shape": list(source.flux.shape),
        "star_model_cache_version": STAR_MODEL_CACHE_VERSION,
        "tglc_version": TGLC_VERSION,
        "psf_size": 11,
        "oversampling_factor": 2,
        "fit_power": 1.4,
        "epsf_solver": str(epsf_solver),
    }
    cache_key = hashlib.sha256(json.dumps(cache_identity, sort_keys=True).encode()).hexdigest()
    residuals = coefficients = diagnostics = None
    if not no_residual_cache and residual_cache.exists():
        cached = np.load(residual_cache, allow_pickle=False)
        if cached["cache_key"].item().decode() == cache_key:
            residuals = cached["residuals"]
            coefficients = cached["coefficients"]
            diagnostics = json.loads(cached["diagnostics"].item().decode())
            print("Loaded matching Gaia residual cache.", flush=True)

    if residuals is None:
        def progress(done, total):
            if done == total or done % 10 == 0:
                print(f"Gaia ePSF fits: {done}/{total}", flush=True)

        residuals, _, coefficients, diagnostics = subtract_gaia_model(
            source, progress=progress, epsf_solver=epsf_solver,
        )
        if not no_residual_cache:
            np.savez_compressed(
                residual_cache,
                residuals=residuals,
                coefficients=coefficients,
                diagnostics=np.bytes_(json.dumps(diagnostics)),
                cache_key=np.bytes_(cache_key),
            )
    meta.update(
        fits_sha256=fits_hash,
        gaia_cache_sha256=gaia_hash,
        epsf_solver=str(epsf_solver),
        gaia_subtraction=diagnostics,
    )
    return source, wcs, meta, residuals, coefficients


def quality_bins(residuals, coefficients, background_sigma=3.0, min_finite_fraction=0.5):
    if background_sigma > 0:
        scattered = background_outliers(coefficients[:, -1], sigma=background_sigma)
    else:
        scattered = np.zeros(residuals.shape[0], dtype=bool)
    finite_fraction = np.isfinite(residuals).mean(axis=(1, 2))
    finite_bins = finite_fraction >= float(min_finite_fraction)
    coefficient_finite_bins = np.isfinite(coefficients).all(axis=1)
    use_bins = ~scattered & finite_bins & coefficient_finite_bins
    if not np.count_nonzero(use_bins):
        raise ValueError("no usable residual bins remain after quality rejection")
    rejection_meta = {
        "finite_residual_bins": int(np.count_nonzero(finite_bins)),
        "finite_fraction_min": float(np.min(finite_fraction)) if len(finite_fraction) else None,
        "finite_fraction_max": float(np.max(finite_fraction)) if len(finite_fraction) else None,
        "min_finite_fraction": float(min_finite_fraction),
        "nonfinite_rejected_bin_indices": [int(x) for x in np.flatnonzero(~finite_bins)],
        "coefficient_nonfinite_rejected_bin_indices": [int(x) for x in np.flatnonzero(~coefficient_finite_bins)],
        "scattered_light_rejection": {
            "criterion": f"abs(fitted constant background - median) >= {background_sigma} MAD-scaled deviations",
            "sigma": float(background_sigma),
            "rejected_bin_indices": [int(x) for x in np.flatnonzero(scattered)],
            "rejected_bins": int(np.count_nonzero(scattered)),
        },
    }
    return use_bins, rejection_meta


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("fits", type=Path)
    parser.add_argument("--gaia-cache", type=Path, default=Path("gaia-dr3-cache.ecsv"))
    parser.add_argument("--out", type=Path, default=Path("gaia-results"))
    parser.add_argument("--limit-bins", type=int)
    parser.add_argument("--bin-hours", type=float, default=3.0)
    parser.add_argument("--residual-cache", type=Path, default=Path("gaia-residual-cache.npz"))
    parser.add_argument("--no-residual-cache", action="store_true")
    parser.add_argument("--background-outlier-sigma", type=float, default=3.0,
                        help="reject bins whose fitted constant background is a MAD outlier; <=0 disables rejection")
    args = parser.parse_args()

    args.out.mkdir(exist_ok=True, parents=True)
    source, wcs, meta, residuals, coefficients = load_residuals(
        args.fits,
        args.gaia_cache,
        args.residual_cache,
        bin_hours=args.bin_hours,
        limit_bins=args.limit_bins,
        no_residual_cache=args.no_residual_cache,
    )
    use_bins, rejection_meta = quality_bins(
        residuals, coefficients, background_sigma=args.background_outlier_sigma
    )
    meta.update(rejection_meta)
    evaluate(residuals, source, wcs, args.out, meta, use_bins=use_bins)


if __name__ == "__main__":
    main()
