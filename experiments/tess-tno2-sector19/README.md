# TESS TNO-2: Sector 19 reproduction pilot

**Result: not recovered at convincing significance in this pilot.** This was a guided test on real images, not an independent discovery or an end-to-end replication of the Claude-assisted search.

## Data and method

- MAST TESScut public SPOC cutout: Sector 19, Camera 1, CCD 4, 85 × 85 pixels, center ICRS RA 79°, Dec +39°. See the [catalog record](../../catalogs/data/mast-tess-s19-c1-d4-79-39--1.json) for the URL and `metrics.json` for the exact FITS SHA-256. TESScut may regenerate the FITS serialization and timestamps on download.
- Reference trajectory: the first two TESS markers for TNO-2 in the vector version of Figure 1 of [Han et al.](https://arxiv.org/abs/2611.18452v1) were converted from plot coordinates to heliocentric ecliptic Cartesian coordinates. The code uses approximate marker epochs near the midpoints of the observing sectors, a local linear heliocentric trajectory, and Astropy's built-in **geocentric** observer positions. This is not the authors' full fitted ephemeris or a TESS spacecraft-centric solution.
- Keep QUALITY=0 frames, subtract the FITS barycentric time correction, and average into three-hour bins with at least three images. Estimate static flux from neighboring days excluding the nearest 1.5 days, remove broad residuals, downweight unstable pixels and time bins, and filter then align and stack. Compare no alignment, approximate forward alignment, and alignment along the opposite displacement. Search 81 small velocity perturbations of the guided track.
- Scores are peak values relative to the median and scaled median absolute deviation (MAD) of the stack's surrounding ring. They are **not calibrated S/N or significance**; the scan maximizes over position and velocity. The two temporal splits are diagnostics of the best full-data track, not holdout tests, because the track was selected on both and the temporal background model uses neighboring bins.

## Observed result

1,155 FITS rows, 1,124 quality-selected exposures, 188 time bins. Guided forward peak: 2.12 MAD units, within about one pixel of the reference position. The stationary control reaches 2.70 and the opposite-displacement control reaches 1.17. The best of 81 guided trajectories reaches 2.20. The fixed full-data peak has split scores of 2.02 and 0.79. These results do not establish a recovery.

Five artificial sources per brightness were injected into the real binned data, before subtraction, using a Gaussian unit-integral PSF. At 0.8 electrons/s total per source, the paired local score gain is 1.55–2.07 MAD units. At 4.8 electrons/s it is 9.37–12.40. These are paired response measurements, **not recovery fractions** or isolated detections from a blind injection campaign. Comparing the injection amplitude with the paper is indicative only; the calibrations and filters differ.

Han et al. report stronger Sector 19 evidence with TICA calibration, fitted Gaia star models and their own score normalization. Their reported score cannot be directly compared to these MAD units. The publicly described Claude run also used injection tests and cross-survey checks. This pilot ran neither the original Claude code nor an independent cross-survey confirmation. A next experiment should improve crowded-field subtraction on injected controls before examining the target, then freeze an orbit prediction and validate in another sector and a ground-based archive.

![Stationary, forward, and opposite-displacement controls](sector19-controls.png)

## Reproduce

Use Python 3.12 with the pinned dependencies below. Run the commands from this experiment directory. No model or credentials are required.

```sh
python -m pip install -r requirements.txt
curl -fL 'https://mast.stsci.edu/tesscut/api/v0.1/astrocut?ra=79&dec=39&x=85&y=85&sector=19' -o sector19.zip
unzip sector19.zip -d sector19
python pilot.py --test sector19/*.fits
```

The download is about 167 MB. `pilot.py` writes the comparison figure and a machine-readable result. The versioned [data](../../catalogs/data/mast-tess-s19-c1-d4-79-39--1.json), [method](../../catalogs/methods/guided-shift-stack--1.json), and [hypothesis](../../catalogs/hypotheses/tno2-sector19-guided--1.json) are in the project catalogs. [Outcome and curation feedback](outcome.json) record what to revisit next.
