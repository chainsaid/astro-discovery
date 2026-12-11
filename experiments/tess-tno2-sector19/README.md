# TESS TNO-2 reproduction pilot

**Current result: spacecraft-aware curve-aware recovery of the same moving candidate in three TESS epochs, cross-epoch linking with 1000 bootstrap controls, a dynamically consistent planetary-perturbed Cartesian orbit posterior, and independent ZTF/Pan-STARRS archival validation; still benchmark-scale rather than a formal all-sky discovery measurement.** The scan does not use the published track for selection; that track is evaluated only afterward as benchmark truth. The strongest current evidence is: exact-spacecraft curved-scan candidates pass six-segment consistency in all three sectors; the correct chain is selected without benchmark truth with no exceedance in 1000 independently mixed chain controls; November ZTF is independently positive in two disjoint exposure groups; and Pan-STARRS yields two hour-scale multi-point moving tracks with sub-arcsecond leave-one-night-out orbit predictions. This now reproduces much of the Claude/Han detection, linking, orbit, and independent archival evidence chain, but not the complete paper workflow because it is a small-cutout CPU benchmark with approximate scan calibration, compressed astrometry, and no formal all-sky trials budget.

## Blind multi-epoch recovery

The original blind scan searches 10,251 linear velocities in each Gaia-subtracted cutout. Candidate selection is limited to the physically motivated retrograde/ecliptic-like subset: negative pixel-x rates faster than 1 px/day, total rates below 3.2 px/day, and `|vy| <= 0.1 |vx|` (pure ecliptic-longitude motion has a declination/RA rate ratio of about 0.061 for this field). Repeated velocity samples landing at the same reference position are merged before ranking.

| Epoch | Blind rank | Position error | Velocity error | Forward fixed score | Time-reversed fixed score |
| --- | ---: | ---: | ---: | ---: | ---: |
| Sector 19 | 1 | 0.20 px | 0.024 px/day | 6.44 | 1.01 |
| Sector 59 | 3 | 0.46 px | 0.016 px/day | 6.45 | -0.20 |
| Sector 73 | 1 | 0.60 px | 0.035 px/day | 5.60 | not measurable |

In Sector 59 two off-target candidates rank above the benchmark-matching moving candidate; they remain unclassified possible asteroids or systematics. In all three epochs the benchmark-matching fixed candidate is present in both temporal halves: first/second split scores are 2.82/4.73, 4.21/4.27, and 4.52/4.17 respectively. The same fixed trial nearly disappears under correctly cadence-mapped time reversal where that control is measurable; in Sector 73 the reversed track is coverage-limited at the target pixel, so no reversed score is reported. Stationary fixed scores are low in Sectors 59 and 73; in Sector 19 the stationary image retains a broad smeared component, as expected for a fast moving source. Purple pixels in the figure are regions without enough shifted-frame coverage.

![Aligned, time-reversed, and stationary stacks for three epochs](reproduction-panels.png)

Machine-readable outputs are `blind-metrics-s19.json`, `blind-metrics-s59.json`, and `blind-metrics-s73.json`. Reproduce each row with `blind_search.py`; the first run of a sector performs the Gaia query/ePSF fit and then caches it locally.

## Cross-epoch linking and false-alarm diagnostics

The three blind scans were linked without using benchmark truth for chain selection. The best physical chain uses exactly the benchmark-matching candidates (Sector 19 rank 1, Sector 59 rank 3, Sector 73 rank 1), fits a first-order parallax distance of 56.53 AU, and has χ² = 30.66 on 7 degrees of freedom. The next physical chain has χ² = 68.90. Time-control candidate sets do not reproduce the chain: the best reversed-time and scrambled-time chains have χ² = 138.31 and 169.91 with post-selection position errors of tens of pixels. See `link-metrics.json`, `link-metrics-reversed.json`, and `link-metrics-permuted.json`.

For the original linear scan, single-epoch scan maxima are **not** significant by themselves. In 100 scrambled-time scans per sector, 95–100 controls exceeded the forward scan maximum. This is why the reproduction does not rest on one-sector detection significance. Chain-level coherence is much sharper: in 25 synchronized scrambled-time control trials, no control chain reached the observed χ² = 30.66; the control minimum/median/maximum were 56.21/180.46/393.69, giving an empirical exceedance rate of 1/26 = 0.0385. This is an empirical diagnostic rather than a formal all-sky false-alarm probability. See `false-alarm-metrics-s*.json`, `false-alarm-chain-metrics-s*.json`, and `chain-false-alarm-metrics.json`.

## Independent ZTF validation

The first-order TESS-chain extrapolation is not accurate enough to simply stack the frozen sky position: its uncertainty grows to tens of arcseconds over the ZTF season. The ZTF validation therefore performs a second, archival shift-and-stack refinement in public science-minus-reference difference images. The rate correction is fitted **only** in ZTF group 0 (13 exposures, 2019 Nov 3–16), then frozen. ZTF group 1 (9 exposures, 2019 Nov 17–27) is not used in that fit and serves as the cross-group validation set.

The frozen correction predicts the group-1 position accurately: aperture photometry there gives weighted mean flux 63.0 counts at zero point 26, S/N 6.87, and approximate r magnitude 21.50. Combining the fitted and validation groups gives 22 exposures, weighted mean flux 72.6 counts, S/N 10.18, and approximate r magnitude 21.35, close to the published TNO-2 ZTF magnitude of 21.45. The target exceeds all 42 displaced parallel-track controls at separations of 25–140 arcsec. The result survives leave-one-night-out removal over 16 nights: the minimum remaining S/N is 8.91. Temporal halves give S/N 8.37 and 5.90. These statistics use empirical noise correlation and outlier clipping; the initial rate-scan peak z is still not a calibrated false-alarm probability because it maximizes over rate and position. See `ztf-orbit-refine-metrics.json` and the figure below.

![Independent ZTF validation of the blind TESS chain](ztf-validation-panel.png)

This is independent archival validation of the blind TESS chain, but it uses 22 November 2019 exposures rather than the paper's full 38-exposure November–January stack. Posterior-guided subpixel scanning of the wider season is discussed below; the sparse later groups remain negative and are not counted as confirmation.

## Exact-spacecraft curve-aware blind scan and chain false alarm

The current scan uses JPL Horizons vector ephemerides for the TESS spacecraft (NAIF id −95), interpolated with cubic Hermite segments. At each trial velocity the apparent speed still selects a circular-opposition distance, but the scan path is now the tabulated nonlinear spacecraft-parallax path scaled by inverse distance rather than a sector-wide quadratic approximation. The remaining nonlinear path residuals are substantial (RMS 0.37–0.41 px, maximum up to 1.79 px in these cutouts). The search remains a small-cutout CPU benchmark, not the paper's all-sky GPU survey or full image-likelihood sampler. See `tess_ephemeris.py` and `blind-curve-metrics-exact-s*.json`.

The benchmark-matching candidate passes the six-segment flux-consistency and strongest-segment-removal cuts in every sector. Approximate random-path/local calibration is now computed at the fixed candidate path, but it is still not the paper's Gaussian matched-filter random-path S/N:

| Epoch | Cluster rank | Scan z | Fixed forward | Fixed reversed | Random-path score | Local score | Approx. combined | Segment χ²/dof | Without strongest |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Sector 19 | 3 | 5.21 | 5.58 | 1.03 | 6.12 | 5.14 | 5.17 | 1.05 | 0.671 |
| Sector 59 | 7 | 5.58 | 6.34 | 0.45 | 7.29 | 5.90 | 6.12 | 0.84 | 0.857 |
| Sector 73 | 3 | 5.18 | 4.66 | coverage-limited | 4.27 | 4.99 | 4.01 | 1.64 | 0.704 |

Single-epoch maxima remain artifact/asteroid contaminated, as in the paper, so the chain test is essential. Linking the consistency-vetted candidates without benchmark truth selects exactly the benchmark-matching chain (ranks 3/7/3) as the best physical chain, with χ² = 46.27 and first-order distance 56.68 AU; the next physical chain has χ² = 813.36. Twenty synchronized scrambled-time control chains have minimum/median/maximum χ² = 314.29/537.78/1485.54, with none near the observed chain. Independently mixing those sector control sets in 1000 bootstrap chain trials enlarges the effective control budget: the minimum bootstrap χ² is 114.48 and none reaches 46.27, giving a one-sided empirical rate of 1/1001 = 0.000999. This is much stronger than the earlier 20-trial diagnostic but remains benchmark-scale and is not a formal all-sky false-alarm probability. See `link-curve-metrics-exact.json` and `curve-chain-false-alarm-exact-metrics.json`.

## Planetary Cartesian orbit posterior

The orbit fit no longer relies on a two-body Lambert velocity during optimization or sampling. TESS observations carry exact spacecraft observer states, ground observations carry topocentric observer states, and every Cartesian posterior sample is propagated with retarded light time under the same major-planet force model used in the likelihood. The TESS-only planetary least-squares fit has χ² = 0.951 and elements a = 62.61 AU, e = 0.4479, i = 16.402°, q = 34.57 AU. Because only three compressed TESS epochs constrain it, the corresponding posterior remains broad and correlated; its sampling diagnostics are reported in `orbit-state-posterior-exact-final.json` and it is used mainly as the archival-search prior, not as the final orbit.

The joint TESS+PS1 posterior uses 18 walkers, 6300 retained samples, and mean acceptance 0.485. Its medians and central 68% intervals are a = 61.957 (+0.101/−0.071) AU, e = 0.44702 (+0.00077/−0.00066), i = 16.40843° (+0.00033/−0.00038), q = 34.270 (+0.039/−0.051) AU, and heliocentric distance r = 61.053 (+0.022/−0.020) AU at the 2010 state epoch. Propagated to the ZTF epoch, the median geocentric distance is about 56.9 AU with posterior sky-radius68/95 of roughly 1.2–1.5/2.1–2.6 arcsec. These are close to the published TNO-2 orbit but have larger, more conservative uncertainties because the likelihood uses compressed astrometry. Walker and temporal-half diagnostics are consistent at the ~0.03 AU level in a; a small fraction of samples still reaches the wide Cartesian r_y prior boundary without materially changing the element summaries, so this is a useful astrometric posterior rather than a formally converged paper covariance. See `orbit-state-posterior-joint-exact-final.json` and `ztf-joint-ephemeris-metrics.json`.

## Posterior-guided ZTF scan

The ZTF scan now uses subpixel bilinear shifts, inverse-variance weighting, persistent-static artifact masking, and per-frame strong-subtraction-residual masks. With the joint TESS+PS1 posterior, the November 2019 detection is strong and spatially centered: the best posterior orbit in the 35-exposure November–January scan has z = 7.63 versus a maximum z = 4.64 over the full displaced-control/posterior family, with peak offset only (−3.5, 0.5) px. More importantly, the two independent November chunks are positive separately using only the frozen TESS-only least-squares orbit: group 0 has z = 11.52 versus control maximum 3.62, and group 1 has z = 9.60 versus control maximum 4.26. The corresponding joint-fit least-squares scan remains positive (z = 10.58/8.28 versus control maxima 4.71/4.27). See `ztf-posterior-scan-exact-groups-metrics.json`, `ztf-posterior-scan-joint-all-metrics.json`, and `ztf-posterior-scan-joint-groups-metrics.json`.

The later sparse December/January groups still do **not** independently confirm the source: their combined best target z = 4.02 is below the displaced-control maximum z = 5.89. We therefore do not count later-season ZTF as positive long-arc evidence. The validated ZTF evidence is the independent November detection; long-arc validation instead comes from Pan-STARRS. See `ztf-posterior-scan-joint-later-metrics.json`.

## Posterior-guided Pan-STARRS validation

The Pan-STARRS search does not use published TNO-2 positions. It propagates the TESS-only planetary posterior least-squares orbit to the 2010 opposition season, queries a broad pre-opposition cone, and searches within-night pairs for non-recurring sources moving in the posterior direction at the posterior rate. The selected 2010 Nov 17 anchor pair has mean i magnitude 21.12, direction dot product 0.9999, rate ratio 0.922, and a 24.2 arcsec offset from that TESS-only prediction. The anchor is then combined with the exact TESS spacecraft-frame astrometry, and the resulting orbit is used to query later PS1 cones.

The crowded field still yields several isolated moving pairs, so pair-only nights are not used in the orbit fit. The two hour-scale multi-point tracks are:

| PS1 night | Detections | Filter sequence | Mean magnitude | Pre-refit orbit residual | Direction match | Rate ratio | Linear RMS |
| --- | ---: | --- | ---: | ---: | ---: | ---: | ---: |
| 2013 Nov 28 | 3 | ggr | 21.62 | 7.21 arcsec | 0.99993 | 1.045 | 0.110 arcsec over 75 min |
| 2014 Dec 3 | 3 | iii | 20.91 | 9.51 arcsec | 0.99995 | 0.889 | 0.052 arcsec over 50 min |

Together with the 2010 anchor pair, these give eight moving-source positions on three nights. The final Cartesian planetary fit using exact TESS observer states and topocentric Haleakala observer states has χ² = 3.14 and elements a = 62.00 AU, e = 0.4473, i = 16.408°, q = 34.27 AU, close to the published TNO-2 values (a = 62.645 AU, e = 0.4511, i = 16.400°, q = 34.39 AU). The earlier quadratic/heliocentric-Earth limitations are therefore substantially reduced, although the likelihood is still compressed astrometry rather than the paper's image-level/shared-error model.

False-match calibration is now explicit. For each strong validation night, the same moving-pair/track search was repeated in eight nearby cones displaced 180 arcsec east/north/diagonally, with the predicted orbit position shifted by the same amount. None of the 16 nearby-field trials produced either an accepted pair or a well-sampled hour-scale track; the one-sided empirical strong-track rate is below 1/17 = 0.0588. This does not rule out all main-belt contamination, but it shows that the precise hour-scale multi-point tracks are not common chance associations in the same crowded field. See `ps1-false-match-exact-metrics.json`.

The independent orbit test is leave-one-ground-night-out refitting. Omitting the independent 2013 Nov 28 or 2014 Dec 3 nights predicts the omitted mean position within 0.685 or 0.485 arcsec respectively (median 0.585 arcsec). The 2010 anchor omission leaves a 1.93 arcsec residual but is only a selection-dependent diagnostic because the later search was anchored on that night. See `ps1-orbit-validation-exact-metrics.json` and `ps1-validation-exact-metrics.json`.

## Injection–recovery

Post-static-model injections into the real residual cubes measure completion for moving point sources before temporal cleaning and blind scanning, but after the Gaia/ePSF static-sky fit. At 3.0 e/s all 9/9 injections are recovered in every sector. At 1.5 e/s recovery is 9/9, 8/9, and 9/9 in Sectors 19, 59, and 73. At 0.8 e/s recovery falls to 6/9, 3/9, and 1/9. Thus the blind scan is reliable for moderately bright moving sources in these residual fields but incomplete near the faint end; the exact flux scale is not yet a calibrated TESS magnitude. Raw-frame end-to-end injection through the Gaia/ePSF fit remains future work. See `injection-metrics-s*.json`.

## Guided benchmark

The original temporal-subtraction pilot was inconclusive. The newer Gaia forward-model pilot is much more sensitive to injected paper-like sources and produces its highest guided peak at the reconstructed target pixel, but local MAD units are not calibrated detection significance.

## What changed

The first pilot used only temporal median subtraction. It did not convincingly separate the guided signal from the stationary control. The current pilot instead uses [TGLC](https://github.com/TeHanHunter/TESS_Gaia_Light_Curve) 0.8.1 to forward-model Gaia DR3 sources in the SPOC cutout with an effective PSF and smooth background, subtracts that static-sky model from each three-hour bin, rejects bins whose fitted constant background is a 3-MAD outlier, and then applies the same temporal donut, spatial cleaning, matched filtering, and shift-and-stack comparison.

This is closer to the TNO survey method described by [Han et al.](https://arxiv.org/abs/2611.18452v1), but important differences remain:

- the paper used TICA full-frame images; this pilot uses smaller public SPOC TESScut cutouts because TICA cutouts are no longer generated by MAST;
- the target track reconstructed from published figure markers is used only for post-selection benchmarking, not candidate selection;
- the scan calibration is an approximate same-pixel random-path/local noise calibration, not the paper's Gaussian matched-filter image-level S/N or a formal all-sky trials factor;
- injections currently reuse the fitted static-sky model and the earlier straight-scan campaign rather than a complete curve-aware raw-frame injection campaign;
- the exact-spacecraft scan uses inverse-distance-scaled nonlinear observer-parallax paths and circular-opposition distance assignment, not full orbital path integration; it is benchmark-scale rather than all-sky;
- the orbit posterior is dynamically consistent and planetary-perturbed, but its likelihood uses compressed sector/night astrometry rather than TESS image-level likelihoods and shared-error covariance terms;
- later-season sparse ZTF groups remain subtraction-artifact limited and are not counted as positive long-arc evidence.

## Data and method

- MAST TESScut public SPOC cutout: Sector 19, Camera 1, CCD 4, 85 × 85 pixels, center ICRS RA 79°, Dec +39°. See the [catalog record](../../catalogs/data/mast-tess-s19-c1-d4-79-39--1.json) for the URL and `gaia-metrics.json` for the exact FITS SHA-256. TESScut may regenerate the FITS serialization and timestamps on download.
- Reference trajectory: the first two TESS markers for TNO-2 in the vector version of Figure 1 of Han et al. were converted from plot coordinates to heliocentric ecliptic Cartesian coordinates. The code uses approximate marker epochs near the midpoints of the observing sectors, a local linear heliocentric trajectory, and Astropy's built-in **geocentric** observer positions. This is not the authors' full fitted ephemeris or a TESS spacecraft-centric solution.
- Keep QUALITY=0 frames and average into three-hour bins with at least three images. Gaia DR3 is queried once around the cutout, propagated to the observing epoch, converted to approximate TESS fluxes, and used to build the TGLC linear ePSF design matrix. The fitted model is subtracted from every bin.
- Twenty-three of 188 bins are rejected as fitted-background outliers, leaving 165 bins. The rejection is based only on the static-sky fit, not on the target peak.
- The temporal cleaning uses neighboring bins 1.5–3.3 days away, column medians, spatial high-pass filtering, inverse-variance-like weights, and a Gaussian matched filter. Compare stationary, forward, reversed, and two perpendicular rotations of the same displacement field.

## Results

| Pilot | Forward peak | Stationary | Reversed | Interpretation |
| --- | ---: | ---: | ---: | --- |
| Temporal-only | 2.12 | 2.70 | 1.17 | inconclusive; forward does not exceed stationary |
| Gaia-subtracted | 5.44 | 4.86 | 1.48 | improved guided benchmark, but stationary residual remains close |

For the Gaia-subtracted run, the two perpendicular rotations reach 2.55 and 2.28. The best of 81 small velocity perturbations reaches 5.84 at the same pixel; the unperturbed guided track reaches 5.44. Ten off-target position controls for the forward displacement have median 1.74 and maximum 4.70, so none exceeds the target peak. Fixed-pixel forward-minus-control differences are 1.92 against stationary, 3.34 against reversed, 2.65 and 3.57 against the rotations. Temporal split scores are 2.36 and 4.41. These are diagnostics, not a calibrated false-alarm probability. The stationary stack is not a no-source null: a real moving source is still present there in smeared form, while residual starlight can also contribute.

The Gaia model reduces the median absolute pixel deviation around the static temporal median from 3.78 to 0.26 in the binned images. At 0.8 electrons/s, approximately the published Sector 19 flux of TNO-2, five post-static-model injected sources have paired local score gains of 4.32–5.39. At 4.8 electrons/s the gains are 23.54–25.29. These are paired response measurements, **not recovery fractions** or an end-to-end injection campaign.

The forward panel contains a compact peak at the reference pixel, while the stationary panel contains a broader bright blob along the direction of motion. That morphology is what a moving source should produce, but residual starlight can have a similar aligned component in this crowded field. The result is therefore best interpreted as evidence that Gaia forward modeling is necessary and materially improves the benchmark, not yet as a clean recovery.

![Stationary, forward, reversed, and rotated controls](sector19-gaia-controls.png)

The earlier temporal-only comparison is preserved in [sector19-controls.png](sector19-controls.png) and `metrics.json`. The Gaia-subtracted run is in `gaia-metrics.json` and [outcome-gaia.json](outcome-gaia.json).

## Reproduce

Use Python 3.12 with the pinned dependencies below. Run the commands from this experiment directory. No model or credentials are required; the Gaia query and MAST download require network access.

```sh
python -m pip install -r requirements.txt
curl -fL 'https://mast.stsci.edu/tesscut/api/v0.1/astrocut?ra=79&dec=39&x=85&y=85&sector=19' -o sector19.zip
unzip sector19.zip -d sector19
python pilot.py --test sector19/*.fits --out temporal-results
python gaia_pilot.py sector19/*.fits --out gaia-results
```

The download is about 167 MB. The first Gaia run writes `gaia-dr3-cache.ecsv` and `gaia-residual-cache.npz`; both are local caches and are not committed. `gaia_pilot.py` writes the comparison figure and machine-readable metrics. Use `--no-residual-cache` to force the ePSF fits to run again and `--background-outlier-sigma 0` to disable the scattered-light rejection.

The current evidence chain is reproduced in this order:

1. Run `blind_curve_search.py` once for each sector FITS file. The first run downloads the JPL Horizons TESS vector table into `tess-ephemeris-cache/`; use `--ephemeris-cache-only` after that cache exists.
2. Run `blind_curve_false_alarm.py` for the same FITS files to regenerate scrambled-time control candidate sets.
3. Run `link_epochs.py` with the three `--epoch LABEL FITS blind-curve-metrics` triples, then `chain_false_alarm.py` with the matching blind/control metrics and the observed chain χ².
4. Run `curve_refine.py`, `fit_refined_orbit.py`, and `orbit_state_posterior.py` to regenerate the exact TESS astrometry, Lambert initialization, and TESS-only planetary Cartesian posterior.
5. Run `ztf_validate.py` with the three Sector 19/59/73 `--epoch LABEL FITS METRICS` triples, `--group-days 14`, `--jd-max 2458880.0`, `--max-seeing 99`, and `--min-maglimit 0`. That command queries IRSA, downloads small public difference-image cutouts into a local cache, and writes `ztf-stacks.npz`. Then run `ztf_orbit_refine.py ztf-validation-14d-all/ztf-stacks.npz` for the legacy independent November validation.
6. Run `ps1_validate.py --posterior orbit-state-posterior-exact-final.json --out ps1-validation-exact-metrics.json`, then `ps1_false_match.py` and `ps1_orbit_validation.py`. They cache small catalog cones in `ps1-cache/`, which is not committed.
7. Run `joint_state_posterior.py --validation ps1-validation-exact-metrics.json --out orbit-state-posterior-joint-exact-final.json --workers 8 --position-half-width-au 0.03 --velocity-half-width-au-day 2e-5`.
8. Run `orbit_ephemeris.py --posterior orbit-state-posterior-joint-exact-final.json` and `ztf_posterior_scan.py --posterior orbit-state-posterior-joint-exact-final.json` (or the TESS-only posterior for ground-independent ZTF group checks) to regenerate the posterior-guided ZTF scan summaries.

FITS cutouts, `.npz` cubes, ephemeris files, and catalog CSV caches are local data products and are not committed.

The versioned [data](../../catalogs/data/mast-tess-s19-c1-d4-79-39--1.json), [method](../../catalogs/methods/guided-shift-stack--2.json), and [hypothesis](../../catalogs/hypotheses/tno2-sector19-guided--1.json) are in the project catalogs. The main remaining gaps before claiming the complete Claude/Han evidence standard are raw-frame curve-aware injection completion, a Gaussian matched-filter image-level scan likelihood, a formal all-sky trials budget, shared-error/covariance terms, and a larger independent control budget.
