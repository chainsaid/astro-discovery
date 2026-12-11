# TESS TNO-2 reproduction pilot

**Current result: GPU Gaussian matched-filter curve-aware recovery of the same moving candidate in three TESS epochs, cross-epoch linking with 1000 bootstrap controls, raw-frame injection calibration, a planetary-perturbed Cartesian posterior using correlated image-level position/rate measurements, and independent ZTF/Pan-STARRS archival validation; still benchmark-scale rather than a completed all-sky discovery survey.** The scan does not use the published track for selection; that track is evaluated only afterward as benchmark truth. The strongest current evidence is: scan candidates pass six-segment consistency in all three sectors; the correct chain is selected without benchmark truth with no exceedance in 1000 independently mixed chain controls; the image-level joint orbit predicts November ZTF signal above displaced controls while the later sparse ZTF groups remain negative even though full-reference-flux injections are recoverable; and Pan-STARRS yields two hour-scale multi-point moving tracks with sub-arcsecond leave-one-night-out predictions. This reproduces much of the Claude/Han detection, linking, orbit, injection, and independent archival evidence chain, but not the executed all-sky survey, exact non-Gaussian image likelihood, formal global false-alarm budget, or access-blocked Subaru confirmation.

## Second-round validation additions

### Gaussian matched-filter scan and single-sector false alarms

The scan now evaluates the inverse-variance Gaussian matched filter (sigma = 0.8 px) on the GPU. The dense position-velocity cube is normalized first by the velocity scatter at each position and then by the spatial scatter of each velocity field. In the small 85 x 85 benchmark cutouts the benchmark-matching candidate has normalized rank/z of 2/6.36 (Sector 19), 1/8.23 (Sector 59), and 10/5.08 (Sector 73), with post-selection position errors of 0.45, 0.97, and 0.33 px. The target passes the six-segment consistency cuts in every sector (chi2/dof 1.56, 0.87, and 2.38; strongest-segment-retained fractions 0.82, 0.88, and 0.73). See `matched-filter-scan-metrics-s*.json`.

Circular-time-shift GPU ensembles confirm the paper's warning that single-sector scan peaks are not a discovery statistic. Twenty-four shifted controls per sector have maximum normalized z of 7.73, 9.52, and 8.54. Applying the segment-consistency cuts removes all 24 Sector 59 controls but leaves two threshold-level controls in Sector 19 and two in Sector 73. These survivors may be artifacts or real asteroids; either way, single-sector consistency is insufficient and the cross-sector Lambert/orbit chain remains the decisive false-alarm test. See `false-alarm-ensemble-s*.json`.

### Raw-frame curve-aware injection recovery

Injections now enter the raw binned TESS flux as pixel-integrated Gaussians following the same inverse-distance-scaled spacecraft-parallax curved paths used by the scan, before static-model subtraction and temporal cleaning. The static Gaia/ePSF coefficients are frozen from the null fit, which is the remaining approximation. Recovery is nearly complete at 1.5 and 3.0 e/s but poor at 0.8 e/s:

| Flux (e/s) | Sector 19 | Sector 59 | Sector 73 |
| ---: | ---: | ---: | ---: |
| 0.8 | 3/9 | 2/9 | 0/9 |
| 1.5 | 9/9 | 8/9 | 8/9 |
| 3.0 | 9/9 | 9/9 | 9/9 |

See `curve-injection-metrics-s*.json`.

### Expanded archive false-match controls and ZTF sensitivity

The Pan-STARRS nearby-field control budget is expanded from 16 to 64 trials (16 directions at both 180 and 300 arcsec). No control produced either an accepted moving pair or a well-sampled hour-scale track, giving a one-sided strong-track rate below 1/65 = 0.0154. See `ps1-false-match-expanded-metrics.json`.

For the sparse later ZTF groups, strong-residual masking, local noise maps, and static-sky-aligned artifact masks were added. Real-data scans remain negative, so later ZTF is still not counted as independent evidence. To test whether that negative is a sensitivity artifact, moving Gaussian sources were injected into the real cubes along image-level posterior tracks. An injected 1.0x reference-flux source only narrowly exceeds the displaced-control family (best z 7.98 versus scan-control maximum 7.21), while a 0.5x source does not (z 5.21 versus control maximum 7.21); 0.1x and 0.25x are not recovered. Thus the later sparse data have limited sensitivity near the measured November flux and remain artifact/background-control limited, so their negative scan is much weaker evidence than a high-completeness non-detection. See `ztf-injection-later-localnoise-metrics.json`.

### All-sky GPU scaling and Subaru access audit

The benchmark scan evaluates about 54.5 million position-velocity trials per 85 x 85 cutout in roughly 1.1-1.3 s on the local T4. Extrapolating the same spatial density to full 2048 px TESS CCDs gives about 47.3 billion trials per CCD-sector and 27.1 trillion position-velocity trials over the paper-scale 572 CCD-sector survey. The scan-only estimate is about 215 h (9.0 days) on one T4, versus the paper's quoted 14.3 h on an H200; full frames require spatial tiling because the dense cube cannot fit in GPU memory. This is a trials/scaling estimate, not a completed all-sky search. See `survey-scaling-metrics.json`.

The reported Subaru/HSC confirmation could not be independently reproduced because the needed 2019 exposure is not publicly reachable from this environment: CADC's SUBARU/HSC mirror ends at MJD 57541 (2016), SMOKA refuses HTTPS connections, and the HSC PDR3 DAS endpoint returns 401 account authorization. This access audit is recorded in `subaru-archive-access-metrics.json`; no Subaru validation is claimed.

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

The orbit fit no longer relies on a two-body Lambert velocity during optimization or sampling. TESS observations carry exact spacecraft observer states, ground observations carry topocentric observer states, and every Cartesian posterior sample is propagated with retarded light time under the same major-planet force model used in the likelihood. The TESS-only planetary least-squares fit has chi2 = 0.951 and elements a = 62.61 AU, e = 0.4479, i = 16.402 deg, q = 34.57 AU. Because only three compressed TESS epochs constrain it, the corresponding posterior remains broad and correlated; it is used mainly as the archival-search prior, not as the final orbit.

The second-round joint fit now uses image-level TESS measurements. For each sector, the GPU evaluates the Gaussian matched-filter score on a four-dimensional position/rate design, iteratively recenters when the peak leaves the first design, fits the local quadratic curvature, adds the endpoint rate of the nonlinear observer-parallax path to the linear trial rate, and propagates the resulting correlated position/mean-motion covariance to sky coordinates. Because retained TESS frames do not straddle each reference epoch evenly, the orbit model finite-differences mean motion over the same asymmetric frame endpoints rather than an inconsistently centered symmetric window. This is not the full non-Gaussian image likelihood, but it does capture the shared position-rate error structure that compressed scalar astrometry discarded. The joint TESS+PS1 planetary least-squares fit has chi2 = 8.94 on 18 dof (reduced chi2 = 0.50) and elements a = 62.124 AU, e = 0.44765, i = 16.40849 deg, q = 34.314 AU. After review corrections the largest whitened residuals are about 1.2 sigma; the low reduced chi2 indicates conservative covariances, so the covariance should still be read as a local statistical approximation rather than a complete systematic-error model.

The corresponding posterior uses 16 walkers, 10400 retained samples, and mean acceptance 0.492. Its medians and central 68% intervals are a = 62.141 (+0.075/-0.097) AU, e = 0.447686 (+0.000450/-0.000342), i = 16.408484 deg (+0.000280/-0.000294), q = 34.316 (+0.037/-0.039) AU, and heliocentric distance r = 61.087 (+0.017/-0.022) AU at the 2010 state epoch. Temporal-half medians in a differ by only about 0.002 AU in this run, but the posterior is still a local Gaussian-covariance approximation rather than a formally complete paper covariance. Leave-one-independent-ground-night-out residuals are 0.47-0.58 arcsec (median 0.526 arcsec). See `image-measurement-s*.json`, `ps1-validation-imagelevel-metrics.json`, `orbit-state-posterior-joint-imagelevel.json`, and `ps1-orbit-validation-imagelevel-metrics.json`.

## Posterior-guided ZTF scan

The ZTF scan now uses subpixel bilinear shifts, inverse-variance weighting, per-frame strong-residual masks, spatially varying local noise maps, and static-artifact masks computed by pairwise comparison of exposures shifted into each other's static-sky frames; once a sky position recurs significantly in enough exposures, weaker copies at that position are masked in every overlapping exposure. This pairwise alignment is important because the archival cutouts are centered on the moving prediction; a same-pixel repeated mask in that moving frame can reject the target itself, while a single common reference frame would lose most non-overlapping exposures. With the image-level joint TESS+PS1 posterior, the 22-exposure November scan is positive: the best posterior orbit has z = 8.28 at peak offset (0.5, 0.5) px, versus a maximum z = 3.95 over the displaced-control/posterior family. Earlier frozen-orbit group-split validation also remains stronger evidence because the two November chunks were positive independently (z = 11.52 and 9.60 versus control maxima 3.62 and 4.26). See `ztf-posterior-scan-imagelevel-nov-metrics.json` and `ztf-posterior-scan-exact-groups-metrics.json`.

The later sparse December/January groups still do **not** independently confirm the source: with the same image-level posterior their best target z = 2.26 is far below the displaced-control maximum z = 8.28. Injection into the real later-season cubes shows that a 1.0x reference-flux source reaches z = 9.49 versus a control maximum of 7.57, while a 0.5x source reaches only z = 5.08, so the negative is weak evidence rather than a high-completeness non-detection. We therefore do not count later-season ZTF as positive long-arc evidence. The validated ZTF evidence is the independent November detection; long-arc validation instead comes from Pan-STARRS. See `ztf-posterior-scan-imagelevel-later-metrics.json` and `ztf-injection-later-localnoise-metrics.json`.

## Posterior-guided Pan-STARRS validation

The Pan-STARRS search does not use published TNO-2 positions. It propagates the TESS-only planetary posterior least-squares orbit to the 2010 opposition season, queries a broad pre-opposition cone, and searches within-night pairs for non-recurring sources moving in the posterior direction at the posterior rate. The selected 2010 Nov 17 anchor pair has mean i magnitude 21.12, direction dot product 0.9999, rate ratio 0.922, and a 24.2 arcsec offset from that TESS-only prediction. The anchor is then combined with the exact TESS spacecraft-frame astrometry, and the resulting orbit is used to query later PS1 cones.

The crowded field still yields several isolated moving pairs, so pair-only nights are not used in the orbit fit. The two hour-scale multi-point tracks are:

| PS1 night | Detections | Filter sequence | Mean magnitude | Pre-refit orbit residual | Direction match | Rate ratio | Linear RMS |
| --- | ---: | --- | ---: | ---: | ---: | ---: | ---: |
| 2013 Nov 28 | 3 | ggr | 21.62 | 7.21 arcsec | 0.99993 | 1.045 | 0.110 arcsec over 75 min |
| 2014 Dec 3 | 3 | iii | 20.91 | 9.51 arcsec | 0.99995 | 0.889 | 0.052 arcsec over 50 min |

Together with the 2010 anchor pair, these give eight moving-source positions on three nights. The final image-level Cartesian planetary fit using exact TESS observer states, correlated TESS position/rate covariance, and topocentric Haleakala observer states has chi2 = 8.94 on 18 dof and elements a = 62.124 AU, e = 0.44765, i = 16.40849 deg, q = 34.314 AU, close to the published TNO-2 values (a = 62.645 AU, e = 0.4511, i = 16.400 deg, q = 34.39 AU). The reduced chi2 of 0.50 means the covariance is conservative, but it is still not a complete systematic-error model.

False-match calibration is now explicit. For each strong validation night, the same moving-pair/track search was repeated in 64 nearby cones (16 directions at 180 and 300 arcsec), with the predicted orbit position shifted by the same amount. None of the 64 nearby-field trials produced either an accepted pair or a well-sampled hour-scale track; the one-sided empirical strong-track rate is below 1/65 = 0.0154. This does not rule out all main-belt contamination, but it shows that the precise hour-scale multi-point tracks are not common chance associations in the same crowded field. See `ps1-false-match-expanded-metrics.json`.

The independent orbit test is leave-one-ground-night-out refitting. Omitting the independent 2013 Nov 28 or 2014 Dec 3 nights predicts the omitted mean position within 0.471 or 0.581 arcsec respectively (median 0.526 arcsec). The 2010 anchor omission leaves a 1.88 arcsec residual but is only a selection-dependent diagnostic because the later search was anchored on that night. See `ps1-orbit-validation-imagelevel-metrics.json` and `ps1-validation-imagelevel-metrics.json`.

## Injection–recovery

The older post-static-model straight-scan injection campaign is superseded by the raw-frame curve-aware campaign summarized above. The exact flux scale is still not a calibrated TESS magnitude, and static coefficients are frozen rather than refit for each injected frame, but the injection now passes through static-model subtraction, temporal cleaning, curved path integration, and the Gaussian matched-filter scan. See `curve-injection-metrics-s*.json` and `injection-metrics-s*.json` for the newer and legacy campaigns.

## Guided benchmark

The original temporal-subtraction pilot was inconclusive. The newer Gaia forward-model pilot is much more sensitive to injected paper-like sources and produces its highest guided peak at the reconstructed target pixel, but local MAD units are not calibrated detection significance.

## What changed

The first pilot used only temporal median subtraction. It did not convincingly separate the guided signal from the stationary control. The current pilot instead uses [TGLC](https://github.com/TeHanHunter/TESS_Gaia_Light_Curve) 0.8.1 to forward-model Gaia DR3 sources in the SPOC cutout with an effective PSF and smooth background, subtracts that static-sky model from each three-hour bin, rejects bins whose fitted constant background is a 3-MAD outlier, and then applies the same temporal donut, spatial cleaning, matched filtering, and shift-and-stack comparison.

This is closer to the TNO survey method described by [Han et al.](https://arxiv.org/abs/2611.18452v1), but important differences remain:

- the paper used TICA full-frame images; this pilot uses smaller public SPOC TESScut cutouts because TICA cutouts are no longer generated by MAST;
- the target track reconstructed from published figure markers is used only for post-selection benchmarking, not candidate selection;
- the scan calibration uses GPU Gaussian matched-filter statistics and two-stage robust normalization, but the local normalization is still approximate in these small cutouts and there is no executed formal all-sky trials budget;
- raw-frame injections freeze the static Gaia/ePSF coefficients from the null fit rather than refitting coefficients for every injected frame;
- the exact-spacecraft scan uses inverse-distance-scaled nonlinear observer-parallax paths and circular-opposition distance assignment, not full orbital path integration; it is benchmark-scale rather than all-sky;
- the orbit posterior uses correlated image-level position/rate covariance, but that covariance is a local Gaussian Hessian approximation rather than the full non-Gaussian TESS image likelihood and does not include all systematics;
- later-season sparse ZTF groups remain negative even though injected reference-flux sources are recoverable; they are not counted as positive long-arc evidence.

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
2. Run `matched_filter_scan.py` for the three sectors on a CUDA GPU. These runs regenerate `matched-filter-scan-metrics-s*.json`, including the two-stage normalized scan, fixed-path calibration, segment consistency, and time controls.
3. Run `curve_injection_recovery.py` for the three sectors to regenerate the raw-frame curved-path injection metrics.
4. Run `blind_curve_false_alarm.py`, `link_epochs.py`, and `chain_false_alarm.py` to regenerate the cross-epoch chain and bootstrap controls. Run `false_alarm_ensemble.py` for the circular-time-shift GPU scan ensembles.
5. Run `image_likelihood_measurement.py` for each sector, then `build_image_level_inputs.py` to create `tess-image-level-observations.json` with TESS spacecraft observer states.
6. Run `ztf_validate.py` with the three Sector 19/59/73 `--epoch LABEL FITS METRICS` triples, `--group-days 14`, `--jd-max 2458880.0`, `--max-seeing 99`, and `--min-maglimit 0`. That command queries IRSA, downloads small public difference-image cutouts into a local cache, and writes `ztf-stacks.npz`. Then run `ztf_orbit_refine.py ztf-validation-14d-all/ztf-stacks.npz` for the legacy independent November validation.
7. Run `ps1_validate.py --posterior orbit-state-posterior-exact-final.json --tess-observations-json tess-image-level-observations.json --out ps1-validation-imagelevel-metrics.json`, then `ps1_false_match.py` with the expanded offset grid and `ps1_orbit_validation.py --validation ps1-validation-imagelevel-metrics.json`.
8. Run `joint_state_posterior.py --validation ps1-validation-imagelevel-metrics.json --out orbit-state-posterior-joint-imagelevel.json --workers 8 --position-half-width-au 0.03 --velocity-half-width-au-day 2e-5`.
9. Run `ztf_posterior_scan.py --stacks ztf-validation-14d-all/ztf-stacks.npz --posterior orbit-state-posterior-joint-imagelevel.json` separately for November groups `0 1` and later groups `2 3 4 5 6`; run `ztf_injection_recovery.py --posterior orbit-state-posterior-joint-imagelevel.json --local-noise-size 11` for the later-group sensitivity diagnostic.
10. Run `survey_scaling.py`, `subaru_archive_probe.py`, and `paper_level_summary.py` for the scaling/access audit and compact aggregate metrics.

FITS cutouts, `.npz` cubes, ephemeris files, and catalog CSV caches are local data products and are not committed.

The versioned [data](../../catalogs/data/mast-tess-s19-c1-d4-79-39--1.json), [method](../../catalogs/methods/gaussian-matched-filter-scan--1.json), and [hypothesis](../../catalogs/hypotheses/tno2-sector19-guided--2.json) are in the project catalogs. The main remaining gaps before claiming the complete Claude/Han evidence standard are an executed full-frame/all-sky GPU survey, an exact non-Gaussian image-level likelihood and systematic-error calibration, a formal global false-alarm budget rather than bootstrap/scaling diagnostics, and access to the reported Subaru/HSC exposure.
