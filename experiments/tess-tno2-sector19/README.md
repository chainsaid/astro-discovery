# TESS TNO-2 reproduction pilot

**Current result: multi-epoch curve-aware TESS reproduction with independent ZTF and Pan-STARRS archival validation, plus a two-body orbit posterior and a planetary-perturbed state refinement; still not the complete all-sky discovery workflow or formal global false-alarm measurement.** A blind curve-aware scan recovers the reconstructed TNO-2 candidate in three independent TESS epochs and links those candidates without using benchmark truth. A frozen ZTF refinement detects the source in independent archival exposures, a Lambert/two-body posterior fits the TESS astrometry, and a posterior-guided Pan-STARRS search independently recovers hour-scale moving tracks on two later nights. The scan does not use the published track for selection; that track is evaluated only afterward as benchmark truth. This reproduces much of the central detection/linking/ground-validation evidence chain, but it is still not a calibrated all-sky false-alarm measurement or a planetary-perturbed orbital posterior.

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

This is independent archival validation of the blind TESS chain, but it uses 22 November 2019 exposures rather than the paper's full 38-exposure November–January stack. Later-season exposures need a nonlinear orbit refinement before they can be included without smearing.

## Curve-aware blind scan and two-body posterior

A newer benchmark-scale scan genuinely incorporates curvature at blind-selection time. It scans 11,457–11,460 velocities spanning 1–6 px/day within 30° of the local parallactic direction in 0.04 px/day grid steps. Each velocity is assigned a quadratic circular-orbit/parallax curvature: the apparent speed is inverted with the opposition circular-orbit approximation, and exact geocentric parallax paths are interpolated in inverse distance. For cross-epoch linking, the instantaneous reference-epoch velocity is converted to the linear-regression mean sky motion over the retained bins, matching the quantity the linker uses. The search is still a small-cutout CPU benchmark, not the paper's all-sky GPU survey or exact orbital-path sampler. See `blind-curve-metrics-s*.json`.

The resulting curved coefficients are physically sensible: in Sector 19 the benchmark-matching trial has (ax, ay) = (−0.00296, −0.01445) px/day² versus a post-selection reconstruction of (−0.00293, −0.01421); Sector 59 has (−0.00496, −0.01438) versus (−0.00436, −0.01448); Sector 73 has (+0.00105, −0.01450) versus (+0.00367, −0.01454). Raw single-epoch maxima remain artifact/asteroid contaminated, as in the paper, so candidates are tested with six flux segments (30% scatter allowance) and strongest-segment removal. The benchmark-matching candidate passes those cuts in every sector:

| Epoch | Curved-scan cluster rank | Scan z | Fixed forward score | Fixed reversed score | Segment χ²/dof | Without strongest |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Sector 19 | 4 | 4.96 | 5.79 | 0.79 | 1.07 | 0.654 |
| Sector 59 | 6 | 5.72 | 6.62 | 0.63 | 0.95 | 0.843 |
| Sector 73 | 3 | 5.26 | 5.62 | coverage-limited | 1.48 | 0.734 |

These are still not calibrated detection significances: control scan maxima can exceed the target in individual epochs, so single-epoch detection is not sufficient. The cross-epoch evidence is much sharper. Linking the consistency-vetted curved-scan candidates without benchmark truth selects exactly the benchmark-matching chain (ranks 4/6/3) as the best physical chain, with χ² = 35.09 and first-order distance 56.76 AU; the next physical chain has χ² = 691.22. The best reversed-time and permuted-time control chains have χ² = 281.08 and 305.91 with post-selection position errors of tens of pixels. In 20 independently seeded scrambled-time control scans per epoch, no control chain reached the observed χ²; the control minimum/median/maximum are 304.65/673.97/1194.61, giving an empirical exceedance rate of 1/21 = 0.0476. This remains a small benchmark-scale empirical diagnostic rather than a formal global false-alarm probability; the scrambled controls deliberately use raw clusters, so they are conservative relative to the consistency-vetted forward chain. See `link-curve-metrics.json`, `link-curve-metrics-{reversed,permuted}.json`, and `curve-chain-false-alarm-metrics.json`.

For orbit fitting, the epoch astrometry is refined and linked with a zero-revolution Lambert solver as a two-body orbit with retarded light time. The least-squares TESS-only fit has χ² = 3.34 and elements a = 65.55 AU, e = 0.4375, i = 16.410°, q = 36.87 AU. The `emcee` posterior (16 walkers, acceptance 0.519) gives medians a = 67.25 AU, e = 0.4499, i = 16.413°, q = 36.90 AU, and current distance r = 58.76 AU. These are astrometric two-body posteriors with a heliocentric-Earth approximation, not the paper's full image-likelihood and planetary-perturbed posterior. See `orbit-posterior-metrics.json`.

## Posterior-guided ZTF scan

As a separate check, public ZTF difference-image cutouts were enlarged to 600 arcsec and scanned along 40 posterior-orbit samples plus the least-squares orbit. In the 22 November exposures (groups 0+1), the best posterior sample reaches peak z = 4.91 versus a maximum of 3.59 among same-orbit displaced controls; posterior sample 6 reaches z = 4.38 versus 3.32. However, the maximum over the whole posterior/control family is 4.91, essentially the same as the target because nearby posterior tracks and displacement controls overlap within the remaining astrometric uncertainty. The scan is therefore supportive but **not** an independent calibrated validation. Extending the same integer-pixel scan to all 35 November–January exposures does not produce a clean long-arc detection; later groups remain sparse and subtraction-artifact limited. See `ztf-posterior-scan-wide-g01-metrics.json` and `ztf-posterior-scan-wide-metrics.json`.

## Posterior-guided Pan-STARRS validation

The Pan-STARRS search does not use published TNO-2 positions. It propagates the TESS-only posterior to the 2010 opposition season, queries a broad pre-opposition cone, and searches within-night pairs for non-recurring sources moving in the posterior direction at the posterior rate. The top anchor is a pair on 2010 Nov 17 with mean i magnitude 21.12, direction dot product 0.9998, rate ratio 0.946, and 84.9 arcsec offset from the TESS-only posterior prediction; the next orbit-consistent pair has a substantially worse composite score. This anchor is then combined with the TESS astrometry, and the resulting orbit is used to query later PS1 observing cones.

Across 31 later queried nights, six nights initially yield moving tracks; this crowded Galactic field contains several slow main-belt asteroids that can resemble a TNO in one close pair. The two hour-scale multi-point tracks are much stronger than the pair-only cases and are used for the orbit fit. The pair-only tracks on 2011 Feb 4, 2012 Jan 3, 2012 Dec 30, and 2014 Jan 6 are not used in the orbit fit because isolated pairs are not robust in this field. The accepted independent tracks are:

| PS1 night | Detections | Filters | Mean magnitude | Pre-refit orbit residual | Direction match | Rate ratio |
| --- | ---: | --- | ---: | ---: | ---: | ---: |
| 2013 Nov 28 | 3 | ggr | 21.62 | 17.0 arcsec | 1.000 | 1.072 |
| 2014 Dec 3 | 3 | iii | 20.91 | 20.7 arcsec | 1.000 | 0.911 |

The 2013 Nov 28 sequence is linear within 0.110 arcsec RMS over 75 minutes; the 2014 Dec 3 sequence is linear within 0.052 arcsec RMS over 50 minutes. Together with the 2010 Nov 17 anchor pair they give eight moving-source positions on three nights in g/r/i. The final joint two-body fit is still visibly systematic, but a Cartesian state refinement with light time and major-planet perturbations gives a = 61.95 AU, e = 0.4476, i = 16.408°, q = 34.22 AU, close to the published TNO-2 values (a = 62.645 AU, e = 0.4511, i = 16.400°, q = 34.39 AU). Its TESS residuals remain up to about 12 arcsec and ground-track rates are only approximately compressed, so the fit χ² = 5.36 is encouraging but still not a calibrated goodness-of-fit claim; spacecraft-specific TESS ephemerides, image-level likelihoods, covariance/shared-error terms, and posterior sampling under the perturbed force model are still missing.

The pair-only candidates are a caution rather than independent confirmations: the best planetary orbit passes within 6.0–11.6 arcsec of all four, illustrating how easily slow main-belt asteroids near the predicted path can mimic a TNO association. They are therefore excluded from the orbit because they lack hour-scale multi-point consistency, not because the orbit falsifies them. The independent orbit test is leave-one-ground-night-out refitting: omitting the independent 2013 Nov 28 or 2014 Dec 3 nights predicts the omitted mean position within 1.39 or 1.29 arcsec respectively (median 1.34 arcsec). The 2010 anchor omission leaves a 5.41 arcsec residual but is only a selection-dependent diagnostic because the later search was anchored on that night. This is positive long-arc validation but not yet at the paper’s precision because only two independent compressed follow-up nights are available and observer/systematic covariances are still approximate. See `ps1-orbit-validation-metrics.json` for the omitted-night residuals and `ps1-validation-metrics.json` for the catalog scan and joint fit.

## Injection–recovery

Post-static-model injections into the real residual cubes measure completion for moving point sources before temporal cleaning and blind scanning, but after the Gaia/ePSF static-sky fit. At 3.0 e/s all 9/9 injections are recovered in every sector. At 1.5 e/s recovery is 9/9, 8/9, and 9/9 in Sectors 19, 59, and 73. At 0.8 e/s recovery falls to 6/9, 3/9, and 1/9. Thus the blind scan is reliable for moderately bright moving sources in these residual fields but incomplete near the faint end; the exact flux scale is not yet a calibrated TESS magnitude. Raw-frame end-to-end injection through the Gaia/ePSF fit remains future work. See `injection-metrics-s*.json`.

## Guided benchmark

The original temporal-subtraction pilot was inconclusive. The newer Gaia forward-model pilot is much more sensitive to injected paper-like sources and produces its highest guided peak at the reconstructed target pixel, but local MAD units are not calibrated detection significance.

## What changed

The first pilot used only temporal median subtraction. It did not convincingly separate the guided signal from the stationary control. The current pilot instead uses [TGLC](https://github.com/TeHanHunter/TESS_Gaia_Light_Curve) 0.8.1 to forward-model Gaia DR3 sources in the SPOC cutout with an effective PSF and smooth background, subtracts that static-sky model from each three-hour bin, rejects bins whose fitted constant background is a 3-MAD outlier, and then applies the same temporal donut, spatial cleaning, matched filtering, and shift-and-stack comparison.

This is closer to the TNO survey method described by [Han et al.](https://arxiv.org/abs/2611.18452v1), but important differences remain:

- the paper used TICA full-frame images; this pilot uses the smaller public SPOC TESScut because TICA cutouts are no longer generated by MAST;
- the target track is reconstructed from published figure markers, not the authors' fitted ephemeris or posterior;
- scan and fixed-trial scores remain field-position median/MAD units, not the paper's calibrated random-path/local S/N or false-alarm probabilities;
- injections currently reuse the fitted static-sky model rather than refitting the Gaia model after each injected source;
- the curved blind scan uses quadratic circular-orbit/parallax interpolation rather than exact orbital path integration and is benchmark-scale rather than all-sky;
- the two-body posterior includes Lambert linking and retarded light time, but not spacecraft-specific TESS ephemerides or a full image-likelihood posterior; the long-arc ZTF scan still uses integer-pixel shifts and remains artifact-limited.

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

For the archival validation, first run `ztf_validate.py` with the three Sector 19/59/73 `--epoch LABEL FITS METRICS` triples, `--group-days 14`, `--jd-max 2458880.0`, `--max-seeing 99`, and `--min-maglimit 0`. That command queries IRSA, downloads the small public difference-image cutouts into a local cache, and writes `ztf-stacks.npz`. Then run `ztf_orbit_refine.py ztf-validation-14d-all/ztf-stacks.npz`. The posterior scan can be repeated with `ztf_posterior_scan.py --stacks ztf-validation-wide-all/ztf-stacks.npz --validation-metrics ztf-validation-wide-all/ztf-validation-metrics.json --groups 0 1`. Pan-STARRS validation is reproduced with `ps1_validate.py`; it caches small catalog cones in `ps1-cache/`, which is not committed. FITS cutouts, `.npz` cubes, and catalog CSV caches are local data products and are not committed.

The versioned [data](../../catalogs/data/mast-tess-s19-c1-d4-79-39--1.json), [method](../../catalogs/methods/guided-shift-stack--2.json), and [hypothesis](../../catalogs/hypotheses/tno2-sector19-guided--1.json) are in the project catalogs. The next experiment should expand the curved-scan chain-level control budget, implement exact rather than quadratic/interpolated curved paths, add spacecraft-specific observer states to the orbit fit, use subpixel ZTF shift-and-stack with stronger artifact masking, perform formal displaced-control/false-match calibration for the Pan-STARRS pair population, and sample the orbit posterior under the planetary-perturbed force model before claiming the complete Claude/Han evidence standard.
