# TESS TNO-2 reproduction pilot

**Current result: GPU Gaussian matched-filter curve-aware recovery of the same moving candidate in three TESS epochs, cross-epoch linking with an exhaustive 8000-combination control diagnostic, raw-frame injection calibration, a planetary-perturbed Cartesian posterior using correlated image-level position/rate measurements, and independent-image ZTF/Pan-STARRS archival validation, including multi-season posterior-orbit ZTF recovery (robust in 2021/2024, positive but less uniform in 2022, marginal in 2020, and inconclusive in 2023); still benchmark-scale rather than a completed all-sky discovery survey.** The scan does not use the published track for selection; that track is evaluated only afterward as benchmark truth. The strongest current evidence is: scan candidates pass six-segment consistency in all three sectors; the correct chain is selected without benchmark truth with no exceedance in any of the 8000 exhaustive independent combinations of the per-sector chain controls; posterior-guided ZTF stacks give combined z = 11.98 versus a displaced-control maximum z = 4.28, all four night-disjoint chronological/odd-even halves of the 71-exposure archive independently exceed their scan controls, and all 62 combined leave-one-whole-night-out scans remain above control; seasonal evidence is robust in 2021 and 2024, positive but less uniform in 2022, marginal in 2020, and inconclusive in 2023; Pan-STARRS yields two hour-scale multi-point moving tracks with sub-arcsecond leave-one-night-out predictions. The 2023 ZTF season remains an important inconclusive/systematics-limited caveat despite injection-tested sensitivity. This reproduces much of the Claude/Han detection, linking, orbit, injection, and independent archival evidence chain, but not the executed all-sky survey, exact non-Gaussian image likelihood, formal global false-alarm budget, or access-blocked Subaru confirmation.

## Second-round validation additions

### Gaussian matched-filter scan and single-sector false alarms

The scan now evaluates the inverse-variance Gaussian matched filter (sigma = 0.8 px) on the GPU. The dense position-velocity cube is normalized first by the velocity scatter at each position and then by the spatial scatter of each velocity field. In the small 85 x 85 benchmark cutouts the benchmark-matching candidate has normalized rank/z of 2/6.36 (Sector 19), 1/8.23 (Sector 59), and 10/5.08 (Sector 73), with post-selection position errors of 0.45, 0.97, and 0.33 px. The target passes the six-segment consistency cuts in every sector (chi2/dof 1.56, 0.87, and 2.38; strongest-segment-retained fractions 0.82, 0.88, and 0.73). See `matched-filter-scan-metrics-s*.json`.

Exhaustive circular-time-shift GPU ensembles (164, 157, and 107 nonzero shifts) confirm the paper's warning that single-sector scan peaks are not a discovery statistic. Maximum shifted-control normalized z values are 9.19, 10.37, and 8.54; many controls exceed the target thresholds. Applying the segment-consistency cuts removes all Sector 59 controls but still leaves 11 threshold-level controls in Sector 19 and 9 in Sector 73. These shifted controls are not independent noise trials and can retain artifact, asteroid, or imperfectly aligned target flux, so they are conservative diagnostics rather than a formal false-alarm distribution. Either way, single-sector consistency is insufficient and the cross-sector Lambert/orbit chain remains the decisive false-alarm test. See `false-alarm-ensemble-exhaustive-s*.json`.

### Raw-frame curve-aware injection recovery

Injections now enter the raw binned TESS flux as pixel-integrated Gaussians following the same inverse-distance-scaled spacecraft-parallax curved paths used by the scan, before static-model subtraction and temporal cleaning. The static Gaia/ePSF coefficients are frozen from the null fit, which is the remaining approximation. Recovery is nearly complete at 1.5 and 3.0 e/s but poor at 0.8 e/s:

| Flux (e/s) | Sector 19 | Sector 59 | Sector 73 |
| ---: | ---: | ---: | ---: |
| 0.8 | 3/9 | 2/9 | 0/9 |
| 1.5 | 9/9 | 8/9 | 8/9 |
| 3.0 | 9/9 | 9/9 | 9/9 |

See `curve-injection-metrics-s*.json`.

### Expanded archive false-match controls and ZTF sensitivity

The Pan-STARRS nearby-field control budget is expanded to 128 trials (16 directions at 180, 300, 420, and 540 arcsec on each strong validation night). No control produced either an accepted moving pair or a well-sampled hour-scale track, giving a one-sided strong-track rate below 1/129 = 0.00775. See `ps1-false-match-expanded-metrics.json`.

For the sparse later 2019/2020 ZTF groups, strong-residual masking, local noise maps, and static-sky-aligned artifact masks were added. Real-data scans now show only a marginal posterior-dependent excess (best z = 4.91 versus scan-control maximum z = 4.58; the a priori least-squares orbit remains below control at z = 3.56), so these groups are still not counted as robust independent positive evidence. Injections on a constant-displaced copy of the orbit, after blanking the physical candidate track, recover moving sources at 0.5x and 1.0x reference flux (z = 7.32 and 13.14 versus control maxima near 4.60), while 0.1x and 0.25x are not recovered (z = 3.29 and 4.16). Thus the sparse-group marginal/uncertain result cannot be dismissed merely as insufficient pipeline sensitivity near the measured November flux, although the small number of exposures and subtraction artifacts still limit its interpretation. See `ztf-injection-later-localnoise-metrics.json`.

### All-sky GPU scaling and Subaru access audit

The benchmark scan evaluates about 54.5 million position-velocity trials per 85 x 85 cutout in roughly 1.1-1.3 s on the local T4. Extrapolating the same spatial density to full 2048 px TESS CCDs gives about 47.3 billion trials per CCD-sector and 27.1 trillion position-velocity trials over the paper-scale 572 CCD-sector survey. The scan-only estimate is about 215 h (9.0 days) on one T4, versus the paper's quoted 14.3 h on an H200; full frames require spatial tiling because the dense cube cannot fit in GPU memory. This is a trials/scaling estimate, not a completed all-sky search. See `survey-scaling-metrics.json`.

The reported Subaru/HSC confirmation could not be independently reproduced because the needed 2019 exposure is not publicly reachable from this environment: CADC's SUBARU/HSC mirror ends at MJD 57541 (2016), SMOKA refuses HTTPS connections, and the HSC PDR3 DAS endpoint returns 401 account authorization. This access audit is recorded in `subaru-archive-access-metrics.json`; no Subaru validation is claimed.

A separate public IGAPS/INT audit finds exact moving-prediction coverage in only six frames, all in a single 2014-08-30 sequence; four usable uniformly calibrated A++ frames are two r_u and two g exposures. A posterior-offset forced-photometry diagnostic does not produce a consistent detection across the duplicate exposures: the maximum matched-position minimum z is 1.20 for the r pair and 1.05 for the g pair. This is not a calibrated moving-object search and is not evidence against the object, but it means the public INT/IGAPS leg is not counted as validation here. Static reference coverage exists at that 2014 sky position, yet a robust crowded-field subtraction validation remains unimplemented. See `igaps-archive-audit-metrics.json`.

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

This is independent archival validation of the blind TESS chain, but it uses 22 November 2019 exposures rather than the paper's full 38-exposure November–January stack. Posterior-guided subpixel scanning of the wider 2019/2020 season and of the 2020–2024 opposition windows is discussed below; the sparse late-2019/early-2020 groups remain marginal/uncertain and are not counted as robust confirmation.

## Exact-spacecraft curve-aware blind scan and chain false alarm

The current scan uses JPL Horizons vector ephemerides for the TESS spacecraft (NAIF id −95), interpolated with cubic Hermite segments. At each trial velocity the apparent speed still selects a circular-opposition distance, but the scan path is now the tabulated nonlinear spacecraft-parallax path scaled by inverse distance rather than a sector-wide quadratic approximation. The remaining nonlinear path residuals are substantial (RMS 0.37–0.41 px, maximum up to 1.79 px in these cutouts). The search remains a small-cutout benchmark, not the paper's all-sky GPU survey or full image-likelihood sampler. See `tess_ephemeris.py` and `blind-curve-metrics-exact-s*.json`.

The benchmark-matching candidate passes the six-segment flux-consistency and strongest-segment-removal cuts in every sector. Approximate random-path/local calibration is now computed at the fixed candidate path, but it is still not the paper's Gaussian matched-filter random-path S/N:

| Epoch | Cluster rank | Scan z | Fixed forward | Fixed reversed | Random-path score | Local score | Approx. combined | Segment χ²/dof | Without strongest |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Sector 19 | 3 | 5.21 | 5.58 | 1.03 | 6.12 | 5.14 | 5.17 | 1.05 | 0.671 |
| Sector 59 | 7 | 5.58 | 6.34 | 0.45 | 7.29 | 5.90 | 6.12 | 0.84 | 0.857 |
| Sector 73 | 3 | 5.18 | 4.66 | coverage-limited | 4.27 | 4.99 | 4.01 | 1.64 | 0.704 |

Single-epoch maxima remain artifact/asteroid contaminated, as in the paper, so the chain test is essential. Linking the consistency-vetted candidates without benchmark truth selects exactly the benchmark-matching chain (ranks 3/7/3) as the best physical chain, with χ² = 46.27 and first-order distance 56.68 AU; the next physical chain has χ² = 813.36. Twenty synchronized scrambled-time control chains have minimum/median/maximum χ² = 314.29/537.78/1485.54, with none near the observed chain. Exhaustively mixing the 20 per-sector control sets in all 20³ = 8000 independent chain combinations enlarges the effective control budget: the minimum/median/maximum control-chain χ² is 114.48/587.72/1836.40 and none reaches 46.27. The exact conditional control-ensemble exceedance rate is therefore 0/8000. This is much stronger than the earlier 1000-trial bootstrap diagnostic, but it is not a fresh-scramble false-alarm upper bound because those 8000 combinations reuse only 20 correlated control realizations per sector; it remains a benchmark-scale diagnostic rather than a formal all-sky false-alarm probability. See `link-curve-metrics-exact.json` and `curve-chain-false-alarm-exact-metrics.json`.

## Planetary Cartesian orbit posterior

The orbit fit no longer relies on a two-body Lambert velocity during optimization or sampling. TESS observations carry exact spacecraft observer states, ground observations carry topocentric observer states, and every Cartesian posterior sample is propagated with retarded light time under the same major-planet force model used in the likelihood. The TESS-only planetary least-squares fit has chi2 = 0.951 and elements a = 62.61 AU, e = 0.4479, i = 16.402 deg, q = 34.57 AU. Because only three compressed TESS epochs constrain it, the corresponding posterior remains broad and correlated; it is used mainly as the archival-search prior, not as the final orbit.

The second-round joint fit now uses image-level TESS measurements. For each sector, the GPU evaluates the Gaussian matched-filter score on a four-dimensional position/rate design, iteratively recenters when the peak leaves the first design, fits the local quadratic curvature, adds the endpoint rate of the nonlinear observer-parallax path to the linear trial rate, and propagates the resulting correlated position/mean-motion covariance to sky coordinates. Because retained TESS frames do not straddle each reference epoch evenly, the orbit model finite-differences mean motion over the same asymmetric frame endpoints rather than an inconsistently centered symmetric window. This is not the full non-Gaussian image likelihood, but it does capture the shared position-rate error structure that compressed scalar astrometry discarded. The joint TESS+PS1 planetary least-squares fit has chi2 = 8.94 on 18 dof (reduced chi2 = 0.50) and elements a = 62.124 AU, e = 0.44765, i = 16.40849 deg, q = 34.314 AU. After review corrections the largest whitened residuals are about 1.2 sigma; the low reduced chi2 indicates conservative covariances, so the covariance should still be read as a local statistical approximation rather than a complete systematic-error model.

The corresponding posterior uses 16 walkers, 10400 retained samples, and mean acceptance 0.492. Its medians and central 68% intervals are a = 62.141 (+0.075/-0.097) AU, e = 0.447686 (+0.000450/-0.000342), i = 16.408484 deg (+0.000280/-0.000294), q = 34.316 (+0.037/-0.039) AU, and heliocentric distance r = 61.087 (+0.017/-0.022) AU at the 2010 state epoch. Temporal-half medians in a differ by only about 0.002 AU in this run, but the posterior is still a local Gaussian-covariance approximation rather than a formally complete paper covariance. Leave-one-independent-ground-night-out residuals are 0.47-0.58 arcsec (median 0.526 arcsec). See `image-measurement-s*.json`, `ps1-validation-imagelevel-metrics.json`, `orbit-state-posterior-joint-imagelevel.json`, and `ps1-orbit-validation-imagelevel-metrics.json`.

## Posterior-guided ZTF scan

The ZTF scan now uses subpixel bilinear shifts, spatially varying local inverse-variance weighting, per-frame strong-residual masks, spatially varying local noise maps, and static-artifact masks computed by pairwise comparison of exposures shifted into each other's static-sky frames; once a sky position recurs significantly in enough exposures, weaker copies at that position are masked in every overlapping exposure. Images from different CCDs/quadrants are resampled into a common tangent-plane orientation before stacking because their small rotations are non-negligible, and RA offsets use the tangent-plane \(\cos\delta\) scaling. With the image-level joint TESS+PS1 posterior, the 22-exposure November scan is positive: the best posterior orbit has z = 15.34 at peak offset (1.5, 0.5) px and center z = 10.77, versus a maximum z = 4.22 over the displaced-control/posterior family. All 41 posterior/least-squares states exceed that conservative family maximum, with median target z = 13.83. Earlier frozen-orbit group-split validation also remains supporting evidence because the two November chunks were positive independently. See `ztf-posterior-scan-imagelevel-nov-metrics.json` and `ztf-posterior-scan-exact-groups-metrics.json`.

The sparse late-2019/early-2020 groups still do **not** independently confirm the source: their best target z = 4.91 is only marginally above the displaced-control maximum z = 4.58, while the least-squares orbit remains below control. Candidate-blanked constant-displaced injections at 0.5x reference flux and above are recovered in the same cubes (0.25x is not), so this marginal/uncertain result is not merely a complete sensitivity failure at the measured November flux scale, but it is still a small sparse subset rather than a clean full-season validation. See `ztf-posterior-scan-imagelevel-later-metrics.json` and `ztf-injection-later-localnoise-metrics.json`.

The archive validation is now extended to five independent ZTF opposition windows. For each window the query selects the best-quality zr exposure available on each distinct night, photometrically scales images to zero point 26, recenters cutouts on the least-squares posterior prediction, resamples them to the common tangent frame, and scans 40 posterior samples plus the least-squares orbit. Stacks use spatially varying local inverse-variance weights so subtraction-artifact regions are downweighted; this is an empirical approximation because shifted inverse-variance maps are interpolated rather than exactly propagated. This gives 71 exposures across 2020–2024:

| ZTF window | Exposures | Best state | Scan z | Scan-control max | Least-squares z | LS center z | LS control max |
| --- | ---: | --- | ---: | ---: | ---: | ---: | ---: |
| 2020 | 18 | posterior_34 | 4.99 | 4.82 | 4.12 | 3.75 | 4.60 |
| 2021 | 5 | posterior_13 | 8.20 | 3.94 | 7.91 | 0.01 | 3.59 |
| 2022 | 10 | posterior_26 | 6.40 | 5.78 | 5.26 | 5.23 | 4.00 |
| 2023 | 13 | posterior_13 | 5.55 | 6.33 | 4.53 | 3.12 | 4.11 |
| 2024 | 25 | posterior_5 | 8.99 | 4.66 | 7.44 | 3.90 | 3.89 |
| combined | 71 | posterior_26 | 11.98 | 4.28 | 9.56 | 7.69 | 3.95 |

The scan is positive in 2020, 2021, 2022, and 2024, but the strength is not uniform: 2020 is marginal and posterior-dependent (only 1 of 41 orbit states exceeds the conservative family maximum), whereas 38/41 pass in 2021, 9/41 in 2022, and 38/41 in 2024. The invariant least-squares orbit, which is not selected using these ZTF pixels, is positive relative to its own displaced controls in 2021, 2022, 2024, and the combined archive, but not independently in marginal 2020. It gives combined z = 9.56 and center z = 7.69, still above the conservative all-family scan-control maximum z = 4.28. The combined positive result is broad rather than a single cherry-picked posterior sample: 40 of 41 orbit states exceed the all-family control maximum and the median target z = 9.92. Persistence is also strong after keeping repeat exposures on the same night together: all four night-disjoint halves of the full 71-exposure archive independently exceed their conservative scan controls (first/second chronological z = 7.65/8.77 versus 4.96/4.76 with 31/40 exposures; odd/even z = 8.79/9.02 versus 4.28/5.18 with 34/37 exposures). The invariant least-squares orbit also exceeds its own control in all four subsets (z = 6.36, 8.07, 7.59, and 6.47 versus 3.71, 4.16, 3.57, and 5.18), so the combined signal is not carried by one half of the archive or by an arbitrary posterior sample. The stricter leave-one-whole-night-out test rescans the invariant least-squares orbit after omitting each whole night; across the combined 62-night archive all 62 omissions remain above their own controls (minimum target z = 8.99, minimum target-control margin z = 5.01). Per window, 2021 and 2024 pass every omission (5/5 and 17/17, minimum margins 2.12 and 2.56), 2022 passes 8/10 with two marginal failures (margins -0.05 and -0.33), 2023 passes 9/12 but fails when early November nights are omitted, and marginal 2020 passes only 1/18. Thus the combined archive is strongly persistent, 2021 and 2024 are clean independent windows, 2022 is positive but less uniformly robust, 2020 is fragile, and 2023 remains systematics-limited. These z values are empirical scan statistics, not calibrated global false-alarm probabilities. See `ztf-extended-scan-20*-metrics.json`, `ztf-extended-scan-20*-subsets-metrics.json`, `ztf-extended-scan-20*-loo-metrics.json`, `ztf-extended-scan-all-subsets-metrics.json`, and `ztf-extended-scan-all-loo-metrics.json`.

Candidate-blanked displaced-track injections show that the seasonal differences are not simple sensitivity failures. At 0.25x reference flux the exact injected least-squares track already exceeds its control family in 2020, 2022, and 2024 (z = 8.14, 14.20, and 4.01 versus 4.68, 8.91, and 3.37); 2021 requires 1.0x in its five-exposure season (z = 7.62 versus 3.67), and 2023 passes at 0.5x (z = 10.26 versus 6.56) but not at 0.25x. Thus the fragile 2020 result and nonuniform 2023 result are not explained by a complete lack of sensitivity at reference-like flux, while the high 2022 injected-control floor z = 8.91 helps explain why that season is less uniformly robust. The strict 1.0x 2020 localization peak is shifted to (3.5, -0.5) px, but the exact injected state remains strongly detected (z = 24.07 versus control z = 4.68), so the exact-track statistic is the relevant sensitivity diagnostic. See `ztf-extended-injection-20*-metrics.json`.

Fixed-orbit preprocessing ablations test whether these conclusions depend on the empirical weighting/masking choices. The combined archive remains above control in all four configurations: baseline local inverse variance margin z = 5.61, scalar inverse variance 3.94, no artifact mask 8.42, and stricter static-artifact masking 5.48. In particular, the unmasked combined target reaches z = 13.06 versus control z = 4.64, so the artifact masks are not manufacturing the combined signal. The 2021 and 2024 windows remain positive in all four configurations. The 2022 target statistic persists at similar amplitude, but the no-mask stress test has a control floor z = 12.40, showing that artifact rejection is necessary there rather than providing an independent validation. The 2023 window is explicitly weighting/systematics dependent: its fixed-orbit margin is only 0.43 in the baseline, 0.16 with stricter masking, -1.98 with scalar inverse variance, and 2.03 without artifact masks. The 2020 window remains fragile. These ablations are stress diagnostics, not independent evidence, but they strengthen the combined-archive conclusion while confirming the season-level caveats. See `ztf-extended-ablation-metrics.json`.

![Fixed-orbit ZTF moving-frame stacks by opposition season](ztf-extended-least-squares-panel.png)

The panels are central moving-frame diagnostics for the invariant least-squares orbit, not photometric measurements. Positive seasons show a compact or mildly elongated central excess; residual elongation and small offsets are part of the remaining local-orbit/systematic uncertainty. The 2023 panel also shows a weak elongated central excess, but it is noisier and does not pass the conservative full-scan control family.

The 2023 window is best described as inconclusive and systematics-limited rather than cleanly negative: its full-scan best z = 5.55 is below the conservative scan-control maximum z = 6.33, while the invariant least-squares orbit has z = 4.53 and center z = 3.12, only slightly above its own displaced-control maximum z = 4.11; 19 of 41 orbit states exceed their own displaced controls. Sensitivity at reference-like flux is not the limiting factor in this diagnostic: candidate-blanked constant-displaced injections recover 0.5x and 1.0x reference-flux sources with z = 10.26 and 21.22 versus control maxima near 6.56, while 0.25x is not recovered (z = 5.29). Night-disjoint subsets remain internally inconsistent (first/odd pass at z = 9.28/5.38 versus 3.98/4.14, while second/even do not pass at z = 3.41/3.77 versus 7.45/5.59), and the small subsets have high control variance. Possible causes include reference-image subtraction systematics, unmodeled local artifacts, the mixed field/CCD pointings in the January exposures, flux calibration errors, or posterior/systematic errors not captured by the scan family; the data do not currently distinguish those explanations. Leave-one-night-out scans pass in 9 of 12 cases, but the three failures occur when early November nights are omitted, so the apparent signal is concentrated rather than uniform across the window. We therefore count 2021 and 2024 as robust positive multi-season ZTF evidence and 2022 as positive but less uniformly robust; 2020 remains marginal supportive evidence, and we explicitly do not claim a uniformly consistent detection in every ZTF season. See `ztf-extended-injection-2023-metrics.json` and `ztf-extended-scan-2023-loo-metrics.json`.

## Posterior-guided Pan-STARRS validation

The Pan-STARRS search does not use published TNO-2 positions. It propagates the TESS-only planetary posterior least-squares orbit to the 2010 opposition season, queries a broad pre-opposition cone, and searches within-night pairs for non-recurring sources moving in the posterior direction at the posterior rate. The selected 2010 Nov 17 anchor pair has mean i magnitude 21.12, direction dot product 0.9999, rate ratio 0.922, and a 24.2 arcsec offset from that TESS-only prediction. The anchor is then combined with the exact TESS spacecraft-frame astrometry, and the resulting orbit is used to query later PS1 cones.

The crowded field still yields several isolated moving pairs, so pair-only nights are not used in the orbit fit. The two hour-scale multi-point tracks are:

| PS1 night | Detections | Filter sequence | Mean magnitude | Pre-refit orbit residual | Direction match | Rate ratio | Linear RMS |
| --- | ---: | --- | ---: | ---: | ---: | ---: | ---: |
| 2013 Nov 28 | 3 | ggr | 21.62 | 7.21 arcsec | 0.99993 | 1.045 | 0.110 arcsec over 75 min |
| 2014 Dec 3 | 3 | iii | 20.91 | 9.51 arcsec | 0.99995 | 0.889 | 0.052 arcsec over 50 min |

Together with the 2010 anchor pair, these give eight moving-source positions on three nights. The final image-level Cartesian planetary fit using exact TESS observer states, correlated TESS position/rate covariance, and topocentric Haleakala observer states has chi2 = 8.94 on 18 dof and elements a = 62.124 AU, e = 0.44765, i = 16.40849 deg, q = 34.314 AU, close to the published TNO-2 values (a = 62.645 AU, e = 0.4511, i = 16.400 deg, q = 34.39 AU). The reduced chi2 of 0.50 means the covariance is conservative, but it is still not a complete systematic-error model.

False-match calibration is now explicit. For each strong validation night, the same moving-pair/track search was repeated in 128 nearby cones (16 directions at 180, 300, 420, and 540 arcsec), with the predicted orbit position shifted by the same amount. None of the 128 nearby-field trials produced either an accepted pair or a well-sampled hour-scale track; the one-sided empirical strong-track rate is below 1/129 = 0.00775. This does not rule out all main-belt contamination, but it shows that the precise hour-scale multi-point tracks are not common chance associations in the same crowded field. See `ps1-false-match-expanded-metrics.json`.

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
- sparse late-2019/early-2020 ZTF groups remain marginal/uncertain even though candidate-blanked constant-displaced injections at 0.5x reference flux and above are recoverable, and the 2023 opposition window is an unresolved injection-sensitive inconclusive/systematics-limited season; neither is counted as robust positive evidence.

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
4. Run `blind_curve_false_alarm.py`, `link_epochs.py`, and `chain_false_alarm.py --exhaustive-bootstrap --workers 8` to regenerate the cross-epoch chain and exhaustive combination controls. Run `false_alarm_ensemble.py --all-shifts` for the exhaustive circular-time-shift GPU scan ensembles.
5. Run `image_likelihood_measurement.py` for each sector, then `build_image_level_inputs.py` to create `tess-image-level-observations.json` with TESS spacecraft observer states.
6. Run `ztf_validate.py` with the three Sector 19/59/73 `--epoch LABEL FITS METRICS` triples, `--group-days 14`, `--jd-max 2458880.0`, `--max-seeing 99`, `--min-maglimit 0`, and `--min-exposures-per-group 2`. That command queries IRSA, downloads small public difference-image cutouts into a local cache, and writes `ztf-stacks.npz`. Then run `ztf_orbit_refine.py ztf-validation-14d-all/ztf-stacks.npz` for the legacy independent November validation.
7. Run `ps1_validate.py --posterior orbit-state-posterior-exact-final.json --tess-observations-json tess-image-level-observations.json --out ps1-validation-imagelevel-metrics.json`, then `ps1_false_match.py` with the expanded offset grid and `ps1_orbit_validation.py --validation ps1-validation-imagelevel-metrics.json`.
8. Run `joint_state_posterior.py --validation ps1-validation-imagelevel-metrics.json --out orbit-state-posterior-joint-imagelevel.json --workers 8 --position-half-width-au 0.03 --velocity-half-width-au-day 2e-5`.
9. Run `ztf_posterior_scan.py --stacks ztf-validation-14d-all/ztf-stacks.npz --posterior orbit-state-posterior-joint-imagelevel.json --samples 40 --workers 6 --local-inverse-variance` separately for November groups `0 1` and later groups `2 3 4 5 6`; run `ztf_injection_recovery.py --posterior orbit-state-posterior-joint-imagelevel.json --local-noise-size 11 --local-inverse-variance` for the later-group sensitivity diagnostic.
10. Run `ztf_extended_archive.py --seasons 2020 2021 2022 2023 2024 --metadata-size-deg 1.5` to build the multi-season ZTF cubes, then run `ztf_posterior_scan.py --samples 40 --workers 6 --local-inverse-variance` for each season and all seasons. Run `ztf_subset_validation.py --samples 40 --workers 6 --local-inverse-variance` for night-disjoint subset tests and `ztf_subset_validation.py --leave-one-night-out --workers 4 --local-inverse-variance` for fixed-orbit leave-one-night-out tests, in each case per season and for the combined archive. Run `ztf_injection_recovery.py --groups YEAR --local-noise-size 11 --local-inverse-variance` for each opposition season's sensitivity diagnostic, and `ztf_ablation_validation.py --workers 8` for the fixed-orbit preprocessing ablations.
11. Run `survey_scaling.py --chain-metrics curve-chain-false-alarm-exact-metrics.json`, `subaru_archive_probe.py`, `igaps_archive_probe.py`, and `paper_level_summary.py` for the scaling/access audits and compact aggregate metrics.

FITS cutouts, `.npz` cubes, ephemeris files, and catalog CSV caches are local data products and are not committed.

The versioned [data](../../catalogs/data/mast-tess-s19-c1-d4-79-39--1.json), [method](../../catalogs/methods/gaussian-matched-filter-scan--1.json), [archival-validation method](../../catalogs/methods/posterior-guided-archival-validation--3.json), and [hypothesis](../../catalogs/hypotheses/tno2-sector19-guided--3.json) are in the project catalogs. The main remaining gaps before claiming the complete Claude/Han evidence standard are an executed full-frame/all-sky GPU survey, an exact non-Gaussian image-level likelihood and systematic-error calibration, a formal global false-alarm budget rather than bootstrap/scaling diagnostics, resolution of the 2023 ZTF inconsistency, a robust static-source-subtracted INT/IGAPS validation, and access to the reported Subaru/HSC exposure.
