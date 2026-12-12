# Architecture-review fixes and evidence impact

This document records what was changed after `docs/architecture-review.md`, what was deliberately not changed, and how the changes affected the numerical evidence. It is a fix/validation report, not a rewrite of the full architecture review.

## Implemented fixes

### P0: blind-chain measurement lineage

- `image_likelihood_measurement.py` now selects the exact scan candidate already chosen by the blind production chain. Benchmark truth is optional post-hoc scoring through `--benchmark-truth-selected` / `--benchmark-truth-score`, not a production selector.
- `curve_refine.py` follows the same production-chain candidate contract. Its `--rank` argument is retained only as an explicitly legacy/manual override.
- TESS measurement JSON artifacts record `candidate_lineage`; `build_image_level_inputs.py` carries that metadata into orbit inputs, and posterior/validation artifacts carry schema versions and input hashes.
- The regenerated lineage-valid measurements are unchanged for s19 and s73. The s59 seed moved by 2.843 arcsec (2.569 east, 1.218 north in tangent components) because the old truth-selected seed did not coincide with the blind production-chain candidate.

### P0: truth separation

- `matched_filter_scan.py` no longer imports or evaluates benchmark truth and no longer writes truth keys into production scan artifacts.
- `scan_truth_scoring.py` is a separate frozen post-selection sidecar. It scores stored scan candidates using FITS time/WCS plus frozen rejection indices, avoiding mutable residual-cache state.
- `production_chain_validation.py` writes a truth-free canonical artifact; benchmark annotation is optional and written to `production-chain-benchmark-diagnostics.json`.
- Legacy non-production `blind_search.py` / `blind_curve_search.py` artifacts still contain truth for historical comparison; they are not the production evidence path.

### Correctness fixes

- PS1 validation now wraps RA differences across 0/360 deg, unwraps RA series before linear fitting, uses a wrap-aware mean for pair centers, and applies the same wrap-aware distance in track growing.
- Legacy ZTF validation now groups repeated exposures by Palomar observing night with a daytime UTC boundary rather than integer JD.
- ZTF `obsjd` is treated as UTC for metadata windows/night grouping and converted to TDB for ephemeris evaluation. Regenerated archive/scan artifacts record both scales and input manifests.
- CPU/GPU equivalence regression now covers a small curved-path production-like cube, not only tiny linear algebra examples.
- Scan/archive/subset/injection/cross-filter/coverage artifacts now include schema versions, time-scale declarations, and SHA256 input manifests.
- `run_lineage_downstream.py` is the replayable downstream driver. It regenerates archives, scans, persistence/injection/cross-filter checks, PS1/IGAPS/MPEC diagnostics, independent-chain convergence, manifests, and the lineage audit in dependency order; artifact paths are resolved relative to the experiment directory so replay does not depend on the caller cwd.
- IGAPS catalog and population-control census cones are pinned to the same canonical center. The moving posterior prediction is used for association and for the nearest-neighbor chance-alignment radius, while the fixed cone is used only for byte-reproducible HTTP catalog caching when the prediction is inside it.
- `lineage_audit.py` now compares the actual downstream astrometry/covariance inputs against each measurement artifact and exits nonzero when any lineage check fails. `false_alarm_ensemble.py` can consume truth sidecars even without a legacy scan-metrics file, and independent-chain convergence metrics can be written without a production-reference posterior rather than crashing after the chains finish.

## Numerical impact of the lineage correction

The s59 measurement correction is small astrometrically but not negligible for a strict evidence chain.

- Extended PS1 least-squares refit: chi2 = 36.161 on 38 dof; a = 62.671987 AU, e = 0.448311, i = 16.409002 deg.
- Strong-track-only refit: chi2 = 24.832 on 34 dof; a = 62.671200 AU.
- Lineage-corrected production posterior: 73,600 post-burn samples, acceptance 0.5194, median a = 62.670420 AU, e = 0.448305, i = 16.409006 deg, q = 34.575120 AU, r = 61.210933 AU.
- Pre/post-lineage least-squares ephemerides differ by at most about 0.015 arcsec at the actual input/observation epochs. Extrapolated differences grow away from the arc: about 0.56 arcsec in the 2025 window and 1.14 arcsec in the 2026 window, so downstream archival scans were regenerated rather than assumed unchanged.

## Independent-chain posterior validation

The lineage-corrected posterior was revalidated with eight independently seeded, overdispersed single-state independence-Metropolis chains (2,000 steps per chain, 500 burn-in; 12,000 post-burn samples). The run passes strict formal diagnostics: maximum reference split-Rhat 1.00179, minimum effective sample size 6,327, reliable autocorrelation estimates, and mean acceptance 0.641. Posterior medians remain stable: the largest orbital-element median shift is 0.094x the reference sigma68 (semimajor axis; absolute shift 0.0021 AU), sigma68 width ratios span about 0.96--1.04, independent-chain semimajor-axis medians span 0.0034 AU, and the maximum Cartesian correlation-matrix difference is 0.020. Thus the production posterior used downstream is not materially shifted by independent-chain sampling.

## Regenerated downstream evidence

### ZTF scans under the lineage-corrected posterior

| dataset | best state | best z | scan-control max | posterior states above scan control | least-squares z | LS peak |
| --- | --- | ---: | ---: | ---: | ---: | --- |
| 2023 zr | posterior_113 | 8.769 | 6.952 | 159/160 | 8.665 | (-1.5,+0.5) |
| 2023 zg | posterior_45 | 7.258 | 9.005 | 0/160 | 7.076 | (-1.5,+0.5) |
| 2020-2024 zr | posterior_1 | 21.056 | 3.897 | 40/40 | 19.646 | (-1.5,+0.5) |
| 2025 zr | posterior_31 | 7.695 | 4.383 | 40/40 | 7.632 | (-2.5,+1.5) |
| 2025 zg | posterior_11 | 5.724 | 3.675 | 39/40 | 5.592 | (-2.5,+0.5) |
| 2026 primary zr | posterior_74 | 10.312 | 4.550 | 151/160 | 10.199 | (-2.5,+0.5) |
| 2026 nightly zr | least_squares | 9.920 | 4.928 | 151/160 | 9.920 | (-2.5,+0.5) |
| 2026 scalar-noise zr | posterior_74 | 9.891 | 4.367 | 151/160 | 9.860 | (-2.5,+0.5) |
| 2026 no-mask zr | posterior_74 | 10.907 | 4.402 | 151/160 | 10.432 | (-2.5,+0.5) |

The 2023 zr result remains positive, but the conservative scan-family control is higher than in the pre-lineage run (6.95 rather than 6.15), so the family margin is narrower. The 2023 zg scan remains negative under its conservative scan family.

### Persistence, fixed-position cross-filter, and injection checks

- 2023 zr: all 12 leave-one-whole-night-out scans remain above control; minimum target z = 7.493 and minimum margin z = 1.993. First-half and odd-night subsets pass, while second-half/even-night subsets are narrow misses under their own controls.
- 2026 nightly zr: all 11 leave-one-local-night-out scans pass; minimum target z = 8.178 and minimum margin z = 3.866.
- 2026 primary zr: one of four sparse leave-one-night-out tests fails (night 2461269 margin -1.81), so the four-exposure primary archive is not uniform; the eleven-night sensitivity archive is the stronger persistence test.
- 2023 zg at the fixed zr position (-1.5,+0.5): z = 6.061 versus center-control maximum z = 2.715, margin +3.346, with all 7 shared-date omission tests positive.
- 2025 zg at the fixed zr position (-2.5,+1.5): z = 3.061 versus center-control maximum z = 1.895, margin +1.166, with 5/6 shared-date omission tests positive; the 2025-12-22 omission is negative.
- 2025 zr: all 6 leave-one-night-out scans pass (minimum margin z = 2.048); sparse scan-family subsets pass in first-half/second-half/odd nights and narrowly miss even nights, while the invariant least-squares orbit passes all four.
- 2025 zg: all 6 leave-one-night-out scans pass, but the minimum margin is only z = 0.346; sparse subsets remain mixed and the large even-night peak is offset several pixels, so zg remains supporting rather than primary evidence.
- Injections: 2023 zr strict recovery at 0.10x and 0.25x but not 0.05x; 2023 zg strict recovery at 0.25x but not 0.05x/0.10x; 2025 zr/zg strict recovery at 0.5x and 1.0x but not 0.25x; 2026 primary and nightly strict recovery at 0.5x and 1.0x but not 0.25x.

### PS1, IGAPS, and MPEC diagnostics

- Detection-level PS1 cross-check: compressed night centers are reproduced at 0.060 arcsec RMS; nine alternate/perturbed initializations converge within 0.000370 AU in semimajor axis; leave-one-night-out center predictions remain sub-arcsecond (maximum 0.269 arcsec). Unlike the pre-lineage comparison, the detection-level a/e/i/q differences are now all within the posterior 68% intervals.
- IGAPS pre-refit prediction: radius 0.214 arcsec at the first r_U exposure; chi2 excess when adding the INT position is 1.144 for two added degrees of freedom. The strong-track-only orbit predicts the same source within 0.221 arcsec.
- The formal orbit-only posterior cloud no longer contains the INT source in its central 90% contour, but the correct posterior-plus-astrometric-measurement predictive comparison does (Mahalanobis radius 0.903). The orbit-only cloud caveat remains: formal posterior uncertainty alone is too narrow, so residual systematics/missing constraints still matter.
- The IGAPS population control is nearly unchanged numerically after measuring chance-alignment radius from the moving prediction rather than the cache-cone center: only one other strict duplicate source in 1.328 million arcsec2 of simultaneous duplicate coverage; all-brightness nearest-neighbor upper diagnostic 5.72e-7, magnitude-matched upper 3.61e-7, exact target-frame upper 2.46e-6.
- At the MPEC epoch, the extended fit differs from the official circular-orbit semimajor axis by -0.0427 AU; this remains a post-designation diagnostic rather than independent validation.


## End-to-end audit status

`lineage-audit-metrics.json` currently passes all 37 checked downstream posterior-input artifacts. The audit verifies exact production-chain positions/ranks into the TESS measurements, requires the downstream orbital inputs to carry the same measurement astrometry and covariance as those artifacts, confirms production scan/chain artifacts are truth-free, and matches the regenerated posterior SHA256 plus TDB ephemeris declarations across ZTF archives, scans, persistence/injection/cross-filter/coverage artifacts, IGAPS validation artifacts, and independent-chain convergence. This is an artifact-lineage audit, not proof that no out-of-band human inspection ever occurred.

## Deliberately not closed in this fix round

- The all-sky/full-frame GPU production survey remains absent.
- The exact non-Gaussian correlated-noise image likelihood remains absent.
- The global false-alarm budget is still benchmark-scale rather than a formal all-sky trials budget.
- ZTF/PS1 archive selection is still center-posterior-guided rather than a full posterior-cloud coverage integral.
- PS1 candidate discovery still uses orbit-guided windows and target-like magnitude cuts in its search phase; detection-level cross-checks reduce but do not remove that circularity.
- Subaru/HSC remains access-blocked.
- Legacy truth-containing scripts/artifacts remain in the repository for historical comparison; the production path is now truth-free and lineage-audited, but old artifacts were not rewritten.
