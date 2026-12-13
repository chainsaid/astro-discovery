# Mining-pilot architecture

This document defines the architecture boundary for using the TNO-2 reproduction pipeline as a small-body lead-mining system. It is deliberately **not** an all-sky rewrite. The immediate goal is to mine limited sets of high-value TESS cutouts while preserving the evidence controls that made the TNO-2 reproduction auditable: scan controls, injection recovery, cross-epoch lineage, and archive validation.

## Design decision

The numerical experiment scripts remain the frozen reference implementations. The architecture in `astro_discovery/mining/` is an adapter and orchestration layer; it does not silently rewrite scan kernels, noise models, orbit propagation, or archive statistics. This keeps scientific behavior stable while the mining dataflow is generalized.

| Layer | Owner | Contract |
| --- | --- | --- |
| Field configuration | `astro_discovery.mining.config` | Declarative field/epoch labels, FITS paths or TESScut coordinates, scan parameters, stage switches |
| Acquisition | `astro_discovery.mining.tesscut` | Deterministic local FITS path for a requested TESS sector/cutout |
| Production scan | `matched_filter_scan.py` | Truth-free scan metrics with schema `tno2-matched-filter-scan-v2-truthfree` |
| Injection calibration | `curve_injection_recovery.py` | Raw-frame curved-path injections scanned with the same reconstructed scan settings as the production scan |
| Cross-epoch linking | `production_chain_validation.py` | Truth-free production-chain artifact with immutable epoch candidate lineage |
| Candidate triage | `astro_discovery.mining.triage` | Per-field truth-free review queue plus a cross-field index |
| Automated screening | `astro_discovery.mining.screening` | SkyBoT known-object crossmatch plus candidate-specific artifact/control diagnostics |
| Archive validation | `astro_discovery.mining.archive` | Screened physical-chain-triggered ZTF validation adapter plus compact archive index |
| Image measurement | `image_likelihood_measurement.py` | Measurement seeds consume a selected ranked physical production chain, never benchmark truth |
| Benchmark scoring | `scan_truth_scoring.py`, `chain_truth_scoring.py` | Optional post-selection diagnostics only; never production inputs |
| Run evidence | `astro_discovery.mining.runner` | Ordered stage log, skip/resume behavior, output hashes, machine-readable manifest |

## Truth-free dataflow

The planner enforces this order:

```text
acquire epochs (optional)
  -> production scan per epoch
  -> optional curve-aware injection calibration per epoch
  -> production cross-epoch chain
  -> truth-free per-field candidate triage artifact
  -> automated known-object/artifact screening
  -> optional benchmark scan truth scores
  -> optional post-hoc chain benchmark annotations
  -> optional lineage-linked image measurements
  -> cross-field candidate triage index
  -> screened-candidate ZTF archive validation
  -> archive validation index
```

`chain_truth_scoring.py` remains separate from `production_chain_validation.py`. The production chain is written first with no truth arguments. Benchmark diagnostics consume the frozen chain artifact afterward, so even a configuration error cannot make truth affect chain ranking.

Archive validation is deliberately downstream of the cross-field triage index. A failure or long-running archive job cannot erase or reorder the core scan/chain/triage evidence. Skipped and failed archive states are written explicitly in the archive index rather than silently disappearing.

## Automated screening contract

Schema `astro-mining-candidate-triage-v2-screened` annotates every triage candidate without changing the underlying chain evidence.

Known-object screening queries the current IMCCE SkyBoT cone service at each linked epoch using the TESS spacecraft observer code `C57`. Scan reference epochs are TDB/BTJD and are converted to UTC before the service query. A known-object match requires the same object identifier to recur in at least `known_object_min_epoch_matches` epochs. Query failures are explicit `unavailable` states, and fields with fewer linked epochs than the configured recurrence requirement are explicit `insufficient-epochs` states; neither is treated as evidence for or against a candidate.

Artifact screening uses candidate-specific scan diagnostics rather than whole-scan time-control maxima:

- stationary-template fraction of the raw detection score;
- reversed-time fraction of the raw detection score;
- same-position random-path control score;
- same-path local-position control score;
- distance to the usable scan edge;
- whole-scan reversed/permuted maxima retained only as contextual diagnostics.

High stationary or reversed-time fractions, or weak candidate-specific controls, mark `static-or-time-asymmetric-artifact-risk`. These are heuristic triage aids, not trained classifiers or calibrated false-alarm probabilities.

## Scan preprocessing contract

TESScut footprints are not always fully covered by the requested camera/CCD. Static partial-coverage masks are therefore valid scan inputs: quality selection retains bins with at least half finite pixels, temporal cleaning ignores missing pixels in medians and normalized smoothing, and the matched filter gives those pixels zero inverse variance rather than treating them as zero flux. Frames with zero interpolated inverse variance along a trial track do not count toward scan or injection coverage. Bins with nonfinite ePSF coefficients remain rejected. This is coverage-aware scanning, not interpolation of missing data.

The strict ePSF baseline is `epsf_solver=rank-revealing-gelsy`; it remains the default and the TNO-2 regression reference. Batch mining may opt into `fast-normal-equations-v1`, which solves the same weighted linear system by normal equations with iterative refinement and strict-solver fallback on numerical failure. The solver identity is part of the residual-cache key, is written into scan metrics, and is propagated into scan-matched injection and measurement contexts. The fast solver is for throughput-oriented lead triage, not a replacement for strict final evidence reanalysis.

## Injection calibration contract

`curve_injection_recovery.py` now accepts `--scan-metrics` and reconstructs binning, quality-rejection sigma, matched-filter sigma, velocity step/range/plane, parallactic cone, ephemeris step, scan margin, ePSF solver, and the scan noise-scale factor from the authoritative production scan artifact. `--random-injection-count` selects deterministic paired position/velocity trials inside the usable cutout and the production scan domain, rejecting geometrically unobservable tracks below the scan coverage threshold; this avoids benchmark truth, hard-coded TNO motion, and flux-sensitivity bias from tracks the scan cannot observe. Flux levels are configurable.

This stage calibrates pipeline sensitivity for each mined epoch. It does not score individual candidates and must not be confused with candidate false-alarm control.

## Archive validation contract

The first generalized archive adapter is ZTF. `astro_discovery.mining.archive` selects a ranked physical chain from the truth-free chain artifact, applies mandatory pre-archive screens, derives each epoch's JD search window from that epoch's scan reference time and time-offset range, and invokes `ztf_validate.py` without benchmark truth.

Mandatory skip states include:

- no requested physical chain in screened triage;
- recurrent known-object match;
- high-risk static/time-asymmetric artifact classification.

The adapter writes schema `astro-mining-ztf-archive-validation-v1` for completed, skipped, and failed invocations. A catastrophic validation failure is written as an explicit `failed` artifact and the adapter exits successfully once that artifact is recorded, so one archive failure does not stop later candidates or erase the core triage index. Rerun a failed archive stage with `--force` after the transient problem is fixed. The archive index is schema `astro-mining-archive-validation-index-v1` and keeps skipped/failed states visible.

ZTF peak/center scores remain empirical spatial-noise diagnostics. They are posterior-free and chain-guided, but they are not independent blind archive discovery and not formal false-alarm probabilities.

## Batch field-selection contract

Schema `astro-mining-field-selection-v1` is the pre-acquisition gate for batch pilots. The selector samples a configurable ecliptic longitude/latitude grid, converts each point to ICRS, filters low Galactic-latitude crowding risk and future/unwanted sectors, queries TESScut sector coverage with optional retry/delay/cache, and ranks candidate fields by epoch count, sector-number span, and proximity to the ecliptic plane. A greedy minimum-separation filter prevents nearly duplicate grid points from consuming the field budget.

The generator writes two artifacts:

- a frozen `astro-mining-pilot-config-v1` containing explicit field/epoch RA/Dec/sector acquisition entries, with template-relative paths rebased to the output config directory;
- an `astro-mining-field-selection-result-v1` evidence artifact with constraints, coverage errors, evaluated/rejected grid points, selected sectors, budget, and stop criteria.

This separation matters scientifically and operationally: the live coverage service is used only during selection, while the mining run consumes immutable coordinates. Sector coverage is geometric coverage only; it is not proof that a cutout is uncrowded, downloadable, or scientifically useful. Budget and stop criteria are explicit selection-policy metadata, but the sequential runner does not yet enforce GPU-hour or archive-count counters.

The v0 selector also reused one fixed RA/Dec center for all epochs in a field. That is now known to be the wrong spatial contract for blind multi-epoch movers: scan-domain objects move by multiple cutout widths between the selected sectors. Treat the v0 selection artifact as a scan/data-lifecycle pilot, not as a valid spatial survey design.

`experiments/tess-tno2-sector19/mining-field-selection-ecliptic-pilot.json` is the first controlled selection configuration. It samples the ecliptic plane region on a 15 degree longitude grid at ecliptic latitudes -15/-5/0/+5/+15 degrees, requires at least two public mature sectors (`max_sector=96`), selects at most ten fields and three spaced epochs per field, and enables scan-matched injection, screening, measurement, and ZTF archive validation in the generated pilot. The generated v0 artifact selects ten fields and thirty acquisition/scan epochs; the frozen pilot config is `mining-pilot-ecliptic-multiepoch-v0.json`, and `mining-field-selection-ecliptic-pilot-result.json` records the grid-level reasons and coverage evidence.

## Configuration schema

Mining pilots use schema `astro-mining-pilot-config-v1`. A production-oriented config has:

```json
{
  "schema": "astro-mining-pilot-config-v1",
  "name": "example-pilot",
  "paths": {
    "experiment_dir": "experiments/tess-tno2-sector19",
    "work_root": "mining-runs/example-pilot"
  },
  "stages": {
    "acquire": true,
    "scan": true,
    "injection": false,
    "truth_score": false,
    "chain": true,
    "triage": true,
    "screen": true,
    "archive": true,
    "measurement": true
  },
  "scan_options": {
    "velocity_step": 0.04,
    "min_speed": 1.0,
    "max_speed": 6.0
  },
  "scan_flags": {
    "oriented_velocity_grid": true
  },
  "screening": {
    "known_object_radius_arcsec": 30.0,
    "known_object_min_epoch_matches": 2,
    "known_object_observer": "C57"
  },
  "archive": {
    "ztf_physical_chain_ranks": [1],
    "ztf_window_pad_days": 2.0,
    "ztf_max_exposures_per_group": 20,
    "ztf_min_exposures_per_group": 3
  },
  "injection": {
    "random_injection_count": 2,
    "random_seed": 7,
    "fluxes": [0.8, 1.5, 3.0]
  },
  "fields": [
    {
      "label": "field-001",
      "epochs": [
        {"label": "s19", "sector": 19, "ra_deg": 82.0, "dec_deg": 38.8, "size": 85},
        {"label": "s59", "sector": 59, "ra_deg": 82.1, "dec_deg": 38.8, "size": 85}
      ]
    }
  ]
}
```

Paths are resolved relative to the config file. `fields` is the batching unit: every field has its own independent chain, triage queue, truth sidecars, measurements, and archive validations. Epoch labels must be unique within a field; field labels must be unique across the pilot. The legacy flat `epochs` form is still accepted as a single `default` field for small regression configs. Scan metrics are the authoritative record of scan settings used to rebuild measurement and injection contexts. For pilots outside the original westward benchmark geometry, set `scan_flags.oriented_velocity_grid=true`; that mode aligns the same size velocity grid to each field's parallax direction, while the legacy westward half-plane remains available for exact TNO-2 regression.

Benchmark truth is not just another scan option. It requires both:

```json
"stages": {"truth_score": true},
"benchmark": {"enabled": true}
```

This double opt-in is intentional. A mining run for unknown objects should leave both disabled.

## Running

From the repository root:

```sh
# Inspect the exact commands without running them.
.venv/bin/python -m astro_discovery.mining plan experiments/tess-tno2-sector19/mining-pilot-tno2-regression.json

# Execute or resume a run. Existing stage outputs are reused only when their stage
# fingerprint matches; fingerprints cover command, config, scanner/orchestrator code,
# and input state. Experiment-script fingerprints include the script and its transitive
# flat local Python dependencies rather than every experiment script. Small inputs are
# content-hashed; inputs larger than 100 MiB use
# size plus nanosecond mtime for cache invalidation because the science-stage
# validators content-bind immutable FITS where required. Repeated inputs are hashed
# at most once per runner invocation. Rebuildable measurement/injection caches are
# optional fingerprint inputs: they may be absent on a cold run, but later changes
# still invalidate dependent outputs.
.venv/bin/python -m astro_discovery.mining run experiments/tess-tno2-sector19/mining-pilot-tno2-regression.json

# Rerun one stage, assuming inputs already exist.
.venv/bin/python -m astro_discovery.mining run CONFIG --only chain --force
```

Each run writes under `paths.work_root`:

```text
mining-pilot-plan.json                    exact expanded command plan
mining-pilot-run-manifest.json            stage status, hashes, bytes, logs
logs/                                     stdout/stderr per stage
fields/<field>/raw/                       deterministic acquired FITS paths
fields/<field>/scans/                     per-epoch scan outputs and caches
fields/<field>/injections/                optional scan-matched injection calibration
fields/<field>/chain/                     production chain and optional benchmark diagnostics
fields/<field>/triage/                    unscreened and screened candidate review queues
fields/<field>/truth/                     optional scan truth sidecars
fields/<field>/measurements/              optional lineage-linked measurements
fields/<field>/archive/                   screened archive validations and index
triage/candidate-triage-index.json        cross-field review queue
```

Working outputs are ignored by Git. Commit only compact metrics that are deliberately promoted into an experiment evidence chain. `experiments/tess-tno2-sector19/mining_pilot_summary.py` summarizes scan consistency, injection completeness, chain/triage/archive states, approximate unique area, and missing epochs into compact schema `astro-mining-pilot-summary-v1` without reading benchmark truth.

## Controlled v0 pilot outcome

The first ten-field/30-epoch ecliptic pilot completed acquisition, corrected partial-coverage scanning, scan-matched injection, chain, screening, measurement, and archive-index stages with no missing scan or injection epochs. The compact machine-readable result is `experiments/tess-tno2-sector19/mining-pilot-ecliptic-multiepoch-v0-summary.json`.

Key outcomes:

- approximate nonoverlapping unique sky area: 2.443 deg²;
- retained time bins: 4775/5592 (85.4%), with partial-cutout finite fractions as low as 0.847 handled explicitly;
- raw top-five injection recovery: 52/60 at flux 0.8, 59/60 at flux 1.5, and 60/60 at flux 3.0;
- production consistency-filtered injection recovery: 48/60 at flux 0.8, 57/60 at flux 1.5, and 59/60 at flux 3.0; this is the more relevant per-epoch sensitivity diagnostic because it applies the same matched calibration and Han-style consistency cuts used by production candidate selection. A simple independence-only product of the three epoch fractions gives mean joint estimates of 0.575, 0.85, and 0.95 respectively, but that product is not an end-to-end physical-chain injection test;
- scan consistency funnel: 300 calibrated top candidate rows, 106 with calibrated S/N at least 7, and 8 isolated single-epoch consistency passers; dominant rejections were flux-shape chi2 (224), calibrated S/N (194), and strongest-segment ablation (116);
- zero complete cross-epoch chains and zero physical chains, so all 30 measurement artifacts are explicit `unavailable` artifacts and all 30 archive validations are explicit `skipped` artifacts rather than silent omissions.

The only field with passers in two epochs was field-006 (s1 and s95). A manual truth-free two-epoch diagnostic linked those positions only with a poor chi2 of 535.4 for 3 dof. Its s68 prediction was pixel approximately (66.5, 49.3) with velocity approximately (1.63, -0.02) px/day; no s68 scan candidate matched both position and velocity. The nearest spatial candidate was 4.16 px away with velocity (1.48, -0.49), while the closest x-velocity candidate was 7.84 px away with velocity (1.62, +0.74). This is therefore not currently a reviewable lead. The other six passers are isolated single-epoch detections and are not discovery leads without cross-epoch lineage. Inputs, positions, residuals, prediction, and nearest s68 candidates are recorded compactly in `experiments/tess-tno2-sector19/mining-pilot-ecliptic-multiepoch-v0-field006-twoepoch-diagnostic.json`.

This null result is useful operational calibration for scan execution and artifact rejection, but it is **not** evidence that the pipeline searched for physical cross-epoch movers and found none. The cross-epoch geometry diagnostic below shows that the fixed-center field design could not even instantiate sampled physical injection tracks: every sampled scan-domain track left at least one epoch's fixed 85-pixel cutout entirely. The injection results are therefore only per-epoch sensitivity diagnostics. Under the pilot's own selection metadata, blind scale-up should stop after five completed fields without a physical chain; expansion now requires fixing the spatial linking geometry before acquiring more cutouts.

### Fixed-field cross-epoch geometry failure

`experiments/tess-tno2-sector19/mining-pilot-fixed-field-cross-epoch-geometry.json` records a geometry-only physical-injection diagnostic for fields 001, 006, and 008. For each field, 200 scan-domain first-epoch trials were propagated as linear heliocentric tangent-plane motion plus exact within-sector TESS parallax. Usability required at least 90% positive-inverse-variance frame coverage in every epoch.

The result was 0/200 usable tracks in each of the three fields. Median displacement from the first epoch was about 1.14 deg over the 53.6-day sector-42→44 reference-epoch separation for field-001, 7.21 deg by sector 68 for field-006, and 5.36 deg by sector 61 for field-008; final-epoch median displacements were 7.88, 10.12, and 8.04 deg respectively. These displacements dwarf the approximately 0.5 deg fixed cutout width. Consequently the pilot's zero-chain outcome is dominated by a geometric false-negative mode: the same physical mover generally cannot be present in all fixed-center epoch cutouts, regardless of scan sensitivity.

This is consistent with TNO-2 itself: its blind-chain sky position moves by roughly 3 deg from sector 19 to sector 73, which is why the original benchmark used differently centered cutouts rather than one fixed small field. The geometry failure does not invalidate the per-epoch scan/injection measurements, production lineage controls, or TNO-2 regression. It does invalidate the interpretation of the ten-field pilot as a controlled cross-epoch completeness test. Future mining must use spatially aware linking across contiguous mosaics or full-frame data, or hierarchical moving-followup acquisition/recentering, rather than requiring one fixed small field center across epochs.

### Moving-followup propagation gate

`experiments/tess-tno2-sector19/moving-followup-tno2-validation.json` tests the hierarchical alternative on the truth-free TNO-2 production chain. The key correction is that raw scan coefficients are not followup ephemerides: the exact scan path absorbs the best-fitting linear component of TESS observer parallax, so that component must first be inverted with the scan-recorded inverse-distance-scaled observer-path slope. Treating the raw sector-19 coefficients as physical rates misses the later chain positions by 3373 px at sector 59 and 4497 px at sector 73. Corrected linear tangent-plane propagation reduces radial errors to 37.0/49.0 px, with componentwise tangent-plane offsets of 24.9/27.4 px and 28.8/39.6 px. A scan-motivated zero-heliocentric-radial-velocity two-body triage propagator gives radial errors of 38.3/47.3 px and componentwise tangent-plane offsets of 32.9/19.6 px and 39.4/26.1 px. Both models therefore place the sector-59/73 production-chain positions inside the 42.5 px half-width of an 85-pixel followup cutout centered on the prediction, but two-body propagation is not uniformly better; the difference is model/velocity uncertainty rather than validated orbital accuracy.

This validates the geometric premise of hierarchical recentered acquisition, not operational completeness. `experiments/tess-tno2-sector19/tracklet-response-tno2-validation.json` now measures the detection-specific local response rather than relying only on configured perturbations. The linear velocity response is sharp: the linearized width is about 0.015 px/day per component for the TNO-2 sector-19 rank-1 tracklet after applying the empirical random-path noise scale, much narrower than the earlier configured ±0.08 px/day envelope. This is a local quadratic response width, however, not a calibrated posterior covariance.

The distance response is fundamentally different. If the degenerate physical linear velocity is frozen, the rho response has a narrow peak near the circular-speed distance, but that only reflects holding a nuisance parameter fixed. When the scan linear velocity is re-maximized broadly for each rho, the response increases monotonically to the upper edge of the tested 20-160 AU grid rather than producing a finite distance estimate. The remaining single-sector distance information is only the weak nonlinear observer-path residual; it does not currently establish a standalone rho measurement. Consequently, a completeness-preserving followup design must not pretend that the old configured ±20% distance envelope is measured covariance. It must carry the velocity response plus an explicit rho prior/grid or rho-path profile, choose one recentered cutout, a small mosaic, or a wider search region from that propagated envelope, and validate the choice by injection.

## Iterative moving-followup contract

The next runner layer should be a small iterative driver rather than a rewrite of the existing batch runner. Its minimum truth-free artifact contract is:

1. **Discovery scan artifact**: existing scan metrics plus, for each consistency-passing detection, `x/y/vx/vy`, exact observer-path metadata, scan/FITS hashes, local velocity-response matrix, rho-grid response or a clear unavailable state, coverage fraction, and noise-calibration version.
2. **Followup plan artifact**: candidate lineage, target epochs, configured rho prior/grid or explicit dynamical triage prior, scan-corrected prediction for each rho sample, propagated velocity-response envelope, and a list of acquisition windows `(center RA/Dec, width, height, epoch, contributing rho samples)`. Window merging/splitting must be deterministic and recorded.
3. **Acquisition artifact**: one immutable FITS file per planned window, bound to the plan hash. No discovery-stage scan output may be overwritten.
4. **Followup scan artifact**: normal production scan metrics for each window plus the parent candidate/plan hash. The scan remains broad enough not to use benchmark truth or a hand-picked answer as a selection input.
5. **Iterative chain artifact**: links only candidates whose scan-corrected tangent-plane positions and velocity/rho hypotheses are compatible across epochs, and stores the exact parent scan/FITS/plan hashes used. Benchmark truth remains a post-selection sidecar.
6. **Validation gate**: reproduce the TNO-2 s19→s59/s73 geometry through this path without using chain truth as an input, then run physical-object injection through scan→response→plan→acquire→scan→chain before any larger batch acquisition.

The first implementation may use a small fixed rho grid and conservative rectangular mosaic windows. It must not collapse that grid to a single circular-speed distance unless a physically explicit prior or scan marginalized rho response actually justifies that distance constraint.

`experiments/tess-tno2-sector19/moving-followup-plan-tno2-validation.json` implements the first deterministic planning validation. A circular-coplanar-opposition triage prior breaks the linear observer/heliocentric degeneracy by requiring the object's transverse circular motion to be the observer term divided by `sqrt(rho)`; for TNO-2 sector 19 this gives a model-dependent rho of 55.85 AU with a local linearized width of 0.35 AU. Planning scan-corrected linear plus zero-radial two-body triage predictions over a ±3σ five-point rho grid and a 2σ local velocity envelope produces 3 sector-59 windows and 8 sector-73 windows of 85-pixel width. The production-chain positions are covered, with maximum edge margins of 0.098/0.065 deg. The planning artifact itself is only post-planning geometric coverage: chain positions are loaded after planning as a scorecard. A first sector-59 acquisition/scan/link validation is now positive, but completeness still requires the full multi-window iterative loop and injection. The circular-opposition distance is a triage prior, not a general measured posterior.

`experiments/tess-tno2-sector19/moving-followup-link-tno2-validation.json` is the first genuine followup acquisition/scan/link validation. The sector-59 window-0 TESScut product was acquired from the truth-free plan, preprocessed with the strict rank-revealing ePSF solver, and scanned on GPU. Seven consistency-filtered candidates were inverted into scan-corrected heliocentric tangent states over the plan's rho grid. The truth-free linker selected rank 5 at `(52,17,-2.68,-0.04)` with score 2.02 versus 233.31 for the second-best candidate (a 115.6× margin); the post-selection production-chain scorecard agrees to 0.013 px in position and exactly the scan-grid velocity. This validates moving-followup recovery in one real window, but by itself it is not multi-window deduplication, sector-73 execution, iterative runner integration, or end-to-end injection completeness.

`experiments/tess-tno2-sector19/moving-followup-execution-validation.json` now closes that multi-window execution gap for the TNO-2 regression geometry. `moving_followup_execute.py` acquired all 3 sector-59 and 8 sector-73 truth-free planned windows as immutable TESScut instances, scanned each with the strict rank-revealing ePSF solver and time controls disabled for triage, and bound plan/acquisition/scan hashes in `moving-followup-execution/moving-followup-execution-manifest.json` (the large execution directory itself is not committed). The production linker deduplicated overlapping-window candidates from 30/30 sector-59 rows and 80/74 sector-73 rows, inverted every candidate into scan-corrected tangent states, and selected one shared-rho cross-epoch chain without using the benchmark chain. It recovered sector-59 rank 5 `(52,17,-2.68,-0.04)` and sector-73 rank 2 `(72,19,-2.68,-0.08)` with total score 4.68; the nearest chain replacing one epoch's candidate scored 7.29 (1.56× worse). The post-selection production-chain scorecard agrees to 0.013/0.003 px in position and exactly the scan-grid velocities.

The sector-73 recovery is architecturally important because that candidate fails the fixed-field single-epoch paper-consistency filter: its track partly leaves the small cutout, producing flux-shape inconsistency even though the cross-epoch scan-state link is precise. The multi-window linker therefore uses the scan top-candidate list with `paper_consistency_passed` carried explicitly rather than requiring the single-epoch filter. This is appropriate hierarchical triage only because cross-epoch position/rate agreement is the production filter; it is not yet calibrated for false-alarm rate or completeness. The winning rho is at the upper edge of the narrow circular-triage grid and adjacent-rho scores are close, so this validation must not be interpreted as a measured distance posterior. The 0.17/0.24 deg link residuals are heliocentric linear-state propagation residuals across multi-year baselines, not pixel-level astrometric errors; the post-selection sky-position scorecard is the 0.013/0.003 px comparison.

`experiments/tess-tno2-sector19/moving-followup-injection-validation.json` now measures the first genuine physical-object injection pass through this multi-window scan/link loop. It injects zero-radial two-body TNO-2-neighborhood objects into the real sector-19 discovery background and all real followup window backgrounds, scans them with production settings, scores the best truth-free chain among the top ten discovery-scan candidates, and uses injected truth only after selection. At flux 0.8 only 3/20 injections entered the production discovery candidate list and 0/20 were recovered end to end. At flux 1.5 discovery detection was 20/20 and unioned multi-window sky coverage was at least 90% in 19/20 trials, but only 5/20 trials had one 85-pixel window in each epoch containing at least 90% of the track. Strict position+velocity end-to-end recovery was 2/20 overall and 2/5 in the single-window-covered subset; position-only lead recovery was 3/20. No failure reached the cross-epoch-link stage: the dominant flux-1.5 failures were followup scan detection (14/20) or followup velocity measurement (3/20), plus one pure geometry failure. In 15 of the 16 epoch-level followup-scan failures the correct path still had raw matched-filter S/N at least 10. Those 15 decompose into 10 searched paths whose within-one-window scan-path coverage was below the scanner's 0.9 acceptance threshold, 3 additional low-coverage paths whose integer reference seed lay outside the scanner's 8-pixel search margin, and 2 paths that were unsearched despite coverage above 0.9 because their reference seed was outside that margin. Thus independent 85-pixel tiles are not a complete moving-followup scan unit even when their mosaic geometrically covers the object, and tile margins also exclude some edge-crossing reference seeds; track-aware rectangular/mosaic scanning or an explicitly recalibrated partial-coverage scan is required before larger batch acquisition. The best incorrect chain score reached 1.59 across flux-1.5 trials, below the 4.23 score of one correct recovery, so chain score magnitude alone is not yet a calibrated false-alarm statistic even though correct chains strongly dominated within the two recovered trials. This harness is conditional on the fixed TNO-2 regression followup geometry rather than closed-loop per-detection replanning. It freezes static null-image coefficients, does not recompute random-path consistency because that calibration does not reorder or filter hierarchical link candidates, uses a TNO-2-conditional zero-radial two-body population rather than a full TNO population, leaves the real TNO-2 signal in the background so faint injections measure confused-neighborhood detectability rather than isolated-object sensitivity, and still requires control scans/false-alarm calibration through the same loop.

`experiments/tess-tno2-sector19/moving-followup-mosaic-validation.json` implements and validates the track-aware scan-unit correction for the same regression geometry. Search-aware single rectangles would need 137×235 px (32,195 px²) at sector 59 and 178×306 px (54,468 px²) at sector 73; both exceed TESScut's hard 10,000-pixel area limit, so direct rectangular acquisition is not viable. `moving_followup_mosaic_execute.py` therefore stitches the already planned raw-grid-aligned 85-pixel TESScut tiles into prebinned rectangular scan inputs: 90×206 px from 3 sector-59 tiles and 128×273 px from 8 sector-73 tiles. Overlapping tile pixels are required to be bit-identical and binned time axes must match exactly. The mosaic uses one shifted tangent WCS; measured tile-to-mosaic consistency residuals are at most 0.207/0.286 px (sector 59/73) and are recorded as a limitation rather than hidden. Fast normal-equation ePSF solving is explicit triage, not final strict reanalysis. The truth-free linker through these mosaic scans recovers TNO-2 with post-selection position errors of 0.041/0.057 px and velocities within one scan-grid step; the best alternative chain is 9.47× worse.

`experiments/tess-tno2-sector19/moving-followup-mosaic-injection-validation.json` reruns the same zero-radial two-body physical-object injection harness through the mosaic scan unit. At flux 1.5, discovery detection remains 20/20 and 19/20 trials now have at least 90% coverage in a single scan unit in each epoch, versus only 5/20 when independent 85-pixel tiles were required. Strict end-to-end recovery remains 2/20, but the failure meaning changes: 17/20 failures are now followup scan sensitivity rather than cross-epoch linking, and only 1/20 is geometric. Across failed epoch-level correct paths, 20/20 have scan-path coverage at least 0.9 and 19/20 have searched reference seeds. Only 8 failed correct paths have raw matched-filter S/N at least 10, and only 2 have S/N at least 12. In the two trials where both epoch scans production-detect the correct position, both are recovered end to end; in those trials the correct chains score 0.80/2.17 while the best incorrect chain scores 1349.84. Thus the mosaic removes the prior tile-splitting/linking bottleneck.

`experiments/tess-tno2-sector19/moving-followup-mosaic-depth-validation.json` decomposes the 20 failed flux-1.5 epoch-level correct paths without any unclassified cases: 12 have low correct-path S/N, 5 are same-velocity position-confusion losses at correct-path S/N at least 10, 1 is local-peak suppression, 1 is edge-seed exclusion, and 1 is candidate-list depth (correct row cluster rank 16 versus production depth 10). Non-exclusive overlap diagnostics show why the sensitivity floor is confusion-dependent rather than a fixed S/N threshold: 18 failed paths have a same-velocity scan maximum at the wrong position, 17 are more than 0.1 S/N below that same-velocity peak, and all 12 low-S/N failures fall below such peaks (median same-velocity peak S/N 11.99). Among the 8 high-S/N failures, 5 are velocity/position confusion, while edge margin, local suppression, and candidate depth account for one each. Single-fix upper bounds are correspondingly small for structural scan changes: deeper candidates could affect at most 1 otherwise-ready trial, edge completion at most 1, local-peak handling 0, and confusion mitigation 3. Remaining incompleteness is therefore dominated by faint injections in a real confused background, not by the linker, strict solver choice, tile splitting, or candidate-list truncation.

`experiments/tess-tno2-sector19/moving-followup-mosaic-control-validation.json` adds the first false-chain control through the same production mosaic scan-state linker. It links the top ten high-S/N discovery-scan candidates without suppressing candidates that fail single-epoch consistency, explicitly treating artifact-like triggers as conservative controls. Discovery rank 1 is a positive control because real TNO-2 remains in the followup backgrounds and scores 5.74; the best non-rank-1 control scores 1380.02, a 240.6× worse chain score. This is strong conditional evidence that the hierarchical linker rapidly rejects the tested artifact/noise-like false triggers, but it is still not a formal scan-volume false-alarm probability because the production candidate list is truncated and the field/background are TNO-2-conditional.

`experiments/tess-tno2-sector19/moving-followup-mosaic-solver-validation.json` closes the strict-versus-fast ePSF sensitivity question for the TNO-2 regression mosaics. The strict and fast independently stitched FITS products differ in byte-level checksum/NaN encodings, but their flux, time, quality, presence, and celestial-WCS content compare exactly. Residual-cache coefficients differ by at most 5.53e-10, residual pixels by at most 1.91e-6 and at most 2.8e-6 of the median absolute residual, and the strict/fast scan candidate lists are exactly identical in both mosaics. A strict-solver flux-1.5 physical-injection rerun has exactly the same 2/20 end-to-end recoveries, trial recovery mask, failure-stage counts, scan-loss decomposition, and window detection statuses as the fast run, with correct-path S/N differences no larger than 1.3e-10. Solver choice therefore does not explain the measured mosaic sensitivity floor. The fast normal-equations solver remains an explicit triage solver rather than a universal strict-solver replacement, but strict final reanalysis is not the next completeness bottleneck on this regression background.

`experiments/tess-tno2-sector19/moving-followup-closed-loop/moving-followup-closed-loop-validation.json` now implements the scan→response→plan→acquire→mosaic-scan→chain artifact graph rather than consuming a frozen TNO-2 plan. `moving_followup_response.py` emits a lineage-bound detection-specific tracklet response (velocity grid/covariance plus fixed-physical and scan-marginalized rho profiles), with identity bound to exact scan/FITS/Gaia/residual-cache bytes; `moving_followup_replan.py` converts that response and the scan's exact observer-path lineage into a circular-opposition rho grid and truth-free followup windows; `moving_followup_closed_loop.py` then acquires or semantically reuses matching immutable cutouts, assembles/scans mosaics, and links only lineage-compatible candidates. Canonical response/plan files may be regenerated for a new run, but the validation consumes content-addressed copies so a failed rerun cannot overwrite the inputs named by an earlier validation artifact. In the TNO-2 regression the emitted response reproduces the measured velocity widths exactly, the response-derived plan reproduces the validated 3 sector-59 and 8 sector-73 windows exactly, and both acquisition and mosaic scans are reused only because their semantic acquisition inputs match. Using a truth-free midpoint tangent reference rather than the production chain reference, the linker selects the same correct candidates at rho 56.37 AU with score 5.745 and a 9.43× nearest-alternative margin; post-selection positions remain 0.041/0.057 px with velocities within one scan-grid step. The benchmark chain is only a scorecard after selection. This validates the artifact graph for one rank-1 regression detection; batch operation still needs cross-candidate acquisition reuse, adaptive budgeting, iterative covariance updating after followup detections, and false-alarm calibration.

`experiments/tess-tno2-sector19/moving_followup_batch.py` adds the first batch per-candidate orchestration layer on top of that graph. Production consistency-filtered ranks are scheduled independently with an oriented parallax velocity grid rather than the legacy westward-only followup grid, each rank gets its own validation artifact, and a candidate failure is preserved as an explicit `internal_error` outcome rather than erasing other candidates' evidence. Target epochs can now be derived directly from target scan metrics, avoiding manual sector/reference-time transcription; explicit target overrides must agree with those metrics, and omitted target pixel scales are filled from the scan rather than silently falling back to the discovery scale. The linker distinguishes `linked` from `no_complete_chain` with missing-epoch detail instead of raising away the no-chain case. Before any TESScut acquisition, the closed loop computes requested window/pixel cost and can emit `cost_skipped` when explicit `--max-windows` or `--max-pixels-per-cadence` policy is exceeded; a real smoke run with `--max-windows 10` correctly stops the 11-window TNO-2 plan before acquisition. Response artifacts no longer include runtime fields in their content identity, so fresh semantically identical recomputation has stable immutable hashes apart from intentional code/input fingerprint changes.

Because the scan-state linker always returns a best chain whenever every epoch has candidates, batch outcomes now carry heuristic chain-quality triage rather than treating `linked` itself as a reviewable lead. The TNO-2 positive-control regression is `reviewable_lead` (score 5.745, two independent followup epochs, no consistency failures, interior rho, 9.43x nearest-alternative margin). Quality flags mark fewer than two independent followup epochs, consistency-failed epochs, rho-grid boundary hits, weak nearest-alternative margins, and scores above a conservative positive-control triage threshold of 25. That threshold is informed by the large separation between the TNO-2 regression score 5.74 and the best tested non-rank-1 mosaic control score 1380.02; it is still not a calibrated global false-alarm probability.

`experiments/tess-tno2-sector19/moving_followup_scan_reuse.py` adds the zero-acquisition triage layer needed before expensive batch followup. It reuses already acquired production scan/FITS pairs as target epochs, validates hashes and duplicate-sector boundaries, links their top production candidates while carrying consistency state, and writes lineage-bound scan-reuse validations with immutable tracklet-response inputs. Fixed-center reuse can only supply positive evidence: because those scan units are geometrically incomplete and the linker uses linear heliocentric-rate extrapolation, a weak or absent reuse chain is not evidence of physical absence. In the first field-008 two-candidate reuse pass, both s88 candidates technically had best chains against existing s61/s7 scans but both were `unconfirmed_or_rejected`: rank 1 scored 359.38 with a 1.006x alternative margin and rank 2 scored 1409.90 with a 1.001x margin, both at rho-grid boundaries with consistency failures in both target epochs. Correct scan-derived acquisition estimates also show why reuse must come first: rank 1 needed 6 windows for s61 but 35 for distant s7 (41 total), while rank 2 needed 8 and 66 (74 total).

The first cost-controlled multi-candidate execution is now complete for field-008 sector 61. Rank 1 produced a strong single-followup match (score 4.91, 10.49x nearest-alternative margin, no consistency failure) but remained correctly below the two-independent-followup gate. Rank 2 was not a scientific non-detection: four of its eight planned window centers lie outside sector-61 coverage, and pre-download coverage validation now emits explicit `target_coverage_incomplete` before new acquisition rather than an ambiguous internal error. Output-root acquisition manifests are also reused semantically across plan-hash variants, so response/provenance fixes do not force redundant downloads of identical immutable windows.

The field-008 rank-1 lead then validated hierarchical composability. Reusing the sector-61 mosaic scan as a new discovery artifact reduced the sector-34 plan from 15 windows/108375 requested pixels per cadence (directly from sector 88) to 6 windows/43350. The acquired sector-34 mosaic contained exactly one consistency-passing candidate, rank 9 at raw S/N 8.42, close to the cascade prediction. Joint zero-acquisition linking of the original sector-88 discovery with the sector-61 and sector-34 mosaic scans gives two independent followup epochs, no chain-quality flags, score 19.61, rho 116.47 AU interior to its grid, and a 3.44x nearest-alternative margin; this is the first non-benchmark `reviewable_lead`. SkyBoT cone searches at the s88/s61/s34 positions were clear within 30 arcsec in every epoch. This is still not a confirmed object: the s34 detection is weak, the scan-state linker is linear rather than a full orbit posterior, and chain-quality gates are heuristic.

A provenance-hardening rerun also exposed an important robustness caveat. A slightly shifted sector-34 acquisition grid still puts the corresponding candidate at rank 9 with raw S/N 8.55 and even better flux chi2/dof 0.81, but its strongest-segment fraction is 0.5888, just below the 0.6 consistency gate. Because the shifted mosaic mostly uses the same TESS observations, it is neither an independent confirmation nor a physical rejection; it shows that this marginal lead is sensitive to subpixel acquisition-grid alignment and needs repeated-offset or image-level followup rather than binary interpretation of one consistency threshold.

`experiments/tess-tno2-sector19/moving_followup_cascade.py` now automates the hierarchical composition that was previously assembled by hand. It executes one target epoch at a time, validates exact mosaic scan/FITS/Gaia/residual artifacts by hash, reseeds the next hop from the selected scan-state match rank, preserves completed positive scan evidence even when a pairwise hop has no chain, searches semantically matching acquisition/mosaic manifests in explicit cache roots, and performs final joint scan-reuse validation over all acquired epochs. The first cached field-008 cascade smoke (`moving-followup-field008-cascade-validation/moving-followup-cascade.json`) executed s61 then s34 without new acquisition, propagated ranks 1→1→9, and reproduced the shifted-grid robustness outcome: joint score 18.997 with s61 consistency passing and shifted s34 consistency failing, hence `cascade_unconfirmed_or_rejected` rather than a new or overturned lead.

A fourth-epoch sector-7 cascade was executed at the same 6-window cost. It found high-S/N moving-scan structure, but every candidate failed segment consistency; the best pair link was at a rho boundary and a wide-rho joint s7/s34/s61 linear link scored 80.72 with only a 1.18x alternative margin. Sector 7 therefore does **not** confirm or reject the lead. It is explicit ambiguous evidence and illustrates why consistency quality, joint linking, and coverage-aware partial-evidence semantics must remain separate.

First ZTF archive digging is also complete but not confirmatory. `moving_followup_archive.py` now writes a hash-bound scan-state chain adapter rather than relabelling the lead as a fixed-field production chain. A quadratic-plus-parallax ephemeris fitted through the three unfiltered TESS scan-state candidates gives a mutually consistent 117.51 AU scale, but the 2021 zr season has maximum center z only 1.22 over 67 predicted in-footprint positions and zg has maximum center z 1.06 over 32. Exact s61/s88 windows have zero/one usable footprint positions. Some zr aperture-grid peaks reach z 3-8.6, but their offsets are inconsistent and the pipeline has not yet run archive control shifts for this lead, so they are diagnostics rather than validation evidence.


## Observation-channel boundaries

A field/epoch label names a channel; it is not evidence that the underlying observation is unique. The pilot stores generated scans and mutable Gaia/residual caches under that channel's run directory, even when a precomputed scan is read from an external location.

- The linker accepts only production scan artifacts with a matching FITS SHA-256. The scan sector and any configured sector must agree with the raw FITS header. It rejects repeated files, repeated scans, and overlapping raw TESS cadence windows within a field, including cutouts repackaged under different names. This is deliberately conservative: overlapping observations must not be represented as separate epochs in this pilot.
- The production chain records which FITS and scan bytes were used for each epoch. Production image measurement accepts only that same pair from a truth-free chain. Regenerate older chain JSON before passing it to the measurement command; do not relabel benchmark diagnostics as production evidence.
- TESScut starts with a clean download directory. When rerunning a stage, its previous outputs cannot satisfy the new run; if the attempt fails, the previous files are restored rather than relabeled as newly produced.

## Regression contract

`experiments/tess-tno2-sector19/mining-pilot-tno2-regression.json` is a scanless regression config using the committed TNO-2 scan metrics and local FITS cutouts. Its chain stage must reproduce the frozen production chain exactly. The current smoke result is:

- chi2: `40.69988628607753`
- epoch ranks: `{"s19": 1, "s59": 2, "s73": 1}`
- physical chain count: `6`

This regression protects the adapter boundary: changing orchestration must not change the blind production chain.

## What this architecture does and does not solve

Solved now:

- repeatable field/epoch configuration instead of copied shell commands;
- batch field selection from cached TESScut sector coverage with explicit sky/sector/budget constraints;
- deterministic acquisition output paths;
- coverage-aware scanning of partially covered TESScut footprints;
- explicit strict/fast ePSF solver selection with scan-consistent cache and downstream propagation;
- production truth-free command construction;
- field-centric batching with independent cross-epoch chains;
- scan-matched configurable injection calibration without hard-coded TNO truth;
- compact per-field triage artifacts plus a cross-field review index;
- automated TESS-observer SkyBoT known-object screening and candidate-specific artifact diagnostics;
- screened ranked-chain ZTF archive validation with explicit skipped/failed states;
- lineage-linked measurement of configurable physical-chain ranks, with explicit unavailable artifacts when a field has fewer physical chains than requested;
- explicit post-selection benchmark namespace;
- ordered execution with resumable outputs, per-stage input/output fingerprint invalidation, transitive script-dependency fingerprints, optional rebuildable-cache provenance, small-input content hashes, large-input size/mtime invalidation, and repeated-input hash reuse;
- a regression path proving the existing TNO-2 chain survives the new architecture;
- deterministic multi-window moving-followup acquisition/scan execution with immutable input lineage;
- truth-free multi-window candidate deduplication and shared-rho scan-state linking;
- conditional zero-radial two-body physical-object injection through the real multi-window scan/link loop with truth-free chain selection and failure-stage decomposition;
- raw-grid-aligned rectangular mosaic scan units stitched from immutable TESScut tiles, with truth-free regression linking and physical-injection completeness decomposition;
- conditional high-S/N false-chain controls through the same mosaic scan-state linker;
- strict/fast ePSF solver equivalence validation and production scan-selection loss decomposition separating edge, low-S/N, confusion, local-peak, and candidate-depth losses;
- scan→response→plan→acquire→mosaic-scan→chain closed-loop artifact generation with lineage-bound tracklet response, observer-path propagation, semantic acquisition-cache reuse, and truth-free scan-state linking;
- batch candidate orchestration with explicit linked/no-complete-chain/cost-skipped/internal-error outcomes, scan-derived target epochs, chain-quality triage, and pre-acquisition window/pixel cost limits;
- zero-acquisition reuse of preexisting target-sector production scans as positive-evidence triage before new moving-followup acquisition;
- cost-controlled hierarchical followup composition in which a validated followup mosaic scan can itself become the next discovery artifact, demonstrated by the field-008 s88→s61→s34 reviewable lead;
- automated cascade reseeding across target epochs with exact artifact recovery, cross-root acquisition/mosaic reuse, per-hop outcomes, and final joint scan-reuse validation.

Still open before scale-up:

1. **Batch closed-loop operation.** Per-candidate scheduling, cost limits, explicit no-chain/error outcomes, scan reuse, heuristic chain-quality triage, target-sector coverage preflight, one real two-candidate execution, and automated cascade reseeding now exist. Batch acquisition does not yet deduplicate overlapping windows across candidates, scan partial window sets as positive-only evidence, or adapt a global acquisition budget. Followup detections still do not update a tracklet covariance before planning later epochs.
2. **Batch acquisition/data lifecycle.** TESScut acquisition is sequential and unthrottled; a real pilot needs stronger checksum and partial-failure handling. Field-selection coverage queries have retry/delay/cache controls, but image acquisition does not yet enforce them. Raw cutouts also remain on disk after scanning, so large batches still need either chunked execution with manual cleanup or an evidence-safe retention/cleanup stage. Repeated TESScut downloads of the same cutout can differ only in valid FITS `CHECKSUM` card encodings while pixel/table data remain identical; exact file-byte hashes therefore bind a particular acquisition instance, not a stable archive content identity. A scale-up architecture needs canonical FITS identity or deterministic checksum normalization, while current scans must retain or re-scan the exact acquisition bytes they used.
3. **Scan kernel extraction.** CPU/GPU kernels remain inside experiment scripts. Extract them only after pilot throughput measurements show which interface is actually needed.
4. **Additional archives.** PS1/IGAPS validation remains expert-driven and posterior-guided; only ZTF has a generalized adapter.
5. **Mosaic scan sensitivity and edge completion.** The rectangular/mosaic unit has removed independent-tile splitting as the dominant completeness bottleneck. Strict-versus-fast solver choice and flux-1.5 selection losses have now been measured: solver choice is not the bottleneck, while confusion/low correct-path S/N dominate; candidate-list depth and edge exclusion each have only a one-trial single-fix upper bound. Remaining engineering choices are whether to apply the cheap depth/margin mitigations inside closed-loop replanning and whether confused-background preprocessing justifies its cost before scale-up.
6. **Formal coverage and false-alarm semantics.** Mining-pilot scan/control/injection statistics remain conditional empirical diagnostics, not all-sky probabilities. A first high-S/N false-chain control now exists through the mosaic loop and strongly rejects non-rank-1 triggers, but it is not a scan-volume control ensemble or formal global false-chain rate.
7. **Archive statistics.** ZTF aperture scores are empirical peak/center diagnostics, not calibrated archive-level false-alarm probabilities.
8. **Distributed execution.** The runner is sequential by design. Parallelism should be added at the epoch/acquisition layer after the correctness contract is stable.

## Next implementation gate

The controlled ten-field pilot is complete, but its zero physical chains are dominated by fixed-field coverage loss and must not be interpreted as a controlled non-detection. Do not expand to 30-50 additional fixed-center cutouts. The preferred spatial design remains hierarchical moving-followup, rectangular mosaics are the validated scan unit, the response-driven closed-loop artifact graph reproduces the TNO-2 regression chain without a frozen plan, and cascade reseeding is now automated and smoke-validated on cached field-008 artifacts. The first multi-candidate execution is also complete: field-008 rank 1 is a reviewable three-epoch lead, rank 2 is explicit target-coverage-incomplete, and sector 7 is ambiguous rather than confirming. The immediate implementation gate is lead-specific validation and scheduler hardening, not broader blind acquisition: model curved/orbital scan-state linking, update tracklet covariance as hops accumulate, archive-validate the lead without circular selection, represent partial-window positive evidence, and only then decide whether additional fields justify their acquisition cost.
