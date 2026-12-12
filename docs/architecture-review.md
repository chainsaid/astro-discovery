# Architecture and code review: TNO-2 reproduction

Reviewed commit: `5e55abb` (`main` after PR #16).

This review follows `docs/review-handoff.md`. It is a transition review: the repository currently contains a successful benchmark reproduction, and the question is what must change before it can support a general small-body discovery survey and a strict end-to-end evidence claim.

## Executive summary

The current science validation is unusually strong for a reproduction: blind scan candidates are consistency-filtered, cross-epoch linked, injection-tested, independently recovered in several archival datasets, and checked with extensive controls. The code is also much better documented than a typical research prototype.

The main architectural risk is not numerical correctness of the many positive controls. It is **evidence lineage**. The blind chain exists, but the production image-level measurements used downstream are selected in `image_likelihood_measurement.py` by proximity to benchmark truth rather than by consuming the blind chain output. In Sector 59 that truth-selected starting candidate differs from the blind production-chain candidate by about one pixel and a small velocity change. This does not prove the result is wrong; it means the current repository cannot yet prove a fully blind chain from scan candidate -> astrometric measurement -> orbit posterior -> archival validation.

The second major theme is that the experiment is still a collection of powerful but flat scripts. Important astrometric, noise, orbit, archive, and false-alarm logic is duplicated or embedded in command-line workflows. Before all-sky scale-up, the repository needs a small number of stable, schema-versioned interfaces and a reproducible run manifest, not merely more scripts.

## Findings

### P0 -- evidence integrity and blind-chain lineage

#### 1. Production image-level measurements are truth-selected rather than blind-chain-linked

**Severity:** critical evidence-lineage issue
**Files:** `experiments/tess-tno2-sector19/image_likelihood_measurement.py:159`, `production-chain-validation-metrics.json`, `matched-filter-scan-metrics-s*.json`

`candidate_near_truth()` chooses the scan match with minimum `position_error_px` relative to benchmark truth. The output honestly labels the measurement as benchmark-target-selected, but downstream orbit posteriors consume these measurements. The implementation does not consume `production-chain-validation-metrics.json` or otherwise prove identity with the blind production chain.

The numerical consequence is currently small but real:

| sector | blind production-chain candidate | truth-selected measurement seed |
| --- | --- | --- |
| s19 | `(48, 31, vx=-2.64, vy=0.00)` | same |
| s59 | `(40, 43, vx=-2.68, vy=-0.04)` | `(40, 42, vx=-2.72, vy=+0.04)` |
| s73 | `(50, 43, vx=-2.68, vy=-0.08)` | same |

The s59 seed is a neighboring normalized-scan peak, not the exact raw-scan candidate used by the production chain. It is very likely the same physical object, but the strict audit chain is broken: the measurement upgrade was selected using the answer.

**Recommended closure:** make `image_likelihood_measurement.py` consume the top physical chain from `production-chain-validation-metrics.json` and the same raw-scan statistic/grid that generated it. Store immutable candidate IDs/epoch ranks in each measurement artifact. Move all benchmark matching to a separate post-hoc scoring stage. Then rerun the image-level measurements, posterior, and posterior-dependent archival scans.

#### 2. Benchmark truth is co-resident with production scan and validation code

**Severity:** high architectural risk
**Files:** `pilot.py:13`, `blind_search.py:18,518,822`, `matched_filter_scan.py:20`, `ps1_extended_validation.py:240,299`

`pilot.py` contains the published marker positions and is imported by blind scan modules for shared utilities. `blind_search.py` computes truth matches in the same process that performs discovery. `ps1_extended_validation.py` loads MPEC truth before scanning even though it only uses it afterward. These patterns do not prove actual leakage, but they make leakage easy to introduce accidentally and hard to rule out by inspection.

**Recommended closure:** split the experiment into truth-free production modules and explicit `benchmark/` scoring modules. Production scan outputs should contain candidates and sufficient statistics only. A separate scoring tool can join those outputs to benchmark truth and emit clearly labelled post-selection diagnostics.

#### 3. Archive coverage selection uses a single center prediction, not the posterior uncertainty region

**Severity:** high for generalization, moderate for this benchmark
**Files:** `ztf_extended_archive.py:58-65,135-142`; analogous PS1 cone logic in `ps1_validate.py` / `ps1_extended_validation.py`

`PosteriorPositionPredictor` uses `cartesian_posterior_states(data, 1)[0]`, effectively one least-squares state, and `choose_season_rows()` tests whether that center position falls inside each exposure footprint. The run-brief requirements call for the uncertainty region to be covered. For TNO-2 the posterior spread is often small relative to the footprint, so this is unlikely to explain the current detections, but it is not a valid general archive-coverage model.

**Recommended closure:** define a posterior-cloud or covariance-envelope coverage contract. For each candidate exposure record center coverage, covered posterior fraction, maximum missed posterior radius, and whether the exposure was usable for validation. Use that contract consistently for ZTF, PS1, IGAPS, and future Subaru/HSC checks.

### P1 -- correctness and validation semantics

#### 4. PS1 validation has orbit-guided selection circularity and target-like hard-coded cuts

**Severity:** high statistical-design issue
**Files:** `ps1_validate.py:181,411-516,659`; `ps1_extended_validation.py`

The moving-pair search already filters to `20.2 < mag < 22.8`, a narrow range around the benchmark object. Tracks are then selected because they are consistent with the orbit/predictor, after which some are refit and evaluated. False-match controls and leave-one-night tests substantially mitigate this, but they do not turn the procedure into a formal independent confirmation experiment.

**Recommended closure:** freeze all selection cuts in a pre-registered run brief and record their provenance. If brightness cuts are retained, derive them from a documented survey/sensitivity model rather than benchmark magnitude. Build a forward-selection false-alarm model that includes the same orbit-consistency selection, rather than relying only on post-hoc nearest-neighbor controls.

#### 5. Generic PS1 astrometry breaks across RA = 0/360 deg

**Severity:** high for generalization, inactive for this benchmark
**File:** `ps1_validate.py:273`

`fit_linear_track()` fits raw RA with `np.polyfit()` and arithmetic means. A track crossing the RA wrap will produce incorrect slopes and positions. Several offset calculations elsewhere handle wrapping correctly, but this central track fitter does not. `pair_metrics()` also averages RA arithmetically.

**Recommended closure:** fit local tangent-plane coordinates around a wrapped reference RA, then convert back. Add a unit test near RA `0/360` deg.

#### 6. Time-scale handling is inconsistent across archives

**Severity:** medium for slow TNOs, high for general fast movers
**Files:** `ps1_validate.py:41`, `ztf_extended_archive.py`, `ztf_validate.py`, orbit propagation modules

PS1 explicitly converts TAI MJD to TDB JD. ZTF `obsjd` values are passed directly into topocentric/light-time orbit code without an explicit time-scale conversion or schema assertion. For the slow TNO this is likely subdominant to current uncertainties, but it is not acceptable in a general moving-object pipeline.

**Recommended closure:** introduce a typed epoch object or explicit `time_scale` metadata in every observation and archive row. Validate/convert at ingestion boundaries; never infer silently inside orbit code. Add cross-checks against known MPC astrometry timing conventions.

#### 7. Legacy ZTF night grouping still uses integer JD in one module

**Severity:** medium correctness debt
**File:** `ztf_orbit_refine.py:143`

The main validation splits now use `palomar_night_key()`, but `ztf_orbit_refine.py` still writes `night = int(floor(epoch))`. Even if this module is legacy, keeping inconsistent grouping in the tree invites accidental reuse.

**Recommended closure:** either retire the legacy module or route all night assignment through one observatory-aware utility with unit tests around UTC noon/midnight boundaries.

#### 8. CPU/GPU numerical equivalence coverage is too narrow

**Severity:** medium
**File:** `matched_filter_scan.py`; `tests/test_matched_filter_scan.py`

There is a useful small CPU/GPU regression test, but production uses float32 CUDA kernels against float64 CPU logic, curved offsets, large accumulation grids, and a downstream two-stage normalization path. The current test does not prove production-scale numerical equivalence or quantify normalization-rank sensitivity.

**Recommended closure:** add a deterministic production-shape regression comparing final scan cubes and surviving candidate sets, not only primitive values. Record dtype/accumulation semantics in scan artifacts. If float32 is retained, quantify its effect with injection/recovery tests.

### P2 -- architecture, reproducibility, and scale

#### 9. Flat scripts duplicate core algorithms and obscure interfaces

**Severity:** high architectural debt
**Examples:** orbit prediction logic appears in TESS, ZTF, PS1, IGAPS, and MPEC scripts; stacking/noise/scoring logic appears in `ztf_validate.py`, `ztf_orbit_refine.py`, and `ztf_posterior_scan.py`; posterior loading appears in several archive validators.

This is manageable at benchmark scale but will not survive all-sky scale-up or independent review. The current module graph also encourages scripts to import implementation details rather than stable interfaces.

**Recommended closure:** extract a small experiment package with layered modules:

1. `ephemeris`: time scales, observer states, orbit propagation, tangent transforms;
2. `imaging`: cutout preparation, resampling, noise/weight models, shift-stack statistics;
3. `scan`: CPU/GPU kernels, candidate extraction, consistency filters;
4. `linking`: cross-epoch chain fitting and control enumeration;
5. `archives`: ZTF/PS1/IGAPS query and validation adapters;
6. `evidence`: schemas, manifests, benchmark scoring, summary generation.

Do not generalize prematurely beyond these interfaces; the immediate goal is separation, not a large framework rewrite.

#### 10. Metrics artifacts are powerful but schema-less and manually wired

**Severity:** high for reproducibility
**File:** `paper_level_summary.py`

The summary script manually names and interprets many metric files. Artifact formats evolve by convention rather than versioned schema. Some keys are optional and interpreted differently across generations of the experiment. This makes reviewer-independent regeneration fragile.

**Recommended closure:** give each machine-generated artifact a schema name/version, code version, input manifest hash, seed, backend, and dependency versions. Treat older artifacts as immutable inputs or regenerate them; do not silently mutate semantics under the same filename.

#### 11. The catalog framework schema is much weaker than the PRD evidence model

**Severity:** high if the catalog framework is intended as the product spine
**Files:** `astro_discovery/__init__.py`, `docs/PRD.md`

The current catalog validator enforces identifiers, circular regions, capabilities, speed, and a few required fields. The PRD requires richer provenance: access terms, quality flags, dependencies, failure conditions, minimum evidence, controls, thresholds, resource limits, and explicit separation of negative evidence from missing data. Validation independence is currently approximated mostly by different instrument strings.

**Recommended closure:** either narrow the catalog framework's stated scope or implement the PRD schema. The most important additions are dataset provenance/access versioning, method environment/failure modes, hypothesis minimum-evidence contracts, and validation-independence relations beyond instrument name.

#### 12. External archive caches are not a complete reproducibility boundary

**Severity:** medium-high
**Files:** `ps1_validate.py`, `ps1_extended_validation.py`, `igaps_catalog_validation.py:33-43`, ZTF archive builders

The tree correctly avoids committing large cache files, but reproduction depends on live services and local cache state. IGAPS HTTP use is mitigated by pinned canonical table digests, yet that is brittle if upstream data are revised. PS1/ZTF caches are keyed by query text/coordinates but lack a unified manifest of service, query time, row counts, schema versions, and content hashes.

**Recommended closure:** create an input-manifest artifact for every validation run containing endpoint, query, timestamp, schema digest, row digest/count, cache path hash, and service version if available. Cache payloads should be immutable and content-addressed.

#### 13. The pipeline is documented but not executable as a single auditable run

**Severity:** medium-high
**Files:** experiment `README.md`, many `*-metrics.json` outputs

The README now documents long reproduction sequences, but they remain manual shell invocations. This is exactly where hidden state and accidental ordering dependence enter. The PRD already anticipates run briefs with catalog versions, controls, thresholds, and resource limits.

**Recommended closure:** add a small run driver that executes stages in dependency order, writes a run manifest, refuses to overwrite immutable outputs unless explicitly requested, and records command lines plus artifact hashes. It can remain local/single-node initially.

#### 14. Statistical semantics should be separated from detection statistics

**Severity:** medium
**Files:** scan/control metrics across TESS and archival validation

The repository is careful to call many z values empirical diagnostics rather than calibrated global false-alarm probabilities. Architecturally, however, the same fields often mix point detection statistics, scan maxima, control maxima, and population false-alarm language. This will become confusing when formal all-sky trials budgets are added.

**Recommended closure:** standardize names and types for `detection_statistic`, `local_empirical_z`, `scan_maximum`, `control_family_maximum`, `trial_count`, and `false_alarm_upper`. Keep raw sufficient statistics needed for later calibration.

## What is already strong

- The blind production chain itself has strong control separation, including exhaustive control enumeration.
- Validation uses night-disjoint subsets, leave-one-night-out tests, injections, preprocessing ablations, and strong/extended posterior sensitivity checks.
- The README is unusually explicit about what is independent, post-designation, marginal, or unavailable.
- The MCMC work is substantially stronger than typical research-code practice: checkpointing, formal split-Rhat/folded-Rhat/ESS diagnostics, independent-chain validation, and honest non-pass caveats.
- Dependency pinning and the review handoff are now in place.
- Tests cover many scientific regressions and archive edge cases, not only utility functions.

## Recommended refactor sequence

### Phase 0 -- freeze the benchmark evidence snapshot

Do not rewrite or delete existing metric artifacts. Treat them as the reproduction baseline and record their caveats.

### Phase 1 -- close the blind-chain lineage gap first

1. Change image-level measurement inputs to the production-chain candidates.
2. Emit candidate lineage IDs and scan-statistic provenance.
3. Move truth matching to a post-hoc scorer.
4. Rerun posterior and downstream ZTF/PS1 continuity checks.
5. Compare against current posteriors as a sensitivity analysis, not as a silent replacement.

This is the highest-value change because it directly affects the strictness of the scientific claim.

### Phase 2 -- establish schemas and run manifests before refactoring everything

Before extracting many modules, define the artifact and observation contracts: epochs/time scales, covariance representation, posterior sample identity, archive coverage, controls, and validation verdicts. This prevents a cosmetic refactor that preserves the same hidden coupling.

### Phase 3 -- extract shared ephemeris/imaging/scan modules

Use the current scripts as reference implementations. Move duplicated orbit prediction, tangent-plane transforms, stacking/noise logic, CPU/GPU scan kernels, and archive selection behind tested interfaces.

### Phase 4 -- only then scale toward all-sky search

After the lineage and interfaces are stable, design the all-sky GPU pipeline around throughput measurements, artifact streaming, checkpointing, and a formal trials/control budget. A flat-script scale-up would produce unreviewable output even if it were computationally successful.

## Decisions needed before implementation

1. Should the strict target claim be **fully blind through measurement and posterior**, or is **blind chain discovery plus benchmark-labelled measurement refinement** acceptable for the benchmark reproduction? For paper-level reproduction, the former is preferable.
2. Is the repository's next product a generalized discovery engine or primarily a reproducible TNO-2 experiment? The answer determines how much framework abstraction is justified now.
3. Should benchmark truth and post-designation MPEC/JPL material live in a separate package/directory with no production imports? Recommended: yes.
4. What is the minimum archive-coverage contract: center-only, posterior fraction, or full uncertainty envelope? Recommended: posterior fraction plus explicit missed-radius diagnostics.
5. How should mutable external archives be snapshotted for paper-level reproducibility when large pixels cannot be committed?

## Bottom line

The scientific results are real and substantial, but the architecture currently proves them as a carefully controlled benchmark reproduction with some truth-labelled measurement refinement, not yet as a fully auditable blind end-to-end discovery system. The first refactor should therefore not be a broad cleanup or an all-sky rewrite. It should be the narrow lineage fix that makes production-chain candidates flow directly into measurements, posteriors, and archival validation, with benchmark truth isolated to post-hoc scoring.
