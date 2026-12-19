# Astro Discovery

**An AI-assisted workflow for finding overlooked signals in public astronomical archives and making them independently testable.**

A survey can miss an object because it is too faint, moves too slowly, or passes through a crowded star field. Astro Discovery keeps track of three things: what has been observed, what the available methods can detect, and which hypotheses are worth testing. When a record changes, the system revisits the affected combinations to see whether a previously untestable question can now be investigated.

## Three catalogs, two recurring jobs

| Catalog | Question it answers | First example |
| --- | --- | --- |
| Data | Where and when did we observe, and is the coverage and quality sufficient? | TESS full-frame images and quality flags for an observing sector |
| Methods | What signal can we detect, and what can produce false positives? | Shift and stack images along trial tracks, then check for residual starlight |
| Hypotheses | What should we observe if the hypothesis is right, and what would rule it out? | A faint, slow-moving object missed in individual frames should appear near its predicted position in independent images |

- **Curation** tracks archives, papers, and code, updates records with sources, and fills gaps identified by experiments.
- **Discovery** matches new or revised records across catalogs. It screens for coverage, detectability, method fit, and independent validation before running small experiments. Candidates, false positives, and failed runs all inform the next round of curation.

The catalogs are logical divisions and can live in this repository. AI can help search sources, write code, run experiments, and organize evidence. Scientific claims depend on observations, controls, and human review.

## First milestone

Recover a known moving object from [TESS imagery at MAST](https://mast.stsci.edu/tesscut/). Use positions from [JPL Horizons](https://ssd.jpl.nasa.gov/horizons/) for a benchmark with a known trajectory. Compare a stationary stack, a stack along the expected track, and a stack along an incorrect track. Then run injection–recovery tests and a blind-search exercise: withhold the answer from the search, freeze its candidate predictions, and only then open the holdout images.

The milestone tests whether the workflow can be reproduced and distinguish real signals from artifacts. Recovering a known object is a benchmark, not a new discovery. An independently unverified signal remains a candidate.

## Project status

The manual research workflow is available now: three catalogs, incremental matching, and an outcome log. The TESS TNO-2 pilot now performs **multi-epoch reproduction with independent archival validation**: blind curve-aware scans recover the benchmark moving candidate in Sectors 19, 59, and 73, the production chain has zero exceedances in the exact 2,755,036-mixture circular-shift control ensemble, the chain is fitted with a planetary-perturbed Cartesian orbit posterior, and posterior-guided searches recover independent Pan-STARRS and ZTF evidence. Including all eight independently recovered Pan-STARRS nights in the posterior makes the 2023 ZTF zr window positive under conservative controls, while cross-season scans remain positive across the combined 2020-2024 zr archive and the 2025 opposition season with fixed-position zg support. A detection-level Pan-STARRS cross-check keeps the primary orbital-element offsets within the posterior 68% intervals and passes sub-arcsecond whole-night omission checks. Remaining caveats include the control-limited sparse late-2023 subset, non-independent 2023 zg scan significance, residual shared/systematic PS1 covariance despite the detection-level cross-check, no executed all-sky survey, no calibrated global false-alarm measurement, no full non-Gaussian image-likelihood posterior, and no Subaru confirmation. Neither catalog curation nor the discovery scan is scheduled. A mining-pilot architecture now exists for controlled search pilots, including scan-matched injection calibration, automated known-object/artifact screening, screened ZTF archive validation, and cached ecliptic-grid batch field selection. The first fixed-field pilot completed scan/injection execution but its cross-epoch geometry diagnostic showed that fixed-center 85-pixel cutouts could not retain sampled scan-domain movers across the v0 epoch sets. A TNO-2 truth-free propagation gate now favors hierarchical moving-followup: scan-corrected linear and zero-radial two-body propagation both placed later chain positions inside an 85-pixel followup half-width, while raw scan coefficients missed by thousands of pixels. A detection-specific tracklet-response diagnostic now shows sharp local velocity response but no finite standalone single-sector distance estimate after scan-linear-velocity marginalization. A circular-opposition triage prior nevertheless gives TNO-2 a model-dependent 55.85±0.35 AU distance scale. Multi-window execution through 3 sector-59 and 8 sector-73 windows reproduced the regression chain, but physical injection showed that independent 85-pixel tiles were not complete scan units. Rectangular mosaics stitched from raw-grid-aligned tiles now recover TNO-2 through truth-free scan-state linking (0.041/0.057 px post-selection position agreement), raise flux-1.5 single-scan-unit injection coverage from 5/20 to 19/20 trials, and strongly reject high-S/N non-rank-1 control chains. Strict rank-revealing ePSF reanalysis exactly reproduces the fast-solver mosaic candidate lists and flux-1.5 injection recovery mask, so solver choice is not the remaining sensitivity bottleneck. Flux-1.5 scan-loss decomposition shows 12/20 low correct-path S/N, 5/20 same-velocity confusion, and only one each of edge exclusion, local suppression, and candidate-depth loss. A response-driven closed-loop artifact graph now emits scan tracklet response, replans followup windows without a frozen TNO-2 plan, reuses only semantically matching immutable acquisitions, and reproduces the regression chain. Batch orchestration now schedules production candidate ranks independently with explicit linked/no-complete-chain/cost-skipped/coverage-incomplete/internal-error outcomes and pre-acquisition window/pixel cost caps. The first cost-controlled multi-candidate execution produced a non-benchmark field-008 reviewable lead: hierarchical s88→s61→s34 mosaic followup gives two independent consistency-passing followup epochs, joint score 19.61, rho 116.47 AU, a 3.44× nearest-alternative margin, and SkyBoT clearance at all three epochs. It remains a lead rather than a confirmed object because the s34 detection is weak, linking is still linear rather than orbital, false-alarm calibration is incomplete, the sector-7 fourth-epoch test is ambiguous/consistency-failed rather than confirming, a subpixel-shifted sector-34 rescan shows the marginal consistency gate is not robust, and first ZTF zr/zg digging shows no significant center detection (maximum center z 1.22/1.06). Cascade reseeding is now automated and cache-validated on field-008 artifacts: the scheduler propagated s88 rank 1 through s61 rank 1 to shifted-s34 rank 9 without new acquisition, while final joint triage correctly retained the marginal s34 consistency caveat. Curved/orbital scan-state linking, archive validation, partial-window positive-evidence semantics, cross-candidate acquisition deduplication or lifecycle cleanup, a global adaptive budget, calibrated chain-rejection thresholds, and confusion-dominated sensitivity mitigation are the next gates before scale-up.

## Where things stand (session orientation)

**The investigation checklist `investigations/*.json` is the authoritative record of what is done, what is open, and what evidence backs each verdict** — read it first, not chat history. Round closing reports live in `docs/mining-pilot-*-report.md`; accumulated lessons in `docs/experience-log.md`.

Current state as of round-5 (2026-12-19):

- Round-4 (cross-archive split, TESS discovery + ZTF confirmation) closed: oracle-validated end to end (TNO-2 blindly re-recovered in real ZTF data, z=8.14); the confirmation pipeline terminally resolved all 31 v3 candidates with zero positives — the round-3 "unaffordable" population really was noise. Details in `docs/mining-pilot-round4-report.md`.
- Round-5 (wide-area discovery campaign) closed: **87.5 deg² of ecliptic TESS coverage scanned (420 pointings × 3 cross-year epochs, 1254 successful scans), zero real candidates.** 609 single-epoch candidates → 142 formal cross-epoch chains → all killed by the orbit chi2 test (best chi2/dof 156 vs ~1 for a real mover) with zero human review. Optimistic density angles are excluded; converting the null into a quantitative density upper limit awaits campaign-scale injection-completeness measurement (top open follow-up). Details in `docs/mining-pilot-round5-report.md`.
- The scan/lineage/archive machine itself is the validated positive result: a 1.25 TB streaming campaign ran unattended (auto-recovering from repeated VM restarts), with zero false positives at production scale.
- Open follow-ups in priority order: (1) campaign-scale injection completeness; (2) instrument-agnostic config-layer completion (`investigations/instrument-config-layer.json`); (3) graceful-degradation scan hardening for fully quality-rejected epochs; (4) southern-declination confirmation gap (needs DECam/Blanco); (5) LSST/Rubin migration — the architecture's intended long-term home.
- Intermediate-data recovery: round-4 derived layer in release asset `round4-derived-layer-2026-12-17`; round-5 campaign scan/chain metrics in release asset `round5-campaign-derived-2026-12-19`. Extract into `experiments/tess-tno2-sector19/` to restore state. Raw frames and caches are re-downloaded, never archived.

## Quick start

From the repository root, using Python 3.10+ (standard library only for the framework):

```sh
python -m astro_discovery validate
python -m astro_discovery discover
python -m astro_discovery status
python -m unittest discover -s tests -v
```

The seed search brief is blocked on independent data. A second unchanged discovery run evaluates zero combinations. This gate applies to validation readiness; the observational pilot is a separate, explicitly exploratory run.

- [Workflow and catalog conventions](docs/workflow.md)
- [Code and architecture review handoff](docs/review-handoff.md)
- [Mining-pilot architecture](docs/mining-architecture.md)
- [Sector 19 pilot, code, controls, and measurements](experiments/tess-tno2-sector19/)
- [Read the project requirements](docs/PRD.md) for catalog fields, matching rules, and experimental acceptance criteria.
