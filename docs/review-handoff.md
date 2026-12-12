# Code and architecture review handoff

**Purpose.** This repository currently contains two related but loosely coupled systems: a small, general-purpose catalog/matching framework in `astro_discovery/`, and a much larger TESS TNO-2 reproduction experiment in `experiments/tess-tno2-sector19/`. The reproduction experiment is the main scientific artifact. It is a benchmark re-recovery and validation chain for a known object, not yet the new-object survey described in [the small-body discovery scope](small-body-discovery.md).

Use this note as the map for a first code and architecture review. It describes what each layer is supposed to guarantee, where evidence boundaries are enforced, and which architectural questions should be resolved before productionizing the search.

## Recommended review order

1. [Project README](../README.md), [workflow](workflow.md), and [small-body discovery scope](small-body-discovery.md) for intent and terminology.
2. `astro_discovery/__init__.py` and `astro_discovery/__main__.py` for the immutable catalog, SQLite matching, and outcome model.
3. [Experiment README](../experiments/tess-tno2-sector19/README.md) for the evidence chain and exact reproduction commands.
4. The experiment pipeline in the order below, rather than alphabetically.
5. `paper-level-validation-summary.json` only after reading the scripts: it is a generated rollup, not the primary evidence definition.

## Architecture map

| Layer | Main files | Responsibility | Important contract |
| --- | --- | --- | --- |
| Catalog framework | `astro_discovery/__init__.py`, `astro_discovery/__main__.py` | Validate append-only data/method/hypothesis records, incrementally match changed versions in SQLite, record human outcomes | Catalog records are immutable; a `ready` match means ready for human review, not detected or novel |
| TESS retrieval and star subtraction | `pilot.py`, `gaia_pilot.py`, `gaia_starfield.py`, `tess_ephemeris.py` | Download/cut TESS data, subtract or mask the static Gaia star field, preserve spacecraft geometry | Raw FITS cubes and large caches stay out of Git; correct TESS cutout WCS is the celestial WCS from the aperture/header extension used by the scripts |
| Blind discovery scan | `blind_search.py`, `blind_curve_search.py`, `matched_filter_scan.py`, `curve_refine.py` | Scan residual cubes over linear/curved moving-object trial paths without using the known benchmark answer during candidate selection | Published truth/MPEC positions are post-selection diagnostics only; they must not select candidates |
| Scan calibration and false alarms | `false_alarm_calibration.py`, `false_alarm_ensemble.py`, `blind_curve_false_alarm.py`, `chain_false_alarm.py`, `production_chain_validation.py` | Estimate empirical scan noise, displaced/random-path controls, scrambled-chain controls, and exact control ensembles | Control maxima are conditional empirical diagnostics, not calibrated global all-sky false-alarm probabilities |
| Orbit inference | `orbit_fit.py`, `orbit_ephemeris.py`, `orbit_state_fit.py`, `orbit_state_posterior.py`, `joint_state_posterior.py`, `independent_posterior_convergence.py` | Fit planetary-perturbed Cartesian states, sample posteriors, diagnose convergence, propagate predictions | Osculating elements are epoch-dependent; compare elements only at a common epoch under the same force model. Production PS1 inputs are compressed within-night observations despite detection-level cross-checks |
| ZTF validation | `ztf_validate.py`, `ztf_extended_archive.py`, `ztf_posterior_scan.py`, `ztf_subset_validation.py`, `ztf_injection_recovery.py`, `ztf_ablation_validation.py`, `ztf_cross_filter_check.py`, `ztf_empirical_track_crossfilter.py` | Query public ZTF metadata/cutouts, scan posterior tracks, split by Palomar night, run injections and preprocessing ablations | These tests are posterior-guided archival validation, conditional on the TESS+PS1 arc; they are neither an all-sky search nor precision orbit refits. Palomar nights must not be split at integer JD |
| Pan-STARRS validation | `ps1_validate.py`, `ps1_extended_validation.py`, `ps1_orbit_validation.py`, `ps1_detection_orbit_crosscheck.py`, `ps1_orbit_sensitivity.py` | Recover within-night moving tracks from PS1 catalogs, extend the arc, and test compression/orbit sensitivity | MPEC positions are used only after frozen scans for scoring/recovery assessment, not as scan inputs |
| INT/IGAPS validation | `igaps_archive_probe.py`, `igaps_catalog_validation.py`, `igaps_orbit_consistency.py`, `igaps_population_control.py` | Test the single-night INT/IGAPS source and local moving-population false-alarm controls | This is independent positional/photometric evidence relative to the predicting arc, but one short night cannot measure slow motion or confirm an orbit by itself |
| Post-designation checks | `jpl_smallbody_identification.py`, `mpec_crosscheck.py`, `mpec_orbit_diagnostic.py`, `ztf_official_track_audit.py` | Compare the recovered object with JPL/MPEC identity and official astrometry | These checks diagnose identity/systematics after selection; they are not independent blind validation |
| Rollup | `paper_level_summary.py`, `paper-level-validation-summary.json` | Compactly collect committed metrics into one machine-readable summary | The JSON is generated and should be regenerated, never manually edited |

## Evidence and artifact rules

- Machine-generated experiment metrics are compact single-line JSON and marked generated in `.gitattributes`.
- Do not commit raw FITS cubes, `npz` image/chain caches, cache directories, downloaded catalogs, or SQLite state. Posterior scan inputs and validation provenance are represented by compact committed JSON artifacts.
- Candidate selection must remain blind to benchmark truth. Truth, JPL, and MPEC comparisons belong after freezing candidates/predictions and must be labelled post-selection.
- A metadata overlap is not observational coverage unless footprint, sensitivity, image quality, and product availability are also checked.
- A null result in data that injections show are too shallow is inconclusive, not evidence against the object.

## Current reproduction state

The current main branch has a substantial benchmark evidence chain: multi-epoch TESS recovery, exact conditional chain-control ensembles, an extended TESS+PS1 Cartesian posterior with independent-chain convergence checks, posterior-guided PS1/ZTF validation across multiple seasons, INT/IGAPS association checks, and newly public pre-opposition 2026 ZTF zr validation. The same 2026 window contains no public zg target-field rows, so a 2026 cross-filter test is presently unavailable.

The major scientific caveats remain explicit: no executed all-sky survey, no calibrated global false-alarm probability, no full non-Gaussian image-likelihood posterior, no Subaru confirmation, and residual approximate covariance in compressed archival inputs.

## Environment

The framework CLI is standard-library Python. The experiment environment used for the current results is pinned in `../requirements-experiment.txt`; optional CUDA scan dependencies are in `../requirements-gpu.txt`. The validated interpreter is Python 3.12. GPU scans require a CUDA-12-compatible NVIDIA driver but do not require changing the host driver.

Basic checks from the repository root:

```sh
python -m astro_discovery validate
python -m unittest discover -s tests -q
python -m compileall -q astro_discovery experiments tests
git diff --check
```

## Architectural questions to resolve before generalizing

1. **Framework/experiment coupling.** The catalog matcher and the TNO experiment are only loosely connected. Experiment outcomes are committed as metrics and catalog versions, but the pipeline is not driven by match keys or a formal experiment execution contract.
2. **Package boundaries.** Most astronomy logic lives in 57 flat scripts under one experiment directory. Reusable components should become tested library modules with thin command-line entry points before adding a second search target.
3. **Data model.** Exposures, cutouts, tracks, orbit states, controls, and validation roles are represented implicitly in script-specific JSON. A schema-versioned shared data model is needed for independent review and reuse.
4. **Reproducibility of external queries.** TAP/MAST/IRSA/PS1/IGAPS responses can change as archives are updated. Metrics record provenance, but not every service response is content-addressed or committed as a small immutable fixture.
5. **CPU/GPU equivalence.** CUDA and numba paths need explicit numerical cross-checks on representative inputs; GPU availability is not part of normal CI.
6. **Coverage model.** The generic catalog uses circular sky/time envelopes. Real search readiness needs exposure-level footprints, limiting magnitudes, quality flags, velocity limits, masks, and uncertainty-region coverage.
7. **False-alarm semantics.** Several control statistics are empirical conditional maxima. They should not be promoted to a global false-alarm probability without a formal trials model over the actual search space.
8. **Scale.** The current pipeline demonstrates correctness on cutouts. An all-sky run needs a production dataflow for download, caching, distributed GPU execution, checkpointing, and failure recovery, not just a faster scan kernel.

## Suggested first refactor after review

Keep the scientific pipeline frozen as the benchmark reference, then create a small production search core beside it: typed exposure/track/orbit schemas, a scan backend interface with CPU and CUDA implementations, explicit control-generation contracts, and a runner that writes content-addressed artifacts. Port one validation stage at a time and keep numerical regression tests against the frozen benchmark outputs.

## Review outcome

The detailed architecture/code findings are in `architecture-review.md`. Its highest-priority conclusion is narrower than the preliminary refactor suggestion above: first close the blind-chain-to-measurement lineage gap in the existing reproduction, then schema/manifest the pipeline, and only then extract the production search core.
