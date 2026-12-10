# Astro Discovery: Project Requirements

Version: 0.1 (draft)  
Initial scope: searching public archives for moving Solar System objects

## 1. Goal and scope

Build a research workflow that continuously adds data, methods, and falsifiable hypotheses. When new images, a new detection method, or a new hypothesis becomes available, the system should identify which questions have become testable and turn promising combinations into reproducible experiments.

Start with one known moving object to test whether the three catalogs and two recurring jobs work together. The first milestone does not include a blind all-sky survey, a required model or cloud provider, a fixed scheduling cadence, or automated discovery announcements or observation submissions. A public repository does not grant redistribution rights: leave raw observations in their source archives by default, verify citation and redistribution terms, and check that commits do not expose credentials.

## 2. Three logical catalogs

| Catalog | Required fields | Limitations to record |
| --- | --- | --- |
| Data | Stable ID, version, institution, access URL, time range, sky coverage, data product, quality flags, and access and usage terms | Missing exposures, gaps, saturation, resolution, processing version, and observations available for independent checks |
| Methods | Stable ID, version, code and dependencies, inputs and outputs, supported signals, parameter range, test samples, and compute cost | Known failure conditions, false-positive classes, benchmark performance, and where those measurements apply |
| Hypotheses | Stable ID, version, reason the signal might have been missed, observable prediction, alternative explanations, minimum evidence, and rejection criteria | What prior-work and catalog checks have been done, what evidence is missing, and what would justify reopening the case |

Deduplicate records and keep provenance, version history, and reasons for changes. Experiments reference fixed versions; editing a catalog record must not change the inputs to a past run. Experiment records provide an audit trail and feedback, rather than forming a fourth knowledge catalog.

An example match:

- **Data:** multiple TESS full-frame images from an observing sector, with coverage checked separately for another epoch or instrument.
- **Method:** shift and stack images along a set of plausible tracks. An object moving along a trial track should produce a more concentrated source than in a stationary stack. An incorrect track can also accumulate residual starlight, so controls are required.
- **Hypothesis:** a region may contain a slow-moving source below the single-frame detection threshold. A real source should be consistent with one motion model in the discovery data, and that model should predict where to look in unseen images. If the holdout has insufficient depth, record the result as inconclusive.

## 3. Two recurring jobs

### A. Catalog curation

Track selected public archives, papers, and code. Verify provenance before adding, revising, or retiring records. Prioritize gaps reported by discovery runs: a candidate may lack a second epoch, a method may be untested in crowded fields, or a hypothesis may lack a way to distinguish competing explanations.

### B. Discovery

1. Revisit only combinations affected by new or updated records. Deduplicate by the three record IDs and versions. Do not queue identical inputs twice; reopen a combination only after a material change in its records or experimental configuration.
2. Check whether the observations cover the relevant times and positions, the signal is potentially detectable, the method suits the cadence and range of motion, and independent observations are available. A combination without independent coverage can be explored, but should not enter the queue for independent validation.
3. Rank eligible combinations by novelty, strength of the available validation, and cost. Check existing catalogs, papers, and archive records to distinguish known objects, already documented observations, and potentially new observations. Where nothing qualifies, record the gap for curation.
4. Write a run brief for each selected combination and perform a small experiment with a resource limit. Start with manual or small-batch execution. Support pausing, resuming, and skipping. Do not treat exhausted budgets or failed downloads as evidence against a hypothesis.
5. Link the outcome back to the relevant records. Add a newly identified artifact to the methods catalog, send missing verification imagery to curation, and keep rejected predictions and the conditions under which they failed in the hypotheses catalog.

**Run brief:** Record catalog IDs and versions, the prediction under test, alternatives, discovery and holdout data, baseline and negative controls, criteria for passing, rejection, or an inconclusive result, and resource and stopping limits. Set thresholds before inspecting holdout data.

## 4. First experiment

### 4.1 Benchmark with an ephemeris: recover a known object

1. Use [MAST TESScut](https://mast.stsci.edu/tesscut/) to locate an observing sector that covers a known target. Select a target with enough usable exposures, motion through usable pixels, and adequate detectability. Record query or download parameters, file IDs, and checksums in a manifest.
2. Use [JPL Horizons](https://ssd.jpl.nasa.gov/horizons/) to obtain an ephemeris for the observing platform. Record the observer location, exposure midpoints and time standard, coordinate frame, and sky-to-pixel transformation. Do not substitute a geocentric ephemeris for an observer at TESS.
3. Apply the same quality cuts to all three stacks: stationary, along the known track, and along an incorrect track. Compare signal-to-noise, positional residuals, and peaks in the negative controls. Check for bad pixels, residual starlight, and poor exposures. This benchmark evaluates recovery with a trajectory supplied in advance.
4. Inject synthetic moving sources across a range of brightnesses and speeds and measure recovery on representative backgrounds. Run controls without injections and count false positives. Record the injection ranges, random seed, trial-track count, and decision thresholds. Assess a peak in the context of the full search, including the number of tracks tested.

### 4.2 Blind-search exercise and holdout validation

Search images that are not centered along the known object's track. Withhold the target name, ephemeris, and validation images from the search. Fit the motion using discovery data only, then freeze predicted positions, times, and uncertainty regions before inspecting images not used for the search or fit. Data from another instrument or an independent epoch may support validation. If the holdout observations cannot distinguish the predictions, record the result as inconclusive. If holdout data have been used for tuning, select a fresh holdout.

Known-object recovery and synthetic injections validate the workflow; neither is a discovery. The target, observing sector, second archive, and compute budget will be selected before the run. This document does not claim a usable match or a measured result.

## 5. Evidence and deliverables

| Status | Minimum evidence |
| --- | --- |
| Candidate | A signal meets the search criteria; candidate positions and run records are saved |
| Independently validated | Holdout observations support the frozen prediction, with checks for common artifacts and matches to known objects |
| Ready to report | Provenance, scope of prior-work checks, controls, and reproduction materials are complete and have been reviewed by a person |
| Rejected or inconclusive | Record separately: rejection requires a test sensitive enough to rule out the prediction; an inconclusive result records the missing evidence and what would justify reopening it |

Classify outcomes as a potentially new object, an additional historical observation of a known object, a quantified method improvement, or a negative result within stated limits. Failure to match a catalog entry does not establish novelty. An object's existence, its orbit, and its physical classification are separate claims; state what the evidence supports for each.

An experiment package includes the run brief, input manifest, code and dependency versions, parameters and commands, logs, candidate table and control results, and validation and limitations. Another researcher should be able to rerun the experiment from these materials without asking the AI what it did.

## 6. MVP acceptance checklist

- [ ] Each catalog has at least one real record with a traceable source and a citable version.
- [ ] Editing a record triggers only affected combinations. Submitting the same version again does not add another job.
- [ ] The known-object benchmark can be rerun with pinned code, inputs, and parameters, yielding all three stacks.
- [ ] The run records injection recovery, false positives from controls, and the holdout result or the specific missing evidence.
- [ ] At least one gap from an actual run is fed back to curation. Failures and inconclusive results are not labeled as discoveries.
- [ ] A person can review the experiment records. Acceptance does not depend on finding an unknown object or automatically submitting observations.

Consider expanding the search area or speed range, adding archives, or scheduling runs only after the first workflow is working.
