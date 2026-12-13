# Project principles

These principles govern all work in this repository. They exist so that every
result can be justified (`有理有据`), and so that the project evolves
incrementally instead of through unverifiable rewrites.

## 1. Evidence-based execution

Every scan, link, followup, injection, or validation execution must record what
it used: input artifact hashes, method record versions, and parameters. If a
result cannot name its exact inputs, it is not evidence and must not be cited.

## 2. Data misuse is an algorithm bug

If data is used incorrectly, the algorithm is wrong. Fix the algorithm and
record the fix as a new method version. Never copy, patch, or re-derive data to
make a wrong algorithm look right. Never tune data or thresholds to make a
marginal candidate look better.

## 3. Data records are pure registration

A catalog data record describes what the data *is*: identity, provenance,
coverage, intrinsic properties (hashes, shapes, measured quality), and inherent
limitations. Analysis results — candidates, chains, scores, quality flags,
validation outcomes — never go into data records; they belong in hypothesis
records and experiment artifacts. Editing a data record means correcting or
completing registration, not accumulating analysis state.

## 4. Truth-free production selection

Production scan/chain/measurement/archive selection must not use benchmark
truth, MPEC, or JPL ephemerides. Truth belongs only in post-selection sidecars
and scoring. If a stage needs truth to decide whether to run, the pipeline is
leaking answers.

## 5. Claims require calibration

No capability claim without injection evidence; no candidate claim without
control evidence. A scan score is an empirical maximum, not a false-alarm
probability. A `reviewable_lead` stays a lead until independent epochs and
archive evidence confirm it — weak or marginal consistency must be reported,
not smoothed over.

## 6. Incremental change

Work proceeds in small, reviewable PRs. The TNO-2 regression must reproduce
exactly (scan chi2, production-chain ranks) after any change to shared code.
Large rewrites are prohibited when a small fix achieves the goal. When new data
is collected or an algorithm is developed, it is cataloged as a
data/method record in the same change.

## 7. Explicit negative and skipped outcomes

Geometrically incomplete scans, cost-skipped candidates, and failed stages are
recorded as explicit outcomes — never silently dropped, and never reinterpreted
as physical non-detections. Absence of evidence requires a completeness model.
