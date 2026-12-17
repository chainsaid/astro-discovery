# Round-3 mining campaign — closing report

**Verdict: zero real leads. The first sub-threshold chain in three rounds
appeared (field-029 rank-5, score 18.6) and was falsified as a noise
coincidence by oracle-controlled orbital validation — the defense-in-depth
triage had already refused it without human intervention. Round-3's durable
products are economic: the confirmation-cost ceiling is now measured in bytes
and scan-time, the untestable population is quantified, and the recovery
paths are ranked by physical availability.**

## What round-3 set out to do

1. velocity-precision-v2: quantify how much followup fan cost better discovery
   velocity precision could save (the round-2 bottleneck).
2. acquisition-rate-limit-resilience: make window downloads survive MAST 429s.
3. residual-candidate-sweep: close every v3 candidate left in retriable error.
4. cost-skipped-recovery: re-test the cost_skipped population or document it.
5. closing report (this document).

## Outcomes by investigation

### velocity-precision-v2 — completed, mostly a hard ceiling

- Median velocity error 0.017 px/day is already below grid quantization scale
  and noise-limited: sub-grid refinement is measurably useless.
- A 2x improvement is available only from consecutive-sector joint baselines
  (~half the fields have the geometry); it would quarter fan area and make
  7/9 of the hard cost-skipped population testable *in those fields*.
- The rest is a documented physical ceiling at TESS cadence.
- Artifact: experiments/tess-tno2-sector19/artifacts/velocity-precision-v2-feasibility.json

### acquisition-rate-limit-resilience — completed and validated in production

- Machine-wide 3-slot semaphore + backoff + courtesy gap in tesscut acquisition.
- Zero HTTP 429 events in any shard log since deployment; previously-failing
  batches ran to completion; two truncated cutouts re-downloaded cleanly.

### cost-skipped-recovery — completed as documented-untestable

Key measurement: **followup windows are full-frame 85×85 TESScut cutouts**
(0.2–1.5 GB each depending on sector cadence), so fan cost is byte volume,
not window count. A 50-window fan is 10–75 GB of downloads plus 50 full-frame
GPU scans — more expensive than the entire discovery that produced the
candidate. The cap-48 lift was implemented, measured, and reversed: the whole
cost-skipped population (fans 50–902 windows) exceeds even the doubled cap,
so the lift recovered zero candidates at multiple times the cost. Fans are
documented with exact counts in
experiments/tess-tno2-sector19/artifacts/cost-skipped-recovery-v1.json.
Coverage logic is now cap-relative so future cap changes re-evaluate correctly.

The real recovery paths, in leverage order: right-sized windows (hardcoded
85px today — the cheapest architectural fix), consecutive-sector joint
velocity fitting where geometry allows, and a hard noise-floor ceiling for
the remainder.

### residual-candidate-sweep — final status below

### residual-candidate-sweep — completed: 44/44 fields terminal, zero errors

Final inventory (2026-12-17, campaign summary regenerated cleanly):

- **44/44 fields have terminal campaign outcomes; zero candidates remain in
  any error status.** 63 candidate outcomes total: linked 21, cost_skipped 22,
  gpu_memory_exceeded 9, target_coverage_incomplete 7, unchainable_response 4.
- All 21 linked chains sorted by score: 18.6 (field-029 r5 — falsified, see
  below), then 38.0, 38.2, 43.6, 54.2, 57.3, 69.1, 71.2, 73.1, 74.3, 85.1,
  89.1, 131.2, 140.4, 217.4, 296.4, 329.5, 405.4, 442.5, 835.8, 2056.0.
  **Every chain except the falsified one scores above the reviewable
  threshold of 25 — zero reviewable leads.**
- The sweep surfaced and fixed three production bugs worth recording:
  non-atomic JSON writes corrupted by VM kills (now atomic tmp+rename
  everywhere), provenance-mismatched stale cutouts deadlocking retries
  instead of re-acquiring (now re-acquire), and deterministic GPU-memory
  ceiling failures burning infinite retry budget (now terminally classified
  as gpu_memory_exceeded — 9 candidates, a documented T4 hardware ceiling
  consistent with the round-2 mosaic-tiling future-work item).
- Session-sleep VM restarts were the largest throughput killer: batches are
  tens of minutes and restarts were hourly, so progress was net-negative
  until continuous-uptime monitoring was established. Lesson recorded in
  the experience log.


## The field-029 event — the program's closest approach to a lead

Chain statistics: score 18.6 (threshold 25; TNO-2 oracle 5.7; noise floor
224+), alternative ratio 2.06, linked distance 40.8 AU. On score alone this
was the first reviewable-surface chain in three rounds.

Red flags before any human looked at it: both followup-epoch anchors were
consistency-failed noise-level peaks; the s72 position residual was 3x the
linking tolerance; the rho score curve decreased monotonically into the
distance-grid boundary — the exact field-008 noise signature. Production
triage held it at unconfirmed_or_rejected on those flags alone.

The oracle-controlled orbital verdict (same machinery that falsified
field-008 and validated TNO-2): least-squares two-body fit chi2 4826, s45
normalized position residuals −57/−28 sigma, rate residuals 13–19 sigma —
no bound orbit connects the three measurements. **Falsified as noise
coincidence**; artifact experiments/tess-tno2-sector19/artifacts/field029-rank5-orbital-verdict.json.

Methodological significance: the round-1 rule "linking score can never
confirm; only global orbital consistency filters" was stress-tested by
nature itself and held. The score threshold alone would have admitted this
chain — the triage flags are what stood between it and a false lead.

## Operational lessons (all in docs/experience-log.md, round-3 section)

- Price fans in bytes and scan-time, not window count (the cap-48 reversal).
- Cache compression is only safe with transparent restore-on-access.
- Lifecycle cleanup belongs to the process that knows the lifecycle.
- Parallelism that doesn't parallelize the bottleneck only multiplies working set.
- Throttles need adoption semantics and time-based forced resume.
- Economic verdicts must record the price they were decided at.

## Explicit pause point

If the program resumes, in priority order:

1. **right-sized followup windows** — derive window size from actual position
   uncertainty instead of hardcoded 85px full frames; this is the only lever
   that attacks confirmation cost by a factor rather than a fraction, and it
   is pure software.
2. consecutive-sector joint velocity fitting (2x precision where geometry
   allows; feeds lever 1 by shrinking uncertainty itself).
3. orbital validation as a standard pipeline step for any chain scoring
   below the reviewable threshold (currently it is an offline verdict tool;
   field-029 shows the score surface alone admits noise).
4. the near-threshold chain population (now including field-029) as a
   gate-calibration study.
