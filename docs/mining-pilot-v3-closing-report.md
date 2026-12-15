# Powered mining pilot v3 — closing report

**Verdict: zero reviewable leads across every candidate tested to completion,
in both the re-gated v2 sky (phase A) and the new ecliptic sky (phase B).
The campaign also produced the first per-field depth map at scale (44 fields),
which reshapes the power model, and a characterized near-threshold chain
population. Coverage is incomplete for infrastructure reasons documented
honestly below; the density upper limit is computed only over the subset that
reached full confirmation closure.**

## What was run

- **Phase A**: the ten v2 pilot fields re-gated offline at the round-2 gate
  decision (`max_flux_chi2_per_dof` 2.5 → 4.0, adopted because the consistency
  gate was killing 44% of true objects at TNO-2 brightness while the control
  ensemble proved the relaxation costless end-to-end). Nine previously filtered
  candidates entered confirmation; every epoch of every field closed.
- **Phase B**: 44 new ecliptic fields (~11 deg² of new sky, 132 epoch cutouts,
  3–4 sectors each) scanned in production with the 4.0 gate, followed by
  per-field injection preflight and moving-followup confirmation campaigns.

## Results

### Phase A (v2 sky, ~2.3 deg², 9/10 fields depth-validated)

All nine newly admitted candidates either failed to chain or produced
noise-range chains (scores 254–524 versus the reviewable threshold of 25 and
the noise floor of 224 measured in round 1). **Zero false leads, zero true
leads.** The relaxed gate did not admit a single chain that the quality gates
could not reject — the round-2 analytical prediction held in production.

### Phase B (new sky)

Per-field injection preflight (flux 0.8, TNO-2-like brightness, 9 injections
per field on the final epoch):

- **29/44 fields depth-validated** (recovery ≥ 8/9)
- **15/44 degraded**, two of them near-blind at this brightness
- depth-weighted effective new-sky area ≈ **8.1 deg²** of the planned ~11 deg²

This is the first depth map at scale and the campaign's most important
measurement: depth transfer is decisively a per-field property (row counts do
not predict it), and the deep ecliptic is materially worse than the v2 pilot
sky suggested (9/10 validated there). The power model's dominant uncertainty
is now measured rather than assumed.

Confirmation closure, as of this report:

| outcome | candidates | meaning |
|---|---|---|
| cost_skipped | 20 | followup fan too large — never testable at current velocity precision |
| internal_error (residual) | 14 | infrastructure-incomplete, see honesty section |
| target_coverage_incomplete | 4 | fast movers escape target-sector coverage |
| unchainable_response | 3 | terminal: response cannot support chaining at any distance |
| linked | 4 | chains formed — all scored 38–73, all correctly rejected |

Of 99 epoch-campaigns in completed fields, 73 were explicitly empty (no viable
candidate passed the production gate). **No candidate anywhere in the campaign
reached the reviewable-lead threshold (score ≤ 25).**

### The near-threshold population

Four chains formed and were scored: 38.2/1.21 (field-008), 38.0/1.57 and
73.1/1.25 (field-030), 71.2/3.84 (field-043) — score/nearest-alternative
ratio. Reference points: TNO-2 oracle 5.7, pure-noise control ensemble
224–1783, reviewable threshold 25. These chains sit in the gap between oracle
and noise floor, far closer to noise than to the oracle, and the triage gate
correctly classified all four as unconfirmed_or_rejected. They are the
interesting calibration population for any future gate tuning: if the
threshold were ever relaxed, these are exactly what would flood review.
field-043's ratio 3.84 with score 71.2 shows the two statistics decorrelate
in the intermediate regime — worth a dedicated study if the program resumes.

## Honest coverage accounting

The done-criteria of the investigation asked for every candidate closed with
an explicit outcome. That was not fully achieved, and the deviation is
documented rather than smoothed over:

- **24/44 phase-B fields reached fully terminal outcomes** for every epoch and
  candidate; 9 more are partial, 11 incomplete.
- The blockers are environmental, not scientific: MAST rate-limited the
  mosaic-window downloads (HTTP 429) once three campaign shards ran in
  parallel, and the 124 GB VM disk is smaller than the transient working set
  of parallel mosaic acquisition (multi-hundred-MB cutout zips, two-times
  extraction overhead, per candidate per window). Three disk-full cascades
  occurred before the flow-control loop (compression watchdog, terminal-fit
  cleaner, acquisition pacing) was built; their failure artifacts then had to
  be retried out of the outcome cache.
- Residual `internal_error` candidates are predominantly the rate-limited
  download population. They are retriable and the campaign driver continues
  retrying them; this report is written at the pause point, not at full
  closure.

**What this means for the null result.** A density upper limit can only be
computed over sky that reached *confirmation* closure, and must further
exclude the candidates that were never testable (cost_skipped — 20/45, the
dominant incompleteness). Honest closure-complete, depth-weighted area:
phase A ≈ 2.1 deg² plus 24 terminal phase-B fields ≈ 4.7 deg², total ≈ **6.8
deg² at TNO-2-like brightness** — but with the caveat that up to half of the
admitted candidates in that area could not be confirmed economically, so the
effective completeness is closer to half of that. The power model's nominal
expectation over the truly closure-complete area is order **1–3 objects**
(with the large uncertainty band documented in round 2): a null result here
is consistent with the model and does not yet exclude the nominal density.
The decisive number remains unchanged since round 1: **discovery-epoch
velocity precision is the yield bottleneck** — half the candidates die in the
followup fan before any physics gets a chance to test them.

## Operational lessons (all recorded in docs/experience-log.md)

- TESScut cutouts are not byte-stable across re-downloads; provenance must
  either tolerate header drift or the pipeline must self-heal by rescanning
  (implemented).
- MAST rate-limits parallel large-cutout download campaigns; acquisition
  concurrency must be budgeted as a first-class resource, like disk.
- Transient-error retry only converges when terminal candidate states are
  classified as terminal (`unchainable_response`), otherwise the retry loop
  redownloads the same windows forever.
- Preflight decompression leaks filled 40+ GB twice; cache-check ordering
  matters in every disk-touching loop.

## Explicit pause point

The investigation closes here as **inconclusive-with-partial-coverage**, not
as a completed powered test. If the program resumes, in priority order:

1. discovery-epoch velocity precision (halving the fan would roughly double
   the testable fraction — highest leverage, unchanged since round 1);
2. rate-limit-aware acquisition scheduling (serial window downloads with
   backoff, or a local cutout cache mirror);
3. the near-threshold chain population as a gate-calibration study;
4. completion of the 20 residual candidates, which the still-running driver
   may deliver without further intervention.
