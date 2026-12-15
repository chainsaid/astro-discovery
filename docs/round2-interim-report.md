# Round-2 interim report: what changed since the first pause point

Status as of 2026-12-15. Items 1-4 of the round-2 investigation program are
closed; item 2 ended inconclusive with confounders mapped; item 5 (powered
pilot v3) is the remaining compute campaign and incorporates the round-2
findings as design inputs.

## Measured results that change the picture

1. **The consistency filter was the largest single leak in the pipeline.**
   It kills 44% of true objects at TNO-2-like flux (retention 56% at flux
   0.8-1.5, 100% at flux 3.0), all via the flux_chi2 cut. ROC against
   same-field noise: the current threshold 2.5 is strictly dominated —
   4.0 gives +22pt retention — but NOT for free: the full noise sample shows scan-level noise pass rising 35%->85%. End-to-end acceptability is unresolved and must be decided by control-ensemble chain calibration at the relaxed gate; it is a powered-pilot-v3 design input, not a settled change.
   (`artifacts/chain-retention-audit.json`, `artifacts/chain-gate-roc-field005.json`)

2. **Detection depth is mostly fine in ecliptic fields.** 9/10 pilot fields
   retain full depth at the TNO-2-brightness regime; only one crowded field
   collapses. Row count does not predict depth — per-field injection
   preflight is cheap and mandatory. The v2 null result was therefore
   confirmation-dominated, not detection-dominated.
   (`artifacts/power-model-v1.json` ten-field map)

3. **Velocity precision is noise-limited, not grid-limited** (~0.017 px/day
   at flux 1.5). Sub-grid refinement tested and rejected with evidence.
   The giant followup fans come from marginal low-S/N candidates — cost
   control belongs in candidate selection policy.
   (`artifacts/velocity-refinement-validation.json`)

4. **Power model v1** with measured inputs: at nominal depth ~25 deg²
   yields order 10 objects (band 4-34). Area scaling is justified once
   confirmation efficiency is fixed.
   (`artifacts/power-model-v1.json`)

5. **Positive control ensemble: inconclusive but instructive.** 1061
   cataloged objects crossed the footprints, 26 in the speed window, 7
   inside footprints — zero unambiguous blind detections, but the test is
   confounded by the 30° velocity cone (most main-belt geometries are
   never searchable), fast-mover footprint exit, and uncalibrated
   TESS-band control brightness. Speed/geometry-aware control selection
   is required next time.
   (`artifacts/positive-control-census.json`, `artifacts/positive-control-match.json`)

## Design inputs locked into powered-pilot-v3

- chi2 gate threshold decision (2.5 vs 4.0) requires end-to-end control-ensemble revalidation — noise pass 35%->85% at scan level, but linking gates previously rejected all noise chains even from permissive populations
- per-field injection preflight before inclusion
- candidate selection policy aware of fan-cost scaling with S/N
- power-model-derived area target (~25 deg² for order-10 yield)

## What remains

- powered-pilot-v3: the compute campaign itself (multi-hour GPU)
- closing-report-v2 proper once v3 finishes
