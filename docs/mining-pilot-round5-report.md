# Round-5 closing report: wide-area TESS discovery campaign

Status: final. Date: 2026-12-19. Investigation records: `investigations/discovery-area-power.json` (item 22),
`investigations/instrument-config-layer.json` (item 23), `investigations/wide-area-tess-campaign.json` (item 24),
`investigations/closing-report-round5.json` (item 25).

## Headline result

**87.5 deg² of ecliptic TESS coverage scanned for outer-solar-system movers: zero real candidates.**
420 pointings × 3 cross-year epochs (sectors 42–46 / 70–72), 1254 successful epoch scans, fully unattended execution.

## Terminal statistics

| quantity | value |
| --- | --- |
| fields planned | 420 |
| fields terminally resolved | 419 (415 full three-epoch, 4 rescued two-epoch) |
| coverage hard loss | field-349 (2/3 epochs scattered-light junk) = 0.24% |
| consistency-filtered single-epoch candidates | 609 |
| chain-bearing fields | 28 |
| formal cross-epoch chains | 142 (120 physically fittable) |
| best chain chi2/dof | 155.95 (real mover ≈ 1; reviewable threshold ~10) |
| chains reaching ZTF confirmation | 0 |
| false positives needing human review | 0 |

## Interpretation (honest version)

1. **The optimistic density angles are excluded.** The power model's optimistic case predicted tens of objects in
   this area; the pessimistic angle predicted several (order 4–10). We observed zero.
2. **Zero yield does not yet convert to a quantitative density upper limit**, because campaign-scale end-to-end
   injection completeness was never measured. Single-epoch injection calibration (rounds 3–4) showed the production
   consistency gate passes most but not all true objects; chaining requires detection in at least two epochs, so
   completeness compounds downward by an unquantified factor. Zero detections is consistent with pessimistic-angle
   density times plausible completeness, and with lower densities.
3. **The machine is the validated positive result.** 142 noise chains formed and every one was killed by the physical
   orbit test without human review — the same test calibrated at chi2/dof ≈ 1 on the TNO-2 control in rounds 3–4.
   The scan/lineage/archive architecture ran a 1.25 TB streaming campaign unattended (4 VM restarts auto-recovered),
   proving the operational model needed for any future instrument.

## Engineering lessons (all in experience log)

- VM sleep economics: idle sessions sleep and stop all compute; a session kept active in-turn roughly doubled
  campaign throughput vs 2-hour reminder checks. Cron watchdog (5-min tick) covers restart gaps.
- Whole-epoch quality rejection ("no usable residual bins remain") is a data-quality fact, not a pipeline bug;
  graceful degradation (chain validation on the healthy epochs directly, since `--epoch` args are variadic)
  rescued 4/5 affected fields with zero code changes.
- Campaign-scale cost distribution confirmed: downloads + ePSF fitting dominate; scan compute is negligible (GPU).

## Open follow-ups (priority order)

1. **Campaign-scale injection completeness measurement** — required to convert the null result into a quantitative
   density constraint. Inject synthetic movers into a sample of campaign fields and measure end-to-end recovery.
2. **Instrument-agnostic config layer completion** (item 23 partial): acquisition adapters and observer-ephemeris
   providers remain per-instrument; the constant surface is extracted and regression-tested.
3. **Graceful-degradation hardening**: scan should emit valid empty output for fully quality-rejected epochs instead
   of raising, so the standard plan path resolves such fields without manual rescue.
4. **Southern-declination gap** (carried from round-4): ZTF cannot confirm south of ~-30 deg; DECam/Blanco needed
   if southern fields are ever scanned.
5. **LSST/Rubin migration** — the architecture's intended long-term home; the TESS null result strengthens the case
   that photometric-survey instruments, not TESS, are where this machine will produce discoveries.

## Pause point

Repository is self-describing (README status section); campaign derived metrics archived as a GitHub release asset;
raw data deleted (re-downloadable from MAST). No background processes. The project can resume from any fresh session
with full context.
