# Mining pilot closing report

Status of the registered investigation program as of 2026-12-14. Scope was fixed
in advance in `investigations/*.json`; this report is the explicit pause point.

## Verdicts per investigation

| # | investigation | outcome | evidence |
|---|---|---|---|
| 1 | field008-orbital-linking-verdict | **rejected** | [PR #44](https://github.com/chainsaid/astro-discovery/pull/44), `artifacts/field008-orbital-linking-verdict.json` |
| 2 | field008-archive-validation | **not_applicable** | [PR #45](https://github.com/chainsaid/astro-discovery/pull/45), `artifacts/field008-pair-orbital-consistency.json` |
| 3 | chain-quality-false-alarm-calibration | **completed** | [PR #46](https://github.com/chainsaid/astro-discovery/pull/46), `artifacts/chain-quality-false-alarm-calibration.json` |
| 4 | batch-mining-pilot-v2 | **completed** | [PR #47](https://github.com/chainsaid/astro-discovery/pull/47), `artifacts/mining-pilot-v2-final-report.json` |

## What is settled

**The field-008 lead is a noise coincidence, fully closed.** The three-epoch chain
is falsified geometrically (no bound orbit fits positions at any distance), and the
s88/s61 core pair is falsified on rates alone: the best strictly-bound fit anywhere
on the grid scores 14.7x the oracle chi2, requires an unphysical inclination-75 deg
boundary orbit, and still misfits the rates at ~4 oracle-calibrated sigma, while the
TNO-2 oracle passes the identical test at ~1 sigma. The false-positive mechanism is
identified: chance velocity alignment of independent noise peaks, which scan-level
S/N cannot reject.

**The quality gates are now quantitatively calibrated on the fixed-scan path.**
Nine noise-only control fields linked through the identical pipeline score 224-1783,
never reaching the reviewable_lead threshold 25 (0/9 false alarms), while the TNO-2
positive control scores 5.7. The scan-level consistency filter alone leaves zero
rank-1 candidates in all noise fields. The mosaic path is different: denser noise
candidates let velocity-aligned coincidences through, so mosaic-path reviewable_lead
status now requires oracle-controlled orbital consistency validation.

**The batch mining pilot v2 produced zero leads — honestly.** Ten new ecliptic
fields, three epochs each, all candidates followed up explicitly: nine candidates
entered mosaic followup, three noise chains linked and were correctly rejected by
the calibrated gates, the rest hit explicit cost/coverage/resource outcomes. No
false leads were produced; no genuine ones either.

## What the pipeline cannot currently do

1. **Chain fast movers at multi-year baselines.** At ~3.8 px/day the followup
   windows leave the target sector footprint entirely. The 1-6 px/day discovery
   space is only partially chainable with same-sector multi-epoch geometry.
2. **Economically confirm marginal candidates.** Discovery-epoch velocity precision
   sets the followup fan size; marginal candidates produce fans up to 152 windows
   (1.1M pixels/cadence), beyond any sensible cost cap.
3. **Scan the largest mosaics on a 16 GB GPU.** Velocity-chunking fixes most cases;
   the largest fan remains resource-limited.

## Sensitivity context (from injection validation)

End-to-end recovery of TNO-2-like injected objects at flux 1.5 is ~10% (2/20), with
discovery detection 20/20 — the bottleneck is followup confirmation, not discovery.
The zero-lead pilot outcome therefore does not exclude real objects in these fields;
it bounds what this pipeline can confirm.

## Pause point

The registered program is complete. No leads merit telescope or human follow-up.
If work resumes, the evidence-backed priorities are, in order:

1. improve discovery-epoch velocity precision (the followup-cost bottleneck),
2. decide the architectural answer for fast movers (short-baseline chaining or
   cross-sector followup geometry),
3. mosaic-scan memory tiling if larger fans ever become worth scanning.

Everything needed to resume is in the catalogs (33 records), the investigation
records, and the committed artifacts.
