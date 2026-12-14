# Mining pilot retrospective: why zero leads, and what would change that

Post-program analysis, written after the closing report. The closing report
recorded *what happened*; this document records *why the program produced no
astronomical yield* and the methodological rules derived from it.

## The power arithmetic

Expected yield of a mining campaign = area x sky density at depth x end-to-end
efficiency. The v2 pilot numbers, all measured in this repository:

| quantity | value | source |
|---|---|---|
| unique sky area | ~2.5 deg² (10 fields x 0.25 deg²; the 3 epochs share footprint) | catalog collection record |
| end-to-end efficiency at flux 1.5 (1.5x TNO-2 flux) | 10% (2/20) | `artifacts/chain-quality-false-alarm-calibration.json` |
| discovery detection at flux 0.8 | 67% (6/9) — the detection floor is already near TNO-2 brightness | `injection-metrics-s19.json` |

For objects at TNO-2's own brightness the realistic end-to-end efficiency is
~5-10%. Even with a generous ecliptic sky density of ~10/deg² at this depth,
expected yield = 2.5 deg² x 10/deg² x 0.05-0.1 ≈ **0.1-0.25 objects**.

**Zero leads was the statistically most likely outcome.** The experiment was
underpowered by roughly an order of magnitude. The null result neither excludes
objects in these fields nor validates pipeline completeness — it is nearly
uninformative as a population constraint.

## Where the efficiency leaks (measured in the v2 campaign)

Discovery detection is not the bottleneck (20/20 at flux 1.5). The leaks are
all in the confirmation chain:

1. discovery-epoch velocity precision inflates followup fans; 2/9 candidates
   exceeded cost caps (up to 152 windows / 1.1M pixels per cadence),
2. fast candidates (~3.8 px/day) leave the target sector footprint at multi-year
   baselines — 2/9 unchainable by geometry, not by data quality,
3. the scan-level consistency filter is so aggressive that 4/10 fields retained
   zero candidates at any epoch — it removes noise (its calibration purpose) at
   an unmeasured cost in real-object retention,
4. the largest mosaics exceed T4 memory (1/9 resource-limited).

## The methodological failure

The campaign was designed backward: run first, interpret later. No a-priori
power model ever existed, so zero leads cannot be read as "nothing there",
"efficiency too low", or "working as intended" — all three fit. The correct
order for any future campaign:

1. state the scientific question as a density or rate constraint,
2. derive the required area and end-to-end efficiency,
3. demonstrate both before launch (area is arithmetic; efficiency via injection
   and a positive control ensemble of known objects — currently n=1, TNO-2 only,
   which does not constitute calibration),
4. only then allocate compute.

## Rules adopted from this retrospective

1. **No mining campaign launches without a written power model**: expected yield
   with explicit assumptions, and the interpretation of the null result written
   down in advance.
2. **Architecture bias is science bias**: any survey geometry must document which
   object population it systematically excludes (the multi-year same-sector
   geometry excludes fast/nearby movers — often the more interesting ones).
3. **Detection is not confirmation**: investment belongs where the end-to-end
   chain actually leaks — today that is discovery-epoch velocity precision,
   the single lever that compresses followup cost.
4. **Positive calibration needs more than one real object**: a blind-recovery
   ensemble of known TNOs is required before efficiency numbers mean anything
   outside injection synthesis.

## Resume priorities (unchanged in order, now with reasons quantified)

1. discovery-epoch velocity precision — the only lever that moves end-to-end
   yield materially (10% -> 30-50% plausible),
2. positive control ensemble of known objects — converts synthetic efficiency
   into measured efficiency,
3. area scaling — cheap in data (TESS is public), expensive only in GPU time.
