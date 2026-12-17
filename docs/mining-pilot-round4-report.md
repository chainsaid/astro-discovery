# Round-4 closing report: cross-archive confirmation architecture

Status: DRAFT pending batch20 completion (Final status: **31/31 candidates terminal.** 25 scanned to verdict; 6 geometrically uncoverable by ZTF (declination -36 to -38, south of Palomar's coverage limit - terminal external constraint; southern archive needed, see restart items). Exposure counts per candidate: median 44, range 14-234. Runtime roughly three hours wall-clock on three parallel shards, dominated by first-pass cutout downloads (negative-cached thereafter). below).

## What round-4 set out to do

Round-3 closed with a measured cost ceiling: confirming TESS candidates inside TESS
data costs more than discovery, half of it a sampling-rate physics floor. Round-4
asked the power-survey question across archives and tested the split architecture:
**TESS for discovery scanning, the ZTF public difference-image archive for confirmation.**

## Established results (committed before the pilot batch)

1. **The split architecture is the only path, not an option.** Measured confirmation
   fans over all 67 v3 candidates: median 2.78 deg², ten times a single TESS window.
   Window-cropping inside TESS cannot pay for itself at scale.
2. **Oracle-validated end to end.** TNO-2 blind-recovered in real ZTF 2023 data from
   TESS-only blind inputs (z 8.14, no archival anchoring). Two invisible failure
   modes killed by oracle discipline before they could burn production compute:
   naive velocity transfer (6.5x parallax amplification at opposition; 80x lethal
   tolerance) and single-orbit scanning (posterior-cloud scanning is mandatory).
3. **Confirmation scanning is injection-calibrated.** Movers injected into real
   noise fields are recovered at their exact true distance at every tested level
   0.5-5 sigma/frame (z 6.6-26.8, margin +3.7 to +21 over a control floor of
   z 3.6-5.8). Decision curve: margin > ~4 with per-frame consistency is a
   trustworthy detection; consistency gate forged by the field-009 falsification
   (median per-frame flux positive in most frames vs one-frame concentration).
4. **The wrong-data-product lesson.** Science images instead of difference images
   both manufactured a z=93 artifact (unsubtracted static star) and silently
   destroyed injected movers (oracle-era clip+mask prep). Rule institutionalized:
   validate pixel statistics per product; injection recovery is the mandatory
   acceptance test for scanner changes.
5. **Review-hardened production scanning.** Cross-field WCS cache contamination
   (would have silently poisoned 14/31 batch candidates), aperture-noise
   normalization, RA-wrap footprints, 429-vs-permanent failure separation,
   silicon-coverage prefiltering — all found and fixed pre-production.

## The batch pilot (item 20)

31 candidates that TESS-internal confirmation could not afford (22 cost_skipped,
9 gpu_memory_exceeded) terminally processed through the ZTF confirmation pipeline.

Final status: **31/31 candidates terminal.** 25 scanned to verdict; 6 geometrically uncoverable by ZTF (declination -36 to -38, south of Palomar's coverage limit - terminal external constraint; southern archive needed, see restart items). Exposure counts per candidate: median 44, range 14-234. Runtime roughly three hours wall-clock on three parallel shards, dominated by first-pass cutout downloads (negative-cached thereafter).

## Economics

ZTF confirmation cost per candidate: tens of small cutouts (arcminute-scale) vs
50+ full-frame TESS windows — the two-orders-of-magnitude download reduction
predicted by the fan measurement, realized in production. Compute remains negligible
(seconds per trial set). The binding constraint is archive coverage and quadrant
fragmentation for fast movers, not processing.

## Verdicts and the density question

**Zero positives.** Verdict inventory over the 25 scanned candidates:

- 24 clean noise falsifications (margins 0.4-2.7 against control floors z~2-5)
- 1 marginal below the calibrated gate: field-023-s20-r1 margin 3.11 (gate ~4.0), median per-frame flux -0.02 sigma, 7% frames significant - a noise fluctuation, not a coherent mover
- 0 positive detections

**The density/yield answer:** the candidate population round-3 could not afford to test is consistent with noise. Round-3's chain-quality triage was not silently discarding real objects. Across rounds 3-4 the power model's sub-unity yield expectation is now confirmed on both sides of the confirmation bottleneck. The honest reading: at the area x efficiency product currently scanned, zero recovered movers is the statistical expectation, and the pipeline is now proven able to both find (injection recovery at sub-sigma brightness) and kill (every noise candidate terminally falsified without human judgment).

## Pause point and restart priorities

1. Any positive batch candidate: orbital validation before belief (project rule).
2. Zero-yield confirmed: the next lever is discovery-side (wider TESS area or deeper scan), because
   confirmation is no longer the bottleneck.
3. Southern-sky gap: candidates below dec ~-30 are geometrically uncoverable by ZTF;
   a southern archive (DECam/Blanco public data) is the missing coverage if the
   discovery scan expands into the southern ecliptic.
4. Full-season (non-discovery-season) multi-year stacking for marginal candidates.
