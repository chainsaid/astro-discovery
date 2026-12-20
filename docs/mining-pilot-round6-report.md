# Round-6 closing report: chain-geometry diagnosis, pair-tolerant re-mining, injection-validated completeness, density upper limits

Date: 2026-12-21. Branch: devin/1797733434-round6-ztf-rescue. Depends on round-5 campaign artifacts.

## What round-6 set out to do

Convert the round-5 zero yield (87.5 deg², zero real candidates) into a quantitative
statement by measuring end-to-end injection completeness — and diagnose why the
injection harness initially generated zero usable cross-epoch tracks.

## Findings, in causal order

### 1. The production chain stage was structurally incapable of confirming real movers

Two independent geometric facts compound:

- **Small-cutout geometry.** Movers leave the 0.5° cutout between epochs: median
  displacement 1.13° over 52-day (gap-1) baselines and 7.24° over cross-year baselines.
  Measured noiselessly over 2000 scan-grid tracks per sample field
  (`chain_geometry_analysis.py`, artifacts in `artifacts/round6-geometry/`).
- **All-epoch Cartesian product.** `link_epochs.link_candidates` forms chains as
  products over *every* epoch; an epoch with zero candidates yields zero chains.
  A mover outside the cross-year cutout therefore could never chain at any brightness.

The 142 chains round-5 did form were necessarily noise: noise candidates exist in
every epoch cutout by construction. Only noise can satisfy an all-epoch requirement
that no real mover can.

### 2. Epoch-triple typing decides everything

| field type | count | area share | chain acceptance (any-pair, generous) |
|---|---|---|---|
| consecutive-sector pair present (27d baseline) | 152/420 | 36% | ~1.0 at 60-200 AU; 0.03-0.46 at 40-60; 0 at 25-40 |
| gap-1 pairs only (52d baseline) | 268/420 | 64% | 0 below 130 AU; 0.56-0.77 at 130-200 AU |

### 3. Pair-tolerant re-linking separates real movers from noise by two orders of magnitude

Harness adaptations in `cross_epoch_injection_recovery.py`: `--anchor-epoch` sampling
in the first pair epoch, `--min-epochs-covered 2`, pair-tolerant linking (drop empty
epochs), present-epoch-only truth association, relaxed rate tolerance for 27-day
baselines. Injection validation on field-299:

- correct chains: position match <1 px, fitted distance within 3% of truth,
  chi2 0.4-1.7, physical rank 1
- noise/mismatched pairings: chi2 ≥ 250 (injection controls), ≥ 52 (campaign noise)

### 4. Detection is sensitivity-saturated; completeness is purely geometric

Flux ladder, 15 trials per level, pair-tolerant recovery
(`artifacts/round6-injection-ladder(-low)-field-299.json`):

| flux (img units/frame) | recovery |
|---|---|
| 1 | 15/15 |
| 2, 5, 10, 20, 40 | 14/15 |
| 80, 160 | 12/15 |

Mean scan z at truth scales linearly with flux (11.8 at flux 1 → 86 at flux 10) then
saturates ~100. The TESS matched filter integrates hundreds of frames, so detection
is not flux-limited anywhere in this range. The ~7% loss is positional: objects within
~7 px of cutout edges fail production consistency in one epoch. Completeness model:
geometric pair-overlap acceptance × 0.93 edge factor, flux-independent.

### 5. Pair-tolerant re-mining of round-5: zero real movers

`round6_pair_remine.py` re-linked all 108 fields with candidates in ≥2 epochs
(160 pairs, streaming WCS re-download). Final statistics:

- 443 total pair-chains, **zero with chi2 < 50** (best: 52.4, field-128 s46_s72)
- 18 consecutive-pair fields (the high-value configuration): best chi2 437.8
- median pair-best chi2: 722; real movers would sit at chi2 ~1

Against the injection-validated separation (real 0.4-1.7 vs noise floor 52), the
zero is decisive within the scanned envelope.

### 6. Density upper limits (95% CL, zero events, within scan velocity envelope)

Effective area = field count × 0.208 deg² × geometric acceptance × 0.93 edge factor:

| distance bin | effective area | density limit |
|---|---|---|
| 25-40 AU | blind | no constraint |
| 40-60 AU | 5.9 deg² | < 0.51 /deg² |
| 60-90 AU | 29.5 deg² | < 0.102 /deg² |
| 90-130 AU | 29.5 deg² | < 0.102 /deg² |
| 130-200 AU | 63.7 deg² | < 0.047 /deg² |

Caveats, honestly stated:

- applies only to movers inside the scan velocity envelope (1-6 px/day within the
  30° parallactic cone, circular-opposition distance mapping); high-inclination or
  off-cone objects are outside the measured completeness
- geometric acceptance used a generous displacement criterion (full cutout width);
  limits are therefore optimistic by a factor order unity
- these are large-object limits in practice: detectability at flux ~1 img units/frame
  is saturated, but physically faint small bodies still require flux above the
  scan noise floor in both pair epochs

### 7. Operational: ZTF/IRSA egress blocked

Since 2026-12-20 ~02:15 UTC all of ipac.caltech.edu is unreachable from the VM
(TCP connect failure) while verified up globally — consistent with a rate-limit
egress block triggered by round-4 batch downloading. The ZTF confirmation batch
for the 610 single-epoch candidates is built, throttled (2 shards, 20 s spacing),
and armed behind a cron watchdog (`round6_irsa_watchdog.sh`); it auto-launches on
recovery. Given the pair re-mining null, the single-epoch-only candidates (objects
seen in one epoch but outside the cutout in the other) are now the *only* unexamined
population — but they are also the weakest-evidence class, and noise-dominated.

## Verdict

Round-5's zero yield, once the chain machinery is corrected for its geometric
blindness and validated end-to-end by injection, converts into: **no movers in the
scan velocity envelope at 60-200 AU down to the density limits above across ~30-64
deg² of ecliptic sky**. The TNO-2 recovery in round-3 sits in tension with these
limits only if TNO-2-class objects are typical — more plausibly round-3 was a
fortunate catch, or the object population inside the scan envelope is sparse
compared to the envelope's edges (slower/faster/off-cone velocities).

## Carry-forward

1. ZTF batch armed for IRSA recovery (watchdog cron installed)
2. Any future TESS chain mining must use pair-tolerant linking; the all-epoch
   Cartesian product is retired for moving-object work
3. LSST migration remains the architecture's real target; the scan/lineage/archive
   machinery plus injection validation discipline transfer unchanged
4. If TESS re-mining is ever extended: prefer consecutive-sector epoch triples
   exclusively — gap-1 and cross-year triples waste 2/3 of download volume
