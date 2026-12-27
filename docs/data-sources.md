# Data-source registry for moving-object archival mining

Selection criteria that matter, in order:
1. **Ecliptic latitude of the field** — asteroid/TNO surface density falls off
   steeply beyond ±20 deg of the ecliptic. A field at |beta|>40 deg is a
   near-desert no matter how deep the data. (Measured: DES C1 is at beta -45.5,
   X1 at -18.0 — see below.)
2. **Dense same-night sequencing** — many exposures of the same pointing in
   one night, enabling single-night tracklets; consecutive nights enable linking.
3. **Depth per night after stacking** — sets the limiting magnitude.
4. **Positive-control density** — catalogued objects in the field validate the
   machine end-to-end; deserts cannot be validated.
5. **Access cost** — public API, rate limits, data volume per frame.

## Registered sources

### TESS (NASA/MAST) — in production since round-1
- Coverage: near-all-sky sectors, 27-day campaigns, 10-30 min cadence
- Depth: shallow for movers (mag ~15-16) — main-belt-sized objects only, no TNOs
- Role in project: sector scanning + round-5/6 campaign source
- Access: TESScut API, rate-limited, cutouts ~100-700 MB per request
- Note: brightness ceiling means TESS can never validate the TNO-scale regime

### ZTF public survey (IPAC/IRSA) — in production since round-6
- Coverage: northern sky, g/r to ~20.5 mag single epoch, multi-year cadence
- Role: cross-archive confirmation of TESS candidates
- Access: IRSA API, intermittent rate-limiting/blocking observed
- Lesson: confirmation downloads are bulk-heavy; cache WCS headers as json and
  delete raw cutouts immediately (see ztf_confirmation.py)

### DECam/DES archive (NOIRLab) — in production since round-7
- Coverage: southern hemisphere; DES supernova fields have dense sequences
  (100-250 exposures/night) but sit at ecliptic latitudes -45 deg (C1/SNC2)
  — asteroid-poor by construction (supernova surveys avoid crowded planes)
- Depth: g ~23-23.5 after stacking 40 frames — genuine TNO regime
- Access: NOIRLab astroquery API, ~450 MB bulk mosaic per exposure,
  extraction cost dominated by download bandwidth
- Verdict: machine validated end-to-end but hunting grounds are deserts;
  dense sequences near the ecliptic must be census-selected instead

### CFHT MegaPrime / CFHTLS deep fields (CADC) — candidate, unevaluated
- The classic TNO-discovery dataset (D1-D4 deep fields); straddles the ecliptic
- Public via CADC; access cost unmeasured

### HSC-SSP (Subaru) — candidate, unevaluated
- Deep narrow fields, public data releases

### Pan-STARRS — candidate, unevaluated
- 3pi survey, sparse cadence for moving-object work

### Apollo flight-film archive (ASU/NASA) — registered 2026-12-26
- What it is: complete high-resolution scans of all Apollo flight film
  (missions 8-17, Hasselblad 70mm magazines), hosted by Arizona State
  University (apollo.sese.asu.edu) with per-frame metadata; NASA/JSC
  photographic index catalogs carry per-frame timestamps
- Role in the wider paradigm: the 2026-12 proof-of-concept for archival
  anomaly mining — Claude-assisted cross-referencing of these scans located
  the Apollo-8 sequence of the 1968-12-27 Lop Nur test flash (AS08-16-2650/51/52)
- Relevance to moving-object mining: none directly (photographic film, seconds-scale
  transients, cislunar geometry) — registered because the *methodological lessons*
  transfer and because it is the canonical validated case of the project's core thesis
- Transferable lessons (the actual reason this entry exists):
  1. Archive metadata can be wrong — NASA's 1969 index mislabeled the return-leg
     frames as outbound; the frames sat unexamined for 58 years partly for that
     reason. NEVER trust catalog metadata over what the pixels themselves say.
  2. Winning evidence was triple cross-validation (position + timing + decay
     lightcurve consistency) — same logic as our cross-night linking +
     velocity self-consistency + per-frame flux verification
  3. Value came from systematic bulk re-examination, not from new data —
     "工作量极其庞大却看不到成功可能性" is exactly the niche machines fill
- Access: web interface live (apollo.sese.asu.edu); programmatic bulk access
  cost unmeasured — evaluate if a project line ever targets photographic-film
  transients

## The ecliptic-latitude lesson (2026-12-26)

Ecliptic latitude of campaign fields so far:
- C1 (53.2, -28.1): beta = -45.5 deg — DESERT
- SNC2 (53.8, -27.1): beta = -44.7 deg — DESERT
- X1 (36.45, -4.6): beta = -18.0 deg — workable

SkyBoT census at C1 (2019-12-03 epoch): zero catalogued objects within 0.5 deg,
exactly one within 1.0 deg. Zero-results from the C1 mosaic campaign therefore
cannot even be validated against positive controls at mosaic scale. Future
field selection must filter on ecliptic latitude first: |beta| < 20 deg,
preferably < 10 deg.

## X1 deep-drilling field — primary hunting ground (2026-12-27)

Corrected census (unique files, Chilean observing nights) found the archive's
richest moving-object dataset: DES SN field X1 (36.45, -4.6, ecliptic beta -18 deg).
2014 season: weekly repeat sequences of g9 r9 i10 z33 (61 exposures/night)
running Oct-Dec, with consecutive-night pairs and one z=69 night (2014-09-30).
The weekly cadence matches TNO kinematics: at 0.05 deg/day a slow mover stays
inside the 2.8 deg2 mosaic for weeks, enabling season-long linking — a stronger
confirmation channel than consecutive nights. z-band is favorable for red TNOs.
Positive controls: dozens of catalogued main-belt objects per mosaic scan,
brightest mag 20.6, within detection range.

Census method notes: NOIRLab query rows must be deduplicated by
archive_filename (multiple rows per exposure); nights must be grouped by
Chilean observing night (UTC evening + next morning), not UTC calendar date —
the fetcher previously discarded half of every night (fixed in
fetch_cutout_series.py).
