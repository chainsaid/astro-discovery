# DECam data preparation — archive reconnaissance

Round-7 preparation note: what the NOIRLab Astro Data Archive holds for
moving-object mining, measured by direct probing on 2026-12-20. This is a
reconnaissance record, not an adaptation design; it exists so the adaptation
phase starts from verified facts rather than documentation reading.

## Access

- Programmatic access works from the project VM: `astroarchive.noirlab.edu`
  reachable, `astroquery.noirlab` (needs astroquery >= 0.4.8; the project venv
  pins 0.4.7 without the module — do NOT upgrade the production venv blind,
  use a scratch venv or direct REST until the adapter is merged).
- No authentication needed for public data (everything checked here is public).
- Retrieval URL pattern: `https://astroarchive.noirlab.edu/api/retrieve/<md5>/`.
  One sample file (md5 efded2ac4be2c0013f596553d9cbfc8a,
  `c4d_160205_004056_ooi_g_v1.fits.fz`) downloaded and inspected, then deleted
  per the streaming discipline — it is re-downloadable in ~1-4 min at
  observed throughput.

## Data volume and time-series depth (verified)

Cone search at (ra=30, dec=0, r=0.3 deg) — an ecliptic-adjacent equatorial
field:

- 1756 calibrated single-epoch images (`_ooi_` instcal products) in this one
  cone, spanning **327 distinct nights, 2012-10 → 2026-11**.
- File size per exposure: **~0.32 GB** median (fits.fz compressed, 60 science
  CCDs). One exposure covers ~3 deg² — about 14 round-5 campaign fields.
  A 100-exposure pilot cache is ~32 GB: comfortable under streaming
  discipline.
- Dominant proposal: 2012B-0001 (DES, 1011 of the images).

## Exposure-time caveat (OPEN, needs resolution before adaptation)

Most exposures are short: 1675/1756 have exptime < 50 s (a large population
at exactly 15 s); only 81 are >= 60 s (30 distinct nights). The sample
inspected was a 15 s exposure. Open questions for the adaptation phase:

- What program the 15 s population belongs to, whether focus/pointing or
  science-grade, and what depth it reaches (15 s DECam g still goes ~4-5 mag
  deeper than TESS's effective limit, so even these may be mining-grade).
- Whether enough long exposures exist per field for the scan design, or
  whether the design should embrace the huge short-exposure time series.

## Structure of one instcal exposure (verified on the sample)

- 61 HDUs; science CCDs named by detector position (`S29`, `S31`, ...),
  each 4094 x 2046 float32.
- Per-HDU TPV-distortion WCS (`RA---TPV`/`DEC--TPV`, PV1_* polynomial terms)
  in a shared focal-plane tangent frame (CRPIX far outside the CCD).
  astropy.wcs reads it natively — no custom distortion code needed.
- Per-HDU housekeeping: `SKYBRITE` ~257 ADU, `SKYSIGMA` ~8 ADU, `FWHM` ~5.2 px
  (0.263 arcsec/px -> ~1.4 arcsec seeing on this frame), `SATURATA` ~38652,
  `GAINA`/`RDNOISEA` per amplifier.
- Primary HDU: `MJD-OBS`, `DATE-OBS`, `EXPTIME`, `PROPID`, observatory
  geolocation — everything the ephemeris/observer-projection code needs.
- **No zeropoint keywords found** in either HDU or primary headers: absolute
  flux calibration lives elsewhere (or nowhere, per-exposure). The matched
  filter is per-exposure self-calibrating so this does not block scanning,
  but cross-epoch flux-consistency validation will need a calibration
  strategy (field-star self-calibration or external zeropoint tables).

## Adaptation implications for the instrument layer

- `InstrumentConfig` gains a `decam()` factory: pixel_scale 0.263 arcsec,
  observer geocentric, no difference-image product (same residual-cache
  discovery path as TESS, not the ZTF confirmation path).
- The mosaic structure is the real work: each exposure is 60 independent
  CCD images with their own noise properties. The scan machinery expects a
  time x H x W cube per field. Natural mapping: treat each CCD as an
  independent scan unit (2046 x 4094 px — comparable to existing scan
  windows), mosaicking only for bookkeeping of pointings.
- Within one 90 s exposure a 40 AU TNO moves ~0.09 arcsec ~ 0.34 px —
  sub-pixel, so intra-exposure trailing is negligible; the existing
  un-trailed matched filter applies unchanged.
- Weight/mask planes exist as separate products (`oow`/`ood` filename
  patterns visible in the archive); noise modeling should consume them
  rather than re-estimating everything from the science plane.

## Cost estimate for a pilot

- 1 pointing x 10 epochs = ~3 GB download, minutes of transfer.
- The archive imposes no observed rate issues at single-file interactive
  cadence; batch cadence untested — apply the IRSA lesson (throttle, watch
  for egress blocks) when scaling.
