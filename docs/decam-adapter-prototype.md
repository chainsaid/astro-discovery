# DECam adapter prototype — first validation results

Round-7 preparation, second increment (2026-12-20). Question answered: can a
fixed-position multi-epoch cutout series be fetched from the NOIRLab archive
and reduced to a noise-level residual cube — the input form the scan
machinery consumes? **Yes**, with caveats catalogued below.

## What was built

`experiments/decam-adapter/`:

- `fetch_cutout_series.py` — given a sky position, selects covering exposures
  via the archive's own HDU footprint index, downloads each bulk instcal file,
  extracts a WCS-cutout around the position, deletes the bulk file immediately
  (streaming discipline), throttled 5 s/file.
- `build_residual_cube.py` — reprojects every epoch onto the first epoch's
  grid through its TPV WCS, single-filter subset, per-frame sky subtraction +
  exposure-time scaling, cross-epoch median static-sky removal. Output:
  time x H x W residual cube.

Validation series: (ra, dec) = (30, 0), 512x512 px (~2.2 arcmin), 8 epochs
spread 2012-2023, of which 4 in g band formed the cube.

## Verified findings

1. **Static-sky subtraction reaches the noise floor.** Core residual
   distribution: mean ~0, std 0.17-0.33 in sky-subtracted ADU/s units —
   the same magnitude as the per-frame photon noise scaled the same way
   (sky sigma 4.5 ADU / 30 s = 0.15). The bulk of pixels is clean noise
   after subtraction across an 11-year baseline.
2. **WCS inversion is exact** (round-trip error < 1 mas) once only geometric
   WCS keys are used. Caveat: commentary header cards (HISTORY etc.) carry
   newlines that break naive header reconstruction — filter to geometric
   keys (`CRPIX/CRVAL/CD/CTYPE/PV/NAXIS/LTV`).
3. **Star confusion is low at high galactic latitude**: ~1400 point sources
   per deg² above 10 sigma in a 30 s g exposure — static sky subtraction
   handles these; moving-object detection is not confusion-limited here.
4. **Residual tails are non-Gaussian as expected**: 177-1480 pixels per
   frame above 5 sigma core noise, maxima to ~300 sigma-units — cosmic rays,
   bright-star PSF mismatch dipoles, saturation artifacts. Single-epoch
   artifacts never align along physical orbits; the existing consistency and
   chain machinery is designed for exactly this. No showstopper, but noise
   modeling must not assume Gaussian tails.

## Archive access lessons (cost us real debugging time)

- **File-level cone search is the wrong selector**: it returns files whose
  center is near the position, including pointings where the position never
  lands on silicon. The HDU-level footprint index (`query_region hdu=True`)
  is the correct selector — it indexes which CCD of which file actually
  covers the position.
- **Edge-of-focal-plane geometry dominates**: because covering files can be
  centered up to ~1.1° away, the position often lands near the outer CCD
  edges. Cutout extraction must clamp windows into the CCD instead of
  rejecting — centering would systematically lose those epochs.
- **Proprietary files appear in queries** (a 2023 file blocked until 2027):
  filter `file_release_date <= now` or downloads hit 403 mid-batch.
- **Multiple pipeline versions coexist** for the same exposure (v1/v2/vx/
  ls9/ls11/a1) — dedupe by exposure timestamp or the epoch spread fills
  with near-identical reprocessings. (Fetch dedupe still open.)
- v1 files sometimes lack `SKYBRITE`/`SKYSIGMA` per-HDU (nan) — noise
  estimation needs a fallback (measure from the data itself).
- Single downloads occasionally truncate (`ContentTooShortError`) — retry
  logic needed in production driver.
- Query API read-timeouts under parallel bulk download load: throttle or
  accept retries (IRSA lesson applied — no sign of an IP ban here, just
  service saturation).

## Design facts established for the adapter proper

- Movers are fast in DECam pixels: 40 AU at opposition ~330 px/day
  (0.263 arcsec/px). Within a single exposure motion is < 0.5 px — no
  trailing correction needed, un-trailed matched filter applies unchanged.
- Intra-night sequences exist at ~5 min cadence (DES supernova shallow
  fields): same-night tracklets available as a linking stage TESS never
  offered.
- Filters must be processed per-band; cross-band median subtraction is
  invalid (different star colors).

## Next increment (not started)

- Scan-machinery integration: feed the residual cube + per-frame noise
  weights into the existing shift-stack scan with DECam-scaled velocity
  grids and `filter_sigma` matched to the ~2.2 px sigma PSF.
- Positive control: recover a known cataloged TNO crossing a dense series
  before any blind scanning.
- Production driver: dedupe by timestamp, retry truncated downloads,
  HDU-index-first selection.

## Addendum: intra-night subtraction validation (same night as review fixes)

Direct test of the intra-night linking premise on the 2012-10-20 pair
(04:37 -> 05:05, 28.3 min apart, different pointings landing on different
CCDs): reproject frame B onto frame A's grid, sky-subtract both, difference.

- Difference noise MAD 5.29 ADU vs sqrt(2) x 4.5 = 6.4 ADU expected from
  the per-frame sky sigmas — subtraction is at the photon floor even
  frame-to-frame across different CCDs.
- **Zero pixels above 5 sigma in the central 300x300 region** — no
  subtraction artifacts at all. A mover depositing >26 ADU in a frame
  would stand out cleanly; at opposition a 40 AU object displaces ~7 px
  in 28 minutes, far beyond the PSF.

The intra-night detection premise is empirically validated on real data.

## Velocity-grid scaling: why hierarchy is forced, not optional

First-principles input to the scan-integration design (0.263 arcsec/px,
opposition-dominated westward rates):

| distance | px/day | px in 28 min | px over 30 d |
|---|---|---|---|
| 30 AU | ~410 | 7.9 | 12200 |
| 60 AU | ~200 | 3.9 | 6000 |
| 100 AU | ~120 | 2.4 | 3700 |
| 200 AU | ~61 | 1.2 | 1800 |

Required velocity-grid step vs. baseline (shift error < 1 px):

- intra-night 30 min: step can be as coarse as 50 px/day — the grid is
  nearly free computationally, and 30-100 AU movers displace several pixels
  per night (2.4-7.9 px in 28 min), well above the ~2 px PSF.
- one opposition season (30 d): step ~0.03 px/day, ~12000 grid points in vx
  alone — heavy but GPU-manageable.
- multi-year direct shift-stack: step ~0.002 px/day, >100k grid points —
  computationally explosive and alias-dominated. Dead on arrival.

Conclusion: hierarchical linking is forced by the geometry, not a design
preference — exhaustive cheap intra-night detection first, then cross-night
linking of tracklets, then orbit-scale validation. Encouragingly this is
the hierarchy the project already built for TESS; the DECam adaptation is
a re-instantiation, not a new architecture.
