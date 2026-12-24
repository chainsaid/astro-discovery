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

## Scan integration increment (2026-12-21)

`scan_series.py` feeds a DECam residual cube directly into the production
shift-and-stack scanner, replacing only the TESS-specific frame preparation
(pilot.clean's continuous-cadence temporal subtraction is inapplicable to
DECam; build_residual_cube already removed the static sky). Per-frame noise
scale is the robust MAD of the central region — valid while noise is
background-dominated; covariance inverse-variance convolution math is
identical to production.

Smoke validation on a synthetic noise cube (6 epochs, 10-min cadence,
512×512, unit noise): an injected linear mover at vx=-200 px/day, flux peak
~1× pixel noise recovers at the correct start position with S/N 8.5 versus
noise-control maximum 4.1 on the same grid — correct plumbing end to end on
GPU (0.7 s for 400 velocity vectors on the T4). The scan's top-10 is a flat
plateau spanning vx -230..-200: velocity uncertainty on a 50-minute baseline
is ~σx/Δt ≈ 2px/0.035d ≈ 57 px/day, i.e. the degeneracy is physical, not a
defect — quantitative confirmation that intra-night detection can localize a
mover in position but cannot pin its velocity, which is exactly why the
hierarchical design hands intra-night detections to cross-night linking.

### Real-data scan validation addendum (2026-12-21, night series 2012-10-20)

First noise-only scan of a real 5-epoch intra-night residual cube exposed the
dominant artifact class: static bright-star subtraction residuals from
cross-epoch PSF mismatch. They are coherent (positive in one epoch, negative
in another at the same position — impossible for a mover) and strong enough
to reach scan S/N 16.7, far above the gaussian expectation ~4. Fix: mask
static-source pixels (median-image flux > sky + 60 noise-sigma, dilated 6px);
only 0.3% of pixels are masked yet the noise-scan maximum drops to 5.5,
near the gaussian-scanned trials expectation. An injected mover
(integrated flux 5 in scaled units, peak ~3-6x per-frame noise) recovers at
the exact injected position with S/N 23.5 — 4x above the masked noise floor.
End-to-end chain fetch -> cube -> mask -> GPU scan -> recovery is validated
on real DECam data. Velocity remains degenerate intra-night as predicted.
Open calibration: exact sensitivity floor vs flux, artifact fraction vs
threshold, consistency vetoes — measured in the production-driver increment.

### Full-night scan addendum: cosmic-ray artifact class identified

Dense night series complete: 14 g-band epochs over 1.45 h on 2012-10-20
(30 s exposures, ~10 min cadence with one 1 h gap). Full-grid noise scan
(7500 velocity vectors, +/-300 x +/-100 px/day) yields max S/N 14.6 — but
patch inspection shows the entire signal comes from the single post-gap
epoch (5x5 flux sum 15.4 in epoch 13 vs +/-0.9 noise-level fluctuations in
all others): a single-frame cosmic-ray-like event at ~11 sigma in one pixel,
interpolated across the 1-hour gap into a fake full-coverage track. The
defense is architectural, already proven in the TESS machinery: per-frame
flux consistency (chi2) vetoes any track whose flux is dominated by one
epoch. Zero real asteroids detected in 0.15 deg2 x 1.45 h is consistent
with main-belt surface density (expected ~0.2-0.3 bright enough) — the
positive control requires either larger area or cross-night baselines.
Next increment: per-frame consistency veto in scan_series, then re-scan;
sensitivity floor vs injected flux calibration.

### Cosmic-ray contamination census and scan-impact analysis (2026-12-21 late)

The chi2 consistency veto (ported from the TESS chain machinery) was verified
correct on real data: random noise positions score chi2/dof 1.5-3.0 while
every high-S/N scan candidate scores 100+. Yet scanning deeper finds no
consistent candidate at all: every one of the 7500 velocity rows reports a
contaminated best track. Census explains why: each frame carries 100-350
pixels above 5 sigma where gaussian noise expects ~0.06 — cosmic rays and
bright transient pixel events survive the ooi pipeline at high density.
With hundreds of positive single-frame events per frame, essentially every
velocity row's best track intersects one, so artifact contamination is
scan-wide rather than localized. Post-hoc vetoes cannot reach the noise
floor; the fix must live inside the scan — per-frame flux-consistency or
robust (drop/cap-dominant-frame) stacking per trial track, the same defense
the TESS chain machinery validated at the linking level. Static bright-star
masking (earlier increment) remains necessary but is not sufficient.
Cost note: the consistency veto is cheap numpy post-processing; inside-scan
integration is a production-driver increment. The validated positive control
(injected mover, S/N 23.5 exact position) already passes the chi2 gate, so
detection + veto is proven end to end — what remains is noise-floor reach.

### Artifact zoo and the robust-scan requirement (2026-12-22 early AM)

Extended investigation of the dense night series established the DECam
artifact landscape quantitatively:

1. **Persistent-artifact mask works**: pixels with mean-abs-residual > 2x
   median across epochs (0.74% of pixels, dilated) are artifact-generating
   regardless of cause. Combined static+persistent masking (~1.9% pixels)
   is necessary and cheap.
2. **Single-epoch extended blobs are the hardest class**: multiple
   PSF-like-to-extended (10-16 px, i.e. broader than the 5 px PSF) bright
   transient blobs appear in individual raw frames — present in the RAW
   data, not subtraction artifacts. consistent with cosmic-ray shower /
   glint events in DECam's thick CCDs. One frame can carry several.
   They are point-source-enough to pass the matched filter and bright
   enough (peak 12.9x noise scale) to dominate thousands of scan rows.
3. **Clipping interacts dangerously with the chi2 veto**: clip-sigma 3.5
   suppresses the dominant frame enough that the remaining fluxes look
   "consistent" — the fake passed chi2 at 7.6. Clipping undermines the
   veto's evidence; do not use hard clipping as the artifact defense.
4. **The veto itself is correct**: noise tracks score chi2/dof 1.5-3,
   unclipped artifacts 100+. But adversarial best-pixel selection means
   every scan row is contaminated, so post-hoc vetoes cannot reach the
   noise floor — robustness must live inside the scan statistic itself
   (median/quantile stacking or per-frame downweighting, not clipping).
5. max_share based on inverse-variance is the wrong veto statistic near
   masked regions — iv concentrations mimic single-frame dominance. Flux-
   contribution share is the correct quantity; revised in the increment.

The scan-integration validation chain otherwise stands: injection recovery
exact (23.5 sigma), masking validated, veto verified. Next increment:
inside-scan robust statistic implemented in the numba/GPU kernels.

### Inside-scan robust stacking: validated (2026-12-22)

The decisive fix, after the mean-referenced drop-worst variant failed (the
weighted mean is itself artifact-contaminated) and inverse-variance weighting
proved structurally fatal (iv span across reprojected frames reaches 2000x,
so the "matched filter" degenerated into a single-frame detector — exactly
what the artifact needs): **equal-weight per-frame significance combination
with z-capping**. z_i = num_i/sqrt(iv_i) per frame, capped at |z| <= 5,
combined as Z = sum(z_i)/sqrt(n_frames). Single-frame artifact contribution
is bounded at zcap/sqrt(nt) ~ 1.3 sigma; real movers at 1-3 sigma per frame
pass unclipped. GPU kernel scan_robust_zcap in scan_robust.py.

Validated on the dense night series: noise-scan maximum drops from 15.7
(iv-weighted) / 8.2 (mean-referenced drop-worst) to **5.7**, at the gaussian
trials expectation — the noise floor is reachable for the first time. An
injected mover at flux peak ~2x per-frame noise recovers at the exact
injected position with robust S/N **12.0** vs the 5.7 floor. Velocity
recovered within grid step in vx; vy degenerate intra-night as physics
requires. Known residual limitation: top noise rows cluster at reprojection
edge/corner positions — production needs enlarged margin or explicit edge
masking. Scan cost 2 s for 7500 vectors on the T4.

Lesson recorded for the instrument-adaptation knowledge base: inverse-
variance weighting is only safe when per-frame noise calibration is uniform
and verified; equal-weight-z combination is the robust default for sparse
multi-epoch series, exactly the trade the TESS chain machinery validated
one level up at the linking stage.

### Coverage-first lesson and window-scan architecture (2026-12-22 dawn)

Deep static reference validated where coverage exists: i-band residual MAD
drops 0.29 -> 0.10 when the median uses 7 frames across 3 seasons instead of
4 frames from one window — the production architecture is confirmed correct
in principle: deep static reference from ALL same-filter frames ever taken,
scan only compact-window frames.

But the end-to-end window validation exposed a production-critical data
reality: DECam pointings dither, and a fixed cone-selected sky position has
strongly variable coverage — for the validation position the 2015-11 window
frames carry only 15-16% finite pixels with the CENTER OFF SILICON (target
at CCD x=19, edge-clamped cutouts cover a side strip). Scan coverage
requirements then fail almost everywhere. Consequence for production: scan
regions must be selected coverage-first (positions near pointing centers,
or mosaic-wide processing), never by arbitrary cone position. The earlier
dense-night validation (2012-10-20, position well covered that night) is
the correct noise-floor reference: robust z-cap scan reaches the gaussian
floor and recovers injections exactly — the scan math and statistics are
not in question; cross-night end-to-end recovery on real data awaits a
coverage-selected target, which belongs to the production-driver increment
together with the known-artifact mask thresholds.

### Cross-night window validation: chain mechanically correct, noise-floor discrimination is the remaining increment (2026-12-22 morning)

Coverage-first target selection works: moving the validation target off the
dithered field center (29.5, 0.3) gives 100% central coverage in every
frame. Deep static reference + photometric scaling + moon-lit frame
rejection produce clean cubes (residual MAD 0.09-0.12 in the best frames,
vs 0.3-0.6 before). The decisive mechanical test: a bright injected mover
in the 2024-10-21/27 cross-night window (4 frames, 6-day baseline) is
detected at the exact truth position with maximum statistic — the joint
cross-night scan chain (fetch -> reproject -> scale -> subtract -> mask ->
z-cap GPU scan) is mechanically correct end to end.

The remaining problem is statistical discrimination, not mechanics: with
only 4 frames the z-cap statistic saturates at exactly zcap*sqrt(nt)/sqrt(nt)
= 10.0 for every all-frames-capped track, and edge-of-cutout positions with
underestimated noise join real movers at the ceiling. Noise scale is measured
in the center but reprojection edges have different effective noise — ivar
misestimation inflates z there. The production fix list is now precise:
per-region noise estimation (not center-only), zcap tuned relative to
gaussian single-frame expectation, more frames per window (statistic depth
scales with sqrt(nt)), and frames with deeper exposures than the 15 s SN
shallow cadence where the archive offers them. Each is a bounded increment;
none is architectural. Data-quality lessons encoded: moon-lit frames
(20-30x sky) must be quality-filtered at selection; seeing variance across
seasons (3-6.5 px FWHM) drives photometric scaling more than transparency.

## Round-7 后半段：全尺寸验证与首次实战（2026-12-22）

**端到端注入验证（决定性，真实 14 帧全 CCD 数据）**：
- 慢速注入（TNO 速度 v(10,5) px/day，flux 3 ≈ g 22.5）：robust 10.7，位置误差 0.0px
- 快速注入（主带速度 v(1500,-2400)，flux 8）：robust 16.6，位置误差 1.0px，速度误差 ~4%
- 噪声天花板 6.2——分辨度充足。机器在全尺寸真实数据上端到端正确。

**首次实战**：2012-10-20 密集夜全帧双网格盲扫，零检出。归因：巡天扫描模式数据覆盖浅（全帧完全国产覆盖只有 8% 像素 3 帧以上），有效深度面积太小，TNO 期望 ~0.01。不是机器问题（注入对照证明）。

**灵敏度标定（GAIA 实测）**：检测地板 g≈22-23（深度叠加区）。G14.16→7504 ADU/30s peak，G16.06→1603。

**扫描测量几何教训（关键战役认知）**：
1. 巡天扫描（scanning survey）数据：目标位置每帧落在不同 CCD——提取必须全 CCD，切窗提取必然摧毁重叠
2. 快速天体过夜横穿参考帧：median 历元位置可能在帧外，慢速网格无此问题
3. 主带速度可达 -76"/h ≈ 7000px/day，fast 网格 vy 需 ±3000
4. 卷积会向无效区渗漏：有效性掩膜必须按核半径腐蚀，否则覆盖边缘伪统计主导扫描输出
5. 覆盖率要求必须按 min_frames 缩放而非全帧权重——扫描数据里全帧覆盖的位置很少
