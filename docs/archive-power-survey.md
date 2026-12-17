# Archive power survey beyond TESS (round-4, item 17)

**Verdict: the highest-value move is not switching archives — it is splitting
the pipeline across archives. TESS for uncontested discovery scanning, ZTF
(and optical archives generally) for confirmation. This eliminates the round-3
cost ceiling structurally instead of fighting it, and it exploits the one
niche the expert miners are not in.**

## The contestedness measurement (decisive input)

Before any compute: who already mined what, with what limits.

| Search | Data | Coverage | Velocity range | Result |
|---|---|---|---|---|
| Jongma et al. (arXiv:2611.16046, 2026) | ZTF r-band difference | 3640 deg², 327 field-nights | 0-60 arcsec/hr straight tracks | bright L4 Neptune Trojan found (possibly brightest known) |
| Geringer-Sameth et al. (arXiv:2509.25428) | ZTF r+g all northern sky, 6 yr, 850k exposures | full-sky multi-year framework, billions of trial orbits | nonlinear orbits beyond 5 AU | known objects recovered blind; Planet-9 space mostly covered |
| Brown & Batygin (arXiv:2110.13117) | ZTF public archive | Planet-9 targeted | very slow | no candidates; magnitude limits quantified |
| Rubin DP1 pipeline itself | LSSTComCam DP1, 15 deg² | full depth | standard MOPS | 431 SSOs, 93 new — already mined by the observatory |

**ZTF slow-mover shift-stack is actively contested by at least two expert
groups with multi-year head starts and larger compute.** Replicating their
methodology in the same data has low marginal discovery probability except in
niches they documented as excluded (masked galactic-plane confusion zones,
velocity edges, sensitivity floor). LSST DP1 is 15 deg² already mined by
Rubin's own pipeline — negligible marginal value.

## Raw archive comparison

| | TESS (current) | ZTF | LSST DP1 |
|---|---|---|---|
| single-epoch depth | ~TNO-2 flux (measured) | r≈20.4 (5σ, 30s) | r≈24+ per 30s visit |
| angular resolution | 21 arcsec/px | 1 arcsec/px | 0.2 arcsec/px |
| moving-object cadence | continuous per sector, 27d | every ~3 nights | dense but 7 tiny fields |
| area available | most of sky over years | ~20k+ deg² northern | 15 deg² |
| per-object confirmation cost (round-3 measured) | **extreme** (50+ full-frame windows, 10-75 GB + 50 GPU scans) | low (cutouts are small, deep, astrometrically precise) | n/a |
| contested by experts | one paper (Han/TESS) | two+ active teams at scale | mined by Rubin itself |
| TNO sky density at reach | low per deg² (depth-limited) | ~0.2/deg² at r<22.5 near ecliptic (LF: log Σ = 0.76(R−23.4)) | high but tiny area |

## The structural insight

Round-3 measured the bottleneck precisely: TESS→TESS confirmation is
economically impossible for the interesting candidates because TESS's 21-arcsec
pixels force enormous full-frame fans. **But confirmation does not need to
happen in TESS at all.** A candidate's fan in position-space is large in TESS
pixels yet tiny in absolute sky terms — and a single 1-arcsec ZTF detection
pins the position so precisely that cross-epoch linking becomes trivial.
TNO-2 itself validated the data availability: its ZTF recovery was the
original holdout confirmation.

The cross-archive split:

- **discovery scan in TESS** — cheap (already built, injection-calibrated),
  uncontested territory, covers huge sky area over the mission's years;
- **confirmation in ZTF/public optical archives** — query the archive for
  exposures covering the candidate's propagated uncertainty region, shift-stack
  the small cutouts along the TESS-measured velocity cone. Cost per candidate:
  tens of small cutouts instead of 50 full-frame TESS windows — roughly two
  orders of magnitude cheaper than the round-3 ceiling, with *better*
  astrometric precision;
- **orbital validation unchanged** — the round-1/2 machinery is
  instrument-agnostic.

The ZTF strip-mining by expert teams does not bite this design: they search
ZTF blind; we would use ZTF only for targeted confirmation of TESS-derived
candidates — a query cost orders of magnitude smaller, in a candidate space
they cannot enter because they do not run the TESS scan.

## Risks and open quantities (to be measured in item 18)

1. **Flux transfer**: are TESS-detected candidates (TNO-2-like flux) bright
   enough in ZTF r-band single/stacked exposures? TNO-2's ZTF detection says
   yes for itself; the sub-TNO-2-flux population needs the injection-style
   measurement. If the overlap population is thin, the architecture degrades
   to uncontested-but-shallow.
2. **Velocity-range mismatch**: TESS discovery velocities (1-6 px/day at
   21 arcsec/px) vs ZTF confirmation track rates — the cone conversion is
   geometric, fine, but must be validated on the oracle.
3. **Uncertainty-region coverage**: whether ZTF actually imaged the
   candidate's region at the needed epoch is per-candidate luck; coverage
   statistics must be measured (the archive is deep but not complete).

## Decision

Proceed with the cross-archive architecture: item 18 (oracle recovery:
TNO-2 through the ZTF confirmation path), then item 19 (port scan/chain
machinery to the confirmation role), then item 20 (powered pilot re-running
the v3 TESS candidate inventory — the 22 cost_skipped and 9 gpu_memory_exceeded
candidates are a ready-made test set whose TESS-side cost is already paid).
LSST DP1 and blind-ZTF replication are documented as rejected (mined out /
contested).
