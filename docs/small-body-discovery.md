# Finding overlooked small Solar System bodies in public images

**Status:** Research scope and evidence requirements. This note does not report a new detection or start an experiment.

## Research question

Have public telescope archives already captured an uncatalogued asteroid, comet, or large trans-Neptunian object in multiple exposures without anyone identifying it? The primary goal is a new object, not a re-detection of an already known one. A large trans-Neptunian object may be a dwarf-planet candidate; discovery and physical classification are separate results.

## Search method

1. **Identify a specific blind spot.** Compare published search footprints, date ranges, limiting magnitudes, velocity ranges, and masks with actual archival coverage. A region marked as searched says little about objects outside the search's motion or brightness limits. Verify that the needed calibrated exposures can be downloaded and that usable data cover the proposed tracks. A metadata match alone is not coverage at the required sensitivity.
2. **Search two complementary regimes.** For asteroids and comets that are bright enough in individual exposures, link moving detections over a single night, then look for matching positions on other nights. For faint, slowly moving bodies, remove or mask fixed stars and stack exposures along plausible trial tracks; use curved tracks when a straight line would smear the signal. Inspect possible comets for a coma or tail, but do not reject a valid moving source merely because activity is not visible.
3. **Check an independent prediction.** Fit a preliminary orbit from the discovery images, then record its predicted positions and uncertainty before inspecting held-out images. Use a different epoch and, when possible, a separate instrument or survey. Check whether the object follows one consistent orbit and whether its signal can be distinguished from nearby stars, subtraction residuals, detector artifacts, and noise at displaced trial tracks.
4. **Check prior identifications.** Compare the measured track and uncertainty with MPC records and JPL ephemerides. An unmatched point or a single-night track is a lead, not proof of novelty. A known match may provide a useful earlier observation, but it is not a new object. Brightness alone does not establish size or the near-round shape required for dwarf-planet classification.

## Data requirements

| Data | What to record | Public entry points |
| --- | --- | --- |
| Previous searches | Sky footprint and dates; movement and brightness limits; masks and rejected regions; method and citation | [Rice & Laughlin 2020](https://arxiv.org/abs/2010.13791), [Han et al. TESS search](https://arxiv.org/abs/2611.18452) |
| Discovery images | Downloadable calibrated files and stable exposure IDs; UTC mid-exposure time and duration; observatory or spacecraft position; filter, world coordinate system (pixel-to-sky mapping), quality flags, masks, and sensitivity near the proposed track | [IRSA ZTF archive](https://irsa.ipac.caltech.edu/Missions/ztf.html), [MAST TESS/TESSCut](https://mast.stsci.edu/tesscut/) |
| Held-out observations | Same metadata; actual coverage of the predicted position **and its uncertainty region** at adequate sensitivity; a recorded role as holdout, not fitting data | Select another epoch or independent public archive for each target |
| Known objects | Source and query date; predicted positions and uncertainties; which catalog matches were excluded and why | [Minor Planet Center](https://www.minorplanetcenter.net/), [JPL Horizons](https://ssd.jpl.nasa.gov/horizons/) |

For a usable candidate record, retain exposure IDs and image cutouts, UTC timestamps, measured sky positions with uncertainties, the orbit and its predictions, the sensitivity or controls, and the identification and holdout checks. Keep **untested**, **inconclusive**, **known object**, and **supported new candidate** distinct. A failed search through data that were too shallow or unavailable is inconclusive, not evidence of absence.
