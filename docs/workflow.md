# Manual research workflow

The Git repository is the source of truth for three append-only catalogs. Local SQLite indexes their versions and stores match decisions and outcomes. No database, credentials, or raw image downloads belong in Git.

## Curation

1. Prepare one reviewed JSON record using the relevant file in [the catalogs](../catalogs/) as a template. An AI tool can propose records, but source, coverage, usage rights and quality still need review.
2. Run `python -m astro_discovery curate path/to/reviewed-record.json`. The command adds it under `catalogs/<kind>/<id>--<version>.json`. An identical import is a no-op. Correct an entry by incrementing its integer version and retaining the old file.
3. Review the diff before committing. The validation command checks fields and source URL format, not scholarly accuracy or rights.

Records contain a stable ID, version, title and HTTPS sources. Data records add the instrument, capability tags and a circular sky/time envelope (ICRS degrees and inclusive ISO dates). Method records add compatible inputs, speed range in pixels/day for that image product, and a repository-relative entry point. Hypothesis records add discovery and validation envelopes, required capabilities, an expected speed range, a prediction, an alternative, and a rejection condition. A coarse envelope is an eligibility filter; it does not prove every exposure covers the target or that the images are deep enough.

## Discovery

Run `python -m astro_discovery discover`. This compares the catalogs against the local index and reevaluates combinations whose discovery data, method, hypothesis, or eligible validation data changed. It checks coverage, required capabilities, and the method's movement range. A combination becomes `ready` only when a separate instrument also meets the configured coverage and capability filter. Here `ready` means **ready for human review**, not observed, proven, or novel.

A deterministic match key identifies the three exact record versions. Adding suitable validation metadata updates the same match rather than duplicating it. Revisions to the primary input versions create new match keys and leave older decisions in the audit log. Run `python -m astro_discovery status` to see active briefs and recorded outcomes.

Before running real searches, review costs, baselines, thresholds, masks, and holdout roles. Execute reviewed methods intentionally: the matcher never executes a command from a catalog record. After reviewing a run, record its outcome with:

```sh
python -m astro_discovery record-outcome MATCH_KEY RUN_ID inconclusive "Weak peak; independent data missing."
```

Keep durable run metrics and evidence in an experiment directory, as in the [Sector 19 pilot](../experiments/tess-tno2-sector19/). Use its feedback to propose the next catalog revision. The database can rebuild the catalog index and current matches, but local outcomes and transition history are not reconstructed automatically and should be backed up separately if needed.

## Scope of this milestone

The framework implements manual ingestion, conservative metadata matching, deduplication and outcome recording. It does not crawl the web, schedule itself, dispatch arbitrary methods, assess novelty automatically, or validate astronomical claims. The initial case is a guided local baseline; an independent blind search and cross-instrument validation are still open.
