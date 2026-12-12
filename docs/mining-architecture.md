# Mining-pilot architecture

This document defines the architecture boundary for using the TNO-2 reproduction pipeline as a small-body lead-mining system. It is deliberately **not** an all-sky rewrite. The immediate goal is to mine a limited set of high-value TESS cutouts while preserving the evidence controls that made the TNO-2 reproduction auditable.

## Design decision

The numerical experiment scripts remain the frozen reference implementations. The new architecture is an adapter and orchestration layer in `astro_discovery/mining/`; it does not silently rewrite scan kernels, noise models, orbit propagation, or archive validation. This avoids a cosmetic refactor changing scientific behavior before the mining dataflow itself is understood.

The boundary is:

| Layer | Owner | Contract |
| --- | --- | --- |
| Field configuration | `astro_discovery.mining.config` | Declarative epoch labels, FITS paths or TESScut coordinates, scan parameters, stage switches |
| Acquisition | `astro_discovery.mining.tesscut` | Deterministic local FITS path for a requested TESS sector/cutout |
| Production scan | `matched_filter_scan.py` | Truth-free scan metrics with schema `tno2-matched-filter-scan-v2-truthfree` |
| Cross-epoch linking | `production_chain_validation.py` | Truth-free production-chain artifact with immutable epoch candidate lineage |
| Candidate triage | `astro_discovery.mining.triage` | Per-field truth-free review queue plus a cross-field triage index, with explicit unscreened known-object/artifact states |
| Image measurement | `image_likelihood_measurement.py` | Measurement seeds consume a selected ranked physical production chain, never benchmark truth |
| Benchmark scoring | `scan_truth_scoring.py`, `chain_truth_scoring.py` | Optional post-selection diagnostics only; never production inputs |
| Run evidence | `astro_discovery.mining.runner` | Ordered stage log, skip/resume behavior, output hashes, machine-readable manifest |

## Truth-free dataflow

The planner enforces this order:

```text
acquire epochs (optional)
  -> production scan per epoch
  -> production cross-epoch chain
  -> truth-free per-field candidate triage artifact
  -> optional benchmark scan truth scores
  -> optional post-hoc chain benchmark annotations
  -> optional lineage-linked image measurements
  -> cross-field candidate triage index after per-field queues
```

`chain_truth_scoring.py` is intentionally separate from `production_chain_validation.py`. The production chain is written first with no truth arguments. Benchmark diagnostics consume the frozen chain artifact afterward, so even a configuration error cannot make truth affect chain ranking.

## Configuration schema

Mining pilots use schema `astro-mining-pilot-config-v1`. A minimal production-only config has:

```json
{
  "schema": "astro-mining-pilot-config-v1",
  "name": "example-pilot",
  "paths": {
    "experiment_dir": "experiments/tess-tno2-sector19",
    "work_root": "mining-runs/example-pilot"
  },
  "stages": {
    "acquire": true,
    "scan": true,
    "truth_score": false,
    "chain": true,
    "triage": true,
    "measurement": true
  },
  "scan_options": {
    "velocity_step": 0.04,
    "min_speed": 1.0,
    "max_speed": 6.0
  },
  "fields": [
    {
      "label": "field-001",
      "epochs": [
        {"label": "s19", "sector": 19, "ra_deg": 82.0, "dec_deg": 38.8, "size": 85}
      ]
    }
  ]
}
```

Paths are resolved relative to the config file. `fields` is the batching unit: every field has its own independent chain, triage queue, truth sidecars, and measurements. Epoch labels must be unique within a field; field labels must be unique across the pilot. The legacy flat `epochs` form is still accepted as a single `default` field for small regression configs. Measurement commands receive the configured chain epoch label explicitly, so labels need not be `s{sector}`; numeric sectors remain required for acquisition/regression metadata. Scan metrics are the authoritative record of scan binning, quality rejection, matched-filter, velocity-grid, and ephemeris-step settings used to rebuild measurement contexts.

Benchmark truth is not just another scan option. It requires both:

```json
"stages": {"truth_score": true},
"benchmark": {"enabled": true}
```

This double opt-in is intentional. A mining run for unknown objects should leave both disabled.

## Running

From the repository root:

```sh
# Inspect the exact commands without running them.
.venv/bin/python -m astro_discovery.mining plan experiments/tess-tno2-sector19/mining-pilot-tno2-regression.json

# Execute or resume a run. Existing stage outputs are reused only when their stage
# fingerprint matches; fingerprints cover command, config, scanner/orchestrator code,
# and input state. Rebuildable measurement caches are optional fingerprint inputs: they may be
# absent on a cold run, but later changes still invalidate dependent measurement outputs.
# Changed upstream artifacts invalidate downstream stages. --force reruns.
.venv/bin/python -m astro_discovery.mining run experiments/tess-tno2-sector19/mining-pilot-tno2-regression.json

# Rerun one stage, assuming inputs already exist.
.venv/bin/python -m astro_discovery.mining run CONFIG --only chain --force
```

Each run writes under `paths.work_root`:

```text
mining-pilot-plan.json           exact expanded command plan
mining-pilot-run-manifest.json   stage status, hashes, bytes, logs
logs/                            stdout/stderr per stage
fields/<field>/raw/              deterministic acquired FITS paths
fields/<field>/scans/            per-epoch scan outputs and caches
fields/<field>/chain/            production chain and optional benchmark diagnostics
fields/<field>/triage/           compact per-field candidate review queue
fields/<field>/truth/            optional scan truth sidecars
fields/<field>/measurements/     optional lineage-linked measurements
triage/candidate-triage-index.json   cross-field review queue
```

Working outputs are ignored by Git. Commit only compact metrics that are deliberately promoted into an experiment evidence chain.

## Observation-channel boundaries

A field/epoch label names a channel; it is not evidence that the underlying observation is unique. The pilot stores generated scans and mutable Gaia/residual caches under that channel's run directory, even when a precomputed scan is read from an external location.

- The linker accepts only production scan artifacts with a matching FITS SHA-256. The scan sector and any configured sector must agree with the raw FITS header. It rejects repeated files, repeated scans, and overlapping raw TESS cadence windows within a field, including cutouts repackaged under different names. This is deliberately conservative: overlapping observations must not be represented as separate epochs in this pilot.
- The production chain records which FITS and scan bytes were used for each epoch. Production image measurement accepts only that same pair from a truth-free chain. Regenerate older chain JSON before passing it to the measurement command; do not relabel benchmark diagnostics as production evidence.
- TESScut starts with a clean download directory. When rerunning a stage, its previous outputs cannot satisfy the new run; if the attempt fails, the previous files are restored rather than relabeled as newly produced.

## Regression contract

`experiments/tess-tno2-sector19/mining-pilot-tno2-regression.json` is a scanless regression config using the committed TNO-2 scan metrics and local FITS cutouts. Its chain stage must reproduce the frozen production chain exactly. The current smoke result is:

- chi2: `40.69988628607753`
- epoch ranks: `{"s19": 1, "s59": 2, "s73": 1}`
- physical chain count: `6`

This regression protects the adapter boundary: changing orchestration must not change the blind production chain.

## What this architecture does and does not solve

Solved now:

- repeatable field/epoch configuration instead of copied shell commands;
- deterministic acquisition output paths;
- production truth-free command construction;
- field-centric batching with independent cross-epoch chains;
- compact per-field triage artifacts plus a cross-field review index;
- lineage-linked measurement of configurable physical-chain ranks, with explicit unavailable artifacts when a field has fewer physical chains than requested;
- explicit post-selection benchmark namespace;
- ordered execution with resumable outputs, per-stage input/output fingerprint invalidation, optional rebuildable-cache provenance, and content hashes;
- a regression path proving the existing TNO-2 chain survives the new architecture.

Still open before scale-up:

1. **Known-object and artifact screening.** The triage schema carries these as explicit `not-run`/`unscreened` states, but automated ephemeris crossmatch and artifact classifiers are not yet implemented.
2. **Batch acquisition.** TESScut acquisition is sequential and unthrottled; a real pilot needs retry, rate-limit, checksum, and partial-failure handling.
3. **Scan kernel extraction.** CPU/GPU kernels remain inside experiment scripts. Extract them only after pilot throughput measurements show which interface is actually needed.
4. **Archive validation automation.** ZTF/PS1/IGAPS validation remains expert-driven and posterior-guided. It should trigger only for top triage candidates.
5. **Formal coverage and false-alarm semantics.** Mining-pilot scan/control statistics remain conditional empirical diagnostics, not all-sky probabilities.
6. **Distributed execution.** The runner is sequential by design. Parallelism should be added at the epoch/acquisition layer after the correctness contract is stable.

## Next implementation gate

Do not start a 30-50-cutout pilot merely because the runner exists. First add automated known-object/artifact screening and a pilot selection configuration: which sky regions, which sectors, maximum epochs per field, scan budget, and stop criteria. Otherwise the pilot can consume GPU time without producing reviewable leads.
