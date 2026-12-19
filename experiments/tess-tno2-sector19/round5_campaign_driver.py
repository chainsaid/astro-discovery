"""Round-5 wide-area campaign driver: streaming per-field execution.

Runs the campaign pilot config field-by-field (never stage-kind-by-stage-kind),
so each field's raw downloads can be deleted as soon as its chain stage completes.
Peak disk is a handful of in-flight fields rather than the full campaign.

Why per-field ordering matters: the generic planner emits all acquires, then all
scans, then all chains; at campaign scale that means raw data for the whole shard
sits on disk until the last scan finishes. Per-field interleaving bounds peak disk
at ~(epochs per field) x ~1GB plus one field of pipeline overlap per worker.

Usage:
    python round5_campaign_driver.py CONFIG --shard K --shards N [--fields a b c]

Sharding: fields are interleaved round-robin across shards; run N driver
processes with --shard 0..N-1 for parallel execution. Resumable: a field is
skipped when its triage outcome already exists in the field work root.

Deletion policy: raw FITS are deleted only after the field's chain metrics
exist (chain inputs include raw files; triage consumes chain metrics only).
Everything deleted is re-downloadable from MAST; scan/chain/triage metrics are
retained.
"""
import json
import shutil
import subprocess
import sys
import time
from pathlib import Path

BASE = Path(__file__).resolve().parent
VENV_PYTHON = BASE.parents[1] / ".venv" / "bin" / "python"


def load_config(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def field_work_root(config: dict, field_label: str) -> Path:
    return BASE / config["paths"]["work_root"] / f"{field_label}-run" / "fields" / field_label


def triage_done(config: dict, field_label: str) -> bool:
    root = field_work_root(config, field_label)
    return any(root.glob("triage/*verdict*.json")) or any(root.glob("triage/*.json"))


def chain_metrics_path(config: dict, field_label: str) -> Path:
    return field_work_root(config, field_label) / "chain" / "production-chain-validation-metrics.json"


def write_field_config(config: dict, field: dict, out: Path) -> Path:
    single = dict(config)
    single["fields"] = [field]
    single["name"] = f"{config['name']}-{field['label']}"
    # Absolutize every path: relative paths in the generated config resolve
    # against the config file location, so a config written inside the work root
    # double-nests paths. Per-field work roots also avoid stage-name collisions:
    # single-field plans drop the field label from stage names (scan:s44), which
    # would clobber state across fields sharing one root.
    paths = dict(config["paths"])
    paths["experiment_dir"] = str(BASE)
    if "ephemeris_cache" in paths:
        paths["ephemeris_cache"] = str((BASE / paths["ephemeris_cache"]).resolve())
    paths["work_root"] = str((BASE / config["paths"]["work_root"] / f"{field['label']}-run").resolve())
    single["paths"] = paths
    path = out / f".field-config-{field['label']}.json"
    path.write_text(json.dumps(single, separators=(",", ":")) + "\n", encoding="utf-8")
    return path


def run_field(config: dict, field: dict, scratch: Path) -> dict:
    label = field["label"]
    started = time.time()
    config_path = write_field_config(config, field, scratch)
    command = [
        str(VENV_PYTHON), "-m", "astro_discovery.mining", "run", str(config_path),
        "--continue-on-failure",
    ]
    import os
    env = dict(os.environ)
    env["PYTHONPATH"] = str(BASE.parents[1])
    completed = subprocess.run(
        command, cwd=BASE, env=env,
        stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
    )
    chain = chain_metrics_path(config, label)
    raw_dir = field_work_root(config, label) / "raw"
    deleted_bytes = 0
    if chain.exists() and raw_dir.exists():
        deleted_bytes = sum(f.stat().st_size for f in raw_dir.glob("*.fits"))
        shutil.rmtree(raw_dir)
    tail = (completed.stdout or "")[-300:]
    return {
        "field": label,
        "returncode": completed.returncode,
        "minutes": round((time.time() - started) / 60.0, 2),
        "chain_completed": chain.exists(),
        "raw_deleted_bytes": deleted_bytes,
        "output_tail": tail,
    }


def main() -> int:
    args = sys.argv[1:]
    config = load_config(Path(args[0]))
    shard = int(args[args.index("--shard") + 1]) if "--shard" in args else 0
    shards = int(args[args.index("--shards") + 1]) if "--shards" in args else 1
    only = None
    if "--fields" in args:
        index = args.index("--fields")
        only = []
        for value in args[index + 1:]:
            if value.startswith("--"):
                break
            only.append(value)
    fields = config["fields"]
    if only:
        fields = [field for field in fields if field["label"] in set(only)]
    fields = [field for position, field in enumerate(fields) if position % shards == shard]
    scratch = BASE / config["paths"]["work_root"]
    scratch.mkdir(parents=True, exist_ok=True)
    results_path = scratch / f"campaign-driver-shard{shard}-results.json"
    results = json.loads(results_path.read_text(encoding="utf-8")) if results_path.exists() else []
    done = {row["field"] for row in results if row.get("returncode") == 0}
    # failed fields are retried on restart: completed stages skip via fingerprints, so only the
    # failed stage onward reruns; deterministic data-quality failures fail again cheaply
    print(f"shard {shard}/{shards}: {len(fields)} fields assigned, {len(done)} already done", flush=True)
    for field in fields:
        label = field["label"]
        if label in done:
            continue
        print(f"[{time.strftime('%H:%M:%S')}] start {label}", flush=True)
        result = run_field(config, field, scratch)
        # replace any earlier failed outcome for this field so retries never duplicate rows
        results = [row for row in results if row.get("field") != label]
        results.append(result)
        results_path.write_text(json.dumps(results, indent=1) + "\n", encoding="utf-8")
        print(
            f"[{time.strftime('%H:%M:%S')}] {label}: rc={result['returncode']} "
            f"chain={'yes' if result['chain_completed'] else 'NO'} "
            f"freed={result['raw_deleted_bytes'] / 1e9:.1f}GB {result['minutes']}min",
            flush=True,
        )
    print(f"shard {shard} complete: {len(results)} fields", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
