"""Sequential, resumable execution for mining pilot plans."""
from __future__ import annotations

from contextlib import ExitStack
import hashlib
import json
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Iterable
from urllib.parse import quote

from .planner import PilotPlan, PlannedStage, code_inputs_for_stages

MANIFEST_SCHEMA = "astro-mining-pilot-run-manifest-v1"
CONTENT_HASH_INPUT_MAX_BYTES = 100 * 1024 * 1024


def sha256_file(path: str | Path, chunk_size: int = 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        while chunk := handle.read(chunk_size):
            digest.update(chunk)
    return digest.hexdigest()


def artifact_info(path: str | Path) -> dict:
    path = Path(path)
    stat = path.stat()
    row = {
        "path": str(path),
        "bytes": stat.st_size,
        "mtime_ns": stat.st_mtime_ns,
    }
    if stat.st_size <= 100 * 1024 * 1024:
        row["sha256"] = sha256_file(path)
    return row


def input_state(path_value: str, cache: dict | None = None) -> dict:
    path = Path(path_value)
    row = {"path": str(path), "exists": path.exists()}
    if path.exists() and path.is_file():
        stat = path.stat()
        key = (str(path), stat.st_size, stat.st_mtime_ns)
        if cache is not None and key in cache:
            return dict(cache[key])
        row.update({"bytes": stat.st_size, "mtime_ns": stat.st_mtime_ns})
        if stat.st_size <= CONTENT_HASH_INPUT_MAX_BYTES:
            row["sha256"] = sha256_file(path)
            row["content_identity"] = "sha256"
        else:
            row["content_identity"] = "size-mtime-ns"
        if cache is not None:
            cache[key] = dict(row)
    return row


def stage_fingerprint(plan: PilotPlan, stage: PlannedStage, state_cache: dict | None = None) -> dict:
    return {
        "stage": stage.as_json(),
        "config_sha256": sha256_file(plan.config_path) if plan.config_path.exists() else None,
        "code_inputs": code_inputs_for_stages((stage,)),
        "input_states": [input_state(value, state_cache) for value in stage.inputs],
        "optional_input_states": [input_state(value, state_cache) for value in stage.optional_inputs],
    }


def fingerprint_path(plan: PilotPlan, stage: PlannedStage) -> Path:
    safe = quote(stage.name, safe="")
    return plan.work_root / "state" / f"{safe}.fingerprint.json"


def read_json(path: Path):
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None


def _log_path(plan: PilotPlan, stage: PlannedStage) -> Path:
    safe = quote(stage.name, safe="")
    return plan.work_root / "logs" / f"{safe}.log"


def _missing_inputs(stage: PlannedStage) -> list[str]:
    return [path for path in stage.inputs if not Path(path).exists()]


def run_stage(plan: PilotPlan, stage: PlannedStage, force: bool = False, state_cache: dict | None = None) -> dict:
    outputs = [Path(path) for path in stage.outputs]
    fingerprint = stage_fingerprint(plan, stage, state_cache)
    fingerprint["output_states"] = [input_state(value, state_cache) for value in stage.outputs]
    fingerprint_file = fingerprint_path(plan, stage)
    if outputs and not force and stage.skip_if_outputs_exist and all(path.is_file() and not path.is_symlink() for path in outputs):
        if read_json(fingerprint_file) == fingerprint:
            return {"name": stage.name, "status": "skipped-existing", "elapsed_seconds": 0.0}
    missing = _missing_inputs(stage)
    if missing:
        return {"name": stage.name, "status": "failed-missing-inputs", "missing_inputs": missing}
    for path in outputs:
        path.parent.mkdir(parents=True, exist_ok=True)
    log_path = _log_path(plan, stage)
    log_path.parent.mkdir(parents=True, exist_ok=True)
    started = time.monotonic()
    # Do not let a successful exit with no new output certify files from a previous
    # run. Preserve the last outputs if the attempted replacement fails.
    backups = {}
    committed = False
    with ExitStack() as cleanup:
        try:
            for path in outputs:
                backup = None
                if path.exists() or path.is_symlink():
                    directory = cleanup.enter_context(tempfile.TemporaryDirectory(prefix=".previous-", dir=path.parent))
                    backup = Path(directory) / path.name
                    path.replace(backup)
                backups[path] = backup
            with log_path.open("w", encoding="utf-8") as log:
                log.write("$ " + " ".join(stage.command) + "\n\n")
                log.flush()
                completed = subprocess.run(
                    list(stage.command),
                    cwd=Path(__file__).resolve().parents[2],
                    stdout=log,
                    stderr=subprocess.STDOUT,
                    text=True,
                    check=False,
                )
            result = {
                "name": stage.name,
                "status": "completed" if completed.returncode == 0 else "failed",
                "returncode": int(completed.returncode),
                "elapsed_seconds": time.monotonic() - started,
                "log": str(log_path),
            }
            if completed.returncode == 0:
                missing_outputs = [str(path) for path in outputs if not path.is_file() or path.is_symlink()]
                if missing_outputs:
                    result["status"] = "failed-missing-outputs"
                    result["missing_outputs"] = missing_outputs
                else:
                    fingerprint["optional_input_states"] = [input_state(value, state_cache) for value in stage.optional_inputs]
                    fingerprint["output_states"] = [input_state(value, state_cache) for value in stage.outputs]
                    fingerprint_file.parent.mkdir(parents=True, exist_ok=True)
                    fingerprint_file.write_text(
                        json.dumps(fingerprint, separators=(",", ":"), allow_nan=False) + "\n", encoding="utf-8",
                    )
                    committed = True
            return result
        finally:
            if not committed:
                for path, backup in backups.items():
                    if path.is_file() or path.is_symlink():
                        path.unlink()
                    if backup is not None:
                        backup.replace(path)


def select_stages(plan: PilotPlan, only: Iterable[str] | None = None) -> list[PlannedStage]:
    if not only:
        return list(plan.stages)
    wanted = set(only)
    selected = [stage for stage in plan.stages if stage.name in wanted]
    missing = sorted(wanted - {stage.name for stage in selected})
    if missing:
        raise ValueError(f"unknown stage names: {missing}")
    return selected


def run_plan(plan: PilotPlan, force: bool = False, only: Iterable[str] | None = None, continue_on_failure: bool = False) -> dict:
    plan.work_root.mkdir(parents=True, exist_ok=True)
    plan_path = plan.work_root / "mining-pilot-plan.json"
    plan_path.write_text(plan.dumps(), encoding="utf-8")
    stage_results = []
    failed = None
    state_cache = {}
    failed_outputs = set()
    for stage in select_stages(plan, only=only):
        upstream_failures = sorted(failed_outputs.intersection(stage.inputs))
        if upstream_failures:
            # A failed stage's outputs are either missing or stale (run_stage restores
            # pre-existing outputs on failure). Downstream stages must not consume them,
            # or triage/chain artifacts can silently reflect an older run.
            result = {
                "name": stage.name,
                "status": "failed-upstream",
                "upstream_failed_outputs": upstream_failures,
                "returncode": None,
                "elapsed_seconds": 0.0,
            }
        else:
            result = run_stage(plan, stage, force=force, state_cache=state_cache)
        stage_results.append(result)
        if result["status"].startswith("failed"):
            failed_outputs.update(stage.outputs)
            if failed is None:
                failed = result
            if not continue_on_failure:
                break
    artifacts = []
    for stage in plan.stages:
        for output in stage.outputs:
            path = Path(output)
            if path.exists():
                artifacts.append(artifact_info(path))
    manifest = {
        "schema": MANIFEST_SCHEMA,
        "plan": str(plan.work_root / "mining-pilot-plan.json"),
        "config": str(plan.config_path),
        "config_sha256": sha256_file(plan.config_path) if plan.config_path.exists() else None,
        "config_name": plan.config_name,
        "status": "failed" if failed and not continue_on_failure else ("partial" if failed else "completed"),
        "failed_stage": None if failed is None else failed["name"],
        "python": sys.version.split()[0],
        "failed_stage_count": sum(1 for row in stage_results if row["status"].startswith("failed")),
        "stages": stage_results,
        "artifacts": artifacts,
    }
    manifest_path = plan.work_root / "mining-pilot-run-manifest.json"
    manifest_path.write_text(json.dumps(manifest, separators=(",", ":"), allow_nan=False) + "\n", encoding="utf-8")
    manifest["manifest_path"] = str(manifest_path)
    return manifest
