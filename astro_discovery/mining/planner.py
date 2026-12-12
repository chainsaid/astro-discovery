"""Dependency-ordered command planner for mining pilots."""
from __future__ import annotations

import ast
import hashlib
import json
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from .config import FieldConfig, MiningPilotConfig

PLAN_SCHEMA = "astro-mining-pilot-plan-v1"


@dataclass(frozen=True)
class PlannedStage:
    name: str
    command: tuple[str, ...]
    inputs: tuple[str, ...] = ()
    outputs: tuple[str, ...] = ()
    skip_if_outputs_exist: bool = True
    metadata: dict[str, Any] = field(default_factory=dict)
    optional_inputs: tuple[str, ...] = ()

    def as_json(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "command": list(self.command),
            "inputs": list(self.inputs),
            "optional_inputs": list(self.optional_inputs),
            "outputs": list(self.outputs),
            "skip_if_outputs_exist": self.skip_if_outputs_exist,
            "metadata": self.metadata,
        }


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _local_module_file(script_dir: Path, module: str) -> Path | None:
    parts = module.split(".")
    module_path = script_dir.joinpath(*parts).with_suffix(".py")
    if module_path.exists():
        return module_path.resolve()
    package_path = script_dir.joinpath(*parts, "__init__.py")
    if package_path.exists():
        return package_path.resolve()
    return None


def _imported_modules(path: Path) -> list[str]:
    try:
        tree = ast.parse(path.read_bytes(), filename=str(path))
    except (OSError, SyntaxError):
        return []
    modules = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            modules.extend(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
            modules.append(node.module)
    return modules


def script_code_dependencies(script: Path) -> set[Path]:
    """Resolve flat experiment-script imports without fingerprinting unrelated scripts."""
    script = script.resolve()
    resolved = set()
    pending = [script]
    while pending:
        path = pending.pop()
        if path in resolved:
            continue
        resolved.add(path)
        for module in _imported_modules(path):
            dependency = _local_module_file(path.parent, module)
            if dependency is not None and dependency not in resolved:
                pending.append(dependency)
    return resolved


def code_inputs_for_stages(stages: tuple[PlannedStage, ...]) -> list[dict[str, str]]:
    paths = set()
    package_dir = Path(__file__).resolve().parent
    paths.update(package_dir.glob("*.py"))
    for stage in stages:
        for argument in stage.command:
            path = Path(argument)
            if argument.endswith(".py") and path.exists():
                paths.update(script_code_dependencies(path))
    return [
        {"path": str(path), "sha256": _sha256(path)}
        for path in sorted(paths, key=str)
    ]


def input_file_states_for_stages(stages: tuple[PlannedStage, ...]) -> list[dict[str, object]]:
    rows = []
    seen = set()
    produced = {output for stage in stages for output in stage.outputs}
    for stage in stages:
        for value in (*stage.inputs, *stage.optional_inputs):
            if value in seen or value in produced:
                continue
            seen.add(value)
            path = Path(value)
            row = {"path": str(path), "exists": path.exists()}
            if path.exists() and path.is_file():
                stat = path.stat()
                row.update({"bytes": stat.st_size, "mtime_ns": stat.st_mtime_ns})
            rows.append(row)
    return rows


@dataclass(frozen=True)
class PilotPlan:
    config_name: str
    config_path: Path
    work_root: Path
    stages: tuple[PlannedStage, ...]

    def as_json(self) -> dict[str, Any]:
        return {
            "schema": PLAN_SCHEMA,
            "config_name": self.config_name,
            "config_path": str(self.config_path),
            "config_sha256": hashlib.sha256(self.config_path.read_bytes()).hexdigest() if self.config_path.exists() else None,
            "work_root": str(self.work_root),
            "code_inputs": code_inputs_for_stages(self.stages),
            "input_file_states": input_file_states_for_stages(self.stages),
            "stages": [stage.as_json() for stage in self.stages],
        }

    def dumps(self) -> str:
        return json.dumps(self.as_json(), indent=2, sort_keys=True) + "\n"


def _script(config: MiningPilotConfig, name: str) -> str:
    return str(config.experiment_dir / name)


def field_root(config: MiningPilotConfig, field: FieldConfig) -> Path:
    return config.work_root / "fields" / field.label


def scan_dir(config: MiningPilotConfig, field: FieldConfig, label: str) -> Path:
    return field_root(config, field) / "scans" / label


def scan_metrics_path(config: MiningPilotConfig, field: FieldConfig, epoch) -> Path:
    if config.stage_enabled("scan") or epoch.scan_metrics is None:
        return scan_dir(config, field, epoch.label) / f"matched-filter-scan-metrics-{epoch.label}.json"
    return epoch.scan_metrics

def acquired_fits_path(config: MiningPilotConfig, field: FieldConfig, epoch) -> Path:
    return epoch.fits or (field_root(config, field) / "raw" / f"{epoch.label}.fits")


def truth_score_path(config: MiningPilotConfig, field: FieldConfig, label: str) -> Path:
    return field_root(config, field) / "truth" / f"scan-truth-score-{label}.json"


def chain_metrics_path(config: MiningPilotConfig, field: FieldConfig) -> Path:
    return field_root(config, field) / "chain" / "production-chain-validation-metrics.json"


def chain_benchmark_path(config: MiningPilotConfig, field: FieldConfig) -> Path:
    return field_root(config, field) / "chain" / config.benchmark.diagnostics_out


def triage_path(config: MiningPilotConfig, field: FieldConfig) -> Path:
    return field_root(config, field) / "triage" / "candidate-triage.json"


def screened_triage_path(config: MiningPilotConfig, field: FieldConfig) -> Path:
    return field_root(config, field) / "triage" / "candidate-triage-screened.json"


def triage_index_path(config: MiningPilotConfig) -> Path:
    return config.work_root / "triage" / "candidate-triage-index.json"


def injection_metrics_path(config: MiningPilotConfig, field: FieldConfig, label: str) -> Path:
    return field_root(config, field) / "injections" / f"curve-injection-metrics-{label}.json"


def measurement_path(config: MiningPilotConfig, field: FieldConfig, label: str, physical_chain_rank: int = 1) -> Path:
    return field_root(config, field) / "measurements" / f"image-measurement-r{int(physical_chain_rank)}-{label}.json"


def ztf_archive_dir(config: MiningPilotConfig, field: FieldConfig, physical_chain_rank: int, label: str) -> Path:
    return field_root(config, field) / "archive" / "ztf" / f"r{int(physical_chain_rank)}" / label


def ztf_archive_summary_path(config: MiningPilotConfig, field: FieldConfig, physical_chain_rank: int, label: str) -> Path:
    return ztf_archive_dir(config, field, physical_chain_rank, label) / "archive-validation.json"


def archive_index_path(config: MiningPilotConfig, field: FieldConfig) -> Path:
    return field_root(config, field) / "archive" / "archive-validation-index.json"


def _scan_args(config: MiningPilotConfig) -> list[str]:
    args: list[str] = []
    for key, value in sorted(config.scan_options.items()):
        args.extend([f"--{key.replace('_', '-')}", str(value)])
    for key, enabled in sorted(config.scan_flags.items()):
        if enabled:
            args.append(f"--{key.replace('_', '-')}")
    return args


def _field_epochs(config: MiningPilotConfig):
    for field in config.fields:
        for epoch in field.epochs:
            yield field, epoch


def build_plan(config: MiningPilotConfig, python: str | None = None) -> PilotPlan:
    python = python or sys.executable
    stages: list[PlannedStage] = []
    scan_args = _scan_args(config)
    multi_field = len(config.fields) > 1

    def named(field: FieldConfig, kind: str, suffix: str | None = None) -> str:
        field_part = f"{field.label}:" if multi_field else ""
        if suffix is None:
            return f"{kind}:{field.label}" if multi_field else kind
        return f"{kind}:{field_part}{suffix}"

    for field, epoch in _field_epochs(config):
        fits_path = acquired_fits_path(config, field, epoch)
        if config.stage_enabled("acquire") and epoch.needs_acquisition:
            stages.append(PlannedStage(
                name=named(field, "acquire", epoch.label),
                command=(
                    python, "-m", "astro_discovery.mining", "acquire",
                    "--ra", str(epoch.ra_deg), "--dec", str(epoch.dec_deg),
                    "--size", str(epoch.size), "--sector", str(epoch.sector),
                    "--out", str(fits_path),
                ),
                outputs=(str(fits_path),),
                metadata={"kind": "tesscut-acquisition", "field": field.label, "epoch": epoch.label},
            ))

    scan_outputs: dict[tuple[str, str], Path] = {}
    for field, epoch in _field_epochs(config):
        fits_path = acquired_fits_path(config, field, epoch)
        metrics = scan_metrics_path(config, field, epoch)
        scan_outputs[(field.label, epoch.label)] = metrics
        if config.stage_enabled("scan"):
            output_dir = scan_dir(config, field, epoch.label)
            stages.append(PlannedStage(
                name=named(field, "scan", epoch.label),
                command=(
                    python, _script(config, "matched_filter_scan.py"), str(fits_path),
                    "--gaia-cache", str(output_dir / "gaia-dr3-cache.ecsv"),
                    "--residual-cache", str(output_dir / "gaia-residual-cache.npz"),
                    "--ephemeris-cache", str(config.ephemeris_cache),
                    "--out", str(output_dir),
                    "--metrics-name", metrics.name,
                    *scan_args,
                ),
                inputs=(str(fits_path),),
                outputs=(str(metrics),),
                metadata={"kind": "production-scan", "field": field.label, "epoch": epoch.label, "truth_free": True},
            ))

    if config.stage_enabled("injection"):
        for field, epoch in _field_epochs(config):
            fits_path = acquired_fits_path(config, field, epoch)
            metrics = scan_outputs[(field.label, epoch.label)]
            cache_dir = scan_dir(config, field, epoch.label)
            command = (
                python, _script(config, "curve_injection_recovery.py"), str(fits_path),
                "--gaia-cache", str(cache_dir / "gaia-dr3-cache.ecsv"),
                "--residual-cache", str(cache_dir / "gaia-residual-cache.npz"),
                "--ephemeris-cache", str(config.ephemeris_cache),
                "--scan-metrics", str(metrics),
                "--random-injection-count", str(config.injection.random_injection_count),
                "--random-seed", str(config.injection.random_seed),
                "--out", str(injection_metrics_path(config, field, epoch.label)),
            )
            if config.scan_flags.get("ephemeris_cache_only", False):
                command = (*command, "--ephemeris-cache-only")
            if config.scan_flags.get("cpu", False):
                command = (*command, "--cpu")
            for flux in config.injection.fluxes:
                command = (*command, "--injection-flux", str(flux))
            stages.append(PlannedStage(
                name=named(field, "injection", epoch.label),
                command=command,
                inputs=(str(fits_path), str(metrics)),
                optional_inputs=(str(cache_dir / "gaia-dr3-cache.ecsv"), str(cache_dir / "gaia-residual-cache.npz")),
                outputs=(str(injection_metrics_path(config, field, epoch.label)),),
                metadata={"kind": "curve-aware-injection-calibration", "field": field.label, "epoch": epoch.label, "truth_free": True},
            ))


    triage_outputs: list[Path] = []
    for field in config.fields:
        if config.stage_enabled("chain"):
            output_chain_count = max(
                config.triage_max_chains if config.stage_enabled("triage") else 1,
                max(config.measurement_ranks) if config.stage_enabled("measurement") else 1,
                max(config.archive.ztf_physical_chain_ranks) if config.stage_enabled("archive") else 1,
            )
            command: tuple[str, ...] = (
                python, _script(config, "production_chain_validation.py"),
                "--out", str(chain_metrics_path(config, field)),
                "--ephemeris-cache", str(config.ephemeris_cache),
                "--max-output-chains", str(output_chain_count),
                "--ephemeris-step-hours", str(config.scan_options.get("ephemeris_step_hours", 3.0)),
            )
            inputs = []
            for epoch in field.epochs:
                fits_path = acquired_fits_path(config, field, epoch)
                metrics = scan_outputs[(field.label, epoch.label)]
                command = (*command, "--epoch", epoch.label, str(fits_path), str(metrics))
                if epoch.sector is not None:
                    command = (*command, "--expected-sector", epoch.label, str(epoch.sector))
                inputs.extend([str(fits_path), str(metrics)])
            stages.append(PlannedStage(
                name=named(field, "chain"),
                command=command,
                inputs=tuple(inputs),
                outputs=(str(chain_metrics_path(config, field)),),
                metadata={"kind": "production-cross-epoch-chain", "field": field.label, "truth_free": True},
            ))

        if config.stage_enabled("triage"):
            index_source = screened_triage_path(config, field) if config.stage_enabled("screen") else triage_path(config, field)
            triage_outputs.append(index_source)
            stages.append(PlannedStage(
                name=named(field, "triage"),
                command=(
                    python, "-m", "astro_discovery.mining", "triage",
                    "--chain-metrics", str(chain_metrics_path(config, field)),
                    "--out", str(triage_path(config, field)),
                    "--max-chains", str(config.triage_max_chains),
                    "--field-label", field.label,
                ),
                inputs=(str(chain_metrics_path(config, field)),),
                outputs=(str(triage_path(config, field)),),
                metadata={"kind": "truth-free-candidate-triage", "field": field.label, "truth_free": True},
            ))

        if config.stage_enabled("screen"):
            scan_inputs = tuple(str(scan_outputs[(field.label, epoch.label)]) for epoch in field.epochs)
            command = (
                python, "-m", "astro_discovery.mining", "screen",
                "--triage", str(triage_path(config, field)),
                "--out", str(screened_triage_path(config, field)),
                "--known-object-radius-arcsec", str(config.screening.known_object_radius_arcsec),
                "--known-object-min-epoch-matches", str(config.screening.known_object_min_epoch_matches),
                "--skybot-cache-dir", str(config.work_root / "cache" / "skybot"),
                "--skybot-timeout-seconds", str(config.screening.skybot_timeout_seconds),
                "--observer", config.screening.known_object_observer,
                "--artifact-max-stationary-fraction", str(config.screening.artifact_max_stationary_fraction),
                "--artifact-max-reversed-fraction", str(config.screening.artifact_max_reversed_fraction),
                "--artifact-min-random-path-score", str(config.screening.artifact_min_random_path_score),
                "--artifact-min-same-path-local-score", str(config.screening.artifact_min_same_path_local_score),
            )
            for epoch in field.epochs:
                command = (*command, "--scan-metrics", epoch.label, str(scan_outputs[(field.label, epoch.label)]))
            stages.append(PlannedStage(
                name=named(field, "screen"),
                command=command,
                inputs=(str(triage_path(config, field)), *scan_inputs),
                outputs=(str(screened_triage_path(config, field)),),
                metadata={"kind": "automated-candidate-screening", "field": field.label, "truth_free": True},
            ))

        if config.stage_enabled("truth_score"):
            command = (
                python, _script(config, "scan_truth_scoring.py"),
                "--out-dir", str(field_root(config, field) / "truth"),
                "--ephemeris-cache", str(config.ephemeris_cache),
                "--ephemeris-step-hours", str(config.scan_options.get("ephemeris_step_hours", 3.0)),
            )
            inputs = []
            for epoch in field.epochs:
                fits_path = acquired_fits_path(config, field, epoch)
                metrics = scan_outputs[(field.label, epoch.label)]
                command = (*command, "--epoch", epoch.label, str(fits_path), str(metrics))
                inputs.extend([str(fits_path), str(metrics)])
            outputs = tuple(str(truth_score_path(config, field, epoch.label)) for epoch in field.epochs)
            stages.append(PlannedStage(
                name=named(field, "truth-score"),
                command=command,
                inputs=tuple(inputs),
                outputs=outputs,
                metadata={"kind": "post-selection-benchmark-scoring", "field": field.label, "truth_free": False},
            ))
            command = (
                python, _script(config, "chain_truth_scoring.py"),
                "--chain-metrics", str(chain_metrics_path(config, field)),
                "--out", str(chain_benchmark_path(config, field)),
            )
            inputs = [str(chain_metrics_path(config, field))]
            for epoch in field.epochs:
                command = (*command, "--truth-score", epoch.label, str(truth_score_path(config, field, epoch.label)))
                inputs.append(str(truth_score_path(config, field, epoch.label)))
            stages.append(PlannedStage(
                name=named(field, "chain-truth-score"),
                command=command,
                inputs=tuple(inputs),
                outputs=(str(chain_benchmark_path(config, field)),),
                metadata={"kind": "post-selection-chain-benchmark-scoring", "field": field.label, "truth_free": False},
            ))

        if config.stage_enabled("measurement"):
            for physical_chain_rank in config.measurement_ranks:
                for epoch in field.epochs:
                    fits_path = acquired_fits_path(config, field, epoch)
                    metrics = scan_outputs[(field.label, epoch.label)]
                    out = measurement_path(config, field, epoch.label, physical_chain_rank)
                    cache_dir = scan_dir(config, field, epoch.label)
                    command = (
                        python, _script(config, "image_likelihood_measurement.py"), str(fits_path),
                        "--scan-metrics", str(metrics),
                        "--production-chain-metrics", str(chain_metrics_path(config, field)),
                        "--physical-chain-rank", str(physical_chain_rank),
                        "--chain-epoch-label", epoch.label,
                        "--allow-missing-chain",
                        "--gaia-cache", str(cache_dir / "gaia-dr3-cache.ecsv"),
                        "--residual-cache", str(cache_dir / "gaia-residual-cache.npz"),
                        "--ephemeris-cache", str(config.ephemeris_cache),
                        "--ephemeris-step-hours", str(config.scan_options.get("ephemeris_step_hours", 3.0)),
                        "--label", epoch.label,
                        "--out", str(out),
                    )
                    cache_paths = (
                        cache_dir / "gaia-dr3-cache.ecsv",
                        cache_dir / "gaia-residual-cache.npz",
                    )
                    inputs = [
                        str(fits_path),
                        str(metrics),
                        str(chain_metrics_path(config, field)),
                    ]
                    stages.append(PlannedStage(
                        name=named(field, "measurement", f"r{physical_chain_rank}:{epoch.label}"),
                        command=command,
                        inputs=tuple(inputs),
                        optional_inputs=tuple(str(path) for path in cache_paths),
                        outputs=(str(out),),
                        metadata={
                            "kind": "lineage-linked-image-measurement",
                            "field": field.label,
                            "epoch": epoch.label,
                            "physical_chain_rank": int(physical_chain_rank),
                        },
                    ))

    if config.stage_enabled("triage") and triage_outputs:
        command = (
            python, "-m", "astro_discovery.mining", "triage-index",
            "--out", str(triage_index_path(config)),
        )
        for artifact in triage_outputs:
            command = (*command, "--artifact", str(artifact))
        stages.append(PlannedStage(
            name="triage-index",
            command=command,
            inputs=tuple(str(path) for path in triage_outputs),
            outputs=(str(triage_index_path(config)),),
            metadata={"kind": "cross-field-candidate-triage-index", "truth_free": True},
        ))

    if config.stage_enabled("archive"):
        for field in config.fields:
            archive_summaries: list[Path] = []
            for physical_chain_rank in config.archive.ztf_physical_chain_ranks:
                for epoch in field.epochs:
                    out_dir = ztf_archive_dir(config, field, physical_chain_rank, epoch.label)
                    summary = ztf_archive_summary_path(config, field, physical_chain_rank, epoch.label)
                    archive_summaries.append(summary)
                    command = (
                        python, "-m", "astro_discovery.mining", "archive-ztf",
                        "--screened-triage", str(screened_triage_path(config, field)),
                        "--chain-metrics", str(chain_metrics_path(config, field)),
                        "--physical-chain-rank", str(physical_chain_rank),
                        "--window-epoch-label", epoch.label,
                        "--ztf-script", _script(config, "ztf_validate.py"),
                        "--out", str(out_dir),
                        "--summary-out", str(summary),
                        "--cache", str(config.work_root / "cache" / "ztf-cutouts"),
                        "--metadata-cache", str(config.work_root / "cache" / "ztf-metadata" / f"{field.label}-r{physical_chain_rank}-{epoch.label}.csv"),
                        "--window-pad-days", str(config.archive.ztf_window_pad_days),
                        "--max-exposures-per-group", str(config.archive.ztf_max_exposures_per_group),
                        "--min-exposures-per-group", str(config.archive.ztf_min_exposures_per_group),
                    )
                    inputs = [
                        str(screened_triage_path(config, field)),
                        str(chain_metrics_path(config, field)),
                    ]
                    for chain_epoch in field.epochs:
                        fits_path = acquired_fits_path(config, field, chain_epoch)
                        metrics = scan_outputs[(field.label, chain_epoch.label)]
                        command = (*command, "--epoch", chain_epoch.label, str(fits_path), str(metrics))
                        inputs.extend([str(fits_path), str(metrics)])
                    stages.append(PlannedStage(
                        name=named(field, "archive-ztf", f"r{physical_chain_rank}:{epoch.label}"),
                        command=command,
                        inputs=tuple(inputs),
                        outputs=(str(summary),),
                        metadata={
                            "kind": "ztf-archive-validation",
                            "field": field.label,
                            "epoch": epoch.label,
                            "physical_chain_rank": int(physical_chain_rank),
                            "truth_free": True,
                        },
                    ))
            if archive_summaries:
                command = (
                    python, "-m", "astro_discovery.mining", "archive-index",
                    "--out", str(archive_index_path(config, field)),
                )
                for artifact in archive_summaries:
                    command = (*command, "--artifact", str(artifact))
                stages.append(PlannedStage(
                    name=named(field, "archive-index"),
                    command=command,
                    inputs=tuple(str(path) for path in archive_summaries),
                    outputs=(str(archive_index_path(config, field)),),
                    metadata={"kind": "archive-validation-index", "field": field.label, "truth_free": True},
                ))

    return PilotPlan(
        config_name=config.name,
        config_path=config.config_path,
        work_root=config.work_root,
        stages=tuple(stages),
    )
