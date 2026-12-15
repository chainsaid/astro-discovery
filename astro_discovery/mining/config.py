"""Validated configuration model for small mining pilots.

The config is deliberately declarative: production scan/chain settings live in
one namespace and benchmark-truth diagnostics live behind an explicit optional
``benchmark`` block.  This keeps answer-bearing configuration visible instead of
letting it leak into production command construction.
"""
from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

CONFIG_SCHEMA = "astro-mining-pilot-config-v1"
LABEL_RE = re.compile(r"^[A-Za-z0-9_.-]+$")

SCAN_OPTION_TYPES = {
    "bin_hours": float,
    "background_outlier_sigma": float,
    "filter_sigma": float,
    "velocity_step": float,
    "min_speed": float,
    "max_speed": float,
    "parallactic_cone_deg": float,
    "max_flux_chi2_per_dof": float,
    "margin": int,
    "calibrate_candidates": int,
    "noise_grid_count": int,
    "gpu_chunk_size": int,
    "seed": int,
    "ephemeris_step_hours": float,
    "epsf_solver": str,
}

EPSF_SOLVER_VALUES = {"rank-revealing-gelsy", "fast-normal-equations-v1"}

SCAN_FLAG_OPTIONS = {"cpu", "no_time_controls", "ephemeris_cache_only", "oriented_velocity_grid"}
STAGE_NAMES = ("acquire", "scan", "injection", "truth_score", "chain", "triage", "screen", "measurement", "archive")


def _require_mapping(value: Any, name: str) -> dict[str, Any]:
    if not isinstance(value, dict):
        raise ValueError(f"{name} must be an object")
    return value


def _resolve(base: Path, value: str | None) -> Path | None:
    if value in (None, ""):
        return None
    path = Path(value).expanduser()
    return path if path.is_absolute() else (base / path).resolve()


def _bool(value: Any, name: str) -> bool:
    if not isinstance(value, bool):
        raise ValueError(f"{name} must be boolean")
    return value


@dataclass(frozen=True)
class EpochConfig:
    label: str
    fits: Path | None = None
    sector: int | None = None
    ra_deg: float | None = None
    dec_deg: float | None = None
    size: int | None = None
    scan_metrics: Path | None = None

    @property
    def needs_acquisition(self) -> bool:
        return self.fits is None


@dataclass(frozen=True)
class FieldConfig:
    label: str
    epochs: tuple[EpochConfig, ...]


@dataclass(frozen=True)
class BenchmarkConfig:
    enabled: bool = False
    diagnostics_out: str = "production-chain-benchmark-diagnostics.json"


@dataclass(frozen=True)
class ScreeningConfig:
    known_object_radius_arcsec: float = 30.0
    known_object_min_epoch_matches: int = 2
    skybot_timeout_seconds: float = 20.0
    known_object_observer: str = "C57"
    artifact_max_stationary_fraction: float = 0.6
    artifact_max_reversed_fraction: float = 0.6
    artifact_min_random_path_score: float = 3.0
    artifact_min_same_path_local_score: float = 3.0


@dataclass(frozen=True)
class InjectionConfig:
    random_injection_count: int = 2
    random_seed: int = 7
    fluxes: tuple[float, ...] = (0.8, 1.5, 3.0)


@dataclass(frozen=True)
class ArchiveConfig:
    ztf_physical_chain_ranks: tuple[int, ...] = (1,)
    ztf_window_pad_days: float = 2.0
    ztf_max_exposures_per_group: int = 20
    ztf_min_exposures_per_group: int = 3


@dataclass(frozen=True)
class MiningPilotConfig:
    name: str
    config_path: Path
    experiment_dir: Path
    work_root: Path
    fields: tuple[FieldConfig, ...]
    stages: dict[str, bool] = field(default_factory=dict)
    scan_options: dict[str, Any] = field(default_factory=dict)
    scan_flags: dict[str, bool] = field(default_factory=dict)
    ephemeris_cache: Path | None = None
    benchmark: BenchmarkConfig = field(default_factory=BenchmarkConfig)
    screening: ScreeningConfig = field(default_factory=ScreeningConfig)
    injection: InjectionConfig = field(default_factory=InjectionConfig)
    archive: ArchiveConfig = field(default_factory=ArchiveConfig)
    triage_max_chains: int = 10
    measurement_ranks: tuple[int, ...] = (1,)

    def stage_enabled(self, name: str) -> bool:
        return bool(self.stages.get(name, False))

    @property
    def epochs(self) -> tuple[EpochConfig, ...]:
        return tuple(epoch for field in self.fields for epoch in field.epochs)


def parse_epoch(raw: dict[str, Any], base: Path) -> EpochConfig:
    _require_mapping(raw, "epoch")
    label = str(raw.get("label", ""))
    if label in {".", ".."} or not LABEL_RE.fullmatch(label):
        raise ValueError(f"invalid epoch label {label!r}")
    fits = _resolve(base, raw.get("fits"))
    scan_metrics = _resolve(base, raw.get("scan_metrics"))
    sector = raw.get("sector")
    if sector is not None:
        sector = int(sector)
    def optional_float(key):
        value = raw.get(key)
        return None if value is None else float(value)
    size = raw.get("size")
    if size is not None:
        size = int(size)
    if fits is None:
        missing = [
            key for key, value in (
                ("sector", sector), ("ra_deg", optional_float("ra_deg")),
                ("dec_deg", optional_float("dec_deg")), ("size", size),
            ) if value is None
        ]
        if missing:
            raise ValueError(f"epoch {label}: missing fits and incomplete acquisition fields {missing}")
    return EpochConfig(
        label=label,
        fits=fits,
        sector=sector,
        ra_deg=optional_float("ra_deg"),
        dec_deg=optional_float("dec_deg"),
        size=size,
        scan_metrics=scan_metrics,
    )


def validate_scan_options(options: dict[str, Any], flags: dict[str, Any]):
    unknown = sorted(set(options) - set(SCAN_OPTION_TYPES))
    if unknown:
        raise ValueError(f"unknown scan options: {unknown}")
    unknown_flags = sorted(set(flags) - SCAN_FLAG_OPTIONS)
    if unknown_flags:
        raise ValueError(f"unknown scan flags: {unknown_flags}")
    converted = {}
    for key, value in options.items():
        expected = SCAN_OPTION_TYPES[key]
        if expected is int and not isinstance(value, int):
            raise ValueError(f"scan option {key} must be an integer")
        if expected is float and not isinstance(value, (int, float)):
            raise ValueError(f"scan option {key} must be numeric")
        converted[key] = expected(value)
    if converted.get("epsf_solver") not in EPSF_SOLVER_VALUES and "epsf_solver" in converted:
        raise ValueError(f"scan option epsf_solver must be one of {sorted(EPSF_SOLVER_VALUES)}")
    converted_flags = {key: _bool(value, f"scan flag {key}") for key, value in flags.items()}
    return converted, converted_flags


def load_config(path: str | Path) -> MiningPilotConfig:
    path = Path(path).expanduser().resolve()
    raw = _require_mapping(json.loads(path.read_text(encoding="utf-8")), "mining pilot config")
    if raw.get("schema") != CONFIG_SCHEMA:
        raise ValueError(f"config schema must be {CONFIG_SCHEMA}")
    name = str(raw.get("name", "")).strip()
    if not name:
        raise ValueError("config requires a non-empty name")
    base = path.parent
    paths = _require_mapping(raw.get("paths", {}), "paths")
    experiment_dir = _resolve(base, paths.get("experiment_dir", ".")) or base
    work_root = _resolve(base, paths.get("work_root"))
    if work_root is None:
        raise ValueError("paths.work_root is required")
    ephemeris_cache = _resolve(base, paths.get("ephemeris_cache"))
    if ephemeris_cache is None:
        ephemeris_cache = experiment_dir / "tess-ephemeris-cache"

    stages_raw = _require_mapping(raw.get("stages", {}), "stages")
    unknown_stages = sorted(set(stages_raw) - set(STAGE_NAMES))
    if unknown_stages:
        raise ValueError(f"unknown stages: {unknown_stages}")
    stages = {key: _bool(value, f"stage {key}") for key, value in stages_raw.items()}
    epochs_raw = raw.get("epochs")
    fields_raw = raw.get("fields")
    if fields_raw is not None:
        if epochs_raw is not None:
            raise ValueError("use either fields or top-level epochs, not both")
        if not isinstance(fields_raw, list) or not fields_raw:
            raise ValueError("fields must be a non-empty array")
        fields = []
        for field_raw in fields_raw:
            _require_mapping(field_raw, "field")
            field_label = str(field_raw.get("label", ""))
            if field_label in {".", ".."} or not LABEL_RE.fullmatch(field_label):
                raise ValueError(f"invalid field label {field_label!r}")
            field_epochs_raw = field_raw.get("epochs")
            if not isinstance(field_epochs_raw, list) or not field_epochs_raw:
                raise ValueError(f"field {field_label} requires a non-empty epochs array")
            field_epochs = tuple(parse_epoch(item, base) for item in field_epochs_raw)
            fields.append(FieldConfig(label=field_label, epochs=field_epochs))
    else:
        if not isinstance(epochs_raw, list) or not epochs_raw:
            raise ValueError("config requires a non-empty epochs array or fields array")
        fields = [FieldConfig(label="default", epochs=tuple(parse_epoch(item, base) for item in epochs_raw))]
    field_labels = [field.label for field in fields]
    if len(field_labels) != len(set(field_labels)):
        raise ValueError("field labels must be unique")
    for field in fields:
        labels = [epoch.label for epoch in field.epochs]
        if len(labels) != len(set(labels)):
            raise ValueError(f"epoch labels must be unique within field {field.label}")
        if stages.get("chain"):
            for attr, input_name in (("fits", "FITS"), ("scan_metrics", "scan metrics")):
                if attr == "scan_metrics" and stages.get("scan"):
                    continue  # Live scans do not consume the precomputed paths.
                paths_by_epoch = {}
                for epoch in field.epochs:
                    value = getattr(epoch, attr)
                    if value is None:
                        continue
                    if value in paths_by_epoch:
                        raise ValueError(
                            f"field {field.label}: epochs {paths_by_epoch[value]} and "
                            f"{epoch.label} use the same {input_name} input"
                        )
                    paths_by_epoch[value] = epoch.label
    epochs = tuple(epoch for field in fields for epoch in field.epochs)

    scan_options, scan_flags = validate_scan_options(
        _require_mapping(raw.get("scan_options", {}) or {}, "scan_options"),
        _require_mapping(raw.get("scan_flags", {}) or {}, "scan_flags"),
    )
    benchmark_raw = _require_mapping(raw.get("benchmark", {}) or {}, "benchmark")
    benchmark = BenchmarkConfig(
        enabled=_bool(benchmark_raw.get("enabled", False), "benchmark.enabled"),
        diagnostics_out=str(benchmark_raw.get("diagnostics_out", BenchmarkConfig.diagnostics_out)),
    )
    diagnostics_name = benchmark.diagnostics_out
    if (
        not diagnostics_name
        or Path(diagnostics_name).name != diagnostics_name
        or "\\" in diagnostics_name
        or diagnostics_name in {".", ".."}
    ):
        raise ValueError("benchmark.diagnostics_out must be a plain output filename")
    if diagnostics_name == "production-chain-validation-metrics.json":
        raise ValueError("benchmark.diagnostics_out must not overwrite the production chain artifact")
    if stages.get("truth_score") and not benchmark.enabled:
        raise ValueError("truth_score stage requires benchmark.enabled=true")
    if benchmark.enabled and not stages.get("truth_score", False):
        raise ValueError("benchmark.enabled=true requires the explicit truth_score stage")
    screening_raw = _require_mapping(raw.get("screening", {}) or {}, "screening")
    allowed_screening = {
        "known_object_radius_arcsec", "known_object_min_epoch_matches", "skybot_timeout_seconds", "known_object_observer",
        "artifact_max_stationary_fraction", "artifact_max_reversed_fraction",
        "artifact_min_random_path_score", "artifact_min_same_path_local_score",
    }
    unknown_screening = sorted(set(screening_raw) - allowed_screening)
    if unknown_screening:
        raise ValueError(f"unknown screening options: {unknown_screening}")
    screening = ScreeningConfig(
        known_object_radius_arcsec=float(screening_raw.get("known_object_radius_arcsec", 30.0)),
        known_object_min_epoch_matches=int(screening_raw.get("known_object_min_epoch_matches", 2)),
        skybot_timeout_seconds=float(screening_raw.get("skybot_timeout_seconds", 20.0)),
        known_object_observer=str(screening_raw.get("known_object_observer", "C57")),
        artifact_max_stationary_fraction=float(screening_raw.get("artifact_max_stationary_fraction", 0.6)),
        artifact_max_reversed_fraction=float(screening_raw.get("artifact_max_reversed_fraction", 0.6)),
        artifact_min_random_path_score=float(screening_raw.get("artifact_min_random_path_score", 3.0)),
        artifact_min_same_path_local_score=float(screening_raw.get("artifact_min_same_path_local_score", 3.0)),
    )
    if screening.known_object_radius_arcsec <= 0.0:
        raise ValueError("screening.known_object_radius_arcsec must be positive")
    if screening.known_object_min_epoch_matches < 1:
        raise ValueError("screening.known_object_min_epoch_matches must be positive")
    if screening.skybot_timeout_seconds <= 0.0:
        raise ValueError("screening.skybot_timeout_seconds must be positive")
    if not screening.known_object_observer.strip():
        raise ValueError("screening.known_object_observer must be non-empty")

    injection_raw = _require_mapping(raw.get("injection", {}) or {}, "injection")
    allowed_injection = {"random_injection_count", "random_seed", "fluxes"}
    unknown_injection = sorted(set(injection_raw) - allowed_injection)
    if unknown_injection:
        raise ValueError(f"unknown injection options: {unknown_injection}")
    fluxes_raw = injection_raw.get("fluxes", [0.8, 1.5, 3.0])
    if not isinstance(fluxes_raw, list) or not fluxes_raw:
        raise ValueError("injection.fluxes must be a non-empty array")
    injection = InjectionConfig(
        random_injection_count=int(injection_raw.get("random_injection_count", 2)),
        random_seed=int(injection_raw.get("random_seed", 7)),
        fluxes=tuple(float(value) for value in fluxes_raw),
    )
    if injection.random_injection_count < 1:
        raise ValueError("injection.random_injection_count must be positive")
    if any(value <= 0.0 for value in injection.fluxes):
        raise ValueError("injection.fluxes must be positive")

    archive_raw = _require_mapping(raw.get("archive", {}) or {}, "archive")
    allowed_archive = {"ztf_physical_chain_ranks", "ztf_window_pad_days", "ztf_max_exposures_per_group", "ztf_min_exposures_per_group"}
    unknown_archive = sorted(set(archive_raw) - allowed_archive)
    if unknown_archive:
        raise ValueError(f"unknown archive options: {unknown_archive}")
    archive_ranks_raw = archive_raw.get("ztf_physical_chain_ranks", [1])
    if not isinstance(archive_ranks_raw, list) or not archive_ranks_raw:
        raise ValueError("archive.ztf_physical_chain_ranks must be a non-empty array")
    archive_ranks = tuple(int(value) for value in archive_ranks_raw)
    if any(value < 1 for value in archive_ranks) or len(set(archive_ranks)) != len(archive_ranks):
        raise ValueError("archive.ztf_physical_chain_ranks must contain unique positive integers")
    archive = ArchiveConfig(
        ztf_physical_chain_ranks=archive_ranks,
        ztf_window_pad_days=float(archive_raw.get("ztf_window_pad_days", 2.0)),
        ztf_max_exposures_per_group=int(archive_raw.get("ztf_max_exposures_per_group", 20)),
        ztf_min_exposures_per_group=int(archive_raw.get("ztf_min_exposures_per_group", 3)),
    )
    if archive.ztf_window_pad_days < 0.0:
        raise ValueError("archive.ztf_window_pad_days must be nonnegative")
    if archive.ztf_max_exposures_per_group < 1:
        raise ValueError("archive.ztf_max_exposures_per_group must be positive")
    if archive.ztf_min_exposures_per_group < 1:
        raise ValueError("archive.ztf_min_exposures_per_group must be positive")
    if archive.ztf_min_exposures_per_group > archive.ztf_max_exposures_per_group:
        raise ValueError("archive.ztf_min_exposures_per_group must not exceed ztf_max_exposures_per_group")

    triage_raw = _require_mapping(raw.get("triage", {}) or {}, "triage")
    triage_max_chains = int(triage_raw.get("max_chains", 10))
    if triage_max_chains < 1:
        raise ValueError("triage.max_chains must be positive")
    measurement_raw = _require_mapping(raw.get("measurement", {}) or {}, "measurement")
    ranks_raw = measurement_raw.get("physical_chain_ranks", [1])
    if not isinstance(ranks_raw, list) or not ranks_raw:
        raise ValueError("measurement.physical_chain_ranks must be a non-empty array")
    measurement_ranks = tuple(int(value) for value in ranks_raw)
    if any(value < 1 for value in measurement_ranks) or len(set(measurement_ranks)) != len(measurement_ranks):
        raise ValueError("measurement.physical_chain_ranks must contain unique positive integers")
    if not stages.get("acquire", False):
        missing_acquisition = [epoch.label for epoch in epochs if epoch.needs_acquisition]
        if missing_acquisition:
            raise ValueError(f"epochs require acquisition but acquire stage is disabled: {missing_acquisition}")
    if stages.get("triage") and not stages.get("chain", False):
        raise ValueError("triage stage requires the chain stage")
    if stages.get("screen") and not stages.get("triage", False):
        raise ValueError("screen stage requires the triage stage")
    if stages.get("archive") and not stages.get("screen", False):
        raise ValueError("archive stage requires automated screening so validation cost is only spent on screened candidates")
    if stages.get("archive") and max(archive.ztf_physical_chain_ranks) > triage_max_chains:
        raise ValueError("archive.ztf_physical_chain_ranks must be covered by triage.max_chains")
    if stages.get("measurement") and not stages.get("chain", False):
        raise ValueError("measurement stage requires the chain stage")
    if stages.get("truth_score") and not stages.get("chain", False):
        raise ValueError("truth_score stage requires the chain stage because chain diagnostics are also planned")
    if stages.get("chain"):
        short_fields = [field.label for field in fields if len(field.epochs) < 2]
        if short_fields:
            raise ValueError(f"chain stage requires at least two epochs per field: {short_fields}")
    if stages.get("measurement"):
        missing_sector = [epoch.label for epoch in epochs if epoch.sector is None]
        if missing_sector:
            raise ValueError(f"measurement stage requires numeric sector for epochs {missing_sector}")
    if not stages.get("scan", False):
        missing_metrics = [epoch.label for epoch in epochs if epoch.scan_metrics is None]
        if missing_metrics and (stages.get("injection") or stages.get("truth_score") or stages.get("chain") or stages.get("measurement")):
            raise ValueError(f"epochs lack precomputed scan_metrics for scanless stages: {missing_metrics}")
    return MiningPilotConfig(
        name=name,
        config_path=path,
        experiment_dir=experiment_dir,
        work_root=work_root,
        fields=tuple(fields),
        stages=stages,
        scan_options=scan_options,
        scan_flags=scan_flags,
        ephemeris_cache=ephemeris_cache,
        benchmark=benchmark,
        screening=screening,
        injection=injection,
        archive=archive,
        triage_max_chains=triage_max_chains,
        measurement_ranks=measurement_ranks,
    )
