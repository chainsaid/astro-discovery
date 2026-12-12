"""Small-body mining pilot architecture.

This package is intentionally separate from the frozen TNO-2 experiment scripts:
the scripts remain numerical reference implementations, while these interfaces
make field acquisition, production scans, cross-epoch linking, lineage-linked
measurement, and audit manifests configurable and reusable.
"""

from .config import CONFIG_SCHEMA, MiningPilotConfig, load_config
from .planner import PLAN_SCHEMA, PilotPlan, PlannedStage, build_plan
from .runner import MANIFEST_SCHEMA, run_plan
from .triage import TRIAGE_INDEX_SCHEMA, TRIAGE_SCHEMA, build_triage, build_triage_index

__all__ = [
    "CONFIG_SCHEMA",
    "MANIFEST_SCHEMA",
    "PLAN_SCHEMA",
    "TRIAGE_INDEX_SCHEMA",
    "TRIAGE_SCHEMA",
    "MiningPilotConfig",
    "PilotPlan",
    "PlannedStage",
    "build_plan",
    "build_triage",
    "build_triage_index",
    "load_config",
    "run_plan",
]
