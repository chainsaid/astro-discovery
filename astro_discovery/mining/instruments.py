"""Instrument-agnostic configuration for scan and confirmation pipelines.

Every instrument-specific constant consumed by the discovery scan
(matched_filter_scan), confirmation scan (ztf_confirmation_scan), and
acquisition paths lives here as an InstrumentConfig block. Pipelines take a
config object; adding an instrument means adding one factory block, not
editing pipeline code.

Schema version: astro-mining-instrument-config-v1.
"""
from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

INSTRUMENT_CONFIG_SCHEMA = "astro-mining-instrument-config-v1"


@dataclass
class InstrumentConfig:
    """Instrument-specific constants for scanning and confirmation.

    observer: "geocentric" for ground-based archives, "spacecraft" for TESS-like
        observatories whose exact position matters for parallax geometry.
    difference_image_product: archive product name for difference images, or
        None if the instrument has no difference imaging (discovery scans then
        use residual caches instead).
    """

    name: str
    pixel_scale_arcsec: float
    cutout_size: int
    cutout_size_unit: str  # "px" or "arcsec"
    observer: str
    difference_image_product: str | None = None
    filter_sigma_px: float = 0.8
    clip_sigma: float = 8.0
    mask_sigma: float = 20.0
    background_outlier_sigma: float = 3.0
    scan_margin_px: int = 4
    schema: str = INSTRUMENT_CONFIG_SCHEMA
    notes: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> "InstrumentConfig":
        data = {key: value for key, value in payload.items() if key in cls.__dataclass_fields__}
        return cls(**data)


def tess() -> InstrumentConfig:
    return InstrumentConfig(
        name="tess",
        pixel_scale_arcsec=21.0,
        cutout_size=85,
        cutout_size_unit="px",
        observer="spacecraft",
        difference_image_product=None,
        notes={
            "discovery_scan": "uses Gaia residual caches rather than difference imaging",
            "cutout_size": "tesscut 85x85 px windows per sector epoch",
        },
    )


def ztf() -> InstrumentConfig:
    return InstrumentConfig(
        name="ztf",
        pixel_scale_arcsec=1.01,
        cutout_size=400,
        cutout_size_unit="arcsec",
        observer="geocentric",
        difference_image_product="scimrefdiffimg.fits.fz",
        notes={
            "confirmation_role": "confirmation archive for TESS discoveries; "
            "science images must never be used (unsubtracted stars both "
            "manufacture artifacts and destroy real signals)",
        },
    )


REGISTRY = {"tess": tess, "ztf": ztf}


def load_instrument(name: str) -> InstrumentConfig:
    try:
        return REGISTRY[name]()
    except KeyError as exc:
        raise ValueError(f"unknown instrument {name!r}; registered: {sorted(REGISTRY)}") from exc


def write_instrument_config(config: InstrumentConfig, path: str | Path) -> None:
    Path(path).write_text(json.dumps(config.to_dict(), indent=1) + "\n", encoding="utf-8")


def read_instrument_config(path: str | Path) -> InstrumentConfig:
    return InstrumentConfig.from_dict(json.loads(Path(path).read_text(encoding="utf-8")))
