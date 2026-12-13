"""Archive-validation adapters for moving-followup scan-state leads."""

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from gaia_starfield import sha256_file  # noqa: E402
from moving_followup_mosaic import compact_write  # noqa: E402

ZTF_CHAIN_ADAPTER_SCHEMA = "astro-moving-followup-ztf-chain-adapter-v1"


def write_ztf_chain_adapter(joint_validation_path, discovery_epoch_label, out_path):
    """Write the ranked scan-candidate adapter consumed by ztf_validate.

    ztf_validate fits a quadratic-plus-parallax ephemeris through ranked scan
    candidates.  Its input format historically came from fixed-field production
    chains; this adapter makes the moving-followup lineage explicit instead of
    relabelling the scan-state validation as a fixed-field chain.
    """
    joint_validation_path = Path(joint_validation_path)
    validation = json.loads(joint_validation_path.read_text())
    if validation.get("schema") != "astro-moving-followup-scan-reuse-validation-v1":
        raise ValueError("ZTF chain adaptation requires a moving-followup scan-reuse validation artifact")
    selected = validation.get("selected_chain")
    if selected is None:
        raise ValueError("cannot adapt a scan-reuse validation without a selected chain")
    epoch_ranks = {
        str(discovery_epoch_label): int(validation["inputs"]["candidate_rank"]),
    }
    for label, match in sorted((selected.get("epoch_matches") or {}).items()):
        epoch_ranks[label] = int(match["candidate"]["rank"])
    chain = {
        "physical_chain_rank": 1,
        "epoch_ranks": epoch_ranks,
        "scan_state_distance_au": selected.get("distance_au"),
        "scan_state_score": selected.get("score"),
    }
    payload = {
        "schema": ZTF_CHAIN_ADAPTER_SCHEMA,
        "mode": "post-selection chain adapter for ztf_validate quadratic-ephemeris archival diagnostics; not a fixed-field production chain artifact",
        "source_joint_validation": {
            "path": joint_validation_path.name,
            "sha256": sha256_file(joint_validation_path),
        },
        "inputs": validation.get("inputs"),
        "discovery_epoch_label": str(discovery_epoch_label),
        "candidate_counts": validation.get("candidate_counts"),
        "chain_count": 1,
        "physical_chain_count": 1,
        "epoch_ranks": epoch_ranks,
        "top_physical_chain": chain,
        "top_physical_chains": [chain],
        "caveats": [
            "This adapter carries ranked scan-candidate lineage needed by ztf_validate; it is not itself scan-state validation evidence.",
            "Archive peak scores require independent control validation before they can be interpreted as detections.",
        ],
    }
    compact_write(payload, out_path)
    return payload


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("joint_validation", type=Path)
    parser.add_argument("--discovery-epoch-label", required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)
    payload = write_ztf_chain_adapter(args.joint_validation, args.discovery_epoch_label, args.out)
    print(json.dumps({"out": str(args.out), "epoch_ranks": payload["epoch_ranks"]}, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
