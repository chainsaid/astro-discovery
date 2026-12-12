"""Post-selection benchmark diagnostics for frozen production-chain artifacts.

This entry point consumes an already written truth-free production-chain artifact
and benchmark scan scores.  It never participates in production candidate or
chain selection, so benchmark annotations cannot influence the ranked chain.
"""
import argparse
import copy
import json
from pathlib import Path

from blind_search import json_ready
from production_chain_validation import annotate_benchmark


def annotate_chain_artifact(chain_metrics, truth_scores, truth_score_files=None):
    if chain_metrics.get("schema") != "tno2-production-chain-validation-v2-truthfree":
        raise ValueError("chain diagnostics require a truth-free production-chain artifact")
    bad_scores = sorted(
        label for label, score in truth_scores.items()
        if score.get("schema") != "tno2-scan-truth-score-v1"
    )
    if bad_scores:
        raise ValueError(f"benchmark truth scores have unsupported schema for epochs: {bad_scores}")
    annotated = annotate_benchmark(copy.deepcopy(chain_metrics.get("top_physical_chains", [])), truth_scores)
    result = copy.deepcopy(chain_metrics)
    result.update({
        "schema": "tno2-production-chain-benchmark-diagnostics-v2-posthoc",
        "mode": "post-selection benchmark diagnostics derived from a frozen truth-free production chain; never used for selection",
        "top_physical_chain": annotated[0] if annotated else None,
        "top_physical_chains": annotated,
        "truth_score_files": {
            label: str((truth_score_files or {}).get(label)) if (truth_score_files or {}).get(label) is not None else None
            for label in truth_scores
        },
    })
    return json_ready(result)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--chain-metrics", type=Path, required=True)
    parser.add_argument("--truth-score", nargs=2, action="append", required=True, metavar=("LABEL", "SCORE_JSON"))
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    chain_metrics = json.loads(args.chain_metrics.read_text(encoding="utf-8"))
    truth_scores = {
        label: json.loads(Path(path).read_text(encoding="utf-8"))
        for label, path in args.truth_score
    }
    labels = set(chain_metrics.get("candidate_counts", {}))
    missing = sorted(labels - set(truth_scores))
    if missing:
        raise ValueError(f"missing benchmark truth scores for production epochs: {missing}")
    result = annotate_chain_artifact(chain_metrics, truth_scores, truth_score_files=dict(args.truth_score))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, separators=(",", ":"), allow_nan=False) + "\n", encoding="utf-8")
    top = result.get("top_physical_chain")
    print(json.dumps({
        "out": str(args.out),
        "top_errors": None if top is None else top.get("post_selection_position_errors_px"),
    }, separators=(",", ":"), allow_nan=False), flush=True)


if __name__ == "__main__":
    main()
