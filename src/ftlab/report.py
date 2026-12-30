"""Score the saved outputs and write results/summary.json, which the dashboard reads.

python -m ftlab.report
"""

from __future__ import annotations

import argparse
import json
import statistics
from pathlib import Path

from . import data, metrics
from .metrics import LABELS


def percentile(values: list[float], q: float) -> float:
    ordered = sorted(values)
    pos = q * (len(ordered) - 1)
    low = int(pos)
    high = min(low + 1, len(ordered) - 1)
    return ordered[low] + (ordered[high] - ordered[low]) * (pos - low)


def latency_summary(path: Path) -> dict:
    raw = json.loads(path.read_text())
    seconds = [r["seconds"] for r in raw["runs"]]
    return {
        "hardware": raw["hardware"],
        "dtype": raw["dtype"],
        "n": len(seconds),
        "p50_seconds": percentile(seconds, 0.5),
        "p95_seconds": percentile(seconds, 0.95),
        "mean_prompt_tokens": statistics.mean(r["prompt_tokens"] for r in raw["runs"]),
        "mean_output_tokens": statistics.mean(r["output_tokens"] for r in raw["runs"]),
        "output_tokens_per_second": sum(r["output_tokens"] for r in raw["runs"]) / sum(seconds),
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--results", type=Path, default=Path("results"))
    parser.add_argument("--test-file", type=Path, default=Path("data/test.jsonl"))
    args = parser.parse_args()

    test = data.load(args.test_file)
    summary: dict = {"systems": {}}
    rows = {e["id"]: {**e, "outputs": {}} for e in test}
    for system, label in LABELS.items():
        path = args.results / "predictions" / f"{system}.jsonl"
        if not path.exists():
            continue
        raw = {r["id"]: r["raw"] for r in data.load(path)}
        missing = rows.keys() - raw.keys()
        if missing:
            raise SystemExit(f"{path} has no output for {len(missing)} test examples; finish that run first")
        scores = {i: metrics.score_one(raw[i], rows[i]["target"]) for i in rows}
        for i, score in scores.items():
            rows[i]["outputs"][system] = {"raw": raw[i], **score}
        entry = {"label": label, **metrics.summarize(list(scores.values()))}
        entry["by_game"] = {
            name: metrics.summarize([scores[e["id"]] for e in test if e["unseen_game"] == flag])
            for name, flag in (("seen", False), ("unseen", True))
        }
        for part in entry["by_game"].values():
            del part["per_field"], part["schema_errors"]
        lat = args.results / "latency" / f"{system}.json"
        if lat.exists():
            entry["latency"] = latency_summary(lat)
        summary["systems"][system] = entry
        print(
            f"{label:22} exact {entry['exact_match']:.1%}  field F1 {entry['field_f1']:.1%}  "
            f"schema {entry['schema_compliance']:.1%}  JSON {entry['json_valid']:.1%}  "
            f"p50 {entry.get('latency', {}).get('p50_seconds', float('nan')):.2f}s"
        )
    (args.results / "summary.json").write_text(json.dumps(summary, indent=1))
    with (args.results / "examples.jsonl").open("w", encoding="utf-8") as f:
        for row in rows.values():
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


if __name__ == "__main__":
    main()
