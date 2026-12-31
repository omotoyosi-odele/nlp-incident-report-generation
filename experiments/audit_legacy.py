"""Reproduce the legacy model-input audit without retraining a model."""
from __future__ import annotations

import csv
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def audit(root: Path = ROOT) -> dict[str, int]:
    splits = {}
    for name in ("train", "val", "test"):
        with (root / "legacy" / "data" / "model_ready" / f"{name}.csv").open(
            encoding="utf-8", newline=""
        ) as f:
            splits[name] = list(csv.DictReader(f))
    inputs = [r["input_text"] for rows in splits.values() for r in rows]
    train = {r["input_text"] for r in splits["train"]}
    return {
        "total_rows": len(inputs),
        "commands_none": sum("Commands: None" in s.splitlines() for s in inputs),
        "distinct_inputs": len(set(inputs)),
        "test_rows": len(splits["test"]),
        "test_inputs_in_training": sum(r["input_text"] in train for r in splits["test"]),
    }


if __name__ == "__main__":
    import json

    print(json.dumps(audit(), indent=2))
