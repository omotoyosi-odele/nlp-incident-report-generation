"""Verify the frozen experiment artifacts and optionally replay the dataset selection."""
from __future__ import annotations

import csv
import json
from collections import Counter
from pathlib import Path
from statistics import mean

from .final_incident_evaluation import ARMS, DIMENSIONS, select_cases, sha

ROOT = Path(__file__).resolve().parents[1]


def require(condition, reason):
    if not condition:
        raise ValueError(reason)


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def read_csv(path):
    with path.open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def verify(root: Path = ROOT):
    root = Path(root)
    test = root / "evaluation/test"
    scores = read_json(test / "incident_final_test_scores.json")
    manifest = read_json(test / "test_manifest.json")
    comparison = read_json(test / "test_comparison.json")
    for name, digest in scores["source_sha256"].items():
        require(sha(test / name) == digest, f"Frozen artifact changed: {name}")
    require(manifest == scores["manifest"] and manifest["status"] == "completed",
            "Final manifest mismatch")
    rows = read_csv(test / "blind_review_graded.csv")
    blind = read_csv(test / "blind_review.csv")
    key = {r["incident_id"]: r for r in read_json(test / "review_key.json")}
    selected = {r["incident_id"]: r for r in manifest["selected"]}
    decoded = {r["incident_id"]: r for r in scores["cases"]}
    require(len(rows) == len(blind) == len(key) == len(selected) == len(decoded) == 30,
            "Expected 30 unique incidents")
    require({r["incident_id"] for r in rows} == {r["incident_id"] for r in blind}
            == set(key) == set(selected) == set(decoded), "Review ID mismatch")
    require(len(Counter((r["scenario_id"], r["configuration"]) for r in selected.values())) == 15
            and set(Counter((r["scenario_id"], r["configuration"]) for r in selected.values()).values()) == {2},
            "Sample is not balanced")
    blind_by_id = {r["incident_id"]: r for r in blind}
    results = {arm: {} for arm in ARMS}
    for row in rows:
        ident = row["incident_id"]
        require(all(row[k] == blind_by_id[ident][k] for k in (
            "incident_id", "scenario_id", "configuration", "source_timeline",
            "reference_report", "reference_root_status", "reference_outcome",
            "candidate_A", "candidate_B", "candidate_C")), "Blinded source or candidates changed")
        require(all(row[k] == selected[ident][k] for k in ("scenario_id", "configuration")),
                "Selected stratum mismatch")
        require({key[ident][letter] for letter in "ABC"} == set(ARMS), "Invalid review key")
        for letter in "ABC":
            arm = key[ident][letter]
            values = {dim: int(row[f"{letter}_{dim}"]) for dim in DIMENSIONS}
            require(all(v in (0, 1, 2) for v in values.values()), "Rating outside rubric")
            require(decoded[ident]["candidates"][arm] == {
                "candidate_letter": letter, "ratings": values, "total": sum(values.values())
            }, "Decoded grade mismatch")
            results[arm][ident] = values
    for arm, cases in results.items():
        summary = scores["summary"][arm]
        totals = [sum(v.values()) for v in cases.values()]
        require(summary["mean_total_out_of_10"] == mean(totals)
                and summary["total_rubric_points"] == sum(totals), f"Totals differ: {arm}")
        require(summary["all_five_full_credit"] == totals.count(10), f"Full credit differs: {arm}")
        require(summary["at_least_one_zero_in_first_four"] == sum(
            any(v[d] == 0 for d in DIMENSIONS[:4]) for v in cases.values()),
            f"Core error count differs: {arm}")
        for dim in DIMENSIONS:
            require(summary["dimensions"][dim]["mean_out_of_2"] == mean(v[dim] for v in cases.values()),
                    f"Dimension mean differs: {arm}, {dim}")
        require(summary["automated_metrics"] == comparison["arms"][arm], "Automated metrics mismatch")
    differences = [sum(results["concise_qwen"][i].values()) -
                   sum(results["fine_tuned_flan"][i].values()) for i in selected]
    require(scores["paired_concise_qwen_vs_fine_tuned_flan"] == {
        "wins": sum(d > 0 for d in differences), "ties": differences.count(0),
        "losses": sum(d < 0 for d in differences)}, "Paired comparison mismatch")
    print("Verified frozen review, artifact hashes, 90 candidate grades and score aggregation.")

    # Data can be regenerated without the external training checkpoint.
    if (root / "candidate_data").exists() or (root / "model_ready").exists():
        for directory, names in (("candidate_data", ("quality_report.json", "split_manifest.json")),
                                 ("model_ready", ("preprocessing_report.json",))):
            for name in names:
                require(sha(root / directory / name) == sha(root / "evaluation/dataset" / name),
                        f"Regenerated manifest differs: {name}")
        report_path = root / "model_ready/preprocessing_report.json"
        report = read_json(report_path)
        # This is a reconstruction of the data checks, NOT the original training manifest.
        data_checks = {"status": "completed", "preprocessing_report_sha256": sha(report_path),
                       "data_sha256": {n: report["splits"][n]["model_ready_csv_sha256"]
                                       for n in ("train", "val")}}
        for name in ("train", "val", "test"):
            require(sha(root / "candidate_data" / f"{name}.csv") ==
                    report["splits"][name]["raw_csv_sha256"], f"Raw {name} differs")
        require(sha(root / "model_ready/test.csv") == manifest["test_sha256"]
                and sha(root / "candidate_data/test_audit.jsonl") == manifest["test_audit_sha256"],
                "Frozen test data mismatch")
        chosen, meta = select_cases(root, data_checks)
        require([{"incident_id": r["incident_id"],
                  "scenario_id": meta[r["incident_id"]]["scenario_id"],
                  "configuration": meta[r["incident_id"]]["configuration"]} for r in chosen]
                == manifest["selected"], "Held-out selection differs")
        for r in chosen:
            require(r["input_text"] == blind_by_id[r["incident_id"]]["source_timeline"]
                    and r["target_text"] == blind_by_id[r["incident_id"]]["reference_report"],
                    "Regenerated held-out example differs")
        print("Verified regenerated data hashes and exact 30-case selection.")
    else:
        print("Dataset not generated locally; skipped data hash and selection replay.")


if __name__ == "__main__":
    verify()
