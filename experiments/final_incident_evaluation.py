"""Frozen 30-incident held-out comparison: zero-shot FLAN, tuned FLAN, concise Qwen.

Use in the existing Qwen Colab runtime. Never use references, audit status labels,
or family IDs as model inputs. Select 2 cases / family / configuration with a
fixed seed before generating or inspecting any predictions. No tuning follows.
"""
from __future__ import annotations

import csv
import hashlib
import json
import random
import sys
import time
from collections import defaultdict
from pathlib import Path

SEED = 42
REVIEW_SEED = 43
PER_GROUP = 2
QWEN_ID = "Qwen/Qwen3-4B-Instruct-2507"
QWEN_CAP = 768
QWEN_SUFFIX = """

Write a concise incident report of no more than 150 words.

Use exactly these three headings:
Root cause:
Resolution:
Preventive action:

Write one short paragraph per heading.
Do not include a title, introduction, or incident metadata.
Do not repeat the timeline.
Do not convert relative timestamps to absolute times.
Do not invent facts or measurements.
Preserve uncertainty where evidence is insufficient.
Distinguish attempted actions from verified recovery.
"""
ARMS = ("zero_shot_flan", "fine_tuned_flan", "concise_qwen")
DIMENSIONS = ("root_cause_supported", "uncertainty_calibrated", "resolution_supported", "outcome_calibrated", "preventive_action_relevant")


def sha(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def write_json(path, value):
    path = Path(path)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")
    tmp.replace(path)


def read_rows(path):
    with Path(path).open(encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        if set(reader.fieldnames or []) != {"incident_id", "input_text", "target_text"}:
            raise ValueError(f"Unexpected model-ready schema: {path}")
        rows = list(reader)
    if not rows or len({r["incident_id"] for r in rows}) != len(rows) or any(not all(r[k].strip() for k in r) for r in rows):
        raise ValueError(f"Missing values or duplicate IDs in {path}")
    return rows


def select_cases(data_root, train_manifest):
    """Verify frozen data and choose solely from IDs and family/configuration metadata."""
    root = Path(data_root)
    md, cd = root / "model_ready", root / "candidate_data"
    report = read_json(md / "preprocessing_report.json")
    if train_manifest.get("status") != "completed":
        raise ValueError("Training run must be completed and validation-selected")
    if sha(md / "preprocessing_report.json") != train_manifest["preprocessing_report_sha256"]:
        raise ValueError("Preprocessing report differs from saved training manifest")
    splits = {}
    for name in ("train", "val", "test"):
        path = md / f"{name}.csv"
        expected = report["splits"][name]
        if sha(path) != expected["model_ready_csv_sha256"]:
            raise ValueError(f"Changed {name} data")
        if name != "test" and sha(path) != train_manifest["data_sha256"][name]:
            raise ValueError(f"{name} differs from data used for training")
        splits[name] = read_rows(path)
        if len(splits[name]) != expected["rows"]:
            raise ValueError(f"Unexpected {name} row count")
    if [len(splits[n]) for n in ("train", "val", "test")] != [900, 300, 300]:
        raise ValueError("Expected the original 900/300/300 dataset")
    train_val = splits["train"] + splits["val"]
    test = {r["incident_id"]: r for r in splits["test"]}
    if set(test) & {r["incident_id"] for r in train_val}:
        raise ValueError("Test incident ID overlaps train/validation")
    if {r["input_text"] for r in test.values()} & {r["input_text"] for r in train_val}:
        raise ValueError("Exact test source overlaps train/validation")
    families = {name: set(value) for name, value in report["split_manifest"]["scenario_families"].items()}
    if families["test"] & (families["train"] | families["val"]) or len(families["test"]) != 5:
        raise ValueError("Test scenario families are not disjoint")
    if sha(cd / "test.csv") != report["splits"]["test"]["raw_csv_sha256"]:
        raise ValueError("Raw test CSV differs from original preprocessing provenance")
    audit = {}
    with (cd / "test_audit.jsonl").open(encoding="utf-8") as f:
        for line in f:
            a = json.loads(line)
            ident = a["incident_id"]
            if a["split"] != "test" or ident in audit:
                raise ValueError("Invalid test audit ID or split")
            # Preserve only grouping/evaluation metadata, never a prompt field.
            audit[ident] = {k: a[k] for k in ("scenario_id", "configuration", "root_cause_status", "outcome_status")}
    if set(audit) != set(test) or {a["scenario_id"] for a in audit.values()} != families["test"]:
        raise ValueError("Audit/model-ready test ID or family mismatch")
    groups = defaultdict(list)
    for ident, a in audit.items():
        groups[a["scenario_id"], a["configuration"]].append(ident)
    if set(groups) != {(family, variant) for family in families["test"] for variant in ("base", "V1", "V2")}:
        raise ValueError("Expected exactly 15 family/configuration strata")
    rng = random.Random(SEED)
    ids = []
    for group in sorted(groups):
        ids.extend(rng.sample(sorted(groups[group]), PER_GROUP))
    rng.shuffle(ids)
    return [test[i] for i in ids], {i: audit[i] for i in ids}


def metric_functions(data_root):
    # Reuse the exact training package's original ROUGE and section parser.
    sys.path.insert(0, str(Path(data_root).resolve()))
    from incident_generation.report_metrics import rouge_scorer, score_pair, aggregate, by_family, family_macro
    return rouge_scorer(), score_pair, aggregate, by_family, family_macro


def qwen_generate(model, tokenizer, source):
    import torch
    prompt = tokenizer.apply_chat_template([{"role": "user", "content": source + QWEN_SUFFIX}], tokenize=False, add_generation_prompt=True)
    inputs = tokenizer(prompt, return_tensors="pt", add_special_tokens=False).to(model.device)
    with torch.inference_mode():
        output = model.generate(**inputs, max_new_tokens=QWEN_CAP, do_sample=False)
    generated = output[0][inputs.input_ids.shape[1]:]
    n = int(len(generated))
    return tokenizer.decode(generated, skip_special_tokens=True), n, n >= QWEN_CAP, int(inputs.input_ids.shape[1])


def flan_batch(model, tokenizer, sources, input_limit, generation_limit):
    import torch
    # Match the original model-ready source, greedy decoding and token ceilings.
    batch = tokenizer(sources, padding=True, pad_to_multiple_of=8, truncation=False, return_tensors="pt")
    lengths = batch["attention_mask"].sum(dim=1).tolist()
    if max(lengths) > input_limit:
        raise ValueError(f"Input exceeds frozen FLAN limit {input_limit}; refusing to truncate")
    batch = {key:value.to(model.device) for key,value in batch.items() if key in ("input_ids", "attention_mask")}
    with torch.inference_mode():
        outputs = model.generate(**batch, do_sample=False, num_beams=1, max_new_tokens=generation_limit)
    result = []
    for prediction, seq, input_n in zip(tokenizer.batch_decode(outputs, skip_special_tokens=True), outputs.tolist(), lengths):
        generated = seq[1:]
        eos = tokenizer.eos_token_id
        ended = eos is not None and eos in generated
        n = generated.index(eos) + 1 if ended else len(generated)
        result.append((prediction, n, not ended and n >= generation_limit, int(input_n)))
    return result


def make_record(row, prediction, scorer, score_pair):
    text, generated, cap_hit, inputs = prediction
    metrics = score_pair(row["target_text"], text, scorer)
    metrics["generation_cap_hit"] = float(cap_hit)
    return {"incident_id": row["incident_id"], "prediction": text, "generated_tokens": generated, "input_tokens": inputs, "metrics": metrics}


def blinded_review(rows, meta, predictions, output_dir):
    rng = random.Random(REVIEW_SEED)
    output_dir = Path(output_dir)
    by_arm = {name: {r["incident_id"]: r["prediction"] for r in preds} for name, preds in predictions.items()}
    if set(by_arm) != set(ARMS) or any(set(v) != {r["incident_id"] for r in rows} for v in by_arm.values()):
        raise ValueError("Review prediction IDs do not match the selected test cases")
    fields = ["incident_id", "scenario_id", "configuration", "source_timeline", "reference_report", "reference_root_status", "reference_outcome", "candidate_A", "candidate_B", "candidate_C"]
    fields += [f"{letter}_{dimension}" for letter in "ABC" for dimension in DIMENSIONS] + ["review_notes"]
    key = []
    path = output_dir / "blind_review.csv"
    with path.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for row in rows:
            ident = row["incident_id"]
            selected = list(ARMS)
            rng.shuffle(selected)
            mapping = dict(zip("ABC", selected))
            a = meta[ident]
            w.writerow({"incident_id": ident, "scenario_id": a["scenario_id"], "configuration": a["configuration"],
                        "source_timeline": row["input_text"], "reference_report": row["target_text"],
                        "reference_root_status": a["root_cause_status"], "reference_outcome": a["outcome_status"],
                        **{f"candidate_{letter}": by_arm[arm][ident] for letter, arm in mapping.items()}})
            key.append({"incident_id": ident, **mapping})
    write_json(output_dir / "review_key.json", key)
    return path


def run_final_test(data_root, run_dir, qwen_model, qwen_tokenizer):
    """One locked test run; refuses to overwrite results. Outputs persist in Drive."""
    import torch
    import transformers
    from transformers import AutoTokenizer, AutoModelForSeq2SeqLM
    data_root, run_dir = Path(data_root), Path(run_dir)
    out = run_dir / "final_test_30"
    if out.exists():
        raise FileExistsError(f"Final test folder already exists; preserve it and inspect its manifest: {out}")
    if not torch.cuda.is_available():
        raise RuntimeError("A CUDA GPU must be connected")
    if QWEN_ID not in str(getattr(qwen_model.config, "_name_or_path", "")):
        raise ValueError("Expected the already-loaded Qwen3-4B-Instruct-2507 model from the pilot")
    if qwen_model.device.type != "cuda":
        raise ValueError("Qwen must be on CUDA")
    training = read_json(run_dir / "run_manifest.json")
    config = training["config"]
    if config["model_name"] != "google/flan-t5-small" or config["input_limit"] != 1024 or config["generation_limit"] != 192 or config["num_beams"] != 1:
        raise ValueError("Unexpected FLAN training/decoding configuration")
    if not (run_dir / "best_model" / "config.json").exists():
        raise FileNotFoundError("Saved validation-selected FLAN checkpoint not found")
    rows, meta = select_cases(data_root, training)
    scorer, score_pair, aggregate, by_family, family_macro = metric_functions(data_root)
    flan_tokenizer = AutoTokenizer.from_pretrained(run_dir / "best_model")
    lens = [len(flan_tokenizer(r["input_text"], truncation=False, verbose=False)["input_ids"]) for r in rows]
    if max(lens) > config["input_limit"]:
        raise ValueError("Held-out input exceeds frozen FLAN limit; no generation performed")
    out.mkdir()
    manifest = {
        "status": "running", "scope": "stratified synthetic held-out test subset, not the full 300-row test split",
        "seed": SEED, "review_seed": REVIEW_SEED, "cases_per_family_configuration": PER_GROUP,
        "selected": [{"incident_id": r["incident_id"], "scenario_id": meta[r["incident_id"]]["scenario_id"], "configuration": meta[r["incident_id"]]["configuration"]} for r in rows],
        "test_sha256": sha(data_root / "model_ready" / "test.csv"), "test_audit_sha256": sha(data_root / "candidate_data" / "test_audit.jsonl"),
        "training_manifest_sha256": sha(run_dir / "run_manifest.json"), "best_epoch": training["best_epoch"],
        "checkpoint_config_sha256": sha(run_dir / "best_model" / "config.json"),
        "checkpoint_weights_sha256": {p.name: sha(p) for p in sorted((run_dir / "best_model").glob("*.safetensors"))},
        "flan_base_revision": training.get("base_model_revision"),
        "flan": {"precision": "fp32", "input_limit": 1024, "max_new_tokens": 192, "do_sample": False, "num_beams": 1, "batch_size": 4, "max_observed_input_tokens": max(lens)},
        "qwen": {"model_id": QWEN_ID, "revision": getattr(qwen_model.config, "_commit_hash", None), "dtype": str(next(qwen_model.parameters()).dtype), "max_new_tokens": QWEN_CAP, "do_sample": False, "prompt_suffix": QWEN_SUFFIX},
        "gpu": torch.cuda.get_device_name(0), "versions": {"torch": str(torch.__version__), "transformers": str(transformers.__version__)},
        "all_models_receive_source_only": True, "review": "row-wise randomized A/B/C; score before revealing key",
    }
    write_json(out / "test_manifest.json", manifest)
    print(f"Locked {len(rows)} held-out incidents (5 families x 3 configs x 2); no input truncation.", flush=True)
    all_predictions = {}
    start = time.monotonic()
    try:
        # Exact prompt and FP16/greedy settings from the concise Qwen pilot.
        qwen_model.eval()
        arm = "concise_qwen"
        preds = []
        with (out / f"{arm}_predictions.jsonl").open("w", encoding="utf-8") as f:
            for row in rows:
                entry = make_record(row, qwen_generate(qwen_model, qwen_tokenizer, row["input_text"]), scorer, score_pair)
                preds.append(entry)
                f.write(json.dumps(entry, ensure_ascii=False) + "\n"); f.flush()
                print(f"Qwen: {len(preds)}/{len(rows)}", flush=True)
        all_predictions[arm] = preds
        # Keep Qwen available in the notebook; FLAN-small fits alongside it.
        torch.cuda.empty_cache()
        for arm in ("zero_shot_flan", "fine_tuned_flan"):
            if arm == "zero_shot_flan":
                revision = training.get("base_model_revision")
                kwargs = {"revision": revision} if revision else {}
                flan = AutoModelForSeq2SeqLM.from_pretrained(config["model_name"], **kwargs)
            else:
                flan = AutoModelForSeq2SeqLM.from_pretrained(run_dir / "best_model")
            flan = flan.float().to("cuda").eval()
            preds = []
            with (out / f"{arm}_predictions.jsonl").open("w", encoding="utf-8") as f:
                for i in range(0, len(rows), 4):
                    batch = rows[i:i+4]
                    generated = flan_batch(flan, flan_tokenizer, [r["input_text"] for r in batch], 1024, 192)
                    for row, prediction in zip(batch, generated):
                        entry = make_record(row, prediction, scorer, score_pair)
                        preds.append(entry); f.write(json.dumps(entry, ensure_ascii=False) + "\n")
                    f.flush()
                    print(f"{arm}: {len(preds)}/{len(rows)}", flush=True)
            del flan
            torch.cuda.empty_cache()
            all_predictions[arm] = preds
        summary = {}
        for arm in ARMS:
            preds = all_predictions[arm]
            if len(preds) != len(rows):
                raise RuntimeError("Incomplete predictions")
            grouped = by_family(preds, meta)
            summary[arm] = {"overall": aggregate(preds), "by_family": grouped, "family_macro": family_macro(grouped)}
        write_json(out / "test_comparison.json", {"rows": len(rows), "arms": summary})
        review_path = blinded_review(rows, meta, all_predictions, out)
        manifest.update(status="completed", elapsed_seconds=round(time.monotonic()-start, 1))
        write_json(out / "test_manifest.json", manifest)
        print(f"Completed in {manifest['elapsed_seconds']} seconds. Upload blind_review.csv first; keep review_key.json and test_comparison.json separate until scores are locked.\n{review_path}")
        return review_path
    except BaseException as exc:
        manifest.update(status="interrupted", error=f"{type(exc).__name__}: {exc}")
        write_json(out / "test_manifest.json", manifest)
        raise
