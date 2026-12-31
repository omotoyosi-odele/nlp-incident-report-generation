# Experiment reproduction

## Synthetic data and source formats

Start from the repository root. Install `requirements.txt`, run `python -m incident_generation.build_dataset --per-family 60 --seed 42`, then `python -m incident_generation.preprocess`. The parser supports explicit ISO UTC timestamps and the synthetic syslog, bracketed, logfmt and JSON-line formats; chat and command histories have strict recorded formats. See [preprocessing notes](PREPROCESSING_NOTES.md). The audit sidecars are for evaluation only. The regenerated tables and reports were checked byte-for-byte against the training package.

The [catalogue](../catalogue/incident_scenario_catalogue.yaml), [generator notes](GENERATOR_NOTES.md), [dataset notes](DATASET_NOTES.md) and [semantic review](DATASET_REVIEW.md) preserve the incremental development history. Earlier test counts and references to bundled datasets in those notes describe earlier packages; regenerate locally in this repository.

## FLAN-T5-small

The original experiment used input and target ceilings 1,024/192 (no silent truncation), generation cap 192, dynamic padding, microbatch 4, accumulation 2, 5 epochs, AdamW learning rate 3e-4 and weight decay 0.01, 5% warmup, linear decay, gradient clipping 1.0 and seed 42. Greedy decoding was used for both FLAN arms. The best epoch was chosen by validation ROUGE-L (epoch 1). Training performs token and long-batch forward/backward preflights. It records actual precision and versions; `--precision fp32` is available when native bf16 is unavailable. The original Colab log reported bf16 on its CUDA runtime; T4 does not provide native bf16 tensor-core support. Final inference used FP32 for FLAN and FP16 for Qwen.

Run the training and validation commands from the root README. The saved learning history and validation comparison are in `evaluation/validation/`. No checkpoint binary is in Git; preserve the user's original Colab run directory for exact inference reproduction. A fresh training run may differ.

## Frozen held-out test

The actual final experiment selected 30 held-out cases (two per family/configuration, seed 42). Its executable is [final_incident_evaluation.py](../experiments/final_incident_evaluation.py), not the earlier two-arm full-test option in the training package. To rerun with the original checkpoint and its saved run_manifest.json, use a fresh output location containing those files, plus the regenerated data. For example in a GPU notebook, with the repository as working directory:

```python
from pathlib import Path
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM
from experiments.final_incident_evaluation import QWEN_ID, run_final_test

revision = "cdbee75f17c01a7cc42f958dc650907174af0554"
tokenizer = AutoTokenizer.from_pretrained(QWEN_ID, revision=revision)
model = AutoModelForCausalLM.from_pretrained(
    QWEN_ID, revision=revision, dtype=torch.float16, device_map={"": 0}
).eval()
run_final_test(Path("."), Path("runs/flan_t5_small_seed42"), model, tokenizer)
```

This requires the original run manifest and validation-selected `best_model/`. The script verifies input data and refuses to overwrite a previous final-test directory. The exact Qwen revision, FLAN revision and original checkpoint hashes are in [test_manifest.json](../evaluation/test/test_manifest.json). No additional model/prompt tuning should be performed using these revealed test examples.

## Evidence-linked pilot

The original [grounded_incident.py](../experiments/grounded_incident.py) numbers evidence records and asks Qwen to extract JSON with cited record IDs. Invalid schemas and IDs block rendering. Its ten self-tests require no model. The captured validation pilot is in `evaluation/validation/qwen3_4b_grounded_pilot.csv`. Structured extraction was not selected: valid record IDs do not guarantee that the claims follow from the evidence.

## Review

The [rubric](REVIEW_RUBRIC.md) was applied to A/B/C in the final test, with randomized labels per incident (seed 43). The 30-case review and original grades are frozen, with model mapping revealed after scoring. `python -m experiments.verify_results` checks identity alignment, source artifact hashes, selection replay (when generated dataset is available), and aggregate rubric scores without downloading any models.
