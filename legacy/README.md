# Previous implementation — archive

This directory retains the earlier two-stage NLP pipeline for reproducibility of the input audit. It combined deterministic log parsing, spaCy entity extraction, FLAN-T5 fine-tuning and a Streamlit interface with text-file export. The revised system and its evaluation are documented in the [main README](../README.md).

## Components

- `src/incident_generator_dataset.py` — synthetic incident generation
- `src/stage1_extraction.py` — normalization, extraction, fusion and validation
- `src/stage1_build_dataset.py` — processed dataset construction
- `src/model_ready_splits.py` — model-ready data preparation
- `src/stage2_train_t5.py` — supervised sequence-to-sequence fine-tuning
- `src/inference_rouge.py` — test-set generation and ROUGE evaluation
- `model_app.py` — Streamlit interface
- `model_bridge.py` — local inference and device selection

The archived CSVs contain 210 training, 45 validation and 45 test records. The original serializer omitted command history and chronological evidence, and 43 of the 45 test inputs already appeared in the training data. Reproduce these counts from the repository root:

```bash
python -m experiments.audit_legacy
```

The original randomized split and 64/96 input/target token limits are superseded by the redesigned dataset and fail-fast preprocessing. Do not combine the archived data with the new experiment.

## Original interface

![Archived Streamlit interface](assets/dashboard.png)

The dashboard presents prepared test examples, Stage 1 JSON and generated text. It supports downloading the report as text. Its labeled reference-text fallback is not model inference. The interface is preserved for reference and is not part of the revised inference path.

This is an archive of an earlier collaborative implementation; its original attribution remains in the repository history.
