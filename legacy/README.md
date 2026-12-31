# Context-Aware IT Incident Report Generation

A two-stage NLP pipeline that transforms IT incident logs, engineer chat transcripts and command histories into structured incident context and generates draft root-cause, resolution and preventive-action narratives using a fine-tuned FLAN-T5-small model.

## Architecture

<!-- ![Two-stage NLP pipeline](assets/architecture.png) -->

- **Stage 1 — Extraction:** Parse and chronologically sort log events; combine regular expressions and spaCy NER to identify entities; merge service, host and IP information with command history; flag parsing and validation issues.
- **Stage 2 — Generation:** Convert structured context into text and fine-tune `google/flan-t5-small` on input–target pairs.
- **Evaluation:** Select checkpoints using validation ROUGE-L and evaluate generated text separately on a held-out test set.
- **Dashboard:** Select a prepared test incident, inspect raw inputs and precomputed Stage 1 JSON, generate a report using the local model, and export the output as text. A clearly labeled reference-text fallback is available if inference fails.

## Dataset and training

The project report documents 300 synthetic incidents across CPU timeouts, database connection failures, disk exhaustion, network latency and failed logins. The reported split is 210 training, 45 validation and 45 test records.

| Configuration | Value |
|---|---|
| Base model | google/flan-t5-small |
| Epochs | 5 |
| Batch size | 8 |
| Learning rate | 3e-4 |
| Weight decay | 0.01 |
| Maximum input / target length | 64 / 96 tokens |
| Checkpoint selection | Validation ROUGE-L |

## Reported experimental results

| Metric | Validation | Held-out test |
|---|---:|---:|
| ROUGE-1 | 0.4271 | 0.5594 |
| ROUGE-2 | 0.3012 | 0.3356 |
| ROUGE-L | 0.4047 | 0.5125 |
| ROUGE-Lsum | 0.4057 | 0.5273 |

These are results documented in the original project report, not newly reproduced benchmarks. ROUGE measures textual overlap with reference reports, not factual correctness or operational safety.

## Dashboard

![Streamlit dashboard](assets/dashboard.png)

The dashboard displays prepared test examples rather than processing arbitrary live logs. If model inference is unavailable, reference text is explicitly identified as such and must not be interpreted as a model prediction.

## Getting started

Run from the repository root. Use a fresh Python environment (Python 3.11 recommended; exact original environment not recorded).

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python -m spacy download en_core_web_sm
```

With the prepared CSV files in `data/model_ready/` and `data/splits/`:

```bash
python src/stage2_train_t5.py
python src/inference_rouge.py
streamlit run model_app.py
```

Training saves the model and tokenizer to `models/flan_t5_stage2/`. Model checkpoints are excluded from version control. The dashboard also supports a reference-only demonstration without a checkpoint. The supplied scripts have not been re-run as part of the portfolio cleanup.

## Key files

- `src/incident_generator_dataset.py` — synthetic incident generation
- `src/stage1_extraction.py` — normalization, extraction, fusion and validation
- `src/stage1_build_dataset.py` — processed dataset construction
- `src/model_ready_splits.py` — model-ready data preparation
- `src/stage2_train_t5.py` — supervised sequence-to-sequence fine-tuning
- `src/inference_rouge.py` — test-set generation and ROUGE evaluation
- `model_app.py` — Streamlit interface
- `model_bridge.py` — local inference and device selection

## Limitations and future work

- Synthetic data and a small dataset limit evidence of generalization to real-world incidents.
- Pattern-based extraction may miss entities outside the synthetic templates.
- Generated root-cause and remediation narratives require human review; ROUGE alone does not establish factual grounding.
- Future work includes factual-consistency evaluation, expert review, larger and more diverse datasets, and live incident ingestion.

## Credits

Collaborative academic project by Omotoyosi Odele and Shrunga Kundranda Ganapathi, Seneca Polytechnic, April 2026. AI-assisted development and documentation used ChatGPT, Gemini and Claude, as disclosed in the original project report.
