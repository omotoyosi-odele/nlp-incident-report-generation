# IT Incident Report Generation

A source-grounded NLP experiment that turns recorded IT incident logs, engineer conversations and command outputs into structured incident-report drafts. The goal is to identify what the evidence supports, distinguish unresolved hypotheses from confirmed causes, and separate attempted fixes from verified recovery.

**Selected model:** Qwen3-4B-Instruct-2507 with a concise, evidence-aware prompt (no project-specific fine-tuning). Fine-tuned FLAN-T5-small remains a supervised baseline. All generated reports require human review.

## Results

The final comparison uses 30 synthetic held-out incidents, balanced over five unseen scenario families and three evidence configurations. All three systems received the same source evidence.

| Metric | Zero-shot FLAN-T5-small | Fine-tuned FLAN-T5-small | Concise Qwen3-4B |
|---|---:|---:|---:|
| ROUGE-L F1 | 0.0602 | 0.2139 | **0.2557** |
| Complete three-section reports | 0/30 | 27/30 | **30/30** |
| Mean factual-quality rubric (0–10) | 0.83 | 1.07 | **6.97** |
| Full rubric credit | 0/30 | 0/30 | **4/30** |

Qwen outscored tuned FLAN on 29 matched cases and tied on one. However, 12/30 Qwen reports received zero on at least one core factual or uncertainty dimension. The rubric is an AI-assisted, blinded ordinal review, **not percentage accuracy or independent expert validation**. ROUGE measures lexical overlap, not whether an incident report is correct.

[Full evaluation and failure analysis](EVALUATION.md) · [Saved predictions, grades and manifests](evaluation/README.md)

## Pipeline

```mermaid
flowchart LR
    A[Logs, chat, command outputs] --> B[Deterministic evidence parser]
    B --> C[Chronological source-only timeline]
    C --> D[Qwen concise draft]
    C --> E[FLAN-T5 baselines]
    C --> F[Experimental evidence-linked extraction]
    D --> G[Human review]
    E --> H[Offline evaluation]
    F --> H
    D --> H
    I[Synthetic references and audit metadata] --> H
```

- **Data:** 25 scenario families across CPU, disk, database, network and authentication incidents; base and counterfactual variants change the evidence, intervention or verification state. Seeded generation produces 1,500 examples (900 train, 300 validation, 300 test), with disjoint scenario families (15/5/5).
- **Stage 1:** deterministic parsing, chronological ordering and serialization of all source records; reference reports and audit labels are excluded from model inputs.
- **Stage 2:** compare the original and fine-tuned FLAN-T5-small with instruction-tuned Qwen. FLAN uses fail-fast 1,024/192 input/target limits instead of truncating the evidence. Qwen uses greedy decoding with a 768-new-token cap.
- **Evaluation:** select checkpoints and prompts on validation, freeze the comparison, then evaluate the balanced test subset. The structured-extraction pilot validated evidence identifiers but did not validate factual entailment and was not selected.

## Quick start

Python 3.10+; use a clean environment. Dataset generation and most tests do not require a GPU or a model download.

```bash
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
python -m experiments.grounded_incident --self-test
python -m incident_generation.build_dataset --per-family 60 --seed 42
python -m incident_generation.preprocess
python -m experiments.verify_results
```

The first two generation commands create ignored local `candidate_data/` and `model_ready/` directories. The dataset and preprocessing manifests under `evaluation/dataset/` record the original frozen hashes. The verification command checks the saved experiment artifacts and regenerated files (if present).

### Generate a draft

A CUDA GPU with enough memory for Qwen's FP16 weights and generation is required. The final comparison ran on a Tesla T4. Install the model dependencies in a separate environment if necessary.

```bash
python -m pip install -r requirements-inference.txt
python -m incident_generation.qwen_draft --input examples/sample_timeline.txt
```

The example is a source-only synthetic validation timeline. The CLI also accepts `--raw-json` with exactly three string fields: `logs`, `chat_transcript`, `commands_executed` in the documented source formats. It uses the same Stage 1 serializer and frozen Qwen prompt used in the comparison; it does not execute recorded commands or substitute reference answers. See the [saved example](examples/README.md) without downloading any models.

### Reproduce the FLAN experiment

```bash
python -m pip install -r requirements-training.txt
python -m incident_generation.training --device cuda --run-dir runs/flan_t5_small_seed42
python -m incident_generation.evaluate --split val --run-dir runs/flan_t5_small_seed42
```

This is optional; the original results are preserved in the repository. Use a new run directory. The original checkpoint lives outside GitHub; re-running training is not guaranteed to produce identical floating-point weights. See [experiment settings and final protocol](docs/EXPERIMENTS.md).

## Repository layout

| Path | Purpose |
|---|---|
| `catalogue/` | 25 evidence-driven scenario specifications |
| `incident_generation/` | Generator, parser, token profiling, training, metrics and draft inference |
| `experiments/` | Frozen three-system comparison, evidence-linked pilot and offline verification |
| `evaluation/` | Dataset hashes, validation records and held-out comparison |
| `tests/` | Generator, preprocessing and evaluation boundary tests |
| `docs/` | Technical notes, source formats, rubric and reproduction instructions |
| `examples/` | Captured synthetic validation example |
| `legacy/` | Original academic implementation, data and dashboard (archival only) |

## Limitations

The corpus is synthetic and template-derived, with only five test scenario families. Some source/reference consistency issues remain. The comparison is between practical systems with different sizes, pretraining and prompts, not an isolated architecture ablation. Qwen can misattribute recovery, invent quantities or overstate certainty; no automatic report approval is supported. Real incident data, independent expert ratings and prospective validation would be needed before deployment.

## Credits

Original collaborative academic project by Omotoyosi Odele and Shrunga Kundranda Ganapathi, Seneca Polytechnic, April 2026. AI-assisted development and documentation used ChatGPT, Gemini and Claude, as disclosed in the original project report. The subsequent experimental rework uses the redesigned synthetic corpus and controlled evaluation above; the original work and its attribution are preserved in [legacy](legacy/README.md).
