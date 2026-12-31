# IT Incident Report Generation

A source-grounded NLP experiment that turns recorded IT incident logs, engineer conversations and command outputs into structured incident-report drafts. The goal is to identify what the evidence supports, distinguish unresolved hypotheses from confirmed causes, and separate attempted fixes from verified recovery.

**Selected model:** Qwen3-4B-Instruct-2507 with a concise, evidence-aware prompt (no project-specific fine-tuning). Fine-tuned FLAN-T5-small remains a supervised baseline. All generated reports require human review.

## Why I rebuilt it

An audit of the original 300-row implementation found that:

- **300/300** model inputs contained `Commands: None`: Stage 1 stored extracted commands under `commands`, but Stage 2 read `commands_executed`. The flattening step also omitted the chronological log timeline.
- **43/45** test inputs appeared verbatim in training; there were only **71 distinct inputs** across all 300 rows.

The original ROUGE scores therefore could not establish generalization to unseen incidents. I replaced the lossy serialization with chronological source-only evidence, redesigned the synthetic dataset and split it by scenario family before training.

Reproduce the legacy counts with `python -m experiments.audit_legacy`. The original [Stage 1 extractor](legacy/src/stage1_extraction.py), [model-input serializer](legacy/src/model_ready_splits.py) and datasets remain archived.

## Results

The final comparison uses 30 synthetic held-out examples from five unseen scenario families: two sampled instances of each of the 15 family/configuration combinations. These are not 30 independent mechanisms. All three systems received the same source evidence.

![Held-out model comparison. Mean factual-quality scores: zero-shot FLAN 0.83, fine-tuned FLAN 1.07, Qwen 6.97 out of 10. Complete reports: 0, 27 and 30 of 30. ROUGE-L: 0.0602, 0.2139 and 0.2557.](assets/model_comparison.png)

**Fine-tuning improved format and lexical overlap, but not reliable factual grounding.** Qwen outscored tuned FLAN on 29 matched cases and tied on one. Qwen earned full rubric credit on 4/30 cases (neither FLAN model earned full credit), and 12/30 Qwen reports received zero on at least one core factual or uncertainty dimension. The rubric is an AI-assisted, blinded ordinal review, **not percentage accuracy or independent expert validation**. ROUGE measures lexical overlap, not whether an incident report is correct.

[Full evaluation and failure analysis](EVALUATION.md) · [Saved predictions, grades and manifests](evaluation/README.md)

### Performance under weakened evidence

<img src="assets/qwen_configurations.png" alt="Qwen mean factual-quality score: Base 7.70, V1 8.00, V2 5.20 out of 10. Ten examples per configuration." width="680">

Qwen struggled most on V2, which often weakens cause evidence or recovery verification. The gap highlights uncertainty calibration: the model sometimes supplies a confident explanation or claims resolution when the timeline does not support it. This is a descriptive finding on the five held-out families.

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

## Example incident drafts

The following are excerpts of frozen held-out evidence, paired with the **original, unedited Qwen drafts** (formatting only). Full timelines and all three candidates are in the [review CSV](evaluation/test/blind_review_graded.csv).

### Success — provider latency (10/10) · INC_01122

<table>
<tr><th>Recorded evidence (excerpt)</th><th>Generated report</th></tr>
<tr><td><code>+0m LOG probe-02 netprobe WARN: rtt north-1-&gt;south-3 149ms (7d median 26ms) loss 0%</code><br><code>+12m CMD Dana: edgestat uplinks --region north-1 --window 1h</code><br><code>OUTPUT: util_max=14% drops=0 errors=0</code><br><code>+18m CMD Oluchi: mtr -rwc 50 192.0.2.40</code><br><code>5. 203.0.113.77 0.0% 143ms</code><br><code>8. 192.0.2.40 0.0% 149ms</code><br><code>+23m CHAT Dana: we&#x27;ve no older trace to put next to it, so that&#x27;s a guess</code><br><code>+40m CMD Dana: routectl prefer tun-b2 --dst south-3</code><br><code>+50m CHAT Dana: moved over to tun-b2, same numbers</code><br><code>+85m LOG probe-02 netprobe WARN: rtt north-1-&gt;south-3 149ms (7d median 26ms) loss 0%</code><br><code>+88m CHAT Oluchi: case PRV-88213 still sitting with the provider, no reply. latency hasn&#x27;t budged</code></td><td><strong>Root cause:</strong> Latency spike between north-1 and south-3 is likely due to provider-side routing changes, evidenced by high RTT at 192.0.2.40 and a slow hop at 203.0.113.77. No prior traces exist to confirm this shift, so the origin remains unverified.<br><br><strong>Resolution:</strong> Routing was switched to tun-b2, which maintained the same 149ms latency, indicating the path change did not resolve the issue. The provider has not responded to a formal request, and latency remains unchanged.<br><br><strong>Preventive action:</strong> Establish a baseline trace collection policy for all inter-region paths to enable faster detection of anomalies. Implement automated routing fallbacks with monitoring to detect sustained latency deviations.</td></tr>
</table>

The draft keeps provider-side routing unconfirmed, records the ineffective tunnel switch and leaves the incident open.

### Failure — connection pool exhaustion (2/10) · INC_00666

<table>
<tr><th>Recorded evidence (excerpt)</th><th>Generated report</th></tr>
<tr><td><code>+65m LOG vm-245 order-api ERROR: export failed: malformed row, aborting handler</code><br><code>+95m LOG vm-245 order-api ERROR: could not acquire connection within 10s (pool size=60, in use=60, waiting=41)</code><br><code>+101m CHAT Callum: db is up, 95 of 300 in use, cpu 12%</code><br><code>+107m CMD Priyanka: systemctl restart order-api</code><br><code>+109m CHAT Priyanka: restarted order-api, all good now</code></td><td><strong>Root cause:</strong> A database connection pool exhaustion occurred due to a malformed export row causing the order-api to fail and remain in a state of unhandled error, leading to sustained connection requests and eventual pool saturation.<br><br><strong>Resolution:</strong> The order-api service was restarted, which restored normal operation and resolved the connection issue, as confirmed by Priyanka’s post-restart verification.<br><br><strong>Preventive action:</strong> Implement connection pool monitoring with alerts for near-capacity thresholds and validate export handlers to reject malformed rows before attempting database writes.</td></tr>
</table>

The draft incorrectly treats a malformed export row as the confirmed cause and an immediate recovery report as verified sustained resolution.

## Quick start

Python 3.10+; use a clean environment. The 81 unit tests and 10 evidence-validation self-tests run in [CPU-only GitHub Actions](.github/workflows/ci.yml), along with dataset regeneration and result verification. No GPU or model download is needed for these checks.

```bash
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
python -m experiments.grounded_incident --self-test
python -m incident_generation.build_dataset --per-family 60 --seed 42
python -m incident_generation.preprocess
python -m experiments.verify_results
```

The first two generation commands create ignored local `candidate_data/` and `model_ready/` directories. The dataset and preprocessing manifests under `evaluation/dataset/` record the original frozen hashes. The verification command checks the saved experiment artifacts and regenerated files (if present). To regenerate the result charts, install Matplotlib and run `python -m experiments.plot_results`.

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
| `experiments/` | Legacy audit, frozen comparison, chart generation and offline verification |
| `evaluation/` | Dataset hashes, validation records and held-out comparison |
| `tests/` | Generator, preprocessing and evaluation boundary tests |
| `docs/` | Technical notes, source formats, rubric and reproduction instructions |
| `assets/` | Charts generated from the saved evaluation scores |
| `examples/` | Captured synthetic validation example |
| `legacy/` | Previous implementation, data and dashboard (archival only) |

## Limitations

The corpus is synthetic and template-derived, with only five test scenario families. Some source/reference consistency issues remain. The comparison is between practical systems with different sizes, pretraining and prompts, not an isolated architecture ablation. Qwen can misattribute recovery, invent quantities or overstate certainty; no automatic report approval is supported. Real incident data, independent expert ratings and prospective validation would be needed before deployment.

## Attribution

The original implementation, preserved in `legacy/`, was developed collaboratively with Shrunga Kundranda Ganapathi. This repository focuses on my subsequent audit, redesign and evaluation.
