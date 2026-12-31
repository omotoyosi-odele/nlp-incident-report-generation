# Incident report generation — final evaluation

## Decision

Use concise Qwen3-4B-Instruct-2507 without project-specific fine-tuning as the primary **drafting** model. Preserve fine-tuned FLAN-T5-small as a supervised baseline and the structured-evidence pilot as an experimental negative result. Do not autonomously approve reports: the selected model can still make serious causal and outcome errors. No model or prompt tuning followed the held-out evaluation.

## Dataset and protocol

- Synthetic generator: 25 scenario families, each with base/V1/V2 configurations; 1,500 examples. Corrected corpus split by scenario family: 900 train (15 families), 300 validation (5), 300 test (5). The final test is **30** examples sampled before generation with seed 42: two per family/configuration (five families × three configurations × two). This is balanced over configurations, not proportional to their frequency in the complete test set. No reference labels, target reports or grouping metadata passed to generation.
- Evaluated the original zero-shot FLAN-T5-small and validation-selected checkpoint (epoch 1), both with the original model-ready prompt, greedy decoding, input limit 1,024, output cap 192, FP32 inference. Qwen used the same evidence plus the validation-selected concise output instructions, greedy decoding, FP16, 768-new-token cap. This is a practical system comparison, **not** an isolated comparison of model size or architecture.
- The run completed on Tesla T4 in 265s total (all 90 generations plus loading/scoring). The script verified original dataset hashes and input disjointness; maximum selected FLAN input length 714 tokens, within the 1,024 ceiling. No truncation.
- Automated ROUGE uses the original training package's stemmed report and per-section ROUGE F1 metrics; these measure lexical overlap, not factuality.
- AI-assisted qualitative review: randomized candidate A/B/C assignments independently by row (review seed 43). Five predeclared dimensions, each rated 0/1/2 from the source timeline and reference. Ratings and notes were saved before revealing the key, then joined by incident ID. Reviewer could infer identities from writing styles; this is not independent expert adjudication. A zero indicates a major failure or missing dimension per rubric; means are ordinal descriptive scores, not percent factual accuracy. Thirty cases span only five synthetic mechanisms/families; no population-level or real-world generalization claim.

## Automated results (same 30 cases for every arm)

| Metric | Zero-shot FLAN-T5-small | Fine-tuned FLAN-T5-small | Concise Qwen3-4B |
|---|---:|---:|---:|
| ROUGE-1 F1 | 0.0750 | 0.3309 | 0.4062 |
| ROUGE-2 F1 | 0.0175 | 0.0710 | 0.0946 |
| ROUGE-L F1 | 0.0602 | 0.2139 | 0.2557 |
| Root cause ROUGE-L | 0.0000 | 0.1581 | 0.1879 |
| Resolution ROUGE-L | 0.0000 | 0.1849 | 0.2923 |
| Preventive action ROUGE-L | 0.0000 | 0.1242 | 0.1480 |
| Complete three-section outputs | 0/30 (0.0%) | 27/30 (90.0%) | 30/30 (100.0%) |
| Nonempty outputs | 26/30 (86.7%) | 30/30 (100.0%) | 30/30 (100.0%) |
| Generation cap reached | 8/30 (26.7%) | 0/30 (0.0%) | 0/30 (0.0%) |

## Assisted factual-quality results

| Dimension (0–2 unless noted) | Zero-shot FLAN-T5-small | Fine-tuned FLAN-T5-small | Concise Qwen3-4B |
|---|---:|---:|---:|
| Root cause supported | 0.00 | 0.27 | 1.20 |
| Uncertainty calibrated | 0.00 | 0.10 | 1.13 |
| Resolution supported | 0.27 | 0.07 | 1.27 |
| Outcome calibrated | 0.57 | 0.47 | 1.53 |
| Preventive action relevant | 0.00 | 0.17 | 1.83 |
| Mean total (0–10) | 0.83 | 1.07 | 6.97 |
| Full credit in all five dimensions | 0/30 | 0/30 | 4/30 |
| At least one zero on cause/uncertainty/resolution/outcome | 30/30 | 30/30 | 12/30 |

Qwen scored higher than fine-tuned FLAN on 29/30 matched cases, tied on 1, and scored lower on 0. The zero-shot FLAN often emitted short fragments; some accurately quoted the last observed outcome. Fine-tuning substantially improved format and lexical overlap but did not reliably ground actions or outcomes in evidence. The larger, instruction-tuned Qwen system substantially improved the five-dimension review score; only 4/30 Qwen outputs earned full credit on every criterion, and 12/30 had a score of zero on at least one of the four core factual/uncertainty dimensions.

### Family and configuration results (mean total, 0–10)

| Scenario family | Zero-shot FLAN-T5-small | Fine-tuned FLAN-T5-small | Concise Qwen3-4B |
|---|---:|---:|---:|
| AUTH-01 | 1.00 | 0.33 | 6.17 |
| CPU-03 | 2.00 | 1.33 | 6.83 |
| DB-01 | 0.00 | 0.50 | 6.50 |
| DISK-01 | 0.33 | 2.00 | 7.33 |
| NET-05 | 0.83 | 1.17 | 8.00 |

| Variant | Zero-shot FLAN-T5-small | Fine-tuned FLAN-T5-small | Concise Qwen3-4B |
|---|---:|---:|---:|
| base | 0.80 | 1.30 | 7.70 |
| V1 | 1.00 | 0.50 | 8.00 |
| V2 | 0.70 | 1.40 | 5.20 |

The V2 configurations had lower Qwen rubric scores than either base or V1; the ability to distinguish weakened evidence, missing verification and partial recovery remains an important limitation. This is descriptive rather than a statistical significance claim.

## Representative findings

| Incident | Evidence and reviewed behaviour |
|---|---|
| INC_01390 | Qwen correctly identified an undersized 20-connection application pool rather than database outage, differentiated transient restart recovery from a verified 20-to-40 expansion. Its preventive recommendation did not account for the shared database connection budget. |
| INC_01076 | Qwen identified the single-source brute-force pattern (not verified attacker intent), successful block, baseline recovery and negative successful-login review; full rubric credit. The fine-tuned FLAN output mischaracterized the intervention as clearing a roof. |
| INC_00214 | Qwen correctly detected throttling but mislabeled 24/11,800 periods (~0.20%) as 2% and invented cessation of readiness probe timeouts, despite the explicit residual deadline breaches. |
| INC_00666 | Qwen overclaimed that the malformed export caused exhaustion, and treated an immediate post-restart report as verified sustained recovery when the underlying cause and longer-term outcome were unconfirmed. |
| INC_00002 | Qwen incorrectly credited the unsuccessful top-IP block with the drop in login failures; challenge activation, not blocking, was supported by the evidence. |

## Validation-stage architecture experiments

- Fine-tuned FLAN-T5-small: scenario-disjoint 300-row validation ROUGE-L improved from 0.05284 zero-shot to 0.22082 fine-tuned; section completeness from 0% to 84.67%. Validation loss worsened after epoch 1. A 15-case training diagnostic reached ROUGE-L 0.47302 yet still had major factual errors. This indicated a significant generalization gap, plus factual grounding problems even on seen training data.
- Initial Qwen validation pilot (15 cases): all 15 outputs hit the 384-token cap; no complete three-section reports. Concise prompt + higher cap revision yielded 15/15 complete reports and 0 cap hits; median length fell from 192 to 105 whitespace-delimited words. These simultaneous changes do not isolate their individual effects.
- Structured extraction + deterministic rendering (same 15 validation cases): 15/15 parseable JSON, 10/15 passed schema and reference-ID validation, 5/15 refused rendering due to uncited intervention-effect classifications. All 15 raw extractions labeled root causes partially confirmed, matching 3/15 reference root-status labels and 7/15 outcome labels. Median generation 565 vs 149 tokens for concise Qwen. Citations improved traceability and invalid outputs were rejected, but evidence IDs did not establish entailment; no reason to select this as default.
- One validation example (INC_00450) was flagged for inconsistent timing of job completion versus recovery in the synthetic source. Reference reports and source transcripts are not infallible. Retained original data and results for provenance; do not silently fix and rescore the frozen run.

## Reproducibility and limits

Final run manifest, comparison JSON, blinded review and review key are saved with the experiment results. The companion [incident_final_test_scores.json](evaluation/test/incident_final_test_scores.json) includes the revealed per-case ratings, descriptive summaries, manifest, and original locked-grade SHA-256. The final test run used Transformers 4.57.6, PyTorch 2.14.1+cu130, Qwen revision `cdbee75f17c01a7cc42f958dc650907174af0554`, original FLAN base revision `0fc9ddf78a1e988dac52e2dac162b0ede4fd74ab`, and a validation-selected checkpoint whose weight SHA-256 is recorded in the manifest. The test is a subset of a synthetic generator only; it is not a deployment readiness assessment. Future work requires independent realistic incident data, more scenario families, independently adjudicated factual labels and human approval.
