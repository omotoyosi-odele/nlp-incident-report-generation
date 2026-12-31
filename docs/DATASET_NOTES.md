# Incident report generation — candidate synthetic dataset

This is the next standalone prototype for the FLAN-T5 repository rework.
It generates a **candidate dataset, not a trained model**. The original YAML
catalogue is retained, and `GENERATOR_NOTES.md` documents its 75 configurations.

## Run locally

From the extracted directory with Python 3.10+ and the existing NLP environment:

```bash
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
python -m incident_generation.build_dataset --seed 42 --per-family 60
```

Expected: 61 tests pass; 900 train, 300 validation, 300 test rows.
The seed-42 candidate is included so you can inspect or regenerate it.
The original demonstration generator remains available; its outputs are not
part of this candidate.

## Why split by family?

Each family contains a base case and two counterfactual evidence variants.
A random row split would leak near-identical mechanisms and report templates
across training and evaluation. We choose whole-family groups first, using
the catalogue's category and outcome/cause metadata for approximate
stratification. Three families per category go to train; one each to validation
and test. Each family contributes 30 base, 15 V1 and 15 V2 records.

| Partition | Scenario families | Core configurations | Rows |
|---|---:|---:|---:|
| Train | 15 | 45 | 900 |
| Validation | 5 | 15 | 300 |
| Test | 5 | 15 | 300 |
| Total | 25 | 75 | 1500 |

The split is reproducible and not chosen on model performance. Keep the same
manifest for subsequent model comparisons. Since there are only five held-out
test families, record-level scores should not be interpreted as 300 independent
real-world mechanisms. Do not tune on the test data.

## Generated files

In `candidate_data/`:

- `train.csv`, `val.csv`, `test.csv`: raw source columns, incident ID/type,
  and three reference target columns. Training preprocessing must explicitly
  select only the input fields; never concatenate every CSV column. In a
  two-stage design, the second stage should receive only evidence extracted
  from these sources (not audit labels, references, or target sections).
- `*_audit.jsonl`: internal records, evidence IDs, target-claim links,
  hypothesis truth, configuration and labels. Only for QC/evaluation.
- `split_manifest.json`: reproducible split memberships and catalogue checksum.
- `quality_report.json`: coverage, distributions, distinctness, controls and
  source-word lengths. Word counts are not model token counts.
- `review_samples.csv`: examples from every **train and validation**
  configuration, plus examples of applicable added/dropped intervention controls.
  Review whether the sources actually support the targets, whether the
  chronological order is plausible, and whether uncertainty and intervention
  efficacy are faithfully reflected. Exclude test targets from prompt/model
  design decisions.

## Controls and limits

The generator samples shared service IDs, magnitudes and coherent identities.
It varies round-trip-safe log formats (syslog, JSON lines, logfmt, bracketed),
chat prefixes, speaker names and benign unrelated noise. It adds early neutral
caveats independent of the cause label. It explicitly permits removal of the
failed first action in six base families and insertion of a failed action
with an observation in four uncertain base families. Every transformed
record passes structural link and action-chronology validation.

The candidate rejects repeat canonical source contents, including relative
record times but excluding decorative dates/speaker names/log format/noise
and the optional early caveat. This is exact matching, not semantic
deduplication or training data independence beyond the group split.

For the 1500 accepted records with seed 42, these are the **matched before/after
proxies** from the audit (caveat presence is based on internal dialogue-act
annotations, which are not a perfect measure of doubt in natural language):

| Cause label | Any caveat before → after | Single intervention before → after |
|---|---:|---:|
| Confirmed | 21.82% → 59.52% | 34.55% → 41.09% |
| Partially confirmed | 65.38% → 82.05% | 26.92% → 29.23% |
| Unconfirmed | 78.95% → 90.18% | 89.47% → 74.74% |

The association is reduced, not removed. A simple classifier may still
exploit shortcuts. Many named templates, target sentence structures and
platforms repeat; syntactic diversity is limited. The generator implements
only explicit controls and selected identity/magnitude sampling, not all
catalogue proposals (e.g. arbitrary evidence dropout, all structural
parameters, full linguistic paraphrasing or additional independent faults).
Do not use real-world operational commands from this synthetic dataset.

**Quality gate:** automatic validation verifies references and chronology,
not that every natural-language claim is entailed or every scenario is
realistic. Conduct semantic review of train/validation samples before
training. The next engineering stage is preprocessing and token-length
inspection, explicit evidence extraction, a baseline, then training/evaluation.
No model has been fine-tuned or benchmarked yet.
