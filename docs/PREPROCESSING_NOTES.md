# Incident report generation — Stage 1 and tokenizer profiling

Stand-alone next step for the FLAN-T5 project. The corrected candidate generator,
1,500 synthetic incidents, source-only preprocessing code, model-ready tables
and tests are included. The original GitHub repository is unchanged.
No model has been trained.

## Run

In the extracted directory, with the existing NLP environment active:

```bash
python -m unittest discover -s tests -v
python -m incident_generation.preprocess
python -m incident_generation.profile_tokens
```

Expected first two results: **72 passing tests**, then 900 train, 300 validation
and 300 test model-ready rows with 1,500 distinct serialized inputs. The
tokenizer profiler uses `google/flan-t5-small` by default, without loading
model weights, padding or truncation. It reads only train and validation.
If transformers or sentencepiece are missing, install them in the NLP
environment, and ensure the tokenizer is available from the Hugging Face
cache or Hub. The actual FLAN-T5 tokenizer was not available in the
development workspace, so run this last command locally and use its real
`model_ready/token_profile.json` output for training configuration.

The updated candidate data and prepared output are bundled. To regenerate
the data from source first, optionally run:

```bash
python -m incident_generation.build_dataset --seed 42 --per-family 60
```

The split manifest is identical to the previous candidate. See
`DATASET_REVIEW.md`, `DATASET_NOTES.md` and `GENERATOR_NOTES.md`.

## Stage 1

```text
Raw logs + engineer chat + command history (including multiline output)
                             |
     Parse known formats; preserve timestamp, source and speaker/host
         Sort by UTC; extract observed host/service/IPv4 entities
                             |
              Structured source-only context JSON
                             |
            Serialize all records as relative-time timeline
                             |
            Stage 2 input text (for FLAN-T5-small)
```

The key public inference entry point is
`incident_generation.preprocess.make_model_input(raw)`. It uses only
`logs`, `chat_transcript` and `commands_executed`. Labels, catalogue
configuration, hypothesis truth values, target fields, audit claims,
incident ID and incident category cannot enter the model input via this
function. The incident ID stays in the model-ready CSV as a join key; it is
not part of input text. Training labels are constructed separately by
`target_text`. Audit sidecars are not opened by the data preparation script.

The new parser supports all four generated log formats, three chat header
formats and multiline command results. This is syntactic extraction and
normalization; it deliberately does not infer causal evidence or claim
status. Host/service entities come from log headers; IPv4 entity detection
is regex-based. It replaces the earlier lossy stage-one representation
rather than adding a second learned model. It does not use spaCy NER, since
that is not needed for this format-specific extraction problem; it can be
added later if held-out unstructured source types require it.

All 22,956 generated source records (7,438 logs, 9,884 chat messages, 5,634
commands with their recorded outputs) were independently compared with
the audit records and preserved. The audit is used here **only for QC**.
All source event messages/values and timestamps were checked, not whether
those messages are true outside the synthetic scenario. Unknown or broken
formats fail explicitly instead of silently losing evidence. No command
in the dataset is executed.

## Output

- `model_ready/{train,val,test}.csv` contains incident_id, input_text and
  target_text. The target text has three labeled sections.
- `model_ready/*_context.jsonl` contains chronological tagged records,
  observable entities and source counts for inspection.
- `model_ready/preprocessing_report.json` contains row/event counts, word
  lengths, raw CSV checksums and the unchanged split manifest.
- `model_ready/token_profile.json` is produced only when you run the
  actual tokenizer profiler. It includes train/validation length distributions
  and counts above possible limits (including the old 64/96 settings).
  Word counts are NOT tokenizer lengths.

No deliberate evidence compression, truncation or reasoning based on audit
metadata is used. If the eventual token budget is too large for available
hardware, compare a shorter serialization or explicit source selection on
train and validation only. Do not choose limits by looking at test targets.
The current synthetic dataset is still templated and is not independently
validated against real incidents. Test data is held back from semantic
review and model selection. Parser support is limited to known formats.
