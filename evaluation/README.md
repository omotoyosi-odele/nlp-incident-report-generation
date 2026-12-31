# Saved experiment evidence

These are the original synthetic-experiment artifacts from the completed Colab runs, plus the locked AI-assisted review and its decoded summaries. No additional model generations were made during repository reorganization.

- `dataset/` contains the frozen dataset and Stage 1 manifests. The source and model-ready corpora are reproducibly generated rather than duplicated in Git.
- `validation/` contains the training learning history, zero-shot versus tuned comparison, paired validation examples, training diagnostic and three Qwen pilots (initial, concise, evidence-linked). Unfilled rubric columns in the pilot CSVs are original and are not claimed as reviewed scores.
- `test/` contains the selected-case manifest, automated comparison, blinded source/candidate CSV, locked graded CSV, later-revealed key and computed per-case rubric results. Use the key to associate candidates with models. Review is AI-assisted, not independent expert adjudication.

The original training checkpoint, complete 300-row validation predictions and individual final-run prediction JSONLs were not supplied for this archive. The three test outputs per case are preserved in the blinded review CSV; weights and original training manifest remain external. The final manifest records their hashes/revisions. All observations are limited to the synthetic corpus.

See [EVALUATION.md](../EVALUATION.md) for results and limitations. Run `python -m experiments.verify_results` from the root to verify the saved grades and score aggregation without any model inference.
