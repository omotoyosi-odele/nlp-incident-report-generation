"""Generate a human-review-only draft with the frozen concise Qwen prompt."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from .preprocess import MODEL_PREFIX, SOURCE_FIELDS, make_model_input
from experiments.final_incident_evaluation import QWEN_ID, qwen_generate

QWEN_REVISION = "cdbee75f17c01a7cc42f958dc650907174af0554"


def read_source(path: Path, *, raw_json: bool) -> str:
    if raw_json:
        value = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(value, dict) or set(value) != set(SOURCE_FIELDS):
            raise ValueError("Raw JSON must contain exactly logs, chat_transcript and commands_executed")
        return make_model_input(value)
    text = path.read_text(encoding="utf-8").rstrip("\r\n")
    if not text.startswith(MODEL_PREFIX + "\nTimeline (relative to "):
        raise ValueError("Expected a prepared source-only timeline; see examples/sample_timeline.txt")
    return text


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--input", type=Path, help="Prepared source-only timeline text")
    group.add_argument("--raw-json", type=Path, help="Three raw source fields in supported formats")
    args = parser.parse_args()
    source = read_source(args.raw_json or args.input, raw_json=args.raw_json is not None)
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU required for this FP16 inference configuration")
    tokenizer = AutoTokenizer.from_pretrained(QWEN_ID, revision=QWEN_REVISION)
    model = AutoModelForCausalLM.from_pretrained(
        QWEN_ID, revision=QWEN_REVISION, dtype=torch.float16, device_map={"": 0}
    ).eval()
    prediction, _, cap_hit, _ = qwen_generate(model, tokenizer, source)
    print("DRAFT — HUMAN REVIEW REQUIRED", file=sys.stderr)
    if cap_hit:
        print("Warning: generation cap reached; report may be incomplete.", file=sys.stderr)
    print(prediction)


if __name__ == "__main__":
    main()
