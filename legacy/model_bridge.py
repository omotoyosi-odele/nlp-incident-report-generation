from functools import lru_cache
from pathlib import Path

import torch
from transformers import AutoTokenizer, T5ForConditionalGeneration

MODEL_DIR = Path(__file__).resolve().parent / "models" / "flan_t5_stage2"


@lru_cache(maxsize=1)
def load_model():
    """Load the checkpoint only when inference is requested."""
    if not MODEL_DIR.is_dir():
        raise FileNotFoundError("Local checkpoint missing; run the training script first.")
    tokenizer = AutoTokenizer.from_pretrained(str(MODEL_DIR))
    model = T5ForConditionalGeneration.from_pretrained(str(MODEL_DIR))
    device = torch.device(
        "cuda" if torch.cuda.is_available() else
        "mps" if torch.backends.mps.is_available() else "cpu"
    )
    model.to(device)
    model.eval()
    return tokenizer, model, device


def generate_report(incident_text):
    tokenizer, model, device = load_model()
    inputs = tokenizer(incident_text, return_tensors="pt", truncation=True, max_length=64)
    inputs.pop("token_type_ids", None)
    inputs = {k: v.to(device) for k, v in inputs.items()}
    with torch.no_grad():
        output_ids = model.generate(
            **inputs, max_new_tokens=96, num_beams=4,
            repetition_penalty=1.2, no_repeat_ngram_size=3, early_stopping=True
        )
    return tokenizer.decode(output_ids[0], skip_special_tokens=True).strip()
