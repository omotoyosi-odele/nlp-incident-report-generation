"""Inspect true tokenizer lengths on train/validation, without training or truncating."""
from __future__ import annotations
import argparse
import csv
import json
import math
from pathlib import Path
from .generate import ROOT
from .preprocess import length_summary, MODEL_COLUMNS


def profile(output_dir: Path, model_name: str, tokenizer=None) -> dict:
    if tokenizer is None:
        try: from transformers import AutoTokenizer
        except ImportError as e:
            raise SystemExit("Install transformers and sentencepiece in your NLP environment first.") from e
        tokenizer=AutoTokenizer.from_pretrained(model_name)
    report={"tokenizer":model_name,"includes_special_tokens":True,"truncation":False,"splits":{}}
    max_input=max_target=0
    limits=(64,96,128,256,384,512,768,1024,1536,2048)
    for split in ("train","val"):
        with (output_dir/f"{split}.csv").open(newline="",encoding="utf-8") as f:
            reader=csv.DictReader(f)
            if set(reader.fieldnames or [])!=set(MODEL_COLUMNS):
                raise ValueError(f"Unexpected model-ready CSV schema: {split}")
            rows=list(reader)
        lengths={"input":[],"target":[]}
        for i in range(0,len(rows),32):
            batch=rows[i:i+32]
            for kind,column in (("input","input_text"),("target","target_text")):
                encoded=tokenizer([r[column] for r in batch],add_special_tokens=True,padding=False,truncation=False,verbose=False)
                lengths[kind].extend(len(ids) for ids in encoded["input_ids"])
        d={}
        for kind,values in lengths.items():
            d[kind]={**length_summary(values),"count_over_limit":{str(n):sum(x>n for x in values) for n in limits}}
        report["splits"][split]={"rows":len(rows),**d}
        max_input=max(max_input,d["input"]["max"])
        max_target=max(max_target,d["target"]["max"])
    report["lengths_covering_train_and_val"]={
        "max_input_observed":max_input,"max_target_observed":max_target,
        "input_rounded_up_to_64":math.ceil(max_input/64)*64,
        "target_rounded_up_to_32":math.ceil(max_target/32)*32,
    }
    (output_dir/"token_profile.json").write_text(json.dumps(report,indent=2)+"\n",encoding="utf-8")
    print(json.dumps(report,indent=2))
    return report


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model-ready",type=Path,default=ROOT/"model_ready")
    p.add_argument("--tokenizer",default="google/flan-t5-small")
    args=p.parse_args();profile(args.model_ready,args.tokenizer)


if __name__=="__main__":main()
