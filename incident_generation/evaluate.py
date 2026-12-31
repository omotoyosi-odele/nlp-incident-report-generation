"""Offline paired evaluation and blinded manual review.

The test subcommand is a one-time final evaluation only after selecting the
configuration on validation. Evaluation references/audit labels are never
passed to model.generate().
"""
from __future__ import annotations
import argparse
import csv
from collections import defaultdict
import json
from pathlib import Path
import random

from .generate import ROOT
from .training import (
    Config,read_rows,encode_rows,sha,write_json,write_jsonl,runtime,
    choose_device,choose_precision,seed_all,predictions,
)
from .report_metrics import rouge_scorer,aggregate,by_family,family_macro


def read_jsonl(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def verify_run(data_dir,run_dir):
    manifest=json.loads((run_dir/"run_manifest.json").read_text(encoding="utf-8"))
    if manifest["status"]!="completed":
        raise ValueError("Finish training and select a validation checkpoint first")
    if sha(data_dir/"preprocessing_report.json")!=manifest["preprocessing_report_sha256"]:
        raise ValueError("Preprocessing manifest changed after training")
    for split in ("train","val"):
        if sha(data_dir/f"{split}.csv")!=manifest["data_sha256"][split]:
            raise ValueError(f"{split} changed after training")
    return manifest


def load_metadata(candidate_dir,data_dir,split,rows):
    # Metadata is used after generation, for grouped evaluation and manual QA.
    report=json.loads((data_dir/"preprocessing_report.json").read_text(encoding="utf-8"))
    if sha(candidate_dir/f"{split}.csv")!=report["splits"][split]["raw_csv_sha256"]:
        raise ValueError(f"Candidate {split} CSV does not match preprocessing provenance")
    audit=read_jsonl(candidate_dir/f"{split}_audit.jsonl")
    metadata={a["incident_id"]:a for a in audit}
    if len(metadata)!=len(audit) or set(metadata)!={r["incident_id"] for r in rows}:
        raise ValueError(f"Audit/model-ready ID mismatch in {split}")
    expected=set(report["split_manifest"]["scenario_families"][split])
    if {a["scenario_id"] for a in audit}!=expected:raise ValueError("Scenario-family manifest mismatch")
    if any(a["split"]!=split for a in audit):raise ValueError("Audit split mismatch")
    return metadata


def prediction_map(predictions_list,rows):
    by_id={r["incident_id"]:r for r in predictions_list}
    if len(by_id)!=len(predictions_list) or set(by_id)!={r["incident_id"] for r in rows}:
        raise ValueError("Prediction IDs do not match the frozen partition")
    return by_id


def create_review(rows,metadata,baseline,tuned,output_dir:Path,seed=42):
    """One example per family/configuration, sampled independent of performance."""
    source={r["incident_id"]:r for r in rows}
    b=prediction_map(baseline,rows)
    t=prediction_map(tuned,rows)
    groups=defaultdict(list)
    for ident,a in metadata.items():
        groups[(a["scenario_id"],a["configuration"])].append(ident)
    rng=random.Random(seed)
    chosen=[rng.choice(sorted(values)) for _,values in sorted(groups.items())]
    rng.shuffle(chosen)
    output_dir.mkdir(parents=True,exist_ok=True)
    fields=["incident_id","source_timeline","reference_report","reference_root_status","reference_outcome",
            "candidate_A","candidate_B"]
    dimensions=["root_cause_supported","uncertainty_calibrated","resolution_supported","outcome_calibrated","preventive_action_relevant"]
    fields+= [f"{side}_{metric}" for side in ("A","B") for metric in dimensions]+["review_notes"]
    key=[]
    with (output_dir/"paired_review.csv").open("w",newline="",encoding="utf-8") as f:
        w=csv.DictWriter(f,fieldnames=fields);w.writeheader()
        for ident in chosen:
            swap=bool(rng.getrandbits(1))
            A,B=(t[ident],b[ident]) if swap else (b[ident],t[ident])
            a=metadata[ident];r=source[ident]
            w.writerow({"incident_id":ident,"source_timeline":r["input_text"],"reference_report":r["target_text"],
                        "reference_root_status":a["root_cause_status"],"reference_outcome":a["outcome_status"],
                        "candidate_A":A["prediction"],"candidate_B":B["prediction"]})
            key.append({"incident_id":ident,"scenario_id":a["scenario_id"],"configuration":a["configuration"],
                        "A":"fine_tuned" if swap else "zero_shot","B":"zero_shot" if swap else "fine_tuned"})
    write_json(output_dir/"review_key.json",key)
    return len(chosen)


def compare(rows,metadata,baseline,tuned,output_dir,seed):
    prediction_map(baseline,rows);prediction_map(tuned,rows)
    groups0=by_family(baseline,metadata);groups1=by_family(tuned,metadata)
    summary={"zero_shot":{"overall":aggregate(baseline),"by_family":groups0,"family_macro":family_macro(groups0)},
             "fine_tuned":{"overall":aggregate(tuned),"by_family":groups1,"family_macro":family_macro(groups1)}}
    summary["review_examples"]=create_review(rows,metadata,baseline,tuned,output_dir,seed)
    write_json(output_dir/"comparison.json",summary)
    return summary


def validation_review(data_dir,candidate_dir,run_dir):
    manifest=verify_run(data_dir,run_dir)
    rows=read_rows(data_dir,"val");metadata=load_metadata(candidate_dir,data_dir,"val",rows)
    baseline=read_jsonl(run_dir/"zero_shot_val_predictions.jsonl")
    tuned=read_jsonl(run_dir/"best_val_predictions.jsonl")
    summary=compare(rows,metadata,baseline,tuned,run_dir/"validation_review",manifest["config"]["seed"])
    print(json.dumps({"zero_shot":summary["zero_shot"]["overall"],"fine_tuned":summary["fine_tuned"]["overall"],"review_examples":summary["review_examples"]},indent=2))


def final_test(data_dir,candidate_dir,run_dir,device_requested,precision_requested):
    manifest=verify_run(data_dir,run_dir)
    output_dir=run_dir/"final_test"
    if output_dir.exists():
        raise ValueError("Final test folder already exists; do not overwrite the held-out results. If interrupted, inspect and document the incomplete run first.")
    config=Config(**manifest["config"])
    rows=read_rows(data_dir,"test")
    expected=json.loads((data_dir/"preprocessing_report.json").read_text())["splits"]["test"]
    if len(rows)!=expected["rows"] or sha(data_dir/"test.csv")!=expected["model_ready_csv_sha256"]:
        raise ValueError("Test table differs from frozen preprocessing manifest")
    # Check IDs against train/val; no tuning after inspecting predictions.
    train_val=read_rows(data_dir,"train")+read_rows(data_dir,"val")
    if {r["incident_id"] for r in rows}&{r["incident_id"] for r in train_val}:
        raise ValueError("Test overlaps train/validation IDs")
    if {r["input_text"] for r in rows}&{r["input_text"] for r in train_val}:
        raise ValueError("Exact test input overlap")
    torch,transformers=runtime()
    from transformers import AutoTokenizer,AutoModelForSeq2SeqLM
    device=choose_device(torch,device_requested);precision=choose_precision(torch,device,precision_requested)
    seed_all(torch,config.seed)
    tokenizer=AutoTokenizer.from_pretrained(run_dir/"best_model")
    # Keep full references for scoring, but do not encode them as model labels.
    features,lengths=encode_rows(rows,tokenizer,config,include_labels=False)
    print("Final test input preflight:",lengths,flush=True)
    output_dir.mkdir()
    write_json(output_dir/"test_manifest.json",{
        "status":"running","test_sha256":sha(data_dir/"test.csv"),"best_epoch":manifest["best_epoch"],
        "device":str(device),"precision":precision,"lengths":lengths,"config":manifest["config"],
        "train_run_manifest_sha256":sha(run_dir/"run_manifest.json"),
    })
    scorer=rouge_scorer()
    revision=manifest.get("base_model_revision")
    kwargs={"revision":revision} if revision else {}
    base=AutoModelForSeq2SeqLM.from_pretrained(config.model_name,**kwargs).to(device)
    p0=predictions(base,tokenizer,rows,features,config,torch,device,precision,scorer,tag="Zero-shot test")
    write_jsonl(output_dir/"zero_shot_predictions.jsonl",p0)
    del base
    if device.type=="cuda":torch.cuda.empty_cache()
    tuned=AutoModelForSeq2SeqLM.from_pretrained(run_dir/"best_model").to(device)
    p1=predictions(tuned,tokenizer,rows,features,config,torch,device,precision,scorer,tag="Fine-tuned test")
    write_jsonl(output_dir/"fine_tuned_predictions.jsonl",p1)
    # Only after generating both arms are internal scenario labels loaded.
    metadata=load_metadata(candidate_dir,data_dir,"test",rows)
    summary=compare(rows,metadata,p0,p1,output_dir,config.seed)
    test_manifest=json.loads((output_dir/"test_manifest.json").read_text())
    test_manifest["status"]="completed";write_json(output_dir/"test_manifest.json",test_manifest)
    print(json.dumps({"zero_shot":summary["zero_shot"]["overall"],"fine_tuned":summary["fine_tuned"]["overall"],"review_examples":summary["review_examples"]},indent=2))


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data-dir",type=Path,default=ROOT/"model_ready")
    p.add_argument("--candidate-dir",type=Path,default=ROOT/"candidate_data")
    p.add_argument("--run-dir",type=Path,default=ROOT/"runs"/"flan_t5_small_seed42")
    p.add_argument("--split",choices=("val","test"),default="val")
    p.add_argument("--confirm-final-test",action="store_true")
    p.add_argument("--device",choices=("auto","cuda","mps","cpu"),default="auto")
    p.add_argument("--precision",choices=("auto","bf16","fp32"),default="auto")
    a=p.parse_args()
    if a.split=="val":validation_review(a.data_dir,a.candidate_dir,a.run_dir)
    elif a.confirm_final_test:final_test(a.data_dir,a.candidate_dir,a.run_dir,a.device,a.precision)
    else:p.error("The held-out evaluation requires --confirm-final-test after validation review.")


if __name__=="__main__":main()
