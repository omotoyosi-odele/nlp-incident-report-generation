"""Train FLAN-T5-small on the frozen train/validation candidate partitions.

Run as a module. No model or tokenizer downloads occur on import; training
does not open the test table or catalogue audit sidecars.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
from pathlib import Path
import random
import time
from contextlib import nullcontext
from dataclasses import asdict,dataclass

from .generate import ROOT
from .preprocess import MODEL_COLUMNS
from .report_metrics import rouge_scorer,score_pair,aggregate

MODEL_NAME="google/flan-t5-small"
MAX_INPUT=1024
MAX_TARGET=192
MAX_NEW_TOKENS=192

@dataclass(frozen=True)
class Config:
    model_name:str=MODEL_NAME
    input_limit:int=MAX_INPUT
    target_limit:int=MAX_TARGET
    generation_limit:int=MAX_NEW_TOKENS
    epochs:int=5
    batch_size:int=4
    grad_accum:int=2
    eval_batch_size:int=8
    lr:float=3e-4
    weight_decay:float=0.01
    warmup_ratio:float=0.05
    seed:int=42
    device:str="auto"
    precision:str="auto"
    # Greedy decoding for both baseline and fine-tuned evaluation.
    num_beams:int=1


def sha(path: Path)->str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_json(path: Path,value)->None:
    path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_suffix(path.suffix+".tmp")
    tmp.write_text(json.dumps(value,indent=2,ensure_ascii=False,allow_nan=False)+"\n",encoding="utf-8")
    tmp.replace(path)


def write_jsonl(path: Path,rows:list[dict])->None:
    path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_suffix(path.suffix+".tmp")
    with tmp.open("w",encoding="utf-8") as f:
        for row in rows:f.write(json.dumps(row,ensure_ascii=False,allow_nan=False)+"\n")
    tmp.replace(path)


def read_rows(directory: Path,split: str)->list[dict]:
    if split not in {"train","val","test"}:raise ValueError("Unknown split")
    with (directory/f"{split}.csv").open(newline="",encoding="utf-8") as f:
        reader=csv.DictReader(f)
        if set(reader.fieldnames or ())!=set(MODEL_COLUMNS):
            raise ValueError(f"Unexpected columns in {split}.csv")
        rows=list(reader)
    ids=[r["incident_id"] for r in rows]
    if not rows or len(set(ids))!=len(ids) or any(not all(r[k].strip() for k in MODEL_COLUMNS) for r in rows):
        raise ValueError(f"Empty values or duplicate incident IDs in {split}")
    return rows


def load_train_val(directory: Path)->tuple[list[dict],list[dict]]:
    train=read_rows(directory,"train");val=read_rows(directory,"val")
    if {r["incident_id"] for r in train}&{r["incident_id"] for r in val}:
        raise ValueError("Train/validation IDs overlap")
    if {r["input_text"] for r in train}&{r["input_text"] for r in val}:
        raise ValueError("Exact train/validation inputs overlap")
    manifest=json.loads((directory/"preprocessing_report.json").read_text(encoding="utf-8"))
    for sp,rows in (("train",train),("val",val)):
        record=manifest["splits"][sp]
        if len(rows)!=record["rows"]:
            raise ValueError("Row counts differ from preprocessing manifest")
        if "model_ready_csv_sha256" in record and sha(directory/f"{sp}.csv")!=record["model_ready_csv_sha256"]:
            raise ValueError(f"{sp} CSV hash differs from preprocessing manifest")
    return train,val


def encode_rows(rows:list[dict],tokenizer,config: Config,*,include_labels: bool)->tuple[list[dict],dict]:
    """Always encode full sequences. Abort on input overflow, never truncate.

    Training/validation labels must fit; test references remain full strings
    and may be longer than the fixed generation cap.
    """
    features=[];input_lengths=[];target_lengths=[];overflows=[]
    for i in range(0,len(rows),32):
        batch=rows[i:i+32]
        inputs=tokenizer([r["input_text"] for r in batch],add_special_tokens=True,padding=False,truncation=False,verbose=False)
        targets=tokenizer([r["target_text"] for r in batch],add_special_tokens=True,padding=False,truncation=False,verbose=False) if include_labels else None
        for j,row in enumerate(batch):
            in_ids=inputs["input_ids"][j]
            mask=inputs.get("attention_mask",[[1]*len(seq) for seq in inputs["input_ids"]])[j]
            feature={"input_ids":in_ids,"attention_mask":mask}
            input_lengths.append(len(in_ids))
            if len(in_ids)>config.input_limit:overflows.append((row["incident_id"],"input",len(in_ids),config.input_limit))
            if targets is not None:
                labels=targets["input_ids"][j]
                target_lengths.append(len(labels))
                if len(labels)>config.target_limit:overflows.append((row["incident_id"],"target",len(labels),config.target_limit))
                feature["labels"]=labels
            features.append(feature)
    if overflows:
        example=", ".join(f"{rid} {kind} {length}>{cap}" for rid,kind,length,cap in overflows[:5])
        raise ValueError(f"{len(overflows)} length violations; no truncation performed: {example}")
    return features,{"rows":len(rows),"max_input":max(input_lengths),"max_target":max(target_lengths) if target_lengths else None}


def runtime():
    try:
        import torch
        import transformers
    except ImportError as e:
        raise SystemExit("Install requirements-training.txt in a CUDA/Apple Silicon NLP environment.") from e
    return torch,transformers


def choose_device(torch,requested:str):
    if requested=="auto":
        if torch.cuda.is_available():requested="cuda"
        elif getattr(torch.backends,"mps",None) and torch.backends.mps.is_available():requested="mps"
        else:requested="cpu"
    if requested=="cuda" and not torch.cuda.is_available():raise ValueError("CUDA was requested but is unavailable")
    if requested=="mps" and (not getattr(torch.backends,"mps",None) or not torch.backends.mps.is_available()):raise ValueError("MPS was requested but is unavailable")
    return torch.device(requested)


def choose_precision(torch,device,requested):
    if requested=="auto":
        return "bf16" if device.type=="cuda" and torch.cuda.is_bf16_supported() else "fp32"
    if requested=="bf16" and (device.type!="cuda" or not torch.cuda.is_bf16_supported()):
        raise ValueError("bf16 needs a supported CUDA device; choose fp32")
    return requested


def autocast(torch,device,precision):
    return torch.autocast(device_type="cuda",dtype=torch.bfloat16) if precision=="bf16" else nullcontext()


def seed_all(torch,seed):
    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():torch.cuda.manual_seed_all(seed)
    # GPU floating point/kernel nondeterminism can still affect reruns.


def to_device(batch,device):
    return {k:v.to(device) for k,v in batch.items()}


def predictions(model,tokenizer,rows,features,config,torch,device,precision,scorer,*,tag:str):
    """Generate with source-only batch tensors; no labels or reference in generate()."""
    model.eval();out=[]
    from transformers import DataCollatorWithPadding
    collator=DataCollatorWithPadding(tokenizer=tokenizer,padding=True,pad_to_multiple_of=8 if device.type=="cuda" else None,return_tensors="pt")
    start=time.monotonic()
    with torch.inference_mode():
        for i in range(0,len(features),config.eval_batch_size):
            source=[{k:f[k] for k in ("input_ids","attention_mask")} for f in features[i:i+config.eval_batch_size]]
            batch=to_device(collator(source),device)
            with autocast(torch,device,precision):
                ids=model.generate(input_ids=batch["input_ids"],attention_mask=batch["attention_mask"],
                                   do_sample=False,num_beams=config.num_beams,max_new_tokens=config.generation_limit)
            texts=tokenizer.batch_decode(ids,skip_special_tokens=True)
            for row,text,sequence in zip(rows[i:i+config.eval_batch_size],texts,ids.tolist()):
                # Encoder-decoder sequences start with a decoder-start token.
                generated=sequence[1:]
                eos=tokenizer.eos_token_id
                ended=eos in generated if eos is not None else False
                n_generated=generated.index(eos)+1 if ended else len(generated)
                pair_metrics=score_pair(row["target_text"],text,scorer)
                pair_metrics["generation_cap_hit"]=float(not ended and n_generated>=config.generation_limit)
                out.append({"incident_id":row["incident_id"],"prediction":text,
                            "generated_tokens":n_generated,"ended_with_eos":ended,"metrics":pair_metrics})
            if len(out)%100<config.eval_batch_size or len(out)==len(rows):
                print(f"{tag}: {len(out)}/{len(rows)} generated, {time.monotonic()-start:.1f}s",flush=True)
    if len(out)!=len(rows):raise RuntimeError("Prediction count mismatch")
    return out


def validation_loss(model,loader,torch,device,precision):
    model.eval();total=0.;tokens=0
    with torch.inference_mode():
        for batch in loader:
            batch=to_device(batch,device);n=int((batch["labels"]!=-100).sum().item())
            with autocast(torch,device,precision):
                loss=model(**batch,use_cache=False).loss
            if not bool(torch.isfinite(loss).item()):raise RuntimeError("Non-finite validation loss")
            total+=float(loss.item())*n;tokens+=n
    return total/tokens


def train(data_dir:Path,run_dir:Path,config:Config):
    if run_dir.exists() and any(run_dir.iterdir()):
        raise ValueError(f"Run directory is not empty: {run_dir}. Choose a new --run-dir; existing experiment won't be overwritten.")
    if min(config.epochs,config.batch_size,config.grad_accum,config.eval_batch_size)<=0:
        raise ValueError("Positive epochs and batch sizes required")
    run_dir.mkdir(parents=True,exist_ok=True)
    torch,transformers=runtime()
    from transformers import AutoTokenizer,AutoModelForSeq2SeqLM,DataCollatorForSeq2Seq,get_linear_schedule_with_warmup
    from torch.utils.data import DataLoader

    seed_all(torch,config.seed)
    device=choose_device(torch,config.device)
    precision=choose_precision(torch,device,config.precision)
    tr,va=load_train_val(data_dir)
    tokenizer=AutoTokenizer.from_pretrained(config.model_name)
    train_features,train_lengths=encode_rows(tr,tokenizer,config,include_labels=True)
    val_features,val_lengths=encode_rows(va,tokenizer,config,include_labels=True)
    print("Token preflight:",json.dumps({"train":train_lengths,"val":val_lengths}),flush=True)
    model=AutoModelForSeq2SeqLM.from_pretrained(config.model_name).to(device)
    collator=DataCollatorForSeq2Seq(tokenizer=tokenizer,model=model,padding=True,
                                   pad_to_multiple_of=8 if device.type=="cuda" else None,label_pad_token_id=-100,return_tensors="pt")
    def fresh_collate(features):
        return collator([{k:list(v) for k,v in f.items()} for f in features])
    tr_loader=DataLoader(train_features,batch_size=config.batch_size,shuffle=True,collate_fn=fresh_collate,
                         generator=torch.Generator().manual_seed(config.seed))
    va_loader=DataLoader(val_features,batch_size=config.eval_batch_size,shuffle=False,collate_fn=fresh_collate)
    # Check an actual long batch before spending time on baseline generation.
    # No optimizer update is made, so the baseline is still genuinely zero-shot.
    probe=sorted(train_features,key=lambda f:len(f["input_ids"]),reverse=True)[:config.batch_size]
    probe_batch=fresh_collate(probe)
    for i,f in enumerate(probe):
        n=len(f["labels"])
        if probe_batch["labels"][i,:n].tolist()!=f["labels"] or not bool((probe_batch["labels"][i,n:]==-100).all().item()):
            raise RuntimeError("Target padding must be masked with -100")
    model.train()
    with autocast(torch,device,precision):
        probe_loss=model(**to_device(probe_batch,device),use_cache=False).loss
    if not bool(torch.isfinite(probe_loss).item()):raise RuntimeError("Non-finite preflight loss")
    probe_loss.backward()
    model.zero_grad(set_to_none=True)
    del probe_loss,probe_batch
    seed_all(torch,config.seed)
    print("Long-batch forward/backward preflight passed; no optimizer update.",flush=True)
    steps=math.ceil(len(tr_loader)/config.grad_accum)*config.epochs
    optimizer=torch.optim.AdamW(model.parameters(),lr=config.lr,weight_decay=config.weight_decay)
    scheduler=get_linear_schedule_with_warmup(optimizer,int(steps*config.warmup_ratio),steps)
    scorer=rouge_scorer()
    manifest={
        "status":"running","config":asdict(config),"actual_device":str(device),"actual_precision":precision,
        "versions":{"torch":str(torch.__version__),"transformers":str(transformers.__version__)},
        "base_model_revision":getattr(model.config,"_commit_hash",None),
        "tokenizer_class":type(tokenizer).__name__,"preprocessing_report_sha256":sha(data_dir/"preprocessing_report.json"),
        "data_sha256":{"train":sha(data_dir/"train.csv"),"val":sha(data_dir/"val.csv")},
        "token_preflight":{"train":train_lengths,"val":val_lengths},
        "selection_metric":"validation rougeL","optimizer_steps_planned":steps,
        "test_not_loaded":True,"generation":{"do_sample":False,"num_beams":config.num_beams,"max_new_tokens":config.generation_limit},
    }
    write_json(run_dir/"run_manifest.json",manifest)
    print(f"Device {device}; precision {precision}; {steps} optimizer steps. Train={len(tr)}, val={len(va)}.",flush=True)
    baseline=predictions(model,tokenizer,va,val_features,config,torch,device,precision,scorer,tag="Zero-shot val")
    baseline_metrics=aggregate(baseline)
    write_jsonl(run_dir/"zero_shot_val_predictions.jsonl",baseline)
    write_json(run_dir/"zero_shot_val_metrics.json",baseline_metrics)
    print("Zero-shot val:",json.dumps(baseline_metrics),flush=True)

    best=-1.;best_epoch=None;history=[]
    for epoch in range(1,config.epochs+1):
        start=time.monotonic()
        model.train();optimizer.zero_grad(set_to_none=True)
        total=0.;n_total=0;n_group=0
        for i,batch in enumerate(tr_loader,1):
            batch=to_device(batch,device)
            n=int((batch["labels"]!=-100).sum().item())
            if n==0:raise ValueError("All target labels are masked")
            with autocast(torch,device,precision):
                loss=model(**batch,use_cache=False).loss
            if not bool(torch.isfinite(loss).item()):raise RuntimeError(f"Non-finite training loss at epoch {epoch}, batch {i}")
            # Model loss is mean over non-padding target tokens. Sum over tokens
            # across each accumulation group, then normalize once before the update.
            (loss*n).backward()
            total+=float(loss.detach().item())*n;n_total+=n;n_group+=n
            if i%config.grad_accum==0 or i==len(tr_loader):
                for p in model.parameters():
                    if p.grad is not None:p.grad.div_(n_group)
                torch.nn.utils.clip_grad_norm_(model.parameters(),1.0,error_if_nonfinite=True)
                optimizer.step();scheduler.step();optimizer.zero_grad(set_to_none=True);n_group=0
            if i%25==0 or i==len(tr_loader):
                print(f"Epoch {epoch}/{config.epochs}, batch {i}/{len(tr_loader)}, train loss={total/n_total:.4f}",flush=True)
        loss_val=validation_loss(model,va_loader,torch,device,precision)
        pred=predictions(model,tokenizer,va,val_features,config,torch,device,precision,scorer,tag=f"Epoch {epoch} val")
        metrics=aggregate(pred)
        row={"epoch":epoch,"train_loss":total/n_total,"val_loss":loss_val,**metrics,"elapsed_seconds":time.monotonic()-start}
        history.append(row);write_json(run_dir/"learning_history.json",history)
        print("Epoch metrics:",json.dumps(row),flush=True)
        if metrics["rougeL"]>best:
            best=metrics["rougeL"];best_epoch=epoch
            # Keep only the best validation checkpoint. No test-based selection.
            model.save_pretrained(run_dir/"best_model")
            tokenizer.save_pretrained(run_dir/"best_model")
            write_jsonl(run_dir/"best_val_predictions.jsonl",pred)
            write_json(run_dir/"best_val_metrics.json",{"epoch":epoch,**metrics})
            print(f"Saved best checkpoint (epoch {epoch}, val ROUGE-L={best:.4f})",flush=True)
    if best_epoch is None:raise RuntimeError("Training did not select a checkpoint")
    manifest.update(status="completed",best_epoch=best_epoch,best_val_rougeL=best)
    write_json(run_dir/"run_manifest.json",manifest)
    summary={"best_epoch":best_epoch,"zero_shot_validation":baseline_metrics,
             "fine_tuned_validation":json.loads((run_dir/"best_val_metrics.json").read_text())}
    write_json(run_dir/"validation_comparison.json",summary)
    print(json.dumps(summary,indent=2),flush=True)
    print("Training complete. Compare validation outputs before opening the test partition.",flush=True)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data-dir",type=Path,default=ROOT/"model_ready")
    p.add_argument("--run-dir",type=Path,default=ROOT/"runs"/"flan_t5_small_seed42")
    p.add_argument("--epochs",type=int,default=5)
    p.add_argument("--batch-size",type=int,default=4)
    p.add_argument("--grad-accum",type=int,default=2)
    p.add_argument("--eval-batch-size",type=int,default=8)
    p.add_argument("--lr",type=float,default=3e-4)
    p.add_argument("--seed",type=int,default=42)
    p.add_argument("--device",choices=("auto","cuda","mps","cpu"),default="auto")
    p.add_argument("--precision",choices=("auto","fp32","bf16"),default="auto")
    a=p.parse_args()
    train(a.data_dir,a.run_dir,Config(epochs=a.epochs,batch_size=a.batch_size,grad_accum=a.grad_accum,
                                    eval_batch_size=a.eval_batch_size,lr=a.lr,seed=a.seed,device=a.device,precision=a.precision))


if __name__=="__main__":main()
