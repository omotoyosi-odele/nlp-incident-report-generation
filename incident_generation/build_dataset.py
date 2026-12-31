"""Create a reproducible, family-held-out *candidate* dataset; not model training."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import random
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path

from .generate import (
    CATALOGUE, RAW_FIELDS, ROOT, SUPPORTED, TARGET_FIELDS, STREAMS,
    claim, erase, ev, load_catalogue, make_incident, record, timestamp, validate,
)

SPLITS=("train","val","test")
FORMATS=("syslog","json_lines","logfmt","app_bracketed")
SPEAKERS=("Ines","Tobias","Marek","Oluchi","Priyanka","Sven","Dana","Ravi","Yuki","Callum")
REGISTERS=("terse","neutral","verbose")
WEIGHTS={"base":0.5,"V1":0.25,"V2":0.25}
DROP_FAMILIES={"CPU-01","CPU-03","CPU-04","DB-01","DB-02","NET-01"}
EXTRA_FAMILIES={"CPU-05","DB-05","DISK-05","NET-05"}
SOURCE_FIELDS=("logs","chat_transcript","commands_executed")


def canonical_sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def status_counts(catalogue, families, per_family):
    n=per_family//4
    cause, outcome = Counter(), Counter()
    for sid in families:
        s=catalogue[sid]
        for spec,w in [(s,2*n),*((v,n) for v in s["variants"])]:
            cause[spec["root_cause_status"]]+=w
            outcome[spec["outcome_status"]]+=w
    return cause,outcome


def choose_manifest(catalogue, seed, per_family):
    """Lock groups before generating examples; stratify on catalogue labels only."""
    groups=defaultdict(list)
    for sid in sorted(SUPPORTED):
        groups[catalogue[sid]["category"]].append(sid)
    if len(groups)!=5 or any(len(v)!=5 for v in groups.values()):
        raise ValueError("Expected five families in each of five categories")
    global_c,global_o=status_counts(catalogue,SUPPORTED,per_family)
    rng=random.Random(seed)
    best=None
    for _ in range(3000):
        candidate={k:[] for k in SPLITS}
        for fams in groups.values():
            order=rng.sample(fams,len(fams))
            candidate["train"].extend(order[:3]);candidate["val"].append(order[3]);candidate["test"].append(order[4])
        score=0
        for split, ids in candidate.items():
            c,o=status_counts(catalogue,ids,per_family)
            fraction=len(ids)/len(SUPPORTED)
            for expected,observed in ((global_c,c),(global_o,o)):
                score+=sum(abs(observed[label]-total*fraction)/(total*fraction) for label,total in expected.items())
                score+=sum(3 for label in expected if not observed[label])
        if best is None or score<best[0]:
            best=score,{split:sorted(ids) for split,ids in candidate.items()}
    return best[1]


def drop_failed_attempt(a):
    """Only edits with an explicit, reviewed dependency transformation."""
    sid=a["scenario_id"]
    rules={
        "CPU-01":(["C1","M3","M4","L4"],"E6"),
        "CPU-03":(["C1","M4"],"E6"),
        "CPU-04":(["C1","M2","M3"],"E4"),
        "DB-01":(["C1","M3","M4","L4"],"E5"),
        "DB-02":(["C1","M4","L4"],"E7"),
        "NET-01":(["C1","M3","L4"],"E4"),
    }
    ids,eid=rules[sid]
    # Preserve surviving raw evidence and repair any text that had relied on
    # the removed attempt. Only base configurations are eligible.
    if sid=="DB-01":
        record(a,"M6")["say"]=f"no acquisition errors during the follow-up; {a['parameters']['idle_after']} sessions idle"
        ev(a,"E6")["fact"]=f"After rollback to {a['parameters']['prev_build']}, no acquisition errors during follow-up."
        a["ground_truth"]["resolution"][1]["text"]=f"Rolling back to {a['parameters']['prev_build']} stopped acquisition errors during the observed follow-up."
        a["observed_outcome"]="Rollback restored service during the follow-up window."
    if sid=="DB-02":
        record(a,"M3")["say"]="the rejected clients are our own pods"
    if sid=="NET-01":
        record(a,"M4")["say"]=f"uploads to sites that avoid {a['parameters']['tun']} work"
    if sid=="CPU-01":
        a["observed_outcome"]="Reverting the rule bundle ended overload for the observed follow-up."
    erase(a,ids,[eid])
    a["ground_truth"]["resolution"]=[c for c in a["ground_truth"]["resolution"] if eid not in c["ev"]]
    a["interventions"]=[x for x in a["interventions"] if x["id"]!="A1"]
    validate(a)


def add_failed_attempt(a):
    """Four safe, explicit fictional counterexamples for uncertain incidents."""
    sid=a["scenario_id"];p=a["parameters"]
    if sid=="CPU-05":
        t=12; cmd=f"systemctl restart {p['svc']}"; actor="A"
        msg="service restart completed; request stalls continue"
        text="Restarting the service did not stop the stalls."
    elif sid=="DB-05":
        t=-35; cmd=f"deployctl set-env {p['svc']} QUERY_TIMEOUT=60";actor="A"
        # The later original idle failure is the counterexample.
        msg="connection still dropped after quiet spell despite longer query timeout"
        text="Increasing the query timeout did not prevent the next idle connection failure."
    elif sid=="DISK-05":
        t=3;cmd=f"systemctl restart {p['svc']}";actor="A"
        msg="restart failed to restore service while disk was full"
        text="Restarting before clearing disk space did not restore service."
    else:
        t=10;cmd=f"systemctl restart {p['svc']}";actor="A"
        msg="cross-region calls still exceed the batch budget after restart"
        text="Restarting the application did not remove the latency."
    a["commands"].append({"id":"CX1","t":t,"by":actor,"kind":"remediation","cmd":cmd,"out":"rollout complete" if sid=="DB-05" else "action requested"})
    follow_t=1 if sid=="DB-05" else t+0.5
    a["conversation"].append({"id":"MX1","t":follow_t,"by":actor,"act":"report_result","say":msg})
    a["evidence"].append({"id":"EX1","src":["CX1","MX1"],"fact":msg})
    a["interventions"].insert(0,{"id":"AX1","cmd":["CX1"],"action":"Additional unsuccessful intervention","result":"ineffective","judged_by":["EX1"]})
    a["ground_truth"]["resolution"].insert(0,claim("fact",["EX1"],text))
    for stream in STREAMS:
        a[stream].sort(key=lambda r:r["t"])
    validate(a)


def logical_controls(a,rng):
    flags=[]
    if a["configuration"]=="base":
        if a["scenario_id"] in DROP_FAMILIES and rng.random()<0.4:
            drop_failed_attempt(a);flags.append("drop_failed_attempt")
        if a["scenario_id"] in EXTRA_FAMILIES and rng.random()<0.4:
            add_failed_attempt(a);flags.append("extra_failed_attempt")
    # Add neutral uncertainty before the first observed diagnosis, independently
    # of the final label. No causal or outcome assertion is added.
    if rng.random()<0.5:
        first=min(r["t"] for r in a["conversation"])
        a["conversation"].append({"id":"MC0","t":first-0.25,"by":"B","act":"caveat","say":"Initial assessment only; need to check the evidence."})
        a["conversation"].sort(key=lambda r:r["t"])
        flags.append("early_caveat")
    validate(a)
    return flags


def render_log(row,start,fmt):
    t=timestamp(start,row["t"]);h=row["host"];s=row["svc"];lvl=row["lvl"];msg=row["msg"]
    if fmt=="json_lines":
        return json.dumps({"timestamp":t,"host":h,"service":s,"level":lvl,"message":msg},ensure_ascii=False,separators=(",",":"))
    if fmt=="logfmt":
        return f"ts={t} host={json.dumps(h)} service={json.dumps(s)} level={lvl} msg={json.dumps(msg,ensure_ascii=False)}"
    if fmt=="app_bracketed":
        return f"[{t}] [{lvl}] [{h}] [{s}] {msg}"
    return f"{t} {h} {s}[{lvl}]: {msg}"


def surface(a,rng):
    """Surface forms are independent of logic and preserve message content."""
    fmt=rng.choice(FORMATS)
    register=rng.choice(REGISTERS)
    speaker_a,speaker_b=rng.sample(SPEAKERS,2)
    speakers={"A":speaker_a,"B":speaker_b}
    start=datetime.fromisoformat(a["start_time"].replace("Z","+00:00"))
    first=min(r["t"] for r in a["logs"])
    # Benign unrelated heartbeat records; explicit sidecar label, no incident
    # service, causal assertion, or fake evidence linked to target.
    noise_count=rng.randrange(4)
    for i in range(noise_count):
        a["logs"].append({"id":f"LN{i+1}","t":first+i*0.1,"host":"monitor-sidecar","svc":"telemetry-heartbeat","lvl":"INFO","msg":"scheduled heartbeat received"})
    a["logs"].sort(key=lambda r:r["t"])
    if rng.random()<0.4:
        first_chat=min(r["t"] for r in a["conversation"])
        a["conversation"].append({"id":"MN1","t":first_chat-0.1,"by":"A","act":"administrative","say":"Keeping the incident channel open for updates."})
        a["conversation"].sort(key=lambda r:r["t"])
    def chat(row):
        t=timestamp(start,row["t"]);name=speakers.get(row["by"],row["by"]);msg=row["say"]
        if register=="terse": return f"{t} {name}: {msg}"
        if register=="verbose": return f"[{t}] {name} wrote: {msg}"
        return f"{t} Engineer {name}: {msg}"
    result={
        "logs":"\n".join(render_log(r,start,fmt) for r in a["logs"]),
        "chat_transcript":"\n".join(chat(r) for r in a["conversation"]),
        "commands_executed":"\n".join(f"{timestamp(start,r['t'])} {speakers.get(r['by'],r['by'])}: $ {r['cmd']}\nOutput: {r['out'] or '(no output)'}" for r in a["commands"]),
    }
    a["surface"]={"log_format":fmt,"chat_format":register,"speaker_map":speakers,"noise_logs":noise_count}
    validate(a)
    return result


def fingerprint(a):
    """Remove formatting, IDs, absolute time, noise and speaker identities.
    This is exact canonical content comparison, not semantic similarity.
    """
    canonical=[]
    for stream,keys in (("logs",("host","svc","lvl","msg")),("conversation",("say",)),("commands",("cmd","out"))):
        records=[]
        for r in a[stream]:
            if r["id"].startswith(("LN","MN","MC0")):
                continue
            values=tuple(r[k] for k in keys)
            if a["scenario_id"]=="AUTH-03" and stream=="commands" and r["id"]=="C2":
                # Preserve measured clock difference, not calendar-dependent epochs.
                values=(r["cmd"], str(a["parameters"]["offset"])+" seconds difference")
            records.append((r["t"], *values))
        canonical.append(records)
    return hashlib.sha256(json.dumps(canonical,ensure_ascii=False).encode()).hexdigest()


def summary_for(audits, rows):
    by=Counter(a["scenario_id"] for a in audits)
    label_summary={}
    for label in sorted({a["root_cause_status"] for a in audits}):
        selected=[a for a in audits if a["root_cause_status"]==label]
        label_summary[label]={
            "n":len(selected),
            "before_contains_caveat":round(sum(a["before_controls"]["contains_caveat"] for a in selected)/len(selected),4),
            "before_single_intervention":round(sum(a["before_controls"]["single_intervention"] for a in selected)/len(selected),4),
            "contains_caveat":round(sum(any(m["act"]=="caveat" for m in a["conversation"]) for a in selected)/len(selected),4),
            "single_intervention":round(sum(len(a["interventions"])==1 for a in selected)/len(selected),4),
        }
    lengths=sorted(sum(len(r[k].split()) for k in SOURCE_FIELDS) for r in rows)
    return {"rows":len(rows),"families":dict(sorted(by.items())),"categories":dict(Counter(r["incident_type"] for r in rows)),"root_status":dict(Counter(a["root_cause_status"] for a in audits)),"outcome_status":dict(Counter(a["outcome_status"] for a in audits)),"formats":dict(Counter(a["surface"]["log_format"] for a in audits)),"controls":dict(Counter(flag for a in audits for flag in a["controls"])),"shortcut_indicators":label_summary,"source_word_counts":{"min":lengths[0],"median":lengths[len(lengths)//2],"p95":lengths[int(.95*(len(lengths)-1))],"max":lengths[-1]}}


def build(output_dir,per_family=60,seed=42):
    if per_family<4 or per_family%4:
        raise ValueError("per_family must be a positive multiple of four")
    catalogue=load_catalogue()
    manifest=choose_manifest(catalogue,seed,per_family)
    all_fams=[sid for v in manifest.values() for sid in v]
    if len(all_fams)!=len(set(all_fams)) or set(all_fams)!=set(SUPPORTED):
        raise ValueError("Invalid family partition")
    rng=random.Random(seed+912)
    plan=[(split,sid,c) for split in SPLITS for sid in manifest[split] for c,weight in WEIGHTS.items() for _ in range(round(per_family*weight))]
    rng.shuffle(plan)
    # Same latent record and target can survive harmless formatting. Avoid exact
    # canonical duplicates globally by resampling the magnitude/identity draw.
    seen=set(); rows={k:[] for k in SPLITS}; audits={k:[] for k in SPLITS}
    duplicates_rejected=0
    for i,(split,sid,c) in enumerate(plan,1):
        for _ in range(100):
            latent=random.Random(rng.getrandbits(64));control_rng=random.Random(rng.getrandbits(64));surface_rng=random.Random(rng.getrandbits(64))
            raw,_,a=make_incident(catalogue,sid,c,latent,f"INC_{i:05d}")
            a["before_controls"]={
                "contains_caveat":any(m["act"]=="caveat" for m in a["conversation"]),
                "single_intervention":len(a["interventions"])==1,
            }
            a["controls"]=logical_controls(a,control_rng)
            key=fingerprint(a)
            if key in seen:
                duplicates_rejected+=1
                continue
            seen.add(key);break
        else: raise ValueError(f"Could not generate unique canonical content {sid}/{c}")
        raw.update(surface(a,surface_rng))
        a["split"]=split;a["canonical_sha256"]=key
        targets={k:" ".join(cl["text"] for cl in a["ground_truth"][k]) for k in TARGET_FIELDS}
        rows[split].append({**raw,**targets});audits[split].append(a)
    output_dir.mkdir(parents=True,exist_ok=True)
    report={"seed":seed,"per_family":per_family,"catalogue_sha256":canonical_sha(CATALOGUE),"manifest":manifest,"duplicate_canonical_records_resampled":duplicates_rejected,"splits":{}}
    for split in SPLITS:
        with (output_dir/f"{split}.csv").open("w",encoding="utf-8",newline="") as f:
            w=csv.DictWriter(f,fieldnames=[*RAW_FIELDS,*TARGET_FIELDS]);w.writeheader();w.writerows(rows[split])
        with (output_dir/f"{split}_audit.jsonl").open("w",encoding="utf-8") as f:
            for a in audits[split]:f.write(json.dumps(a,ensure_ascii=False)+"\n")
        report["splits"][split]=summary_for(audits[split],rows[split])
    report["overall"]=summary_for(sum(audits.values(),[]),sum(rows.values(),[]))
    report["cross_split_family_overlap"]=False
    report["exact_canonical_overlap"]=False
    (output_dir/"split_manifest.json").write_text(json.dumps({"seed":seed,"per_family":per_family,"scenario_families":manifest,"catalogue_sha256":report["catalogue_sha256"]},indent=2)+"\n",encoding="utf-8")
    (output_dir/"quality_report.json").write_text(json.dumps(report,indent=2)+"\n",encoding="utf-8")
    # For each family/configuration in *training and validation only*, retain a
    # representative example for human semantic review without examining test targets.
    with (output_dir/"review_samples.csv").open("w",encoding="utf-8",newline="") as f:
        w=csv.DictWriter(f,fieldnames=["split","scenario_id","configuration","root_cause_status","outcome_status","controls",*RAW_FIELDS,*TARGET_FIELDS]);w.writeheader()
        seen_pairs=set()
        for split in ("train","val"):
            by_id={r["incident_id"]:r for r in rows[split]}
            for a in audits[split]:
                keys={(a["scenario_id"],a["configuration"])}
                keys.update((a["scenario_id"],a["configuration"],ctl) for ctl in a["controls"] if ctl!="early_caveat")
                if keys-seen_pairs:
                    seen_pairs.update(keys)
                    w.writerow({**{k:a[k] for k in ("split","scenario_id","configuration","root_cause_status","outcome_status")}, "controls":";".join(a["controls"]),**by_id[a["incident_id"]]})
    print(f"Candidate dataset: "+", ".join(f"{k}={len(rows[k])}" for k in SPLITS)+f". Resampled {duplicates_rejected} exact canonical duplicates.")
    return report


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir",type=Path,default=ROOT/"candidate_data")
    parser.add_argument("--per-family",type=int,default=60)
    parser.add_argument("--seed",type=int,default=42)
    args=parser.parse_args();build(args.output_dir,args.per_family,args.seed)


if __name__=="__main__":
    main()
