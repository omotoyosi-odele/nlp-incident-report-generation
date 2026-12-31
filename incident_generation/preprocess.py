"""Stage 1: parse raw sources into a chronological, source-only incident context.

No inference, causal labels, evidence IDs, target sections or audit sidecars
are used in the shared training/inference input path. Unknown formats fail
explicitly rather than silently dropping source lines.
"""
from __future__ import annotations

import argparse
import csv
from datetime import datetime, timezone
import hashlib
import ipaddress
import json
from pathlib import Path
import re
from collections import Counter

from .generate import ROOT, RAW_FIELDS, TARGET_FIELDS
from .build_dataset import SPLITS

SOURCE_FIELDS=("logs","chat_transcript","commands_executed")
MODEL_COLUMNS=("incident_id","input_text","target_text")
MODEL_PREFIX=(
    "Draft an IT incident report from the recorded evidence. Distinguish confirmed facts "
    "from hypotheses, unsuccessful actions from verified recovery, and recommendations from actions taken. "
    "Use these three headings: Root cause:, Resolution:, Preventive action:."
)
TS=r"\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}(?:\.\d+)?Z"
SYSLOG=re.compile(rf"^(?P<timestamp>{TS}) (?P<host>\S+) (?P<service>[^\s\[]+)\s*\[(?P<level>[^\]]+)\]:? (?P<message>.*)$")
BRACKET=re.compile(rf"^\[(?P<timestamp>{TS})\] \[(?P<level>[^\]]+)\] \[(?P<host>[^\]]+)\] \[(?P<service>[^\]]+)\] (?P<message>.*)$")
# Quoted strings are JSON string literals in the generated logfmt.
JS_STRING=r'"(?:\\.|[^"\\])*"'
LOGFMT=re.compile(rf"^ts=(?P<timestamp>{TS}) host=(?P<host>{JS_STRING}) service=(?P<service>{JS_STRING}) level=(?P<level>\S+) msg=(?P<message>{JS_STRING})$")
CHAT_PLAIN=re.compile(rf"^(?P<timestamp>{TS}) (?:Engineer )?(?P<speaker>[^:]+): (?P<message>.*)$")
CHAT_WROTE=re.compile(rf"^\[(?P<timestamp>{TS})\] (?P<speaker>.+?) wrote: (?P<message>.*)$")
COMMAND=re.compile(rf"^(?P<timestamp>{TS}) (?:Engineer )?(?P<speaker>[^:]+): \$ (?P<command>.*)$")
IP_RE=re.compile(r"(?<![\d.])(?:\d{1,3}\.){3}\d{1,3}(?![\d.])")


def utc(value: str) -> datetime:
    """Accept the explicit UTC ISO timestamps used by these source formats."""
    if not isinstance(value,str) or re.fullmatch(TS,value) is None:
        raise ValueError(f"Unsupported UTC timestamp: {value!r}")
    d=datetime.fromisoformat(value.replace("Z","+00:00"))
    if d.utcoffset()!=timezone.utc.utcoffset(d):
        raise ValueError(f"Not UTC: {value!r}")
    return d


def checked(event: dict, kind: str, index: int) -> dict:
    utc(event["timestamp"])
    if not all(isinstance(v,str) for v in event.values()):
        raise ValueError(f"Non-text value in {kind} record {index}")
    return {"source":kind,"source_index":index,**event}


def parse_logs(text: str) -> list[dict]:
    events=[]
    for i,line in enumerate(text.splitlines(),1):
        if not line.strip():
            raise ValueError(f"Empty log record {i}")
        if line.startswith("{"):
            try:
                obj=json.loads(line)
                fields={k:obj[k] for k in ("timestamp","host","service","level","message")}
            except (ValueError,KeyError,TypeError) as e:
                raise ValueError(f"Malformed JSON log record {i}") from e
            if not isinstance(obj,dict) or set(obj)!=set(fields):
                raise ValueError(f"Unexpected JSON log fields at record {i}; refusing to discard fields")
        else:
            match=SYSLOG.fullmatch(line) or BRACKET.fullmatch(line) or LOGFMT.fullmatch(line)
            if not match:
                raise ValueError(f"Unsupported log format at record {i}: {line!r}")
            fields=match.groupdict()
            if line.startswith("ts="):
                for k in ("host","service","message"):
                    fields[k]=json.loads(fields[k])
        events.append(checked(fields,"log",i))
    if not events: raise ValueError("Missing logs")
    return events


def parse_chat(text: str) -> list[dict]:
    result=[]
    for i,line in enumerate(text.splitlines(),1):
        m=CHAT_PLAIN.fullmatch(line) or CHAT_WROTE.fullmatch(line)
        if not m: raise ValueError(f"Unsupported chat format at record {i}: {line!r}")
        result.append(checked(m.groupdict(),"chat",i))
    if not result: raise ValueError("Missing chat transcript")
    return result


def parse_commands(text: str) -> list[dict]:
    """One command header followed by Output: and zero or more continuation lines."""
    lines=text.splitlines(); result=[]; i=0
    while i<len(lines):
        m=COMMAND.fullmatch(lines[i])
        if not m: raise ValueError(f"Missing command header at line {i+1}")
        fields=m.groupdict();i+=1
        if i>=len(lines) or not lines[i].startswith("Output: "):
            raise ValueError(f"Missing recorded output for command {len(result)+1}")
        output=[lines[i][len("Output: "):]];i+=1
        while i<len(lines) and not COMMAND.fullmatch(lines[i]):
            output.append(lines[i]);i+=1
        fields["output"]="\n".join(output)
        result.append(checked(fields,"command",len(result)+1))
    if not result: raise ValueError("Missing command history")
    return result


def extract_context(raw: dict) -> dict:
    """Shared Stage 1 entry point: access exactly three source columns.

    Host/service entities are directly parsed from the log headers; IP entities
    are lexical IPv4 matches in the sources, not inferred classifications.
    """
    if any(k not in raw or not isinstance(raw[k],str) or not raw[k] for k in SOURCE_FIELDS):
        raise ValueError("All three non-empty raw source fields are required")
    events=parse_logs(raw["logs"])+parse_chat(raw["chat_transcript"])+parse_commands(raw["commands_executed"])
    source_order={"log":0,"chat":1,"command":2}
    events.sort(key=lambda e:(utc(e["timestamp"]),source_order[e["source"]],e["source_index"]))
    counts=Counter(e["source"] for e in events)
    ip_set=set()
    for k in SOURCE_FIELDS:
        for v in IP_RE.findall(raw[k]):
            try: ip_set.add(str(ipaddress.IPv4Address(v)))
            except ipaddress.AddressValueError: pass
    return {
        "first_timestamp":events[0]["timestamp"],
        "events":events,
        "entities":{
            "hosts":sorted({e["host"] for e in events if e["source"]=="log"}),
            "services":sorted({e["service"] for e in events if e["source"]=="log"}),
            "speakers":sorted({e["speaker"] for e in events if e["source"] in {"chat","command"}}),
            "ipv4_addresses":sorted(ip_set),
        },
        "source_counts":dict(counts),
    }


def offset(first: str, now: str) -> str:
    seconds=(utc(now)-utc(first)).total_seconds()
    if seconds < 0: raise ValueError("Out-of-order event in context")
    if not seconds.is_integer():
        return f"+{seconds:g}s"
    seconds=int(seconds)
    minutes,seconds=divmod(seconds,60)
    return f"+{minutes}m"+(f"{seconds}s" if seconds else "")


def context_to_input(context: dict) -> str:
    """Serialize the complete parsed timeline, omitting redundant entity lists.

    No event selection by labels or model targets; UTC anchor and relative
    times retain chronology, including sub-minute and multi-day intervals.
    """
    anchor=context["first_timestamp"]
    lines=[MODEL_PREFIX,"Timeline (relative to "+anchor+"):"]
    for e in context["events"]:
        time=offset(anchor,e["timestamp"])
        if e["source"]=="log":
            lines.append(f"{time} LOG {e['host']} {e['service']} {e['level']}: {e['message']}")
        elif e["source"]=="chat":
            lines.append(f"{time} CHAT {e['speaker']}: {e['message']}")
        elif e["source"]=="command":
            lines.append(f"{time} CMD {e['speaker']}: {e['command']}\nOUTPUT: {e['output']}")
        else: raise ValueError("Unknown source type")
    return "\n".join(lines)


def make_model_input(raw: dict) -> str:
    """Public inference path: raw sources -> Stage 1 -> Stage 2 input."""
    return context_to_input(extract_context(raw))


def target_text(row: dict) -> str:
    # A separate function: never called from the shared input path.
    return "\n".join(f"{label}: {row[key]}" for key,label in (
        ("root_cause","Root cause"),("resolution","Resolution"),("preventive_action","Preventive action"),
    ))


def sha_value(value: str) -> str:
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def length_summary(values: list[int]) -> dict:
    ordered=sorted(values)
    if not ordered: raise ValueError("Empty length list")
    import math
    return {"min":ordered[0],"median":ordered[math.ceil(.5*len(ordered))-1],
            "p95":ordered[math.ceil(.95*len(ordered))-1],"p99":ordered[math.ceil(.99*len(ordered))-1],
            "max":ordered[-1]}


def build_model_ready(input_dir: Path, output_dir: Path) -> dict:
    """Retain split boundaries; sidecars are not opened by this function."""
    if output_dir.resolve()==input_dir.resolve():
        raise ValueError("Model-ready output must be separate from raw candidate data")
    manifest=json.loads((input_dir/"split_manifest.json").read_text(encoding="utf-8"))
    families=manifest["scenario_families"]
    if set(families)!=set(SPLITS):
        raise ValueError("Invalid scenario-family partitions")
    all_families=[sid for f in families.values() for sid in f]
    if len(set(all_families))!=len(all_families):
        raise ValueError("Scenario family overlaps across partitions")
    report={"source_fields":list(SOURCE_FIELDS),"model_columns":list(MODEL_COLUMNS),
            "seed":manifest["seed"],"splits":{},"split_manifest":manifest}
    ids=set(); seen_inputs=set(); all_prepared={}
    for split in SPLITS:
        infile=input_dir/f"{split}.csv"
        with infile.open(newline="",encoding="utf-8") as f:
            reader=csv.DictReader(f)
            if set(reader.fieldnames or [])!=set(RAW_FIELDS)|set(TARGET_FIELDS):
                raise ValueError(f"Unexpected raw CSV schema in {split}")
            rows=list(reader)
        if len(rows)!=len(families[split])*manifest["per_family"]:
            raise ValueError(f"Incorrect row count in {split}")
        prepared=[]; contexts=[]; event_counts=Counter();input_lengths=[]; target_lengths=[]
        for row in rows:
            ident=row["incident_id"]
            if not ident or ident in ids: raise ValueError(f"Duplicate/missing incident ID: {ident!r}")
            ids.add(ident)
            if any(not isinstance(row[k],str) or not row[k].strip() for k in TARGET_FIELDS):
                raise ValueError(f"Missing target section: {ident}")
            try: context=extract_context(row)
            except ValueError as e: raise ValueError(f"Stage 1 failed for {ident}: {e}") from e
            model_input=context_to_input(context);reference=target_text(row)
            key=sha_value(model_input)
            if key in seen_inputs: raise ValueError(f"Exact duplicate normalized model input: {ident}")
            seen_inputs.add(key)
            prepared.append({"incident_id":ident,"input_text":model_input,"target_text":reference})
            contexts.append({"incident_id":ident,**context})
            event_counts.update(context["source_counts"])
            input_lengths.append(len(model_input.split())); target_lengths.append(len(reference.split()))
        all_prepared[split]=(prepared,contexts)
        report["splits"][split]={
            "rows":len(prepared),"events":dict(event_counts),
            "input_words":length_summary(input_lengths),"target_words":length_summary(target_lengths),
            "raw_csv_sha256":hashlib.sha256(infile.read_bytes()).hexdigest(),
        }
    report["distinct_model_inputs"]=len(seen_inputs)
    report["cross_split_input_overlap"]=False
    output_dir.mkdir(parents=True,exist_ok=True)
    for split,(prepared,contexts) in all_prepared.items():
        with (output_dir/f"{split}.csv").open("w",encoding="utf-8",newline="") as f:
            w=csv.DictWriter(f,fieldnames=MODEL_COLUMNS);w.writeheader();w.writerows(prepared)
        with (output_dir/f"{split}_context.jsonl").open("w",encoding="utf-8") as f:
            for context in contexts:f.write(json.dumps(context,ensure_ascii=False)+"\n")
        report["splits"][split]["model_ready_csv_sha256"]=hashlib.sha256((output_dir/f"{split}.csv").read_bytes()).hexdigest()
    (output_dir/"preprocessing_report.json").write_text(json.dumps(report,indent=2)+"\n",encoding="utf-8")
    print("Stage 1:",", ".join(f"{s}={report['splits'][s]['rows']}" for s in SPLITS))
    print(f"Distinct serialized model inputs: {len(seen_inputs)}; no records silently dropped.")
    return report


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--input-dir",type=Path,default=ROOT/"candidate_data")
    p.add_argument("--output-dir",type=Path,default=ROOT/"model_ready")
    args=p.parse_args()
    build_model_ready(args.input_dir,args.output_dir)


if __name__=="__main__":main()
