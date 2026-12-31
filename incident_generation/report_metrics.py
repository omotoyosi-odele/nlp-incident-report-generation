"""Report-level and section-level lexical/format metrics, not factuality scores."""
from __future__ import annotations
import re
from collections import defaultdict

HEADINGS=("root cause","resolution","preventive action")
HEADING=re.compile(r"\b(root cause|resolution|preventive action)\s*(?:\*\*)?\s*:\s*(?:\*\*)?",re.I)


def parse_sections(text: str) -> tuple[dict[str,str],bool]:
    # T5 decoding can collapse newlines; do not require one heading per line.
    matches=list(HEADING.finditer(text))
    sections={}
    for i,m in enumerate(matches):
        key=m.group(1).lower()
        end=matches[i+1].start() if i+1<len(matches) else len(text)
        content=text[m.end():end].strip().strip("*").strip()
        if key not in sections: sections[key]=content
    complete=(
        tuple(m.group(1).lower() for m in matches)==HEADINGS
        and all(sections.get(k,"").strip() for k in HEADINGS)
    )
    return sections,complete


def rouge_scorer():
    try:
        from rouge_score import rouge_scorer as module
    except ImportError as e:
        raise SystemExit("Install rouge-score from requirements-training.txt.") from e
    return module.RougeScorer(["rouge1","rouge2","rougeL"],use_stemmer=True)


def score_pair(reference: str,prediction: str,scorer) -> dict:
    scores=scorer.score(reference,prediction)
    ref,_=parse_sections(reference);pred,complete=parse_sections(prediction)
    result={k:float(scores[k].fmeasure) for k in ("rouge1","rouge2","rougeL")}
    for section in HEADINGS:
        key=section.replace(" ","_")+"_rougeL"
        result[key]=float(scorer.score(ref[section],pred[section])["rougeL"].fmeasure) if ref.get(section) and pred.get(section) else 0.0
    result["complete_sections"]=float(complete)
    result["nonempty"]=float(bool(prediction.strip()))
    return result


def aggregate(rows: list[dict]) -> dict:
    if not rows: raise ValueError("No predictions to score")
    keys=tuple(rows[0]["metrics"])
    return {"rows":len(rows),**{k:sum(r["metrics"][k] for r in rows)/len(rows) for k in keys}}


def by_family(rows: list[dict],metadata: dict) -> dict:
    groups=defaultdict(list)
    for r in rows:
        groups[metadata[r["incident_id"]]["scenario_id"]].append(r)
    return {family:aggregate(group) for family,group in sorted(groups.items())}


def family_macro(groups: dict) -> dict:
    if not groups:raise ValueError("No scenario families")
    keys=[k for k in next(iter(groups.values())) if k!="rows"]
    return {"families":len(groups),**{k:sum(g[k] for g in groups.values())/len(groups) for k in keys}}
