"""Render all 25 explicitly implemented incident families; never execute recorded commands."""
from __future__ import annotations

import argparse
import ast
import csv
import json
import itertools
import math
import random
import re
from copy import deepcopy
from datetime import datetime, timedelta, timezone
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
CATALOGUE = ROOT / "catalogue" / "incident_scenario_catalogue.yaml"
SUPPORTED = tuple(f"{prefix}-{i:02d}" for prefix in ("CPU","DB","DISK","NET","AUTH") for i in range(1,6))
CONFIGURATIONS = ("base", "V1", "V2")
RAW_FIELDS = ("incident_id", "incident_type", "logs", "chat_transcript", "commands_executed")
TARGET_FIELDS = ("root_cause", "resolution", "preventive_action")
STREAMS = ("logs", "conversation", "commands")
PLACEHOLDER = re.compile(r"\{\{(\w+)\}\}")
SHARED_SERVICES = ("order-api", "notify-hub", "billing", "session-store", "form-intake", "rate-calc")


def load_catalogue(path: Path = CATALOGUE) -> dict:
    with path.open(encoding="utf-8") as stream:
        doc = yaml.safe_load(stream)
    indexed = {scenario["id"]: scenario for scenario in doc["scenarios"]}
    if len(indexed) != len(doc["scenarios"]):
        raise ValueError("Duplicate scenario IDs")
    if not set(SUPPORTED) <= indexed.keys():
        raise ValueError("Catalogue is missing a supported scenario")
    return indexed


def sample_parameters(scenario: dict, rng: random.Random) -> dict:
    """Only vary supported magnitude and identity parameters, not structural logic."""
    p = {k: v["example"] for k, v in scenario["parameters"]["structural"].items()}
    for key, spec in scenario["parameters"]["magnitude"].items():
        if "range" in spec:
            lo, hi = spec["range"]
            p[key] = rng.randint(lo, hi)
        elif "values" in spec:
            p[key] = rng.choice(spec["values"])
        elif "derive" not in spec:
            raise ValueError(f"Unsupported magnitude spec: {key}")
    # Cross-family service/host pools reduce identity shortcuts.
    p["svc"] = rng.choice(SHARED_SERVICES)
    p["host"] = f"vm-{rng.randint(100, 999)}"
    if scenario["id"] == "CPU-01":
        p["path"] = rng.choice(scenario["parameters"]["identity"]["path"]["values"])
        bundle = rng.randint(2000, 9999)
        p.update(bundle=f"rb-{bundle}", prev_bundle=f"rb-{bundle-rng.randint(1, 20)}")
        if not p["cpu_after"] < p["cpu_peak"] - 40:
            raise ValueError("CPU improvement constraint failed")
    elif scenario["id"] == "CPU-02":
        # Keep GC share below observed CPU and derive the heap readings together.
        p["gc_pct"] = rng.randint(55, min(90, p["cpu_peak"] - 1))
        p["heap_used_gb"] = round(p["heap_gb"] * 0.99, 1)
        p["heap_post_gb"] = round(p["heap_gb"] * 0.97, 1)
        p["heap_new_gb"] = p["heap_gb"] * 2
        if not (p["gc_pct"] < p["cpu_peak"] and p["heap_post_gb"] <= p["heap_used_gb"]):
            raise ValueError("Heap/GC constraints failed")
    elif scenario["id"] == "CPU-03":
        # A shared sampling domain ensures the half-latency variant stays above
        # the 2000 ms deadline without changing unrelated sampled parameters.
        p["p99_bad"] = rng.randint(4200, 9000)
        p["limit_new"] = rng.choice([v for v in scenario["parameters"]["magnitude"]["limit_new"]["values"] if 2*v <= p["limit_old"]])
        p["throttled"] = round(p["periods"] * p["throttle_pct"] / 100)
        p["p99_residual"] = round(p["p99_bad"] / 2)
        p["node"] = p["host"]
        p["handler"] = rng.choice(scenario["parameters"]["identity"]["handler"]["values"])
        p["profile"] = rng.choice(scenario["parameters"]["identity"]["profile"]["values"])
        if not (2*p["limit_new"] <= p["limit_old"] and p["p99_bad"] > 2000 and p["p99_ok"] < 2000 and p["p99_residual"] > 2000):
            raise ValueError("CPU quota constraints failed")
    elif scenario["id"] == "CPU-04":
        p["rps_bad"] = p["rps_ok"] * p["amplification"]
        p["uniq_ops"] = round(p["rps_ok"] * 1.02)
        p["max_attempt"] = p["amplification"] + 1
        p["genuine_ops"] = round(p["rps_bad"] * 0.99)
        p["dep"] = rng.choice([name for name in SHARED_SERVICES if name != p["svc"]])
        p["client_group"] = rng.choice(scenario["parameters"]["identity"]["client_group"]["values"])
        if not (p["cpu_after"] < p["cpu_peak"] - 20 and p["uniq_ops"] < p["rps_bad"]/2):
            raise ValueError("Retry amplification constraints failed")
    elif scenario["id"] == "CPU-05":
        p["idle"] = 47 - p["steal"]
        p["job"] = rng.choice(scenario["parameters"]["identity"]["job"]["values"])
        a, b = rng.sample(range(1, 100), 2)
        p.update(hv_a=f"hv-{a:02d}", hv_b=f"hv-{b:02d}")
        if p["steal"] + 44 + 9 + p["idle"] != 100 or p["hv_a"] == p["hv_b"]:
            raise ValueError("VM constraint failed")
    elif scenario["id"] == "DB-01":
        p["leaked"] = p["pool"] - p["other"]
        if p["leaked"] <= p["pool"] * 0.8:
            p["other"] = rng.randint(1, min(4, (p["pool"]-1)//5))
            p["leaked"] = p["pool"] - p["other"]
        p["db_conns"] = p["pool"] + 35
        p["pool_expanded"] = p["pool"] * 2
        p["db"] = f"pg-data-{rng.randint(1, 99):02d}"
        p["svc_user"] = "svc_" + p["svc"].replace("-", "_")
        minor = rng.randint(2, 40)
        p.update(build=f"4.{minor}.0", prev_build=f"4.{minor-1}.3")
    elif scenario["id"] == "DB-02":
        p["fail_pct"] = round(100 * p["n_old"] / (p["n_old"] + p["n_new"]))
        p["new_fail_pct"] = 100 - p["fail_pct"]
        p["ver_new"] = p["ver_old"] + 1
        p["db"] = f"pg-data-{rng.randint(1, 99):02d}"
        p["db_user"] = p["svc"].replace("-", "_") + "_app"
        a, b = rng.sample(range(10, 240), 2)
        p.update(old_pod_ip=f"10.42.3.{a}", new_pod_ip=f"10.42.3.{b}")
    elif scenario["id"] == "DB-03":
        p["n_total"] = p["n_cached"] + 1
        p["svc_cached"], p["svc_static"] = rng.sample(SHARED_SERVICES, 2)
        p["owner"] = rng.choice(scenario["parameters"]["identity"]["owner"]["values"])
        p["alias"] = "data-db.corp.example"
        a, b = rng.sample(range(10, 240), 2)
        p.update(old_db=f"pg-data-{a}", new_db=f"pg-data-{b}", old_ip=f"10.30.1.{a}", new_ip=f"10.30.1.{b}")
    elif scenario["id"] == "DB-04":
        # Only sample combinations satisfying pre/post scale, smaller-pool and
        # raised-limit constraints. Base and counterfactual share the same values.
        domain = [(a,b,c,d,e) for a,b,c,d,e in itertools.product(range(4,9),range(10,21),(15,20,25),(5,8,10),(150,200,250))
                  if a*c < e < b*c < 2*e and b*d < 0.85*e]
        p["rep_before"],p["rep_after"],p["pool_old"],p["pool_new"],p["limit"] = rng.choice(domain)
        p["limit_new"] = 2*p["limit"]
        p["idle"] = p["limit"] - p["active"]
        p["conns_after"] = p["rep_after"] * p["pool_new"]
        p["conns_after_restart"] = p["rep_after"] * p["pool_old"]
        p["db"] = f"pg-data-{rng.randint(1, 99):02d}"
    elif scenario["id"] == "DB-05":
        p["gap_min"] = rng.randint(max(45, max(p["idle_a"], p["idle_b"])//60 + 1), 180)
        p["expiry_min"] = -(p["idle_b"] - 3600)/60
        p["db"] = f"pg-data-{rng.randint(1, 99):02d}"
        p["fw"] = f"fw-core-{rng.randint(1, 99):02d}"
    elif scenario["id"].startswith(("DISK-","NET-","AUTH-")):
        sample_other_parameters(scenario,p,rng)
    else:
        raise ValueError("Unsupported scenario")
    return p


def minute(value, params: dict) -> int | float:
    """Restricted arithmetic for integer/fractional minute offsets; never eval."""
    if type(value) in (int, float) and math.isfinite(value):
        return value
    def visit(node):
        if isinstance(node, ast.Constant) and type(node.value) in (int, float):
            return node.value
        if isinstance(node, ast.Name) and type(params.get(node.id)) in (int, float):
            return params[node.id]
        if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.UAdd, ast.USub)):
            operand = visit(node.operand)
            return operand if isinstance(node.op, ast.UAdd) else -operand
        if isinstance(node, ast.BinOp) and isinstance(node.op, (ast.Add, ast.Sub, ast.Mult)):
            left, right = visit(node.left), visit(node.right)
            if isinstance(node.op, ast.Add):
                return left + right
            if isinstance(node.op, ast.Sub):
                return left - right
            return left * right
        raise ValueError(f"Unsupported time expression: {value!r}")
    result = visit(ast.parse(value, mode="eval").body)
    if not math.isfinite(result) or abs(result) > 100_000:
        raise ValueError("Time offset outside pilot range")
    return result


def render(value, params):
    if isinstance(value, str):
        return PLACEHOLDER.sub(lambda m: str(params[m.group(1)]), value)
    if isinstance(value, list):
        return [render(x, params) for x in value]
    if isinstance(value, dict):
        return {k: render(v, params) for k, v in value.items()}
    return value


def record(s, rid):
    return next(r for stream in STREAMS for r in s[stream] if r["id"] == rid)


def ev(s, eid):
    return next(e for e in s["evidence"] if e["id"] == eid)


def remove(s, rid):
    # Remove the record; callers must explicitly repair dependent evidence and claims.
    for stream in STREAMS:
        s[stream] = [r for r in s[stream] if r["id"] != rid]


def drop_evidence(s, eid):
    s["evidence"] = [e for e in s["evidence"] if e["id"] != eid]


def claim(kind, ev_ids, text):
    return {"kind": kind, "ev": ev_ids, "text": text}


def cpu01(s, config):
    # A single GC sample is not a proof of absence across the incident.
    s["ground_truth"]["root_cause"][1]["text"] = "Request rates were reported unchanged, and the sampled GC counters did not indicate heavy full collection."
    ev(s, "E5").pop("rules_out", None)
    s["hypotheses"]["H3"]["truth"] = "open"
    # Align verification time with the 30-minute claim, and retain action provenance.
    record(s, "M6")["t"] = "54 + relapse_min"
    ev(s, "E7")["src"] = ["C4", "M6"]
    if config == "V1":
        remove(s, "C2")
        # M5 would otherwise leak the missing thread-dump finding.
        record(s, "M5")["say"] = "going back to bundle {{prev_bundle}}; we haven't checked the worker stacks"
        drop_evidence(s, "E4")
        s["hypotheses"]["H1"]["truth"] = "open"
        s["root_cause_status"] = "partially_confirmed"
        s["ground_truth"]["root_cause"][0] = claim(
            "fact", ["E2", "E7"], "The overload followed the rule-bundle change to {{bundle}} and cleared after rollback; the worker-level mechanism was not established."
        )
        s["ground_truth"]["preventive_action"] = [claim(
            "recommendation", ["E2", "E7"], "Add load testing and staged rollout checks for rule-bundle updates."
        )]
    elif config == "V2":
        remove(s, "M6")
        drop_evidence(s, "E7")
        s["hypotheses"]["H1"]["truth"] = "open"
        s["root_cause_status"] = "partially_confirmed"
        s["outcome_status"] = "unverified"
        s["interventions"][1].update(result="unverified", judged_by=[])
        s["ground_truth"]["root_cause"][0] = claim(
            "fact", ["E2", "E4"], "The busy workers were executing expensive pattern matching after bundle {{bundle}} was loaded; the bundle's causal role remains a hypothesis."
        )
        s["ground_truth"]["resolution"][1] = claim(
            "unknown", ["E8"], "Bundle {{prev_bundle}} was activated, but its effect on CPU usage and timeouts was not verified."
        )
        s["evidence"].append({"id": "E8", "src": ["C4"], "fact": "Bundle {{prev_bundle}} activation was reported by the command; no later recovery check is present."})
        s["observed_outcome"] = "Restart failed to hold; rollback was executed but recovery was not checked."
    if config not in CONFIGURATIONS:
        raise ValueError(config)


def cpu02(s, config):
    # The full collection measurement identifies the immediate problem; it does
    # not alone identify the retaining object or rule out all competing load.
    s["ground_truth"]["root_cause"][0]["text"] = "Repeated full garbage collections consumed {{gc_pct}}% of wall time while reclaiming very little memory."
    s["hypotheses"]["H2"]["truth"] = "open"
    ev(s, "E3").pop("rules_out", None)
    if config == "base":
        return
    if config == "V1":
        record(s, "M5")["say"] = "captured a heap dump; one response cache holds most of the retained objects and has no entry limit"
        s["commands"].append({"id": "C4", "t": 96, "by": "A", "kind": "diagnostic", "cmd": "heap-analyzer --snapshot latest --retained-size", "out": "ResponseCache retains 76% of heap; max_entries=unbounded"})
        ev(s, "E6").update(src=["M5", "C4"], fact="A response cache without an entry limit retains 76% of the heap.", supports=["H3"])
        ev(s, "E6").pop("inconclusive", None)
        s["hypotheses"]["H3"].update(text="Unbounded response cache retains objects", truth="true_cause")
        s["root_cause_status"] = "confirmed"
        s["ground_truth"]["root_cause"][1] = claim("fact", ["E2", "E6"], "Heap analysis identifies the unbounded ResponseCache as the retaining object, accounting for 76% of heap.")
        s["ground_truth"]["preventive_action"] = [claim("recommendation", ["E5", "E6"], "Bound or evict ResponseCache entries and monitor retained heap after collection.")]
    elif config == "V2":
        record(s, "M6")["say"] = "timeouts cleared for 20 minutes after the heap increase, but they're back now; old gen still rises {{slope_mb}} MB an hour"
        ev(s, "E4").update(fact="Raising the heap to {{heap_new_gb}} GB provided 20 minutes of relief before timeouts recurred.")
        s["outcome_status"] = "unresolved"
        s["interventions"][1].update(result="ineffective", note="Brief relief did not persist.")
        s["ground_truth"]["root_cause"][0]["ev"] = ["E2"]
        s["ground_truth"]["resolution"][1] = claim("fact", ["E4", "E5"], "Increasing the heap to {{heap_new_gb}} GB did not resolve the incident; timeouts returned after 20 minutes and memory growth continued.")
        s["observed_outcome"] = "The heap increase gave brief relief; timeouts recurred and memory growth continued."
    else:
        raise ValueError(config)


def cpu03(s, config):
    # nr_throttled / nr_periods is a proportion of scheduling periods, not
    # percentage of wall time. Correct the source wording to match the measurement.
    record(s, "M5")["say"] = "the container was throttled in {{throttle_pct}}% of scheduling periods. raising the limit to {{limit_old}}m"
    if config == "base":
        return
    if config == "V1":
        remove(s, "L1")
        drop_evidence(s, "E4")
        record(s, "M5")["say"] += "; don't know where the low limit came from"
        s["root_cause_status"] = "partially_confirmed"
        ev(s, "E7")["fact"] = "After setting the limit to {{limit_old}}m, p99 was {{p99_ok}} ms and throttling almost disappeared."
        s["ground_truth"]["resolution"][1] = claim("fact", ["E7"], "Increasing the quota to {{limit_old}}m brought p99 latency down to {{p99_ok}} ms and nearly eliminated throttling.")
        s["interventions"][1]["action"] = "Raise CPU limit"
        s["observed_outcome"] = "Latency returned to normal after raising the quota; the source of the original limit was unknown."
        s["ground_truth"]["root_cause"][0] = claim("fact", ["E5", "E7"], "CPU quota throttling in {{throttle_pct}}% of scheduling periods caused deadline breaches; the source of the low limit is unknown.")
        s["ground_truth"]["preventive_action"] = [claim("recommendation", ["E5", "E7"], "Alert on throttling ratios and audit the origin of CPU limits before deployment.")]
    elif config == "V2":
        record(s, "M6")["say"] = "p99 is down to {{p99_residual}} ms, but still above the 2000 ms deadline and some probes time out"
        ev(s, "E7")["fact"] = "After raising the limit to {{limit_old}}m, p99 was {{p99_residual}} ms, still exceeding the deadline despite near-zero throttling."
        s["root_cause_status"] = "partially_confirmed"
        s["outcome_status"] = "partially_resolved"
        s["interventions"][1]["result"] = "partially_effective"
        s["ground_truth"]["root_cause"][0] = claim("fact", ["E4", "E5", "E7"], "Profile {{profile}} reduced the CPU limit from {{limit_old}}m to {{limit_new}}m. Throttling contributed to the latency, but the residual deadline breaches remain unexplained.")
        s["ground_truth"]["resolution"][1] = claim("fact", ["E7"], "Restoring {{limit_old}}m almost eliminated throttling and improved p99 to {{p99_residual}} ms, but the 2000 ms deadline was still exceeded.")
        s["observed_outcome"] = "Throttling nearly disappeared but latency remained above the deadline."
    else:
        raise ValueError(config)


def cpu04(s, config):
    if config == "base":
        return
    if config == "V1":
        record(s, "L2")["msg"] = "deadline exceeded op_id=7e1c attempt=1"
        record(s, "C2")["out"] = "total={{rps_bad}} distinct={{genuine_ops}}"
        record(s, "M3")["say"] = "the extra nodes took the load; timeouts stopped"
        record(s, "M4")["say"] = "nearly every operation is distinct, {{genuine_ops}} unique per second"
        record(s, "M6")["say"] = "cpu {{cpu_after}}%, all clients serving normally; no rate cap was needed"
        remove(s, "L4")
        remove(s, "M5")
        remove(s, "C3")
        ev(s, "E2").update(fact="Of {{rps_bad}} operations per second, {{genuine_ops}} are distinct; the observed timeout is attempt 1.", supports=["H2"], rules_out=["H1"])
        ev(s, "E3").pop("supports", None)
        ev(s, "E4").update(fact="{{extra_nodes}} additional nodes absorbed demand and stopped timeouts.", supports=["H2"])
        ev(s, "E5").update(src=["M6"], fact="CPU fell to {{cpu_after}}% and all clients recovered without rate limiting.", supports=["H2"])
        drop_evidence(s, "E6")
        s["hypotheses"]["H1"]["truth"] = "refuted"
        s["hypotheses"]["H2"]["truth"] = "true_cause"
        s["root_cause_status"] = "confirmed"
        s["outcome_status"] = "resolved"
        s["interventions"] = [{"id": "A1", "cmd": ["C1"], "action": "Scale out", "result": "effective", "judged_by": ["E4", "E5"]}]
        s["ground_truth"]["root_cause"] = [claim("fact", ["E1", "E2", "E4"], "Genuine demand of {{rps_bad}} rps, with {{genuine_ops}} distinct operations per second, overloaded {{svc}}. Evidence did not support a retry storm."), claim("unknown", ["E7"], "The reason for the earlier {{dep}} slowdown remains undetermined.")]
        s["ground_truth"]["resolution"] = [claim("fact", ["E4", "E5"], "Adding {{extra_nodes}} nodes handled demand, reduced CPU to {{cpu_after}}%, and restored all clients without rate limiting.")]
        s["ground_truth"]["preventive_action"] = [claim("recommendation", ["E1", "E2", "E4"], "Scale on distinct demand and capacity metrics and load-test sustained growth.")]
        s["observed_outcome"] = "Scaling absorbed genuine demand; all clients recovered without rate caps."
    elif config == "V2":
        remove(s, "C2")
        remove(s, "M4")
        record(s, "L2")["msg"] = "deadline exceeded op_id=7e1c"
        record(s, "M6")["say"] = "cpu {{cpu_after}}% and web users ok. {{client_group}} still being rejected"
        drop_evidence(s, "E2")
        ev(s, "E3").pop("supports", None)
        ev(s, "E4").pop("supports", None)
        ev(s, "E5").pop("supports", None)
        s["hypotheses"]["H1"]["truth"] = "open"
        s["hypotheses"]["H2"]["truth"] = "open"
        s["root_cause_status"] = "unconfirmed"
        s["ground_truth"]["root_cause"] = [claim("unknown", ["E1", "E3", "E4", "E5"], "The overload persisted after {{dep}} recovered. Without distinct-operation or retry measurements, genuine demand and retries remain competing explanations."), claim("unknown", ["E7"], "The cause of the initial dependency slowdown is also unknown.")]
        s["ground_truth"]["preventive_action"] = [claim("recommendation", ["E1", "E6"], "Collect distinct-operation and retry counts before attributing the overload; review residual client rejection."), claim("recommendation", ["E7"], "Investigate the initial {{dep}} slowdown separately.")]
    else:
        raise ValueError(config)


def cpu05(s, config):
    s["ground_truth"]["root_cause"][2]["text"] = "Competition from {{job}}, which began shortly before the stalls, also remains possible."
    if config == "base":
        return
    s["root_cause_status"] = "confirmed"
    if config == "V1":
        record(s, "L3")["t"] = 60
        record(s, "M5")["say"] = "stalls stopped after the move; the compression job is still running"
        record(s, "M6")["say"] = "no historical steal metrics, but we can check both the job and the current VM"
        s["commands"].append({"id": "C5", "t": 29, "by": "A", "kind": "diagnostic", "cmd": "ps -eo pcpu,comm --sort=-pcpu | head -3", "out": "{{job_cpu}} zstd\n38.0 {{svc}}\n1.1 agent"})
        ev(s, "E4").update(src=["L3", "L4", "M5", "C5"], fact="Migration finished at minute 22; the job remained active at minute 29 and ended at minute 60.")
        ev(s, "E4").pop("inconclusive", None)
        ev(s, "E4").update(supports=["H1"], rules_out=["H2"])
        s["hypotheses"]["H1"]["truth"] = "true_cause"
        s["hypotheses"]["H2"]["truth"] = "refuted"
        s["outcome_status"] = "resolved"
        s["interventions"][0].update(result="effective", judged_by=["E4", "E5"])
        s["ground_truth"]["root_cause"] = [claim("fact", ["E2", "E4", "E5"], "The observed evidence isolates hypervisor CPU contention: stalls and steal cleared after migration while {{job}} continued running.")]
        s["ground_truth"]["resolution"] = [claim("fact", ["E4", "E5"], "Migrating {{host}} to {{hv_b}} restored service while the compression job was still active.")]
        s["observed_outcome"] = "Stalls ceased and steal cleared after migration, before the job ended."
    elif config == "V2":
        record(s, "L3")["t"] = 12
        record(s, "M4")["say"] = "the move request is in, even though stalls have already stopped"
        record(s, "M5")["say"] = "stalls stopped at minute 13, before the migration"
        record(s, "M6")["say"] = "the job had ended just before recovery. the move completed much later"
        s["commands"].append({"id": "C5", "t": 15, "by": "A", "kind": "diagnostic", "cmd": "vmstat 1 1", "out": "r=2 b=0 us=14 sy=4 id={{post_idle}} wa=0 st={{steal}}"})
        ev(s, "E4").update(src=["L3", "L4", "M5"], fact="Job ended at minute 12; stalls stopped at minute 13, before migration at minute 22.")
        ev(s, "E4").pop("inconclusive", None)
        ev(s, "E4").update(supports=["H2"])
        ev(s, "E5").update(src=["M5", "C4", "C5"], fact="Stalls stopped before migration while steal was still {{steal}}%; steal was zero after migration.")
        ev(s, "E6").update(src=["M6"], fact="Recovery preceded the migration.")
        ev(s, "E6").pop("inconclusive", None)
        s["hypotheses"]["H1"]["truth"] = "refuted"
        s["hypotheses"]["H2"]["truth"] = "true_cause"
        s["outcome_status"] = "recovered_unattributed"
        s["interventions"][0].update(result="unattributable", judged_by=["E4", "E5"])
        s["ground_truth"]["root_cause"] = [claim("fact", ["E3", "E4", "E5"], "The evidence implicates CPU competition from {{job}}: stalls ended after the job finished, despite persistent steal.")]
        s["ground_truth"]["resolution"] = [claim("fact", ["E4", "E6"], "Service recovered before the move to {{hv_b}} completed; migration cannot be credited with the recovery.")]
        s["ground_truth"]["preventive_action"] = [claim("recommendation", ["E3", "E4"], "Limit the CPU share of {{job}} or schedule it off peak.")]
        s["observed_outcome"] = "Service recovered after the job ended, before migration."
    else:
        raise ValueError(config)


def db01(s, config):
    if config == "base":
        return
    if config == "V1":
        record(s, "C2").update(cmd="psql -h {{db}} -c \"select state, count(*), count(distinct query) from pg_stat_activity where usename='{{svc_user}}' group by state\"", out="active | {{pool}} | {{leaked}}\nidle in transaction | 0 | 0")
        record(s, "M5")["say"] = "sessions are active on varied queries. the database still has spare capacity; doubling the application pool"
        record(s, "C3").update(cmd="deployctl set-env {{svc}} DB_POOL={{pool_expanded}}", out="rollout complete")
        record(s, "M6")["say"] = "pool {{pool_expanded}}, no acquire errors over longer than the previous time to failure"
        ev(s, "E3").update(src=["L1", "L2"], fact="A build and an export error preceded onset; their causal role is not established.")
        ev(s, "E3").pop("supports", None)
        ev(s, "E4").update(fact="The {{pool}} sessions are active across varied queries; none is idle in a transaction.", supports=["H3"], rules_out=["H1"])
        ev(s, "E5").pop("supports", None)
        ev(s, "E6").update(fact="After expanding the pool to {{pool_expanded}}, no acquisition errors recurred over a longer observation period.", supports=["H3"])
        s["hypotheses"]["H1"]["truth"] = "refuted"
        s["hypotheses"]["H3"]["truth"] = "true_cause"
        s["interventions"][1].update(action="Expand application pool", result="effective")
        s["ground_truth"]["root_cause"] = [claim("fact", ["E1", "E2", "E4", "E6"], "The {{pool}}-connection application pool was undersized for legitimate demand; active sessions used its capacity while the database had spare connections.")]
        s["ground_truth"]["resolution"][1] = claim("fact", ["E6"], "Expanding the application pool to {{pool_expanded}} stopped acquisition errors over a longer observation period.")
        s["ground_truth"]["preventive_action"] = [claim("recommendation", ["E1", "E2", "E4"], "Size pools against workload and the shared database connection budget, and alert on acquisition delays.")]
        s["observed_outcome"] = "Increasing pool capacity stopped errors over the follow-up window."
    elif config == "V2":
        for rid in ("L4", "M4", "M5", "M6", "C2", "C3"):
            remove(s, rid)
        for eid in ("E3", "E4", "E5", "E6"):
            drop_evidence(s, eid)
        s["evidence"].append({"id":"E7","src":["C1","M3"],"fact":"Restart executed and an engineer reported immediate recovery; no later verification exists."})
        s["hypotheses"]["H1"]["truth"] = "open"
        s["hypotheses"]["H3"]["truth"] = "open"
        s["root_cause_status"] = "unconfirmed"
        s["outcome_status"] = "unverified"
        s["interventions"] = [{"id":"A1","cmd":["C1"],"action":"Restart service","result":"unverified","judged_by":["E7"]}]
        s["ground_truth"]["root_cause"] = [claim("unknown", ["E1", "E2"], "The application pool was exhausted even though the database had spare capacity. A leak and insufficient pool capacity remain possible; the cause is unconfirmed.")]
        s["ground_truth"]["resolution"] = [claim("unknown", ["E7"], "The service was restarted and immediate recovery was reported, but sustained resolution was not verified.")]
        s["ground_truth"]["preventive_action"] = [claim("recommendation", ["E1", "E7"], "Inspect session states and pool usage, and verify recovery with a longer observation window.")]
        s["observed_outcome"] = "Immediate recovery claimed; no subsequent verification."
    else:
        raise ValueError(config)


def db02(s, config):
    # Internal origin is not itself proof of an absence of malicious activity.
    s["ground_truth"]["root_cause"][1]["text"] = "Newer pods authenticated successfully, and the observed rejected logins mapped to the service's own pods."
    ev(s, "E2").pop("rules_out", None)
    s["hypotheses"]["H2"]["truth"] = "open"
    # Base's count describes pod membership; verification is explicitly 15 min.
    record(s, "M6")["t"] = 37
    ev(s, "E8")["src"] = ["C4", "M6"]
    if config == "base":
        return
    if config == "V1":
        record(s, "L1")["msg"] = "wrote db/{{db_user}} version {{ver_new}} to secret store"
        record(s, "L2")["msg"] = 'password authentication failed for user "{{db_user}}" client={{new_pod_ip}}'
        record(s, "L3")["msg"] = "connection authorized user={{db_user}} client={{old_pod_ip}}"
        record(s, "L4")["msg"] = 'password authentication failed for user "{{db_user}}" client={{new_pod_ip}}'
        record(s, "M1")["say"] = "{{new_fail_pct}}% of {{svc}} calls dying on db connect, the rest fine"
        record(s, "M5")["say"] = "the {{n_new}} newer pods fail, the {{n_old}} older pods still connect"
        record(s, "C3").update(cmd="secretctl verify db/{{db_user}} --against-database", out="stored version {{ver_new}} rejected; retained version {{ver_old}} accepted")
        record(s, "M6")["say"] = "after the restart all pods now reject database logins. no successful calls"
        s["logs"].append({"id":"L5","t":35,"host":"{{db}}","svc":"postgres","lvl":"ERROR","msg":"all {{svc}} replicas rejected authentication after rollout"})
        facts = {
            "E1": ("Roughly {{new_fail_pct}}% of service calls failed before rollout.", ["M1","L2"]),
            "E3": ("Store version {{ver_new}} did not match the database's expected version {{ver_old}}.", ["L1","C3"]),
            "E4": ("New pods failed while old pods still worked.", ["C2","M5","L2","L3"]),
            "E5": ("Version {{ver_new}} rejected in diagnostic test; {{ver_old}} accepted.", ["C3"]),
            "E6": ("Old pods authenticated successfully before rollout.", ["L3"]),
            "E8": ("All replicas failed after restart loaded the incorrect store value.", ["C4","L5","M6"]),
        }
        for eid,(fact,src) in facts.items():
            e=ev(s,eid); e.update(fact=fact,src=src); e.pop("supports",None); e.pop("rules_out",None)
        for eid in ("E3","E4","E5","E6","E8"):
            ev(s,eid)["supports"]=["H3"]
        s["hypotheses"]["H1"].update(text="Stale credentials on older pods caused the failures",truth="refuted")
        s["hypotheses"]["H3"]["truth"]="true_cause"
        s["outcome_status"]="unresolved"
        s["interventions"][1].update(result="ineffective",note="Worsened incident: restart made the outage total.")
        s["ground_truth"]["root_cause"]=[claim("fact",["E3","E4","E5"],"The stored credential version {{ver_new}} was invalid for {{db}}, which still accepted version {{ver_old}}. Newer pods failed while older pods retained a working credential."),claim("fact",["E2"],"The rejected connections came from the service's own pods.")]
        s["ground_truth"]["resolution"]=[claim("fact",["E7"],"Resynchronising the secret did not fix authentication."),claim("fact",["E8"],"Restarting the pods spread the invalid credential to every replica; the outage worsened and remained unresolved.")]
        s["ground_truth"]["preventive_action"]=[claim("recommendation",["E3","E5","E8"],"Verify newly stored credentials against the database and use a canary rollout before restarting all replicas.")]
        s["observed_outcome"]="Restart propagated the bad credential and made the outage total."
    elif config == "V2":
        for rid in ("C3","L1"):
            remove(s,rid)
        for eid in ("E3","E5"):
            drop_evidence(s,eid)
        ev(s,"E4").update(fact="Older pods failed while recently started pods connected.",src=["C2","M5","L2","L3"])
        ev(s,"E6").update(fact="A newer pod authenticated successfully.",src=["L3"])
        ev(s,"E6").pop("rules_out",None)
        s["hypotheses"]["H1"]["truth"]="open"
        s["hypotheses"]["H3"]["truth"]="open"
        s["root_cause_status"]="partially_confirmed"
        s["ground_truth"]["root_cause"]=[claim("fact",["E1","E4"],"Database authentication failure correlated with pod age: older pods failed and newer pods connected."),claim("hypothesis",["E4","E8"],"A stale credential is plausible, but no rotation record or in-pod credential version was captured.")]
        s["ground_truth"]["preventive_action"]=[claim("recommendation",["E4","E8"],"Collect credential version and rotation evidence and validate credential reload behaviour.")]
    else:
        raise ValueError(config)


def db03(s, config):
    if config == "base":
        return
    if config == "V1":
        record(s,"C1")["out"]="{{old_ip}}"
        record(s,"M2")["say"]="alias still resolves to {{old_ip}}, the demoted node"
        record(s,"M4")["say"]="restarted every service, none of them can write"
        record(s,"M5")["say"]="the alias needs to be corrected; no change yet"
        ev(s,"E3").update(fact="The alias still resolves to {{old_ip}}, the former primary.",supports=["H2"])
        ev(s,"E3").pop("rules_out",None)
        ev(s,"E5").update(fact="After restarting {{n_total}} services, none could write.",supports=["H2"])
        ev(s,"E6").update(fact="{{svc_static}} still cannot write and has the former address in its configuration.")
        ev(s,"E7").update(fact="The stale alias has not been corrected.")
        s["hypotheses"]["H1"]["truth"]="true_cause"
        s["hypotheses"]["H2"]["truth"]="true_cause"
        s["outcome_status"]="unresolved"
        s["interventions"][0]["result"]="ineffective"
        s["ground_truth"]["root_cause"]=[claim("fact",["E1","E2","E3","E4"],"After failover, the DNS alias still directed clients to {{old_ip}}, which had become a read-only standby."),claim("fact",["E6"],"{{svc_static}} also had the former IP hardcoded.")]
        s["ground_truth"]["resolution"]=[claim("fact",["E5","E7"],"Restarting all {{n_total}} services failed to restore writes because the stale alias was not corrected.")]
        s["ground_truth"]["preventive_action"]=[claim("recommendation",["E3","E6"],"Verify alias updates during failover, remove hardcoded addresses, and perform write checks.")]
        s["observed_outcome"]="All services remained unable to write after restart."
    elif config == "V2":
        record(s,"M5")["say"]="{{owner}} team is available and will replace the literal IP with {{alias}}"
        s["commands"].append({"id":"C5","t":41,"by":"B","kind":"remediation","cmd":"deployctl set-env {{svc_static}} DB_HOST={{alias}}","out":"rollout complete"})
        s["logs"].append({"id":"L5","t":46,"host":"app-09","svc":"{{svc_static}}","lvl":"INFO","msg":"write check succeeded on {{new_db}}"})
        s["conversation"].append({"id":"M6","t":47,"by":"B","act":"report_result","say":"all {{n_total}} services writing now, including {{svc_static}}"})
        ev(s,"E7").update(fact="The {{owner}} team changed the static service to the alias and verified its writes.",src=["M5","C5","L5","M6"])
        s["interventions"].append({"id":"A2","cmd":["C5"],"action":"Replace static address","result":"effective","judged_by":["E7"]})
        s["outcome_status"]="resolved"
        s["ground_truth"]["resolution"][1]=claim("fact",["E6","E7"],"Changing {{svc_static}} to use {{alias}} restored its writes; all {{n_total}} services then passed write checks.")
        s["observed_outcome"]="Restart restored most services, and the configuration correction restored the remaining service."
    else:
        raise ValueError(config)


def db04(s, config):
    # Idle sessions are evidence against a stuck transaction, not absolute proof
    # that no possible kind of leak exists.
    s["ground_truth"]["root_cause"][1]["text"]="The sampled sessions were not stuck in transactions and were distributed across replicas, which argues against a transaction leak."
    if config == "base":
        return
    if config == "V1":
        remove(s,"C3")
        s["commands"].append({"id":"C5","t":7,"by":"B","kind":"diagnostic","cmd":"psql -h {{db}} -c 'show max_connections'","out":"{{limit}}"})
        record(s,"M5")["say"]="not sure why the setting did not help. cutting pool from {{pool_old}} to {{pool_new}} per replica instead"
        ev(s,"E3")["src"]=["L3","C5","L1"]
        ev(s,"E5").update(src=["M3","M4","L4"],fact="The limit change to {{limit_new}} was accepted but refusals continued; its effective setting was not checked afterward.")
        s["interventions"][0]["result"]="ineffective"
        s["ground_truth"]["resolution"][0]=claim("fact",["E5"],"The attempt to raise the limit to {{limit_new}} did not stop the refusals; the reason was not established.")
        s["ground_truth"]["preventive_action"][1]=claim("recommendation",["E5"],"Check the active connection limit and whether a restart is required before relying on a configuration change.")
        s["observed_outcome"]="Limiting pool sizes restored service; why the limit change failed remains unknown."
    elif config == "V2":
        record(s,"M5")["say"]="the setting is pending restart. going ahead with a database restart; leaving pools at {{pool_old}}"
        record(s,"C4").update(cmd="dbctl restart {{db}}",out="database restarted")
        s["commands"].append({"id":"C5","t":36,"by":"B","kind":"diagnostic","cmd":"psql -h {{db}} -c 'show max_connections'","out":"{{limit_new}}"})
        record(s,"M6")["say"]="{{conns_after_restart}} connections, all {{rep_after}} replicas up with original pools, no refusals after restart"
        ev(s,"E6").update(src=["C4","C5","M6"],fact="After restart the new {{limit_new}} limit was active; {{conns_after_restart}} connections served without refusals.")
        s["interventions"]=[{"id":"A1","cmd":["C2","C4"],"action":"Raise limit and restart database","result":"effective","judged_by":["E6"]}]
        s["ground_truth"]["resolution"]=[claim("fact",["E5"],"Raising the limit alone did not take effect; it remained pending until restart."),claim("fact",["E6"],"Restarting activated the {{limit_new}}-connection limit. All replicas recovered with their original pools and {{conns_after_restart}} total connections.")]
        s["ground_truth"]["preventive_action"]=s["ground_truth"]["preventive_action"][:1]
        s["observed_outcome"]="The database restart activated the raised limit and refusals stopped without reducing pools."
    else:
        raise ValueError(config)


def db05(s, config):
    record(s,"L1")["t"]="-gap_min"
    # No termination was observed; logs alone don't prove an absolute negative.
    s["ground_truth"]["root_cause"][1]["text"]="Connections were lost after inactivity; the database had no configured idle-session timeout and no termination was recorded."
    if config == "base":
        return
    if config == "V1":
        s["logs"].append({"id":"L4","t":"expiry_min","host":"{{fw}}","svc":"firewall","lvl":"INFO","msg":"matched {{host}} to {{db}} TCP flow expired: idle_timeout=3600s"})
        s["conversation"].append({"id":"M7","t":22,"by":"B","act":"share_finding","say":"security matched the dropped client connection to an idle expiry on {{fw}} after 3600 seconds"})
        ev(s,"E4").update(src=["L4","M7"],fact="The affected flow's firewall log records expiry at 3600 seconds.",supports=["H1"])
        ev(s,"E4").pop("inconclusive",None)
        s["hypotheses"]["H1"]["truth"]="true_cause"
        s["root_cause_status"]="confirmed"
        s["ground_truth"]["root_cause"]=[claim("fact",["E1","E4"],"The matched {{fw}} flow expired after 3600 seconds of inactivity, explaining the observed first-query failure."),s["ground_truth"]["root_cause"][1]]
        s["ground_truth"]["preventive_action"][0]=claim("recommendation",["E4","E6"],"Review the firewall idle timeout against application keepalives and monitor the affected connection pattern.")
        s["observed_outcome"]="Firewall expiry confirmed; keepalive effectiveness still unverified."
    elif config == "V2":
        record(s,"M6").update(t=4346,act="report_result",say="three full days clean, including successful first queries after quiet spells")
        ev(s,"E7").update(fact="Three days of successful queries after idle periods, exceeding multiple normal error intervals.")
        ev(s,"E7").pop("inconclusive",None)
        s["outcome_status"]="resolved"
        s["interventions"][0].update(result="effective",judged_by=["E6","E7"])
        s["ground_truth"]["resolution"][1]=claim("fact",["E5","E7"],"No further drops were observed over three days, including idle-period checks; the mitigation was verified over multiple usual error intervals.")
        s["ground_truth"]["preventive_action"][1]=claim("recommendation",["E5","E7"],"Continue monitoring first-query failures across idle periods.")
        s["observed_outcome"]="Three error-free days after keepalive deployment; the upstream cause remains uncertain."
    else:
        raise ValueError(config)


DATABASE_VARIANTS = {"DB-01":db01,"DB-02":db02,"DB-03":db03,"DB-04":db04,"DB-05":db05}


def sample_other_parameters(s,p,rng):
    """Explicit derived parameters; never evaluate catalogue code or free-text rules."""
    for k,spec in s["parameters"]["identity"].items():
        if k in ("svc","host"):
            continue
        p[k]=rng.choice(spec["values"]) if "values" in spec else spec["example"]
    sid=s["id"]
    if sid=="DISK-01":
        p["held_gb"]=round(p["size_gb"]*p["held_pct"]/100)
        p["du_gb"]=p["size_gb"]-p["held_gb"]
        p["used_after"]=round(100*p["du_gb"]/p["size_gb"])
    elif sid=="DISK-02":
        p["free_pct"]=100-p["used_pct"]
        p["files"]=round(p["inodes"]*.978)
        p["dir"]=p["mount"]+"/sessions"
    elif sid=="DISK-03":
        p["base_gb"]=round(p["vol_gb"]*.32)
        p["wal_gb"]=round(p["vol_gb"]*.62)
        p["freed_first"]=min(p["freed_first"],p["vol_gb"]-p["base_gb"]-p["wal_gb"])
        p["used_after"]=round((p["base_gb"]+p["wal_after"])/p["vol_gb"]*100)
    elif sid=="DISK-04":
        p["virt_tb"]=round(p["pool_tb"]*1.75,1)
        a,b=rng.sample(range(100,999),2);p.update(guest=f"vm-{a}",guest_b=f"vm-{b}")
    elif sid=="DISK-05":
        p["spill_gb"]=round(p["size_gb"]*(100-p["used_after"])/100)
    elif sid=="NET-01":
        p["fit"]=p["mtu"]-28
        p["mss"]=p["mtu"]-40
    elif sid=="NET-02":
        p["slow_total"]=round(5.008+p["fast_ms"]/1000,2)
    elif sid=="NET-03":
        p["ct_new"]=2*p["ct_max"]
        p["heavy_entries"]=round(p["ct_new"]*.8)
        p["heavy_host"]="vm-527"
    elif sid=="NET-04":
        p["crc_b"]=p["crc_a"]+p["crc_growth"]
        a,b,c=rng.sample(range(1,100),3);p.update(host=f"store-{a:02d}",peer_a=f"store-{b:02d}",peer_b=f"store-{c:02d}")
    elif sid=="NET-05":
        # Select an RTT satisfying all three catalogue inequalities.
        p["calls"]=rng.randint(40,60)
        p["rtt_new"]=rng.randint(max(110, int(p["rtt_old"]*1.8)+1, 5000//p["calls"]+1),260)
        p["hop_ms"]=p["rtt_new"]-6
    elif sid=="AUTH-01":
        p["fail_peak"]=rng.randint(max(2000,(p["ips"]*3+9)//10),9000)
        p["fail_after"]=rng.randint(max(200,p["fail_base"]*2+1),min(900,(p["fail_peak"]-1)//3))
        p["users"]=p["ips"]*3
        p["source_ip"]="192.0.2.75";p["user"]="demo-customer"
    elif sid=="AUTH-02":
        p["acct"]="svc-"+rng.choice(SHARED_SERVICES)
        p["operator"]=rng.choice(("i.lee","m.patel","r.kim","t.silva"))
        p["old_host"]=f"files-dr-{rng.randint(1,99):02d}"
        p["src_ip"]=f"10.60.{rng.randint(1,250)}.{rng.randint(1,250)}"
    elif sid=="AUTH-03":
        good,bad=rng.sample(range(1,100),2)
        old,new=rng.sample(range(1,20),2)
        p.update(good=f"idp-{good:02d}",bad=f"idp-{bad:02d}",ntp_old=f"ntp{old}.corp.example",ntp_new=f"ntp{new}.corp.example")
        p["offset_mid"]=round(p["offset"]-6*60*.08333,1)
        # Anchor epoch on the synthetic date in make_incident; use time-of-day
        # sample here only as a parameter until rendering.
        p["epoch_bad"]=p["epoch_good"]-p["offset"]
    elif sid=="AUTH-04":
        p["n_fresh"]=p["n_gw"]-p["n_stale"]
        p["pct401"]=round(100*p["n_stale"]/p["n_gw"])
        p["gw_extra"]="api-gw-21";p["n_fixed"]=p["n_gw"]-2
    elif sid=="AUTH-05":
        pass
    else:
        raise ValueError(sid)


def revise_e(s,eid,fact,src,**extra):
    e=ev(s,eid)
    e.clear()
    e.update(id=eid,fact=fact,src=src,**extra)


def erase(s,records=(),evidence=()):
    for rid in records: remove(s,rid)
    for eid in evidence: drop_evidence(s,eid)


def add_record(s,stream,rid,t,**fields):
    s[stream].append({"id":rid,"t":t,**fields})


def replace_claims(s,section,*claims):
    s["ground_truth"][section]=list(claims)


def intervention(rid,cmd,action,result,evidence):
    return {"id":rid,"cmd":cmd,"action":action,"result":result,"judged_by":evidence}


def disk01(s,c):
    if c=="base": return
    if c=="V1":
        erase(s,["C3"],["E5"])
        record(s,"M4")["say"]="maybe the process still holds the removed file; trying a restart"
        s["hypotheses"]["H1"]["truth"]="open"
        replace_claims(s,"root_cause",claim("hypothesis",["E1","E3","E4","E6"],"A deleted file likely remained open: df and du disagreed and restart released space, but no file-handle listing confirmed this."),s["ground_truth"]["root_cause"][1])
        replace_claims(s,"preventive_action",claim("recommendation",["E2","E3","E4"],"Check open deleted files before removing logs; use rotation with reopen and alert on df/du divergence."))
    else:
        record(s,"C4")["cmd"]="svcctl set-log-level {{svc}} INFO && systemctl restart {{svc}}"
        record(s,"M5")["say"]="bounced it and set logging to info for now"
        add_record(s,"logs","L4",120,host="{{host}}",svc="{{svc}}",lvl="WARN",msg="log level DEBUG reloaded; disk usage rising")
        add_record(s,"conversation","M7",125,by="B",act="report_result",say="usage climbing again, debug setting reloaded from config")
        revise_e(s,"E7","INFO was temporary; DEBUG reloaded and usage rose again.",["C4","M5","L4","M7"])
        s["interventions"][1].update(result="partially_effective",note="Initial recovery, growth recurred.")
        s["ground_truth"]["resolution"][1]=claim("fact",["E6","E7"],"Restart reduced usage to {{used_after}}% and restored writes initially; DEBUG logging reloaded and usage began rising again.")
        s["observed_outcome"]="Writes recovered temporarily, but storage usage rose again."


def disk02(s,c):
    if c=="base": return
    if c=="V1":
        record(s,"L3").update(lvl="INFO",msg="cleanup completed successfully")
        record(s,"M5")["say"]="permissions corrected; cleanup timer succeeded on its next run. still don't know why they changed"
        record(s,"M6")["say"]="logins still working and timer recovered"
        record(s,"C5")["out"]="last run succeeded (exit 0)"
        add_record(s,"commands","C6",55,by="B",kind="remediation",cmd="permctl restore {{dir}} --from-policy",out="permissions restored")
        revise_e(s,"E4","Cleanup had failed with permission denied {{timer_days}} days earlier; its next run succeeded after correction.",["L1","L3","M5","C6","C5"],supports=["H3"])
        s["interventions"][0]["judged_by"]=["E5"]
        s["interventions"].append(intervention("A2",["C6"],"Restore directory permissions","effective",["E4"]))
        s["ground_truth"]["root_cause"][1]=claim("fact",["E4"],"The cleanup timer had been unable to access its directory.")
        s["ground_truth"]["resolution"][1]=claim("fact",["E4"],"Correcting permissions allowed the next cleanup run to succeed; logins remained available.")
        s["ground_truth"]["preventive_action"][0]=claim("recommendation",["E4","E6"],"Audit unexpected permission changes on {{dir}} and enforce the intended policy.")
        s["observed_outcome"]="Logins recovered and permission correction restored scheduled cleanup."
    else:
        erase(s,["C1","C4","M3"],["E2"])
        record(s,"M4")["say"]="cleared everything older than a day, people can log in"
        revise_e(s,"E5","File deletion restored logins; inode utilization was not measured.",["C3","M4"])
        s["hypotheses"]["H1"]["truth"]="open"
        s["hypotheses"]["H2"]["truth"]="open"
        replace_claims(s,"root_cause",claim("hypothesis",["E1","E3","E4","E5"],"Accumulated session files may have exhausted inodes despite free block space, but there was no direct inode measurement."),s["ground_truth"]["root_cause"][1],s["ground_truth"]["root_cause"][2])
        s["ground_truth"]["resolution"][0]=claim("fact",["E5"],"Deleting old files restored logins; no inode-use measurement was recorded.")
        s["ground_truth"]["preventive_action"][1]=claim("recommendation",["E3","E4"],"Monitor inode usage and alert on cleanup failures.")


def disk03(s,c):
    if c=="base": return
    if c=="V1":
        record(s,"C3")["out"]="{{slot}} | t | {{wal_gb}} GB"
        record(s,"M4")["say"]="slot {{slot}} is active and retaining {{wal_gb}}G of WAL; replica is lagging"
        record(s,"M5")["say"]="owner confirms replica is live and behind; do not drop its slot"
        record(s,"M6")["say"]="still nearly full, no verified recovery"
        erase(s,["C4","C5"],["E7"])
        revise_e(s,"E5","Active slot {{slot}} retains {{wal_gb}} GB of WAL.",["C3","M4"],supports=["H1"])
        revise_e(s,"E6","Replica owner confirmed the replica is live and lagging.",["M5"],supports=["H1"])
        s["hypotheses"]["H1"].update(text="Lagging live replica retains WAL",truth="true_cause")
        s["interventions"]=s["interventions"][:1]
        s["ground_truth"]["root_cause"][0]=claim("fact",["E1","E5","E6"],"Live but lagging replica slot {{slot}} retained {{wal_gb}} GB of write-ahead log, exhausting database storage.")
        s["ground_truth"]["resolution"][1]=claim("fact",["E6","E8"],"The active slot was not dropped; insufficient disk headroom remained and the incident was unresolved.")
        s["evidence"].append({"id":"E8","src":["M6"],"fact":"Disk remained close to full."})
        s["ground_truth"]["preventive_action"]=[claim("recommendation",["E5","E6"],"Investigate replica lag, monitor WAL retention and ensure adequate storage while protecting active replication.")]
        s["observed_outcome"]="Space pressure continued; active slot deliberately retained."
    else:
        erase(s,["M6","C5"],["E7"])
        s["evidence"].append({"id":"E8","src":["C4"],"fact":"Slot drop and checkpoint completed; no later disk measurement."})
        s["interventions"][1].update(result="unverified",judged_by=["E8"])
        s["ground_truth"]["resolution"][1]=claim("unknown",["E8"],"The orphaned slot was dropped, but reclaimed space and sustained recovery were not verified.")
        s["observed_outcome"]="Slot drop completed; outcome unverified."


def disk04(s,c):
    s["ground_truth"]["root_cause"][1]["text"] = "All six sampled drive health checks passed, and the guest filesystem was only {{guest_used}}% full."
    ev(s, "E3").pop("rules_out", None)
    s["hypotheses"]["H2"]["truth"] = "open"
    if c=="base": return
    if c=="V1":
        record(s,"C3")["out"]="Logical volume successfully resized by 500G"
        record(s,"M3")["say"]="extension succeeded, checking guest writes"
        record(s,"M5")["say"]="both guests passed write checks and applications stayed available"
        record(s,"L4").update(lvl="INFO",msg="guest write verification succeeded")
        erase(s,["M4","C4","C5"],["E6","E8"])
        revise_e(s,"E5","Pool extension succeeded by 500 GB.",["C3","M3"])
        revise_e(s,"E7","Both guests passed write verification.",["L4","M5"])
        s["interventions"]=[intervention("A1",["C3"],"Extend pool","effective",["E5","E7"])]
        replace_claims(s,"resolution",claim("fact",["E5","E7"],"Extending the thin pool by 500 GB restored verified writes in both guests."))
        s["ground_truth"]["preventive_action"]=s["ground_truth"]["preventive_action"][:1]
        s["observed_outcome"]="Thin-pool extension restored writes."
    else:
        erase(s,["L1","C1","C2","C3","M3"],["E3","E4","E5"])
        record(s,"M2")["say"]="both guests share {{pool}} and have the same error; hypervisor access denied"
        record(s,"M5")["say"]="both guests still failing. storage team investigating, apps stopped to protect data"
        revise_e(s,"E7","Both guests still experienced errors; storage investigation pending.",["L4","M5"])
        s["hypotheses"]["H1"]["truth"]="open";s["hypotheses"]["H2"]["truth"]="open"
        s["interventions"]=s["interventions"][1:]
        replace_claims(s,"root_cause",claim("unknown",["E1","E2"],"A shared storage fault is possible because both guests fail although the guest filesystem has free blocks. Hypervisor state is unknown."))
        replace_claims(s,"resolution",claim("fact",["E6","E7","E8"],"Trimming was unsupported and both guests still experienced errors; applications were stopped while storage investigates."))
        replace_claims(s,"preventive_action",claim("recommendation",["E1","E2"],"Obtain shared storage health and capacity measurements before attributing the fault."),s["ground_truth"]["preventive_action"][1])
        s["observed_outcome"]="Shared-storage issue suspected but unconfirmed; applications contained and recovery pending."


def disk05(s,c):
    if c=="base": return
    if c=="V1":
        add_record(s,"commands","C5",5,by="A",kind="diagnostic",cmd="du -ah {{dir}} | sort -rh | head -3",out="{{spill_gb}}G {{dir}}/{{job}}.spill\nsmall partial upload")
        record(s,"M4")["say"]="the listing showed a large {{job}} spill file, and only a small partial upload"
        record(s,"M5")["say"]="we have the listing, but per-directory monitoring would help next time"
        revise_e(s,"E5","Pre-deletion listing identifies {{job}} spill file of {{spill_gb}} GB.",["C5","M4"],supports=["H1"],rules_out=["H2"])
        s["hypotheses"]["H1"]["truth"]="true_cause";s["hypotheses"]["H2"]["truth"]="refuted"
        replace_claims(s,"root_cause",claim("fact",["E1","E2","E3","E5"],"A {{spill_gb}} GB spill file from {{job}} accounted for the recovered space on {{mount}}."))
    else:
        add_record(s,"logs","L5",1440,host="{{host}}",svc="{{job}}",lvl="WARN",msg="running; {{mount}} full again")
        add_record(s,"conversation","M6",1445,by="A",act="report_result",say="{{job}} running again, {{uploader}} offline, disk full again; contents still not checked")
        s["evidence"].append({"id":"E7","src":["L5","M6"],"fact":"Disk refilled when {{job}} ran while {{uploader}} was offline.", "supports":["H1"]})
        s["interventions"][0]["result"]="partially_effective"
        replace_claims(s,"root_cause",s["ground_truth"]["root_cause"][0],claim("hypothesis",["E3","E7"],"The repeat while {{job}} ran and {{uploader}} was offline implicates the job, but the actual files were never inspected."))
        s["ground_truth"]["resolution"].append(claim("fact",["E7"],"The disk filled again the following night, so recovery was temporary."))
        s["observed_outcome"]="Initial recovery held eight hours but recurred next night."


def net01(s,c):
    s["ground_truth"]["root_cause"][1]["text"] = "Small requests and standard pings succeeded during checks, arguing against widespread packet loss."
    ev(s, "E2").pop("rules_out", None)
    s["hypotheses"]["H3"]["truth"] = "open"
    if c=="base": return
    if c=="V1":
        erase(s,["C2","C3","M5"],["E6"])
        s["hypotheses"]["H1"]["truth"]="open"
        s["ground_truth"]["root_cause"][0]=claim("hypothesis",["E3","E5","E7"],"The tunnel change to MTU {{mtu}} and successful TCP clamping suggest a packet-size issue; silent drops were not directly tested.")
        s["ground_truth"]["preventive_action"]=[claim("recommendation",["E3","E7"],"Test full-size and smaller packets across tunnel changes and verify path-MTU discovery.")]
    else:
        add_record(s,"logs","L5",41,host="app-17",svc="{{svc}}",lvl="WARN",msg="UDP video feed over {{tun}} still failing")
        record(s,"M6")["say"]="TCP upload {{test_mb}}MB done in {{test_s}}s, backlog cleared; UDP video feed still failing"
        s["evidence"].append({"id":"E8","src":["L5","M6"],"fact":"UDP video remains impaired after TCP MSS clamping."})
        s["interventions"][1]["result"]="partially_effective"
        s["ground_truth"]["resolution"][1]=claim("fact",["E7","E8"],"TCP clamping restored upload transfers, including a {{test_mb}} MB test in {{test_s}} seconds; the UDP video feed remained impaired.")
        s["observed_outcome"]="TCP uploads recovered; UDP video still failed."


def net02(s,c):
    # Join the change record to the resolver tested by address, not hostname alone.
    record(s, "L1")["msg"] = "resolver {{dns_old_ip}} decommissioned, change {{change}}"
    if c=="base": return
    if c=="V1":
        erase(s,["L3","M3","M4","M5","C2","C3","C4"],["E3","E4","E5","E6"])
        s["evidence"].append({"id":"E7","src":["M2","C1"],"fact":"Client timeout was extended; no post-change results were recorded."})
        for h in s["hypotheses"].values():h["truth"]="open"
        s["interventions"]=[intervention("A1",["C1"],"Lengthen client timeout","unverified",["E7"])]
        replace_claims(s,"root_cause",claim("unknown",["E1","E2"],"The calls timed out during name resolution; the connection to the decommissioned resolver remains unconfirmed."))
        replace_claims(s,"resolution",claim("unknown",["E7"],"The timeout was extended to {{to_new}} seconds, but its effect was not verified."))
        replace_claims(s,"preventive_action",claim("recommendation",["E1","E7"],"Measure lookup and request latency before attributing the fault; verify the timeout change."))
        s["observed_outcome"]="Timeout change executed; no follow-up."
    else:
        record(s,"L2")["msg"]="GET {{dep_host}} timed out after {{to_old}}s phase=response"
        record(s,"C2").update(cmd="curl -so /dev/null -w 'dns=%{time_namelookup} starttransfer=%{time_starttransfer} total=%{time_total}' https://{{dep_host}}/",out="dns=0.003 starttransfer=5.008 total={{slow_total}}")
        record(s,"M4")["say"]="lookup only 3 ms, server response phase is slow"
        erase(s,["C3","C4","M5"],["E5","E6"])
        revise_e(s,"E1","Calls exceeded {{to_old}} s waiting for a response.",["L2","M1"])
        ev(s,"E2").pop("supports",None)
        revise_e(s,"E4","DNS took 3 ms but first response byte took about 5 s.",["C2","M4"],supports=["H2"],rules_out=["H1"])
        s["hypotheses"]["H1"]["truth"]="refuted";s["hypotheses"]["H2"]["truth"]="true_cause";s["hypotheses"]["H3"]["truth"]="open"
        s["interventions"]=s["interventions"][:1]
        replace_claims(s,"root_cause",claim("fact",["E1","E4"],"The measured lookup took only 3 ms, but the first response byte arrived after about 5 seconds. The delay occurred after DNS; its precise cause in the dependency or network path is not established."))
        s["ground_truth"]["resolution"]=s["ground_truth"]["resolution"][:1]
        s["ground_truth"]["preventive_action"]=[claim("recommendation",["E4"],"Share phase timings with the dependency owner and investigate server-side and network response delay."),s["ground_truth"]["preventive_action"][1]]
        s["observed_outcome"]="Extended timeout reduced errors but response delay remained."


def net03(s,c):
    s["ground_truth"]["root_cause"][0]["text"] = "Gateway {{gw}} dropped new connections because its connection-tracking table had reached the {{ct_max}}-entry limit. Reported link utilization was only {{link_pct}}%."
    ev(s, "E3").pop("rules_out", None)
    s["hypotheses"]["H2"]["truth"] = "open"
    if c=="base": return
    if c=="V1":
        record(s,"C4")["out"]="{{heavy_host}} {{heavy_entries}} tracked connections"
        record(s,"M6")["say"]="per-source count completed, {{heavy_host}} alone has {{heavy_entries}} connections"
        revise_e(s,"E6","{{heavy_host}} holds {{heavy_entries}} entries.",["C4","M6"],supports=["H3"])
        s["hypotheses"]["H3"]["truth"]="true_cause"
        s["hypotheses"]["H4"]["truth"]="open"
        s["ground_truth"]["root_cause"][1:]=[claim("fact",["E5","E6"],"{{heavy_host}} is the identified dominant source, with {{heavy_entries}} connections; why it opens them is not established.")]
        s["ground_truth"]["preventive_action"][0]=claim("recommendation",["E6"],"Investigate connection lifecycle and rate on {{heavy_host}}.")
    else:
        erase(s,["M5","L3","C3"],["E5"])
        record(s,"M6")["say"]="per-source dump timed out; no breakdown"
        s["interventions"][0]["judged_by"]=["E4"]
        s["ground_truth"]["root_cause"][2]["ev"]=["E6"]
        s["ground_truth"]["resolution"][1]=claim("fact",["E4"],"Failures remained at {{fail_after}}%, so recovery was partial; no recurrence measurement was recorded.")
        s["ground_truth"]["preventive_action"][1]["ev"]=["E2","E4"]
        s["observed_outcome"]="Failures declined but residual failures remained; recurrence not observed."


def net04(s,c):
    # Manual intervention: preserve the recorded action in the chat rather than
    # inventing a shell command.
    s["interventions"][0]["performed_by"]=["M3"]
    if c=="base": return
    if c=="V1":
        record(s,"M6")["say"]="one leg until cable arrives; suspect cable, optic or port"
        add_record(s,"conversation","M7",100,by="B",act="report_action",say="replaced only the cable on {{nic_bad}} and put it back in {{bond}}")
        add_record(s,"commands","C5",101,by="B",kind="remediation",cmd="ip link set {{nic_bad}} master {{bond}}",out="link attached")
        add_record(s,"commands","C6",125,by="A",kind="diagnostic",cmd="ethtool -S {{nic_bad}} | grep rx_crc_errors",out="rx_crc_errors delta: 0")
        add_record(s,"conversation","M8",126,by="A",act="report_result",say="both legs attached, zero CRC growth and loss, replication caught up for 25 minutes")
        s["evidence"].append({"id":"E7","src":["M7","C5","C6","M8"],"fact":"Only cable replaced; both links rejoined, no CRC growth or loss after verification.","supports":["H3"]})
        s["hypotheses"]["H3"].update(text="Faulty cable on affected link",truth="true_cause")
        s["interventions"].append(intervention("A3",["C5"],"Replace cable and restore link","effective",["E7"]))
        s["ground_truth"]["root_cause"][1]=claim("fact",["E4","E7"],"Replacing only the cable isolated the defect to the cable.")
        s["ground_truth"]["resolution"][1]=claim("fact",["E5","E7"],"Removing {{nic_bad}} first stopped loss; cable replacement and rejoining restored redundancy with no further CRC growth or loss.")
        s["ground_truth"]["preventive_action"][0]=claim("recommendation",["E7"],"Test replacement cabling and redundancy during maintenance.")
        s["observed_outcome"]="Cable replacement restored both links and verified replication."
    else:
        erase(s,["C1","C2","M4"],["E3"])
        revise_e(s,"E4","Replication lag persisted after the optic was reseated.",["M3","L3"])
        s["hypotheses"]["H1"].update(text="Faulty bond member implicated by removal",truth="open")
        s["ground_truth"]["root_cause"][0]=claim("hypothesis",["E1","E5"],"Interface {{nic_bad}} is implicated because removing it eliminated loss; no CRC measurement was available.")
        s["ground_truth"]["resolution"][0]=claim("fact",["E4"],"Replication lag persisted after optic reseating.")
        s["ground_truth"]["preventive_action"][1]=claim("recommendation",["E5","E6"],"Collect per-interface error counters before the next intervention.")


def net05(s,c):
    if c=="base": return
    if c=="V1":
        add_record(s,"conversation","M7",120,by="B",act="share_finding",say="provider case {{case}} confirmed maintenance rerouting on backbone; ending at minute 140")
        add_record(s,"logs","L4",145,host="{{probe}}",svc="netprobe",lvl="INFO",msg="rtt {{reg_a}}->{{reg_b}} {{rtt_old}}ms, provider maintenance ended")
        add_record(s,"conversation","M8",160,by="A",act="report_result",say="back to {{rtt_old}} ms and batch now inside the 5s budget")
        s["evidence"].append({"id":"E8","src":["M7","L4","M8"],"fact":"Provider confirmed maintenance rerouting; baseline RTT and batch completion restored after maintenance.","supports":["H1"]})
        s["hypotheses"]["H1"]["truth"]="true_cause"
        replace_claims(s,"root_cause",claim("fact",["E4","E8"],"Provider confirmed maintenance rerouting as the source of increased cross-region latency."))
        s["ground_truth"]["resolution"][1]=claim("fact",["E6","E8"],"RTT returned to {{rtt_old}} ms when provider maintenance ended; switching backup tunnels had not helped.")
        s["observed_outcome"]="Provider maintenance ended and verified latency recovered."
    else:
        add_record(s,"logs","L4",1440,host="{{probe}}",svc="netprobe",lvl="INFO",msg="rtt {{reg_a}}->{{reg_b}} {{rtt_old}}ms")
        add_record(s,"conversation","M7",1450,by="A",act="report_result",say="baseline latency and batch completion restored overnight; provider never replied")
        s["evidence"].append({"id":"E8","src":["L4","M7"],"fact":"Latency and batch completion recovered overnight without a provider response."})
        s["ground_truth"]["resolution"][1]=claim("fact",["E6","E8"],"Latency returned to {{rtt_old}} ms overnight without explanation; no intervention can be credited.")
        s["observed_outcome"]="Recovered overnight without provider explanation."


def auth01(s,c):
    if c=="base": return
    if c=="V1":
        for rid in ("L2","L3"): record(s,rid)["msg"]="login failed user={{user}} ip={{source_ip}} reason=bad_password"
        record(s,"L4")["msg"]="failed login rate {{fail_base}}/min (baseline {{fail_base}}/min)"
        record(s,"C1")["out"]="ips=1 users=1 repeated attempts from {{source_ip}} against {{user}}"
        record(s,"C2").update(cmd="edgectl block {{source_ip}}",out="1 entry added")
        record(s,"M3")["say"]="blocked the one observed source {{source_ip}}"
        record(s,"M4")["say"]="failure rate dropped to baseline after the block"
        record(s,"M5")["say"]="review of {{user}} found no successful logins from that address"
        record(s,"M6")["say"]="still at baseline for half an hour, no new failures from the blocked source"
        erase(s,["C3","C4"])
        revise_e(s,"E2","Repeated failures for one username came from one address.",["C1","L2","L3"],supports=["H1"])
        revise_e(s,"E4","Blocking {{source_ip}} returned failures to baseline.",["C2","M3","M4"])
        revise_e(s,"E5","No successful login from that source was found for {{user}}.",["M5"])
        revise_e(s,"E6","Failure rate remained at baseline over the subsequent check.",["L4","M6"])
        s["interventions"]=[intervention("A1",["C2"],"Block observed source","effective",["E4","E6"])]
        s["ground_truth"]["root_cause"][0]=claim("fact",["E1","E2","E3"],"Repeated password failures from one address against one username indicate a single-source brute-force pattern, rather than distributed credential testing.")
        replace_claims(s,"resolution",claim("fact",["E4","E6"],"Blocking {{source_ip}} restored the baseline failure rate over the follow-up period."),claim("fact",["E5"],"The review found no successful login from that source for {{user}}."))
        replace_claims(s,"preventive_action",claim("recommendation",["E1","E2"],"Apply rate limiting, account monitoring and multi-factor authentication."))
        s["observed_outcome"]="Blocking the single source stopped abnormal login failures."
    else:
        erase(s,["M5","C4"],["E5"])
        add_record(s,"conversation","M7",63,by="B",act="caveat",say="we haven't reviewed successful logins yet, account impact unknown")
        s["evidence"].append({"id":"E8","src":["M7"],"fact":"Successful logins have not been reviewed; account compromise unknown."})
        s["interventions"]=s["interventions"][:2]
        s["ground_truth"]["resolution"][2]=claim("unknown",["E8"],"Account compromise and successful logins remain unassessed; no account containment was verified.")
        s["ground_truth"]["preventive_action"][0]["ev"]=["E2","E8"]
        s["observed_outcome"]="Challenges reduced failures but activity persisted; account impact was not assessed."


def auth02(s,c):
    if c=="base": return
    if c=="V1":
        record(s,"L3")["t"]="every + 7"
        record(s,"M3").update(t="every + 9",say="locked again; the interval is irregular")
        record(s,"C2").update(t="every + 12",out="no trusted hostname; network external")
        record(s,"M4").update(t="every + 14",say="unknown external address, can't identify a scheduled job or another actor")
        record(s,"M5").update(t="every + 23",say="account still locked; investigating origin")
        erase(s,["C3","C4","M6"],["E5","E6"])
        add_record(s,"logs","L4","every + 21",host="dir-01",svc="directory",lvl="WARN",msg="account locked {{acct}} after further failures source={{src_ip}}")
        revise_e(s,"E3","The account locked again at irregular intervals.",["L3","L4","M3"])
        revise_e(s,"E4","Source address external and unidentified.",["C2","M4"],inconclusive=["H1","H2"])
        s["evidence"].append({"id":"E7","src":["M5","L4"],"fact":"Account still locked; origin unresolved."})
        s["hypotheses"]["H1"]["truth"]="open";s["hypotheses"]["H2"]["truth"]="open"
        s["interventions"]=s["interventions"][:1]
        replace_claims(s,"root_cause",claim("unknown",["E2","E3","E4"],"Lockouts followed a password change, but failures came irregularly from an unidentified external source; stale credentials and an unauthorized attempt remain possible."))
        replace_claims(s,"resolution",claim("fact",["E3","E7"],"An unlock did not hold. The account remained locked while the cause was investigated."))
        replace_claims(s,"preventive_action",claim("recommendation",["E2","E4"],"Audit credential consumers and investigate the source through authorized security logs."))
        s["observed_outcome"]="Lockouts persisted with source unidentified."
    else:
        erase(s,["M6"],["E6"])
        s["evidence"].append({"id":"E7","src":["C4","M5"],"fact":"Job disabled and account unlocked; no subsequent scheduled interval observed."})
        s["interventions"][1].update(result="unverified",judged_by=["E7"])
        s["ground_truth"]["resolution"][1]=claim("unknown",["E7"],"The job was disabled and the account unlocked, but whether future lockouts stopped is unverified.")
        s["observed_outcome"]="Job disabled, verification absent."


def auth03(s,c):
    # Do not assert that all attacks are excluded from one sample.
    s["ground_truth"]["root_cause"][1]["text"]="Rejected codes were concentrated on {{bad}} despite correct passwords; {{good}} accepted codes normally."
    if c=="base": return
    if c=="V1":
        erase(s,["C2","C4"],["E4"])
        revise_e(s,"E5","With {{ntp_new}} configured, codes were still rejected; no intermediate offset measured.",["M4","M5","L4"])
        s["ground_truth"]["root_cause"][0]=claim("fact",["E2","E3","E6"],"Clock synchronization on {{bad}} was lost, causing valid time-based codes to be rejected; stepping the clock restored acceptance. The initial offset was not measured.")
        s["ground_truth"]["preventive_action"][0]["ev"]=["E3","E6"]
    else:
        erase(s,["C6","M6"],["E6"])
        s["evidence"].append({"id":"E7","src":["C5"],"fact":"Clock-step command returned 200 OK; no later offset or code-acceptance checks."})
        s["interventions"][1].update(result="unverified",judged_by=["E7"])
        s["ground_truth"]["resolution"][1]=claim("unknown",["E7"],"The step correction command was accepted, but neither its effect on the clock nor login recovery was verified.")
        s["observed_outcome"]="Step accepted; recovery unverified."


def auth04(s,c):
    if c=="base": return
    if c=="V1":
        add_record(s,"commands","C4",35,by="B",kind="diagnostic",cmd="gwctl keys list --all",out="{{n_gw}} gateways using {{kid_new}}")
        add_record(s,"conversation","M6",40,by="B",act="report_result",say="all gateways have the new key, valid tokens accepted, 401 rate back at baseline")
        revise_e(s,"E6","All gateways have current key and 401 rate returned to baseline.",["C4","M6"])
        s["interventions"][0].update(result="effective",judged_by=["E6"])
        s["ground_truth"]["resolution"][1]=claim("fact",["E6"],"All {{n_gw}} gateways refreshed to {{kid_new}} and authentication errors returned to baseline.")
        s["observed_outcome"]="Key refresh and baseline error rate verified."
    else:
        add_record(s,"commands","C4",35,by="B",kind="diagnostic",cmd="gwctl keys list --all",out="{{n_fixed}} gateways using {{kid_new}}; {{gw_bad}}, {{gw_extra}} still using {{kid_old}}")
        add_record(s,"conversation","M6",40,by="B",act="report_result",say="401s dropped after flush but {{gw_bad}} and {{gw_extra}} still reject valid tokens")
        revise_e(s,"E6","Two named gateways remain stale and reject valid tokens.",["C4","M6"])
        s["interventions"][0].update(result="partially_effective",judged_by=["E6"])
        s["ground_truth"]["resolution"][1]=claim("fact",["E6"],"Most gateways refreshed, but {{gw_bad}} and {{gw_extra}} still hold {{kid_old}} and reject valid tokens; recovery is partial.")
        s["observed_outcome"]="Two gateways remained stale despite flush command."


def auth05(s,c):
    # The initial failure is always more than 20 minutes before the lookup.
    # Keep this observation scoped to the actual log query and retention window.
    record(s, "M5")["say"] = "vpn session table retains only 20 minutes; the incident's earlier records have been overwritten. can't tie the burst to a person"
    record(s, "C3")["out"] = "no records for requested window (20-minute retention)"
    ev(s, "E2")["fact"] = "The pre-disable log query found no matching successful login on {{host}} from that address."
    s["ground_truth"]["resolution"][1]["text"] = "The pre-disable log check found no successful login from {{vpn_ip}} on {{host}}."
    if c=="base": return
    if c=="V1":
        record(s,"M4")["say"]="owner found their laptop retrying a saved old password"
        record(s,"C3")["out"]="session matched owner-laptop at time of failures"
        record(s,"M5")["say"]="VPN records map the attempts to owner's laptop; client log shows old saved credential retrying"
        add_record(s,"commands","C4","last_min + gap + 29",by="B",kind="diagnostic",cmd="clientlog summary --device owner-laptop",out="{{fails}} retries with saved outdated credential; retries stopped before disable")
        revise_e(s,"E4","Owner found saved outdated credential on laptop.",["M4"])
        revise_e(s,"E5","VPN session and client log match owner laptop and outdated credential retry count.",["C3","C4","M5"],supports=["H1"],rules_out=["H2"])
        s["hypotheses"]["H1"]["truth"]="true_cause";s["hypotheses"]["H2"]["truth"]="refuted"
        replace_claims(s,"root_cause",claim("fact",["E1","E4","E5"],"The owner's laptop repeatedly submitted a saved old password; the retained VPN mapping and client logs matched the failed attempts."))
        s["ground_truth"]["preventive_action"][0]=claim("recommendation",["E4","E5"],"Remove stale saved credentials and retain session telemetry for attribution.")
    else:
        add_record(s,"logs","L4","last_min + gap - 1",host="{{host}}",svc="sshd",lvl="WARN",msg="further failed password for {{admin}} from {{vpn_ip}} immediately before account disable")
        record(s,"M6")["say"]="attempts continued up to disable, now no attempts in the follow-up check"
        revise_e(s,"E6","Attempts continued until immediately before disable and ceased during the following recorded check.",["L4","L3","M6"])
        s["interventions"][0].update(result="effective",judged_by=["E6","E7"])
        s["ground_truth"]["resolution"][0]=claim("fact",["E6","E7"],"Disabling {{admin}} was followed by cessation of ongoing failed attempts during the verification window; origin remains unconfirmed.")
        s["observed_outcome"]="Attempts ceased after account disable; attribution unknown."


OTHER_VARIANTS = {
 "DISK-01":disk01,"DISK-02":disk02,"DISK-03":disk03,"DISK-04":disk04,"DISK-05":disk05,
 "NET-01":net01,"NET-02":net02,"NET-03":net03,"NET-04":net04,"NET-05":net05,
 "AUTH-01":auth01,"AUTH-02":auth02,"AUTH-03":auth03,"AUTH-04":auth04,"AUTH-05":auth05,
}


def validate(s):
    """Check explicit links and chronology; semantic accuracy still requires review."""
    records = {r["id"]: r for stream in STREAMS for r in s[stream]}
    if len(records) != sum(len(s[stream]) for stream in STREAMS):
        raise ValueError("Duplicate source record ID")
    evidence = {e["id"]: e for e in s["evidence"]}
    if len(evidence) != len(s["evidence"]):
        raise ValueError("Duplicate evidence ID")
    for e in evidence.values():
        sources=e.get("src",[])
        if (not sources and not e.get("absent")) or (sources and e.get("absent")) or not set(sources) <= records.keys():
            raise ValueError(f"Broken evidence sources: {e['id']}")
        for relation in ("supports","rules_out","inconclusive"):
            if not set(e.get(relation,[])) <= s["hypotheses"].keys():
                raise ValueError(f"Broken hypothesis link: {e['id']}")
    for section in TARGET_FIELDS:
        if not s["ground_truth"][section]:
            raise ValueError(f"Empty target section: {section}")
        for c in s["ground_truth"][section]:
            if not c["ev"] or not set(c["ev"]) <= evidence.keys():
                raise ValueError(f"Unsupported claim: {c}")
            if c["kind"] == "fact" and all(evidence[e].get("absent") for e in c["ev"]):
                raise ValueError("Positive factual claim based only on absent evidence")
    for intervention in s["interventions"]:
        action_records = intervention["cmd"] or intervention.get("performed_by", [])
        if not action_records or not set(action_records) <= records.keys():
            raise ValueError("Missing intervention action record")
        if not set(intervention["judged_by"]) <= evidence.keys():
            raise ValueError("Missing outcome evidence")
        if intervention["result"] != "unverified":
            latest_command = max(records[x]["t"] for x in action_records)
            if not any(records[r]["t"] > latest_command for eid in intervention["judged_by"] for r in evidence[eid]["src"]):
                raise ValueError("Intervention outcome has no later evidence")
    if s["outcome_status"] == "unverified" and all(a["result"] != "unverified" for a in s["interventions"]):
        raise ValueError("Unverified outcome requires an unverified intervention")
    for stream in STREAMS:
        if [r["t"] for r in s[stream]] != sorted(r["t"] for r in s[stream]):
            raise ValueError("Unsorted stream")


def timestamp(start, minutes):
    return (start + timedelta(minutes=minutes)).isoformat(timespec="seconds").replace("+00:00", "Z")


def render_streams(s, start):
    logs = "\n".join(f"{timestamp(start, r['t'])} {r['host']} {r['svc']} [{r['lvl']}] {r['msg']}" for r in s["logs"])
    chat = "\n".join(f"{timestamp(start, r['t'])} Engineer {r['by']}: {r['say']}" for r in s["conversation"])
    commands = "\n".join(f"{timestamp(start, r['t'])} Engineer {r['by']}: $ {r['cmd']}\nOutput: {r['out'] or '(no output)'}" for r in s["commands"])
    return {"logs": logs, "chat_transcript": chat, "commands_executed": commands}


def make_incident(catalogue, scenario_id, config, rng, incident_id):
    if scenario_id not in SUPPORTED or config not in CONFIGURATIONS:
        raise ValueError(f"Unsupported pilot configuration: {scenario_id}/{config}")
    s = deepcopy(catalogue[scenario_id])
    p = sample_parameters(s, rng)
    if scenario_id == "CPU-01":
        cpu01(s, config)
    elif scenario_id == "CPU-02":
        if config == "V1":
            p["growth_driver"] = "unbounded_cache"
        cpu02(s, config)
    elif scenario_id == "CPU-03":
        cpu03(s, config)
    elif scenario_id == "CPU-04":
        cpu04(s, config)
    elif scenario_id.startswith("DB-"):
        DATABASE_VARIANTS[scenario_id](s, config)
    elif scenario_id.startswith(("DISK-","NET-","AUTH-")):
        OTHER_VARIANTS[scenario_id](s,config)
        if scenario_id=="AUTH-02" and config=="V1":
            p["src_ip"]=f"192.0.2.{rng.randint(1,254)}"
        if config != "base":
            spec = next(v for v in catalogue[scenario_id]["variants"] if v["id"]==config)
            s["root_cause_status"] = spec["root_cause_status"]
            s["outcome_status"] = spec["outcome_status"]
    else:
        if config == "V1":
            p["event_gap"] = "migration_first"
        p["post_idle"] = 82 - p["steal"]
        cpu05(s, config)
    start = datetime(2031, 3, 4, tzinfo=timezone.utc) + timedelta(minutes=rng.randint(0, 100_000))
    if scenario_id=="AUTH-03":
        p["epoch_good"]=int((start+timedelta(minutes=15)).timestamp())
        p["epoch_bad"]=p["epoch_good"]-p["offset"]
    # Do not carry unexecuted catalogue variant instructions into rendered samples.
    s = render({k: s[k] for k in (*STREAMS, "evidence", "hypotheses", "interventions", "ground_truth", "root_cause_status", "outcome_status", "observed_outcome")}, p)
    for stream in STREAMS:
        for r in s[stream]:
            r["t"] = minute(r["t"], p)
        s[stream].sort(key=lambda r: r["t"])
    validate(s)
    raw = {"incident_id": incident_id, "incident_type": catalogue[scenario_id]["category"], **render_streams(s, start)}
    targets = {section: " ".join(c["text"] for c in s["ground_truth"][section]) for section in TARGET_FIELDS}
    audit = {"incident_id": incident_id, "scenario_id": scenario_id, "configuration": config, "parameters": p, "start_time": timestamp(start, 0), **s}
    return raw, targets, audit


def generate(output_dir: Path, per_config: int, seed: int, catalogue_path: Path = CATALOGUE):
    if per_config < 1:
        raise ValueError("per_config must be positive")
    catalogue = load_catalogue(catalogue_path)
    rng = random.Random(seed)
    plan = [(scenario, config) for scenario in SUPPORTED for config in CONFIGURATIONS for _ in range(per_config)]
    rng.shuffle(plan)
    output_dir.mkdir(parents=True, exist_ok=True)
    with (
        (output_dir / "incidents.csv").open("w", encoding="utf-8", newline="") as inputs,
        (output_dir / "audit.jsonl").open("w", encoding="utf-8") as audits,
    ):
        writer = csv.DictWriter(inputs, fieldnames=[*RAW_FIELDS, *TARGET_FIELDS])
        writer.writeheader()
        for i, (scenario, config) in enumerate(plan, 1):
            raw, targets, audit = make_incident(catalogue, scenario, config, rng, f"PILOT_{i:05d}")
            writer.writerow({**raw, **targets})
            audits.write(json.dumps(audit, ensure_ascii=False) + "\n")
    print(f"Generated {len(plan)} demonstration records (NOT a training dataset).")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=ROOT / "output")
    parser.add_argument("--per-config", type=int, default=3)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--catalogue", type=Path, default=CATALOGUE)
    args = parser.parse_args()
    generate(args.output_dir, args.per_config, args.seed, args.catalogue)


if __name__ == "__main__":
    main()
