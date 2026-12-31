import csv
import json
import random
import tempfile
import unittest
from pathlib import Path

from incident_generation.generate import load_catalogue, make_incident, timestamp
from incident_generation.build_dataset import build, surface, FORMATS
from incident_generation.preprocess import (
    build_model_ready, extract_context, make_model_input, parse_logs, parse_chat, parse_commands,
    context_to_input, utc, SOURCE_FIELDS, MODEL_COLUMNS,
)
from incident_generation.profile_tokens import profile


class PreprocessingTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.catalogue=load_catalogue()
        cls.temp=tempfile.TemporaryDirectory()
        cls.root=Path(cls.temp.name)
        build(cls.root/"candidate",4,42)
        cls.report=build_model_ready(cls.root/"candidate",cls.root/"ready")

    @classmethod
    def tearDownClass(cls):
        cls.temp.cleanup()

    def example(self,sid="CPU-01",config="base",seed=42):
        raw,target,audit=make_incident(self.catalogue,sid,config,random.Random(seed),"TEST")
        raw.update(surface(audit,random.Random(seed+7)))
        return raw,target,audit

    def test_log_formats_and_record_content(self):
        from datetime import datetime
        seen=set()
        for seed in range(40):
            raw,_,a=self.example(seed=seed)
            c=extract_context(raw);seen.add(a["surface"]["log_format"])
            logs=[e for e in c["events"] if e["source"]=="log"]
            refs=a["logs"];self.assertEqual(len(logs),len(refs))
            start=datetime.fromisoformat(a["start_time"].replace("Z","+00:00"))
            for e,r in zip(logs,refs):
                self.assertEqual((e["timestamp"],e["host"],e["service"],e["level"],e["message"]),
                                 (timestamp(start,r["t"]),r["host"],r["svc"],r["lvl"],r["msg"]))
        self.assertEqual(seen,set(FORMATS))

    def test_chat_and_multiline_commands_preserved(self):
        for sid in ("CPU-05","DB-02","AUTH-03","NET-02"):
            for seed in range(10):
                raw,_,a=self.example(sid,seed=seed)
                chat=parse_chat(raw["chat_transcript"])
                self.assertEqual([e["message"] for e in chat],[r["say"] for r in a["conversation"]])
                cmds=parse_commands(raw["commands_executed"])
                self.assertEqual([e["command"] for e in cmds],[r["cmd"] for r in a["commands"]])
                self.assertEqual([e["output"] for e in cmds],[r["out"] or "(no output)" for r in a["commands"]])

    def test_no_target_or_audit_leakage(self):
        raw,target,audit=self.example()
        baseline=make_model_input(raw)
        contaminated={**raw,**{k:"GOLD_SECRET" for k in target},
                      "scenario_id":"GOLD_SECRET","incident_type":"GOLD_SECRET",
                      "incident_id":"GOLD_SECRET","root_cause_status":"GOLD_SECRET",
                      "outcome_status":"GOLD_SECRET","audit":audit}
        self.assertEqual(baseline,make_model_input(contaminated))
        self.assertNotIn("GOLD_SECRET",baseline)

    def test_chronological_context_and_all_records(self):
        raw,_,a=self.example("AUTH-03")
        context=extract_context(raw); events=context["events"]
        self.assertEqual(len(events),len(a["logs"])+len(a["conversation"])+len(a["commands"]))
        self.assertEqual([utc(e["timestamp"]) for e in events],sorted(utc(e["timestamp"]) for e in events))
        serialized=context_to_input(context)
        self.assertEqual(context["first_timestamp"],events[0]["timestamp"])
        for e in events:
            if e["source"]=="command":
                self.assertIn(e["command"],serialized);self.assertIn(e["output"],serialized)
            else: self.assertIn(e["message"],serialized)

    def test_malformed_records_fail(self):
        for fn,value in ((parse_logs,"not a valid log"),(parse_chat,"bad chat"),
                         (parse_commands,"2031-03-04T01:02:03Z Ines: $ diagnostic")):
            with self.assertRaises(ValueError):fn(value)

    def test_parsed_entities_are_source_only(self):
        raw,_,_=self.example("DB-02")
        c=extract_context(raw); entities=c["entities"]
        for ip in entities["ipv4_addresses"]:
            self.assertTrue(any(ip in raw[k] for k in SOURCE_FIELDS))
        self.assertEqual(set(entities["hosts"]),{e["host"] for e in c["events"] if e["source"]=="log"})

    def test_dataset_splits_schema_and_repeatability(self):
        seen=set()
        for sp,n in (("train",60),("val",20),("test",20)):
            with (self.root/"ready"/f"{sp}.csv").open(newline="") as f:
                rows=list(csv.DictReader(f))
            self.assertEqual(len(rows),n)
            for r in rows:
                self.assertEqual(set(r),set(MODEL_COLUMNS))
                self.assertNotIn(r["input_text"],seen)
                seen.add(r["input_text"])
            with (self.root/"candidate"/f"{sp}.csv").open(newline="") as f:
                raw=list(csv.DictReader(f))
            self.assertEqual([r["incident_id"] for r in rows],[r["incident_id"] for r in raw])
            self.assertEqual([r["input_text"] for r in rows],[make_model_input(r) for r in raw])
        second=self.root/"ready2";build_model_ready(self.root/"candidate",second)
        for f in (self.root/"ready").iterdir():
            if f.name=="token_profile.json":continue
            self.assertEqual(f.read_bytes(),(second/f.name).read_bytes())

    def test_token_profiler_no_truncation_and_no_test_reference_loading(self):
        class FakeTokenizer:
            def __call__(self,strings,**kw):
                assert kw["truncation"] is False and kw["padding"] is False
                return {"input_ids":[list(range(len(s.split())+1)) for s in strings]}
        directory=self.root/"ready"
        r=profile(directory,"fake-for-unit-test",FakeTokenizer())
        self.assertEqual(set(r["splits"]),{"train","val"})
        self.assertEqual(r["splits"]["train"]["rows"],60)
        self.assertGreater(r["lengths_covering_train_and_val"]["max_input_observed"],64)
        (directory/"token_profile.json").unlink()


class SemanticRegressionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls): cls.catalogue=load_catalogue()
    def example(self,sid,config="base",seed=42):
        return make_incident(self.catalogue,sid,config,random.Random(seed),"TEST")
    def test_scope_limited_measurements(self):
        for sid,phrase,overclaim in (
            ("CPU-01","sampled GC counters","Neither increased traffic nor garbage collection"),
            ("DISK-04","sampled drive health checks passed","The drives were healthy"),
            ("NET-01","arguing against widespread packet loss","General packet loss was excluded"),
            ("NET-03","Reported link utilization","The link itself was not congested"),
            ("DB-02","observed rejected logins mapped","not from an attacker"),
        ):
            _,t,_=self.example(sid)
            self.assertIn(phrase,t["root_cause"]);self.assertNotIn(overclaim,t["root_cause"])
    def test_auth05_retention_and_scoped_log_check(self):
        for config in ("base","V2"):
            for seed in range(25):
                raw,t,a=self.example("AUTH-05",config,seed)
                ts={r["id"]:r["t"] for r in a["commands"]+a["logs"]}
                self.assertGreater(ts["C3"]-ts["L1"],20)
                self.assertIn("20-minute retention",raw["commands_executed"])
                self.assertIn("pre-disable log check",t["resolution"])
        raw,t,a=self.example("AUTH-05","V1")
        self.assertNotIn("20-minute retention",raw["commands_executed"])
        self.assertIn("owner-laptop",raw["commands_executed"])
    def test_net02_dns_and_response_evidence_scoped(self):
        raw,t,a=self.example("NET-02")
        self.assertIn(a["parameters"]["dns_old_ip"]+" decommissioned",raw["logs"])
        raw,t,_=self.example("NET-02","V2")
        self.assertIn("delay occurred after DNS",t["root_cause"])
        self.assertIn("precise cause",t["root_cause"])
