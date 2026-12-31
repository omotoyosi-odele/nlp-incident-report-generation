import csv
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

from incident_generation.training import Config,encode_rows,load_train_val,MODEL_COLUMNS
from incident_generation.report_metrics import parse_sections,score_pair,aggregate,by_family,family_macro
from incident_generation.evaluate import create_review, prediction_map

class FakeTokenizer:
    def __init__(self):self.calls=[]
    def __call__(self,strings,**kwargs):
        self.calls.append((strings,kwargs))
        assert kwargs["truncation"] is False and kwargs["padding"] is False
        ids=[list(range(len(s.split())+1)) for s in strings]
        return {"input_ids":ids,"attention_mask":[[1]*len(seq) for seq in ids]}

class FakeScorer:
    def score(self,reference,prediction):
        # Unit-test aggregation/path handling, not an actual ROUGE implementation.
        value=float(reference==prediction)
        return {k:SimpleNamespace(fmeasure=value) for k in ("rouge1","rouge2","rougeL")}

class TrainingFlowTests(unittest.TestCase):
    def row(self,ident="a"):
        return {"incident_id":ident,"input_text":"observations only","target_text":"Root cause: fault Resolution: fix Preventive action: review"}
    def test_no_truncation_or_padding_before_collation(self):
        tok=FakeTokenizer()
        f,report=encode_rows([self.row()],tok,Config(),include_labels=True)
        self.assertEqual(len(tok.calls),2)
        self.assertEqual(set(f[0]),{"input_ids","attention_mask","labels"})
        self.assertEqual(report["max_input"],3)
        self.assertEqual(f[0]["labels"],list(range(len(self.row()["target_text"].split())+1)))
    def test_inference_does_not_tokenize_reference(self):
        tok=FakeTokenizer()
        f,r=encode_rows([self.row()],tok,Config(),include_labels=False)
        self.assertEqual(len(tok.calls),1)
        self.assertNotIn("labels",f[0])
        self.assertIsNone(r["max_target"])
        self.assertEqual(tok.calls[0][0],[self.row()["input_text"]])
    def test_input_overflow_fails_without_truncation(self):
        with self.assertRaisesRegex(ValueError,"no truncation performed"):
            encode_rows([self.row()],FakeTokenizer(),Config(input_limit=2),include_labels=True)
    def test_target_overflow_fails_when_training(self):
        with self.assertRaisesRegex(ValueError,"target"):
            encode_rows([self.row()],FakeTokenizer(),Config(target_limit=2),include_labels=True)
    def test_training_split_loader_never_needs_test(self):
        with tempfile.TemporaryDirectory() as tmp:
            p=Path(tmp)
            for split in ("train","val"):
                row=self.row(split)
                row["input_text"]+=split
                with (p/f"{split}.csv").open("w",newline="") as f:
                    w=csv.DictWriter(f,fieldnames=MODEL_COLUMNS);w.writeheader();w.writerow(row)
            (p/"preprocessing_report.json").write_text(json.dumps({"splits":{"train":{"rows":1},"val":{"rows":1}}}))
            self.assertFalse((p/"test.csv").exists())
            tr,va=load_train_val(p)
            self.assertEqual((tr[0]["incident_id"],va[0]["incident_id"]),("train","val"))
    def test_section_parser_for_t5_collapsed_whitespace(self):
        sec,complete=parse_sections(self.row()["target_text"])
        self.assertTrue(complete)
        self.assertEqual(sec["resolution"],"fix")
        self.assertFalse(parse_sections("Root cause: fault Resolution: fix")[1])
        self.assertFalse(parse_sections("Resolution: fix Root cause: fault Preventive action: review")[1])
        self.assertFalse(parse_sections("Root cause: fault Resolution: Preventive action: review")[1])
    def test_missing_section_zero_and_group_macro(self):
        a=self.row("a");b=self.row("b");c=self.row("c")
        scorer=FakeScorer()
        good=score_pair(a["target_text"],a["target_text"],scorer)
        bad=score_pair(a["target_text"],"Root cause: fault",scorer)
        self.assertEqual(bad["resolution_rougeL"],0)
        self.assertEqual(bad["complete_sections"],0)
        self.assertEqual(good["complete_sections"],1)
        rows=[{"incident_id":"a","metrics":good},{"incident_id":"b","metrics":good},{"incident_id":"c","metrics":bad}]
        m=aggregate(rows);self.assertAlmostEqual(m["rougeL"],2/3)
        groups=by_family(rows,{"a":{"scenario_id":"S1"},"b":{"scenario_id":"S1"},"c":{"scenario_id":"S2"}})
        self.assertAlmostEqual(family_macro(groups)["rougeL"],.5)
    def test_blinded_review_covers_groups_and_pairs_by_incident(self):
        rows=[self.row(str(i)) for i in range(6)]
        meta={r["incident_id"]:{"scenario_id":"S"+str(i//3),"configuration":str(i%3),"root_cause_status":"confirmed","outcome_status":"resolved"} for i,r in enumerate(rows)}
        p0=[{"incident_id":r["incident_id"],"prediction":"baseline-"+r["incident_id"]} for r in rows]
        p1=[{"incident_id":r["incident_id"],"prediction":"trained-"+r["incident_id"]} for r in reversed(rows)]
        with tempfile.TemporaryDirectory() as tmp:
            p=Path(tmp);n=create_review(rows,meta,p0,p1,p,seed=42)
            self.assertEqual(n,6)
            key={r["incident_id"]:r for r in json.loads((p/"review_key.json").read_text())}
            with (p/"paired_review.csv").open(newline="") as f:paired=list(csv.DictReader(f))
            for r in paired:
                ident=r["incident_id"]
                self.assertEqual(set((r["candidate_A"],r["candidate_B"])),{f"baseline-{ident}",f"trained-{ident}"})
                self.assertEqual(r["candidate_A"].startswith("trained-"),key[ident]["A"]=="fine_tuned")
                self.assertEqual(r["A_root_cause_supported"],"")
    def test_prediction_join_rejects_missing_ids(self):
        with self.assertRaises(ValueError):prediction_map([], [self.row()])
