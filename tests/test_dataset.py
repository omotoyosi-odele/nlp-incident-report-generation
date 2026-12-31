import csv
import json
import random
import tempfile
import unittest
from collections import Counter
from pathlib import Path

from incident_generation.build_dataset import (
    DROP_FAMILIES, EXTRA_FAMILIES, SPLITS, FORMATS, build, 
    drop_failed_attempt, add_failed_attempt, fingerprint, surface,
)
from incident_generation.generate import (
    SUPPORTED, RAW_FIELDS, TARGET_FIELDS, load_catalogue, make_incident, validate,
)


class DatasetTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.temp=tempfile.TemporaryDirectory()
        cls.path=Path(cls.temp.name)
        cls.catalogue=load_catalogue()
        cls.report=build(cls.path,4,42)
        cls.audits={s:[json.loads(l) for l in (cls.path/f"{s}_audit.jsonl").read_text().splitlines()] for s in SPLITS}
        cls.rows={}
        for split in SPLITS:
            with (cls.path/f"{split}.csv").open(newline="",encoding="utf-8") as f:
                cls.rows[split]=list(csv.DictReader(f))

    @classmethod
    def tearDownClass(cls):
        cls.temp.cleanup()

    def sample(self,sid,config="base",seed=42):
        return make_incident(self.catalogue,sid,config,random.Random(seed),"TEST")[2]

    def test_split_by_family_and_category(self):
        families={s:{a["scenario_id"] for a in self.audits[s]} for s in SPLITS}
        self.assertEqual([len(families[s]) for s in SPLITS],[15,5,5])
        self.assertEqual(set.union(*families.values()),set(SUPPORTED))
        self.assertEqual(sum(map(len,families.values())),len(SUPPORTED))
        for split in SPLITS:
            counts=Counter(self.catalogue[f]["category"] for f in families[split])
            self.assertEqual(len(counts),5)
            self.assertEqual(set(counts.values()),{3 if split=="train" else 1})

    def test_config_weights(self):
        for split in SPLITS:
            counts=Counter((a["scenario_id"],a["configuration"]) for a in self.audits[split])
            for (_,config),n in counts.items():
                self.assertEqual(n,2 if config=="base" else 1)
            self.assertEqual(len(self.rows[split]),60 if split=="train" else 20)

    def test_source_column_allowlist_and_audit_join(self):
        for split in SPLITS:
            rows=self.rows[split]; audits={a["incident_id"]:a for a in self.audits[split]}
            self.assertEqual(set(audits),{r["incident_id"] for r in rows})
            for row in rows:
                self.assertEqual(set(row),set(RAW_FIELDS)|set(TARGET_FIELDS))
                a=audits[row["incident_id"]]
                validate(a)
                for target in TARGET_FIELDS:
                    self.assertEqual(row[target]," ".join(c["text"] for c in a["ground_truth"][target]))

    def test_exact_canonical_uniqueness_and_noise_invariance(self):
        audits=sum(self.audits.values(),[])
        self.assertEqual(len({fingerprint(a) for a in audits}),len(audits))
        for a in audits:
            self.assertEqual(a["canonical_sha256"],fingerprint(a))

    def test_control_transformations_across_seeds(self):
        for sid,fn,delta in [(s,drop_failed_attempt,-1) for s in DROP_FAMILIES]+[(s,add_failed_attempt,1) for s in EXTRA_FAMILIES]:
            for seed in range(20):
                a=self.sample(sid,seed=seed)
                n=len(a["interventions"]); statuses=(a["root_cause_status"],a["outcome_status"])
                fn(a);validate(a)
                self.assertEqual(len(a["interventions"]),n+delta)
                self.assertEqual((a["root_cause_status"],a["outcome_status"]),statuses)

    def test_authentication_identity_variation(self):
        for sid in ("AUTH-02","AUTH-03"):
            self.assertGreater(len({fingerprint(self.sample(sid,"V1",i)) for i in range(30)}),25)

    def test_surface_formats_keep_original_records(self):
        seen=set()
        for seed in range(40):
            a=self.sample("CPU-01")
            raw=surface(a,random.Random(seed));validate(a)
            fmt=a["surface"]["log_format"];seen.add(fmt)
            if fmt=="json_lines":
                self.assertEqual([json.loads(l)["message"] for l in raw["logs"].splitlines()],[r["msg"] for r in a["logs"]])
            for c in a["commands"]:
                self.assertIn(c["cmd"],raw["commands_executed"])
                self.assertIn(c["out"] or "(no output)",raw["commands_executed"])
            for m in a["conversation"]:
                self.assertIn(m["say"],raw["chat_transcript"])
        self.assertEqual(seen,set(FORMATS))

    def test_review_samples_exclude_test(self):
        with (self.path/"review_samples.csv").open(newline="",encoding="utf-8") as f:
            review=list(csv.DictReader(f))
        self.assertEqual({r["split"] for r in review},{"train","val"})
        self.assertEqual(len({(r["scenario_id"],r["configuration"]) for r in review}),60)

    def test_repeatability(self):
        with tempfile.TemporaryDirectory() as tmp:
            p=Path(tmp)
            build(p,4,42)
            for f in self.path.iterdir():
                self.assertEqual(f.read_bytes(),(p/f.name).read_bytes(),f.name)

    def test_invalid_sample_count(self):
        with self.assertRaises(ValueError):
            build(self.path,5,42)
