import csv
import json
import random
import tempfile
import unittest
from collections import Counter
from copy import deepcopy
from pathlib import Path

from incident_generation.generate import (
    CONFIGURATIONS, RAW_FIELDS, SUPPORTED, TARGET_FIELDS,
    generate, load_catalogue, make_incident, minute, validate,
)


class GeneratorTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.catalogue = load_catalogue()

    def sample(self, scenario, config, seed=42):
        return make_incident(self.catalogue, scenario, config, random.Random(seed), "PILOT_00001")

    def test_catalogue_is_not_mutated(self):
        before = deepcopy(self.catalogue)
        for scenario in SUPPORTED:
            for config in CONFIGURATIONS:
                self.sample(scenario, config)
        self.assertEqual(before, self.catalogue)

    def test_sources_and_targets_are_separate(self):
        raw, targets, audit = self.sample("CPU-01", "base")
        self.assertEqual(set(raw), set(RAW_FIELDS))
        self.assertEqual(set(targets), set(TARGET_FIELDS))
        self.assertIn("scenario_id", audit)
        self.assertIn("ground_truth", audit)
        self.assertNotIn("CPU-01", raw["logs"])
        self.assertNotIn("true_cause", raw["chat_transcript"])
        self.assertIn("Output:", raw["commands_executed"])

    def test_cpu01_base_rollback_verified(self):
        raw, target, audit = self.sample("CPU-01", "base")
        self.assertEqual(audit["root_cause_status"], "confirmed")
        self.assertEqual(audit["outcome_status"], "resolved")
        self.assertIn("regular-expression matching", target["root_cause"])
        self.assertIn("jstack", raw["commands_executed"])
        self.assertEqual(audit["interventions"][1]["result"], "effective")
        times = {r["id"]: r["t"] for k in ("logs", "conversation", "commands") for r in audit[k]}
        self.assertEqual(times["M6"] - times["C4"], 30)

    def test_cpu01_no_thread_dump_no_confirmed_mechanism(self):
        raw, target, audit = self.sample("CPU-01", "V1")
        self.assertNotIn("jstack", raw["commands_executed"])
        self.assertNotIn("every busy thread is inside the pattern matcher", raw["chat_transcript"])
        self.assertNotIn("E4", [e["id"] for e in audit["evidence"]])
        self.assertEqual(audit["root_cause_status"], "partially_confirmed")
        self.assertIn("not established", target["root_cause"])
        self.assertEqual(audit["outcome_status"], "resolved")

    def test_cpu01_no_verification_no_success_claim(self):
        raw, target, audit = self.sample("CPU-01", "V2")
        self.assertEqual(audit["outcome_status"], "unverified")
        self.assertNotIn("half an hour", raw["chat_transcript"])
        self.assertNotIn("lowered CPU", target["resolution"])
        self.assertIn("not verified", target["resolution"])
        self.assertEqual(audit["interventions"][1]["result"], "unverified")

    def test_cpu05_base_uncertain(self):
        raw, target, audit = self.sample("CPU-05", "base")
        self.assertEqual(audit["root_cause_status"], "unconfirmed")
        self.assertIn("root cause is unconfirmed", target["root_cause"])
        self.assertIn("cannot be credited", target["resolution"])
        self.assertEqual(audit["interventions"][0]["result"], "unattributable")

    def test_cpu05_migration_isolated(self):
        raw, target, audit = self.sample("CPU-05", "V1")
        times = {r["id"]: r["t"] for k in ("logs", "conversation", "commands") for r in audit[k]}
        self.assertGreater(times["L3"], times["M5"])
        self.assertIn("continued running", target["root_cause"])
        self.assertEqual(audit["interventions"][0]["result"], "effective")
        self.assertEqual(audit["parameters"]["event_gap"], "migration_first")

    def test_cpu05_job_ends_before_recovery(self):
        raw, target, audit = self.sample("CPU-05", "V2")
        times = {r["id"]: r["t"] for k in ("logs", "conversation", "commands") for r in audit[k]}
        self.assertLess(times["L3"], times["C3"])
        self.assertLess(times["C5"], times["L4"])
        self.assertIn("despite persistent steal", target["root_cause"])
        self.assertIn("cannot be credited", target["resolution"])
        self.assertNotIn("one minute before the move", raw["chat_transcript"])
        self.assertEqual(audit["outcome_status"], "recovered_unattributed")
        p = audit["parameters"]
        self.assertEqual(p["post_idle"] + 14 + 4 + p["steal"], 100)

    def test_cpu02_cache_variant_has_diagnostic_evidence(self):
        base, base_target, base_audit = self.sample("CPU-02", "base")
        raw, targets, audit = self.sample("CPU-02", "V1")
        self.assertIn("no heap dump exists", base_target["root_cause"])
        self.assertNotIn("76%", base["commands_executed"])
        self.assertIn("76%", raw["commands_executed"])
        self.assertIn("ResponseCache", targets["root_cause"])
        self.assertEqual(audit["root_cause_status"], "confirmed")
        self.assertEqual(audit["outcome_status"], "mitigated_temporarily")

    def test_cpu02_relapse_is_not_successful_resolution(self):
        raw, targets, audit = self.sample("CPU-02", "V2")
        self.assertIn("but they're back", raw["chat_transcript"])
        self.assertIn("did not resolve", targets["resolution"])
        self.assertNotIn("GC time fell below 5%", str(audit["evidence"]))
        self.assertEqual(audit["outcome_status"], "unresolved")
        self.assertEqual(audit["interventions"][1]["result"], "ineffective")

    def test_cpu03_throttle_ratio_and_host_cpu(self):
        raw, targets, audit = self.sample("CPU-03", "base")
        p = audit["parameters"]
        self.assertAlmostEqual(100*p["throttled"]/p["periods"], p["throttle_pct"], delta=0.02)
        self.assertLessEqual(2*p["limit_new"], p["limit_old"])
        self.assertIn("scheduling periods", raw["chat_transcript"])
        self.assertIn("spare CPU", targets["root_cause"])

    def test_cpu03_no_configuration_record(self):
        raw, targets, audit = self.sample("CPU-03", "V1")
        self.assertNotIn("applied profile", raw["logs"])
        self.assertNotIn("Profile ", targets["root_cause"])
        self.assertIn("source of the low limit is unknown", targets["root_cause"])
        self.assertEqual(audit["root_cause_status"], "partially_confirmed")
        self.assertEqual(audit["outcome_status"], "resolved")

    def test_cpu03_residual_latency_is_partial(self):
        raw, targets, audit = self.sample("CPU-03", "V2")
        self.assertGreater(audit["parameters"]["p99_residual"], 2000)
        self.assertIn("some probes time out", raw["chat_transcript"])
        self.assertIn("residual deadline breaches remain unexplained", targets["root_cause"])
        self.assertNotIn("probes green", raw["chat_transcript"])
        self.assertEqual(audit["interventions"][1]["result"], "partially_effective")
        self.assertEqual(audit["outcome_status"], "partially_resolved")

    def test_cpu04_genuine_demand_variant(self):
        raw, targets, audit = self.sample("CPU-04", "V1")
        self.assertIn("attempt=1", raw["logs"])
        self.assertNotIn("429 returned", raw["logs"])
        self.assertNotIn("ratelimit set", raw["commands_executed"])
        self.assertIn("Genuine demand", targets["root_cause"])
        self.assertIn("without rate limiting", targets["resolution"])
        self.assertEqual(audit["outcome_status"], "resolved")
        self.assertEqual(len(audit["interventions"]), 1)
        self.assertEqual(audit["interventions"][0]["result"], "effective")

    def test_cpu04_missing_diagnostics_preserves_uncertainty(self):
        raw, targets, audit = self.sample("CPU-04", "V2")
        self.assertNotIn("attempt=", raw["logs"])
        self.assertNotIn("stats total distinct:op_id", raw["commands_executed"])
        self.assertNotIn("same op ids", raw["chat_transcript"])
        self.assertIn("competing explanations", targets["root_cause"])
        self.assertEqual(audit["root_cause_status"], "unconfirmed")

    def test_all_configurations_match_catalogue_certainty_and_outcome(self):
        for scenario in SUPPORTED:
            specs = {v["id"]: v for v in self.catalogue[scenario]["variants"]}
            for config in CONFIGURATIONS:
                _, _, audit = self.sample(scenario, config)
                spec = self.catalogue[scenario] if config == "base" else specs[config]
                self.assertEqual(audit["root_cause_status"], spec["root_cause_status"])
                self.assertEqual(audit["outcome_status"], spec["outcome_status"])

    def test_db01_counterfactual_pool_capacity(self):
        raw, targets, audit = self.sample("DB-01", "V1")
        self.assertIn("count(distinct query)", raw["commands_executed"])
        self.assertNotIn("deployctl rollback", raw["commands_executed"])
        self.assertIn("undersized", targets["root_cause"])
        self.assertEqual(audit["interventions"][1]["action"], "Expand application pool")

    def test_db01_truncated_record(self):
        raw, targets, audit = self.sample("DB-01", "V2")
        self.assertNotIn("same errors again", raw["chat_transcript"])
        self.assertNotIn("rollback", raw["commands_executed"])
        self.assertIn("cause is unconfirmed", targets["root_cause"])
        self.assertIn("not verified", targets["resolution"])
        self.assertEqual(audit["outcome_status"], "unverified")
        self.assertEqual(len(audit["interventions"]), 1)

    def test_db02_counterfactual_restart_worsens(self):
        raw, targets, audit = self.sample("DB-02", "V1")
        self.assertIn("rejected; retained version", raw["commands_executed"])
        self.assertIn("all pods now reject", raw["chat_transcript"])
        self.assertNotIn("zero rejects", raw["chat_transcript"])
        self.assertIn("outage worsened", targets["resolution"])
        self.assertEqual(audit["outcome_status"], "unresolved")

    def test_db02_no_credential_version_evidence(self):
        raw, targets, audit = self.sample("DB-02", "V2")
        self.assertNotIn("rotated db/", raw["logs"])
        self.assertNotIn("printenv DB_SECRET_VERSION", raw["commands_executed"])
        self.assertIn("stale credential is plausible", targets["root_cause"])
        self.assertEqual(audit["outcome_status"], "resolved")

    def test_db03_stale_alias_variant(self):
        raw, targets, audit = self.sample("DB-03", "V1")
        self.assertIn("alias still resolves", raw["chat_transcript"])
        self.assertIn("none of them can write", raw["chat_transcript"])
        self.assertEqual(audit["interventions"][0]["result"], "ineffective")
        self.assertIn("stale alias", targets["resolution"])
        self.assertEqual(audit["outcome_status"], "unresolved")

    def test_db03_final_service_verified(self):
        raw, targets, audit = self.sample("DB-03", "V2")
        self.assertIn("write check succeeded", raw["logs"])
        self.assertIn("DB_HOST=", raw["commands_executed"])
        self.assertIn("then passed write checks", targets["resolution"])
        self.assertEqual(audit["outcome_status"], "resolved")
        self.assertEqual(len(audit["interventions"]), 2)

    def test_db04_no_diagnostic_does_not_assert_restart(self):
        raw, targets, audit = self.sample("DB-04", "V1")
        self.assertNotIn("pending_restart", raw["commands_executed"])
        self.assertNotIn("needs a full restart", raw["chat_transcript"])
        self.assertIn("reason was not established", targets["resolution"])
        self.assertEqual(audit["interventions"][0]["result"], "ineffective")

    def test_db04_restart_activates_limit(self):
        raw, targets, audit = self.sample("DB-04", "V2")
        p = audit["parameters"]
        self.assertLess(p["rep_before"]*p["pool_old"], p["limit"])
        self.assertGreater(p["rep_after"]*p["pool_old"], p["limit"])
        self.assertLess(p["conns_after_restart"], p["limit_new"])
        self.assertLess(p["conns_after"], p["limit"]*0.85)
        self.assertIn("dbctl restart", raw["commands_executed"])
        self.assertNotIn("DB_POOL=", raw["commands_executed"])
        self.assertIn("original pools", targets["resolution"])
        self.assertEqual(len(audit["interventions"]), 1)

    def test_db05_firewall_evidence_only_changes_certainty(self):
        raw, targets, audit = self.sample("DB-05", "V1")
        self.assertIn("idle_timeout=3600s", raw["logs"])
        self.assertEqual(audit["root_cause_status"], "confirmed")
        self.assertEqual(audit["outcome_status"], "unverified")
        self.assertIn("effect is unverified", targets["resolution"])

    def test_db05_long_verification_does_not_confirm_cause(self):
        raw, targets, audit = self.sample("DB-05", "V2")
        self.assertIn("three full days clean", raw["chat_transcript"])
        self.assertIn("root cause is unconfirmed", targets["root_cause"])
        self.assertIn("mitigation was verified", targets["resolution"])
        self.assertEqual(audit["outcome_status"], "resolved")
        self.assertEqual(audit["interventions"][0]["result"], "effective")

    def test_time_expressions_multiplication_and_fractional_minutes(self):
        self.assertEqual(minute("120 + 2 * refill_min", {"refill_min": 25}), 170)
        self.assertEqual(minute("-gap_min", {"gap_min": 65}), -65)
        self.assertEqual(minute(0.1, {}), 0.1)
        with self.assertRaises(ValueError):
            minute("2 ** 3", {})

    def test_disk01_missing_handle_and_recurrence(self):
        r,t,a = self.sample("DISK-01","V1")
        self.assertNotIn("lsof",r["commands_executed"])
        self.assertIn("no file-handle listing",t["root_cause"])
        r,t,a = self.sample("DISK-01","V2")
        self.assertNotIn("--persist",r["commands_executed"])
        self.assertIn("usage began rising again",t["resolution"])
        self.assertEqual(a["outcome_status"],"mitigated_temporarily")

    def test_disk02_permissions_and_missing_inode_measurement(self):
        r,t,a = self.sample("DISK-02","V1")
        self.assertIn("cleanup completed successfully",r["logs"])
        self.assertIn("next cleanup run to succeed",t["resolution"])
        r,t,a = self.sample("DISK-02","V2")
        self.assertNotIn("df -i",r["commands_executed"])
        self.assertIn("no direct inode measurement",t["root_cause"])
        self.assertEqual(a["root_cause_status"],"unconfirmed")

    def test_disk03_live_slot_and_missing_verification(self):
        r,t,a = self.sample("DISK-03","V1")
        self.assertNotIn("pg_drop_replication_slot",r["commands_executed"])
        self.assertIn("active slot was not dropped",t["resolution"])
        r,t,a = self.sample("DISK-03","V2")
        self.assertIn("pg_drop_replication_slot",r["commands_executed"])
        self.assertIn("reclaimed space and sustained recovery were not verified",t["resolution"])

    def test_disk04_extension_and_absent_hypervisor_access(self):
        r,t,a = self.sample("DISK-04","V1")
        self.assertIn("write verification succeeded",r["logs"])
        self.assertNotIn("Insufficient free space",r["commands_executed"])
        r,t,a = self.sample("DISK-04","V2")
        self.assertNotIn("out-of-data-space mode",r["logs"])
        self.assertNotIn("lvs -o",r["commands_executed"])
        self.assertIn("Hypervisor state is unknown",t["root_cause"])

    def test_disk05_evidence_before_cleanup_and_recurrence(self):
        r,t,a = self.sample("DISK-05","V1")
        self.assertIn(".spill",r["commands_executed"])
        self.assertIn("accounted for the recovered space",t["root_cause"])
        r,t,a = self.sample("DISK-05","V2")
        self.assertIn("files were never inspected",t["root_cause"])
        self.assertIn("following night",t["resolution"])

    def test_net01_missing_packet_test_and_residual_udp(self):
        r,t,a = self.sample("NET-01","V1")
        self.assertNotIn("ping -M do",r["commands_executed"])
        self.assertIn("not directly tested",t["root_cause"])
        r,t,a = self.sample("NET-01","V2")
        self.assertIn("UDP video feed remained impaired",t["resolution"])
        self.assertEqual(a["outcome_status"],"partially_resolved")

    def test_net02_no_followup_and_slow_server(self):
        r,t,a = self.sample("NET-02","V1")
        self.assertNotIn("resolvctl-fleet",r["commands_executed"])
        self.assertIn("effect was not verified",t["resolution"])
        r,t,a = self.sample("NET-02","V2")
        self.assertIn("dns=0.003",r["commands_executed"])
        self.assertNotIn("phase=resolve",r["logs"])
        self.assertIn("delay occurred after DNS",t["root_cause"])

    def test_net03_dominant_host_and_missing_recurrence(self):
        r,t,a = self.sample("NET-03","V1")
        self.assertGreater(a["parameters"]["heavy_entries"],a["parameters"]["ct_new"]/2)
        self.assertIn("dominant source",t["root_cause"])
        r,t,a = self.sample("NET-03","V2")
        self.assertEqual(r["logs"].count("table full"),1)
        self.assertIn("no recurrence measurement",t["resolution"])

    def test_net04_manual_intervention_and_cable(self):
        r,t,a = self.sample("NET-04","base")
        self.assertEqual(a["interventions"][0]["performed_by"],["M3"])
        self.assertEqual(a["interventions"][0]["cmd"],[])
        r,t,a = self.sample("NET-04","V1")
        self.assertIn("master",r["commands_executed"])
        self.assertIn("replacement and rejoining restored redundancy",t["resolution"])
        r,t,a = self.sample("NET-04","V2")
        self.assertNotIn("rx_crc_errors",r["commands_executed"])
        self.assertIn("no CRC measurement",t["root_cause"])

    def test_net05_provider_confirmation_and_unattributed_recovery(self):
        r,t,a = self.sample("NET-05","V1")
        self.assertIn("Provider confirmed",t["root_cause"])
        self.assertIn("when provider maintenance ended",t["resolution"])
        r,t,a = self.sample("NET-05","V2")
        self.assertIn("without explanation",t["resolution"])
        self.assertIn("unconfirmed",t["root_cause"])

    def test_auth01_single_source_and_unknown_compromise(self):
        r,t,a = self.sample("AUTH-01","V1")
        self.assertIn("ips=1 users=1",r["commands_executed"])
        self.assertNotIn("challenge enable",r["commands_executed"])
        self.assertIn("single-source brute-force pattern",t["root_cause"])
        r,t,a = self.sample("AUTH-01","V2")
        self.assertNotIn("accountctl contain",r["commands_executed"])
        self.assertIn("compromise and successful logins remain unassessed",t["resolution"])

    def test_auth02_external_source_and_truncation(self):
        r,t,a = self.sample("AUTH-02","V1")
        self.assertNotIn("crontab",r["commands_executed"])
        self.assertIn("unidentified external source",t["root_cause"])
        r,t,a = self.sample("AUTH-02","V2")
        self.assertIn("crontab -r",r["commands_executed"])
        self.assertIn("future lockouts stopped is unverified",t["resolution"])

    def test_auth03_unmeasured_offset_and_step_acceptance(self):
        r,t,a = self.sample("AUTH-03","base")
        from datetime import datetime
        start=datetime.fromisoformat(a["start_time"].replace("Z","+00:00"))
        self.assertEqual(a["parameters"]["epoch_good"],int(start.timestamp())+15*60)
        r,t,a = self.sample("AUTH-03","V1")
        self.assertNotIn("date +%s",r["commands_executed"])
        self.assertIn("initial offset was not measured",t["root_cause"])
        r,t,a = self.sample("AUTH-03","V2")
        self.assertIn("200 OK",r["commands_executed"])
        self.assertIn("login recovery was verified",t["resolution"])

    def test_auth04_key_verification_and_residual_stale_gateways(self):
        r,t,a = self.sample("AUTH-04","base")
        self.assertTrue(next(e for e in a["evidence"] if e["id"]=="E6")["absent"])
        r,t,a = self.sample("AUTH-04","V1")
        self.assertIn("returned to baseline",t["resolution"])
        r,t,a = self.sample("AUTH-04","V2")
        self.assertIn("still hold",t["resolution"])
        self.assertEqual(a["outcome_status"],"partially_resolved")

    def test_auth05_owner_evidence_and_effective_containment(self):
        r,t,a = self.sample("AUTH-05","V1")
        self.assertIn("owner-laptop",r["commands_executed"])
        self.assertIn("saved old password",t["root_cause"])
        self.assertEqual(a["interventions"][0]["result"],"unattributable")
        r,t,a = self.sample("AUTH-05","V2")
        self.assertIn("origin remains unconfirmed",t["resolution"])
        self.assertEqual(a["interventions"][0]["result"],"effective")

    def test_absent_evidence_cannot_support_positive_fact(self):
        _,_,audit=self.sample("AUTH-04","base")
        audit["ground_truth"]["resolution"][0]["ev"]=["E6"]
        with self.assertRaises(ValueError):
            validate(audit)

    def test_all_catalogue_base_parameter_constraints(self):
        # Explicit implementation of the catalogue constraints, not eval().
        checks={
            "CPU-01":lambda p:p["cpu_after"]<p["cpu_peak"]-40 and int(p["prev_bundle"][3:])<int(p["bundle"][3:]),
            "CPU-02":lambda p:p["gc_pct"]<p["cpu_peak"] and p["heap_post_gb"]<=p["heap_used_gb"],
            "CPU-03":lambda p:p["limit_new"]*2<=p["limit_old"] and p["p99_bad"]>2000 and p["p99_ok"]<2000,
            "CPU-04":lambda p:p["cpu_after"]<p["cpu_peak"]-20 and p["uniq_ops"]<p["rps_bad"]/2,
            "CPU-05":lambda p:p["hv_a"]!=p["hv_b"] and p["steal"]+44+9+p["idle"]==100,
            "DB-01":lambda p:p["db_conns"]<.7*p["db_max"] and p["leaked"]>.8*p["pool"],
            "DB-02":lambda p:p["old_pod_ip"]!=p["new_pod_ip"] and p["old_age_d"]>=1,
            "DB-03":lambda p:p["old_ip"]!=p["new_ip"] and p["old_db"]!=p["new_db"],
            "DB-04":lambda p:p["rep_before"]*p["pool_old"]<p["limit"]<p["rep_after"]*p["pool_old"] and p["conns_after"]<.85*p["limit"],
            "DB-05":lambda p:p["gap_min"]>20 and p["ka"]<min(p["idle_a"],p["idle_b"]) and p["gap_min"]*60>max(p["idle_a"],p["idle_b"]),
            "DISK-01":lambda p:p["held_gb"]+p["du_gb"]==p["size_gb"],
            "DISK-02":lambda p:p["files"]<p["inodes"] and p["used_pct"]<90 and p["dir"].startswith(p["mount"]),
            "DISK-03":lambda p:p["base_gb"]+p["wal_gb"]<p["vol_gb"] and p["used_after"]<50 and p["freed_first"]<p["wal_gb"],
            "DISK-04":lambda p:p["virt_tb"]>p["pool_tb"] and p["guest"]!=p["guest_b"],
            "DISK-05":lambda p:p["dir"].startswith(p["mount"]),
            "NET-01":lambda p:p["fit"]<p["big"] and p["mss"]<p["mtu"],
            "NET-02":lambda p:p["to_old"]<5 and p["to_new"]>p["slow_total"] and p["dns_old_ip"]!=p["dns_ok_ip"],
            "NET-03":lambda p:p["fail_after"]<p["fail_before"]/2,
            "NET-04":lambda p:len({p["host"],p["peer_a"],p["peer_b"]})==3 and p["nic_ok"]!=p["nic_bad"] and p["crc_b"]>p["crc_a"],
            "NET-05":lambda p:p["rtt_new"]>p["rtt_old"]*1.8 and p["calls"]*p["rtt_new"]>5000 and p["calls"]*p["rtt_old"]<5000,
            "AUTH-01":lambda p:p["fail_base"]*2<p["fail_after"]<p["fail_peak"]/3 and p["blocked"]<p["ips"]/10 and p["ips"]*3<=p["fail_peak"]*10,
            "AUTH-02":lambda p:p["cred_age_d"]>=1,
            "AUTH-03":lambda p:p["good"]!=p["bad"] and p["offset_mid"]>40 and p["ntp_old"]!=p["ntp_new"],
            "AUTH-04":lambda p:p["n_stale"]<p["n_gw"] and p["kid_old"]!=p["kid_new"] and p["gw_bad"]!=p["gw_ok"],
            "AUTH-05":lambda p:p["gap"]>5,
        }
        self.assertEqual(set(checks),set(SUPPORTED))
        for seed in range(100):
            for scenario in SUPPORTED:
                _,_,a=self.sample(scenario,"base",seed)
                self.assertTrue(checks[scenario](a["parameters"]),(scenario,seed))

    def test_hypothesis_link_validation(self):
        _,_,a=self.sample("CPU-01","base")
        a["evidence"][0]["supports"]=["nonexistent"]
        with self.assertRaises(ValueError):
            validate(a)

    def test_validation_rejects_broken_evidence(self):
        _, _, audit = self.sample("CPU-01", "base")
        audit["evidence"][0]["src"].append("missing_record")
        with self.assertRaises(ValueError):
            validate(audit)

    def test_validation_rejects_broken_claim(self):
        _, _, audit = self.sample("CPU-01", "base")
        audit["ground_truth"]["root_cause"][0]["ev"].append("missing_evidence")
        with self.assertRaises(ValueError):
            validate(audit)

    def test_validation_rejects_outcome_with_no_later_evidence(self):
        _, _, audit = self.sample("CPU-01", "base")
        audit["interventions"][1]["judged_by"] = ["E2"]
        with self.assertRaises(ValueError):
            validate(audit)

    def test_time_parser_rejects_arbitrary_code(self):
        with self.assertRaises(ValueError):
            minute("__import__('os').system('echo nope')", {})

    def test_seed_reproducibility_csv_and_audit(self):
        with tempfile.TemporaryDirectory() as tmp:
            p1, p2 = Path(tmp) / "one", Path(tmp) / "two"
            generate(p1, 2, 42)
            generate(p2, 2, 42)
            for name in ("incidents.csv", "audit.jsonl"):
                self.assertEqual((p1 / name).read_bytes(), (p2 / name).read_bytes())
            with (p1 / "incidents.csv").open(newline="") as f:
                rows = list(csv.DictReader(f))
            audits = [json.loads(x) for x in (p1 / "audit.jsonl").read_text().splitlines()]
            self.assertEqual(len(rows), len(SUPPORTED) * len(CONFIGURATIONS) * 2)
            self.assertEqual([r["incident_id"] for r in rows], [a["incident_id"] for a in audits])
            self.assertEqual(Counter((a["scenario_id"], a["configuration"]) for a in audits), Counter({(s, c): 2 for s in SUPPORTED for c in CONFIGURATIONS}))

    def test_100_seeds_all_configurations(self):
        for seed in range(100):
            for scenario in SUPPORTED:
                for config in CONFIGURATIONS:
                    raw, targets, audit = self.sample(scenario, config, seed)
                    validate(audit)
                    for text in (*raw.values(), *targets.values()):
                        self.assertNotIn("{{", text)


if __name__ == "__main__":
    unittest.main()
