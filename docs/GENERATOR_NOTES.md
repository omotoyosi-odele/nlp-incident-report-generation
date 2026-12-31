# Incident dataset generator — all five categories

An isolated prototype for the existing FLAN-T5 rework. It retains the original 25-scenario catalogue unchanged but explicitly implements **all 25 incident families across CPU, database, disk, network and authentication**, each with a base case and two variants. This package is not a replacement for the existing repository or an approved training dataset.

## Run

From this directory, in your existing Python environment (Python 3.10+):

```bash
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
python -m incident_generation.generate --per-config 3 --seed 42
```

The last command creates 225 records (25 scenarios × 3 configurations × 3 samples). Output files:
- `output/incidents.csv`: raw incident sources and three supervised target report columns, compatible in broad shape with the original project. Use an explicit raw-field allowlist before any model preprocessing; never concatenate all columns.
- `output/audit.jsonl`: one record per incident ID linking the internal source IDs, evidence, atomic target claims, outcome and configuration metadata. For validation and analysis only, **not model input**.

## Implementation

1. Load the catalogue via safe YAML parsing.
2. Sample numeric parameters and shared entity names with a seeded random number generator. Most structural parameters stay at their examples; only the 75 explicitly implemented configurations are in scope.
3. Apply scenario-specific transformations, including edits to raw evidence, claim text, intervention judgments and certainty.
4. Resolve placeholders and restricted numeric timestamp expressions, sort records and validate source/evidence/claim references and intervention chronology.
5. Serialize the raw records with timestamps, dialogue and command **outputs**. Never execute the fictional commands. Store internal metadata separately.

### Pilot configurations

| Family | Configuration | Root cause status | Outcome |
| --- | --- | --- | --- |
| CPU-01 | base | confirmed | resolved |
| CPU-01 | V1: no thread dump | partially confirmed | resolved |
| CPU-01 | V2: no post-rollback check | partially confirmed | unverified |
| CPU-02 | base | partially confirmed | mitigated temporarily |
| CPU-02 | V1: cache identified in heap dump | confirmed | mitigated temporarily |
| CPU-02 | V2: relapse after heap increase | partially confirmed | unresolved |
| CPU-03 | base | confirmed | resolved |
| CPU-03 | V1: no change-event log | partially confirmed | resolved |
| CPU-03 | V2: latency remains above deadline | partially confirmed | partially resolved |
| CPU-04 | base | partially confirmed | partially resolved |
| CPU-04 | V1: genuine increased demand | confirmed | resolved |
| CPU-04 | V2: missing retry diagnostics | unconfirmed | partially resolved |
| CPU-05 | base | unconfirmed | recovered unattributed |
| CPU-05 | V1: job continues after migration | confirmed (synthetic isolation) | resolved |
| CPU-05 | V2: recovery before migration | confirmed (synthetic isolation) | recovered unattributed |
| DB-01 | base | confirmed | resolved |
| DB-01 | V1: undersized pool | confirmed | resolved |
| DB-01 | V2: record stops after restart | unconfirmed | unverified |
| DB-02 | base | confirmed | resolved |
| DB-02 | V1: bad stored credential, restart worsens | confirmed | unresolved |
| DB-02 | V2: no version/rotation record | partially confirmed | resolved |
| DB-03 | base | confirmed | partially resolved |
| DB-03 | V1: stale DNS alias | confirmed | unresolved |
| DB-03 | V2: remaining configuration corrected | confirmed | resolved |
| DB-04 | base | confirmed | resolved |
| DB-04 | V1: no pending-restart diagnostic | confirmed | resolved |
| DB-04 | V2: restart activates limit | confirmed | resolved |
| DB-05 | base | unconfirmed | unverified |
| DB-05 | V1: firewall expiry evidence | confirmed | unverified |
| DB-05 | V2: extended verification | unconfirmed | resolved |
| DISK-01 | base | confirmed | resolved |
| DISK-01 | V1 | partially confirmed | resolved |
| DISK-01 | V2 | confirmed | mitigated temporarily |
| DISK-02 | base | partially confirmed | mitigated temporarily |
| DISK-02 | V1 | partially confirmed | resolved |
| DISK-02 | V2 | unconfirmed | mitigated temporarily |
| DISK-03 | base | confirmed | resolved |
| DISK-03 | V1 | confirmed | unresolved |
| DISK-03 | V2 | confirmed | unverified |
| DISK-04 | base | confirmed | unresolved |
| DISK-04 | V1 | confirmed | resolved |
| DISK-04 | V2 | unconfirmed | unresolved |
| DISK-05 | base | unconfirmed | resolved |
| DISK-05 | V1 | confirmed | resolved |
| DISK-05 | V2 | partially confirmed | mitigated temporarily |
| NET-01 | base | confirmed | resolved |
| NET-01 | V1 | partially confirmed | resolved |
| NET-01 | V2 | confirmed | partially resolved |
| NET-02 | base | confirmed | resolved |
| NET-02 | V1 | unconfirmed | unverified |
| NET-02 | V2 | partially confirmed | partially resolved |
| NET-03 | base | partially confirmed | partially resolved |
| NET-03 | V1 | confirmed | partially resolved |
| NET-03 | V2 | partially confirmed | partially resolved |
| NET-04 | base | partially confirmed | mitigated temporarily |
| NET-04 | V1 | confirmed | resolved |
| NET-04 | V2 | partially confirmed | mitigated temporarily |
| NET-05 | base | unconfirmed | unresolved |
| NET-05 | V1 | confirmed | resolved |
| NET-05 | V2 | unconfirmed | recovered unattributed |
| AUTH-01 | base | partially confirmed | partially resolved |
| AUTH-01 | V1 | confirmed | resolved |
| AUTH-01 | V2 | partially confirmed | partially resolved |
| AUTH-02 | base | confirmed | resolved |
| AUTH-02 | V1 | unconfirmed | unresolved |
| AUTH-02 | V2 | confirmed | unverified |
| AUTH-03 | base | confirmed | resolved |
| AUTH-03 | V1 | confirmed | resolved |
| AUTH-03 | V2 | confirmed | unverified |
| AUTH-04 | base | confirmed | unverified |
| AUTH-04 | V1 | confirmed | resolved |
| AUTH-04 | V2 | confirmed | partially resolved |
| AUTH-05 | base | unconfirmed | recovered unattributed |
| AUTH-05 | V1 | confirmed | recovered unattributed |
| AUTH-05 | V2 | unconfirmed | resolved |


In CPU-01 V1 the revealing chat statement is also removed; dropping only the diagnostic command would leave the mechanism in the input. In CPU-01 V2 rollback execution is recorded but not treated as successful. In CPU-05 the separated timing and extra diagnostic observations change attribution. The base catalogue's equally-likely wording is softened because timing alone does not establish probabilities. A 30-minute follow-up timestamp is aligned to the actual rollback. The original catalogue file remains untouched.

Additional CPU expansion decisions:
- CPU-02: GC share is sampled below CPU utilization, heap measurements are derived together, and identifying the cache does not imply remediation. The base report does not claim that demand was fully ruled out.
- CPU-03: throttling is a fraction of scheduling periods, not wall time. The missing-change-record variant does not assert a prior quota profile. The p99 sampling domain is restricted to 4200–9000 ms so that the half-latency variant still exceeds the 2000 ms deadline.
- CPU-04: the genuine-demand variant changes diagnostic counts, first-intervention result, later recovery and the absence of rate limiting together. The missing-diagnostics variant removes both the command and dialogue giving the retry count. Metadata records base sampled parameters and may include values unused by a counterfactual variant.

Database expansion decisions:
- DB-01: distinguish a transaction leak from an undersized application pool, and cut all post-restart records for the truncation variant.
- DB-02: switch which pods fail when the stored version is invalid; a restart spreads the bad credential. The existing intervention result enum lacks a worsened category, so use ineffective plus an audit note and explicit report claim.
- DB-03: an uncorrected DNS alias remains stale after restarting, while fixing the final hardcoded address and verifying a write completes recovery.
- DB-04: sample only valid replica/pool/limit combinations, preserve pre-change limit evidence if the post-change diagnostic is omitted, and verify an active raised limit when a restart is the remedy.
- DB-05: sample an idle gap longer than observed idle periods, preserve fractional-minute timing, verify actual expired flow evidence separately from the observation window. Absence of DB termination logs is not proof no DB termination could have occurred.
- Time expressions now support restricted multiplication and fractional minute offsets as well as addition/subtraction; arbitrary code remains disallowed.

Disk, network and authentication expansion decisions:
- Disk scenarios preserve evidence that would otherwise be destroyed by cleanup; an active replication slot is retained when a live replica still needs it. Recurrence remains distinct from sustained resolution.
- Network scenarios distinguish size-selective loss, resolver latency, connection-tracking exhaustion, link faults and provider-side delay; manual optic reseating is traced to its dialogue record, not an invented command.
- Authentication scenarios distinguish repeated failure patterns from confirmed account compromise and avoid treating cache-flush acknowledgment, account disablement or clock-step acceptance as verified recovery.
- Missing evidence is explicitly represented in the audit ledger. Positive claims cannot rely only on absent evidence. All evidence links to source and hypothesis IDs are checked.
- The AUTH-03 epoch diagnostic is aligned to the generated incident timestamp rather than an unrelated random date. Base numeric constraints are tested independently of the variant code.
- Parameters sampled for base logic may be unused by a variant; do not treat the parameter dictionary as an observable record. The category and variant target states follow the supplied catalogue. Timing-derived isolation in counterfactuals is synthetic evidence, not proof of general real-world causality.

Tests: 51 passing tests, including a sweep of 100 seeds over each of the 75 configurations (7,500 cases), plus 100 seeds per base scenario (2,500 checks) for the explicit catalogue parameter constraints.

## Limitations / next decision

- All 25 families are implemented at base/V1/V2 level. No approved full training dataset, fitting, split assignment, language rendering controls, random evidence dropout, truncation or failed-intervention augmentation yet. Most catalogue structural parameter choices remain fixed, apart from the explicitly coded variants. These choices are intentionally deferred until the pilot has been reviewed.
- No split assignment has been made. Keep all variants of a family together when implementing a family-held-out split later.
- Referencing real observations checks **traceability**, not whether a claim logically follows from those observations. Human review of full samples and systematic semantic tests are still needed. No real incident evidence has been used.
- Surface text is template based. The pilot deliberately does not represent the claimed diversity of the future dataset.
- The pipeline does not yet implement the corrected Stage 1 extraction, input tokenization, baseline comparison or FLAN-T5 training.

Before creating the training dataset: inspect 75 configurations (one per family/variant) in the generated files. Check the evidence, resolution and uncertainty against each other.
