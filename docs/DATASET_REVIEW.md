# Semantic review and data corrections

## Scope
Inspected the 66 examples in the previous candidate's review CSV, covering
all 60 train/validation scenario/configuration combinations and six extra
examples of applicable intervention changes. For each, compared chronological
logs, chat and command outputs with the three target sections. No test
targets were inspected for this review. This is a sample-based developer
review, not independent human/operational validation. Structural tests did
not guarantee semantic entailment.

## Changes
Corrections were made to explicit generator functions; the underlying
catalogue was left unchanged. The seed, family assignments, configuration
weights and 900/300/300 counts are unchanged.

| Scenario | Issue and correction |
|---|---|
| CPU-01 | An unchanged request rate and a sampled JVM GC counter do not rule out all load or GC contributions. State the observations, not categorical exclusion. |
| DB-02 | Observed internal pod connections do not disprove malicious activity. State the attribution to service pods. Pod ages are measured at minute 17: the newer 28-minute-old pods started at minute -11, after the minute -12 secret rotation. The timeline is valid and was not changed. |
| DISK-04 | Passing six SMART checks is not proof that drives are universally healthy. Limit the target to the sampled checks. |
| NET-01 | Successful small pings do not exclude all loss. State that small probes succeeded and argue against widespread loss. |
| NET-02 | Name the retired resolver address explicitly in the change record so the base case can join it to the command output. For V2, locate delay after DNS, not necessarily solely in the server. |
| NET-03 | A low measured link utilization is not definitive proof that congestion was impossible. State the measurement. |
| AUTH-05 | The original roughly one-hour retention claim conflicted with some lookup times. Use a 20-minute retention window in cases with missing records (V1 has retained mapping). Scope the zero-success assertion to the pre-disable log check. |
| DB-05 extra control | Show the longer query timeout rollout was completed before observing a subsequent idle failure. |

The semantic regression tests check the revised claims and retention timing.
These are targeted corrections, not an exhaustive proof that each generated
report is realistic: source outputs remain simplified templates, hypotheses
may have other explanations, and observations are limited in duration.
The status labels retain their synthetic scenario-level meanings. In
particular, "resolved" does not imply security compromise was ruled out,
and intervention success is bounded by its verification window.
