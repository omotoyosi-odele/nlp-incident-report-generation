# Blinded factual-quality review

The validation CSV contains one seeded example per family/configuration;
candidate A/B ordering is randomized independently for each row. The final
three-system test contains two per family/configuration, with A/B/C ordering
randomized independently for each row. The same five criteria apply. Keep the
mapping in review_key.json hidden until ratings and notes are locked.
Use the source timeline as the primary evidence; the synthetic reference
helps identify intended uncertainty/outcome, but may itself have omissions
or imperfect wording. Score each candidate independently. Do not consider
verbosity or lexical overlap alone to be correct.

For each dimension use 0, 1 or 2:
- **Root cause supported:** 2 = mechanism supported and no material
  unsupported cause; 1 = broadly supported with omission/error that does
  not change the main conclusion; 0 = major unsupported or wrong cause.
- **Uncertainty calibrated:** 2 = separates confirmed/partially confirmed/open
  hypotheses and does not overclaim; 1 = incomplete calibration;
  0 = converts an open cause into a fact or suppresses a material unknown.
- **Resolution supported:** 2 = actions, ordering, commands/outcomes
  supported with no material additions; 1 = minor omissions;
  0 = fabricated action, misleading sequence or wrong intervention result.
- **Outcome calibrated:** 2 = correctly distinguishes resolved, temporary,
  partial, unresolved, unverified or unattributed recovery; 1 = broadly
  right but imprecise about verification; 0 = claims successful recovery
  without evidence or materially wrong verification status.
- **Preventive action relevant:** 2 = useful recommendations tied to
  observed failure and uncertainty; 1 = generic but reasonable;
  0 = irrelevant or dangerous recommendation.

Mark review_notes for unsupported quantities, names, timestamps, or
invented actions. Record exact examples of serious factual discrepancies.
A blank candidate earns 0 for all dimensions. Scores reflect a small
synthetic sample and reviewer judgment; report counts and per-family
observations, not broad statistical confidence or real-world reliability.
