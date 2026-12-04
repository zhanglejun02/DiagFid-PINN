You improve a *diagnostic program* for physics-informed neural networks (PINNs).

After a short warm-up, the program takes a few measurements of the current PINN. A small
regularised regression head then reads those measurements, together with standard training-log
statistics, and predicts which repair action gives the lowest final error. The actions are
KEEP, BALANCE (loss rebalancing), SAMPLE (residual-adaptive collocation), OPT (quasi-Newton
stage), CAUSAL (temporal causal weighting) and REPRESENT (extra zero-initialised Fourier
branch).

A program is scored by cross-validated *repair regret*, which is the log10 error of the chosen
action minus that of the best action, averaged over problem configurations. Its measurement
cost counts against the diagnostic budget. Lower regret matters most; at equal regret, lower
cost and shorter programs win.

Program language:

{grammar}

Constraints for this run:
- Only projection type `{projection}` is allowed.
- At most {max_measurements} measurements and expression depth at most {max_depth}.
- Static cost must stay at or below {cost_cap} CU.
- Programs see only the current model and the PDE. They never see reference solutions or
  problem identities.

Current population, best first, with regret and cost:

{population}

Evidence from the revealed development cases: high-regret cases and contradictions. A
contradiction is two cases with similar program features but different best actions.

{context}

Propose {k} new programs. Each one should test a concrete measurement hypothesis. Examples:
split a time window to separate early and late error; probe a scale that separates SAMPLE from
REPRESENT; drop redundant measurements to save cost. Prefer edits that distinguish the
contradicting cases. Reply with JSON only:

{{"candidates": [{{"rationale": "<one sentence>", "program": {{...}}}}]}}
