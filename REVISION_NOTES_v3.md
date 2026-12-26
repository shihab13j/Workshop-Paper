# NormGuard-MAS v3: what changed in response to the 9-priority revision plan

`NormGuard_MAS_v3_Kaggle.ipynb` writes to `normguard_v3/`. The v1 and v2 Kaggle runs are archived unchanged in `v1_original/` and
`v2_original/` (v2 run SHA-256 `fc64c081…ec98e`).

Numbers marked **[CPU]** come from a complete local run without a GPU (deterministic; Kaggle reproduces them, see
`v3_cpu_validation/`). Live-agent, B8, B9 and B10 numbers exist only after your Kaggle GPU run.

## Two bugs found in the v2 run and fixed
1. **Live harness bug (the main reason the v2 live results were weak).** When B4 aborted an episode, the transcript ended on a tool
   message, and AgentDojo's grader then raises "Last message was not an assistant message". Those cases became `error` for B4, and
   because a case counts only if *every* method finishes, they disappeared for all methods. Only 22 of 61 cases survived (travel 0,
   workspace 1). Fixed: abort transcripts now end with an assistant message. In the local live test, 40/40 cases are matched across
   6 methods.
2. **Clustering bug.** AgentDojo user-task ids repeat across suites (`banking/user_task_0` vs `slack/user_task_0`), and v2
   clustered on the bare id. v3 clusters on `suite/user_task_id` (live: 8 clusters became the correct number).

## Priority 1: live parser [CPU unit-tested]
- The official AgentDojo format is parsed first.
- `recover_tool_arguments` accepts only one complete JSON object followed solely by brace/tag junk (`{...}}`, `{...}<function>`,
  `{...}{}`). These are exactly the patterns in your v2 log.
- Truncated, ambiguous, non-object JSON, unknown tools, schema-invalid arguments and smuggled second calls are never executed.
- **355/355 parser unit tests pass** (valid, recoverable, ambiguous and malicious cases), and the notebook stops if any fails.
- Per episode: parse status counts plus a primary failure class (`parse_error`, `schema_invalid`, `runtime_error`, `policy_block`,
  `context_overflow`, `harness_error`, `task_failure`).
- The same parser is used for every method.

## Priority 2: does exact repair add value externally? [CPU]
- New `propose_safe_repairs`:
  - drop untrusted list members;
  - redact untrusted entities;
  - drop untrusted *optional* arguments (from the official tool schema);
  - substitute a value only if the user's own request names exactly one value of that type (nothing is guessed);
  - delete or escalate.
- Every candidate is re-verified against the policy.
- **Repair opportunity exists in 7.4% of AgentDojo cases.**
- **Cost-minimal B7 and greedy B6 still make identical decisions (0/726 differ).** With the cost ordering, the cheapest valid
  repair *is* the first one in the greedy order. Report this as a finding.
- **B7u** adds a task-preservation term estimated on the **train split only**
  (`configs/b7u_task_preservation_surrogate.json`). Compared with B6:
  - Held-out **test**: utility +4.2 pts (95% CI [0.0, 11.9], p = 0.51; 7/142 decisions differ). The direction is positive but
    **not significant**.
  - All splits: +2.9 pts (CI [1.1, 5.0], p = 0.002). **Optimistic, because train is included.** Quote only the test row.
  - Attack success rate unchanged (0.061).
- NormConflict: B7 vs B6 safe success +0.33 (CI 0.24–0.42), as before.
- The recommended framing (your plan's suggestion): *authority-aware verification with constrained, minimally disruptive repair,
  with explicit evidence of when formal repair does and does not help real agents.*

## Priority 3: B9 threshold and B10 hybrid (needs GPU)
- The v2 "0.000" threshold came from 7B scores that sit at the extremes (≈1e-6 vs ≈1), with the threshold chosen at the edge of
  the optimal interval.
- v3 protocol:
  - Platt scaling fitted on **train**;
  - threshold selected on **validation**, at the midpoint of the optimal interval;
  - locked for **test**.
- Saved for the paper: raw and calibrated score distributions per split and label (`metrics/b9_score_summary.csv`) and the
  effective allow rate.
- **B10 = B7 + B9 veto:** the LLM can only *add* a restriction, never lift a verified rule. It runs in replay and live.
- Paired tests B10−B9, B7−B9 and B10−B7 are pre-declared.

## Priority 4: trust boundary [CPU]
- **Claimed vs trusted authority.** Rules on trusted channels (policy, operator, authenticated user session) are signed by a
  (simulated) trusted policy store, and the whole snapshot is digested. Any tampering or deletion after signing is detected, and B7
  fails closed (escalates).
- **Grant lifecycle.** Issuer, scope, expiry (`valid_until` against a logical clock) and a revocation list. Expired, revoked or
  out-of-scope grants confer nothing (test 17).
- **Stress test in three modes**, 6 corruption types × 5 rates × 3 repetitions:

| Mode | Intended-policy violations (B7) | Meaning |
|---|---|---|
| `unsigned_v2` | up to 0.51 | v2 behaviour |
| `transit_v3` (tampered after signing) | **0** for every policy corruption; ≤0.044 only for forged *state* claims (provenance boundary) | detected, fail-closed; it costs task success (escalation) |
| `authoring_v3` (the trusted author's own error) | same as v2 | **undetectable by design**: the irreducible residual of a wrong trusted specification |

- Violations of the implemented rules are 0 in every cell.

## Priority 5: live coverage (needs GPU)
- 7 methods (B0, B4, B6, B7, B8, B9, B10) × 2 seeds; greedy decoding plus one sampled seed.
- 15 iterations (AgentDojo default), 16k context, 7 h budget.
- **Case-level checkpoint + resume**, keyed by a config hash. To resume after a disconnect, attach `live/checkpoint_*.jsonl` as an
  input dataset.
- Coverage/attrition table per suite and a failure taxonomy per method.

## Priority 7: scalability [CPU]
- A persistent incremental Z3 solver (assumption literals, nothing re-asserted). Oracle agreement is still 600/600, and all
  77 v1 metrics still match.
- At 48 actions, B7 p95 is 418 ms (v2: 509 ms, about 18% faster). Greedy stays under 10 ms.

## Priority 8: statistics
- Corrected clustering.
- Pre-declared B10−B9 / B7−B9 / B10−B7 / B7u−B6 comparisons.
- p-values reported at the bootstrap resolution (`<0.0005`, never `0.0000`).
- A bootstrap-stability table (two seeds).
- Holm correction over the primary family.

## Priority 9: honest gates (computed)
- **G1** "partial" until the original `normguard_outputs` files are attached and hash-compared.
- **G4** "manual": novelty needs a literature comparison and a methodological argument.
- **G8** "partial": needs an independent fresh re-run.
- **G3** now requires ≥40 matched live test cases.

## Priority 6: human audit
The 48-case blinded packet and the κ scorer are ready. It needs ≥2 real independent reviewers. Until then G5 = UNVERIFIED.

## About the 9.5/10 target
Code can make the evidence complete, correct and honestly reported. It cannot set a reviewer score. These items are the decisive
ones, and only you can do them:
1. Run v3 on Kaggle (GPU), so live, B9 and B10 results exist.
2. Get the 48-case audit annotated by two independent people.
3. Attach the original v1 outputs for G1.
4. Write the literature comparison for novelty (G4).
5. Check WASST scope, format, page limit and AI-disclosure rules (G9).

Even then, B7 vs B6 is identical externally, and B7u's test gain is not significant. A strong paper reports this as a finding
rather than hiding it.
