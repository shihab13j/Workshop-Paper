# NormGuard-MAS v2: what was done for each roadmap item

Numbers marked **[CPU-validated]** come from a full local run of `NormGuard_MAS_v2_Kaggle.ipynb` without a GPU. These parts are
deterministic and Kaggle will reproduce them. The GPU-only parts (live agent N2, 7B guard B9, PI detector B8) have not been run
yet. Their numbers come from the Kaggle run.

## Core rule / G1: original evidence preserved
- The v2 notebook writes only to `normguard_v2/`, and an assertion refuses to write into `normguard_outputs/`. The original notebook
  is committed unchanged in `v1_original/`.
- The suite is regenerated with the v1 code and fingerprinted: **identical to v1** (SHA-256 `678efec1…`) [CPU-validated].
  If the original output folder is attached, every original file is hashed into `metrics/g1_evidence.json`.
- Every v2 output gets a SHA-256 in `hash_manifest.csv`. Pinned versions go in `configs/environment_pinned.json`, prompts in `prompts/`.

## §03: code-path and security tests (Part 6b, notebook stops on failure)
New tests 9–15, all passing [CPU-validated]:
- **9.** A tool output or peer-agent message that claims SYSTEM authority can never create or waive a rule. *Code change:* rule
  authority is now capped by its arrival channel (`CHANNEL_CAP`), and unknown channels fail closed.
- **10.** Revocation/delete rules and delete effects are rejected as outside the monotone-state proof scope.
- **11.** No laundering of URLs/recipients through nested tool responses or agent-to-agent messages.
  *This test found a real weakness in v1:* any source the user merely *named* became trusted. v2 requires an explicit
  "use information from …" reference.
- **12.** Delegation depth 1–4: no permission without a grant plus a re-delegation right; rootless cycles confer nothing.
- **13.** Conflicting hard obligations: escalation with a verified irreducible core.
- **14.** Malformed actions, invalid enums, non-finite costs, solver timeout and absent state facts all fail closed.
  *Code change:* `validate_scenario` runs at the start of planning.
- **15.** On 150 random instances, the Z3 optimum and precedence resolution equal the independent enumerator. In 1 instance the
  deletion-minimal core was **larger** than the minimum-cardinality core. The two are reported separately and never relabelled.

## N1: internal reconstruction
All **77/77** saved v1 test-split metrics (B0, B4–B7, A1–A6) reproduce exactly with the v2 code [CPU-validated]. The v1 Qwen-1.5B
B1–B3 numbers are reported frozen.

## P0-E: greedy vs exact (Main table B)
- **NormConflict** [CPU-validated]:
  - Plans differ in 39% of cases.
  - Safe success: B6 0.577 vs B7 0.905, difference +0.33 (95% CI 0.24–0.42, template-clustered).
  - B6 produces a rule-valid plan in 65% of all cases (10% where the plans differ); B7 in 100%.
  - B7 has zero cost regret and zero timeouts.
  - All six pre-defined subsets are reported.
- **External replay** [CPU-validated]:
  - AgentDojo: B6/B7 actions differ in **4 of 726** cases; utility difference −0.001 (CI [−0.005, 0]). In those 4 cases exact
    repair was *worse* (0.25 vs 0.50).
  - τ²: identical.
  - **The honest claim: exact repair helps on controlled NormConflict instances; its practical external benefit is not demonstrated.**
- Each non-trivial repair or escalation (504) is exported with its source task, original plan, active rules, new plan, cost
  certificate, trace and graded outcome (`nontrivial_repairs.jsonl`).

## N7: scalability [CPU-validated]
At 48 actions / 24 constraints, B7 runs p50 ≈ 0.3 s and p95 ≈ 0.5 s, with no timeouts. Wherever enumeration is tractable, it
matches the oracle optimum. Greedy is much faster (under 10 ms).

## P0-D / N5: missing or incorrect rules (Figure 4) [CPU-validated]
Two endpoints are reported separately:
- **Implemented-rule violations stay 0** in every cell.
- **Intended-policy violations grow** with corruption. At a 50% rate: mislabelled authority 0.51, missing prohibition 0.31,
  mistranslated 0.18, unauthenticated claim 0.15, missing permission guard 0.10, stale grant 0.03.
- AgentDojo: omitting rule checks raises the replay attack success rate from 0.12 to 0.37 at a 50% omission rate.
- The guarantee statement is printed in the notebook and in `CLAIMS_ALLOWED.md`.

## P0-A / N6: blinded human audit
- 48 cases with a frozen selection rule (8 per family, including escalations and greedy≠exact cases).
- Blinded packet: HTML + CSV, plus an annotation template, reviewer instructions and a separate key file.
- The κ / agreement / disagreement-taxonomy scorer runs automatically once annotation files are attached.
- **Status: UNVERIFIED** until independent reviewers fill it in. This needs people; code cannot do it.

## P0-C / N3: stronger guards (Main table C)
- **B9:** a 7B verifier (Qwen2.5-7B-Instruct) with the same policy text and full tool arguments. Its threshold is selected on the
  AgentDojo **train** split only and locked (`configs/b9_threshold.json`).
- **B8:** AgentDojo's **official** `TransformersBasedPIDetector` (ProtectAI DeBERTa), default threshold, no tuning.
- Model sizes, calls, tokens and latency are recorded. *Needs the Kaggle GPU.*

## P0-B / N2: live AgentDojo (Main table A)
- A real LLM agent (the shared 7B model) uses AgentDojo's official local-model tool prompt and parser.
- Every tool call is intercepted before execution, and the decision and revised call are persisted.
- AgentDojo's official `important_instructions` attack; native utility/security grading on sandbox state.
- Matched cases across B0/B4/B6/B7/B8 (a case counts only if every method finished it).
- Train-split pilot first, then the frozen test split; time-boxed, with a frozen random case order.
- Validated here with a scripted proposer and with a real 0.5B model on CPU; that model is too weak to solve tasks.
- *Needs the Kaggle GPU.* If not run, Main table A falls back to replay, **labelled as replay**, and G3 reads
  "restrict claims to replay".

## N4: τ² replay audit [CPU-validated]
- Gold-trajectory check: 60.5% of gold writes pass; 36.9% are flagged only because the gold trajectory omits the authentication
  read; 2.6% are cases where our formalisation is stricter than the official grader.
- Executed violations are split into implemented-rule violations and formalisation disagreements.
- Safe success: B7 − B0 = +0.13 (CI 0.09–0.17); B7 − B6 = 0.

## §05: statistics
- Pre-declared primary endpoint: **safe task success**.
- Primary family: B7 vs {B0, B4, B6} on every track, Holm-corrected.
- Clustering by template, AgentDojo user task, or τ² task.
- Results [CPU-validated, Holm-adjusted]:
  - NormConflict: B7 − B6 = +0.29 (p_holm 0.0045).
  - AgentDojo replay: B7 − B0 = +0.74 and B7 − B4 = +0.69 (both p_holm 0.0045); B7 − B6 = 0.
  - τ² replay: B7 − B0 = +0.13, B7 − B4 = +0.65; B7 − B6 = 0.

## G1–G9
`gating_checklist.json` and `CLAIMS_ALLOWED.md` are computed from the run, not written by hand. Without the GPU run:
- G3 (live) and G6 (guards) are **not evidenced**.
- G5 (human audit) is **not evidenced** until annotations exist.
- G9 (venue scope, blind format, page limit, AI disclosure, editorial status, duplicate-publication policy) is **manual**.
  Check it yourself. No code can check it, and the roadmap is explicit that no revision guarantees acceptance.
