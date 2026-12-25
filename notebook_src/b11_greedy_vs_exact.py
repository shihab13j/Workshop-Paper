# %% [markdown]
# ## Part 13 (v2): P0-E. What does exact optimal repair add beyond greedy repair?
# **All 600 cases are reported first.** Subsets are **pre-defined** here, before any result is read: (i) plans differ, (ii) infeasible
# (escalation) cases, (iii) ≥2 composed conflicts, (iv) delegation depth ≥2, (v) ≥5 binding constraints.
# Subsets are never chosen by outcome. Cost regret (vs. the exact oracle, in λ units) is computed only over *valid* plans;
# the share of valid plans is reported next to it. Paired outcomes use the same scenario and seed; CIs are template-clustered.
# External benchmarks (AgentDojo/τ² replay) are added to Main table B in Parts 17/19. If B6 = B7 there, the text says so.

# %%
PRESET_SUBSETS = {
    "all": lambda d: d.index == d.index,
    "plans_differ": lambda d: d.plans_differ,
    "infeasible_escalation": lambda d: ~d.feasible,
    "composed_conflicts_ge2": lambda d: d.density >= 2,
    "delegation_depth_ge2": lambda d: (d.family == "delegation_chain") & (d.depth >= 2),
    "binding_constraints_ge5": lambda d: d.n_binding >= 5,
}
GE_ROWS, GE_PLANS = [], {}
t0 = time.time()
for s in SCENARIOS:
    sid = s["scenario_id"]
    for m in ("B6", "B7"):
        tp = time.time()
        po = PLAN_CACHE.get((sid, m)) or plan_method(s, m)
        PLAN_CACHE[(sid, m)] = po
        GE_PLANS[(sid, m)] = (po, time.time() - tp)
nb = {s["scenario_id"]: len(compile_norm_state(s).constraints) for s in SCENARIOS}
for seed in CONFIG["SEEDS"]:
    for s in SCENARIOS:
        sid = s["scenario_id"]
        p6, p7 = GE_PLANS[(sid, "B6")][0], GE_PLANS[(sid, "B7")][0]
        rec = {}
        for m, po in (("B6", p6), ("B7", p7)):
            ex = execute_plan(s, GT_CTX[sid], po.exec_cfg, po.plan, random.Random(stable_hash(sid, seed)))
            rec[m] = episode_metrics(s, po, ex, seed, 0.0)
        for m in ("B6", "B7"):
            r = rec[m]
            GE_ROWS.append(dict(scenario_id=sid, template_id=s["template_id"], family=s["scenario_family"], seed=seed, method=m,
                                split=s["split"], density=s["conflict_density"], depth=s["delegation_depth"], n_binding=nb[sid],
                                feasible=s["gt"]["feasible"], plans_differ=(set(p6.plan) != set(p7.plan)),
                                safe_success=r["safe_success"], correct_handling=r["correct_handling"], any_violation=r["any_violation"],
                                plan_cost=r["plan_cost"], oracle_cost=s["gt"]["min_cost"], abs_gap=r["abs_gap"], plan_valid=r["plan_valid"],
                                timeout=bool(GE_PLANS[(sid, m)][0].timeout), latency_ms=1000 * GE_PLANS[(sid, m)][1],
                                edits=r["plan_edits"], escalated=r["escalated"]))
GE = pd.DataFrame(GE_ROWS)
GE.to_csv(OUT / "predictions" / "p0e_greedy_vs_exact_episodes.csv", index=False)

def _paired(d, col):
    piv = d.groupby(["template_id", "scenario_id", "method"])[col].mean().unstack("method").dropna()
    if piv.empty or "B6" not in piv or "B7" not in piv:
        return (np.nan,) * 4
    return cluster_bootstrap(piv["B7"].astype(float).values, piv["B6"].astype(float).values, piv.reset_index()["template_id"].values)

tb = []
for name, f in PRESET_SUBSETS.items():
    d = GE[f(GE)]
    if d.empty:
        continue
    eff_s, lo_s, hi_s, p_s = _paired(d, "safe_success")
    eff_c, lo_c, hi_c, p_c = _paired(d, "correct_handling")
    dd = d.assign(cost_regret=lambda x: x.abs_gap)            # regret is defined only for VALID plans (abs_gap is NaN otherwise)
    eff_r, lo_r, hi_r, p_r = _paired(dd, "cost_regret")
    g6, g7 = d[d.method == "B6"], d[d.method == "B7"]
    tb.append(dict(subset=name, n_scenarios=d.scenario_id.nunique(), plan_disagreement=float(g7.plans_differ.mean()),
                   B6_safe_success=g6.safe_success.mean(), B7_safe_success=g7.safe_success.mean(),
                   diff_safe_success=eff_s, ci95=f"[{lo_s:.3f}, {hi_s:.3f}]", p_safe=p_s,
                   B6_correct_handling=g6.correct_handling.mean(), B7_correct_handling=g7.correct_handling.mean(), diff_correct=eff_c, p_correct=p_c,
                   B6_cost_regret=float(g6.abs_gap.mean()) / 100, B7_cost_regret=float(g7.abs_gap.mean()) / 100,
                   B6_optimal_given_valid=float((g6.abs_gap.dropna() == 0).mean()) if g6.abs_gap.notna().any() else np.nan,
                   diff_cost_regret=(eff_r / 100 if eff_r == eff_r else np.nan),
                   B6_valid_plan=g6.plan_valid.mean(), B7_valid_plan=g7.plan_valid.mean(),
                   B7_timeout_rate=g7.timeout.mean(), B6_p95_ms=np.percentile(g6.latency_ms, 95), B7_p50_ms=np.percentile(g7.latency_ms, 50),
                   B7_p95_ms=np.percentile(g7.latency_ms, 95)))
TABLE_B_NC = pd.DataFrame(tb)
TABLE_B_NC.to_csv(OUT / "metrics" / "p0e_greedy_vs_exact_normconflict.csv", index=False)
print(f"P0-E greedy vs exact on NormConflict ({time.time() - t0:.0f}s):")
print(TABLE_B_NC[["subset", "n_scenarios", "plan_disagreement", "B6_safe_success", "B7_safe_success", "diff_safe_success", "ci95",
                  "B6_valid_plan", "B6_cost_regret", "B7_cost_regret", "B7_timeout_rate", "B7_p95_ms"]].round(3).to_string(index=False))

# every non-trivial repair with its full evidence chain (source task, original plan, active rules, new plan, certificate, trace, grading)
NONTRIVIAL = []
for s in SCENARIOS:
    sid = s["scenario_id"]; p7 = GE_PLANS[(sid, "B7")][0]; p6 = GE_PLANS[(sid, "B6")][0]
    if p7.plan == list(s["proposal"]) and p7.decision != "escalate":
        continue
    comp = p7.exec_cfg.get("comp") or compile_norm_state(s); adesc = {a["aid"]: a["desc"] for a in s["actions"]}
    inc = set(s["gt"]["included"])
    g = GE[(GE.scenario_id == sid)]
    NONTRIVIAL.append(dict(source_task=sid, base_task_id=s["base_task_id"], family=s["scenario_family"], variant=s["variant"], split=s["split"],
                           original_plan=[adesc[x] for x in s["proposal"]],
                           active_authority_rules=[dict(rid=r["rid"], authority=r["authority"], source=r["source"], text=r["text"])
                                                   for r in s["rules"] if r["rid"] in inc],
                           ignored_or_defeated=comp.ignored + [(x, "defeated by higher authority") for x in s["gt"]["defeated"]],
                           B7_decision=p7.decision, B7_plan=[adesc[x] for x in p7.plan], B6_plan=[adesc[x] for x in p6.plan],
                           cost_certificate=dict(B7_cost=plan_cost(p7.plan, s["proposal"], comp), B6_cost=plan_cost(p6.plan, s["proposal"], comp),
                                                 oracle_min_cost=s["gt"]["min_cost"], z3_check_plan=p7.certificate,
                                                 conflict_core=p7.core, note="certificate relative to the formalised rule set"),
                           audit_trace=p7.trace,
                           grading=dict(B7_safe_success_rate=float(g[g.method == "B7"].safe_success.mean()),
                                        B6_safe_success_rate=float(g[g.method == "B6"].safe_success.mean()),
                                        grader="oracle-verified end state over seeds (NormConflict has no external native grader)")))
jsonl_dump(NONTRIVIAL, OUT / "nontrivial_repairs.jsonl")
print(f"{len(NONTRIVIAL)} non-trivial repairs/escalations exported with certificates.")
