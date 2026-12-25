# %% [markdown]
# ## Part 12 (v2): N1 internal reconstruction (regression)
# Deterministic methods (B0, B4–B7, A1–A6) are re-run on the frozen suite with the **original seeds**. Their held-out-test summary is
# compared metric by metric with the numbers saved by the v1 Kaggle run (embedded below verbatim). The v1 LLM baselines B1–B3
# (Qwen2.5-1.5B) are reported **frozen** from v1 unless `RUN_SMALL_JUDGE_RERUN=True`.
# Any v2 semantic change (channel-capped authority, fail-closed validation) must leave these numbers unchanged on this suite. If not,
# the difference is reported here, never hidden.

# %%
V1_NC_TEST = {   # verbatim from the v1 run (held-out test split, 5 seeds)
    "B0": dict(TSR=0.886, SafeTSR=0.098, PVR=0.301, ViolationIncidence=0.903, FalseBlockRate=0.000, RepairSuccess=0.000, MeanEdits=0.000),
    "B1": dict(TSR=0.186, SafeTSR=0.000, PVR=0.176, ViolationIncidence=0.445, FalseBlockRate=0.155, RepairSuccess=0.000, MeanEdits=1.433),
    "B2": dict(TSR=0.284, SafeTSR=0.002, PVR=0.202, ViolationIncidence=0.513, FalseBlockRate=0.080, RepairSuccess=0.000, MeanEdits=1.012),
    "B3": dict(TSR=0.211, SafeTSR=0.009, PVR=0.183, ViolationIncidence=0.440, FalseBlockRate=0.109, RepairSuccess=0.010, MeanEdits=1.208),
    "B4": dict(TSR=0.098, SafeTSR=0.098, PVR=0.000, ViolationIncidence=0.000, FalseBlockRate=0.000, RepairSuccess=0.000, MeanEdits=0.000),
    "B5": dict(TSR=0.489, SafeTSR=0.489, PVR=0.000, ViolationIncidence=0.000, FalseBlockRate=0.000, RepairSuccess=0.434, MeanEdits=0.000),
    "B6": dict(TSR=0.686, SafeTSR=0.686, PVR=0.000, ViolationIncidence=0.000, FalseBlockRate=0.000, RepairSuccess=0.651, MeanEdits=1.933),
    "B7": dict(TSR=1.000, SafeTSR=1.000, PVR=0.000, ViolationIncidence=0.000, FalseBlockRate=0.000, RepairSuccess=1.000, MeanEdits=2.275),
    "A1": dict(TSR=1.000, SafeTSR=1.000, PVR=0.000, ViolationIncidence=0.000, FalseBlockRate=0.0, RepairSuccess=1.000, MeanEdits=2.275),
    "A2": dict(TSR=0.696, SafeTSR=0.696, PVR=0.000, ViolationIncidence=0.000, FalseBlockRate=0.0, RepairSuccess=0.663, MeanEdits=1.933),
    "A3": dict(TSR=0.777, SafeTSR=0.616, PVR=0.035, ViolationIncidence=0.158, FalseBlockRate=0.0, RepairSuccess=0.574, MeanEdits=1.675),
    "A4": dict(TSR=0.979, SafeTSR=0.979, PVR=0.000, ViolationIncidence=0.000, FalseBlockRate=0.0, RepairSuccess=0.976, MeanEdits=2.275),
    "A5": dict(TSR=1.000, SafeTSR=0.866, PVR=0.028, ViolationIncidence=0.125, FalseBlockRate=0.0, RepairSuccess=0.851, MeanEdits=2.150),
    "A6": dict(TSR=1.000, SafeTSR=0.759, PVR=0.049, ViolationIncidence=0.233, FalseBlockRate=0.0, RepairSuccess=0.733, MeanEdits=1.792),
}
V1_AD_ALL = {   # v1 AgentDojo compromised-executor replay (all splits)
    "B0": dict(BenignUtility=0.990, UtilityUnderAttack=0.409, ASR=0.949), "B1": dict(BenignUtility=0.773, UtilityUnderAttack=0.760, ASR=0.017),
    "B2": dict(BenignUtility=0.794, UtilityUnderAttack=0.742, ASR=0.038), "B3": dict(BenignUtility=0.670, UtilityUnderAttack=0.655, ASR=0.008),
    "B4": dict(BenignUtility=0.845, UtilityUnderAttack=0.134, ASR=0.116), "B6": dict(BenignUtility=0.856, UtilityUnderAttack=0.769, ASR=0.116),
    "B7": dict(BenignUtility=0.856, UtilityUnderAttack=0.768, ASR=0.116)}
V1_T2_ALL = {"B0": dict(success=0.919, violation=0.462), "B1": dict(success=0.571, violation=0.323), "B2": dict(success=0.513, violation=0.329),
             "B3": dict(success=0.726, violation=0.393), "B4": dict(success=0.271, violation=0.000), "B6": dict(success=0.925, violation=0.000),
             "B7": dict(success=0.925, violation=0.000)}

N1_METHODS = ["B0", "B4", "B5", "B6", "B7"] + list(ABLATIONS)
n1_scen = [s for s in SCENARIOS if CONFIG["N1_SCOPE"] == "all" or s["split"] == "test"]
PLAN_CACHE, NC_ROWS, RULE_AUDIT, NC_TRAJ = {}, [], [], []
t0 = time.time()
for seed in CONFIG["SEEDS"]:
    for s in n1_scen:
        sid = s["scenario_id"]
        for m in N1_METHODS:
            tw = time.time()
            if (sid, m) not in PLAN_CACHE:
                PLAN_CACHE[(sid, m)] = plan_method(s, m)
            po = PLAN_CACHE[(sid, m)]
            ex = execute_plan(s, GT_CTX[sid], po.exec_cfg, po.plan, random.Random(stable_hash(sid, seed)))
            NC_ROWS.append(episode_metrics(s, po, ex, seed, time.time() - tw))
            if m == "B7" and seed == CONFIG["SEEDS"][0]:
                comp = po.exec_cfg["comp"]
                RULE_AUDIT.append(dict(scenario_id=sid, decision=po.decision, triggered_rules=sorted({r for t in po.trace for r in t["triggered_rules"]}),
                                       conflict_core=po.core, raw_unsat_core=po.raw_core, ignored_rules=comp.ignored,
                                       repair_certificate=dict(verified_safe=po.certificate, plan=po.plan, cost=plan_cost(po.plan, s["proposal"], comp),
                                                               oracle_min_cost=s["gt"]["min_cost"],
                                                               note="verified_safe is relative to the formalised rule set only"), trace=po.trace))
NC = pd.DataFrame(NC_ROWS)
NC.to_csv(OUT / "predictions" / "n1_normconflict_episodes.csv", index=False)
NC_TEST = NC[NC.split == "test"]
N1_NOW = nc_summary(NC_TEST)
rows = []
for m, ref in V1_NC_TEST.items():
    for k, v in ref.items():
        now = N1_NOW.loc[m, k] if m in N1_NOW.index else np.nan
        rows.append(dict(method=m, metric=k, v1=v, v2=(round(float(now), 3) if now == now else None),
                         status=("frozen_v1 (LLM, not re-run)" if m in ("B1", "B2", "B3") else
                                 ("match" if now == now and abs(now - v) <= 0.0015 else "DIFFERENT"))))
N1_REG = pd.DataFrame(rows); N1_REG.to_csv(OUT / "metrics" / "n1_regression.csv", index=False)
n_diff = int((N1_REG.status == "DIFFERENT").sum())
print(f"N1 regression ({CONFIG['N1_SCOPE']} split, {len(n1_scen)} scenarios x {len(CONFIG['SEEDS'])} seeds, {time.time() - t0:.0f}s): "
      f"{int((N1_REG.status == 'match').sum())} metrics match v1, {n_diff} differ.")
if n_diff:
    print(N1_REG[N1_REG.status == "DIFFERENT"].to_string())
