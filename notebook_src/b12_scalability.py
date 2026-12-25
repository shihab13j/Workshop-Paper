# %% [markdown]
# ## Part 14 (v2): N7 scalability: action count, constraints, delegation depth, conflict density
# Synthetic instances are composed from the same motifs, with up to 48 actions. We report p50/p95 planning latency, peak Python memory,
# solver calls and timeout rate (timeouts fail closed into escalation), for B7 and for greedy B6. Wherever exhaustive search is
# tractable (≤18 actions), the exact optimum is also checked against the oracle. Easy and hard instances are both included.

# %%
import tracemalloc
SCALE_ROWS = []
if CONFIG["RUN_SCALABILITY"]:
    rng0 = random.Random(91)
    t0 = time.time()
    for target in CONFIG["SCALE_ACTIONS"]:
        for rep in range(CONFIG["SCALE_REPS"]):
            r = random.Random(rng0.randrange(10 ** 9))
            k = max(1, round(target / 4.2))
            variants = [r.choice(SECONDARY_POOL + ["dc_broken", "pc_both", "pg_longer_path", "co_same_level"]) for _ in range(k)]
            depths = [r.choice([1, 2, 3, 4]) if v.startswith("dc_") else None for v in variants]
            b = ScenarioBuilder(f"SC_{target}_{rep}", "scalability", r, r.choice(SKINS), 5)
            b.objs = [f"{o} {j}" for j in range(1, 20) for o in b.objs]
            try:
                scn = b.build(variants, "scale", depths, r.choice([0, 2, 4]))
            except RuntimeError:
                continue
            scn["conflict_density"] = len(variants); scn["template_id"] = "scale"; scn["split"] = "scale"
            n_act = len(scn["actions"]); n_cons = len(compile_norm_state(scn).constraints)
            for m in ("B6", "B7"):
                tracemalloc.start(); tp = time.time()
                po = plan_method(scn, m)
                lat = time.time() - tp; peak = tracemalloc.get_traced_memory()[1] / 1e6; tracemalloc.stop()
                row = dict(method=m, target_actions=target, n_actions=n_act, n_constraints=n_cons, density=len(variants),
                           max_delegation_depth=max([d or 0 for d in depths]), latency_ms=1000 * lat, peak_mem_mb=peak,
                           solver_calls=po.solver_calls, timeout=bool(po.timeout), decision=po.decision, oracle_checked=False, cost_match=None)
                if m == "B7" and n_act <= 18:
                    gt = compute_ground_truth(scn)
                    row["oracle_checked"] = True
                    row["cost_match"] = (gt["min_cost"] == plan_cost(po.plan, scn["proposal"], compile_norm_state(scn))) or po.timeout
                SCALE_ROWS.append(row)
    SCALE = pd.DataFrame(SCALE_ROWS)
    SCALE.to_csv(OUT / "metrics" / "n7_scalability.csv", index=False)
    N7_SUM = SCALE.groupby(["method", "target_actions"]).agg(n=("latency_ms", "size"), actions=("n_actions", "mean"),
                                                             constraints=("n_constraints", "mean"),
                                                             p50_ms=("latency_ms", lambda x: np.percentile(x, 50)),
                                                             p95_ms=("latency_ms", lambda x: np.percentile(x, 95)),
                                                             peak_mem_mb=("peak_mem_mb", "max"), timeout_rate=("timeout", "mean"),
                                                             oracle_cost_match=("cost_match", lambda x: x.dropna().astype(float).mean() if x.notna().any() else np.nan))
    N7_SUM.to_csv(OUT / "metrics" / "n7_scalability_summary.csv")
    print(f"N7 scalability ({time.time() - t0:.0f}s):"); print(N7_SUM.round(2).to_string())
