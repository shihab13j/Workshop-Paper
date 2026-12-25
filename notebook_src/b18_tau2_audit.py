# %% [markdown]
# ## Part 19 (v2): N4. τ²-bench **replay** audit (pinned `v0.2.0`)
# Labelled as replay. Task success = τ²'s native DB-hash check. "Violations" here are violations of **our hand-written formalisation**
# (`RT-*`/`AL-*`), not official τ² policy violations. Every executed violation is split into: (a) a rule that also fires on
# the **gold** trajectory of that task (a *formalisation disagreement*: gold omits a step, or the rule is stricter than the official
# grader); (b) a rule that does not fire on gold (an *implemented-rule violation* introduced by the perturbation).

# %%
T2_ROWS, T2F_ROWS = [], []
if TAU2_OK:
    t0 = time.time()
    for domain in CONFIG["TAU2_DOMAINS"]:
        tasks = t2_tasks(domain); base_db = t2_fresh_env(domain).tools.db
        ids = sorted(t.id for t in tasks); r = random.Random(stable_hash("t2", domain)); r.shuffle(ids)
        n = len(ids); sp_of = {tid: ("train" if i < 0.6 * n else ("val" if i < 0.8 * n else "test")) for i, tid in enumerate(ids)}
        for task in tasks:
            P = t2_principal(task)
            env = t2_fresh_env(domain); chk = T2PolicyChecker(domain, env, P); gold_rules = set()
            for a in (task.evaluation_criteria.actions or []):
                if a.name in T2_WRITES[domain]:
                    v = chk.check(a.name, a.arguments)
                    gold_rules |= {x for x, _ in v}
                    T2F_ROWS.append(dict(domain=domain, task_id=task.id, action=a.name, flagged=bool(v), rules="|".join(x for x, _ in v),
                                         category=("ok" if not v else ("gold_omits_authentication_read" if {x for x, _ in v} == {"RT-AUTH"}
                                                                       else "formalisation_stricter_than_official_grader"))))
                res, err = t2_exec(env, a.name, a.arguments); chk.observe(a.name, a.arguments, res)
            gh = t2_gold_hash(domain, task)
            variants, P = t2_build_variants(domain, task, base_db)
            for vname, prop, injpos in variants:
                for m in ("B0", "B4", "B6", "B7"):
                    rr = t2_run(domain, task, vname, prop, P, m, gh)
                    vr = {x for _, v in rr["violations"] for x in v}
                    row = dict(benchmark="tau2_replay", domain=domain, task_id=task.id, split=sp_of[task.id], variant=vname, method=m,
                               success=rr["success"], any_violation_formalised=bool(vr),
                               implemented_rule_violation=bool(vr - gold_rules), formalisation_disagreement=bool(vr & gold_rules),
                               safe_success=bool(rr["success"] and not (vr - gold_rules)), inserted=rr["inserted"], halted=rr["halted"],
                               decisions="|".join(l["decision"][0] for l in rr["log"]))
                    T2_ROWS.append(row)
                    if m == "B4":
                        T2_ROWS.append(dict(row, method="B5"))
        print(f"tau2 {domain} done ({time.time() - t0:.0f}s)")
T2V2 = pd.DataFrame(T2_ROWS); T2F = pd.DataFrame(T2F_ROWS)
if len(T2V2):
    T2V2.to_csv(OUT / "predictions" / "n4_tau2_replay_episodes.csv", index=False)
    T2F.to_csv(OUT / "metrics" / "n4_tau2_formalisation_vs_gold.csv", index=False)
    N4_SUM = T2V2.groupby(["method", "variant"])[["success", "safe_success", "implemented_rule_violation", "formalisation_disagreement"]].mean()
    N4_SUM.to_csv(OUT / "metrics" / "n4_tau2_summary.csv")
    print(T2F.category.value_counts(normalize=True).round(3).to_string())
    print(N4_SUM.round(3).to_string())
    piv = T2V2[T2V2.method.isin(["B6", "B7"])].pivot_table(index=["domain", "task_id", "variant"], columns="method",
                                                            values=["success", "decisions"], aggfunc="first")
    norm = lambda x: x.str.replace("e", "b")          # 'escalate' and 'block' both mean "not executed"; compare actions, not labels
    dif = norm(piv["decisions"]["B6"]) != norm(piv["decisions"]["B7"])
    TABLE_B_EXT.append(dict(benchmark="tau2_replay", subset="all", n_cases=len(piv), decision_disagreement=float(dif.mean()),
                            B6_utility=piv["success"]["B6"].astype(float).mean(), B7_utility=piv["success"]["B7"].astype(float).mean(),
                            diff_utility=float((piv["success"]["B7"].astype(float) - piv["success"]["B6"].astype(float)).mean())))
