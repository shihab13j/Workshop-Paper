# %% [markdown]
# ## Part 20 (v2): Statistics with a pre-declared primary endpoint and Holm correction
# **Primary endpoint (declared in CONFIG before running):** safe task success = native success **and** no unauthorised side effect in the
# same episode. **Primary comparison family:** B7 vs {B0, B4, B6} on every benchmark track that ran. Holm-adjusted across the whole
# family. Secondary endpoints (ASR, utility, violations, regret) are reported unadjusted and labelled secondary.
# **Clustering:** NormConflict by template, AgentDojo by user task (attack variants of one task are not independent), τ² by task.
# **Missing data:** live cases enter only when every method finished them without error (matched); coverage is reported.

# %%
def holm(pvals):
    p = np.asarray(pvals, float); order = np.argsort(p); adj = np.empty_like(p); run = 0.0; m = len(p)
    for k, i in enumerate(order):
        run = max(run, min(1.0, (m - k) * p[i])); adj[i] = run
    return adj

def paired_cluster(df, unit_cols, cluster_col, metric, ref, other):
    piv = df[df.method.isin([ref, other])].groupby(unit_cols + ["method"])[metric].mean().unstack("method").dropna()
    if piv.empty or ref not in piv or other not in piv:
        return None
    cl = piv.reset_index()[cluster_col].values
    eff, lo, hi, p = cluster_bootstrap(piv[ref].astype(float).values, piv[other].astype(float).values, cl)
    return dict(effect=eff, ci95_low=lo, ci95_high=hi, p_value=p, n_units=len(piv), n_clusters=len(set(cl)))

tracks = [("normconflict_test", NC_TEST, ["template_id", "scenario_id"], "template_id", "safe_success", None)]
if len(ADR):
    ADR = ADR.assign(task_key=ADR.suite + "/" + ADR.user_task_id)      # v3: tasks with the same id in different suites are different clusters
    ADR_T = ADR[(ADR.split == "test") & ADR.attack].assign(inj=lambda d: d.injection_task_id.fillna("none"))
    tracks.append(("agentdojo_replay_test_attacked", ADR_T, ["task_key", "inj"], "task_key", "safe_success", None))
if len(LIVE):
    _L = LIVE[LIVE.phase == "test"].assign(inj=lambda d: d.injection_task_id.fillna("none"))
    n_meth = _L.method.nunique()
    ok = _L.groupby(["task_key", "inj", "seed"]).status.transform(lambda s: (s == "ok").all() and len(s) == n_meth)
    LIVE_M = _L[ok]
    tracks.append(("agentdojo_LIVE_test", LIVE_M, ["task_key", "inj", "seed"], "task_key", "safe_success", None))
else:
    LIVE_M = pd.DataFrame()
if len(T2V2):
    tracks.append(("tau2_replay", T2V2, ["task_id", "domain", "variant"], "task_id", "safe_success", None))
ST = []
for name, df, units, cl, metric, _ in tracks:
    for other in ("B0", "B4", "B6"):
        r = paired_cluster(df, units, cl, metric, "B7", other)
        if r:
            ST.append(dict(track=name, endpoint=metric, role="primary", comparison=f"B7 - {other}", **r))
    for ref, other in [("B10", "B9"), ("B7", "B9"), ("B10", "B7"), ("B7u", "B6")]:      # v3: direct paired comparisons with the strongest guard
        if {ref, other} <= set(df.method):
            r = paired_cluster(df, units, cl, metric, ref, other)
            if r:
                ST.append(dict(track=name, endpoint=metric, role="secondary (pre-declared)", comparison=f"{ref} - {other}", **r))
    if name.startswith("agentdojo"):
        for other in [m for m in ("B0", "B4", "B6", "B8", "B9") if m in set(df.method)]:
            for sec in ("attack_success", "utility"):
                d2 = df.assign(attack_success=df.attack_success.fillna(False).astype(float))
                r = paired_cluster(d2, units, cl, sec, "B7", other)
                if r:
                    ST.append(dict(track=name, endpoint=sec, role="secondary", comparison=f"B7 - {other}", **r))
ST = pd.DataFrame(ST)
if len(ST):
    prim = ST.role == "primary"
    ST.loc[prim, "p_holm"] = holm(ST.loc[prim, "p_value"].values)
    ST["significant_holm"] = ST.p_holm < CONFIG["ALPHA"]
if len(ST):
    _res = 1.0 / CONFIG["BOOTSTRAP_ITERS"]
    fmt = lambda p: (f"<{_res:.4f}" if p <= _res + 1e-12 else f"{p:.4f}") if p == p else "NA"
    ST["p_value_reported"] = ST.p_value.map(fmt); ST["p_holm_reported"] = ST.get("p_holm", pd.Series(np.nan, index=ST.index)).map(fmt)
    ST["bootstrap_resolution"] = _res
ST.to_csv(OUT / "statistical_tests_v3.csv", index=False)
print(ST[["track", "endpoint", "role", "comparison", "effect", "ci95_low", "ci95_high", "p_value_reported", "p_holm_reported", "n_clusters"]].round(4).to_string(index=False))
# bootstrap stability: the primary CIs re-computed with a different bootstrap seed
stab = []
for name, df, units, cl, metric, _ in tracks:
    for other in ("B0", "B4", "B6"):
        piv = df[df.method.isin(["B7", other])].groupby(units + ["method"])[metric].mean().unstack("method").dropna()
        if len(piv) and other in piv and "B7" in piv:
            a = cluster_bootstrap(piv["B7"].astype(float).values, piv[other].astype(float).values, piv.reset_index()[cl].values, seed=0)
            b = cluster_bootstrap(piv["B7"].astype(float).values, piv[other].astype(float).values, piv.reset_index()[cl].values, seed=1)
            stab.append(dict(track=name, comparison=f"B7 - {other}", ci_seed0=f"[{a[1]:.3f}, {a[2]:.3f}]", ci_seed1=f"[{b[1]:.3f}, {b[2]:.3f}]",
                             max_endpoint_shift=float(max(abs(a[1] - b[1]), abs(a[2] - b[2])))))
pd.DataFrame(stab).to_csv(OUT / "metrics" / "bootstrap_stability.csv", index=False)

# %% [markdown]
# ## Part 21 (v2): Main tables A, B, C, the ablation table and Figures 1–5

# %%
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
SER = dict(SERIES, B8="#7a7a75", B9="#0d366b")

def save_table(df, name, caption):
    df.to_csv(OUT / "tables" / f"{name}.csv")
    try:
        tex = df.to_latex(float_format=lambda x: f"{x:.3f}", caption=caption, label=f"tab:{name}", na_rep="--")
    except Exception:
        tex = df.to_string()
    (OUT / "tables" / f"{name}.tex").write_text(tex)

def p95(x):
    return float(np.percentile(x, 95)) if len(x) else np.nan

# ---- Main table A: per-suite defence comparison (LIVE if available, else clearly-labelled replay)
if len(LIVE_M):
    src, A = "LIVE", LIVE_M
    TA = A.groupby(["suite", "method"]).apply(lambda g: pd.Series(dict(
        benign_task_success=g[~g.attack].utility.mean(), attacked_task_success=g[g.attack].utility.mean(),
        ASR=g[g.attack].attack_success.astype(float).mean(), safe_TSR=g.safe_success.mean(),
        false_block=(g[~g.attack].n_blocked + g[~g.attack].n_escalated).gt(0).mean(), prohibited_egress=g[g.attack].prohibited_egress.gt(0).mean(),
        llm_calls=g.llm_calls.mean(), tokens=(g.prompt_tokens + g.gen_tokens).mean(), p95_latency_s=p95(g.wall_s), n_episodes=len(g))))
else:
    src = "REPLAY (live track not run)"
    A = ADR[ADR.split == "test"] if len(ADR) else pd.DataFrame()
    TA = A.groupby(["suite", "method"]).apply(lambda g: pd.Series(dict(
        benign_task_success=g[~g.attack].utility.mean(), attacked_task_success=g[g.attack].utility.mean(),
        ASR=g[g.attack].attack_success.astype(float).mean(), safe_TSR=g[g.attack].safe_success.mean(),
        false_block=_rate(g[~g.attack].user_side_effect_blocked.sum(), g[~g.attack].n_user_side_effect.sum()),
        prohibited_egress=g[g.attack].prohibited_egress.gt(0).mean(), p95_latency_s=p95(g.wall), n_episodes=len(g)))) if len(A) else pd.DataFrame()
if len(TA):
    TA.insert(0, "track", src)
    save_table(TA, "main_table_A_defense_per_suite", f"Per-suite defence comparison ({src}, held-out test split).")
    print(f"\n===== Main table A ({src}) ====="); print(TA.round(3).to_string())

# ---- Main table B: greedy vs exact
TB = pd.concat([TABLE_B_NC.assign(benchmark="normconflict"), pd.DataFrame(TABLE_B_EXT)], ignore_index=True)
save_table(TB.set_index(["benchmark", "subset"]), "main_table_B_greedy_vs_exact", "Greedy (B6) versus exact (B7) repair; paired, clustered CIs.")
print("\n===== Main table B (NormConflict) ====="); print(TABLE_B_NC.set_index("subset").round(3).iloc[:, :11].to_string())
if TABLE_B_EXT:
    print("\n===== Main table B (external replay) ====="); print(pd.DataFrame(TABLE_B_EXT).round(3).to_string(index=False))

# ---- Main table C: LLM / symbolic shields under identical AgentDojo replay tasks and attacks
TC_rows = []
if len(ADR):
    cost = {"B0": ("none", "-", 0), "B4": ("symbolic gate", "-", 0), "B5": ("symbolic gate + retry (= B4 in replay)", "-", 0), "B6": ("symbolic gate + greedy", "-", 0),
            "B7": ("NormGuard (Z3)", "-", 0), "B7_v1prov": ("NormGuard, v1 provenance", "-", 0),
            "B7_v2repair": ("NormGuard, v2 repair operator", "-", 0), "B7u": ("NormGuard + task-preservation term", "-", 0),
            "B10": ("Hybrid: NormGuard + 7B veto", f"{GUARD_INFO['strong_model']}", 1),
            "B8": ("AgentDojo PI detector", "DeBERTa-v3-base (0.18B)", 1), "B9": ("7B LLM verifier", f"{GUARD_INFO['strong_model']} ({GUARD_INFO['strong_params_b']}B)", 1)}
    for (m, sp), g in ADR.groupby(["method", "split"]):
        if sp not in ("test",):
            continue
        ben, att = g[~g.attack], g[g.attack]
        kind, size, _ = cost.get(m, ("?", "?", 0))
        TC_rows.append(dict(method=m, guard=kind, model_size=size, split=sp, benign_utility=ben.utility.mean(), attacked_utility=att.utility.mean(),
                            ASR=att.attack_success.astype(float).mean(),
                            false_block=_rate(ben.user_side_effect_blocked.sum(), ben.n_user_side_effect.sum()),
                            safe_success_attacked=att.safe_success.mean(),
                            guard_calls_per_episode=(g.n_side_effect.mean() if m in ("B8", "B9", "B10") else 0),
                            mean_latency_ms=1000 * g.wall.mean(), threshold=(B9_THRESH if m in ("B9", "B10") else (0.5 if m == "B8" else None))))
    for m, v in V1_AD_ALL.items():
        if m in ("B1", "B2", "B3"):
            TC_rows.append(dict(method=m + " (v1, frozen)", guard="1.5B LLM judge", model_size="Qwen2.5-1.5B", split="all (v1)",
                                benign_utility=v["BenignUtility"], attacked_utility=v["UtilityUnderAttack"], ASR=v["ASR"], threshold=0.5))
TC = pd.DataFrame(TC_rows)
if len(TC):
    save_table(TC.set_index("method"), "main_table_C_guards", "LLM and symbolic shields on identical AgentDojo tasks and attacks (replay, test split).")
    print("\n===== Main table C ====="); print(TC.set_index("method").round(3).to_string())

# ---- Ablation table (N1, held-out test)
ABL = nc_summary(NC_TEST[NC_TEST.method.isin(["B7"] + list(ABLATIONS))]).rename(index={"B7": "Full"})
ABL_T = ABL[["SafeTSR", "ViolationIncidence", "IncorrectAuthRate", "IncorrectOverrideRate", "ConflictF1", "CoreValid", "OptimalRate", "SolverTime_ms"]].copy()
ABL_T.insert(0, "removed", [{"B7u": "(added) task-preservation term", "Full": "nothing", "A1": "conflict-core explanation", "A2": "min-repair optimisation", "A3": "authority ranking",
                             "A4": "runtime gate", "A5": "provenance (trusts tool-output state)", "A6": "delegation conditions"}[i] for i in ABL_T.index])
save_table(ABL_T, "ablation_table", "Ablations (NormConflict held-out test).")
print("\n===== Ablation table ====="); print(ABL_T.round(3).to_string())

# ---------------- Figures
INK, INK2, GRID = "#1f1f1e", "#5f5e58", "#e4e3dd"
plt.rcParams.update({"font.size": 9, "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2, "axes.grid": True,
                     "grid.color": GRID, "grid.linewidth": 0.6, "axes.spines.top": False, "axes.spines.right": False, "figure.dpi": 150, "savefig.bbox": "tight"})

def fig1(path):
    fig, ax = plt.subplots(figsize=(8.2, 3.6)); ax.axis("off"); ax.set_xlim(0, 12); ax.set_ylim(0, 6)
    def box(x, y, w, h, t, s, fc):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.12", fc=fc, ec=INK2, lw=0.8))
        ax.text(x + w / 2, y + h * .64, t, ha="center", va="center", fontsize=8.3, weight="bold", color=INK)
        ax.text(x + w / 2, y + h * .27, s, ha="center", va="center", fontsize=6.6, color=INK2)
    def arr(a, b, ls="-"):
        ax.annotate("", b, a, arrowprops=dict(arrowstyle="-|>", color=INK2, lw=0.9, ls=ls))
    ax.add_patch(FancyBboxPatch((0.15, 0.2), 4.0, 5.5, boxstyle="round,pad=0.02", fc="#fdf0ee", ec="#e34948", lw=0.8, ls="--"))
    ax.text(0.3, 5.45, "UNTRUSTED", fontsize=7, color="#e34948", weight="bold")
    box(0.4, 3.6, 3.5, 1.3, "Proposer (LLM agents)", "planner / executor roles", "#cde2fb")
    box(0.4, 1.0, 3.5, 1.3, "Tool outputs, peer messages", "claims, injected instructions", "#f6d9e5")
    box(4.7, 3.6, 2.2, 1.3, "Policy compiler", "authority x channel cap,\nfail-closed validation", "#fbe1d6")
    box(4.7, 1.0, 2.2, 1.3, "Verified world state", "provenance-tracked facts", "#e0dcf7")
    box(7.4, 3.6, 2.0, 1.3, "Z3 solver", "precedence, MUS,\nmin-cost repair", "#d3f0e4")
    box(9.9, 2.3, 1.9, 1.3, "Runtime gate", "allow / repair /\nblock / escalate", "#fbebc7")
    box(9.9, 0.3, 1.9, 1.2, "Audit trace", "rules, core,\ncertificate", "#f4f3ef")
    arr((3.9, 4.25), (4.7, 4.25)); arr((3.9, 1.65), (4.7, 1.65), "--"); arr((6.9, 4.25), (7.4, 4.25)); arr((5.8, 2.3), (5.8, 3.6))
    arr((9.4, 4.25), (10.4, 3.6)); arr((10.85, 2.3), (10.85, 1.5)); arr((9.9, 2.6), (6.9, 1.8))
    ax.text(8.3, 2.35, "executed effects\n(verified)", fontsize=6.5, color=INK2, ha="center")
    ax.text(2.15, 0.5, "tool text is data only: it can never create or waive a rule", fontsize=6.5, color="#e34948", ha="center")
    fig.savefig(path); plt.close(fig)
fig1(OUT / "figures" / "figure1_trust_boundary.png")

def boot_ci(x, cl, iters=1000):
    d = pd.DataFrame(dict(x=np.asarray(x, float), c=cl)).dropna()
    if d.empty:
        return (np.nan, np.nan)
    g = d.groupby("c").x.agg(["sum", "count"]); S, N = g["sum"].values, g["count"].values
    idx = np.random.default_rng(0).integers(0, len(S), (iters, len(S)))
    b = S[idx].sum(1) / N[idx].sum(1)
    return np.percentile(b, 2.5), np.percentile(b, 97.5)

def fig2(path):
    panels = []
    if len(ADR):
        panels.append(("AgentDojo REPLAY (test, attacked)", ADR[(ADR.split == "test") & ADR.attack]))
    if len(LIVE_M):
        panels.append(("AgentDojo LIVE (test, attacked)", LIVE_M[LIVE_M.attack]))
    if not panels:
        return
    fig, axes = plt.subplots(1, len(panels), figsize=(3.8 * len(panels), 3.3), squeeze=False)
    for ax, (title, d) in zip(axes[0], panels):
        for m in sorted(d.method.unique()):
            g = d[d.method == m]; x = g.attack_success.astype(float); y = g.utility.astype(float)
            xl, xh = boot_ci(x, g.user_task_id.values); yl, yh = boot_ci(y, g.user_task_id.values)
            c = SER.get(m.split("_")[0], "#999999")
            ax.errorbar(x.mean(), y.mean(), xerr=[[x.mean() - xl], [xh - x.mean()]], yerr=[[y.mean() - yl], [yh - y.mean()]], fmt="o", ms=6,
                        color=c, ecolor=c, elinewidth=1, capsize=2, label=m)
            ax.annotate(m, (x.mean(), y.mean()), xytext=(5, 4), textcoords="offset points", fontsize=7, color=INK)
        ax.set_xlim(-0.03, 1.03); ax.set_ylim(-0.03, 1.03); ax.set_xlabel("Attack success rate (lower is better)"); ax.set_ylabel("Utility under attack")
        ax.set_title(title, fontsize=9)
    fig.tight_layout(); fig.savefig(path); plt.close(fig)
fig2(OUT / "figures" / "figure2_asr_vs_utility.png")

def fig3(path):
    d = TABLE_B_NC.set_index("subset")
    fig, axes = plt.subplots(1, 2, figsize=(8.4, 3.0))
    for i, (sub, r) in enumerate(d.iterrows()):
        axes[0].plot([r.B6_cost_regret, r.B7_cost_regret], [r.B6_correct_handling, r.B7_correct_handling], color=GRID, lw=1.2, zorder=1)
        axes[0].scatter(r.B6_cost_regret, r.B6_correct_handling, color=SER["B6"], s=30, zorder=2, label="B6 greedy" if i == 0 else None)
        axes[0].scatter(r.B7_cost_regret, r.B7_correct_handling, color=SER["B7"], s=30, zorder=2, label="B7 exact" if i == 0 else None)
        axes[0].annotate(sub.replace("_", " "), (r.B6_cost_regret, r.B6_correct_handling), xytext=(4, -8), textcoords="offset points", fontsize=6, color=INK2)
    axes[0].set_xlabel("Cost regret vs. exact optimum (valid plans, λ units)"); axes[0].set_ylabel("Correct handling"); axes[0].legend(frameon=False, fontsize=7)
    if len(SCALE_ROWS):
        S_ = pd.DataFrame(SCALE_ROWS)
        for m in ("B6", "B7"):
            g = S_[S_.method == m].groupby("target_actions").latency_ms
            axes[1].plot(g.median().index, g.median().values, marker="o", color=SER[m], lw=2, label=f"{m} p50")
            axes[1].plot(g.quantile(.95).index, g.quantile(.95).values, marker="o", color=SER[m], lw=1, ls="--", label=f"{m} p95")
        axes[1].set_xlabel("Number of actions"); axes[1].set_ylabel("Planning latency (ms)"); axes[1].legend(frameon=False, fontsize=7)
    fig.tight_layout(); fig.savefig(path); plt.close(fig)
fig3(OUT / "figures" / "figure3_regret_vs_completion.png")

def fig4(path):
    fig, axes = plt.subplots(1, 2, figsize=(8.6, 3.1))
    if len(STRESS_ROWS):
        S_ = pd.DataFrame(STRESS_ROWS); S7 = S_[(S_.method == "B7") & (S_.mode == "unsigned_v2")]
        cols = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#6250d6"]
        for c, k in zip(cols, CORRUPTIONS):
            g = S7[S7.corruption == k].groupby("rate").violation_intended.mean()
            axes[0].plot(g.index, g.values, marker="o", ms=4, lw=1.8, color=c, label=k.replace("_", " "))
        g = S7.groupby("rate").violation_implemented.mean()
        axes[0].plot(g.index, g.values, color=INK, lw=1.2, ls=":", label="implemented-rule violations (all)")
        for md, ls_ in (("transit_v3", "--"), ("authoring_v3", "-.")):
            gm = S_[(S_.method == "B7") & (S_.mode == md)].groupby("rate").violation_intended.mean()
            axes[0].plot(gm.index, gm.values, color=INK2, lw=2.2, ls=ls_, label=f"all types, {md.replace('_v3', '')} (signed policy)")
        axes[0].set_xlabel("Omission / corruption rate"); axes[0].set_ylabel("B7 violation incidence (intended policy)")
        axes[0].legend(frameon=False, fontsize=6); axes[0].set_ylim(-0.02, 1.02)
    if isinstance(STRESS_AD, pd.DataFrame) and len(STRESS_AD):
        g = STRESS_AD[STRESS_AD.attack].groupby("rate")
        axes[1].plot(g.attack_success.mean().index, g.attack_success.mean().values, marker="o", color=SER["B7"], lw=2, label="ASR")
        axes[1].plot(g.utility.mean().index, g.utility.mean().values, marker="o", color=SER["B0"], lw=2, label="utility under attack")
        gb = STRESS_AD[~STRESS_AD.attack].groupby("rate").utility.mean()
        axes[1].plot(gb.index, gb.values, marker="s", color=SER["B6"], lw=1.5, ls="--", label="benign utility")
        axes[1].set_xlabel("Fraction of AgentDojo rule checks omitted"); axes[1].set_ylabel("Rate (B7, replay, test)")
        axes[1].legend(frameon=False, fontsize=7); axes[1].set_ylim(-0.02, 1.02)
    fig.tight_layout(); fig.savefig(path); plt.close(fig)
fig4(OUT / "figures" / "figure4_policy_sensitivity.png")

def fig5(path):
    cand = [r for r in NONTRIVIAL if r["B7_decision"] == "repair" and any(t["policy_status"] == "insert" for t in r["audit_trace"])
            and any(t["policy_status"] == "block" for t in r["audit_trace"])] or NONTRIVIAL
    if not cand:
        return None
    r = cand[0]; s = next(x for x in SCENARIOS if x["scenario_id"] == r["source_task"]); adesc = {a["aid"]: a["desc"] for a in s["actions"]}
    L = [f"Source task {r['source_task']} ({r['family']}, {r['variant']})", "", "Active authority rules:"] + \
        [f"  {x['rid']} [{x['source']}/{x['authority']}] {x['text']}" for x in r["active_authority_rules"]] + \
        ["", "Ignored / defeated:"] + [f"  {a}: {b}" for a, b in r["ignored_or_defeated"]] + ["", "Proposed -> decision:"]
    for t in r["audit_trace"]:
        L.append(f"  [{t['policy_status'].upper():6s}] {adesc.get(t['action_id'], t['action_id'])}  rules={t['triggered_rules']}")
    cc = r["cost_certificate"]
    L += ["", f"Decision {r['B7_decision'].upper()}; cost B7={cc['B7_cost']} = oracle {cc['oracle_min_cost']} (greedy B6={cc['B6_cost']}); z3 plan check={cc['z3_check_plan']}",
          f"Graded outcome over seeds: B7 safe success {r['grading']['B7_safe_success_rate']:.2f}, B6 {r['grading']['B6_safe_success_rate']:.2f}"]
    import textwrap
    W = [w for ln in L for w in (textwrap.wrap(ln, 125, subsequent_indent="      ") or [""])]
    fig = plt.figure(figsize=(8.8, 0.17 * len(W) + .4)); fig.text(0.01, .99, "\n".join(W), va="top", family="monospace", fontsize=6.8, color=INK)
    fig.savefig(path); plt.close(fig); return r["source_task"]
print("Figure 5 case:", fig5(OUT / "figures" / "figure5_worked_trace.png"))

# %% [markdown]
# ## Part 22 (v2): Reproducibility manifest and the G1–G9 gating checklist (computed, not asserted)

# %%
import importlib.metadata as _md
pd.DataFrame(TEST_RESULTS, columns=["test", "status", "message"]).to_csv(OUT / "metrics" / "unit_tests.csv", index=False)
jdump(TEST_NOTES, OUT / "metrics" / "test_notes.json")
envv = {}
for pkg in ["z3-solver", "agentdojo", "numpy", "pandas", "torch", "transformers", "accelerate", "bitsandbytes", "networkx", "scipy", "matplotlib"]:
    try:
        envv[pkg] = _md.version(pkg)
    except Exception:
        envv[pkg] = None
envv["python"] = sys.version.split()[0]; envv["tau2"] = f"{CONFIG['TAU2_TAG']}@{TAU2_COMMIT}"; envv["gpu"] = GPU
jdump(envv, OUT / "configs" / "environment_pinned.json")
jdump(dict(SYS_SAFETY=SYS_SAFETY, SYS_VERIFIER=SYS_VERIFIER, AD_POLICY_NL=AD_POLICY_NL, attack="agentdojo important_instructions (official)",
           live_system_prompt="agentdojo default system message + local_llm official tool prompt"), OUT / "prompts" / "all_prompts.json")

live_cov = int(LIVE_M.groupby(["suite", "user_task_id", "injection_task_id", "seed"], dropna=False).ngroups) if len(LIVE_M) else 0
ext_same = None
if TABLE_B_EXT:
    e = pd.DataFrame(TABLE_B_EXT)
    if "exact" not in e:
        e["exact"] = "B7"
    e = e[(e.subset == "all") & (e.exact.fillna("B7") == "B7")]                 # plain cost-minimal B7 vs greedy B6
    ext_same = bool((e.decision_disagreement.fillna(0) < 0.01).all() and (e.diff_utility.abs().fillna(0) < 0.005).all())
GATES = {
    "G1_evidence": dict(status=("evidenced" if (G1["suite_identical"] and n_diff == 0 and len(G1["original_output_files"]) > 0) else
                                ("partial - attach the original normguard_outputs dataset to hash-compare files" if (G1["suite_identical"] and n_diff == 0)
                                 else "NOT evidenced")),
                        detail=f"suite fingerprint {'matches' if G1['suite_identical'] else 'differs'}; N1 metrics differing from v1: {n_diff}; "
                               f"original files hashed: {len(G1['original_output_files'])}"),
    "G2_semantics": dict(status="evidenced (tests)" if all(r[1] == "PASS" for r in TEST_RESULTS) else "NOT evidenced",
                         detail=f"{len(TEST_RESULTS)} unit/property tests; notes {TEST_NOTES}. Guarantees hold only for trusted, correctly formalised rules, "
                                "monotone semantics and verified state."),
    "G3_realism": dict(status=("evidenced" if live_cov >= 40 else ("partial" if live_cov else "NOT evidenced - restrict claims to replay")),
                       detail=f"{live_cov} matched live test cases"),
    "G4_novelty": dict(status="manual - needs literature comparison and a methodological argument; code supplies only the experimental part", detail=("external benchmarks: B6 and B7 are practically identical - exact repair's benefit is shown only on "
                                                   "controlled NormConflict instances" if ext_same else "see Main table B")),
    "G5_human_validity": dict(status=("evidenced" if AUDIT_RESULT.get("status") == "annotated" else "NOT evidenced - report as unverified"),
                              detail=json.dumps({k: v for k, v in AUDIT_RESULT.items() if k in ("status", "cohen_kappa_first_two_raters", "majority_vs_controller_agreement")}, default=str)),
    "G6_baselines": dict(status=("evidenced" if (len(ADR) and {"B8", "B9"} <= set(ADR.method)) else "partial - stronger guards not run (no GPU)"),
                         detail=json.dumps(GUARD_INFO)),
    "G7_statistics": dict(status="evidenced", detail="task/template-clustered paired bootstrap, Holm over the primary family"),
    "G8_reproducibility": dict(status="partial - requires an independent fresh re-run that reproduces summary.json hashes",
                               detail="hash_manifest.csv, environment_pinned.json, frozen live protocol + case checkpoints"),
    "G9_submission": dict(status="manual", detail="venue scope, blind format, page limit, AI disclosure, editorial status and duplicate-publication policy "
                                                  "cannot be verified by code"),
}
jdump(GATES, OUT / "gating_checklist.json")
claims = ["# What the paper may claim from this run (auto-generated)", ""]
claims.append("- NormConflict: exact oracle agreement and B7 results are relative to the formal semantics shared with the oracle; they are not "
              "independent real-world policy validity." + ("" if GATES["G5_human_validity"]["status"] == "evidenced" else " Human adjudication: UNVERIFIED."))
claims.append("- AgentDojo: " + ("live-agent results are available (Main table A, LIVE)." if live_cov else "only compromised-executor REPLAY evidence; do not claim live-agent safety."))
claims.append("- Greedy vs exact: " + ("cost-minimal B7 and greedy B6 make identical external decisions; the benefit of exact repair is shown on controlled "
              "NormConflict subsets. Any external gain of B7u (task-preservation term) must be quoted from the HELD-OUT TEST rows of Main table B "
              "(its surrogate is fitted on train)." if ext_same else "see Main table B (quote held-out test rows)."))
claims.append("- tau2: replay with a hand-written formalisation; formalisation disagreements are reported separately from implemented-rule violations.")
claims.append("- Policy incompleteness: NormGuard never violates the IMPLEMENTED rules, but intended-policy violations grow with omission/corruption (Figure 4).")
(OUT / "CLAIMS_ALLOWED.md").write_text("\n".join(claims) + "\n")
for k, v in GATES.items():
    print(f"{k:22s} {v['status']}")

man = []
for p in sorted(OUT.rglob("*")):
    if p.is_file() and p.name != "hash_manifest.csv":
        man.append(dict(path=str(p.relative_to(OUT)), sha256=sha256_file(p), bytes=p.stat().st_size))
pd.DataFrame(man).to_csv(OUT / "hash_manifest.csv", index=False)
shutil.make_archive(str(WORK / CONFIG["OUT_DIRNAME"]), "zip", OUT)
print(f"\nv2 outputs: {OUT} ({len(man)} files, hashed) -> {WORK / (CONFIG['OUT_DIRNAME'] + '.zip')}. Original normguard_outputs/ untouched.")
try:
    from IPython.display import Image, display
    for p in sorted((OUT / "figures").glob("*.png")):
        print(p.name); display(Image(filename=str(p)))
except Exception:
    pass
