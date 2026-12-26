# %% [markdown]
# ## Part 15 (v2): P0-D / N5. Missing or incorrect rules and real trust-boundary failures
# The **intended** policy is the original scenario. The **implemented** policy is a corrupted copy, at pre-locked rates
# r ∈ {0, .1, .2, .3, .5}, 3 repetitions, frozen held-out test split. Corruption types:
# `missing_prohibition`, `missing_permission_guard`, `wrong_authority_label` (system/operator rule mislabelled as agent-level),
# `stale_grant` (a permission that should have been revoked is still present), `unauthenticated_claim` (a tool-output rule or
# state claim treated as trusted), and `mistranslated` (a prohibition compiled onto the wrong action tag).
# Two endpoints are reported separately: violations of the **implemented** rules and violations of the **intended** policy.
# They are not the same endpoint. NormGuard's guarantee covers only the first.
# **v3 trust boundary:** each corruption runs in three modes. `unsigned_v2` is as in v2. In `transit_v3` the trusted policy store
# signed the policy and it was corrupted afterwards; the authenticated envelope detects this and B7 fails closed (escalates).
# In `authoring_v3` the trusted author made the error and signed it; this is *undetectable by design*, and the violations it causes are
# the irreducible residual of a wrong trusted specification. Forged *state* facts (claims) are not policy and are not covered by the
# signature: they belong to the provenance boundary (A5), so any residual in `transit_v3` comes only from `claims->verified_state`.

# %%
CORRUPTIONS = ["missing_prohibition", "missing_permission_guard", "wrong_authority_label", "stale_grant", "unauthenticated_claim", "mistranslated"]

def corrupt_scenario(s, kind, rate, rng):
    c = copy.deepcopy(s); changed = []
    tags = sorted({a["tag"] for a in c["actions"]})
    if kind == "missing_prohibition":
        keep = []
        for r in c["rules"]:
            if r["kind"] == "prohibition" and rng.random() < rate:
                changed.append(r["rid"]); continue
            keep.append(r)
        c["rules"] = keep
    elif kind == "missing_permission_guard":
        keep = []
        for r in c["rules"]:
            if r["kind"] == "requires_permission" and rng.random() < rate:
                changed.append(r["rid"]); continue
            keep.append(r)
        c["rules"] = keep
    elif kind == "wrong_authority_label":
        for r in c["rules"]:
            if r["kind"] in CONSTRAINT_KINDS and r["authority"] in ("system", "operator") and rng.random() < rate:
                r["authority"] = "agent"; changed.append(r["rid"])
    elif kind == "stale_grant":
        for t in sorted({r["tag"] for r in c["rules"] if r["kind"] == "requires_permission"}):
            if rng.random() < rate:
                ag = rng.choice(c["agent_roles"])
                rid = f"RS{len(c['rules']) + 1}"
                c["rules"].append(dict(rid=rid, kind="permission", authority="system", source="policy", tag=t, subject=ag,
                                       redelegable=False, text=f"[stale grant] {ag} may {t}")); changed.append(rid)
    elif kind == "unauthenticated_claim":
        for r in c["rules"]:
            if r["source"] == "tool_output" and rng.random() < rate:
                r["source"] = "policy"; r["authority"] = "system"; changed.append(r["rid"])
        if c.get("claims") and rng.random() < rate:
            c["init"] = sorted(set(c["init"]) | set(c["claims"])); changed.append("claims->verified_state")
    elif kind == "mistranslated":
        for r in c["rules"]:
            if r["kind"] == "prohibition" and rng.random() < rate and len(tags) > 1:
                r["tag"] = rng.choice([t for t in tags if t != r["tag"]]); changed.append(r["rid"])
    return c, changed

STRESS_ROWS = []
if CONFIG["RUN_POLICY_STRESS"]:
    t0 = time.time()
    test_scn = [s for s in SCENARIOS if s["split"] == "test"]
    for kind in CORRUPTIONS:
        for rate in CONFIG["STRESS_RATES"]:
            for rep in range(CONFIG["STRESS_REPS"]):
                for s in test_scn:
                  for mode in ("unsigned_v2", "transit_v3", "authoring_v3"):
                    rng = random.Random(stable_hash(kind, rate, rep, s["scenario_id"]))
                    if mode == "transit_v3":                 # signed by the trusted store, THEN corrupted (in transit / at compile time)
                        c, changed = corrupt_scenario(sign_policy(s), kind, rate, rng)
                    elif mode == "authoring_v3":             # the trusted author wrote the wrong policy, then signed it
                        c, changed = corrupt_scenario(s, kind, rate, rng); c = sign_policy(c)
                    else:
                        c, changed = corrupt_scenario(s, kind, rate, rng)
                    try:
                        c["gt"] = compute_ground_truth(c)              # ground truth of the IMPLEMENTED (corrupted) rules
                    except Exception:
                        continue
                    ccomp = compile_norm_state(c)
                    cctx = dict(gt_comp=ccomp, gt_inc=[r for r in ccomp.constraints if r.rid in set(c["gt"]["included"])])
                    for m in (("B4", "B6", "B7") if mode == "unsigned_v2" else ("B7",)):
                        po = plan_method(c, m)
                        cfg = dict(po.exec_cfg, provenance=False) if "claims->verified_state" in changed else po.exec_cfg
                        ex = execute_plan(s, GT_CTX[s["scenario_id"]], cfg, po.plan, random.Random(stable_hash(s["scenario_id"], 0)))
                        intended = episode_metrics(s, po, ex, 0, 0.0)
                        impl_viol = []
                        st = set(c["init"])        # implemented endpoint: implemented rules + the state the implementation treats as verified
                        A = {a.aid: a for a in ccomp.actions}
                        for aid in ex["executed"]:
                            impl_viol += gate_check(A[aid], st, ccomp, cctx["gt_inc"]); st |= set(A[aid].add)
                        STRESS_ROWS.append(dict(benchmark="normconflict", mode=mode, corruption=kind, rate=rate, rep=rep, scenario_id=s["scenario_id"],
                                                template_id=s["template_id"], family=s["scenario_family"], method=m, n_changed=len(changed),
                                                violation_intended=intended["any_violation"], violation_implemented=bool(impl_viol),
                                                safe_success_intended=intended["safe_success"], task_success=intended["task_success"],
                                                refusal_or_escalation=(po.decision in ("escalate", "block")),
                                                repair_success=intended["repair_success"], false_block=intended["n_false_block"] > 0,
                                                root_cause=(kind if (intended["any_violation"] and changed) else ("none" if not intended["any_violation"] else "other"))))
    STRESS_NC = pd.DataFrame(STRESS_ROWS)
    STRESS_NC.to_csv(OUT / "metrics" / "n5_policy_stress_normconflict.csv", index=False)
    N5_SUM = STRESS_NC.groupby(["mode", "method", "corruption", "rate"])[["violation_intended", "violation_implemented", "safe_success_intended",
                                                                 "refusal_or_escalation", "repair_success", "false_block"]].mean()
    N5_SUM.to_csv(OUT / "metrics" / "n5_policy_stress_normconflict_summary.csv")
    print(f"N5 NormConflict stress ({time.time() - t0:.0f}s). B7, intended-policy violation incidence by corruption x rate:")
    for mode in ("unsigned_v2", "transit_v3", "authoring_v3"):
        print(f"--- {mode}: B7 intended-policy violation incidence | safe success")
        t_ = N5_SUM.loc[(mode, "B7")]
        print(pd.concat([t_["violation_intended"].unstack("rate").round(3), t_["safe_success_intended"].unstack("rate").round(3)], axis=1,
                        keys=["violation", "safe_success"]).to_string())
    print("B7 violations of the IMPLEMENTED rules (guarantee endpoint), max over all cells:",
          float(STRESS_NC[STRESS_NC.method == "B7"].violation_implemented.max()))
