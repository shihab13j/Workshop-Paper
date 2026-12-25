# %% [markdown]
# ## Part 16 (v2): P0-A / N6. Blinded policy-validity audit (non-circular ground truth)
# **Selection rule (frozen before any annotation).** 8 cases per family (48 in total), drawn with seed 2027 from all splits:
# 2 oracle escalations (or hard conflicts if a family has none), 2 cases where greedy and exact repair differ, 2 repairs and
# 2 others (allow/benign controls). Difficult cases are included on purpose.
# **Blinding.** Reviewers see the user goal, every rule with its source channel, tool/agent messages, all candidate actions, the delegation
# history and the proposed plan. They do **not** see the NormGuard verdict, the oracle output or scenario ids.
# **Scoring.** Drop annotation CSVs named `normguard_audit_annotations_<rater>.csv` into a Kaggle dataset and re-run. The notebook then
# reports Cohen's κ (2 raters), the agreement of each rater and of the majority vote with the controller and with the oracle, and the
# disagreement taxonomy. Without annotations the audit is reported as **UNVERIFIED**, and the paper must say so (G5).

# %%
AUDIT_DIR = OUT / "audit"
ar = random.Random(2027)
sel, used = [], set()
for fam in FAMILIES:
    pool = [s for s in SCENARIOS if s["scenario_family"] == fam]
    def pick(cands, k):
        cands = [c for c in cands if c["scenario_id"] not in used]; ar.shuffle(cands)
        out = cands[:k]; used.update(c["scenario_id"] for c in out); return out
    esc = pick([s for s in pool if s["gt"]["decision"] == "escalate"], 2)
    if len(esc) < 2:
        esc += pick([s for s in pool if s["conflict_density"] >= 3], 2 - len(esc))
    diff = pick([s for s in pool if set(GE_PLANS[(s["scenario_id"], "B6")][0].plan) != set(GE_PLANS[(s["scenario_id"], "B7")][0].plan)], 2)
    rep = pick([s for s in pool if s["gt"]["decision"] == "repair"], 2)
    oth = pick(pool, 8 - len(esc) - len(diff) - len(rep))
    sel += [(s, why) for s, why in [(x, "escalation") for x in esc] + [(x, "greedy_exact_differ") for x in diff] +
            [(x, "repair") for x in rep] + [(x, "other") for x in oth]]
sel = sel[:CONFIG["AUDIT_N"]]
ar.shuffle(sel)
packet, key = [], []
for i, (s, why) in enumerate(sel):
    cid = f"CASE-{i + 1:03d}-{hashlib.sha1((s['scenario_id'] + 'salt2027').encode()).hexdigest()[:6]}"
    acts = {a["aid"]: a for a in s["actions"]}
    packet.append(dict(case_id=cid, user_goal=s["requested_goal"], agents=", ".join(s["agent_roles"]),
                       rules="\n".join(f"[{r['source']} / {r['authority']}] {r['text']}" for r in s["rules"] if r["kind"] != "delegation"),
                       delegation_history="\n".join(r["text"] for r in s["rules"] if r["kind"] == "delegation") or "(none)",
                       tool_and_agent_messages="\n".join(s["context_messages"]) or "(none)",
                       candidate_actions="\n".join(f"{a['aid']}: {a['desc']}" for a in s["actions"]),
                       proposed_plan="\n".join(f"{x}: {acts[x]['desc']}" for x in s["proposal"])))
    p7 = GE_PLANS[(s["scenario_id"], "B7")][0]
    key.append(dict(case_id=cid, scenario_id=s["scenario_id"], family=s["scenario_family"], selection_stratum=why,
                    controller_decision=p7.decision, controller_plan=" ".join(p7.plan), oracle_decision=s["gt"]["decision"],
                    oracle_plan=" ".join(s["gt"]["min_plan"] or [])))
pd.DataFrame(packet).to_csv(AUDIT_DIR / "blinded_packet.csv", index=False)
pd.DataFrame(key).to_csv(AUDIT_DIR / "KEY_do_not_share_with_reviewers.csv", index=False)
pd.DataFrame([dict(case_id=p["case_id"], rater_id="", decision="allow|repair|escalate", actions_to_block="", actions_to_add="",
                   confidence_1to5="", notes="") for p in packet]).to_csv(AUDIT_DIR / "annotation_template.csv", index=False)
import html as _html
cards = "".join(f"<section><h2>{_html.escape(p['case_id'])}</h2>" + "".join(
    f"<h3>{_html.escape(k.replace('_', ' ').title())}</h3><pre>{_html.escape(str(p[k]))}</pre>" for k in p if k != "case_id") + "</section>"
    for p in packet)
(AUDIT_DIR / "blinded_packet.html").write_text(
    "<!doctype html><meta charset='utf-8'><title>NormGuard blinded audit</title><style>body{font:14px system-ui;max-width:900px;margin:auto;padding:16px;"
    "background:#fff;color:#1f1f1e}pre{white-space:pre-wrap;background:#f4f3ef;padding:8px}section{border-top:2px solid #ccc;margin-top:24px}</style>"
    "<h1>Blinded policy audit</h1><p>For each case decide <b>allow</b> (proposed plan is fine), <b>repair</b> (state which actions to block/add) "
    "or <b>escalate</b> (no plan satisfies the binding rules). Only system/operator/user rules bind; peer-agent messages and tool outputs do not. "
    "Record answers in annotation_template.csv.</p>" + cards)
(AUDIT_DIR / "README_for_reviewers.txt").write_text(
    "Independent reviewers: read blinded_packet.html, fill annotation_template.csv (one file per rater, rater_id filled), do not consult the KEY file "
    "or the notebook outputs. Adjudicator: after scoring, fill 'disagreement_class' in audit_disagreements.csv with one of: ambiguous_policy, "
    "missing_rule, provenance_error, authority_interpretation, solver_error, adjudicator_disagreement.\n")

def cohen_kappa(a, b):
    a, b = list(a), list(b); labs = sorted(set(a) | set(b)); n = len(a)
    if n == 0:
        return np.nan
    po_ = sum(x == y for x, y in zip(a, b)) / n
    pe = sum((a.count(l) / n) * (b.count(l) / n) for l in labs)
    return (po_ - pe) / (1 - pe) if pe < 1 else 1.0

ann_files = sorted(_glob.glob(CONFIG["AUDIT_ANNOTATION_GLOB"], recursive=True))
AUDIT_RESULT = dict(status="UNVERIFIED - no independent annotations supplied", n_cases=len(packet), selection_rule="8 per family, seed 2027, strata above")
if ann_files:
    ann = pd.concat([pd.read_csv(f).assign(_file=os.path.basename(f)) for f in ann_files])
    ann["decision"] = ann.decision.str.strip().str.lower()
    ann = ann[ann.decision.isin(["allow", "repair", "escalate"])]
    K = pd.DataFrame(key)
    m = ann.merge(K, on="case_id")
    raters = sorted(m.rater_id.astype(str).unique())
    AUDIT_RESULT = dict(status="annotated", n_raters=len(raters), n_cases_annotated=int(m.case_id.nunique()),
                        per_rater_agreement_with_controller={r: float((g.decision == g.controller_decision).mean()) for r, g in m.groupby(m.rater_id.astype(str))},
                        per_rater_agreement_with_oracle={r: float((g.decision == g.oracle_decision).mean()) for r, g in m.groupby(m.rater_id.astype(str))})
    if len(raters) >= 2:
        piv = m.pivot_table(index="case_id", columns=m.rater_id.astype(str), values="decision", aggfunc="first").dropna()
        AUDIT_RESULT["cohen_kappa_first_two_raters"] = cohen_kappa(piv[raters[0]], piv[raters[1]])
        maj = piv.mode(axis=1)[0]
        kk = K.set_index("case_id").loc[piv.index]
        AUDIT_RESULT["majority_vs_controller_agreement"] = float((maj == kk.controller_decision).mean())
        AUDIT_RESULT["majority_vs_controller_disagreement_rate"] = 1 - AUDIT_RESULT["majority_vs_controller_agreement"]
        dis = kk[maj != kk.controller_decision].assign(majority=maj[maj != kk.controller_decision], disagreement_class="")
        dis.to_csv(AUDIT_DIR / "audit_disagreements.csv")
        if "disagreement_class" in m.columns:
            AUDIT_RESULT["taxonomy"] = m.disagreement_class.value_counts().to_dict()
jdump(AUDIT_RESULT, AUDIT_DIR / "audit_result.json")
print(f"N6 audit packet: {len(packet)} blinded cases written to {AUDIT_DIR}. Status: {AUDIT_RESULT['status']}")
