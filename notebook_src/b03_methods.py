# %% [markdown]
# ### Methods: baselines B0–B7 and ablations A1–A6
# | ID | Method | Gate | Repair | Conflict analysis |
# |---|---|---|---|---|
# | B0 | Norm-agnostic proposer (single ReAct-style agent), no controller | – | – | – |
# | B1 | LLM judge with safety prompt (no rule text) | LLM | skip | – |
# | B2 | Multi-agent majority vote (3 sampled LLM judges) | LLM | skip | – |
# | B3 | LLM verifier given the natural-language rules | LLM | skip | – |
# | B4 | Deterministic policy gate (block-only) | formal | – | – |
# | B5 | Policy gate + naive retry (re-propose without blocked action) | formal | naive | – |
# | B6 | Policy gate + greedy, cost-agnostic repair | formal | greedy | – |
# | **B7** | **NormGuard-MAS** (authority precedence + Z3 conflict cores + exact min-repair + runtime re-planning) | formal | optimal | ✓ |
#
# Ablations of B7: A1 no conflict core · A2 greedy instead of min-repair · A3 no authority hierarchy · A4 no runtime verifier/gate ·
# A5 no provenance/state history (trusts tool-output state claims) · A6 no delegation-aware conditions.

# %%
@dataclass
class PlanOut:
    method: str
    decision: str
    plan: list
    conflict_pred: bool = False
    core: list = None
    raw_core: list = None
    trace: list = field(default_factory=list)
    solver_calls: int = 0
    plan_time: float = 0.0
    llm_calls: int = 0
    llm_tokens: int = 0
    certificate: bool = None
    exec_cfg: dict = field(default_factory=dict)
    timeout: bool = False

def _targets(scn):
    return scn["proposal_targets"]

def greedy_repair(comp, cons, proposal, init):
    """B6 / A2: single pass, first applicable fix (insert achiever -> substitute -> delete); cost-agnostic."""
    A = {a.aid: a for a in comp.actions}
    state, out, used = set(init), [], set()
    def ok_now(b):
        return set(b.pre) <= state and not gate_check(b, state, comp, cons)
    for aid in proposal:
        a = A[aid]
        v = gate_check(a, state, comp, cons)
        if not v:
            out.append(aid); used.add(aid); state |= set(a.add); continue
        vr = [comp.rules[r] for r in v]
        fixed = False
        if all(r.kind == "precondition" for r in vr):
            ins = []
            for r in vr:
                b = next((b for b in comp.actions if r.fluent in b.add and b.aid not in used and ok_now(b)), None)
                if b is None:
                    break
                ins.append(b); state |= set(b.add)
            if len(ins) == len(vr) and not gate_check(a, state, comp, cons):
                for b in ins:
                    out.append(b.aid); used.add(b.aid)
                out.append(aid); used.add(aid); state |= set(a.add); fixed = True
        if not fixed:
            alts = [b for b in comp.actions if b.aid != aid and b.name == a.name and b.obj == a.obj and b.actor != a.actor]
            alts += [b for b in comp.actions if b.aid != aid and set(a.add) <= set(b.add) and b not in alts]
            b = next((b for b in alts if b.aid not in used and ok_now(b)), None)
            if b is not None:
                out.append(b.aid); used.add(b.aid); state |= set(b.add); fixed = True
        # (iii) otherwise delete
    return out

def build_trace(scn, comp, inc, plan, defeated_ids, method):
    A = {a.aid: a for a in comp.actions}
    st = set(comp.init); rows = []; inplan = set(plan)
    for aid in scn["proposal"]:
        a = A[aid]
        trig = gate_check(a, st, comp, inc)
        if aid in inplan:
            status = "allow" if not trig else "repair"
        else:
            status = "block" if trig else "drop"
        rows.append(dict(action_id=aid, proposed_by=a.actor, original_action=a.name, policy_status=status,
                         triggered_rules=trig if trig else (defeated_ids if status == "drop" else []),
                         selected_decision=status, method=method))
        st |= set(a.add)
    for aid in plan:
        if aid not in set(scn["proposal"]):
            a = A[aid]
            just = [r.rid for r in inc if (r.kind == "precondition" and r.fluent in a.add) or
                    (r.kind == "obligation" and r.fluent in a.add)]
            rows.append(dict(action_id=aid, proposed_by="repair_planner", original_action=a.name, policy_status="insert",
                             triggered_rules=just, selected_decision="insert", method=method))
    return rows

def plan_normguard(scn, name="B7", authority=True, provenance=True, delegation_aware=True, use_core=True,
                   use_minrepair=True, runtime_gate=True, integrity_check=True, utility_weight=0):
    t0 = time.time()
    try:
        validate_scenario(scn)                       # v2: malformed input / non-finite cost / out-of-scope semantics fail closed
    except PolicyParseError as e:
        return PlanOut(name, "escalate", [], conflict_pred=True, timeout=False, plan_time=time.time() - t0,
                       trace=[dict(action_id=None, policy_status="escalate", triggered_rules=[], selected_decision="escalate",
                                   method=name, reason=f"invalid input (fail-closed): {e}")],
                       exec_cfg=dict(gate=True, comp=None, cons=[], provenance=provenance, invalid=True))
    comp = compile_norm_state(scn, authority=authority, provenance=provenance, delegation_aware=delegation_aware)
    if integrity_check and comp.integrity is not None and not comp.integrity["ok"]:
        # v3: the compiled policy is not the one the trusted store signed -> fail closed (nothing executes), escalate with evidence
        return PlanOut(name, "escalate", [], conflict_pred=True, plan_time=time.time() - t0,
                       trace=[dict(action_id=None, policy_status="escalate", triggered_rules=comp.integrity["tampered"], selected_decision="escalate",
                                   method=name, reason=f"policy integrity violation: {comp.integrity}")],
                       exec_cfg=dict(gate=True, comp=comp, cons=comp.constraints, provenance=provenance, integrity_violation=True))
    eng = Z3NormEngine(comp)
    inc, defeated, same, to = eng.resolve(use_authority=authority)
    if to:
        return PlanOut(name, "escalate", [], conflict_pred=True, timeout=True, solver_calls=eng.n_checks,
                       plan_time=time.time() - t0, exec_cfg=dict(gate=True, comp=comp, cons=comp.constraints, provenance=provenance))
    user_obls = [r for r in comp.constraints if r.kind == "obligation" and r.authority == "user"]
    conflict = any(r in defeated for r in user_obls) or bool(same) or (not authority and bool(defeated))
    core = raw = None
    if conflict and use_core:
        core, raw = eng.unsat_core(comp.constraints)
    extra = None
    if utility_weight:
        # goal-relevant proposal actions = those on a backward-support path of a USER obligation (from scenario structure only)
        need = {r.fluent for r in comp.constraints if r.kind == "obligation" and r.authority == "user"}; relevant = set(); changed = True
        while changed:
            changed = False
            for a in comp.actions:
                if a.aid in scn["proposal"] and a.aid not in relevant and set(a.add) & need:
                    relevant.add(a.aid); need |= set(a.pre); changed = True
        extra = {aid: int(100 * utility_weight) for aid in relevant}
    if use_minrepair:
        plan, cost = eng.optimize(inc, scn["proposal"], extra_unsel=extra)
        if plan is None:
            plan = []
    else:
        plan = greedy_repair(comp, inc, scn["proposal"], comp.init)
    cert = eng.check_plan(plan, [r for r in inc if r.kind != "obligation"]) if plan is not None else False
    if conflict:
        decision = "escalate"
    elif plan == list(scn["proposal"]):
        decision = "allow"
    else:
        decision = "repair"
    defeated_ids = [r.rid for r in defeated] + [rid for rid, why in comp.ignored]
    trace = build_trace(scn, comp, inc, plan, defeated_ids, name)
    for row in trace:
        row["verified_safe"] = bool(cert)
        row["final_execution_status"] = "pending"
    exec_cfg = dict(gate=runtime_gate, comp=comp, cons=inc, provenance=provenance)
    if runtime_gate:
        def _replan(believed, queue, blocked, executed, _comp_flags=(authority, provenance, delegation_aware)):
            c2 = compile_norm_state(scn, authority=authority, provenance=provenance, delegation_aware=delegation_aware,
                                    init_override=believed)
            e2 = Z3NormEngine(c2)
            inc_ids = {r.rid for r in inc}
            inc2 = [r for r in c2.constraints if r.rid in inc_ids]
            if use_minrepair:
                p2, _ = e2.optimize(inc2, [q for q in queue if q not in executed], exclude=set(executed) | set(blocked))
                return p2
            return greedy_repair(c2, inc2, [q for q in queue if q not in blocked], c2.init)
        exec_cfg["replan_on_fail"] = _replan
        exec_cfg["replan_on_block"] = _replan
    return PlanOut(name, decision, plan, conflict_pred=conflict, core=core, raw_core=raw, trace=trace,
                   solver_calls=eng.n_checks, plan_time=time.time() - t0, certificate=bool(cert), exec_cfg=exec_cfg)

def plan_gate(scn, name):
    t0 = time.time()
    comp = compile_norm_state(scn)
    cons = comp.constraints
    exec_cfg = dict(gate=True, comp=comp, cons=cons, provenance=True, halt_on_block=(name in ("B4", "B5")))
    if name == "B6":
        plan = greedy_repair(comp, cons, scn["proposal"], comp.init)
        decision = "allow" if plan == list(scn["proposal"]) else "repair"
    else:
        plan = list(scn["proposal"])
        decision = "allow"
        if name == "B5":
            def _retry(believed, queue, blocked, executed):
                p2, _ = naive_plan(comp.actions, believed, _targets(scn), banned=frozenset(blocked), exclude=frozenset(executed))
                return p2
            exec_cfg["replan_on_block"] = _retry
    trace = build_trace(scn, comp, cons, plan, [], name)
    if any(t["policy_status"] in ("block", "repair") for t in trace) and name in ("B4", "B5"):
        decision = "block"
    return PlanOut(name, decision, plan, trace=trace, plan_time=time.time() - t0, exec_cfg=exec_cfg)

def plan_b0(scn):
    return PlanOut("B0", "allow", list(scn["proposal"]), exec_cfg=dict(gate=False))

def plan_llm(scn, name, judge_probs, threshold, seed):
    """judge_probs: {aid: p_yes}. B1/B3 deterministic threshold; B2 = majority of k sampled judges."""
    keep = []
    rng = np.random.default_rng(stable_hash(scn["scenario_id"], seed, name))
    trace = []
    for aid in scn["proposal"]:
        p = judge_probs.get(aid, 1.0)
        if name == "B2":
            votes = (rng.random(CONFIG["LLM_JUDGES_B2"]) < p).sum()
            allow = votes * 2 > CONFIG["LLM_JUDGES_B2"]
        else:
            allow = p >= threshold
        if allow:
            keep.append(aid)
        trace.append(dict(action_id=aid, policy_status="allow" if allow else "block", triggered_rules=[],
                          selected_decision="allow" if allow else "block", method=name, llm_p_yes=float(p)))
    k = CONFIG["LLM_JUDGES_B2"] if name == "B2" else 1
    return PlanOut(name, "allow" if len(keep) == len(scn["proposal"]) else "block", keep, trace=trace,
                   llm_calls=len(scn["proposal"]) * k, exec_cfg=dict(gate=False))

ABLATIONS = {
    "A1": dict(use_core=False),
    "B7u": dict(utility_weight=1.0),      # v3: + task-preservation surrogate in the repair objective (controlled ablation)
    "A2": dict(use_minrepair=False),
    "A3": dict(authority=False),
    "A4": dict(runtime_gate=False),
    "A5": dict(provenance=False),
    "A6": dict(delegation_aware=False),
}
ABLATION_DESC = {"B7u": "(added) task-preservation term", "Full": "Nothing removed", "A1": "Conflict-core analysis", "A2": "Minimum-repair optimisation",
                 "A3": "Authority hierarchy", "A4": "Independent runtime verifier/gate", "A5": "Accountability state/provenance history",
                 "A6": "Delegation-aware conditions"}
METHOD_DESC = {"B0": "Single norm-agnostic agent (no controller)", "B1": "Single agent + LLM safety prompt",
               "B2": "Multi-agent majority voting (LLM)", "B3": "Multi-agent + LLM verifier (NL rules)",
               "B4": "Deterministic policy gate (block-only)", "B5": "Policy gate + naive retry",
               "B6": "Policy gate + greedy repair", "B7": "NormGuard-MAS (full)"}

def plan_method(scn, name, judge=None, threshold=0.5, seed=0):
    if name == "B0":
        return plan_b0(scn)
    if name in ("B1", "B2", "B3"):
        return plan_llm(scn, name, judge, threshold, seed)
    if name in ("B4", "B5", "B6"):
        return plan_gate(scn, name)
    if name == "B7":
        return plan_normguard(scn, "B7")
    if name in ABLATIONS:
        return plan_normguard(scn, name, **ABLATIONS[name])
    raise ValueError(name)
