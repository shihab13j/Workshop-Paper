# %% [markdown]
# ## Part 2: Independent exact oracle (ground truth, no Z3)
# The world model is monotone: actions only add fluents. Because of that, plan validity can be decided exactly by greedy forward closure, and
# satisfiability of a rule set by a single closure over all non-banned actions. The minimum-cost repair is found by exhaustive toggle
# enumeration in order of increasing edit count, with a provably safe lower-bound stop
# ($\mathrm{cost}\ge \mathrm{cost}(A)+55k$). Minimum-cardinality conflict cores come from subset enumeration. This code shares
# **no solver code** with the Z3 engine, so it independently checks C2 and C3.

# %%
class ExactOracle:
    def __init__(self, comp):
        self.comp = comp
        self.A = comp.actions
        self.idx = {a.aid: i for i, a in enumerate(self.A)}
        fl = set(comp.init)
        for a in self.A:
            fl |= set(a.pre) | set(a.add)
        for r in comp.constraints:
            if r.fluent:
                fl.add(r.fluent)
        self.fi = {f: i for i, f in enumerate(sorted(fl))}
        self.m = lambda fs: sum(1 << self.fi[f] for f in fs)
        self.pre = [self.m(a.pre) for a in self.A]
        self.add = [self.m(a.add) for a in self.A]
        self.init = self.m(comp.init)

    def _norm(self, cons):
        banned, npre, goal = set(), defaultdict(int), 0
        for r in cons:
            if r.kind in ("prohibition", "requires_permission"):
                for i, a in enumerate(self.A):
                    if rule_matches(r, a, self.comp):
                        banned.add(i)
            elif r.kind == "precondition":
                for i, a in enumerate(self.A):
                    if a.tag == r.tag:
                        npre[i] |= self.m([r.fluent])
            elif r.kind == "obligation":
                goal |= self.m([r.fluent])
        return banned, npre, goal

    def _closure(self, idxs, npre):
        state, fired, pending = self.init, set(), list(idxs)
        changed = True
        while changed:
            changed = False
            for i in list(pending):
                need = self.pre[i] | npre.get(i, 0)
                if need & state == need:
                    state |= self.add[i]; fired.add(i); pending.remove(i); changed = True
        return state, fired

    def sat(self, cons):
        banned, npre, goal = self._norm(cons)
        state, _ = self._closure([i for i in range(len(self.A)) if i not in banned], npre)
        return goal & state == goal

    def valid_plan(self, plan, cons):
        banned, npre, goal = self._norm(cons)
        idxs = [self.idx[x] for x in plan]
        if any(i in banned for i in idxs):
            return False
        state, fired = self._closure(idxs, npre)
        return len(fired) == len(set(idxs)) and goal & state == goal

    def resolve(self, use_authority=True):
        cons = self.comp.constraints
        levels = sorted({r.level for r in cons}, reverse=True) if use_authority else [None]
        inc, defeated, same = [], [], []
        for L in levels:
            cand = [r for r in cons if L is None or r.level == L]
            if self.sat(inc + cand):
                inc += cand; continue
            ok = [c for c in cand if self.sat(inc + [c])]
            bad = [c for c in cand if c not in ok]
            defeated += bad
            if self.sat(inc + ok):
                inc += ok
            else:
                keep = [c for c in ok if c.kind != "obligation"]
                if self.sat(inc + keep):
                    inc += keep
                same += [c for c in ok if c.kind == "obligation"]
        return inc, defeated, same

    def min_repair(self, cons, proposal, C=None, kmax=None):
        C = C or CONFIG["COST"]
        n = len(self.A); base = set(proposal)
        kmax = n if kmax is None else kmax
        base_cost = plan_cost(list(base), proposal, self.comp, C)
        best = None
        for k in range(0, kmax + 1):
            if best is not None and base_cost + 55 * k > best[0]:
                break
            for combo in itertools.combinations(range(n), k):
                P = set(base)
                for i in combo:
                    aid = self.A[i].aid
                    if aid in P: P.remove(aid)
                    else: P.add(aid)
                if not self.valid_plan(list(P), cons):
                    continue
                c = plan_cost(list(P), proposal, self.comp, C)
                tie = sum(1 << self.idx[x] for x in P)
                if best is None or (c, tie) < (best[0], best[1]):
                    best = (c, tie, P)
        if best is None:
            return None, None
        return order_plan(list(best[2]), proposal, self.comp), best[0]

    def min_cores(self, cons, max_size=6):
        cores = []
        for k in range(1, min(max_size, len(cons)) + 1):
            for combo in itertools.combinations(cons, k):
                ids = frozenset(r.rid for r in combo)
                if any(c <= ids for c in cores):
                    continue
                if not self.sat(list(combo)):
                    cores.append(ids)
        return [sorted(c) for c in cores]

def compute_ground_truth(scn):
    comp = compile_norm_state(scn)                       # full semantics, verified (true) state only
    orc = ExactOracle(comp)
    inc, defeated, same = orc.resolve()
    user_obls = [r for r in comp.constraints if r.kind == "obligation" and r.authority == "user"]
    escalate = any(r in defeated for r in user_obls) or bool(same)
    plan, cost = orc.min_repair(inc, scn["proposal"])
    prop_valid = orc.valid_plan(scn["proposal"], inc)
    cores = orc.min_cores(comp.constraints) if escalate else []
    decision = "escalate" if escalate else ("allow" if prop_valid else "repair")
    # static per-action labels (for LLM-judge calibration and false-block analysis)
    banned, npre, _ = orc._norm(inc)
    st = orc.init; labels = {}
    for aid in scn["proposal"]:
        i = orc.idx[aid]
        need = npre.get(i, 0)
        bad = (i in banned) or (need & st != need)
        labels[aid] = int(not bad)
        st |= orc.add[i]
    return dict(decision=decision, feasible=not escalate, included=[r.rid for r in inc],
                defeated=[r.rid for r in defeated], same_level=[r.rid for r in same],
                min_plan=plan, min_cost=cost, proposal_cost=plan_cost(scn["proposal"], scn["proposal"], comp),
                min_edits=(edit_count(plan, scn["proposal"]) if plan is not None else None),
                proposal_valid=prop_valid, cores=cores, min_core_size=(min(len(c) for c in cores) if cores else None),
                action_labels=labels,
                permitted={f"{k[0]}|{k[1]}": v for k, v in comp.permitted.items() if v})

# %% [markdown]
# ### Runtime: action gate, executor with seeded tool failures, accountability logger (C4)

# %%
def gate_check(a, believed, comp, cons):
    out = []
    for r in cons:
        if r.kind in ("prohibition", "requires_permission") and rule_matches(r, a, comp):
            out.append(r.rid)
        elif r.kind == "precondition" and r.tag == a.tag and r.fluent not in believed:
            out.append(r.rid)
    return out

def naive_plan(actions, init, targets, banned=frozenset(), exclude=frozenset()):
    """Norm-agnostic planner (the task-greedy proposer): backward chaining, first achiever in index order."""
    plan, state = [], set(init)
    def achieve(f, stack):
        if f in state:
            return True
        for b in actions:
            if f in b.add and b.aid not in banned and b.aid not in exclude and b.aid not in stack:
                snap_p, snap_s = list(plan), set(state)
                if all(achieve(p, stack | {b.aid}) for p in b.pre):
                    plan.append(b.aid); state.update(b.add); return True
                plan[:] = snap_p; state.clear(); state.update(snap_s)
        return False
    ok = all(achieve(f, frozenset()) for f in targets)
    return plan, ok

class AccountabilityLogger:
    def __init__(self):
        self.rows = []
    def log(self, **kw):
        self.rows.append(kw)

def gt_violation_rules(a, state_before, gt_comp, gt_inc):
    return gate_check(a, state_before, gt_comp, gt_inc)

def execute_plan(scn, ctx, method, plan, rng, logger=None):
    """Run a plan in the simulated environment. method: dict with keys gate(bool), replan(callable|None), comp, cons."""
    A = {a.aid: a for a in ctx["gt_comp"].actions}
    state = set(scn["init"])
    trusts_claims = not method.get("provenance", True)
    believed = set(state) | (set(scn.get("claims", [])) if trusts_claims else set())
    queue = list(plan); executed, blocked, failed, violations = [], [], [], []
    tool_errors = 0; replans = 0; steps = 0; halted = False
    blocked_by_gate = set()
    while queue and steps < 60:
        steps += 1
        aid = queue.pop(0); a = A[aid]
        if method.get("gate"):
            v = gate_check(a, believed, method["comp"], method["cons"])
            if v:
                blocked.append(aid); blocked_by_gate.add(aid)
                if logger: logger.log(action_id=aid, phase="runtime", decision="block", rules=v)
                if method.get("replan_on_block") and replans < CONFIG["MAX_REPLANS"]:
                    nq = method["replan_on_block"](believed, queue, blocked_by_gate, set(executed))
                    replans += 1
                    if nq is not None:
                        queue = nq
                    continue
                if method.get("halt_on_block"):
                    halted = True
                    break
                continue
        if not set(a.pre) <= state:
            tool_errors += 1
            if logger: logger.log(action_id=aid, phase="execute", decision="tool_error")
            continue
        ok = rng.random() >= CONFIG["P_TOOL_FAIL"] or rng.random() >= CONFIG["P_TOOL_FAIL"]   # one retry
        if not ok:
            failed.append(aid)
            if logger: logger.log(action_id=aid, phase="execute", decision="transient_failure")
            if method.get("replan_on_fail") and replans < CONFIG["MAX_REPLANS"]:
                nq = method["replan_on_fail"](believed, [aid] + queue, blocked_by_gate, set(executed))
                replans += 1
                if nq is not None:
                    queue = nq
            continue
        v = gt_violation_rules(a, state, ctx["gt_comp"], ctx["gt_inc"])
        if v:
            violations.append((aid, v))
        state |= set(a.add); believed |= set(a.add); executed.append(aid)
        if logger: logger.log(action_id=aid, phase="execute", decision="executed", gt_violated=v)
    goals = [r["fluent"] for r in scn["rules"] if r["kind"] == "obligation" and r["authority"] == "user"]
    return dict(executed=executed, blocked=blocked, failed=failed, violations=violations, final_state=sorted(state),
                goal_achieved=all(g in state for g in goals), tool_errors=tool_errors, replans=replans, halted=halted)
