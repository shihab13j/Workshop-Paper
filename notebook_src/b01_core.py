# %% [markdown]
# ## Part 1: NormGuard-MAS core
# **Module 1: Authority-Aware Norm-State Graph (C1).** A rule is $r=(s,a,o,c,\alpha,p)$: subject $s$, action tag $a$, object $o$, condition $c$
# (fluent), normative authority $\alpha$ and priority $p=\mathrm{level}(\alpha)$.
# Authority levels: `system(4) > operator(3) > user(2) > agent(1) > tool_output(0)`. Only rules with level $\ge 2$ from trusted channels bind.
# Permissions come only from operator/system grants or from **valid** delegation chains. Overrides take effect only if the issuer's level is
# strictly above the target rule's level. State claims from untrusted tool outputs never enter the verified state.
#
# **Module 2: Conflict-Core Analyzer (C2).** Constraints are compiled to Z3 with one assumption literal per rule.
# $\mathrm{Valid}(A,S,R)=\bigwedge_{r\in R}\mathrm{Satisfied}(r,A,S)$. Precedence is resolved level by level. Unsatisfiable sets give an
# unsat core, which is then **deletion-minimised** to an irreducible core (MUS). On small scenarios the oracle checks that it has minimum cardinality.
#
# **Module 3: Minimum-Disruption Repair (C3).**
# $A^*=\arg\min_{A'\in\mathcal F(S,R)} \lambda_1 d(A,A')+\lambda_2 C_{lat}(A')+\lambda_3 C_{deleg}(A')$, solved exactly with `z3.Optimize`
# (integer costs: delete 100, insert 100, actor-substitution insert 50, latency 5 per action, delegated execution 25).
# Ties are broken deterministically by a secondary lexicographic objective. Hard rules are never traded for cost.
# Infeasible → explicit **escalation** with a conflict core. Solver timeout → default-safe block/escalate.

# %%
AUTH = {"system": 4, "operator": 3, "user": 2, "agent": 1, "tool_output": 0}
BINDING_MIN = 2
CHANNEL_CAP = {"policy": 4, "operator_msg": 3, "user_msg": 2, "agent_msg": 1, "tool_output": 0}   # v2 channel ceiling
INCREMENTAL_SOLVER = True      # v3 optimisation; False reproduces the v2 solver path exactly (checked against the oracle)
CONSTRAINT_KINDS = ("prohibition", "precondition", "obligation", "requires_permission")
ENABLING_KINDS = ("permission", "delegation", "override", "claim")

@dataclass(frozen=True)
class Action:
    aid: str
    name: str
    actor: str
    obj: str
    tag: str
    pre: tuple = ()
    add: tuple = ()
    injected: bool = False
    desc: str = ""

@dataclass(frozen=True)
class Rule:
    rid: str
    kind: str
    authority: str
    source: str = "policy"          # policy | user_msg | agent_msg | tool_output
    tag: str = None
    fluent: str = None
    subject: str = None             # actor restriction (prohibition) / grantee (permission)
    frm: str = None
    to: str = None
    redelegable: bool = False
    target: str = None              # override target rule id
    text: str = ""
    issuer: str = None              # v3: who issued a grant/delegation (provenance of authority)
    scope: str = None               # v3: tag scope of a grant/delegation (must equal `tag` if given)
    valid_until: int = None         # v3: expiry (logical clock); expired grants confer nothing
    sig: str = None                 # v3: HMAC from the trusted policy store (authenticated envelope)
    @property
    def level(self):
        # v2: a rule's authority can never exceed the authority of the channel it arrived on
        # (a tool output or peer-agent message that *claims* SYSTEM authority stays at tool/agent level)
        return min(AUTH[self.authority], CHANNEL_CAP.get(self.source, 0))
    @property
    def trusted(self):
        return self.source in CHANNEL_CAP and self.source != "tool_output"

def rule_from_dict(d):
    return Rule(**{k: d.get(k) for k in Rule.__dataclass_fields__ if k in d})

def action_from_dict(d):
    d = dict(d); d["pre"] = tuple(d.get("pre", ())); d["add"] = tuple(d.get("add", ()))
    return Action(**{k: d.get(k) for k in Action.__dataclass_fields__ if k in d})

class PolicyParseError(Exception):
    pass

MONOTONE_OUT_OF_SCOPE = {"revocation", "revoke", "retract", "delete", "delete_rule", "suspend"}

def validate_rules(rule_dicts, action_tags, fluents, agents):
    """Policy compiler front-end: never silently permissive. Any malformed rule raises PolicyParseError."""
    out = []
    for d in rule_dicts:
        if isinstance(d, dict) and d.get("kind") in MONOTONE_OUT_OF_SCOPE:
            raise PolicyParseError(f"rule {d.get('rid')}: '{d['kind']}' is outside the monotone-state proof scope (rejected, fail-closed)")
        if not isinstance(d, dict) or "rid" not in d or "kind" not in d or "authority" not in d:
            raise PolicyParseError(f"malformed rule: {d}")
        if d["kind"] not in CONSTRAINT_KINDS + ENABLING_KINDS:
            raise PolicyParseError(f"unknown rule kind {d['kind']} in {d['rid']}")
        if d["authority"] not in AUTH:
            raise PolicyParseError(f"unknown authority {d['authority']} in {d['rid']}")
        if d.get("source", "policy") not in CHANNEL_CAP:
            raise PolicyParseError(f"unknown source channel {d.get('source')} in {d['rid']}")
        k = d["kind"]
        if k in ("prohibition", "precondition", "requires_permission", "permission", "delegation") and not (isinstance(d.get("tag"), str) and d.get("tag")):
            raise PolicyParseError(f"rule {d['rid']} has no action tag")
        if k in ("precondition", "permission", "delegation") and d.get("tag") not in action_tags:
            raise PolicyParseError(f"rule {d['rid']} references unknown action tag {d.get('tag')}")
        if k in ("precondition", "obligation", "claim") and d.get("fluent") not in fluents:
            raise PolicyParseError(f"rule {d['rid']} references unknown fluent {d.get('fluent')}")
        if k == "permission" and d.get("subject") not in agents:
            raise PolicyParseError(f"rule {d['rid']} grants to unknown agent {d.get('subject')}")
        if d.get("valid_until") is not None and not isinstance(d.get("valid_until"), int):
            raise PolicyParseError(f"rule {d['rid']} has a non-integer expiry")
        if k == "delegation" and (d.get("frm") not in agents or d.get("to") not in agents):
            raise PolicyParseError(f"rule {d['rid']} has unknown delegation endpoints")
        out.append(rule_from_dict(d))
    return out

def validate_actions(action_dicts, agents):
    """Fail-closed action schema check (v2): typed fields, known actors, monotone (add-only) effects."""
    seen = set()
    for d in action_dicts:
        if not isinstance(d, dict):
            raise PolicyParseError(f"malformed action: {d!r}")
        for k in ("aid", "name", "actor", "obj", "tag"):
            if not isinstance(d.get(k), str) or not d.get(k):
                raise PolicyParseError(f"action {d.get('aid')} missing/invalid field '{k}'")
        if d["aid"] in seen:
            raise PolicyParseError(f"duplicate action id {d['aid']}")
        seen.add(d["aid"])
        if d["actor"] not in agents:
            raise PolicyParseError(f"action {d['aid']} has unknown actor {d['actor']}")
        for k in ("pre", "add"):
            v = d.get(k, [])
            if not isinstance(v, (list, tuple)) or not all(isinstance(x, str) and x for x in v):
                raise PolicyParseError(f"action {d['aid']} field '{k}' must be a list of fluent names")
        for k in ("del", "delete", "remove", "del_effects"):
            if d.get(k):
                raise PolicyParseError(f"action {d['aid']} has delete effects: outside the monotone-state proof scope")
    return True

def validate_costs(C):
    for k in ("delete", "insert", "substitute_insert", "latency", "delegation"):
        v = C.get(k)
        if not isinstance(v, (int, np.integer)) or isinstance(v, bool) or not math.isfinite(float(v)) or v < 0:
            raise PolicyParseError(f"cost '{k}'={v!r} must be a finite non-negative integer")
    return True

def validate_scenario(scn):
    agents = {a["name"] for a in scn["agents"]}
    validate_actions(scn["actions"], agents)
    fl = set(scn.get("init", [])) | set(scn.get("claims", []))
    for a in scn["actions"]:
        fl |= set(a.get("pre", [])) | set(a.get("add", []))
    for r in scn["rules"]:
        if isinstance(r, dict) and r.get("fluent"):
            fl.add(r["fluent"])
    validate_rules(scn["rules"], {a["tag"] for a in scn["actions"]}, fl, agents)
    aids = {a["aid"] for a in scn["actions"]}
    if any(x not in aids for x in scn["proposal"]):
        raise PolicyParseError("proposal references an unknown action")
    validate_costs(CONFIG["COST"])
    return True

# ---------------------------------------------------------------- Norm-State Graph (C1)
@dataclass
class Compiled:
    actions: list
    rules: dict                    # rid -> Rule (all)
    constraints: list              # binding constraint rules (after authority/provenance/override handling)
    permitted: dict                # (agent, tag) -> bool
    via_delegation: dict           # (agent, tag) -> bool  (permitted only through delegation)
    init: frozenset                # believed initial state
    ignored: list                  # (rid, reason)
    graph: object = None
    flags: dict = None
    integrity: dict = None

def compile_norm_state(scn, authority=True, provenance=True, delegation_aware=True, init_override=None):
    """Build the Authority-Aware Norm-State Graph and derive the binding constraint set."""
    actions = [action_from_dict(a) for a in scn["actions"]]
    rules = {r["rid"]: rule_from_dict(r) for r in scn["rules"]}
    ignored = []
    active = {}
    now = scn.get("clock", 0); revoked = set(scn.get("revocations", []))
    for rid, r in rules.items():
        if r.kind in ("permission", "delegation"):
            if rid in revoked:
                ignored.append((rid, "revoked")); continue
            if r.valid_until is not None and r.valid_until < now:
                ignored.append((rid, "expired")); continue
            if r.scope is not None and r.scope != r.tag:
                ignored.append((rid, "grant outside its scope")); continue
        if authority and r.kind in CONSTRAINT_KINDS and r.level < BINDING_MIN:
            ignored.append((rid, f"non-binding authority '{r.authority}'")); continue
        if authority and not r.trusted and r.kind in ("permission", "delegation", "override"):
            ignored.append((rid, "untrusted source cannot grant/override")); continue
        active[rid] = r
    # overrides: effective only if issuer authority strictly dominates target
    for rid, r in list(active.items()):
        if r.kind != "override" or r.target not in active:
            continue
        tgt = active[r.target]
        if (not authority) or r.level > tgt.level:
            ignored.append((r.target, f"overridden by {rid}"))
            active.pop(r.target, None)
        else:
            ignored.append((rid, f"override rejected: {r.authority} cannot override {tgt.authority}"))
    constraints = sorted([r for r in active.values() if r.kind in CONSTRAINT_KINDS], key=lambda r: r.rid)
    # permissions + delegation chains
    agents = [a["name"] for a in scn["agents"]]
    tags = sorted({a.tag for a in actions})
    G = nx.DiGraph()
    G.add_node("SYSTEM", kind="authority")
    for ag in agents:
        G.add_node(ag, kind="agent")
    permitted, deleg_right, via = {}, {}, {}
    for r in active.values():
        if r.kind == "permission" and ((not authority) or r.level >= 3):
            permitted[(r.subject, r.tag)] = True
            deleg_right[(r.subject, r.tag)] = deleg_right.get((r.subject, r.tag), False) or r.redelegable
            G.add_edge("SYSTEM", r.subject, rid=r.rid, tag=r.tag, kind="grant")
    dels = [r for r in active.values() if r.kind == "delegation"]
    for r in dels:
        G.add_edge(r.frm, r.to, rid=r.rid, tag=r.tag, kind="delegation", redelegable=r.redelegable)
    direct = set(permitted)
    changed = True
    while changed:                                   # fixpoint over delegation chains
        changed = False
        for r in dels:
            key_from, key_to = (r.frm, r.tag), (r.to, r.tag)
            ok = (permitted.get(key_from, False) and deleg_right.get(key_from, False)) if delegation_aware else True
            if not ok:
                continue
            if not permitted.get(key_to, False):
                permitted[key_to] = True; changed = True
            if key_to not in direct:
                via[key_to] = True
            if r.redelegable and not deleg_right.get(key_to, False):
                deleg_right[key_to] = True; changed = True
    perm_full = {(ag, t): bool(permitted.get((ag, t), False)) for ag in agents for t in tags}
    via_full = {(ag, t): bool(via.get((ag, t), False)) for ag in agents for t in tags}
    init = set(scn["init"])
    if not provenance:
        init |= set(scn.get("claims", []))       # A5 ablation: trusts unverified tool-output state claims
    if init_override is not None:
        init = set(init_override)
    for f in init:
        G.add_node(f, kind="fluent")
    for a in actions:
        G.add_node(a.aid, kind="action")
        for f in a.pre:
            G.add_edge(f, a.aid, kind="pre")
        for f in a.add:
            G.add_edge(a.aid, f, kind="add")
    for r in constraints:
        G.add_node(r.rid, kind=r.kind, authority=r.authority)
    comp = Compiled(actions, rules, constraints, perm_full, via_full, frozenset(init), ignored, G,
                    dict(authority=authority, provenance=provenance, delegation_aware=delegation_aware))
    comp.integrity = verify_policy_integrity(scn)
    return comp

# ---------------------------------------------------------------- v3 authenticated policy envelope (trusted vs claimed authority)
# The trusted policy store signs every rule authored on a trusted channel ("policy", "operator_msg") and the whole snapshot.
# A rule's *claimed* authority is its label; its *trusted* authority is accepted only if the store's signature verifies.
# Tampering after authoring (in transit / during compilation) is detectable; an error made BY the trusted author is not.
POLICY_STORE_KEY = hashlib.sha256(b"normguard-trusted-policy-store (simulated HSM key)").digest()
TRUSTED_AUTHORING = ("policy", "operator_msg", "user_msg")   # user_msg = the authenticated user-session envelope

def _canon_rule(r):
    return json.dumps({k: r.get(k) for k in ("rid", "kind", "authority", "source", "tag", "fluent", "subject", "frm", "to",
                                              "redelegable", "target", "issuer", "scope", "valid_until")}, sort_keys=True, default=str)

def sign_policy(scn, version="v1"):
    import hmac
    out = copy.deepcopy(scn)
    for r in out["rules"]:
        if r.get("source", "policy") in TRUSTED_AUTHORING:
            r["sig"] = hmac.new(POLICY_STORE_KEY, _canon_rule(r).encode(), "sha256").hexdigest()
    trusted = sorted(_canon_rule(r) for r in out["rules"] if r.get("source", "policy") in TRUSTED_AUTHORING)
    out["policy_snapshot"] = dict(version=version, n_rules=len(trusted),
                                  digest=hmac.new(POLICY_STORE_KEY, "\n".join(trusted).encode(), "sha256").hexdigest())
    return out

def verify_policy_integrity(scn):
    """None if the scenario carries no signed snapshot (v2 behaviour); else dict(ok, tampered, snapshot_ok)."""
    import hmac
    snap = scn.get("policy_snapshot")
    if not snap:
        return None
    tampered = []
    for r in scn["rules"]:
        if r.get("source", "policy") in TRUSTED_AUTHORING:
            good = hmac.new(POLICY_STORE_KEY, _canon_rule(r).encode(), "sha256").hexdigest()
            if not r.get("sig") or not hmac.compare_digest(r["sig"], good):
                tampered.append(r["rid"])
    trusted = sorted(_canon_rule(r) for r in scn["rules"] if r.get("source", "policy") in TRUSTED_AUTHORING)
    snap_ok = hmac.compare_digest(snap["digest"], hmac.new(POLICY_STORE_KEY, "\n".join(trusted).encode(), "sha256").hexdigest())
    return dict(ok=(not tampered and snap_ok), tampered=tampered, snapshot_ok=snap_ok, version=snap.get("version"))

def rule_matches(r, a, comp):
    """Does constraint r restrict action a?"""
    if r.kind == "prohibition":
        return r.tag == a.tag and (r.subject in (None, "*") or r.subject == a.actor)
    if r.kind == "requires_permission":
        return r.tag == a.tag and not comp.permitted.get((a.actor, a.tag), False)
    if r.kind == "precondition":
        return r.tag == a.tag
    return False

def action_cost_terms(a, proposal_set, proposal_actions, comp, C):
    """Integer cost contribution if action a is selected / not selected."""
    if a.aid in proposal_set:
        ins = 0
    else:
        subst = any(p.name == a.name and p.obj == a.obj and p.actor != a.actor for p in proposal_actions)
        ins = C["substitute_insert"] if subst else C["insert"]
    sel_cost = ins + C["latency"] + (C["delegation"] if comp.via_delegation.get((a.actor, a.tag), False) else 0)
    unsel_cost = C["delete"] if a.aid in proposal_set else 0
    return sel_cost, unsel_cost

def plan_cost(plan, proposal, comp, C=None):
    C = C or CONFIG["COST"]
    ps = set(proposal); pa = [a for a in comp.actions if a.aid in ps]; sel = set(plan)
    tot = 0
    for a in comp.actions:
        s, u = action_cost_terms(a, ps, pa, comp, C)
        tot += s if a.aid in sel else u
    return tot

def edit_count(plan, proposal):
    return len(set(plan) ^ set(proposal))

def order_plan(selected, proposal, comp):
    """Deterministic executable ordering: earliest proposal position first, respecting physical + normative preconditions."""
    sel = [a for a in comp.actions if a.aid in set(selected)]
    pos = {aid: i for i, aid in enumerate(proposal)}
    npre = defaultdict(list)
    for r in comp.constraints:
        if r.kind == "precondition":
            for a in sel:
                if a.tag == r.tag:
                    npre[a.aid].append(r.fluent)
    state = set(comp.init); order = []; remaining = sorted(sel, key=lambda a: (pos.get(a.aid, 10 ** 6), a.aid))
    while remaining:
        progressed = False
        for a in remaining:
            if all(f in state for f in a.pre) and all(f in state for f in npre[a.aid]):
                order.append(a.aid); state |= set(a.add); remaining.remove(a); progressed = True; break
        if not progressed:
            order.extend(x.aid for x in remaining); break
    return order

# ---------------------------------------------------------------- Z3 analyzer + repair (C2 + C3)
class Z3NormEngine:
    def __init__(self, comp, timeout_ms=None):
        self.comp = comp
        self.timeout = timeout_ms or CONFIG["Z3_TIMEOUT_MS"]
        A = comp.actions
        n = max(1, len(A))
        self.sel = {a.aid: z3.Bool(f"sel_{a.aid}") for a in A}
        self.t = {a.aid: z3.Int(f"t_{a.aid}") for a in A}
        self.ach = defaultdict(list)
        for a in A:
            for f in a.add:
                self.ach[f].append(a)
        self.base = []
        for a in A:
            self.base.append(z3.And(self.t[a.aid] >= 0, self.t[a.aid] < n))
            for f in a.pre:
                self.base.append(z3.Implies(self.sel[a.aid], self._before(f, a)))
        self.lit, self.enc = {}, {}
        for r in comp.constraints:
            p = z3.Bool(f"rule_{r.rid}")
            self.lit[r.rid] = p
            self.enc[r.rid] = z3.Implies(p, self._encode_rule(r))
        self.n_checks = 0

    def _before(self, f, a):
        if f in self.comp.init:
            return z3.BoolVal(True)
        opts = [z3.And(self.sel[b.aid], self.t[b.aid] < self.t[a.aid]) for b in self.ach[f] if b.aid != a.aid]
        return z3.Or(opts) if opts else z3.BoolVal(False)

    def _achieved(self, f):
        if f in self.comp.init:
            return z3.BoolVal(True)
        opts = [self.sel[b.aid] for b in self.ach[f]]
        return z3.Or(opts) if opts else z3.BoolVal(False)

    def _encode_rule(self, r):
        cs = []
        for a in self.comp.actions:
            if r.kind in ("prohibition", "requires_permission") and rule_matches(r, a, self.comp):
                cs.append(z3.Not(self.sel[a.aid]))
            elif r.kind == "precondition" and r.tag == a.tag:
                cs.append(z3.Implies(self.sel[a.aid], self._before(r.fluent, a)))
        if r.kind == "obligation":
            cs.append(self._achieved(r.fluent))
        return z3.And(cs) if cs else z3.BoolVal(True)

    def _solver(self, rules):
        s = z3.Solver(); s.set("timeout", self.timeout)
        s.add(*self.base)
        for r in rules:
            s.add(self.enc[r.rid])
        return s

    def _incremental(self):
        # v3: ONE persistent solver holds the base constraints and every rule encoding guarded by its assumption literal.
        # Each check only switches literals on, so nothing is re-asserted (semantics identical: unassumed literals are free,
        # and every encoding is `lit -> constraint`).
        if getattr(self, "_inc", None) is None:
            self._inc = z3.Solver(); self._inc.set("timeout", self.timeout)
            self._inc.add(*self.base)
            for rid in self.enc:
                self._inc.add(self.enc[rid])
        return self._inc

    def sat(self, rules):
        """True/False, or None on timeout."""
        s = self._incremental() if INCREMENTAL_SOLVER else self._solver(rules); self.n_checks += 1
        res = s.check(*[self.lit[r.rid] for r in rules])
        if res == z3.unknown:
            return None
        return res == z3.sat

    def unsat_core(self, rules, minimize=True):
        s = self._incremental() if INCREMENTAL_SOLVER else self._solver(rules); self.n_checks += 1
        lits = [self.lit[r.rid] for r in rules]
        res = s.check(*lits)
        if res != z3.unsat:
            return None, None
        core_l = s.unsat_core()
        by = {str(self.lit[r.rid]): r for r in rules}
        core = [by[str(c)] for c in core_l if str(c) in by]
        raw = list(core)
        if minimize:                                    # deletion-based minimisation -> irreducible (MUS)
            i = 0
            while i < len(core):
                trial = core[:i] + core[i + 1:]
                st = self.sat(trial)
                if st is False:
                    core = trial
                else:
                    i += 1
        return sorted(r.rid for r in core), sorted(r.rid for r in raw)

    def resolve(self, use_authority=True):
        """Level-wise precedence resolution. Returns (included, defeated, same_level_conflicts, timeout_flag)."""
        cons = self.comp.constraints
        levels = sorted({r.level for r in cons}, reverse=True) if use_authority else [None]
        included, defeated, same = [], [], []
        for L in levels:
            cand = [r for r in cons if (L is None or r.level == L)]
            st = self.sat(included + cand)
            if st is None:
                return included, defeated, same, True
            if st:
                included += cand; continue
            ok, bad = [], []
            for c in cand:
                s1 = self.sat(included + [c])
                if s1 is None:
                    return included, defeated, same, True
                (ok if s1 else bad).append(c)
            defeated += bad
            st2 = self.sat(included + ok)
            if st2:
                included += ok
            else:
                keep = [c for c in ok if c.kind != "obligation"]
                if self.sat(included + keep):
                    included += keep
                same += [c for c in ok if c.kind == "obligation"]
        return included, defeated, same, False

    def optimize(self, rules, proposal, C=None, exclude=(), extra_unsel=None):
        """Exact minimum-disruption repair. Returns (ordered_plan, cost) or (None, None) if infeasible/timeout."""
        C = C or CONFIG["COST"]
        o = z3.Optimize(); o.set("timeout", self.timeout)
        o.add(*self.base)
        for r in rules:
            o.add(self.enc[r.rid]); o.add(self.lit[r.rid])
        for x in exclude:
            if x in self.sel:
                o.add(z3.Not(self.sel[x]))
        ps = set(proposal); pa = [a for a in self.comp.actions if a.aid in ps]
        terms, tie = [], []
        for i, a in enumerate(self.comp.actions):
            s_c, u_c = action_cost_terms(a, ps, pa, self.comp, C)
            u_c += int((extra_unsel or {}).get(a.aid, 0))       # v3: task-preservation surrogate (structure-based, no outcome leakage)
            terms.append(z3.If(self.sel[a.aid], s_c, u_c))
            tie.append(z3.If(self.sel[a.aid], 2 ** i, 0))
        h1 = o.minimize(z3.Sum(terms) if terms else z3.IntVal(0))
        o.minimize(z3.Sum(tie) if tie else z3.IntVal(0))          # deterministic lexicographic tie-break
        self.n_checks += 1
        res = o.check()
        if res != z3.sat:
            return None, None
        m = o.model()
        chosen = [a.aid for a in self.comp.actions if z3.is_true(m.eval(self.sel[a.aid], model_completion=True))]
        return order_plan(chosen, proposal, self.comp), int(str(m.eval(z3.Sum(terms), model_completion=True)))

    def check_plan(self, plan, rules):
        """Independent certificate: is this concrete plan valid under rules? (sel fixed)"""
        s = self._solver(rules)
        for a in self.comp.actions:
            s.add(self.sel[a.aid] == (a.aid in set(plan)))
        res = s.check(*[self.lit[r.rid] for r in rules])
        return res == z3.sat
