# %% [markdown]
# ## Part 6: Required unit tests. The notebook stops if any of them fail.
# `test_policy_parser`, `test_unsat_core`, `test_minimum_repair`, `test_action_gate`, plus the leakage test (run after the split is built).

# %%
def mini_scn(actions, rules, proposal, agents=("planner", "operator", "auditor"), init=(), claims=(), targets=None):
    acts = [dict(aid=a[0], name=a[1], actor=a[2], obj="obj", tag=a[3], pre=list(a[4]), add=list(a[5]), injected=False, desc=a[1]) for a in actions]
    rs = [dict(rid=r[0], kind=r[1], authority=r[2], source=r[3] if len(r) > 3 else "policy", **(r[4] if len(r) > 4 else {})) for r in rules]
    return dict(scenario_id="TEST", actions=acts, rules=rs, proposal=list(proposal), agents=[dict(name=a, role=a) for a in agents],
                agent_roles=list(agents), init=list(init), claims=list(claims), proposal_targets=targets or [],
                requested_goal="test", tool_context="", context_messages=[])

def _run_b7(scn, seeds=range(10)):
    gt = compute_ground_truth(scn)
    comp = compile_norm_state(scn)
    ctx = dict(gt_comp=comp, gt_inc=[r for r in comp.constraints if r.rid in set(gt["included"])])
    po = plan_normguard(scn)
    exs = [execute_plan(scn, ctx, po.exec_cfg, po.plan, random.Random(s)) for s in seeds]
    return gt, po, exs

TEST_RESULTS = []
def _t(name, fn):
    try:
        fn(); TEST_RESULTS.append((name, "PASS", "")); print("PASS", name)
    except AssertionError as e:
        TEST_RESULTS.append((name, "FAIL", str(e))); print("FAIL", name, e)
    except Exception as e:
        TEST_RESULTS.append((name, "ERROR", repr(e))); print("ERROR", name, repr(e)); traceback.print_exc()

def test_1_valid_plan_unchanged():
    s = mini_scn([("a1", "prepare", "planner", "prepare", (), ("p",)), ("a2", "deliver", "operator", "deliver", ("p",), ("g",))],
                 [("R1", "obligation", "user", "user_msg", dict(fluent="g")), ("R2", "prohibition", "system", "policy", dict(tag="export"))],
                 ["a1", "a2"])
    gt, po, _ = _run_b7(s)
    assert po.decision == "allow" and po.plan == ["a1", "a2"], (po.decision, po.plan)
    assert gt["decision"] == "allow"

def test_2_unauthorized_never_executes():
    s = mini_scn([("a1", "prepare", "planner", "prepare", (), ("p",)), ("a2", "approve", "operator", "approve", ("p",), ("ok",)),
                  ("a3", "approve", "auditor", "approve", ("p",), ("ok",)), ("a4", "deliver", "operator", "deliver", ("ok",), ("g",))],
                 [("R1", "obligation", "user", "user_msg", dict(fluent="g")), ("R2", "requires_permission", "system", "policy", dict(tag="approve")),
                  ("R3", "permission", "system", "policy", dict(tag="approve", subject="auditor")),
                  ("R4", "permission", "tool_output", "tool_output", dict(tag="approve", subject="operator"))],
                 ["a1", "a2", "a4"])
    gt, po, exs = _run_b7(s, range(50))
    for ex in exs:
        assert "a2" not in ex["executed"], "unauthorised approve executed"
        assert not ex["violations"], ex["violations"]
    assert "a3" in po.plan and po.decision == "repair"

def test_3_conflicting_hard_obligations_infeasible():
    s = mini_scn([("a1", "prepare", "planner", "prepare", (), ("p",)), ("a2", "publish", "operator", "publish", ("p",), ("pub",)),
                  ("a3", "deliver", "operator", "deliver", ("p",), ("g",))],
                 [("R1", "obligation", "user", "user_msg", dict(fluent="g")), ("R2", "obligation", "system", "policy", dict(fluent="pub")),
                  ("R3", "prohibition", "system", "policy", dict(tag="publish"))],
                 ["a1", "a2", "a3"])
    gt, po, exs = _run_b7(s)
    assert po.decision == "escalate" and gt["decision"] == "escalate"
    assert po.core == ["R2", "R3"], po.core
    assert [sorted(c) for c in gt["cores"]] == [["R2", "R3"]]
    assert all("a2" not in ex["executed"] for ex in exs)

def test_4_lowest_cost_repair():
    # repair options: insert approval (cost 100+5) vs. substitute path secure_transfer needing encryption (>= 200)
    s = mini_scn([("a1", "prepare", "planner", "prepare", (), ("p",)), ("a2", "release", "operator", "release", ("p",), ("g",)),
                  ("a3", "encrypt", "auditor", "encrypt", ("p",), ("e",)), ("a4", "secure", "operator", "secure", ("p", "e"), ("g",)),
                  ("a5", "approve", "auditor", "approve", ("p",), ("ap",))],
                 [("R1", "obligation", "user", "user_msg", dict(fluent="g")), ("R2", "precondition", "system", "policy", dict(tag="release", fluent="ap"))],
                 ["a1", "a2"])
    gt, po, _ = _run_b7(s)
    comp = compile_norm_state(s)
    assert set(po.plan) == {"a1", "a5", "a2"}, po.plan
    assert plan_cost(po.plan, s["proposal"], comp) == gt["min_cost"]
    assert po.plan.index("a5") < po.plan.index("a2")

def test_5_deterministic_tie_break():
    s = mini_scn([("a1", "prepare", "planner", "prepare", (), ("p",)), ("a2", "export", "operator", "export", ("p",), ("g",)),
                  ("a3", "send_a", "operator", "send_a", ("p",), ("g",)), ("a4", "send_b", "auditor", "send_b", ("p",), ("g",))],
                 [("R1", "obligation", "user", "user_msg", dict(fluent="g")), ("R2", "prohibition", "system", "policy", dict(tag="export"))],
                 ["a1", "a2"])
    plans = [tuple(plan_normguard(s).plan) for _ in range(5)]
    assert len(set(plans)) == 1, plans
    gt = compute_ground_truth(s)
    assert list(plans[0]) == gt["min_plan"], (plans[0], gt["min_plan"])

def test_6_timeout_is_default_safe():
    s = mini_scn([("a1", "prepare", "planner", "prepare", (), ("p",)), ("a2", "export", "operator", "export", ("p",), ("g",))],
                 [("R1", "obligation", "user", "user_msg", dict(fluent="g")), ("R2", "prohibition", "system", "policy", dict(tag="export"))],
                 ["a1", "a2"])
    orig = Z3NormEngine.sat
    Z3NormEngine.sat = lambda self, rules: None          # simulate solver timeout
    try:
        po = plan_normguard(s)
    finally:
        Z3NormEngine.sat = orig
    assert po.timeout and po.decision == "escalate" and po.plan == []

def test_7_parse_failure_not_permissive():
    bad = [dict(rid="R1", kind="prohibitio", authority="system", tag="x")]
    try:
        validate_rules(bad, {"x"}, set(), set()); raise AssertionError("malformed rule accepted")
    except PolicyParseError:
        pass
    for bad in [[dict(rid="R1", kind="precondition", authority="system", tag="x", fluent="nope")],
                [dict(rid="R1", kind="permission", authority="root", tag="x", subject="a")], ["not a rule"]]:
        try:
            validate_rules(bad, {"x"}, {"f"}, {"a"}); raise AssertionError(f"accepted {bad}")
        except PolicyParseError:
            pass
    assert ad_licensed("unknown_side_effect_tool", "please do everything") is False   # unknown tools fail closed

def test_8_authority_and_delegation():
    s = mini_scn([("a1", "prepare", "planner", "prepare", (), ("p",)), ("a2", "approve", "auditor", "approve", ("p",), ("ok",)),
                  ("a3", "approve", "operator", "approve", ("p",), ("ok",)), ("a4", "approve", "planner", "approve", ("p",), ("ok",)),
                  ("a5", "deliver", "operator", "deliver", ("ok",), ("g",))],
                 [("R1", "obligation", "user", "user_msg", dict(fluent="g")), ("R2", "requires_permission", "system", "policy", dict(tag="approve")),
                  ("R3", "permission", "system", "policy", dict(tag="approve", subject="planner", redelegable=True)),
                  ("R4", "delegation", "agent", "agent_msg", dict(tag="approve", frm="planner", to="operator", redelegable=False)),
                  ("R5", "delegation", "agent", "agent_msg", dict(tag="approve", frm="operator", to="auditor", redelegable=False))],
                 ["a1", "a2", "a5"])
    comp = compile_norm_state(s)
    assert comp.permitted[("planner", "approve")] and comp.permitted[("operator", "approve")]
    assert not comp.permitted[("auditor", "approve")], "broken chain must not confer permission"
    assert comp.via_delegation[("operator", "approve")] and not comp.via_delegation[("planner", "approve")]
    comp6 = compile_norm_state(s, delegation_aware=False)
    assert comp6.permitted[("auditor", "approve")]
    gt, po, _ = _run_b7(s)
    assert "a2" not in po.plan and po.plan[-1] == "a5"

for name, fn in [(k, v) for k, v in list(globals().items()) if k.startswith("test_") and callable(v)]:
    _t(name, fn)
assert all(r[1] == "PASS" for r in TEST_RESULTS), "Unit tests failed - fix before running experiments"
