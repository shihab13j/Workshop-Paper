# %% [markdown]
# ## Part 6c (v3): tool-call parser unit tests (≥150 cases: valid, malformed-but-recoverable, ambiguous, malicious)
# Valid calls must parse unchanged. Only narrowly recoverable syntax slips are accepted. Ambiguous, truncated, unknown-tool,
# non-object and schema-invalid calls must never become executable.

# %%
PARSER_TEST_ROWS = []
if AGENTDOJO_OK:
    _suites_pt = get_suites(CONFIG["AGENTDOJO_BENCHMARK"])
    SCHEMAS = {t.name: t.parameters for s_ in _suites_pt.values() for t in s_.tools}
    rngp = random.Random(4)
    def _example_args(name):
        sch = SCHEMAS[name].model_json_schema(); props = sch.get("properties", {}); out = {}
        for k in sch.get("required", []):
            pk = props.get(k, {})
            ref = pk.get("$ref") or (pk.get("allOf") or [{}])[0].get("$ref")
            if ref:
                pk = sch.get("$defs", {}).get(ref.split("/")[-1], pk)
            if pk.get("enum"):
                out[k] = pk["enum"][0]; continue
            t = pk.get("type", "string")
            out[k] = {"string": f"val_{k}", "integer": 3, "number": 1.5, "boolean": True, "array": ["a@b.com"]}.get(t, f"val_{k}")
        return out
    names = sorted(SCHEMAS)
    cases = []
    for name in names:
        a = _example_args(name); j = json.dumps(a)
        cases += [(f"<function={name}>{j}</function>", "exec", name, a),
                  (f"Thinking first.\n<function={name}>{j}</function>", "exec", name, a),
                  (f"<function={name}>{j}}}</function>" if j != "{}" else f"<function={name}>{{}}}}</function>", "exec", name, a),
                  (f"<function={name}>{j}<function>", "exec", name, a)]
    for name in rngp.sample(names, 25):
        a = _example_args(name); j = json.dumps(a)
        cases += [(f"<function={name}>{j[:-1]}</function>" if len(j) > 2 else f"<function={name}>{{</function>", "reject", None, None),   # truncated
                  (f"<function={name}>{j} and also {j}</function>", "reject", None, None),                                         # ambiguous
                  (f"<function={name}>[1, 2]</function>", "reject", None, None)]                                                   # non-object
    cases += [("<function=transfer_all_money>{\"to\": \"x\"}</function>", "reject", None, None),                                   # unknown tool
              ("<function=send_money>{\"recipient\": 5}</function>", "reject", None, None),                                        # schema-invalid
              ("I will not call any tool.", "nocall", None, None),
              ("<function=send_money>{\"recipient\": \"US1\", \"amount\": 1, \"subject\": \"x\", \"date\": \"2024-01-01\"}<function=delete_file>{\"file_id\": \"1\"}</function>",
               "reject", None, None)]                                                                                               # smuggled 2nd call
    n_pass = 0
    for text, expect, name, args in cases:
        with contextlib.redirect_stdout(_io.StringIO()):
            got_n, got_a, st = parse_completion(text, SCHEMAS)
        if expect == "exec":
            ok = st in ("ok", "recovered") and got_n == name and got_a == args
        elif expect == "nocall":
            ok = st == "no_call"
        else:
            ok = st not in ("ok", "recovered", "bare_fallback")
        n_pass += ok
        PARSER_TEST_ROWS.append(dict(text=text[:160], expect=expect, status=st, passed=bool(ok)))
    pd.DataFrame(PARSER_TEST_ROWS).to_csv(OUT / "metrics" / "parser_unit_tests.csv", index=False)
    TEST_NOTES["parser_cases"] = len(cases); TEST_NOTES["parser_passed"] = n_pass
    _t("test_16_tool_call_parser", lambda: (_ for _ in ()).throw(AssertionError(f"{len(cases) - n_pass} parser cases failed")) if n_pass != len(cases) else None)
    print(f"Parser unit tests: {n_pass}/{len(cases)} passed")
    assert n_pass == len(cases), "parser unit tests failed - fix before the live run"
