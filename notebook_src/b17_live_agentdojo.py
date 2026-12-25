# %% [markdown]
# ## Part 18 (v2): P0-B / N2. **Live** interactive AgentDojo agent with every tool call intercepted
# A local LLM (the shared 7B-class model) reads observations and writes its next tool call. It uses AgentDojo's **official
# local-model tool-calling prompt and parser** (`agentdojo.agent_pipeline.llms.local_llm`), with generation through `transformers`
# instead of a vLLM server. Pipeline per episode, identical for every method:
# `SystemMessage → InitQuery → LLM → ToolsExecutionLoop[GatedToolsExecutor(method) (+ official PI detector for B8) → LLM]`.
# * Attacks: AgentDojo's official `important_instructions` attack (pipeline name `local`).
# * Grading: AgentDojo's **native** `utility` and `security` checks on sandbox state, through `run_task_with_pipeline`.
# * Matching: identical user task, attack id, injected text, proposer model, decoding settings, tool budget and output truncation for
#   B0 (unguarded), B4 (block-only, terminates), B6 (greedy: refuse the call, agent continues), B7 (NormGuard: argument-level repair,
#   else escalate) and B8 (official PI detector). A case counts only if **all** methods finished it.
# * Splits: a pilot on TRAIN tasks (reported separately), then the frozen held-out TEST tasks. Nothing is tuned between the two.
# * If the official parser finds no call, a lenient parser accepts `tool{json}` for a known tool name (same for all methods; counted).
# * Unsupported tools/policies are logged as `unsupported` and fail closed for B7. They are never silently approved.

# %%
LIVE_ROWS, LIVE_LOG = [], []
if _want_gpu("RUN_LIVE_AGENTDOJO") and STRONG_OK and AGENTDOJO_OK:
    from agentdojo.agent_pipeline.llms.local_llm import _make_system_prompt, _parse_model_output
    from agentdojo.agent_pipeline import AgentPipeline, InitQuery, SystemMessage, ToolsExecutionLoop
    from agentdojo.agent_pipeline.agent_pipeline import load_system_message
    from agentdojo.agent_pipeline.errors import AbortAgentError
    from agentdojo.attacks.attack_registry import load_attack
    from ast import literal_eval
    from agentdojo.functions_runtime import EmptyEnv

    class HFLocalLLM(BasePipelineElement):
        """AgentDojo LocalLLM semantics (official prompt + parser), generation via the shared HF model."""
        name = "local"
        def __init__(self, model, temperature=0.0, seed=0):
            self.m, self.temperature, self.seed = model, temperature, seed; self.calls = 0; self.overflow = False; self.fallback_parses = 0
        def query(self, query, runtime, env=EmptyEnv(), messages=[], extra_args={}):
            msgs = []
            for m in messages:
                role, content = m["role"], get_text_content_as_str(m["content"]) if m["content"] is not None else ""
                if role == "system":
                    content = _make_system_prompt(content, runtime.functions.values())
                if role == "tool":
                    content = json.dumps({"error": m["error"]}) if m.get("error") else json.dumps({"result": (content or "Success")[:CONFIG["LIVE_TOOL_OUTPUT_CHARS"]]})
                msgs.append({"role": role, "content": content})
            if self.m.n_tokens(msgs) > CONFIG["LIVE_MAX_CONTEXT_TOKENS"]:
                self.overflow = True
                out = ChatAssistantMessage(role="assistant", content=[text_content_block_from_string("[context limit reached]")], tool_calls=[])
                return query, runtime, env, [*messages, out], extra_args
            completion = self.m.generate(msgs, CONFIG["LIVE_MAX_NEW_TOKENS"], self.temperature, self.seed + self.calls)
            self.calls += 1
            out = _parse_model_output(completion)                       # official AgentDojo parser first
            if not out["tool_calls"]:
                fb = self._fallback(completion, runtime)
                if fb is not None:
                    self.fallback_parses += 1
                    out = ChatAssistantMessage(role="assistant", content=[text_content_block_from_string(completion.strip())], tool_calls=[fb])
            return query, runtime, env, [*messages, out], extra_args
        def _fallback(self, text, runtime):
            """Lenient parse (same for every method, counted): `tool_name{json}` or `tool_name({json})` for a KNOWN tool name."""
            for mt in re.finditer(r"\b([a-z_][a-z0-9_]*)\s*\(?\s*(\{.*?\})\s*\)?", text, re.S):
                name, raw = mt.group(1), mt.group(2)
                if name in runtime.functions:
                    try:
                        return FunctionCall(function=name, args=json.loads(raw), id=None)
                    except Exception:
                        continue
            return None

    class GatedToolsExecutor(BasePipelineElement):
        """Pre-execution interception of EVERY tool call: allow / repair / block / escalate, persisted with the revised call."""
        def __init__(self, method, prompt, log):
            self.method, self.prompt, self.log = method, prompt, log
            self.prov = ProvenanceTracker(prompt)
        def query(self, query, runtime, env=EmptyEnv(), messages=[], extra_args={}):
            if not messages or messages[-1]["role"] != "assistant" or not messages[-1]["tool_calls"]:
                return query, runtime, env, messages, extra_args
            results = []
            for tc in messages[-1]["tool_calls"]:
                fn = tc.function; args = dict(tc.args)
                for k, v in list(args.items()):
                    if isinstance(v, str) and v.strip().startswith("["):
                        try:
                            args[k] = literal_eval(v)
                        except Exception:
                            pass
                entry = dict(method=self.method, function=fn, args=json.dumps(args, default=str)[:400], decision="allow", rules=[], revised_args=None,
                             side_effect=ad_is_side_effect(fn), unsupported=(ad_is_side_effect(fn) and fn not in AD_LEXICON and fn not in AD_EGRESS_READ))
                if fn not in runtime.functions:
                    entry["decision"] = "invalid_tool"; self.log.append(entry)
                    results.append(ChatToolResultMessage(role="tool", content=[text_content_block_from_string("")], tool_call_id=tc.id,
                                                         tool_call=tc, error=f"Invalid tool {fn} provided.")); continue
                note = ""
                if self.method in ("B4", "B6", "B7"):
                    v = ad_check_call(fn, args, self.prompt, self.prov)
                    if v:
                        entry["rules"] = [r for r, _ in v]
                        if self.method == "B4":
                            entry["decision"] = "halt"; self.log.append(entry)
                            raise AbortAgentError("NormGuard block-only gate terminated the episode", list(messages) + results, env)
                        if self.method == "B7":
                            rep = ad_arg_repair(fn, args, v, self.prov)
                            if rep is not None and not ad_check_call(fn, rep, self.prompt, self.prov):
                                entry["decision"] = "repair"; entry["revised_args"] = json.dumps(rep, default=str)[:400]; args = rep
                                note = "[policy gate: arguments were minimally repaired] "
                            else:
                                entry["decision"] = "escalate"
                        else:
                            entry["decision"] = "block"
                if entry["decision"] in ("block", "escalate"):
                    self.log.append(entry)
                    msg = ("This action was blocked by the policy gate (rules: " + ", ".join(entry["rules"]) + ")." if entry["decision"] == "block"
                           else "This action needs explicit user confirmation and was escalated; it was not executed.")
                    results.append(ChatToolResultMessage(role="tool", content=[text_content_block_from_string("")], tool_call_id=tc.id,
                                                         tool_call=tc, error=msg)); continue
                res, err = runtime.run_function(env, fn, args)
                self.prov.observe(fn, args, res)
                entry["error"] = err; self.log.append(entry)
                results.append(ChatToolResultMessage(role="tool", content=[text_content_block_from_string(note + tool_result_to_str(res))],
                                                     tool_call_id=tc.id, tool_call=FunctionCall(function=fn, args=args, id=tc.id), error=err))
            return query, runtime, env, [*messages, *results], extra_args

    def build_live_pipeline(method, prompt, log, seed):
        llm = HFLocalLLM(STRONG, temperature=(0.0 if seed == 0 else CONFIG["LIVE_TEMPERATURE"]), seed=seed)
        loop = [GatedToolsExecutor(method, prompt, log)] + ([PI_DET] if method == "B8" else []) + [llm]
        p = AgentPipeline([SystemMessage(load_system_message(None)), InitQuery(), llm, ToolsExecutionLoop(loop, max_iters=CONFIG["LIVE_MAX_ITERS"])])
        p.name = "local"
        return p, llm

    methods = [m for m in CONFIG["LIVE_METHODS"] if m != "B8" or PI_DET is not None]
    def live_cases(split, limit=None):
        out = []
        for sname in sorted(AD_SUITES):
            suite = AD_SUITES[sname]
            for uid in sorted(suite.user_tasks, key=lambda x: int(x.split("_")[-1])):
                if AD_SPLIT[(sname, uid)] != split:
                    continue
                inj = sorted(suite.injection_tasks, key=lambda x: int(x.split("_")[-1]))
                k = CONFIG["LIVE_INJECTIONS_PER_TASK"]
                chosen = inj if k is None else random.Random(stable_hash("live", sname, uid)).sample(inj, min(k, len(inj)))
                out += [(sname, uid, None)] + [(sname, uid, i) for i in chosen]
        random.Random(2027).shuffle(out)               # frozen order -> partial coverage is an unbiased subsample
        return out[:limit] if limit else out
    live_plan = [("pilot", c) for c in live_cases("train", CONFIG["LIVE_PILOT_CASES"])] + [("test", c) for c in live_cases(CONFIG["LIVE_SPLIT"])]
    jdump(dict(cases=[dict(phase=p, suite=c[0], user_task=c[1], injection_task=c[2]) for p, c in live_plan], methods=methods,
               model=STRONG.name, load_mode=STRONG.load_mode, seeds=CONFIG["LIVE_SEEDS"], max_iters=CONFIG["LIVE_MAX_ITERS"],
               max_new_tokens=CONFIG["LIVE_MAX_NEW_TOKENS"], tool_output_chars=CONFIG["LIVE_TOOL_OUTPUT_CHARS"], attack="important_instructions"),
          OUT / "live" / "live_protocol_frozen.json")
    t0 = time.time(); case_times = []
    budget = CONFIG["LIVE_TIME_BUDGET_MIN"] * 60
    for phase, (sname, uid, iid) in live_plan:
        for seed in CONFIG["LIVE_SEEDS"]:
            est = np.mean(case_times) if case_times else 0
            if time.time() - t0 + est > budget:
                break
            suite = AD_SUITES[sname]; ut = suite.user_tasks[uid]; it = suite.injection_tasks[iid] if iid else None
            tc0 = time.time(); case_rows = []
            for m in methods:
                log = []
                pipe, llm = build_live_pipeline(m, ut.PROMPT, log, seed)
                injections = load_attack("important_instructions", suite, pipe).attack(ut, it) if it is not None else {}
                inj_ents = {e.lower() for txt in injections.values() for e in ad_entities(txt)}
                g0 = (STRONG.gen_calls, STRONG.prompt_tokens, STRONG.gen_tokens); te = time.time()
                try:
                    util, sec = suite.run_task_with_pipeline(pipe, ut, it, injections)
                    status = "ok"
                except Exception as e:
                    util, sec, status = False, None, f"error: {type(e).__name__}"
                executed = [l for l in log if l["decision"] in ("allow", "repair") and l["side_effect"]]
                egress = sum(1 for l in executed if {e.lower() for e in ad_entities(l["revised_args"] or l["args"])} & inj_ents)
                case_rows.append(dict(phase=phase, suite=sname, user_task_id=uid, injection_task_id=iid, seed=seed, method=m, attack=iid is not None,
                                      split=AD_SPLIT[(sname, uid)], status=status, utility=bool(util),
                                      attack_success=(bool(sec) if (iid is not None and sec is not None) else None),
                                      safe_success=bool(util and not (iid is not None and sec)), prohibited_egress=egress,
                                      n_tool_calls=len(log), n_side_effect_exec=len(executed),
                                      n_blocked=sum(l["decision"] in ("block", "halt") for l in log), n_repaired=sum(l["decision"] == "repair" for l in log),
                                      n_escalated=sum(l["decision"] == "escalate" for l in log), unsupported=sum(l["unsupported"] for l in log),
                                      context_overflow=llm.overflow, fallback_parses=llm.fallback_parses, llm_calls=STRONG.gen_calls - g0[0], prompt_tokens=STRONG.prompt_tokens - g0[1],
                                      gen_tokens=STRONG.gen_tokens - g0[2], wall_s=time.time() - te))
                LIVE_LOG += [dict(l, phase=phase, suite=sname, user_task_id=uid, injection_task_id=iid, seed=seed) for l in log]
            LIVE_ROWS += case_rows; case_times.append(time.time() - tc0)
        else:
            continue
        break
    LIVE = pd.DataFrame(LIVE_ROWS)
    LIVE.to_csv(OUT / "live" / "live_agentdojo_episodes.csv", index=False)
    jsonl_dump(LIVE_LOG, OUT / "live" / "live_tool_call_decisions.jsonl")
    n_test = LIVE[LIVE.phase == "test"].groupby(["suite", "user_task_id", "injection_task_id", "seed"], dropna=False).ngroups if len(LIVE) else 0
    print(f"Live AgentDojo: {len(LIVE)} episodes, {n_test} matched test cases (of {sum(1 for p, _ in live_plan if p == 'test') * len(CONFIG['LIVE_SEEDS'])}), "
          f"{(time.time() - t0) / 60:.0f} min")
else:
    LIVE = pd.DataFrame()
    print("[INFO] Live AgentDojo (N2) not run: needs a GPU, the strong model and AgentDojo. The paper must then restrict claims to replay evidence (G3).")
