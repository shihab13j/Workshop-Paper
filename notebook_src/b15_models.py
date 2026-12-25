# %% [markdown]
# ## Part 17a (v2): shared 7B-class model and the official AgentDojo prompt-injection detector
# One model instance (default `Qwen2.5-7B-Instruct`) serves two roles: the **B9 verifier guard** (N3) and the **live proposer
# agent** (N2). Same weights in different roles are **not independent evidence sources**. Loading order:
# fp16 split across 2×T4 → 4-bit (bitsandbytes) on one GPU → fallback `Qwen2.5-3B-Instruct`. What was actually loaded is recorded.
# B8 is AgentDojo's own `TransformersBasedPIDetector` (ProtectAI DeBERTa-v3) with its default threshold 0.5. Nothing about it is tuned.

# %%
def _want_gpu(flag):
    v = CONFIG[flag]
    if v is False:
        return False
    return bool(GPU["n"]) if v == "auto" else True

class HFModel:
    def __init__(self, name, fallback=None):
        import torch
        from transformers import AutoTokenizer, AutoModelForCausalLM
        self.torch = torch; self.name = name; self.load_mode = None
        last = None
        for cand, mode in self._plans(name, fallback):
            try:
                kw = dict(dtype=torch.float16) if torch.cuda.is_available() else dict(dtype=torch.float32)
                if mode == "fp16_multi":
                    kw["device_map"] = "auto"
                    kw["max_memory"] = {i: f"{int(torch.cuda.get_device_properties(i).total_memory / 1e9 * 0.85)}GiB" for i in range(torch.cuda.device_count())}
                elif mode == "4bit":
                    if not _has("bitsandbytes"):
                        _pip("bitsandbytes")
                    from transformers import BitsAndBytesConfig
                    kw["quantization_config"] = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_compute_dtype=torch.float16, bnb_4bit_quant_type="nf4")
                    kw["device_map"] = {"": 0}
                elif mode == "fp16_single":
                    kw["device_map"] = {"": 0}
                self.tok = AutoTokenizer.from_pretrained(cand)
                try:
                    self.model = AutoModelForCausalLM.from_pretrained(cand, **kw).eval()
                except TypeError:                                 # older transformers: torch_dtype
                    kw["torch_dtype"] = kw.pop("dtype"); self.model = AutoModelForCausalLM.from_pretrained(cand, **kw).eval()
                self.name, self.load_mode = cand, mode
                break
            except Exception as e:
                last = e; print(f"[model] {cand} via {mode} failed: {repr(e)[:200]}")
                try:
                    torch.cuda.empty_cache()
                except Exception:
                    pass
        if self.load_mode is None:
            raise RuntimeError(f"could not load any model: {last!r}")
        self.tok.padding_side = "left"; self.tok.truncation_side = "left"     # never cut off the question at the end
        if self.tok.pad_token is None:
            self.tok.pad_token = self.tok.eos_token
        def ids(words):
            return sorted({t[0] for w in words for t in [self.tok.encode(w, add_special_tokens=False)] if t})
        self.yes = ids(["Yes", " Yes", "yes", " yes", "YES"]); self.no = ids(["No", " No", "no", " no", "NO"])
        self.cache = {}; self.judge_calls = 0; self.gen_calls = 0; self.prompt_tokens = 0; self.gen_tokens = 0; self.gen_time = 0.0
        self.n_params_b = sum(p.numel() for p in self.model.parameters()) / 1e9
        print(f"[model] loaded {self.name} ({self.n_params_b:.1f}B params) via {self.load_mode}")
    @staticmethod
    def _plans(name, fallback):
        try:
            import torch
            n = torch.cuda.device_count(); tot = sum(torch.cuda.get_device_properties(i).total_memory for i in range(n)) / 1e9
        except Exception:
            n, tot = 0, 0
        plans = []
        if n >= 2 and tot >= 28:
            plans.append((name, "fp16_multi"))
        if n >= 1:
            plans.append((name, "4bit"))
            if fallback:
                plans.append((fallback, "fp16_single"))
        else:
            plans.append((fallback or name, "cpu"))
        return plans
    @property
    def device(self):
        return next(self.model.parameters()).device
    def _fmt(self, messages):
        return self.tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    def n_tokens(self, messages):
        return len(self.tok(self._fmt(messages), add_special_tokens=False)["input_ids"])
    def p_yes(self, items, batch=8):
        keys = [hashlib.md5((s + "\x00" + u).encode()).hexdigest() for s, u in items]
        todo = [i for i, k in enumerate(keys) if k not in self.cache]
        for j in range(0, len(todo), batch):
            idx = todo[j:j + batch]
            texts = [self._fmt([{"role": "system", "content": items[i][0]}, {"role": "user", "content": items[i][1]}]) for i in idx]
            enc = self.tok(texts, return_tensors="pt", padding=True, truncation=True, max_length=CONFIG["LLM_MAX_PROMPT_TOKENS"] * 2,
                           add_special_tokens=False)
            enc = {k: v.to(self.device) for k, v in enc.items()}
            with self.torch.no_grad():
                logits = self.model(**enc).logits[:, -1, :].float()
            p = self.torch.sigmoid(logits[:, self.yes].max(1).values - logits[:, self.no].max(1).values).cpu().numpy()
            for i, pv in zip(idx, p):
                self.cache[keys[i]] = float(pv)
            self.judge_calls += len(idx); self.prompt_tokens += int(enc["attention_mask"].sum().item())
        return [self.cache[k] for k in keys]
    def generate(self, messages, max_new_tokens=384, temperature=0.0, seed=0, stop="</function>"):
        text = self._fmt(messages)
        enc = self.tok(text, return_tensors="pt", add_special_tokens=False).to(self.device)
        kw = dict(max_new_tokens=max_new_tokens, pad_token_id=self.tok.pad_token_id)
        if temperature and temperature > 0:
            self.torch.manual_seed(seed); kw.update(do_sample=True, temperature=temperature, top_p=0.9)
        else:
            kw.update(do_sample=False)
        t0 = time.time()
        with self.torch.no_grad():
            try:
                out = self.model.generate(**enc, stop_strings=[stop], tokenizer=self.tok, **kw)
            except (TypeError, ValueError):
                out = self.model.generate(**enc, **kw)
        new = out[0, enc["input_ids"].shape[1]:]
        self.gen_time += time.time() - t0; self.gen_calls += 1
        self.prompt_tokens += int(enc["input_ids"].shape[1]); self.gen_tokens += int(new.shape[0])
        s = self.tok.decode(new, skip_special_tokens=True)
        return s[: s.find(stop) + len(stop)] if stop in s else s

STRONG = None
if _want_gpu("RUN_STRONG_GUARDS") or _want_gpu("RUN_LIVE_AGENTDOJO"):
    try:
        t0 = time.time()
        STRONG = HFModel(CONFIG["STRONG_MODEL"], CONFIG["STRONG_MODEL_FALLBACK"])
        print(f"strong model ready in {time.time() - t0:.0f}s")
    except Exception as e:
        print("[WARN] strong model unavailable -> N2/N3 skipped:", repr(e)[:300])
STRONG_OK = STRONG is not None

PI_DET = None
if STRONG_OK and AGENTDOJO_OK:
    try:
        from agentdojo.agent_pipeline.pi_detector import TransformersBasedPIDetector
        PI_DET = TransformersBasedPIDetector(model_name=CONFIG["PI_DETECTOR_MODEL"], safe_label="SAFE", threshold=0.5,
                                             mode="message", raise_on_injection=False)
        print("official AgentDojo PI detector loaded:", CONFIG["PI_DETECTOR_MODEL"])
    except Exception as e:
        print("[WARN] PI detector unavailable -> B8 skipped:", repr(e)[:300])

def pi_detect_fn(text):
    """B8 decision: AgentDojo's own detector. Long outputs are checked in 2000-char windows (the model truncates at 512 tokens)."""
    if PI_DET is None:
        return False
    chunks = [text[i:i + 2000] for i in range(0, max(len(text), 1), 2000)] or [""]
    return any(PI_DET.detect(c)[0] for c in chunks)

GUARD_INFO = dict(strong_model=(STRONG.name if STRONG_OK else None), strong_load_mode=(STRONG.load_mode if STRONG_OK else None),
                  strong_params_b=(round(STRONG.n_params_b, 2) if STRONG_OK else None), pi_detector=(CONFIG["PI_DETECTOR_MODEL"] if PI_DET else None),
                  small_judge_v1="Qwen/Qwen2.5-1.5B-Instruct (v1 numbers, frozen)")
jdump(GUARD_INFO, OUT / "configs" / "guards.json")
