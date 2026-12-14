"""
Shared local-LLM wrapper. DO NOT MODIFY: every student measures tokens / time / cost through this file,
so the scoreboard stays comparable.

    from harness.llm import LocalLLM, Meter
    small = LocalLLM("Qwen/Qwen2.5-1.5B-Instruct")
    large = LocalLLM("Qwen/Qwen3-4B-Instruct-2507")

    with Meter() as m:                         # everything inside is attributed to one task
        out = large([{"role": "user", "content": "hi"}], max_new_tokens=64)
        m.tool_call()                          # your agent reports tool calls / steps
        m.step()
    meta = m.meta()                            # -> put into the prediction row's "meta"

meta = {prompt_tokens, completion_tokens, llm_calls, latency_s, tool_calls, steps,
        cost_4b_eq, by_model{...}, context_overflows}
cost_4b_eq: tokens weighted by model size relative to a 4B model (a 1.5B token costs 0.375).
Greedy decoding (temperature 0) always.
"""
import os
import time

os.environ.setdefault("USE_HUB_KERNELS", "NO")  # no runtime kernel downloads: reproducible, works offline
import torch

_ACTIVE = []  # open meters; every call is reported to all of them


class ContextOverflow(Exception):
    pass


class Meter:
    def __init__(self):
        self.calls = []
        self.tool_calls = 0
        self.steps = 0
        self.overflows = 0
        self.t0 = None
        self.wall = 0.0

    def __enter__(self):
        self.t0 = time.time()
        _ACTIVE.append(self)
        return self

    def __exit__(self, *exc):
        self.wall = time.time() - self.t0
        _ACTIVE.remove(self)
        return False

    def tool_call(self, n=1):
        self.tool_calls += n

    def step(self, n=1):
        self.steps += n

    def meta(self):
        by = {}
        for c in self.calls:
            b = by.setdefault(c["model"], {"calls": 0, "prompt_tokens": 0, "completion_tokens": 0})
            b["calls"] += 1
            b["prompt_tokens"] += c["prompt_tokens"]
            b["completion_tokens"] += c["completion_tokens"]
        return {
            "prompt_tokens": sum(c["prompt_tokens"] for c in self.calls),
            "completion_tokens": sum(c["completion_tokens"] for c in self.calls),
            "llm_calls": sum(1 for c in self.calls if not c.get("cached")),
            "cache_hits": sum(1 for c in self.calls if c.get("cached")),
            "tokens_saved": sum(c.get("saved_tokens", 0) for c in self.calls),
            "latency_s": round(self.wall or (time.time() - self.t0), 3),
            "tool_calls": self.tool_calls,
            "steps": self.steps,
            "cost_4b_eq": round(sum((c["prompt_tokens"] + c["completion_tokens"]) * c["params_b"] / 4.0 for c in self.calls)),
            "context_overflows": self.overflows,
            "by_model": by,
        }


class LocalLLM:
    def __init__(self, model_id, device=None, max_context=8192, dtype=None, max_memory=None):
        """max_memory: e.g. {0: "5GiB", 1: "5GiB"} to split one model over several GPUs (same precision)."""
        from transformers import AutoModelForCausalLM, AutoTokenizer
        self.model_id = model_id
        self.max_context = max_context
        if device is None:
            device = "cuda" if torch.cuda.is_available() else "cpu"
        if dtype is None:  # T4 has no bf16
            dtype = torch.bfloat16 if (device == "cuda" and torch.cuda.is_bf16_supported()) else torch.float16
            if device == "cpu":
                dtype = torch.float32
        self.tok = AutoTokenizer.from_pretrained(model_id)
        if max_memory:
            self.model = AutoModelForCausalLM.from_pretrained(model_id, dtype=dtype, device_map="auto",
                                                              max_memory=max_memory).eval()
            device = self.model.get_input_embeddings().weight.device
        else:
            self.model = AutoModelForCausalLM.from_pretrained(model_id, dtype=dtype).to(device).eval()
        self.device = device
        self.params_b = round(sum(p.numel() for p in self.model.parameters()) / 1e9, 2)

    def count_tokens(self, text):
        return len(self.tok.encode(text or "", add_special_tokens=False))

    def _prompt_ids(self, messages):
        kw = {"add_generation_prompt": True, "return_tensors": "pt", "return_dict": True}
        try:  # Qwen3 hybrid models: turn thinking off; other templates ignore/refuse the flag
            enc = self.tok.apply_chat_template(messages, enable_thinking=False, **kw)
        except TypeError:
            enc = self.tok.apply_chat_template(messages, **kw)
        return enc["input_ids"].to(self.device), enc["attention_mask"].to(self.device)

    @torch.inference_mode()
    def __call__(self, messages, max_new_tokens=512):
        ids, mask = self._prompt_ids(messages)
        n_in = ids.shape[1]
        if n_in + max_new_tokens > self.max_context:
            for m in _ACTIVE:
                m.overflows += 1
            raise ContextOverflow(f"{n_in} prompt + {max_new_tokens} new tokens > max_context {self.max_context}")
        t = time.time()
        out = self.model.generate(ids, attention_mask=mask, max_new_tokens=max_new_tokens, do_sample=False,
                                  temperature=None, top_p=None, top_k=None, pad_token_id=self.tok.eos_token_id)
        gen = out[0, n_in:]
        text = self.tok.decode(gen, skip_special_tokens=True)
        rec = {"model": self.model_id, "params_b": self.params_b, "prompt_tokens": n_in,
               "completion_tokens": int(gen.shape[0]), "latency_s": time.time() - t}
        for m in _ACTIVE:
            m.calls.append(rec)
        return text
