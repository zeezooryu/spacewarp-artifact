import os
from openai import OpenAI


def _autodiscover_model(base_url, api_key, fallback):
    """Query the OpenAI-compatible server's /v1/models endpoint and return the
    first model id it advertises. Used so the client adapts automatically when
    the vLLM server is swapped (e.g. Llama-3.3 → DeepSeek) without requiring
    a code edit or environment variable.

    Returns `fallback` if the discovery fails for any reason (server down,
    no models advertised, network glitch) so existing setups keep working.
    """
    try:
        tmp = OpenAI(base_url=base_url, api_key=api_key)
        models = tmp.models.list()
        ids = [m.id for m in getattr(models, "data", []) if getattr(m, "id", None)]
        if ids:
            return ids[0]
    except Exception:
        pass
    return fallback


class LLMClient:
    def __init__(self,
                 base_url=None,
                 api_key="EMPTY",
                 model=None,
                 temperature=0.0,
                 # Output cap. Shares the 95000 server context window with the
                 # prompt: _PROMPT_TOKEN_BUDGET (76000) + max_tokens (19000) = 95000,
                 # so a full-budget prompt still gets 19000 generation tokens
                 # (>2x the measured ~8192 max output). Raise MAX_MODEL_LEN before
                 # raising this, or large prompts will have their output squeezed.
                 max_tokens=19000):
        self.messages = []
        base_url = base_url or os.environ.get("VLLM_BASE_URL", "http://127.0.0.1:8000/v1")
        # Model resolution priority:
        #   1. Explicit `model=` arg passed by the caller
        #   2. VLLM_MODEL env var (back-compat with prior callers / scripts)
        #   3. Auto-discovery via /v1/models on the configured base_url
        #   4. Last-resort default
        explicit = model or os.environ.get("VLLM_MODEL")
        self.model = explicit or _autodiscover_model(
            base_url, api_key,
            fallback="meta-llama/Llama-3.3-70B-Instruct",
        )
        self.temperature = temperature
        self.max_tokens = max_tokens
        # Match Ollama's sampling: Ollama's DEFAULT repeat_penalty is 1.1 (the
        # original 8/8 setup ran with it), but vLLM defaults to 1.0 (no penalty).
        # At temperature 0 the repetition penalty still shifts the greedy argmax,
        # so this is a real "same temp, different output" difference between the
        # two backends. Default 1.1 to mirror Ollama; override via env to A/B.
        # (vLLM applies it over the whole sequence; Ollama only over the last 64
        # tokens, so this is a close — not exact — match.)
        self.repetition_penalty = float(
            os.environ.get("SPACEWARP_REPETITION_PENALTY", "1.0"))
        self.metrics_tracker = None
        # Optional progress callback for the Rich live UI in main_user_query.
        # callable(event:str, data:dict); event ∈ {"call_start","call_end"}.
        self.progress_callback = None
        self.client = OpenAI(base_url=base_url, api_key=api_key)

    def set_metrics_tracker(self, tracker):
        self.metrics_tracker = tracker

    def set_progress_callback(self, callback):
        """Set or clear a progress callback for live-UI updates."""
        self.progress_callback = callback

    def _fire(self, event, data=None):
        if self.progress_callback is not None:
            try:
                self.progress_callback(event, data or {})
            except Exception:
                pass

    def add_message(self, role, content):
        self.messages.append({"role": role, "content": content})

    def send_message_to_llm(self):
        if not self.messages:
            raise ValueError("No messages to send. Please add messages.")

        import time as _t
        self._fire("call_start")
        _t0 = _t.time()
        stream = self.client.chat.completions.create(
            model=self.model,
            messages=self.messages,
            temperature=self.temperature,
            max_tokens=self.max_tokens,
            stream=True,
            stream_options={"include_usage": True},
            extra_body={"repetition_penalty": self.repetition_penalty},
        )

        out = []
        usage = None
        for chunk in stream:
            # The final usage chunk carries no choices (choices == []), so guard
            # the index before touching delta.
            if chunk.choices:
                delta = chunk.choices[0].delta
                if delta and getattr(delta, "content", None):
                    out.append(delta.content)
            # usage is reported once, on the terminal chunk when
            # stream_options.include_usage is set.
            if getattr(chunk, "usage", None) is not None:
                usage = chunk.usage

        if self.metrics_tracker is not None:
            self.metrics_tracker.record_llm_call()
            if usage is not None:
                self.metrics_tracker.record_tokens(
                    getattr(usage, "prompt_tokens", None),
                    getattr(usage, "completion_tokens", None),
                )
        response = "".join(out)
        self._fire("call_end", {"duration_s": _t.time() - _t0, "chars": len(response)})
        return response

    def send_oneshot(self, messages, max_tokens=None):
        """Stateless single-shot send: takes a messages list, returns the
        completion. Does NOT touch self.messages, so it is safe to call
        concurrently from multiple threads against the same client instance.

        `max_tokens` overrides the client default for this one call — used by
        stages whose output is intrinsically short (e.g. free-summary, which
        emits a few "A frees B" lines) so a degenerate repetition loop is
        bounded to a small cap instead of running to the full client max.

        Used by per-stage parallelization (e.g. chunked comprehensive analysis
        in agents/llama3_agent_*.py) where each thread needs its own message
        state. Honors the same model / temperature / streaming /
        usage-recording behavior as send_message_to_llm().

        Metrics recording (record_llm_call / record_tokens) uses simple
        integer-increment counters under CPython GIL, which are not perfectly
        race-free but in practice produce only minor count drift across
        concurrent callers — acceptable for benchmarking.
        """
        import time as _t
        self._fire("call_start")
        _t0 = _t.time()
        stream = self.client.chat.completions.create(
            model=self.model,
            messages=messages,
            temperature=self.temperature,
            max_tokens=max_tokens if max_tokens is not None else self.max_tokens,
            stream=True,
            stream_options={"include_usage": True},
            extra_body={"repetition_penalty": self.repetition_penalty},
        )

        out = []
        usage = None
        for chunk in stream:
            if chunk.choices:
                delta = chunk.choices[0].delta
                if delta and getattr(delta, "content", None):
                    out.append(delta.content)
            if getattr(chunk, "usage", None) is not None:
                usage = chunk.usage

        if self.metrics_tracker is not None:
            self.metrics_tracker.record_llm_call()
            if usage is not None:
                self.metrics_tracker.record_tokens(
                    getattr(usage, "prompt_tokens", None),
                    getattr(usage, "completion_tokens", None),
                )
        response = "".join(out)
        self._fire("call_end", {"duration_s": _t.time() - _t0, "chars": len(response)})
        return response

    def clear_messages(self):
        self.messages = []
