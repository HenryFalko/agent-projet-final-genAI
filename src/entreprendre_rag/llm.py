"""Clients LLM minimalistes (Ollama natif / API compatible OpenAI) avec comptage tokens, latence et coût."""
from __future__ import annotations

import json
import time
from dataclasses import dataclass, field

import httpx

from . import config as C


@dataclass
class LLMResponse:
    content: str
    tool_calls: list[dict]  # [{"name": str, "arguments": dict}]
    tokens_in: int
    tokens_out: int
    latency_ms: float
    stop_reason: str
    model: str
    cost_usd: float = 0.0
    raw: dict = field(default_factory=dict)


def _cost(model: str, tin: int, tout: int) -> float:
    pin, pout = C.PRICES_PER_MTOK.get(model, (0.0, 0.0))
    return round(tin / 1e6 * pin + tout / 1e6 * pout, 6)


class OllamaClient:
    provider = "ollama"

    def __init__(self, model: str | None = None, host: str | None = None) -> None:
        self.model = model or C.OLLAMA_MODEL
        self.http = httpx.Client(base_url=host or C.OLLAMA_HOST, timeout=600)

    def chat(self, messages: list[dict], tools: list[dict] | None = None,
             schema: dict | None = None, temperature: float = 0.0, max_tokens: int = 700) -> LLMResponse:
        body = {
            "model": self.model, "messages": messages, "stream": False,
            "options": {"temperature": temperature, "num_ctx": C.OLLAMA_NUM_CTX, "num_predict": max_tokens,
                        "seed": 42},
        }
        if tools:
            body["tools"] = tools
        if schema:
            body["format"] = schema
        t0 = time.perf_counter()
        r = self.http.post("/api/chat", json=body)
        r.raise_for_status()
        data = r.json()
        msg = data.get("message", {})
        calls = []
        for tc in msg.get("tool_calls") or []:
            fn = tc.get("function", {})
            args = fn.get("arguments") or {}
            if isinstance(args, str):
                try:
                    args = json.loads(args)
                except json.JSONDecodeError:
                    args = {}
            calls.append({"name": fn.get("name"), "arguments": args})
        tin, tout = data.get("prompt_eval_count", 0), data.get("eval_count", 0)
        return LLMResponse(msg.get("content", ""), calls, tin, tout,
                           round((time.perf_counter() - t0) * 1000, 1), data.get("done_reason", "stop"),
                           self.model, 0.0, data)


class OpenAIClient:
    """Toute API compatible OpenAI (OpenAI, Mistral, Albert...)."""
    provider = "openai"

    def __init__(self, model: str | None = None) -> None:
        if not C.OPENAI_API_KEY:
            raise RuntimeError("OPENAI_API_KEY manquante dans .env")
        self.model = model or C.OPENAI_MODEL
        self.http = httpx.Client(base_url=C.OPENAI_BASE_URL, timeout=120,
                                 headers={"Authorization": f"Bearer {C.OPENAI_API_KEY}"})

    def chat(self, messages: list[dict], tools: list[dict] | None = None,
             schema: dict | None = None, temperature: float = 0.0, max_tokens: int = 700) -> LLMResponse:
        msgs = []
        for m in messages:  # conversion du format d'historique Ollama -> OpenAI
            m = dict(m)
            if m.get("tool_calls"):
                m["tool_calls"] = [{"id": f"call_{i}", "type": "function",
                                    "function": {"name": tc["function"]["name"],
                                                 "arguments": json.dumps(tc["function"]["arguments"])}}
                                   for i, tc in enumerate(m["tool_calls"])]
            if m["role"] == "tool":
                m["tool_call_id"] = m.pop("tool_call_id", "call_0")
                m.pop("tool_name", None)
            msgs.append(m)
        body = {"model": self.model, "messages": msgs, "temperature": temperature, "max_tokens": max_tokens}
        if tools:
            body["tools"] = tools
        if schema:
            body["response_format"] = {"type": "json_schema",
                                       "json_schema": {"name": "reponse", "schema": schema}}
        t0 = time.perf_counter()
        r = self.http.post("/chat/completions", json=body)
        r.raise_for_status()
        data = r.json()
        ch = data["choices"][0]
        msg = ch["message"]
        calls = [{"name": tc["function"]["name"], "arguments": json.loads(tc["function"]["arguments"] or "{}")}
                 for tc in msg.get("tool_calls") or []]
        u = data.get("usage", {})
        tin, tout = u.get("prompt_tokens", 0), u.get("completion_tokens", 0)
        return LLMResponse(msg.get("content") or "", calls, tin, tout,
                           round((time.perf_counter() - t0) * 1000, 1), ch.get("finish_reason", "stop"),
                           self.model, _cost(self.model, tin, tout), data)


def get_client(provider: str | None = None, model: str | None = None):
    provider = provider or C.LLM_PROVIDER
    if provider == "openai":
        return OpenAIClient(model)
    return OllamaClient(model)
