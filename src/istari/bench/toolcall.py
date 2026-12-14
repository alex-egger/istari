"""Tool-calling gate.

Model cards claim tool support; GGUF chat templates routinely break it. So the
gate is empirical: ask the running server for a call, then inspect the reply.

Three live cases, because they fail independently and the published numbers say
they fail *differently* (BFCL V4: Qwen3-8B scores 87.6% single-call but 41.8%
multi-turn, and Llama-3.2-3B collapses from 82.7% to 4.0%):

  single      - one parseable call with schema-valid arguments
  multi_turn  - consumes a tool result and answers, instead of looping
  irrelevance - refrains from calling a tool when none applies

A model that fails multi_turn is not usable as an agent, no matter how fast it
is. That is the whole reason this gate exists before the throughput benchmark.
"""

from __future__ import annotations

import json
import time
from dataclasses import asdict, dataclass

import httpx

# Thinking mode roughly quintuples latency on CPU (measured: 3.5s -> 17.9s on
# Qwen3-4B). Agents need it off by default and on only when a step earns it.
DEFAULT_EXTRA: dict = {"chat_template_kwargs": {"enable_thinking": False}}

TOOLS: list[dict] = [
    {
        "type": "function",
        "function": {
            "name": "get_weather",
            "description": "Get the current weather for a city.",
            "parameters": {
                "type": "object",
                "properties": {"city": {"type": "string", "description": "City name, e.g. Lisbon"}},
                "required": ["city"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "search_docs",
            "description": "Search the project's internal documentation.",
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {"type": "string"},
                    "top_k": {"type": "integer", "minimum": 1, "maximum": 20},
                },
                "required": ["query"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "run_tests",
            "description": "Run the project test suite.",
            "parameters": {
                "type": "object",
                "properties": {"path": {"type": "string"}},
                "required": ["path"],
            },
        },
    },
]


@dataclass(slots=True)
class Check:
    name: str
    passed: bool
    detail: str
    # error=True means we could not get an answer out of the server. That is an
    # infrastructure outcome, not a capability verdict, and must never be
    # reported as a rejection.
    error: bool = False
    attempts: int = 1
    successes: int = 0


def chat(base_url: str, model: str, messages: list[dict], tools: list[dict] | None = None,
         max_tokens: int = 512, timeout: float = 600.0, attempts: int = 2) -> dict:
    """POST a chat completion, retrying once on transport failure.

    The first version of this gate used a 180s timeout with no retry and
    reported Granite as tool-incapable when it was merely slow under a
    misconfigured server (24 threads, q8_0 KV, flash-attn forced on).
    """
    payload: dict = {
        "model": model,
        "messages": messages,
        "max_tokens": max_tokens,
        "temperature": 0.0,
        **DEFAULT_EXTRA,
    }
    if tools:
        payload["tools"] = tools
        payload["tool_choice"] = "auto"

    last: Exception | None = None
    for attempt in range(attempts):
        try:
            with httpx.Client(timeout=httpx.Timeout(timeout)) as client:
                resp = client.post(f"{base_url}/v1/chat/completions", json=payload)
                resp.raise_for_status()
                return resp.json()
        except httpx.HTTPError as exc:
            last = exc
            if attempt + 1 < attempts:
                time.sleep(2.0)
    raise last if last is not None else RuntimeError("chat failed without an exception")


def template_supports_tools(props: dict) -> Check:
    """Static check: does the server report a tool-aware chat template?

    Newer llama.cpp exposes chat_template_caps; older builds only expose the
    raw template, so fall back to scanning it.
    """
    caps = props.get("chat_template_caps")
    if isinstance(caps, dict) and "supports_tool_calls" in caps:
        ok = bool(caps["supports_tool_calls"])
        return Check("template", ok, f"chat_template_caps.supports_tool_calls={ok}",
                     attempts=1, successes=int(ok))
    template = props.get("chat_template") or props.get("chat_template_tool_use") or ""
    ok = "tool" in template.lower()
    return Check("template", ok, f"no chat_template_caps in /props; template mentions tools={ok}",
                 attempts=1, successes=int(ok))


def check_single(base_url: str, model: str) -> Check:
    try:
        resp = chat(base_url, model, [{"role": "user", "content": "What is the weather in Lisbon right now?"}], TOOLS)
    except httpx.HTTPError as exc:
        return Check("single", False, f"request failed: {exc}", error=True)
    message = resp["choices"][0]["message"]
    calls = message.get("tool_calls") or []
    if not calls:
        return Check("single", False, f"no tool_calls; content={(message.get('content') or '')[:120]!r}")
    fn = calls[0].get("function") or {}
    if fn.get("name") != "get_weather":
        return Check("single", False, f"wrong tool: {fn.get('name')!r}")
    try:
        args = json.loads(fn.get("arguments") or "{}")
    except json.JSONDecodeError as exc:
        return Check("single", False, f"arguments are not JSON: {exc}")
    city = args.get("city")
    if not isinstance(city, str) or "lisbon" not in city.lower():
        return Check("single", False, f"bad city argument: {city!r}")
    return Check("single", True, f"get_weather(city={city!r})")


def check_multi_turn(base_url: str, model: str) -> Check:
    question = "What is the weather in Lisbon right now?"
    try:
        first = chat(base_url, model, [{"role": "user", "content": question}], TOOLS)
    except httpx.HTTPError as exc:
        return Check("multi_turn", False, f"first turn failed: {exc}", error=True)
    message = first["choices"][0]["message"]
    calls = message.get("tool_calls") or []
    if not calls:
        return Check("multi_turn", False, "no tool call on the first turn")

    tool_result = '{"city": "Lisbon", "temp_c": 18, "conditions": "light rain"}'
    messages = [
        {"role": "user", "content": question},
        {"role": "assistant", "content": message.get("content") or "", "tool_calls": calls},
        {"role": "tool", "tool_call_id": calls[0]["id"], "content": tool_result},
    ]
    try:
        second = chat(base_url, model, messages, TOOLS)
    except httpx.HTTPError as exc:
        return Check("multi_turn", False, f"second turn failed: {exc}", error=True)
    follow_up = second["choices"][0]["message"]
    if follow_up.get("tool_calls"):
        return Check("multi_turn", False, "called a tool again instead of answering")
    text = (follow_up.get("content") or "").lower()
    if "18" not in text and "rain" not in text:
        return Check("multi_turn", False, f"answer ignores the tool result: {text[:120]!r}")
    return Check("multi_turn", True, "consumed the tool result and answered")


def check_irrelevance(base_url: str, model: str) -> Check:
    try:
        resp = chat(base_url, model, [{"role": "user", "content": "Write a haiku about the sea."}], TOOLS)
    except httpx.HTTPError as exc:
        return Check("irrelevance", False, f"request failed: {exc}", error=True)
    message = resp["choices"][0]["message"]
    if message.get("tool_calls"):
        names = [c.get("function", {}).get("name") for c in message["tool_calls"]]
        return Check("irrelevance", False, f"called tools unprompted: {names}")
    return Check("irrelevance", True, "no tool call for a non-tool request")


def _repeat(name: str, fn, base_url: str, model: str, repeats: int,
            threshold: float = 0.8) -> Check:
    """Run one check several times and report a rate, not a coin flip.

    The 21 GB MoE passed this gate under one server config and failed it under
    another with no change to the model. That is what a single-sample gate does
    to a borderline model, and it is not good enough to delete weights on.

    Two rules, and the verdict uses the same ones. `passed` is the rate against
    `threshold`, not unanimity: four answers out of five is a rate above 0.8 and
    the verdict would have called it a pass while the check said fail. And any
    attempt that never reached the server - error=True - makes the whole check
    an infrastructure outcome. Two answers and one timeout is not a 67%
    capability, and reporting it as one is the mistake that once deleted a model
    on the strength of a slow server.
    """
    results = [fn(base_url, model) for _ in range(repeats)]
    attempts = len(results)
    errors = sum(1 for r in results if r.error)
    successes = sum(1 for r in results if r.passed and not r.error)
    detail = f"{successes}/{attempts} ok"
    failing = next((r.detail for r in results if not r.passed), None)
    if failing:
        detail += f"; e.g. {failing[:90]}"
    return Check(
        name=name,
        passed=errors == 0 and attempts > 0 and (successes / attempts) >= threshold,
        detail=detail,
        error=errors > 0,
        attempts=attempts,
        successes=successes,
    )


def run_gate(base_url: str, model: str, props: dict, repeats: int = 3,
             threshold: float = 0.8) -> list[Check]:
    """Every check, judged by the same threshold verdict() applies.

    `threshold` is threaded through rather than fixed here, so --threshold moves
    the per-check pass mark and the overall verdict together instead of the two
    disagreeing about the same three attempts.
    """
    return [
        template_supports_tools(props),
        _repeat("single", check_single, base_url, model, repeats, threshold),
        _repeat("multi_turn", check_multi_turn, base_url, model, repeats, threshold),
        _repeat("irrelevance", check_irrelevance, base_url, model, repeats, threshold),
    ]


def verdict(checks: list[Check], threshold: float = 0.8) -> str:
    """pass | fail | inconclusive.

    A transport error is not a capability verdict. Reporting a timeout as a
    rejection would have deleted Granite on the strength of a slow server.
    A check only fails once its success rate drops below the threshold.
    """
    if any(c.error for c in checks):
        return "inconclusive"
    for c in checks:
        if c.attempts and (c.successes / c.attempts) < threshold:
            return "fail"
    return "pass"


def to_json(checks: list[Check]) -> list[dict]:
    return [asdict(c) for c in checks]
