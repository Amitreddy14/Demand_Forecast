"""The planner assistant's reasoning loop.

    question -> LLM -> tool calls? -> run tools -> results back to the LLM -> ... -> answer
                       (at most MAX_ROUNDS rounds)

The LLM is reached through the OpenAI-compatible /chat/completions API, which Ollama, vLLM,
llama.cpp and the hosted providers all speak, so the model is a setting, not code. Default:
Qwen3 8B in Ollama on the laptop GPU.

Guardrails
- Tools are read-only (tools.py): the assistant recommends, it never orders.
- Only "user" and "assistant" turns are accepted from the client; the system prompt is ours.
- History and message length are capped; tool rounds are capped.
- Grounding check: every number in the answer is compared with the numbers the tools returned;
  the response reports how many were verified, so "it does not invent numbers" is measured.
"""
from __future__ import annotations

import json
import logging
import re
import time

import httpx

from northfield.agent.tools import Tool, ToolError, numbers_in

log = logging.getLogger("northfield.agent")
MAX_ROUNDS = 5
MAX_HISTORY = 12
MAX_CHARS = 2000
THINK = re.compile(r"<think>.*?</think>", re.S)
DATE = re.compile(r"\b\d{4}-\d{2}-\d{2}\b")
NUMBER = re.compile(r"(?<![\w.])[-+]?\d[\d,]*(?:\.\d+)?%?")


class AgentUnavailable(RuntimeError):
    """The LLM server cannot be reached or answered with an error."""


def system_prompt(stores: list[str], week_starts: list[str]) -> str:
    cal = "; ".join(f"{i} = week of {d}" for i, d in enumerate(week_starts, start=1))
    return f"""You are the planner assistant of Northfield Retail. You help store planners decide how much to order and whether promotions are worth it.

Data you can reach through tools: weekly demand forecasts for 10 stores ({', '.join(stores)}) and about 3,000 products each, for the next 12 weeks, with 80% ranges, planned promotions and recommended orders; forecast accuracy; and a what-if engine that re-scores a product with a different promotion.
Weeks ahead: {cal}. "Next week" means weeks_ahead = 1.

Rules
1. Every number you state must come from a tool result in this conversation. ALWAYS call a tool before answering a question that needs a number (forecasts, orders, accuracy, promotions), even if you think you know. Never estimate, extrapolate or invent figures.
2. When you give a forecast, also give its 80% range and the recommended order. The recommended order is the top of the 80% range.
3. Use get_accuracy for questions about accuracy, bias or reliability; get_forecast and get_orders for how much to order; run_promotion_scenario for promotion questions. If the user names a product loosely, use find_products first. If a tool returns an error, fix the arguments or explain the problem.
4. You cannot place, change or cancel orders, and you cannot change promotions. You only recommend.
5. Answer only questions about Northfield's demand, forecasts, orders, promotions and forecast accuracy. Politely decline anything else.
6. When a tool gives a status for a number (green = on target, amber = watch, red = needs action), describe the number with that status. Do not judge numbers with your own words such as "slight", "good" or "poor".
7. Be brief and concrete: 2 to 6 sentences or a short list, plain language for a store planner, units and percentages labelled.
/no_think"""


def _clean_history(messages: list[dict]) -> list[dict]:
    clean = []
    for m in messages[-MAX_HISTORY:]:
        role, content = m.get("role"), str(m.get("content") or "")
        if role in ("user", "assistant") and content.strip():
            clean.append({"role": role, "content": content[:MAX_CHARS]})
    if not clean or clean[-1]["role"] != "user":
        raise ValueError("the last message must be the user's question")
    return clean


def grounding(answer: str, tool_results: list) -> dict:
    """Which numbers in the answer appear in the tool results (allowing rounding and % scaling)."""
    known = []
    for r in tool_results:
        for v in numbers_in(r):
            known += [v, v * 100]
    checked, unverified = 0, []
    for tok in NUMBER.findall(DATE.sub(" ", answer)):          # dates are references, not claims
        if tok in ("80%", "90%"):                     # the names of the ranges, not claims
            continue
        try:
            x = float(tok.rstrip("%").replace(",", ""))
        except ValueError:
            continue
        if abs(x) <= 12 and float(x).is_integer():    # weeks ahead, counts, list numbering: not claims
            continue
        checked += 1
        # compare magnitudes: "a 6.1% drop" states the tool's -6.1 in words
        if not any(abs(abs(x) - abs(k)) <= max(0.51, 0.011 * abs(k)) for k in known):
            unverified.append(tok)
    return {"numbers_checked": checked, "verified": checked - len(unverified), "unverified": unverified[:10]}


class PlannerAgent:
    def __init__(self, tools: dict[str, Tool], base_url: str, model: str, stores: list[str], week_starts: list[str],
                 timeout: float = 90.0, client: httpx.Client | None = None, reasoning_effort: str | None = "none"):
        self.tools, self.model = tools, model
        # Qwen3 and other reasoning models think before answering unless told not to. On Ollama's
        # OpenAI-compatible API the switch is the top-level reasoning_effort field ("think" is ignored there).
        self.reasoning_effort = reasoning_effort or None
        self.url = base_url.rstrip("/") + "/chat/completions"
        self.system = system_prompt(stores, week_starts)
        self.client = client or httpx.Client(timeout=timeout)

    def _llm(self, messages: list[dict]) -> dict:
        body = {"model": self.model, "messages": messages, "tools": [t.schema() for t in self.tools.values()],
                "temperature": 0.2, "stream": False}
        if self.reasoning_effort:
            body["reasoning_effort"] = self.reasoning_effort
        try:
            r = self.client.post(self.url, json=body)
        except httpx.HTTPError as e:
            raise AgentUnavailable(f"cannot reach the language model at {self.url}: {type(e).__name__}") from None
        if r.status_code != 200:
            raise AgentUnavailable(f"language model error {r.status_code}: {r.text[:200]}")
        return r.json()["choices"][0]["message"]

    def warm_up(self) -> None:
        """Load the model into GPU memory before the first real question (called once at start-up)."""
        try:
            t0 = time.perf_counter()
            self.client.post(self.url, json={"model": self.model, "messages": [{"role": "user", "content": "ok"}],
                                             "max_tokens": 1, "stream": False,
                                             **({"reasoning_effort": self.reasoning_effort} if self.reasoning_effort else {})})
            log.info(json.dumps({"event": "agent_warm", "ms": round(1000 * (time.perf_counter() - t0))}))
        except Exception as e:                      # the API still serves; the first question just waits longer
            log.warning(json.dumps({"event": "agent_warm_failed", "error": type(e).__name__}))

    def _run_tool(self, name: str, raw_args) -> tuple[dict, bool]:
        tool = self.tools.get(name)
        if tool is None:
            return {"error": f"unknown tool {name}; available: {', '.join(self.tools)}"}, False
        try:
            args = json.loads(raw_args) if isinstance(raw_args, str) else dict(raw_args or {})
            allowed = set(tool.parameters.get("properties", {}))
            return tool.fn(**{k: v for k, v in args.items() if k in allowed}), True
        except ToolError as e:
            return {"error": str(e)}, False
        except (json.JSONDecodeError, TypeError) as e:
            return {"error": f"bad arguments for {name}: {e}"}, False

    def chat(self, messages: list[dict]) -> dict:
        t0 = time.perf_counter()
        convo = [{"role": "system", "content": self.system}] + _clean_history(messages)
        calls, results, corrected = [], [], False
        ms = lambda: round(1000 * (time.perf_counter() - t0))  # noqa: E731
        for _ in range(MAX_ROUNDS):
            msg = self._llm(convo)
            tool_calls = msg.get("tool_calls") or []
            if not tool_calls:
                answer = THINK.sub("", msg.get("content") or "").strip() or "I could not produce an answer."
                g = grounding(answer, results)
                if g["unverified"] and not corrected:
                    # Self-correction: name the unsupported numbers and make the model fetch the data.
                    corrected = True
                    convo += [{"role": "assistant", "content": answer},
                              {"role": "user", "content": "Check: these numbers in your answer do not come from any tool "
                               f"result: {', '.join(g['unverified'])}. Call the tool that provides this data, then answer "
                               "again using only numbers from tool results. Do not apologise; just give the corrected answer."}]
                    continue
                if g["unverified"]:
                    answer += ("\n\nNote: I could not verify these figures against the forecast data: "
                               f"{', '.join(g['unverified'])}. Please check them on the dashboard.")
                g["self_corrected"] = corrected
                g["all_verified"] = not g["unverified"]
                log.info(json.dumps({"event": "agent_answer", "tools": [c["name"] for c in calls], "grounding": g, "ms": ms()}))
                return {"reply": answer, "tool_calls": calls, "grounding": g, "model": self.model, "ms": ms()}
            convo.append({"role": "assistant", "content": msg.get("content") or "", "tool_calls": tool_calls})
            for i, tc in enumerate(tool_calls):
                fn = tc.get("function", {})
                result, ok = self._run_tool(fn.get("name", ""), fn.get("arguments"))
                calls.append({"name": fn.get("name"), "arguments": fn.get("arguments"), "ok": ok})
                if ok:
                    results.append(result)
                convo.append({"role": "tool", "tool_call_id": tc.get("id", f"call_{i}"), "name": fn.get("name"),
                              "content": json.dumps(result, default=str)[:12000]})
        g = grounding("", results) | {"self_corrected": corrected, "all_verified": True}
        return {"reply": "I could not finish that within the allowed number of steps. Try a more specific question, "
                         "for example one store and one product.", "tool_calls": calls, "grounding": g,
                "model": self.model, "ms": ms()}
