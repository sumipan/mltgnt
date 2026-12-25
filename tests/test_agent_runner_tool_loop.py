"""AgentRunner: tool hand-off, parallel calls, parse retry and full_trace folding."""
from __future__ import annotations

import json
import threading

from mltgnt.agent import AgentRunner, RetryConfig

FINISH = json.dumps({"tool": "finish", "args": {"message": "ok"}})


def _call(tool: str, **args) -> str:
    return json.dumps({"tool": tool, "args": args})


class ScriptedLLM:
    """Return scripted replies in order and record each call."""

    def __init__(self, replies):
        self._replies = list(replies)
        self.calls: list[tuple[str, str | None]] = []

    def __call__(self, prompt, *, tool_result=None):
        self.calls.append((prompt, tool_result))
        return self._replies.pop(0)


def _runner(llm, executor, **kw):
    kw.setdefault("max_iterations", 10)
    return AgentRunner(
        llm_call=llm,
        tool_executor=executor,
        terminal_tools=frozenset({"finish"}),
        **kw,
    )


def test_tool_result_reaches_next_call():
    seen: list[tuple[str, dict]] = []

    def executor(name, args):
        seen.append((name, args))
        return "echoed!"

    llm = ScriptedLLM([_call("echo", text="hi"), FINISH])
    result = _runner(llm, executor).run("task")

    assert result is not None and result.tool == "finish"
    assert seen == [("echo", {"text": "hi"})]
    assert llm.calls[0][1] is None
    assert llm.calls[1][1] == "echoed!"
    assert result.tool_trace is not None and len(result.tool_trace) == 1


def test_parallel_calls_keep_request_order_and_isolate_errors():
    fast_done = threading.Event()
    called: list[str] = []

    def executor(name, args):
        called.append(name)
        if name == "slow":
            assert fast_done.wait(timeout=5)
            return "slow-result"
        if name == "fast":
            fast_done.set()
            return "fast-result"
        raise RuntimeError("bad")

    reply = json.dumps({"tools": [
        {"tool": "slow", "args": {}},
        {"tool": "fast", "args": {}},
        {"tool": "boom", "args": {}},
    ]})
    llm = ScriptedLLM([reply, FINISH])
    result = _runner(llm, executor).run("task")

    assert result is not None and result.tool == "finish"
    assert sorted(called) == ["boom", "fast", "slow"]
    assert llm.calls[1][1].splitlines() == [
        "slow: slow-result",
        "fast: fast-result",
        "boom: [ERROR] bad",
    ]


def test_parse_failure_is_retried_with_feedback():
    llm = ScriptedLLM(["no json here", FINISH])
    retry = RetryConfig(max_retries=2, base_delay_s=0, max_delay_s=0)
    result = _runner(llm, lambda n, a: "", retry_config=retry).run("task")

    assert result is not None and result.tool == "finish"
    assert len(llm.calls) == 2
    assert "[PARSE_ERROR]" not in llm.calls[0][0]
    assert "[PARSE_ERROR]" in llm.calls[1][0]


def test_unparseable_replies_exhaust_retries():
    retry = RetryConfig(max_retries=2, base_delay_s=0, max_delay_s=0)
    llm = ScriptedLLM(["nope"] * (retry.max_retries + 1))
    result = _runner(llm, lambda n, a: "", retry_config=retry).run("task")

    assert result is None
    assert len(llm.calls) == retry.max_retries + 1


def _two_step_replies():
    return [_call("t", n=1), _call("t", n=2), FINISH]


def _two_step_executor():
    bodies = {1: "A" * 300, 2: "B" * 300}
    return lambda name, args: bodies[args["n"]]


def test_full_trace_keeps_all_steps_when_budget_is_large():
    llm = ScriptedLLM(_two_step_replies())
    _runner(
        llm, _two_step_executor(), history_mode="full_trace", history_max_chars=100_000
    ).run("task")

    third = llm.calls[2][1]
    assert "## step 1:" in third and "## step 2:" in third
    assert "A" * 300 in third and "B" * 300 in third


def test_full_trace_folds_old_bodies_but_keeps_latest():
    llm = ScriptedLLM(_two_step_replies())
    _runner(
        llm, _two_step_executor(), history_mode="full_trace", history_max_chars=100
    ).run("task")

    third = llm.calls[2][1]
    assert "## step 1:" in third and "## step 2:" in third
    assert "A" * 300 not in third
    assert "[truncated 300 chars]" in third
    assert "B" * 300 in third
