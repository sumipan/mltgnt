"""tests/agent/test_runner.py — AgentRunner acceptance tests (#287)"""
from mltgnt.agent import AgentRunner
from mltgnt.agent._runner import RetryConfig


# ---- helpers ----

def make_llm(responses: list):
    """llm_call mock that returns responses in order."""
    calls = iter(responses)

    def llm_call(prompt: str, *, tool_result: str | None = None) -> str | None:
        return next(calls)

    return llm_call


def make_executor(results: dict):
    """tool_executor mock keyed by tool_name."""
    def executor(tool_name: str, tool_args: dict) -> str:
        return results[tool_name]
    return executor


# ---- happy path ----

def test_terminal_tool_immediate():
    """#1: terminal tool returns immediately."""
    runner = AgentRunner(
        llm_call=make_llm(['{"tool": "slack_reply", "args": {"message": "hello"}}']),
        tool_executor=make_executor({}),
        terminal_tools=frozenset({"slack_reply"}),
    )
    result = runner.run("prompt")
    assert result is not None
    assert result.tool == "slack_reply"
    assert result.args == {"message": "hello"}


def test_json_in_code_block():
    """#3: JSON inside a code block is parsed correctly."""
    raw = '```json\n{"tool": "done", "args": {}}\n```'
    runner = AgentRunner(
        llm_call=make_llm([raw]),
        tool_executor=make_executor({}),
        terminal_tools=frozenset({"done"}),
    )
    result = runner.run("prompt")
    assert result is not None
    assert result.tool == "done"


def test_args_key_required():
    """v0.8.0: JSON without args key fails to parse."""
    runner = AgentRunner(
        llm_call=make_llm(['{"tool": "slack_reply", "message": "hi"}']),
        tool_executor=make_executor({}),
        terminal_tools=frozenset({"slack_reply"}),
    )
    assert runner.run("prompt") is None


# ---- error path ----

def test_llm_returns_none():
    """#5: LLM returns None → run() returns None."""
    runner = AgentRunner(
        llm_call=make_llm([None]),
        tool_executor=make_executor({}),
        terminal_tools=frozenset({"slack_reply"}),
    )
    assert runner.run("prompt") is None


def test_json_parse_failure():
    """#6: JSON parse failure → run() returns None."""
    runner = AgentRunner(
        llm_call=make_llm(["I don't know"]),
        tool_executor=make_executor({}),
        terminal_tools=frozenset({"slack_reply"}),
    )
    assert runner.run("prompt") is None


def test_retry_prompt_includes_parse_error_code():
    """AC5 (#9189): parse failure feedback is sent on the next LLM call."""
    calls = iter(['{"tool": "t"}', '{"tool": "done", "args": {}}'])
    prompts: list[str] = []

    def llm_call(prompt: str, *, tool_result: str | None = None) -> str | None:
        prompts.append(prompt)
        return next(calls)

    runner = AgentRunner(
        llm_call=llm_call,
        tool_executor=make_executor({}),
        terminal_tools=frozenset({"done"}),
        retry_config=RetryConfig(max_retries=1, base_delay_s=0.0, max_delay_s=0.0),
    )
    result = runner.run("base prompt")
    assert result is not None and result.tool == "done"
    assert len(prompts) == 2
    assert prompts[0] == "base prompt"
    assert prompts[1].startswith("base prompt\n\n")
    assert "[PARSE_ERROR] missing_tool_or_args" in prompts[1]


def test_retry_after_none_uses_original_prompt():
    """#9189: a retry after llm_call returned None sends the original prompt."""
    calls = iter(["no json here", None, '{"tool": "done", "args": {}}'])
    prompts: list[str] = []

    def llm_call(prompt: str, *, tool_result: str | None = None) -> str | None:
        prompts.append(prompt)
        return next(calls)

    runner = AgentRunner(
        llm_call=llm_call,
        tool_executor=make_executor({}),
        terminal_tools=frozenset({"done"}),
        retry_config=RetryConfig(max_retries=2, base_delay_s=0.0, max_delay_s=0.0),
    )
    result = runner.run("base prompt")
    assert result is not None and result.tool == "done"
    assert "[PARSE_ERROR] no_json" in prompts[1]
    assert prompts[2] == "base prompt"


def test_parse_failure_logs_debug_then_error(caplog):
    """Issue #10208 AC1: parse failure logs DEBUG then ERROR without raw body."""
    secret = "no json here"

    def llm_call(prompt: str, *, tool_result: str | None = None) -> str | None:
        return secret

    runner = AgentRunner(
        llm_call=llm_call,
        tool_executor=make_executor({}),
        terminal_tools=frozenset({"done"}),
        retry_config=RetryConfig(max_retries=1, base_delay_s=0.0, max_delay_s=0.0),
    )
    with caplog.at_level("DEBUG", logger="mltgnt"):
        assert runner.run("base prompt") is None
    parse_records = [
        r
        for r in caplog.records
        if r.name.startswith("mltgnt")
        and "failed to parse JSON response" in r.getMessage()
    ]
    assert len(parse_records) == 2
    assert parse_records[0].levelname == "DEBUG"
    assert parse_records[1].levelname == "ERROR"
    assert all("(no_json)" in r.getMessage() for r in parse_records)
    assert all(secret not in r.getMessage() for r in caplog.records)


def test_missing_tool_key():
    """#7: missing tool key → run() returns None."""
    runner = AgentRunner(
        llm_call=make_llm(['{"action": "reply"}']),
        tool_executor=make_executor({}),
        terminal_tools=frozenset({"slack_reply"}),
    )
    assert runner.run("prompt") is None


def test_max_iterations_exceeded():
    """#8: max_iterations exceeded (3 non-terminal tools) → run() returns None."""
    runner = AgentRunner(
        llm_call=make_llm([
            '{"tool": "search", "args": {"q": "a"}}',
            '{"tool": "search", "args": {"q": "b"}}',
            '{"tool": "search", "args": {"q": "c"}}',
        ]),
        tool_executor=make_executor({"search": "ok"}),
        terminal_tools=frozenset({"slack_reply"}),
        max_iterations=3,
    )
    assert runner.run("prompt") is None


def test_tool_executor_raises_exception():
    """#9: tool_executor raises → loop stops, run() returns None."""
    def failing_executor(tool_name: str, tool_args: dict) -> str:
        raise RuntimeError("network error")

    runner = AgentRunner(
        llm_call=make_llm(['{"tool": "search", "args": {"q": "x"}}']),
        tool_executor=failing_executor,
        terminal_tools=frozenset({"slack_reply"}),
    )
    assert runner.run("prompt") is None


# ---- import checks ----

def test_import():
    """#11: AgentRunner, AgentResult importable from mltgnt.agent."""
    from mltgnt.agent import AgentRunner  # noqa: F401


# ---- audit_writer ----

def test_audit_writer_not_called_for_terminal_tool():
    """AC-2: audit_writer not called for terminal-only tools."""
    calls = []
    runner = AgentRunner(
        llm_call=make_llm(['{"tool": "slack_reply", "args": {"message": "hi"}}']),
        tool_executor=make_executor({}),
        terminal_tools=frozenset({"slack_reply"}),
        audit_writer=lambda n, a, r: calls.append((n, a, r)),
    )
    runner.run("prompt")
    assert calls == []


def test_audit_writer_none_default_compat():
    """AC-3: audit_writer=None (default) keeps existing tests passing."""
    runner = AgentRunner(
        llm_call=make_llm([
            '{"tool": "search", "args": {"q": "x"}}',
            '{"tool": "slack_reply", "args": {"message": "y"}}',
        ]),
        tool_executor=make_executor({"search": "found: y"}),
        terminal_tools=frozenset({"slack_reply"}),
    )
    result = runner.run("prompt")
    assert result is not None
    assert result.tool == "slack_reply"


def test_audit_writer_exception_does_not_break_loop():
    """AC-4: audit_writer exceptions do not abort the loop."""
    def failing_writer(name, args, result):
        raise RuntimeError("audit write failed")

    runner = AgentRunner(
        llm_call=make_llm([
            '{"tool": "search", "args": {"q": "x"}}',
            '{"tool": "slack_reply", "args": {"message": "y"}}',
        ]),
        tool_executor=make_executor({"search": "found: y"}),
        terminal_tools=frozenset({"slack_reply"}),
        audit_writer=failing_writer,
    )
    result = runner.run("prompt")
    assert result is not None
    assert result.tool == "slack_reply"
