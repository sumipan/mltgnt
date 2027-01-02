"""Direct tests for mltgnt.skill.command_tools: parsing, runs, shims, tool sets and loop."""

from __future__ import annotations

import subprocess
from pathlib import Path

import pytest

from mltgnt.config import SkillConfig, get_skill_config, set_skill_config
from mltgnt.exceptions import MltgntError
from mltgnt.skill.command_tools import (
    MAX_TOOL_ROUNDS,
    CommandTool,
    MultipleToolCalls,
    named_command_tools,
    run_tool,
    run_tool_loop,
    skill_command_tools,
    split_tool_call,
    tool_contract,
    write_command_shims,
)
from mltgnt.skill.models import SkillCommand, SkillMeta


@pytest.fixture(autouse=True)
def skill_config():
    saved = get_skill_config()
    set_skill_config(SkillConfig())
    yield
    set_skill_config(saved)


def fence(body: str) -> str:
    return f"```mltgnt-tool\n{body}\n```"


def make_skill(tmp_path: Path, name="demo", *, commands=(), requires=()) -> SkillMeta:
    skill_dir = tmp_path / name
    skill_dir.mkdir(exist_ok=True)
    path = skill_dir / "SKILL.md"
    path.write_text("body\n", encoding="utf-8")
    return SkillMeta(
        name=name,
        description="d",
        argument_hint="",
        model=None,
        path=path,
        commands=list(commands),
        requires=list(requires),
    )


def sh_tool(name: str, script: str, **kw) -> CommandTool:
    return CommandTool(name=name, argv=("sh", "-c", script, "sh"), **kw)


# 1. split_tool_call


def test_split_two_blocks_returns_multiple_calls():
    text = f"first\n{fence('{\"tool\": \"a\"}')}\nmiddle\n{fence('{\"tool\": \"b\"}')}\n"
    stripped, call = split_tool_call(text)
    assert call == MultipleToolCalls(bodies=('{"tool": "a"}', '{"tool": "b"}'))
    assert "mltgnt-tool" not in stripped
    assert "first" in stripped and "middle" in stripped


def test_tool_contract_says_one_block_per_reply():
    out = tool_contract({"t": sh_tool("t", "true")})
    assert (
        "Put at most one mltgnt-tool block in a reply; "
        "a reply with more blocks runs none of them."
    ) in out


def test_split_without_fence_returns_text_unchanged():
    assert split_tool_call("plain reply") == ("plain reply", None)


def test_split_non_json_body_returned_raw():
    stripped, call = split_tool_call(f"hi\n{fence('not json')}")
    assert call == "not json"
    assert stripped == "hi"


# 2. run_tool refusals


@pytest.mark.parametrize(
    ("call", "code"),
    [
        ("touch x", "COMMAND_TOOL_INVALID"),
        ({"args": []}, "COMMAND_TOOL_INVALID"),
        ({"tool": ""}, "COMMAND_TOOL_INVALID"),
        ({"tool": "t", "args": "x"}, "COMMAND_TOOL_INVALID"),
        ({"tool": "t", "args": ["a", 1]}, "COMMAND_TOOL_INVALID"),
        ({"tool": "nope"}, "COMMAND_TOOL_UNKNOWN"),
        ({"tool": "sub"}, "COMMAND_TOOL_SUBCOMMAND"),
        ({"tool": "sub", "args": ["other"]}, "COMMAND_TOOL_SUBCOMMAND"),
    ],
)
def test_run_tool_refusals_start_nothing(tmp_path, call, code):
    tools = {
        "t": sh_tool("t", "touch marker"),
        "sub": CommandTool(
            name="sub", argv=("sh", "-c", "touch marker"), subcommands=("ok",)
        ),
    }
    result = run_tool(call, tools, cwd=tmp_path)
    assert result.startswith("[ERROR]")
    assert code in result
    assert not (tmp_path / "marker").exists()


# 3. run_tool run


def test_run_tool_reports_exit_code_cwd_and_streams(tmp_path):
    tool = sh_tool("t", "pwd; echo out; echo err >&2; exit 3")
    result = run_tool({"tool": "t"}, {"t": tool}, cwd=tmp_path)
    assert "exit_code: 3" in result
    assert str(tmp_path) in result
    assert "out" in result
    assert "err" in result


def test_run_tool_start_failure_is_a_result(tmp_path):
    tool = CommandTool(name="t", argv=(str(tmp_path / "missing-program"),))
    result = run_tool({"tool": "t"}, {"t": tool}, cwd=tmp_path)
    assert "COMMAND_TOOL_START_FAILED" in result


def test_run_tool_caps_long_output(tmp_path):
    printed = 100000
    tool = sh_tool("t", f"head -c {printed} /dev/zero | tr '\\0' x")
    result = run_tool({"tool": "t"}, {"t": tool}, cwd=tmp_path)
    assert "exit_code: 0" in result
    assert 0 < len(result) < printed
    assert "[truncated: showed 8000 of 100000 characters]" in result


def test_run_tool_no_mark_at_cap(tmp_path):
    tool = sh_tool("t", "head -c 8000 /dev/zero | tr '\\0' x")
    result = run_tool({"tool": "t"}, {"t": tool}, cwd=tmp_path)
    assert "x" * 8000 in result
    assert "[truncated:" not in result


def test_run_tool_marks_each_cut_stream(tmp_path):
    tool = sh_tool(
        "t", "head -c 9000 /dev/zero | tr '\\0' x; head -c 12000 /dev/zero | tr '\\0' y >&2"
    )
    result = run_tool({"tool": "t"}, {"t": tool}, cwd=tmp_path)
    assert "[truncated: showed 8000 of 9000 characters]" in result
    assert "[truncated: showed 8000 of 12000 characters]" in result


# 4. timeout


def test_run_tool_timeout(tmp_path):
    tool = CommandTool(name="t", argv=("sh", "-c", "exec sleep 5"))
    result = run_tool({"tool": "t"}, {"t": tool}, cwd=tmp_path, timeout=0.3)
    assert "COMMAND_TOOL_TIMEOUT" in result


# 5. write_command_shims


def test_shims_are_executable_and_pass_args_in_cwd(tmp_path):
    work = tmp_path / "work"
    work.mkdir()
    elsewhere = tmp_path / "elsewhere"
    elsewhere.mkdir()
    bindir = tmp_path / "bin"
    tool = CommandTool(
        name="show", argv=("sh", "-c", 'pwd; for a in "$@"; do echo "$a"; done', "sh")
    )
    write_command_shims({"show": tool}, bindir, cwd=work)
    shim = bindir / "show"
    assert shim.is_file()
    args = ["a b", "it's \"q\""]
    proc = subprocess.run(
        [str(shim), *args], cwd=elsewhere, capture_output=True, text=True, check=True
    )
    lines = proc.stdout.splitlines()
    assert Path(lines[0]).resolve() == work.resolve()
    assert lines[1:] == args


# 6. named / skill command tools


def test_named_command_tools_only_registered_required(tmp_path):
    set_skill_config(SkillConfig(named_commands={"list-items": ("sh", "-c", "echo items")}))
    meta = make_skill(tmp_path, requires=["list-items", "not-registered"])
    tools = named_command_tools({"demo": meta}, None)
    assert tools == {
        "list-items": CommandTool(name="list-items", argv=("sh", "-c", "echo items"))
    }


def test_named_command_tools_persona_filter(tmp_path):
    set_skill_config(SkillConfig(named_commands={"list-items": ("sh", "-c", "echo items")}))
    meta = make_skill(tmp_path, requires=["list-items"])
    assert named_command_tools({"demo": meta}, {"other"}) == {}


def test_named_command_tools_empty_without_registered(tmp_path):
    meta = make_skill(tmp_path, requires=["list-items"])
    assert named_command_tools({"demo": meta}, None) == {}


def test_skill_command_tools_merges_own_and_named(tmp_path):
    set_skill_config(SkillConfig(named_commands={"list-items": ("sh", "-c", "echo items")}))
    cmd = SkillCommand(name="own", run=("echo", "hi"), subcommands=("go", "stop"))
    meta = make_skill(tmp_path, commands=[cmd], requires=["list-items"])
    tools = skill_command_tools({"demo": meta}, None)
    assert set(tools) == {"own", "list-items"}
    assert tools["own"].subcommands == ("go", "stop")
    assert tools["list-items"].argv == ("sh", "-c", "echo items")


def test_skill_command_tools_name_conflict(tmp_path):
    set_skill_config(SkillConfig(named_commands={"dup": ("sh", "-c", "echo x")}))
    cmd = SkillCommand(name="dup", run=("echo", "hi"))
    meta = make_skill(tmp_path, commands=[cmd], requires=["dup"])
    with pytest.raises(MltgntError) as exc:
        skill_command_tools({"demo": meta}, None)
    assert exc.value.code == "COMMAND_NAME_CONFLICT"


# 7. run_tool_loop


class ScriptedLLM:
    def __init__(self, replies):
        self.replies = list(replies)
        self.prompts: list[str] = []

    def __call__(self, prompt, round_no):
        self.prompts.append(prompt)
        return self.replies[min(len(self.prompts), len(self.replies)) - 1]


def test_loop_feeds_tool_output_to_next_prompt(tmp_path):
    tools = {"t": sh_tool("t", "echo unique-output-token")}
    llm = ScriptedLLM([(True, fence('{"tool": "t"}')), (True, "done")])
    assert run_tool_loop("task", tools, llm, cwd=tmp_path) == (True, "done")
    assert len(llm.prompts) == 2
    assert "unique-output-token" in llm.prompts[1]
    assert "unique-output-token" not in llm.prompts[0]


def test_loop_passes_llm_failure_through(tmp_path):
    llm = ScriptedLLM([(False, "boom")])
    assert run_tool_loop("task", {}, llm, cwd=tmp_path) == (False, "boom")
    assert len(llm.prompts) == 1


def test_loop_stops_after_max_rounds(tmp_path):
    tools = {"t": sh_tool("t", "echo hi")}
    llm = ScriptedLLM([(True, fence('{"tool": "t"}'))])
    ok, text = run_tool_loop("task", tools, llm, cwd=tmp_path)
    assert ok is False
    assert "COMMAND_TOOL_ROUNDS_EXCEEDED" in text
    assert len(llm.prompts) == MAX_TOOL_ROUNDS + 1


def _two_file_reply(tmp_path):
    return "\n".join(
        fence('{"tool": "t", "args": ["%s"]}' % (tmp_path / n)) for n in ("a", "b")
    )


def test_loop_refuses_reply_with_two_blocks(tmp_path):
    tools = {"t": sh_tool("t", 'touch "$1"')}
    llm = ScriptedLLM([(True, _two_file_reply(tmp_path)), (True, "done")])
    assert run_tool_loop("task", tools, llm, cwd=tmp_path) == (True, "done")
    assert not (tmp_path / "a").exists()
    assert not (tmp_path / "b").exists()
    assert "COMMAND_TOOL_MULTIPLE_CALLS" in llm.prompts[1]
    assert "found 2" in llm.prompts[1]


def test_loop_runs_single_block_after_refusal(tmp_path):
    tools = {"t": sh_tool("t", 'touch "$1"; echo made-token')}
    single = fence('{"tool": "t", "args": ["%s"]}' % (tmp_path / "a"))
    llm = ScriptedLLM(
        [(True, _two_file_reply(tmp_path)), (True, single), (True, "final")]
    )
    assert run_tool_loop("task", tools, llm, cwd=tmp_path) == (True, "final")
    assert (tmp_path / "a").exists()
    assert not (tmp_path / "b").exists()
    assert "made-token" in llm.prompts[2]


def test_loop_counts_refused_reply_as_a_round(tmp_path):
    tools = {"t": sh_tool("t", 'touch "$1"')}
    llm = ScriptedLLM([(True, _two_file_reply(tmp_path))])
    ok, text = run_tool_loop("task", tools, llm, cwd=tmp_path)
    assert (ok, text) == (False, "COMMAND_TOOL_ROUNDS_EXCEEDED")
    assert len(llm.prompts) == MAX_TOOL_ROUNDS + 1
    assert not (tmp_path / "a").exists()
    assert not (tmp_path / "b").exists()
