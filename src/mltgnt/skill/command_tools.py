"""Skill command declarations as LLM-invoked tools (Issue #10540)."""
from __future__ import annotations

import json
import re
import shlex
import stat
import subprocess
from collections.abc import Callable, Collection, Mapping
from dataclasses import dataclass
from pathlib import Path

from mltgnt.config import get_skill_config
from mltgnt.exceptions import MltgntError
from mltgnt.skill.declarations import resolve_run_argv
from mltgnt.skill.models import SkillMeta

_OUTPUT_CAP = 8000
_TRUNCATION_MARK = "[truncated: showed {cap} of {total} characters]"
MAX_TOOL_ROUNDS = 4
_FENCED_TOOL_RE = re.compile(r"```mltgnt-tool\s*(.*?)\s*```", re.DOTALL)


@dataclass(frozen=True)
class MultipleToolCalls:
    """A reply that held two or more ``mltgnt-tool`` blocks (none of them runs)."""

    bodies: tuple[str, ...]


@dataclass(frozen=True)
class CommandTool:
    name: str
    argv: tuple[str, ...]
    subcommands: tuple[str, ...] = ()


def named_command_tools(
    skills: Mapping[str, SkillMeta],
    persona_skills: Collection[str] | None,
) -> dict[str, CommandTool]:
    """Map registered host command names required by *skills* to ``CommandTool``s."""
    registered = get_skill_config().named_commands
    if not registered:
        return {}
    tools: dict[str, CommandTool] = {}
    for skill_name, meta in skills.items():
        if persona_skills is not None and skill_name not in persona_skills:
            continue
        for req in meta.requires:
            argv = registered.get(req)
            if argv is not None:
                tools[req] = CommandTool(name=req, argv=argv)
    return tools


def write_command_shims(
    tools: Mapping[str, CommandTool],
    directory: Path,
    *,
    cwd: Path | None,
) -> None:
    """Write executable POSIX sh wrappers that ``exec`` each tool's argv."""
    directory.mkdir(parents=True, exist_ok=True)
    for name, tool in tools.items():
        shim = directory / name
        lines = ["#!/bin/sh"]
        if cwd is not None:
            lines.append(f"cd {shlex.quote(str(cwd))} || exit 127")
        argv_part = " ".join(shlex.quote(part) for part in tool.argv)
        lines.append(f'exec {argv_part} "$@"')
        shim.write_text("\n".join(lines) + "\n", encoding="utf-8")
        mode = shim.stat().st_mode
        shim.chmod(mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)


def skill_command_tools(
    skills: Mapping[str, SkillMeta],
    persona_skills: Collection[str] | None,
) -> dict[str, CommandTool]:
    """Map command names to resolved tools for the given skill set."""
    tools: dict[str, CommandTool] = {}
    for skill_name, meta in skills.items():
        if persona_skills is not None and skill_name not in persona_skills:
            continue
        skill_dir = meta.path.parent
        for cmd in meta.commands:
            argv = tuple(resolve_run_argv(cmd.run, skill_dir))
            tools[cmd.name] = CommandTool(
                name=cmd.name,
                argv=argv,
                subcommands=cmd.subcommands,
            )
    for name, tool in named_command_tools(skills, persona_skills).items():
        if name in tools:
            raise MltgntError(
                f"command name {name!r} is declared by a skill and registered as a named command",
                code="COMMAND_NAME_CONFLICT",
            )
        tools[name] = tool
    return tools


def tool_contract(tools: Mapping[str, CommandTool]) -> str:
    """English tool instructions for the LLM (no host paths)."""
    if not tools:
        return ""
    lines = [
        "You may invoke host commands via a fenced block at the end of your reply:",
        "",
        "```mltgnt-tool",
        '{"tool": "<name>", "args": ["<arg>", ...]}',
        "```",
        "",
        "Put at most one mltgnt-tool block in a reply; a reply with more blocks runs none of them.",
        "",
        "Available tools:",
    ]
    for name in sorted(tools):
        tool = tools[name]
        if tool.subcommands:
            subs = ", ".join(tool.subcommands)
            lines.append(
                f"- {name}: first arg must be one of: {subs}; further args are passed through."
            )
        else:
            lines.append(f"- {name}: pass arguments as a list of strings.")
    return "\n".join(lines)


def split_tool_call(text: str) -> tuple[str, object | None]:
    """Strip the ``mltgnt-tool`` fence and parse its body.

    With no fence the text is returned unchanged with ``None``. With one fence
    the parsed JSON (or the raw body when it is not JSON) is returned. With two
    or more fences every fence is removed and a ``MultipleToolCalls`` holding
    the stripped bodies in reply order is returned.
    """
    matches = list(_FENCED_TOOL_RE.finditer(text))
    if not matches:
        return text, None
    stripped = _FENCED_TOOL_RE.sub("", text) if len(matches) > 1 else (
        text[: matches[0].start()] + text[matches[0].end() :]
    )
    if len(matches) > 1:
        return stripped.strip(), MultipleToolCalls(
            bodies=tuple(m.group(1).strip() for m in matches)
        )
    body = matches[0].group(1).strip()
    try:
        return stripped.strip(), json.loads(body)
    except json.JSONDecodeError:
        return stripped.strip(), body


def _truncate_stream(chunk: str) -> str:
    if len(chunk) <= _OUTPUT_CAP:
        return chunk
    mark = _TRUNCATION_MARK.format(cap=_OUTPUT_CAP, total=len(chunk))
    return f"{chunk[:_OUTPUT_CAP]}\n{mark}"


def run_tool(
    call: object,
    tools: Mapping[str, CommandTool],
    *,
    cwd: Path,
    timeout: float = 60.0,
) -> str:
    """Validate *call*, run the matching command, return a result string."""
    if isinstance(call, MultipleToolCalls):
        return (
            "[ERROR] COMMAND_TOOL_MULTIPLE_CALLS: one reply may hold only one "
            f"mltgnt-tool call; found {len(call.bodies)}; none of them ran. "
            "Send the calls again, one per reply."
        )
    if not isinstance(call, dict):
        return "[ERROR] COMMAND_TOOL_INVALID: call must be a JSON object"

    tool_name = call.get("tool")
    if not isinstance(tool_name, str) or not tool_name:
        return "[ERROR] COMMAND_TOOL_INVALID: tool must be a non-empty string"

    if "args" not in call:
        args: list[str] = []
    else:
        raw_args = call["args"]
        if raw_args is None:
            args = []
        elif not isinstance(raw_args, list) or not all(isinstance(a, str) for a in raw_args):
            return "[ERROR] COMMAND_TOOL_INVALID: args must be a list of strings"
        else:
            args = list(raw_args)

    tool = tools.get(tool_name)
    if tool is None:
        return f"[ERROR] COMMAND_TOOL_UNKNOWN: {tool_name}"

    if tool.subcommands and (not args or args[0] not in tool.subcommands):
        allowed = ", ".join(tool.subcommands)
        return (
            "[ERROR] COMMAND_TOOL_SUBCOMMAND: "
            f"first arg must be one of: {allowed}"
        )

    try:
        completed = subprocess.run(
            [*tool.argv, *args],
            cwd=cwd,
            stdin=subprocess.DEVNULL,
            capture_output=True,
            encoding="utf-8",
            errors="replace",
            timeout=timeout,
        )
    except subprocess.TimeoutExpired:
        return f"[ERROR] COMMAND_TOOL_TIMEOUT: exceeded {timeout}s"
    except ValueError as exc:
        return f"[ERROR] COMMAND_TOOL_INVALID: {exc}"
    except OSError as exc:
        return f"[ERROR] COMMAND_TOOL_START_FAILED: {exc}"

    stdout = _truncate_stream(completed.stdout or "")
    stderr = _truncate_stream(completed.stderr or "")
    return (
        f"exit_code: {completed.returncode}\n"
        f"stdout:\n{stdout}\n"
        f"stderr:\n{stderr}"
    )


def tool_call_appendix(call: object, result: str) -> str:
    if isinstance(call, MultipleToolCalls):
        fences = "\n".join(f"```mltgnt-tool\n{b}\n```" for b in call.bodies)
    else:
        body = call if isinstance(call, str) else json.dumps(call, ensure_ascii=False)
        fences = f"```mltgnt-tool\n{body}\n```"
    return (
        "\n\n[command tool call]\n"
        f"{fences}\n\n"
        f"[command tool result]\n{result}"
    )


def run_tool_loop(
    prompt: str,
    tools: Mapping[str, CommandTool],
    call_llm: Callable[[str, int], tuple[bool, str]],
    *,
    cwd: Path,
) -> tuple[bool, str]:
    working_prompt = prompt
    contract = tool_contract(tools)
    if contract:
        working_prompt = f"{prompt}\n\n{contract}"

    tools_run = 0
    llm_round = 0

    while True:
        llm_round += 1
        ok, content = call_llm(working_prompt, llm_round)
        if not ok:
            return ok, content

        stripped, call = split_tool_call(content)
        if call is None:
            return ok, stripped

        if tools_run >= MAX_TOOL_ROUNDS:
            return False, "COMMAND_TOOL_ROUNDS_EXCEEDED"

        result = run_tool(call, tools, cwd=cwd)
        tools_run += 1
        working_prompt = working_prompt + tool_call_appendix(call, result)
