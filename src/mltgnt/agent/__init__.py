"""mltgnt.agent — generic agent loop + decision-layer skeleton (#3318).

Design: Issue #287 / #3318
"""
from mltgnt.agent._runner import (
    AgentResult,
    AgentRunner,
    LLMCaller,
    RetryConfig,
    ToolExecutor,
)
from mltgnt.agent.plan import build_plan_prompt, parse_plan
from mltgnt.agent.work_loop import (
    GhdagSkillRunner,
    SkillRunner,
    WorkLoopConfig,
    WorkLoopDeadline,
    is_plan_prompt,
    run_skill_contract,
    run_work_loop,
)

__all__ = [
    "AgentResult",
    "AgentRunner",
    "GhdagSkillRunner",
    "LLMCaller",
    "RetryConfig",
    "SkillRunner",
    "ToolExecutor",
    "WorkLoopConfig",
    "WorkLoopDeadline",
    "build_plan_prompt",
    "is_plan_prompt",
    "parse_plan",
    "run_skill_contract",
    "run_work_loop",
]
