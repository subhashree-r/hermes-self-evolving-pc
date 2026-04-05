"""Bash execution tool — wraps DockerContainer.exec_bash for the ReAct loop.

The ReAct loop calls tools by name. This module defines the `bash` tool
that the model uses to run shell commands inside the task container.

Tool schema (OpenAI function-calling format):
  name: bash
  description: Run a bash command inside the task environment
  parameters:
    command (str): The shell command to execute
    timeout (int, optional): Override timeout in seconds

The tool returns a compact observation string that is appended to the
conversation as a "tool" role message.
"""
from __future__ import annotations

from typing import Any

BASH_TOOL_SCHEMA = {
    "type": "function",
    "function": {
        "name": "bash",
        "description": (
            "Execute a bash command in the task's Docker environment. "
            "Use this to explore files, write code, run scripts, install packages, "
            "or verify your solution. The working directory persists between calls."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "command": {
                    "type": "string",
                    "description": "The bash command to run.",
                },
                "timeout": {
                    "type": "integer",
                    "description": "Max seconds to wait. Default: 60.",
                    "default": 60,
                },
            },
            "required": ["command"],
        },
    },
}


def format_observation(exit_code: int, output: str, timed_out: bool) -> str:
    """Format exec result into a compact observation for the context window."""
    status = "TIMEOUT" if timed_out else f"exit={exit_code}"
    # Cap at 3000 chars to avoid blowing the context window
    if len(output) > 3000:
        half = 1400
        output = output[:half] + f"\n... [{len(output) - 2*half} chars truncated] ...\n" + output[-half:]
    return f"<observation status={status!r}>\n{output}\n</observation>"


async def call_bash_tool(
    container,  # benchmark.docker_runner.TaskContainer
    arguments: dict[str, Any],
) -> str:
    """Execute a bash command and return formatted observation string."""
    command = arguments.get("command", "")
    timeout = arguments.get("timeout", 60)

    if not command.strip():
        return format_observation(1, "(empty command)", False)

    result = await container.exec_bash(command, timeout_s=timeout)
    return format_observation(result.exit_code, result.output, result.timed_out)


# Registry of all available tools (extend here to add more)
TOOL_REGISTRY: dict[str, Any] = {
    "bash": {
        "schema": BASH_TOOL_SCHEMA,
        "fn": call_bash_tool,
    },
}

ALL_TOOL_SCHEMAS = [v["schema"] for v in TOOL_REGISTRY.values()]
