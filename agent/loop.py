"""ReAct loop using text-based tool parsing.

Instead of OpenAI function-calling (requires --enable-auto-tool-choice),
we use a simple XML-tag format that works with any model out of the box:

  Model outputs:  <bash>command</bash>
  We execute and append:  <observation>output</observation>
  Model outputs final answer when done (no bash tags).

This is robust, easy to parse, and produces clean SFT training data.
"""
from __future__ import annotations

import re
from pathlib import Path
from typing import Any

import yaml


SYSTEM_PROMPT = """You are an expert software engineer working inside a Linux terminal.
You can run bash commands by wrapping them in <bash> tags like this:

<bash>
echo "hello world"
ls /app/
</bash>

After each command I will show you the output inside <observation> tags.
Keep running commands until the task is complete, then write your final answer.

Rules:
- Always verify your solution by running the relevant check or test
- Use one <bash> block per turn
- When finished, state your conclusion clearly without any bash tags
"""


def _extract_bash(text: str) -> str | None:
    """Extract command from first <bash>...</bash> block."""
    m = re.search(r"<bash>\s*(.*?)\s*</bash>", text, re.DOTALL)
    return m.group(1).strip() if m else None


def _has_bash(text: str) -> bool:
    return bool(re.search(r"<bash>", text))


def _format_observation(output: str, exit_code: int, timed_out: bool) -> str:
    status = "TIMEOUT" if timed_out else f"exit={exit_code}"
    if len(output) > 3000:
        output = output[:1400] + f"\n...[{len(output)-2800} chars omitted]...\n" + output[-1400:]
    return f"<observation status={status!r}>\n{output}\n</observation>"


def load_benchmark_config() -> dict:
    return yaml.safe_load(Path("configs/benchmark.yaml").read_text())["docker"]


class ReactLoop:
    """Text-based ReAct loop — no function calling required."""

    def __init__(self, client, max_turns: int | None = None, model: str | None = None):
        self.client = client
        cfg = load_benchmark_config()
        self.max_turns = max_turns or cfg["max_turns"]
        self.model = model

    async def run(self, container, instruction: str) -> list[dict]:
        messages: list[dict] = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": instruction},
        ]
        trajectory = list(messages)

        for turn in range(self.max_turns):
            response = await self.client.chat(
                messages=messages,
                model=self.model,
                temperature=0.7,
                max_tokens=2048,
                # Disable Qwen3 thinking mode: faster inference, smaller context
                extra={"chat_template_kwargs": {"enable_thinking": False}},
            )

            assistant_text = response["choices"][0]["message"]["content"] or ""
            # Strip Qwen3 thinking tags if present
            assistant_text = re.sub(r"<think>.*?</think>", "", assistant_text, flags=re.DOTALL).strip()

            assistant_msg = {"role": "assistant", "content": assistant_text}
            messages.append(assistant_msg)
            trajectory.append(assistant_msg)

            command = _extract_bash(assistant_text)
            if command is None:
                # No bash tag — model is done
                break

            # Execute the command
            result = await container.exec_bash(command)
            obs = _format_observation(result.output, result.exit_code, result.timed_out)
            obs_msg = {"role": "user", "content": obs}
            messages.append(obs_msg)
            trajectory.append(obs_msg)

        return trajectory


async def run_agent(
    container,
    instruction: str,
    client,
    model: str | None = None,
    max_turns: int | None = None,
) -> list[dict]:
    loop = ReactLoop(client=client, max_turns=max_turns, model=model)
    return await loop.run(container, instruction)
