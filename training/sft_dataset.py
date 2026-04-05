"""Format collected rollouts into SFT training datasets.

Unsloth's SFT trainer expects a HuggingFace Dataset with a "conversations"
column (list of {role, content} dicts) or a "text" column with already-
formatted chat strings.

We use the "conversations" format so Unsloth can apply the chat template
itself (handles Qwen3 template correctly).

Input: successful rollouts from rollout_collector.py
Output: HuggingFace Dataset ready for GRPOTrainer / SFTTrainer

Each training example = one successful trajectory (system + user + turns).
We deduplicate by (task_id, trajectory_hash) to avoid exact duplicates
when k>1 produces multiple identical solutions.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

from datasets import Dataset


def _trajectory_to_conversations(trajectory: list[dict]) -> list[dict]:
    """
    Convert a raw trajectory (message list) to conversation format.

    Filters out tool result messages with role="tool" — the model only sees
    tool call + observation inline in the assistant message for SFT purposes.
    We keep the full sequence since Unsloth handles multi-turn fine.
    """
    conversations = []
    for msg in trajectory:
        role = msg.get("role", "")
        if role == "system":
            conversations.append({"role": "system", "content": msg["content"]})
        elif role == "user":
            conversations.append({"role": "user", "content": msg["content"]})
        elif role == "assistant":
            # May contain tool_calls — stringify them into content if needed
            content = msg.get("content") or ""
            tool_calls = msg.get("tool_calls", [])
            if tool_calls and not content:
                # Represent tool calls as text (model learns to output them)
                tc_strs = []
                for tc in tool_calls:
                    fn = tc["function"]
                    tc_strs.append(f"<tool_call>{fn['name']}({fn['arguments']})</tool_call>")
                content = "\n".join(tc_strs)
            if content:
                conversations.append({"role": "assistant", "content": content})
        elif role == "tool":
            # Tool observations go as user messages in SFT context
            # (model learns: after tool call, this is what you receive)
            conversations.append({"role": "user", "content": msg.get("content", "")})
    return conversations


def _hash_trajectory(trajectory: list[dict]) -> str:
    raw = json.dumps(trajectory, sort_keys=True)
    return hashlib.md5(raw.encode()).hexdigest()[:12]


def build_sft_dataset(
    rollouts: list[dict],
    max_seq_length: int = 4096,
) -> Dataset:
    """
    Build SFT dataset from a list of successful rollout dicts.

    Each rollout dict has keys: task_id, trajectory, passed, ...
    Only passed=True rollouts should be passed here.
    """
    seen: set[str] = set()
    records: list[dict[str, Any]] = []

    for rollout in rollouts:
        if not rollout.get("passed", False):
            continue

        trajectory = rollout["trajectory"]
        h = _hash_trajectory(trajectory)
        dedup_key = f"{rollout['task_id']}_{h}"
        if dedup_key in seen:
            continue
        seen.add(dedup_key)

        conversations = _trajectory_to_conversations(trajectory)
        if len(conversations) < 3:
            # Skip degenerate (just system + user with no answer)
            continue

        records.append({
            "task_id": rollout["task_id"],
            "conversations": conversations,
            "num_turns": len(conversations),
        })

    print(f"SFT dataset: {len(records)} unique trajectories from {len(rollouts)} rollouts")
    return Dataset.from_list(records)


def build_grpo_dataset(
    successes: list[dict],
    failures: list[dict],
    max_per_task: int = 2,
) -> Dataset:
    """
    Build GRPO dataset pairing successful and failed trajectories.

    For GRPO we need (prompt, completions, rewards) groups.
    Each group = same task, multiple attempts with binary rewards (1.0 / 0.0).

    Format: one row per task with columns:
      - prompt: list[dict]  (system + user messages only)
      - completions: list[str]  (agent final answers)
      - rewards: list[float]  (1.0 for pass, 0.0 for fail)
    """
    from collections import defaultdict

    by_task: dict[str, dict[str, list]] = defaultdict(lambda: {"pass": [], "fail": []})

    for r in successes:
        by_task[r["task_id"]]["pass"].append(r)
    for r in failures:
        by_task[r["task_id"]]["fail"].append(r)

    records = []
    for task_id, groups in by_task.items():
        passes = groups["pass"][:max_per_task]
        fails = groups["fail"][:max_per_task]
        all_rollouts = [(r, 1.0) for r in passes] + [(r, 0.0) for r in fails]
        if not all_rollouts:
            continue

        # Extract prompt (system + first user message)
        sample_traj = all_rollouts[0][0]["trajectory"]
        prompt = [m for m in sample_traj if m["role"] in ("system", "user")][:2]

        completions, rewards = [], []
        for rollout, reward in all_rollouts:
            # Final assistant message text
            traj = rollout["trajectory"]
            final_assistant = next(
                (m["content"] for m in reversed(traj) if m.get("role") == "assistant" and m.get("content")),
                "",
            )
            completions.append(final_assistant)
            rewards.append(reward)

        records.append({
            "task_id": task_id,
            "prompt": prompt,
            "completions": completions,
            "rewards": rewards,
        })

    print(f"GRPO dataset: {len(records)} task groups")
    return Dataset.from_list(records)


def save_dataset(dataset: Dataset, path: str) -> None:
    dataset.save_to_disk(path)
    print(f"Dataset saved → {path} ({len(dataset)} examples)")


def load_dataset_from_disk(path: str) -> Dataset:
    from datasets import load_from_disk
    return load_from_disk(path)
