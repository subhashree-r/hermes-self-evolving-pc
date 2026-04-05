"""Self-consistency rollout collector.

For each training task, run the agent k=4 times independently.
Keep only the rollouts that PASS the grader — these become SFT training data.
Rollouts that fail are kept separately for GRPO (used as negative examples).

This eliminates the teacher-model dependency entirely:
  - No Claude API
  - No local teacher (which caused accuracy collapse in auto-rl)
  - Training signal comes from the model's own successful executions

Schema of a collected rollout:
  {
    "task_id": str,
    "attempt": int,          # 0..k-1
    "passed": bool,
    "trajectory": list[dict],  # full message list (system+user+assistant+tool)
    "grade": {exit_code, output, elapsed_s},
    "elapsed_s": float,
  }
"""
from __future__ import annotations

import asyncio
import json
from pathlib import Path
from typing import Any

import yaml

from agent.loop import run_agent
from agent.vllm_client import VLLMClient
from benchmark.docker_runner import DockerRunner


def load_config() -> dict:
    cfg = yaml.safe_load(Path("configs/benchmark.yaml").read_text())
    return cfg["rollout"], cfg["docker"]


class RolloutCollector:
    """Runs k attempts per task and partitions into pass/fail rollouts."""

    def __init__(
        self,
        client: VLLMClient,
        runner: DockerRunner | None = None,
        k: int | None = None,
        model: str | None = None,
    ) -> None:
        rollout_cfg, docker_cfg = load_config()
        self.client = client
        self.runner = runner or DockerRunner()
        self.k = k or rollout_cfg["k"]
        self.model = model  # None → base model; pass adapter name for LoRA

    async def _run_one_attempt(
        self, task: dict, attempt: int, sem: asyncio.Semaphore
    ) -> dict:
        """Run a single attempt of a task inside its own container."""

        async def agent_fn(container, instruction):
            return await run_agent(
                container, instruction, self.client, model=self.model
            )

        result = await self.runner.run_task(task, agent_fn, sem)
        result["attempt"] = attempt
        return result

    async def collect_task(
        self, task: dict, sem: asyncio.Semaphore
    ) -> tuple[list[dict], list[dict]]:
        """
        Run k attempts for one task.
        Returns (successes, failures) — both are lists of rollout dicts.
        """
        coros = [self._run_one_attempt(task, i, sem) for i in range(self.k)]
        results = await asyncio.gather(*coros)

        successes = [r for r in results if r["passed"]]
        failures = [r for r in results if not r["passed"]]
        return successes, failures

    async def collect_all(
        self,
        tasks: list[dict],
        output_dir: str = "data/rollouts",
    ) -> dict[str, Any]:
        """
        Collect rollouts for all tasks.
        Returns summary: {total_tasks, total_successes, total_failures,
                          success_tasks, min_successes_met}
        Writes rollouts to output_dir/{task_id}.json
        """
        _, docker_cfg = load_config()
        rollout_cfg, _ = load_config()

        out = Path(output_dir)
        out.mkdir(parents=True, exist_ok=True)

        # Parallelism: docker_cfg["parallel_workers"] containers at a time
        # Each task runs k containers → effective load = k * parallel_workers
        # We bound total concurrent containers to parallel_workers
        sem = asyncio.Semaphore(docker_cfg["parallel_workers"])

        all_successes: list[dict] = []
        all_failures: list[dict] = []
        success_task_ids: list[str] = []

        print(f"Collecting rollouts: {len(tasks)} tasks × k={self.k}")
        coros = [self.collect_task(t, sem) for t in tasks]
        results = await asyncio.gather(*coros)

        for task, (successes, failures) in zip(tasks, results):
            tid = task["id"]
            all_successes.extend(successes)
            all_failures.extend(failures)
            if successes:
                success_task_ids.append(tid)

            # Save per-task rollouts
            rollout_file = out / f"{tid}.json"
            rollout_file.write_text(
                json.dumps(
                    {"task": task, "successes": successes, "failures": failures},
                    indent=2,
                )
            )

            status = f"✓ {len(successes)}/{self.k}" if successes else f"✗ 0/{self.k}"
            print(f"  [{status}] {tid}")

        min_required = rollout_cfg["min_successes"]
        total_successes = len(all_successes)
        print(
            f"\nRollout summary: {total_successes} successes across "
            f"{len(success_task_ids)} tasks "
            f"(need ≥ {min_required})"
        )

        return {
            "total_tasks": len(tasks),
            "total_successes": total_successes,
            "total_failures": len(all_failures),
            "success_task_ids": success_task_ids,
            "min_successes_met": total_successes >= min_required,
            "successes": all_successes,
            "failures": all_failures,
        }

    @staticmethod
    def load_rollouts(rollout_dir: str = "data/rollouts") -> dict[str, Any]:
        """Load previously collected rollouts from disk."""
        out = Path(rollout_dir)
        successes, failures = [], []
        for f in sorted(out.glob("*.json")):
            data = json.loads(f.read_text())
            successes.extend(data.get("successes", []))
            failures.extend(data.get("failures", []))
        return {"successes": successes, "failures": failures}
