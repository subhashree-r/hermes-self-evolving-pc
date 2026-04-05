"""Main orchestrator — drives the self-improvement cycle.

Cycle N:
  1. Eval   → run eval tasks with current model, compute pass rate
  2. Rollout → run train tasks k=4 times, collect successes
  3. Train  → SFT (Phase 1) + GRPO (Phase 2) with Unsloth
  4. Eval   → re-run eval tasks with new adapter, compare

Repeat up to max_cycles or until improvement < stop_delta_pp.

Metrics are appended to data/metrics.jsonl after each cycle.
The dashboard reads this file for real-time display.

Usage:
  python orchestrator.py baseline      # eval only, no training
  python orchestrator.py cycle         # one full cycle
  python orchestrator.py run           # run all cycles until convergence
"""
from __future__ import annotations

import asyncio
import json
import time
from pathlib import Path
from typing import Any

import typer
import yaml

app = typer.Typer(pretty_exceptions_enable=False)


# ------------------------------------------------------------------ #
# Config helpers                                                        #
# ------------------------------------------------------------------ #

def _cfg() -> dict:
    return {
        "benchmark": yaml.safe_load(Path("configs/benchmark.yaml").read_text()),
        "training": yaml.safe_load(Path("configs/training.yaml").read_text()),
        "model": yaml.safe_load(Path("configs/model.yaml").read_text()),
    }


# ------------------------------------------------------------------ #
# Evaluation                                                            #
# ------------------------------------------------------------------ #

EVAL_TRAJ_DIR = Path("data/eval_trajectories")


def _save_eval_trajectories(results: list[dict], label: str) -> None:
    """Persist each eval result (trajectory + grade) to disk by label.

    Saved as: data/eval_trajectories/{label}/{task_id}.json
    label is e.g. "baseline", "cycle1_pre", "cycle1_post"
    """
    out = EVAL_TRAJ_DIR / label
    out.mkdir(parents=True, exist_ok=True)
    for r in results:
        (out / f"{r['task_id']}.json").write_text(json.dumps(r, indent=2))


async def evaluate(
    tasks: list[dict],
    client,
    runner,
    model: str | None = None,
    label: str = "eval",
) -> dict[str, Any]:
    """Run eval tasks, persist trajectories, and return metrics dict."""
    from agent.loop import run_agent

    async def agent_fn(container, instruction):
        return await run_agent(container, instruction, client, model=model)

    cfg = yaml.safe_load(Path("configs/benchmark.yaml").read_text())["docker"]
    results = await runner.run_tasks_parallel(
        tasks, agent_fn, workers=cfg["parallel_workers"]
    )

    # Save trajectories to disk so the Compare UI can diff them later
    _save_eval_trajectories(results, label)

    n_pass = sum(1 for r in results if r["passed"])
    pass_rate = n_pass / len(results) if results else 0.0

    # Per-difficulty breakdown
    by_diff: dict[str, dict[str, int]] = {}
    task_map = {t["id"]: t for t in tasks}
    for r in results:
        diff = task_map.get(r["task_id"], {}).get("difficulty", "unknown")
        by_diff.setdefault(diff, {"pass": 0, "total": 0})
        by_diff[diff]["total"] += 1
        if r["passed"]:
            by_diff[diff]["pass"] += 1

    metrics = {
        "label": label,
        "n_tasks": len(results),
        "n_pass": n_pass,
        "pass_rate": pass_rate,
        "by_difficulty": by_diff,
        "results": [{"task_id": r["task_id"], "passed": r["passed"], "elapsed_s": r["elapsed_s"]} for r in results],
    }
    print(f"[{label}] Pass rate: {n_pass}/{len(results)} = {pass_rate:.1%}")
    for d, v in sorted(by_diff.items()):
        print(f"  {d}: {v['pass']}/{v['total']}")
    return metrics


# ------------------------------------------------------------------ #
# Metrics persistence                                                   #
# ------------------------------------------------------------------ #

def append_metric(record: dict, path: str = "data/metrics.jsonl") -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a") as f:
        f.write(json.dumps(record) + "\n")


def load_metrics(path: str = "data/metrics.jsonl") -> list[dict]:
    p = Path(path)
    if not p.exists():
        return []
    return [json.loads(line) for line in p.read_text().splitlines() if line.strip()]


# ------------------------------------------------------------------ #
# One full cycle                                                        #
# ------------------------------------------------------------------ #

async def _run_cycle(
    cycle_n: int,
    eval_tasks: list[dict],
    train_tasks: list[dict],
    vllm_mgr,
    client,
    runner,
    prev_adapter: str | None,
    adapters_dir: Path,
) -> tuple[float, str]:
    """
    Run one improvement cycle.
    Returns (pass_rate_after, adapter_path).
    """
    from training.rollout_collector import RolloutCollector
    from training.sft_dataset import build_grpo_dataset, build_sft_dataset
    from training.trainer import run_grpo, run_sft

    cfg = _cfg()
    cycle_cfg = cfg["training"]["cycle"]
    rollout_cfg = cfg["benchmark"]["rollout"]

    # ── Step 1: Pre-training eval ──────────────────────────────────────
    print(f"\n{'='*60}")
    print(f"CYCLE {cycle_n} — PRE-TRAINING EVAL")
    print(f"{'='*60}")
    pre_metrics = await evaluate(
        eval_tasks, client, runner, model=prev_adapter, label=f"cycle{cycle_n}_pre"
    )
    pre_rate = pre_metrics["pass_rate"]

    # ── Step 2: Rollout collection ─────────────────────────────────────
    print(f"\nCYCLE {cycle_n} — ROLLOUT COLLECTION (k={rollout_cfg['k']})")
    collector = RolloutCollector(
        client=client, runner=runner, model=prev_adapter
    )
    rollout_summary = await collector.collect_all(
        train_tasks, output_dir=f"data/rollouts/cycle{cycle_n}"
    )

    if not rollout_summary["min_successes_met"]:
        print(
            f"[cycle {cycle_n}] Only {rollout_summary['total_successes']} successes "
            f"(need ≥ {rollout_cfg['min_successes']}). Skipping training."
        )
        append_metric({
            "cycle": cycle_n,
            "pre_rate": pre_rate,
            "post_rate": pre_rate,
            "delta_pp": 0.0,
            "skipped": True,
            "reason": "insufficient_successes",
            "timestamp": time.time(),
        })
        return pre_rate, prev_adapter or ""

    # ── Step 3: Build datasets ─────────────────────────────────────────
    sft_dataset = build_sft_dataset(rollout_summary["successes"])
    grpo_dataset = build_grpo_dataset(
        rollout_summary["successes"], rollout_summary["failures"]
    )

    # ── Step 4: Training (pause vLLM, train, resume) ───────────────────
    adapter_dir = adapters_dir / f"cycle{cycle_n}"
    sft_out = str(adapter_dir / "sft")
    grpo_out = str(adapter_dir / "grpo")

    print(f"\nCYCLE {cycle_n} — TRAINING (pausing vLLM)")
    vllm_mgr.pause()
    try:
        run_sft(sft_dataset, sft_out, resume_from=prev_adapter)
        run_grpo(grpo_dataset, train_tasks, sft_out, grpo_out)
    finally:
        vllm_mgr.resume()

    # Hot-swap adapter
    vllm_mgr.swap_adapter(grpo_out)
    new_adapter = grpo_out

    # ── Step 5: Post-training eval ─────────────────────────────────────
    print(f"\nCYCLE {cycle_n} — POST-TRAINING EVAL")
    post_metrics = await evaluate(
        eval_tasks, client, runner, model="active_adapter", label=f"cycle{cycle_n}_post"
    )
    post_rate = post_metrics["pass_rate"]
    delta_pp = (post_rate - pre_rate) * 100

    print(f"\n[cycle {cycle_n}] Δ = {delta_pp:+.1f}pp  ({pre_rate:.1%} → {post_rate:.1%})")

    append_metric({
        "cycle": cycle_n,
        "pre_rate": pre_rate,
        "post_rate": post_rate,
        "delta_pp": delta_pp,
        "n_successes": rollout_summary["total_successes"],
        "pre_by_diff": pre_metrics["by_difficulty"],
        "post_by_diff": post_metrics["by_difficulty"],
        "adapter": grpo_out,
        "timestamp": time.time(),
    })

    return post_rate, new_adapter


# ------------------------------------------------------------------ #
# CLI commands                                                          #
# ------------------------------------------------------------------ #

@app.command()
def baseline() -> None:
    """Run baseline eval only (no training)."""
    from agent.vllm_client import VLLMClient
    from benchmark.docker_runner import DockerRunner
    from benchmark.tblite_loader import load_split
    from training.vllm_manager import VLLMManager

    eval_tasks, _ = load_split()
    mgr = VLLMManager()
    mgr.start()

    async def _run():
        async with VLLMClient() as client:
            runner = DockerRunner()
            metrics = await evaluate(eval_tasks, client, runner, label="baseline")
            append_metric({"cycle": 0, **metrics, "timestamp": time.time()})
            print(f"\nBaseline pass rate: {metrics['pass_rate']:.1%}")

    asyncio.run(_run())


@app.command()
def cycle(cycle_n: int = 1) -> None:
    """Run a single improvement cycle."""
    from agent.vllm_client import VLLMClient
    from benchmark.docker_runner import DockerRunner
    from benchmark.tblite_loader import load_split
    from training.vllm_manager import VLLMManager

    eval_tasks, train_tasks = load_split()
    adapters_dir = Path("data/adapters")
    adapters_dir.mkdir(parents=True, exist_ok=True)

    # Load previous adapter if cycle > 1
    metrics = load_metrics()
    prev_adapter = None
    if metrics:
        last = max((m for m in metrics if "adapter" in m), key=lambda m: m["cycle"], default=None)
        if last:
            prev_adapter = last["adapter"]

    mgr = VLLMManager()
    mgr.start(lora_adapter=prev_adapter)

    async def _run():
        async with VLLMClient() as client:
            runner = DockerRunner()
            await _run_cycle(
                cycle_n, eval_tasks, train_tasks, mgr, client, runner,
                prev_adapter, adapters_dir
            )

    asyncio.run(_run())


@app.command()
def run() -> None:
    """Run all cycles until convergence."""
    from agent.vllm_client import VLLMClient
    from benchmark.docker_runner import DockerRunner
    from benchmark.tblite_loader import load_split
    from training.vllm_manager import VLLMManager

    cfg = _cfg()
    cycle_cfg = cfg["training"]["cycle"]
    eval_tasks, train_tasks = load_split()
    adapters_dir = Path("data/adapters")
    adapters_dir.mkdir(parents=True, exist_ok=True)

    mgr = VLLMManager()
    mgr.start()

    async def _run():
        async with VLLMClient() as client:
            runner = DockerRunner()
            prev_adapter = None
            prev_rate = 0.0

            for cycle_n in range(1, cycle_cfg["max_cycles"] + 1):
                post_rate, prev_adapter = await _run_cycle(
                    cycle_n, eval_tasks, train_tasks, mgr, client, runner,
                    prev_adapter, adapters_dir
                )
                delta_pp = (post_rate - prev_rate) * 100
                prev_rate = post_rate

                if cycle_n >= cycle_cfg["min_cycles"]:
                    if delta_pp < cycle_cfg["stop_delta_pp"]:
                        print(f"\nConverged at cycle {cycle_n} (Δ={delta_pp:.1f}pp < threshold)")
                        break

            print(f"\nDone. Final pass rate: {prev_rate:.1%}")

    asyncio.run(_run())
    mgr.stop()


def run_baseline() -> None:
    """Entry point for pyproject.toml script."""
    app(["baseline"])


def run_cycle() -> None:
    """Entry point for pyproject.toml script."""
    app(["cycle"])


if __name__ == "__main__":
    app()
