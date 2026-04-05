"""
End-to-end pipeline runner: baseline → rollout → train → eval.
Uses a small subset (5 eval, 10 train) for fast iteration.
Run: sg docker -c "python scripts/run_pipeline.py"
"""
import asyncio, json, sys, time, traceback
from pathlib import Path

sys.path.insert(0, ".")
from agent.loop import run_agent
from agent.vllm_client import VLLMClient
from benchmark.docker_runner import DockerRunner
from benchmark.tblite_loader import load_split


# ── Use only easy tasks for the fast smoke-test ──────────────────────
N_EVAL = 5
N_TRAIN = 10
METRICS_PATH = Path("data/metrics.jsonl")


def load_metrics():
    if not METRICS_PATH.exists():
        return []
    return [json.loads(l) for l in METRICS_PATH.read_text().splitlines() if l.strip()]


def save_metric(record: dict):
    METRICS_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(METRICS_PATH, "a") as f:
        f.write(json.dumps(record) + "\n")


# ── Pre-warm images ───────────────────────────────────────────────────

def prewarm_images(tasks, runner):
    print(f"\nPre-warming {len(tasks)} images (parallel=2)...")
    from concurrent.futures import ThreadPoolExecutor
    def warm(t):
        try:
            runner.prewarm_task(t)
            print(f"  ✓ {t['id']}")
        except Exception as e:
            print(f"  ✗ {t['id']}: {e}")
    with ThreadPoolExecutor(max_workers=2) as ex:
        list(ex.map(warm, tasks))


# ── Evaluate a set of tasks ───────────────────────────────────────────

async def evaluate(tasks, client, runner, model=None, label="eval"):
    print(f"\n=== Evaluating {len(tasks)} tasks [{label}] ===")

    async def agent_fn(container, instruction):
        return await run_agent(container, instruction, client, model=model, max_turns=10)

    results = await runner.run_tasks_parallel(tasks, agent_fn, workers=2)

    n_pass = sum(1 for r in results if r["passed"])
    pass_rate = n_pass / len(results)
    print(f"  Pass rate: {n_pass}/{len(results)} = {pass_rate:.0%}")

    # Per-task details
    for r in results:
        t = next(t for t in tasks if t["id"] == r["task_id"])
        status = "✓" if r["passed"] else "✗"
        print(f"  {status} {r['task_id']:40s} {r['elapsed_s']:.0f}s")

    # Save eval trajectories
    out = Path(f"data/eval_trajectories/{label}")
    out.mkdir(parents=True, exist_ok=True)
    for r in results:
        (out / f"{r['task_id']}.json").write_text(json.dumps(r, indent=2))

    return {
        "label": label,
        "n_tasks": len(results),
        "n_pass": n_pass,
        "pass_rate": pass_rate,
        "results": [{"task_id": r["task_id"], "passed": r["passed"]} for r in results],
    }


# ── Collect rollouts (k=2 for speed in smoke test) ───────────────────

async def collect_rollouts(tasks, client, runner, cycle_n, model=None):
    print(f"\n=== Rollout collection: {len(tasks)} tasks × k=2 ===")
    from training.rollout_collector import RolloutCollector
    collector = RolloutCollector(client=client, runner=runner, k=2, model=model)
    summary = await collector.collect_all(tasks, output_dir=f"data/rollouts/cycle{cycle_n}")
    print(f"  Successes: {summary['total_successes']}  Failures: {summary['total_failures']}")
    return summary


# ── Training ──────────────────────────────────────────────────────────

def run_training(rollout_summary, train_tasks, cycle_n):
    from training.sft_dataset import build_sft_dataset, build_grpo_dataset
    from training.trainer import run_sft, run_grpo

    adapter_dir = Path(f"data/adapters/cycle{cycle_n}")
    sft_out = str(adapter_dir / "sft")
    grpo_out = str(adapter_dir / "grpo")

    successes = rollout_summary["successes"]
    failures = rollout_summary["failures"]
    print(f"\n=== Training cycle {cycle_n} ===")
    print(f"  SFT data: {len(successes)} examples")
    print(f"  GRPO data: {len(failures)+len(successes)} rollouts")

    if len(successes) < 3:
        print("  ⚠ Too few successes for SFT — skipping training")
        return None

    sft_ds = build_sft_dataset(successes)
    grpo_ds = build_grpo_dataset(successes, failures)

    print("\n  Running SFT...")
    run_sft(sft_ds, sft_out)

    print("\n  Running GRPO...")
    run_grpo(grpo_ds, train_tasks, sft_out, grpo_out)

    return grpo_out


# ── Main pipeline ─────────────────────────────────────────────────────

async def main():
    eval_tasks_all, train_tasks_all = load_split()
    # Use only easy tasks for fast smoke-test
    eval_tasks = [t for t in eval_tasks_all if t["difficulty"] == "easy"][:N_EVAL]
    train_tasks = [t for t in train_tasks_all if t["difficulty"] == "easy"][:N_TRAIN]
    print(f"Pipeline: {len(eval_tasks)} eval tasks, {len(train_tasks)} train tasks")
    print(f"Eval: {[t['id'] for t in eval_tasks]}")

    runner = DockerRunner()

    # Pre-warm all images
    prewarm_images(eval_tasks + train_tasks, runner)

    async with VLLMClient() as client:
        # ── Baseline eval ─────────────────────────────────────
        print("\n" + "="*60)
        print("PHASE 1: BASELINE EVALUATION")
        print("="*60)
        baseline = await evaluate(eval_tasks, client, runner, label="baseline")
        save_metric({"cycle": 0, "timestamp": time.time(), **baseline})
        baseline_rate = baseline["pass_rate"]
        print(f"\nBaseline: {baseline_rate:.0%}")

        # ── Rollout collection ─────────────────────────────────
        print("\n" + "="*60)
        print("PHASE 2: ROLLOUT COLLECTION (k=2)")
        print("="*60)
        rollout_summary = await collect_rollouts(train_tasks, client, runner, cycle_n=1)

        # ── Training ───────────────────────────────────────────
        print("\n" + "="*60)
        print("PHASE 3: TRAINING (SFT + GRPO)")
        print("="*60)

        from training.vllm_manager import VLLMManager
        mgr = VLLMManager()
        mgr.pause()
        try:
            adapter_path = run_training(rollout_summary, train_tasks, cycle_n=1)
        finally:
            mgr.resume()

        if adapter_path is None:
            print("Training skipped (insufficient data)")
            return

        # Load new adapter into vLLM
        mgr.load_adapter(adapter_path)

        # ── Post-training eval ─────────────────────────────────
        print("\n" + "="*60)
        print("PHASE 4: POST-TRAINING EVALUATION")
        print("="*60)
        post = await evaluate(
            eval_tasks, client, runner,
            model="active_adapter", label="cycle1_post"
        )
        save_metric({
            "cycle": 1,
            "pre_rate": baseline_rate,
            "post_rate": post["pass_rate"],
            "delta_pp": (post["pass_rate"] - baseline_rate) * 100,
            "timestamp": time.time(),
            **post,
        })

        # ── Summary ────────────────────────────────────────────
        print("\n" + "="*60)
        print("RESULTS")
        print("="*60)
        print(f"  Baseline:   {baseline_rate:.0%}")
        print(f"  After SFT+GRPO: {post['pass_rate']:.0%}")
        delta = (post["pass_rate"] - baseline_rate) * 100
        print(f"  Δ = {delta:+.1f} pp")
        if delta > 0:
            print("  ✓ MODEL IMPROVED")
        else:
            print("  ✗ No improvement — check training data quality")


asyncio.run(main())
