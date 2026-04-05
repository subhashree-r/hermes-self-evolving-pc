"""Probe tasks to find which ones Qwen3-8B can solve.
Run: sg docker -c "python scripts/probe_tasks.py"
"""
import asyncio, json, sys, time
from pathlib import Path

sys.path.insert(0, ".")
from agent.loop import run_agent
from agent.vllm_client import VLLMClient
from benchmark.docker_runner import DockerRunner
from benchmark.tblite_loader import load_split


async def probe_task(task, client, runner, max_turns=8):
    async def agent_fn(container, instruction):
        return await run_agent(container, instruction, client, max_turns=max_turns)
    try:
        result = await runner.run_task(task, agent_fn)
        # Show last assistant message
        last_llm = next(
            (m["content"] for m in reversed(result["trajectory"])
             if m.get("role") == "assistant" and m.get("content")),
            "(no answer)"
        )
        # Show pytest output
        grade_tail = result["grade"]["output"][-300:] if result["grade"]["output"] else "(no output)"
        return {
            "task_id": task["id"],
            "difficulty": task["difficulty"],
            "category": task["category"],
            "passed": result["passed"],
            "elapsed_s": result["elapsed_s"],
            "n_turns": len([m for m in result["trajectory"] if m.get("role") == "assistant"]),
            "last_llm": last_llm[:200],
            "grade_tail": grade_tail,
        }
    except Exception as e:
        return {"task_id": task["id"], "passed": False, "error": str(e)}


async def main():
    eval_tasks, train_tasks = load_split()
    all_tasks = (eval_tasks + train_tasks)

    # Pick a spread: first 3 easy, first 3 medium
    sample = (
        [t for t in all_tasks if t["difficulty"] == "easy"][:4] +
        [t for t in all_tasks if t["difficulty"] == "medium"][:3]
    )
    print(f"Probing {len(sample)} tasks...\n")

    runner = DockerRunner()
    # Pre-warm
    print("Pre-warming images...")
    from concurrent.futures import ThreadPoolExecutor
    def warm(t):
        runner.prewarm_task(t)
        print(f"  ✓ {t['id']}")
    with ThreadPoolExecutor(max_workers=3) as ex:
        list(ex.map(warm, sample))

    async with VLLMClient() as client:
        # Run probe sequentially for clarity
        results = []
        for task in sample:
            print(f"\n--- {task['id']} ({task['difficulty']}) ---")
            print(f"  {task['instruction'][:100]}...")
            t0 = time.monotonic()
            r = await probe_task(task, client, runner)
            elapsed = time.monotonic() - t0
            status = "PASS ✓" if r.get("passed") else "FAIL ✗"
            print(f"  {status}  turns={r.get('n_turns',0)}  {elapsed:.0f}s")
            print(f"  last_llm: {r.get('last_llm','')[:120]}")
            print(f"  grade: {r.get('grade_tail','')[:200]}")
            results.append(r)

    # Summary
    print("\n" + "="*60)
    print("PROBE RESULTS")
    print("="*60)
    n_pass = sum(1 for r in results if r.get("passed"))
    print(f"Pass rate: {n_pass}/{len(results)}")
    for r in results:
        s = "✓" if r.get("passed") else "✗"
        print(f"  {s} {r['task_id']:45s} {r.get('difficulty',''):8s} {r.get('elapsed_s',0):.0f}s")

    Path("data/probe_results.json").parent.mkdir(parents=True, exist_ok=True)
    Path("data/probe_results.json").write_text(json.dumps(results, indent=2))
    print("\nSaved to data/probe_results.json")


asyncio.run(main())
