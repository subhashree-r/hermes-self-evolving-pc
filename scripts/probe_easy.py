"""Probe the simplest TBLite tasks to find ones Qwen3-8B can solve.
Run: sg docker -c "python scripts/probe_easy.py"
"""
import asyncio, json, sys, time
from pathlib import Path
sys.path.insert(0, ".")
from agent.loop import run_agent
from agent.vllm_client import VLLMClient
from benchmark.docker_runner import DockerRunner
from benchmark.tblite_loader import load_split


# Target: simplest tasks by instruction length + test complexity
TARGET_IDS = [
    "broken-python",         # 108-char instruction, simplest fix
    "log-summary",           # count ERROR/WARNING/INFO lines
    "mlflow-register",       # 212-char instruction, sklearn + mlflow
    "jsonl-aggregator",      # aggregate JSONL files
    "smiles-data-lab",       # parse chemistry SMILES strings
    "protein-sequence",      # parse fasta files
    "legal-summary-extraction",  # read text files
    "image-tile-identification", # analyze images
    "playing-card-recognition",  # analyze playing cards
    "schedule-vacation",     # algorithm task with helper scripts
]

async def probe_task(task, client, runner, max_turns=6, max_tokens=1024):
    async def agent_fn(container, instruction):
        return await run_agent(container, instruction, client, max_turns=max_turns)
    try:
        result = await runner.run_task(task, agent_fn)
        last_llm = next(
            (m["content"] for m in reversed(result["trajectory"])
             if m.get("role") == "assistant" and m.get("content")),
            "(no answer)"
        )
        # Find error messages
        errors = [m["content"] for m in result["trajectory"] if m.get("role") == "error"]
        grade_tail = result["grade"]["output"][-500:] if result["grade"]["output"] else "(no output)"
        return {
            "task_id": task["id"],
            "difficulty": task["difficulty"],
            "category": task["category"],
            "passed": result["passed"],
            "elapsed_s": result["elapsed_s"],
            "n_turns": len([m for m in result["trajectory"] if m.get("role") == "assistant"]),
            "last_llm": last_llm[:300],
            "grade_tail": grade_tail,
            "errors": errors,
            "instruction_len": len(task["instruction"]),
        }
    except Exception as e:
        import traceback
        return {"task_id": task["id"], "passed": False, "error": str(e), "traceback": traceback.format_exc()}


async def main():
    eval_tasks, train_tasks = load_split()
    all_tasks = {t["id"]: t for t in eval_tasks + train_tasks}

    sample = [all_tasks[tid] for tid in TARGET_IDS if tid in all_tasks]
    missing = [tid for tid in TARGET_IDS if tid not in all_tasks]
    if missing:
        print(f"Tasks not found: {missing}")

    print(f"Probing {len(sample)} simple tasks...\n")

    runner = DockerRunner()
    print("Pre-warming images (parallel=3)...")
    from concurrent.futures import ThreadPoolExecutor
    def warm(t):
        try:
            runner.prewarm_task(t)
            print(f"  ✓ {t['id']}")
        except Exception as e:
            print(f"  ✗ {t['id']}: {e}")
    with ThreadPoolExecutor(max_workers=3) as ex:
        list(ex.map(warm, sample))

    async with VLLMClient() as client:
        results = []
        for task in sample:
            print(f"\n--- {task['id']} ({task['difficulty']}, {len(task['instruction'])}chars) ---")
            print(f"  {task['instruction'][:150]}...")
            t0 = time.monotonic()
            r = await probe_task(task, client, runner)
            elapsed = time.monotonic() - t0
            status = "PASS ✓" if r.get("passed") else "FAIL ✗"
            print(f"  {status}  turns={r.get('n_turns',0)}  {elapsed:.0f}s")
            if r.get("errors"):
                print(f"  ERRORS: {r['errors']}")
            print(f"  last_llm: {r.get('last_llm','')[:200]}")
            print(f"  grade: {r.get('grade_tail','')[:300]}")
            results.append(r)

    print("\n" + "="*60)
    print("SIMPLE TASK PROBE RESULTS")
    print("="*60)
    n_pass = sum(1 for r in results if r.get("passed"))
    print(f"Pass rate: {n_pass}/{len(results)}")
    for r in results:
        s = "✓" if r.get("passed") else "✗"
        inst_len = r.get("instruction_len", 0)
        print(f"  {s} {r['task_id']:40s} {r.get('difficulty',''):8s} turns={r.get('n_turns',0)} {r.get('elapsed_s',0):.0f}s [{inst_len}chars]")

    Path("data/probe_easy_results.json").parent.mkdir(parents=True, exist_ok=True)
    Path("data/probe_easy_results.json").write_text(json.dumps(results, indent=2))
    print("\nSaved to data/probe_easy_results.json")


asyncio.run(main())
