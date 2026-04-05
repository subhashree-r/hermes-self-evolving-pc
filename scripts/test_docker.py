"""End-to-end Docker pipeline test.
Tests: pre-warming, pass/fail grading, correct solution detection.
Run: cd /home/subha/hermis-local-agent && sg docker -c "python scripts/test_docker.py"
"""
import asyncio
import sys
import time

sys.path.insert(0, ".")
from benchmark.docker_runner import DockerRunner
from benchmark.tblite_loader import load_split

eval_tasks, _ = load_split()
task = eval_tasks[0]
print(f"Task: {task['id']} ({task['difficulty']})")
print(f"Instruction: {task['instruction'][:100]}...\n")
runner = DockerRunner()


async def do_nothing(container, instruction):
    return []


async def solve_pandas_etl(container, instruction):
    """Write and run a correct pandas solution inside the container."""
    script = "\n".join([
        "import pandas as pd, re",
        "df = pd.read_csv('/app/data.csv')",
        "df['postal_code'] = df['address'].str.extract(r'(\\d{5}(?:-\\d{4})?)$')",
        "df['city'] = df['address'].str.extract(r',\\s*([^,]+?)\\s+\\d{5}')",
        "df.to_csv('/app/result.csv', index=False)",
        "print('OK rows:', len(df))",
    ])
    # Use TaskContainer._put_file (tar-based, no shell escaping issues)
    container._put_file(script, "/tmp/solve.py")
    r = await container.exec_bash("python3 /tmp/solve.py")
    print(f"  solver: {r.output.strip()[:120]}")
    return [{"role": "assistant", "content": "solved"}]


async def main():
    # Step 0: Pre-warm (installs pytest + pandas into image layer)
    print("=" * 55)
    print("Step 0: Pre-warming image (one-time ~2 min)")
    print("=" * 55)
    t0 = time.monotonic()
    warmed = await asyncio.get_event_loop().run_in_executor(
        None, runner.prewarm_task, task
    )
    print(f"  warmed image: {warmed}  ({time.monotonic()-t0:.0f}s)\n")

    # Step 1: do-nothing → FAIL (should be fast now — no pip install)
    print("=" * 55)
    print("Test 1: do-nothing agent → expect FAIL (fast)")
    print("=" * 55)
    t0 = time.monotonic()
    r = await runner.run_task(task, do_nothing)
    t1 = time.monotonic() - t0
    print(f"  passed={r['passed']}  exit={r['grade']['exit_code']}  elapsed={t1:.0f}s")
    print("  pytest tail:", r["grade"]["output"][-200:].strip()[-100:])
    assert r["passed"] is False, f"Expected FAIL, got PASS"
    print("  ✓ Correctly FAILED\n")

    # Step 2: correct solution → PASS
    print("=" * 55)
    print("Test 2: correct solution agent → expect PASS")
    print("=" * 55)
    t0 = time.monotonic()
    r = await runner.run_task(task, solve_pandas_etl)
    t2 = time.monotonic() - t0
    print(f"  passed={r['passed']}  exit={r['grade']['exit_code']}  elapsed={t2:.0f}s")
    print("  pytest tail:", r["grade"]["output"][-300:].strip()[-150:])
    if r["passed"]:
        print("  ✓ Correctly PASSED")
    else:
        print("  ✗ Got FAIL — check solution / test output above")

    print(f"\n{'='*55}")
    print(f"RESULTS: fail={t1:.0f}s  pass={t2:.0f}s")
    print(f"Docker pipeline: {'WORKING' if r['passed'] else 'NEEDS DEBUG'}")
    print(f"{'='*55}")


asyncio.run(main())
