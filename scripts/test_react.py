"""Test ReAct loop with vLLM — with full traceback on error."""
import asyncio, sys, traceback
sys.path.insert(0, ".")
from agent.vllm_client import VLLMClient
from agent.loop import run_agent, ReactLoop
from benchmark.tblite_loader import load_split
from benchmark.docker_runner import DockerRunner


async def main():
    async with VLLMClient() as client:
        # Step 1: plain chat (no container) — verify model responds
        print("=== Step 1: plain chat ===")
        try:
            text = await client.chat_text(
                [{"role": "user", "content": "Reply with: <bash>echo hello</bash>"}],
                temperature=0.0, max_tokens=128,
            )
            print(f"  model replied: {repr(text[:200])}")
        except Exception as e:
            print(f"  FAIL: {e}")
            traceback.print_exc()
            return

        # Step 2: test bash extraction from model output
        print("\n=== Step 2: bash tag extraction ===")
        from agent.loop import _extract_bash
        sample = "<think>I should run echo.</think>\n<bash>echo hello</bash>"
        cmd = _extract_bash(sample)
        print(f"  extracted: {repr(cmd)}")
        assert cmd == "echo hello", f"Expected 'echo hello', got {cmd}"
        print("  ✓ extraction works")

        # Step 3: test with actual Docker container
        print("\n=== Step 3: ReAct loop in container (3 turns max) ===")
        eval_tasks, _ = load_split()
        task = eval_tasks[0]
        print(f"  task: {task['id']}")

        runner = DockerRunner()
        async def agent_fn(container, instruction):
            try:
                return await run_agent(container, instruction, client, max_turns=3)
            except Exception as e:
                traceback.print_exc()
                return [{"role": "error", "content": str(e)}]

        try:
            result = await runner.run_task(task, agent_fn)
        except Exception as e:
            traceback.print_exc()
            return

        print(f"  passed={result['passed']}  elapsed={result['elapsed_s']:.0f}s")
        print(f"  trajectory messages: {len(result['trajectory'])}")
        for i, m in enumerate(result['trajectory']):
            role = m.get('role', '')
            content = (m.get('content') or '')[:150]
            if role == 'system':
                continue
            print(f"  [{i}] {role}: {content!r}")
        print(f"  grade exit={result['grade']['exit_code']}")
        print(f"  grade tail: {result['grade']['output'][-200:]}")


asyncio.run(main())
