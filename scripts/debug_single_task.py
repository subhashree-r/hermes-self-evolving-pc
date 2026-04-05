"""Debug a single task end-to-end with full error tracing.
Run: sg docker -c "python scripts/debug_single_task.py"
"""
import asyncio, sys, traceback
sys.path.insert(0, ".")
from agent.vllm_client import VLLMClient
from agent.loop import run_agent, ReactLoop, _extract_bash
from benchmark.docker_runner import DockerRunner
from benchmark.tblite_loader import load_split


async def main():
    eval_tasks, train_tasks = load_split()
    all_tasks = eval_tasks + train_tasks

    # Pick iris (known to get 3 turns) and pandas-etl (known to get 0 turns)
    targets = ["iris-dataset-classification", "pandas-etl", "python-api-rate-limit"]
    tasks = [t for t in all_tasks if t["id"] in targets]
    print(f"Debug tasks: {[t['id'] for t in tasks]}\n")

    runner = DockerRunner()

    # Step 1: test bare vLLM call
    print("=== Step 1: vLLM connectivity ===")
    async with VLLMClient() as client:
        try:
            resp = await client.chat(
                messages=[{"role": "user", "content": "Say exactly: <bash>echo hello</bash>"}],
                temperature=0.0, max_tokens=64,
            )
            print(f"  vLLM OK: {resp['choices'][0]['message']['content']!r}")
        except Exception as e:
            print(f"  vLLM FAIL: {e}")
            traceback.print_exc()
            return

        # Step 2: run first task with verbose tracing
        for task in tasks[:1]:
            print(f"\n=== Task: {task['id']} ===")
            print(f"  instruction[:100]: {task['instruction'][:100]}")

            # Manually run the loop with extra tracing
            from agent.loop import SYSTEM_PROMPT
            import re

            tc = None
            try:
                import asyncio as _asyncio
                tc = await _asyncio.get_event_loop().run_in_executor(
                    None, runner.start_container, task
                )
                print(f"  Container started: {tc.container_id[:12]}")

                messages = [
                    {"role": "system", "content": SYSTEM_PROMPT},
                    {"role": "user", "content": task["instruction"]},
                ]

                print(f"  Sending to vLLM... (msg count={len(messages)}, instruction_len={len(task['instruction'])})")
                import time
                t0 = time.monotonic()
                try:
                    response = await client.chat(
                        messages=messages,
                        temperature=0.7,
                        max_tokens=1024,
                        extra={"chat_template_kwargs": {"enable_thinking": False}},
                    )
                    elapsed = time.monotonic() - t0
                    raw = response["choices"][0]["message"]["content"] or ""
                    cleaned = re.sub(r"<think>.*?</think>", "", raw, flags=re.DOTALL).strip()
                    print(f"  vLLM responded in {elapsed:.1f}s")
                    print(f"  raw[:200]: {raw[:200]!r}")
                    print(f"  cleaned[:200]: {cleaned[:200]!r}")
                    print(f"  has_bash: {bool(re.search('<bash>', cleaned))}")
                    cmd = _extract_bash(cleaned)
                    print(f"  extracted_cmd: {cmd!r}")

                    if cmd:
                        print(f"\n  Executing: {cmd!r}")
                        result = await tc.exec_bash(cmd)
                        print(f"  exit={result.exit_code}, output: {result.output[:300]}")
                    else:
                        print("  No bash command — model thinks it's done already")

                except Exception as e:
                    print(f"  vLLM call FAILED after {time.monotonic()-t0:.1f}s: {e}")
                    traceback.print_exc()

            except Exception as e:
                print(f"  Container start FAILED: {e}")
                traceback.print_exc()
            finally:
                if tc:
                    await asyncio.get_event_loop().run_in_executor(None, tc.stop)
                    print("  Container stopped")


asyncio.run(main())
