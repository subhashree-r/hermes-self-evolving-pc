# Hermis Local Self-Evolving Agent — Project Context

## Goal
Build a fully local self-evolving agent PoC on DGX Spark that demonstrates genuine improvement
from finetuning (not prompt engineering). The agent solves TBLite benchmark tasks, trains on its
own trajectories via SFT+GRPO using Unsloth, and shows before/after comparison in a dashboard.

## Architecture
```
vLLM (Qwen3-8B-AWQ) → ReAct loop → Docker containers (TBLite tasks)
                          ↓
                  rollout collection (k=4)
                          ↓
              SFT (successes) + GRPO (Unsloth/TRL, Docker reward)
                          ↓
                  vLLM loads new LoRA adapter
                          ↓
              post-training eval → Compare dashboard
```

## Key Design Decisions & Bugs Fixed

### 1. Text-based ReAct loop (NOT OpenAI function calling)
vLLM was not started with `--enable-auto-tool-choice`, so we use XML tags:
- Model outputs: `<bash>command</bash>`
- System appends: `<observation status='exit=0'>output</observation>`
- File: `agent/loop.py`

### 2. QEMU for aarch64 (DGX Spark)
TBLite images are linux/amd64. DGX Spark is aarch64.
- One-time setup: `docker run --privileged --rm tonistiigi/binfmt --install amd64`
- All docker runs use `platform="linux/amd64"`
- `uv` segfaults under QEMU (AVX instructions) → replaced with `python3 -m pip`
- `_patch_test_sh()` in `benchmark/docker_runner.py` handles all uv→pip replacements

### 3. Pre-warmed Docker images
Pre-installing pip packages reduces per-task time from ~143s to ~22s.
- `runner.prewarm_task(task)` → commits as `hermis-warmed/{task_id}:latest`
- Pre-warming uses full deps; test script uses `--no-deps` (packages already there)

### 4. Exit code fix
Original `test_sh` always exited 0 (last command was `echo`).
Fix in `_patch_test_sh`: captures `_PYTEST_EXIT=$?` after pytest, `exit $_PYTEST_EXIT` at end.

### 5. Docker group workaround
If Claude Code process predates docker group membership:
```bash
sg docker -c "python scripts/probe_tasks.py"
```
Or use `allowUnsandboxedCommands` in `.claude/settings.json`.

### 6. TBLite dataset
- Correct dataset: `NousResearch/openthoughts-tblite` (NOT `open-thoughts/OpenThoughts-TBLite`)
- Split: `train` (100 tasks total)
- Fields: `task_name`→id, `test_sh`, `tests_tar` (base64 gzipped tar), `docker_image`, `agent_timeout_sec`
- Difficulty normalization: `Hard`→hard, `very-hard`/`expert`→expert

### 7. Qwen3 thinking mode
Disable to reduce latency (thinking adds ~90s with no benefit for coding tasks):
```python
extra={"chat_template_kwargs": {"enable_thinking": False}}
```

## Current Status (as of 2026-04-05)
**BLOCKER**: 0% baseline pass rate on all tested tasks.

- The ReAct loop works: model generates `<bash>` commands, executes them, gets observations
- vLLM responds in ~98s/call (Qwen3-8B-AWQ on GB10 GPU with QEMU overhead)
- The grading pipeline works: exit codes propagate correctly, reward.txt checked
- Problem: Qwen3-8B-AWQ cannot solve ANY TBLite "easy" tasks

Tested tasks all fail:
- `pandas-etl`: model tries awk, gets syntax errors, can't debug
- `cosign-keyless-signing`: model gives up immediately (5s)
- `iris-dataset-classification`: runs 3 turns, scores 0.0
- `log-summary`: not tried yet
- `broken-python`: simplest task (108-char instruction), not tried yet

## IMMEDIATE NEXT STEP
Find tasks the model CAN solve (need >0% pass rate for training signal):

```bash
sg docker -c "python scripts/probe_easy.py"
```

This probes the 10 simplest tasks by instruction length:
- `broken-python` (108 chars) — most likely solvable
- `log-summary` (553 chars) — count ERROR/WARNING/INFO lines in log files
- `mlflow-register` (212 chars) — start mlflow, register a sklearn model
- `jsonl-aggregator` (730 chars) — aggregate JSONL files

If 0/10 pass: the model is too weak for TBLite. Options:
1. Switch to a stronger base model (Qwen3-14B or Qwen3-32B)
2. Use a synthetic/simpler benchmark instead of TBLite
3. Pre-generate correct solutions as SFT data, then show GRPO improvement on top

## Running the Pipeline

```bash
# Activate correct env (has vllm, docker, unsloth)
source /home/subha/miniforge3/envs/vllm_serve/bin/activate

# Check vLLM is running
curl http://localhost:8000/v1/models

# Run probe to find solvable tasks
sg docker -c "python scripts/probe_easy.py"

# Full pipeline (after finding solvable tasks)
sg docker -c "python scripts/run_pipeline.py"
```

## File Map
| File | Role |
|------|------|
| `agent/loop.py` | ReAct loop, text-based `<bash>` tag parsing |
| `agent/vllm_client.py` | OpenAI-compatible async client for local vLLM |
| `benchmark/docker_runner.py` | Docker lifecycle, QEMU compat, pre-warming, grading |
| `benchmark/tblite_loader.py` | Loads NousResearch/openthoughts-tblite dataset |
| `training/rollout_collector.py` | k=4 self-consistency rollouts |
| `training/trainer.py` | Unsloth SFT + GRPO training |
| `training/sft_dataset.py` | Formats trajectories as SFT/GRPO datasets |
| `training/vllm_manager.py` | Pause/resume vLLM during training, load adapters |
| `scripts/probe_easy.py` | Probe simplest 10 tasks to find solvable ones |
| `scripts/probe_tasks.py` | Probe 7 tasks (original, now superseded) |
| `scripts/run_pipeline.py` | End-to-end: baseline → rollout → train → eval |
| `scripts/debug_single_task.py` | Debug one task with full tracing |
| `configs/benchmark.yaml` | Docker limits, timeouts, QEMU-specific overrides |
| `configs/model.yaml` | vLLM host/port, model name |
| `data/probe_results.json` | Results from probe_tasks.py (all fail) |
| `data/probe_easy_results.json` | Results from probe_easy.py (check if run) |

## vLLM Setup (already running)
```bash
# Check what's loaded
curl http://localhost:8000/v1/models
# Expected: Qwen/Qwen3-8B-AWQ + pptx_grpo_v3 adapter
```

## Environment
- Machine: DGX Spark (NVIDIA GB10 GPU, aarch64 Grace CPU)
- Python env: `/home/subha/miniforge3/envs/vllm_serve/`
- Project dir: `/home/subha/hermis-local-agent/`
- Docker group workaround needed: `sg docker -c "..."` or run as user with docker access

## What Improving Results Would Look Like
1. Find tasks where baseline is 20-70% (not 0%, not 100%)
2. Collect k=4 rollouts → some pass, some fail → both give training signal
3. SFT on passing trajectories → model learns the solution pattern
4. GRPO with Docker reward → model learns to improve from failing trajectories
5. Post-eval shows higher pass rate than baseline
6. Compare page in dashboard shows specific tasks that flipped fail→pass
