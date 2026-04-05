# Hermes Local Self-Evolving Agent — PoC Implementation Plan

## Goal

A fully local demo on DGX Spark (128GB) showing a small LLM (Qwen3-8B) improving
itself on terminal tasks through repeated execution, with no cloud dependency, no teacher
model, and no circular evaluation. The model teaches itself from its own successes.

---

## Why This Approach

| Problem (auto-rl) | Solution here |
|---|---|
| Train + eval data from same teacher | TBLite has fixed, human-verified tasks — never touched by training |
| Prompt tuning matched finetuning | Terminal/bash tasks require learned execution patterns — schema injection doesn't help |
| Local teacher → accuracy drop | No teacher at all — self-consistency from own rollouts |
| GRPO blocked by TRL/vLLM mismatch | Unsloth GRPO is self-contained, no vLLM version dependency during training |
| Too few eval tasks (6) | 30 held-out eval tasks, 70 training tasks |

---

## System Architecture

```
┌──────────────────────────────────────────────────────────────┐
│                      DGX Spark (128GB)                       │
│                                                              │
│  ┌─────────────────┐      ┌────────────────────────────┐    │
│  │ vLLM (port 8000)│      │  TBLite Task Runner        │    │
│  │ Qwen3-8B-AWQ    │◄────►│  Local Docker containers   │    │
│  │ + LoRA adapter  │      │  binary pass/fail grader   │    │
│  │ ~20GB GPU mem   │      │  no Modal, no cloud        │    │
│  └─────────────────┘      └────────────────────────────┘    │
│          │                           │                        │
│          │ trajectories              │ rewards                │
│          ▼                           ▼                        │
│  ┌────────────────────────────────────────────────────────┐  │
│  │  Orchestrator (orchestrator.py)                        │  │
│  │  • Drives eval → rollout → train → eval cycle         │  │
│  │  • Manages vLLM LoRA hot-swap between cycles          │  │
│  │  • Writes cycle metrics to metrics.jsonl              │  │
│  └────────────────────────────────────────────────────────┘  │
│          │                                                     │
│          ▼                                                     │
│  ┌────────────────────────────────────────────────────────┐  │
│  │  Unsloth Trainer (training/trainer.py)                 │  │
│  │  Phase 1: SFT on successful rollouts   (~45s)         │  │
│  │  Phase 2: GRPO with live Docker reward (~3-5 min)     │  │
│  │  Output: LoRA adapter → data/adapters/                │  │
│  │  ~35GB peak GPU memory                                │  │
│  └────────────────────────────────────────────────────────┘  │
│                                                               │
│  ┌────────────────────────────────────────────────────────┐  │
│  │  Dashboard (FastAPI port 8001 + React port 4500)       │  │
│  │  • Live pass rate chart across cycles                  │  │
│  │  • Per-task before/after score table                   │  │
│  │  • Training loss curve (streamed from trainer)         │  │
│  │  • Side-by-side trajectory viewer                      │  │
│  └────────────────────────────────────────────────────────┘  │
└──────────────────────────────────────────────────────────────┘
```

---

## TBLite Integration

**Source:** https://huggingface.co/datasets/open-thoughts/OpenThoughts-TBLite  
**Tasks:** 100 terminal tasks across 9 categories  
**Scoring:** Binary pass/fail via test suite (exit code + file state checks)  
**Original runner:** Modal cloud — we replace with local Docker

### Task Split

| Split | Count | Purpose |
|---|---|---|
| Held-out eval | 30 | Never used for training. Measures true improvement. |
| Training pool | 70 | Used for rollout collection (k=4 each per cycle) |

Split strategy: stratified by difficulty — 10 easy + 10 medium + 10 hard in eval set.

### Replacing Modal with Local Docker

Each TBLite task is a Docker container with:
- Pre-installed packages and data files
- A task instruction
- A test suite (Python script that checks the result)

Our runner:
1. `docker run` the task container
2. Mount a shared volume for the agent to read/write
3. Agent executes bash commands via the Docker exec API
4. After agent finishes, run the test suite inside the container
5. `exit 0` = PASS, anything else = FAIL

---

## Agent Loop (ReAct)

Minimal Hermes-style implementation — no messaging gateway, no memory system,
no Tinker. Just the core tool-use loop.

```
task prompt
    │
    ▼
Build messages:
  system: "You are a terminal agent. You have bash access in a Docker container.
           Complete the task. Think step by step, then act."
  user: <task instruction>
  tools: [bash_exec]
    │
    ▼
LLM call (vLLM OpenAI-compatible)
    │
    ├── tool_calls present?
    │       YES → execute bash_exec in Docker container
    │             append result to messages
    │             loop (max 15 turns)
    │
    └── no tool_calls → done
    │
    ▼
Run grader in same container
    │
    ├── PASS → save trajectory to success pool
    └── FAIL → save trajectory to failure pool (for analysis)
```

**Tool call format:**
```json
{
  "name": "bash_exec",
  "arguments": {"command": "wc -w /data/input.txt"}
}
```

**Tool result format:**
```json
{"stdout": "1423 /data/input.txt", "stderr": "", "exit_code": 0}
```

---

## Data Collection — Self-Consistency Rollouts

No teacher model. The agent runs each training task k=4 times.
Successful trajectories (grader PASS) become SFT training data.

```python
for task in training_tasks:           # 70 tasks
    for attempt in range(k=4):        # 4 rollouts each = 280 total
        trajectory = run_agent(task)  # full ReAct loop
        reward = grade(task, trajectory)
        if reward == 1.0:             # execution-verified correct
            sft_pool.append(trajectory)

# Expected: ~50-100 high-quality examples per cycle
# (base model passes ~25-35% → ~70-100 successes from 280 runs)
```

**Why this avoids circularity:**
- Training data = the model's OWN correct solutions, verified by execution
- Eval data = fixed TBLite tasks, never seen during training
- No LLM judge, no teacher, no reference solutions needed

---

## Training — Unsloth SFT + GRPO

Two-phase training, runs entirely on DGX Spark without vLLM running
(vLLM paused during training to free GPU memory).

### Phase 1: SFT Warmup (~45s)

```python
from unsloth import FastLanguageModel
from trl import SFTTrainer, SFTConfig

model, tokenizer = FastLanguageModel.from_pretrained(
    "Qwen/Qwen3-8B-AWQ",
    max_seq_length=4096,
    load_in_4bit=True,
)
model = FastLanguageModel.get_peft_model(
    model, r=16,
    target_modules=["q_proj","k_proj","v_proj","o_proj",
                    "gate_proj","up_proj","down_proj"],
)

# Dataset: successful trajectories from rollout phase
# Format: chat template with tool calls and results
trainer = SFTTrainer(
    model=model,
    train_dataset=sft_dataset,  # ~50-100 examples
    args=SFTConfig(
        num_train_epochs=3,
        per_device_train_batch_size=2,
        gradient_accumulation_steps=4,
        learning_rate=2e-4,
        output_dir="data/checkpoints/sft",
    ),
)
trainer.train()
```

### Phase 2: GRPO Refinement (~3-5 min)

```python
from trl import GRPOConfig, GRPOTrainer

def tblite_reward_fn(completions, prompts, **kwargs):
    """Run each completion in Docker and return binary reward."""
    rewards = []
    for completion, prompt in zip(completions, prompts):
        task = get_task_for_prompt(prompt)
        result = run_in_docker_and_grade(task, completion)
        rewards.append(1.0 if result.passed else 0.0)
    return rewards

grpo_trainer = GRPOTrainer(
    model=model,
    reward_funcs=[tblite_reward_fn],
    args=GRPOConfig(
        num_generations=4,           # group size for advantage estimation
        max_completion_length=2048,
        learning_rate=5e-6,
        per_device_train_batch_size=1,
        gradient_accumulation_steps=8,
        num_train_epochs=1,
        optimizer="adamw_8bit",
        output_dir="data/checkpoints/grpo",
    ),
    train_dataset=grpo_prompts,      # task instructions only (no solutions)
)
grpo_trainer.train()

# Save LoRA adapter
model.save_pretrained("data/adapters/cycle_{N}")
```

---

## Training Cycle (Orchestrator)

```
┌──────────────────────────────────────────┐
│  CYCLE 0 (Baseline)                      │
│  • Start vLLM with base Qwen3-8B-AWQ     │
│  • Run 30 eval tasks                     │
│  • Record: baseline pass rate            │
└─────────────────┬────────────────────────┘
                  │
                  ▼
┌──────────────────────────────────────────┐
│  CYCLE N (Self-Improvement)              │
│                                          │
│  Step 1: Rollout (vLLM running)          │
│    Run 70 training tasks × k=4           │
│    Collect successful trajectories       │
│    ~30-45 min (280 Docker task runs)     │
│                                          │
│  Step 2: Train (vLLM paused)             │
│    SFT on successes     ~45s             │
│    GRPO with live reward ~3-5 min        │
│    Save LoRA adapter                     │
│                                          │
│  Step 3: Eval (vLLM + new LoRA)          │
│    Run 30 held-out eval tasks            │
│    Record: new pass rate                 │
│    ~10 min                               │
│                                          │
│  Step 4: Check stopping criterion        │
│    delta < 2pp from last cycle → stop    │
│    else → repeat                         │
└─────────────────┬────────────────────────┘
                  │ (expected 2-3 cycles)
                  ▼
┌──────────────────────────────────────────┐
│  FINAL REPORT                            │
│  Baseline: X% → Final: Y% (+Z pp)        │
│  Per-task breakdown by difficulty        │
└──────────────────────────────────────────┘
```

**Expected timeline per cycle on DGX Spark:**
- Rollout: ~30-45 min (parallelizable — run N Docker containers at once)
- Training: ~5-6 min (SFT + GRPO)
- Eval: ~10 min
- Total: ~50 min per cycle

**For demo (pre-run):** Run 2 cycles overnight. During demo, show the already-computed
improvement curve and replay one live GRPO step.

---

## Memory Budget (DGX Spark 128GB)

| Phase | vLLM | Unsloth | Docker tasks | Total |
|---|---|---|---|---|
| Rollout | ~20 GB | off | ~4 GB (4 parallel) | ~24 GB |
| Training | off | ~35 GB peak | off | ~35 GB |
| Eval | ~20 GB | off | ~2 GB | ~22 GB |

All phases fit with headroom. vLLM paused during training to free memory.

---

## Project File Structure

```
hermis-local-agent/
│
├── hermes_evolving_plan.md         ← this file
│
├── benchmark/
│   ├── tblite_loader.py            # Download tasks from HuggingFace
│   ├── docker_runner.py            # Replace Modal with local Docker
│   ├── grader.py                   # Run test suite, return pass/fail
│   └── task_split.py               # Stratified 70/30 train/eval split
│
├── agent/
│   ├── loop.py                     # ReAct loop (observe-think-act)
│   ├── vllm_client.py              # OpenAI-compatible vLLM client
│   └── tools/
│       └── bash_exec.py            # Bash tool (Docker exec API)
│
├── training/
│   ├── rollout_collector.py        # k=4 self-consistency data collection
│   ├── sft_dataset.py              # Format trajectories for SFT
│   ├── trainer.py                  # Unsloth SFT + GRPO
│   └── vllm_manager.py             # Pause/resume vLLM, hot-swap LoRA
│
├── orchestrator.py                 # Main cyclic loop (eval→rollout→train→eval)
│
├── dashboard/
│   ├── server.py                   # FastAPI backend (port 8001)
│   │   ├── GET /metrics            # Cycle-by-cycle pass rates
│   │   ├── GET /tasks              # Per-task scores, difficulty breakdown
│   │   ├── GET /training/status    # Live training progress
│   │   ├── GET /trajectory/{id}    # Full trajectory viewer
│   │   └── GET /training/loss      # Loss curve (streamed)
│   └── frontend/                   # React + Vite + Tailwind
│       └── src/pages/
│           ├── Overview.tsx        # Pass rate chart across cycles
│           ├── Tasks.tsx           # Per-task before/after table
│           ├── Training.tsx        # Live loss curve during training
│           └── Trajectory.tsx      # Side-by-side trajectory viewer
│
├── data/
│   ├── tasks/                      # Downloaded TBLite tasks (cached)
│   ├── splits/
│   │   ├── eval_tasks.json         # 30 held-out tasks (fixed forever)
│   │   └── train_tasks.json        # 70 training tasks
│   ├── rollouts/
│   │   └── cycle_{N}/
│   │       ├── successes.jsonl     # Successful trajectories → SFT data
│   │       └── failures.jsonl      # Failed trajectories (analysis only)
│   ├── adapters/
│   │   └── cycle_{N}/              # Saved LoRA adapter per cycle
│   └── metrics.jsonl               # Cycle-by-cycle pass rates (append-only)
│
├── configs/
│   ├── model.yaml                  # Qwen3-8B-AWQ, vLLM settings
│   ├── training.yaml               # LoRA rank, GRPO hyperparams
│   └── benchmark.yaml              # Docker image, timeouts, parallelism
│
├── scripts/
│   ├── setup.sh                    # Install deps, pull Docker images, download tasks
│   ├── run_baseline.sh             # Quick baseline eval only
│   └── run_demo.sh                 # Full demo: baseline + 1 cycle + report
│
├── pyproject.toml
└── requirements.txt
```

---

## Dashboard — Demo Interface Spec

### Page 1: Overview (main demo screen)

```
┌─────────────────────────────────────────────────────────┐
│  Hermes Local Self-Evolving Agent                        │
│  Model: Qwen3-8B-AWQ  |  Hardware: DGX Spark GB10       │
├─────────────────────────────────────────────────────────┤
│                                                          │
│  PASS RATE ACROSS CYCLES                                 │
│                                                          │
│  100% ┤                                                  │
│   80% ┤                        ●────●                   │
│   60% ┤              ●────●                             │
│   40% ┤   ●                                             │
│   20% ┤                                                  │
│    0% ┼───────────────────────────────────►             │
│       Baseline    Cycle 1    Cycle 2    Cycle 3          │
│                                                          │
│  Baseline: 28%   →   After 2 cycles: 67%   (+39pp)      │
│                                                          │
│  By difficulty:                                          │
│  Easy:    52% → 89%  (+37pp)                            │
│  Medium:  24% → 65%  (+41pp)                            │
│  Hard:     8% → 42%  (+34pp)                            │
│  Extreme:  0% → 12%  (+12pp)                            │
└─────────────────────────────────────────────────────────┘
```

### Page 2: Task Detail (before/after per task)

```
┌─────────────────────────────────────────────────────────┐
│  Task Performance                        Filter: [All ▼] │
├──────────────────────────┬────────┬──────┬──────────────┤
│  Task                    │ Diff   │ Base │ After        │
├──────────────────────────┼────────┼──────┼──────────────┤
│  Count unique words      │ Easy   │ PASS │ PASS   ✓     │
│  Parse CSV with awk      │ Medium │ FAIL │ PASS   ↑     │
│  Fix broken bash script  │ Hard   │ FAIL │ PASS   ↑     │
│  Compile kernel module   │ Extreme│ FAIL │ FAIL   ✗     │
│  ...                     │        │      │              │
└──────────────────────────┴────────┴──────┴──────────────┘
```

### Page 3: Training Progress (live during demo)

```
┌─────────────────────────────────────────────────────────┐
│  Training — Cycle 2                                      │
│                                                          │
│  Phase: GRPO  ████████████░░░░░░░░  Step 18/32          │
│                                                          │
│  GRPO Reward                                             │
│  1.0 ┤              ╭──────────────                     │
│  0.8 ┤        ╭─────╯                                   │
│  0.6 ┤   ╭────╯                                         │
│  0.4 ┤───╯                                              │
│      └──────────────────────────────►                   │
│         0     8     16    24    32                       │
│                                                          │
│  Rollout data:  84 successful / 280 attempts (30%)      │
│  SFT:  ✓ complete (44s)                                 │
│  GRPO: ◌ running...                                     │
└─────────────────────────────────────────────────────────┘
```

### Page 4: Trajectory Viewer (side-by-side)

```
┌──────────────────────────┬──────────────────────────────┐
│  BEFORE (Baseline)       │  AFTER (Cycle 2)             │
├──────────────────────────┼──────────────────────────────┤
│  Task: Extract 3rd field │  Task: Extract 3rd field     │
│  from space-delimited... │  from space-delimited...     │
│                          │                              │
│  > cat data.txt | awk    │  > awk '{print $3}' data.txt │
│    '{print $3}'          │  col3_val1                   │
│  (syntax error)          │  col3_val2                   │
│                          │  col3_val3                   │
│  > cat data.txt          │                              │
│    (dumps entire file)   │  GRADER: ✅ PASS             │
│                          │                              │
│  GRADER: ❌ FAIL         │                              │
└──────────────────────────┴──────────────────────────────┘
```

---

## Demo Script (5 minutes)

| Time | Action | Screen |
|---|---|---|
| 0:00 | "This is a Qwen3-8B running entirely on this DGX Spark — no cloud" | Overview: Baseline 28% |
| 0:30 | Show a failing task live — agent struggles with hard bash task | Trajectory: FAIL |
| 1:30 | "We run the agent on 70 tasks, keep only its correct solutions" | Training page: rollout data |
| 2:00 | "Then Unsloth GRPO trains the model on its own successes" | Training page: live loss curve |
| 3:30 | Training done, LoRA hot-swapped, re-eval runs | Overview: 28% → 67% |
| 4:00 | Same failing task now passes — show side-by-side | Trajectory viewer |
| 4:30 | "No cloud, no teacher model, no labeled data — just execution" | Architecture slide |

---

## Implementation Order

### Phase 1 — Foundation (Day 1)
1. `benchmark/tblite_loader.py` — download tasks from HuggingFace
2. `benchmark/docker_runner.py` — run tasks in local Docker (replace Modal)
3. `benchmark/grader.py` — binary pass/fail from test suite
4. `benchmark/task_split.py` — stratified 70/30 split, saved to `data/splits/`
5. Verify: can run 1 TBLite task end-to-end locally

### Phase 2 — Agent Loop (Day 1-2)
1. `agent/vllm_client.py` — OpenAI-compatible client for local vLLM
2. `agent/tools/bash_exec.py` — bash tool via Docker exec API
3. `agent/loop.py` — ReAct loop (max 15 turns, tool call → result → loop)
4. Verify: agent can complete easy TBLite tasks

### Phase 3 — Training Pipeline (Day 2-3)
1. `training/rollout_collector.py` — k=4 runs, filter successes, save JSONL
2. `training/sft_dataset.py` — format trajectories into chat template
3. `training/trainer.py` — Unsloth SFT + GRPO with Docker reward function
4. `training/vllm_manager.py` — pause/resume vLLM, hot-swap LoRA
5. Verify: full training cycle runs on DGX Spark without OOM

### Phase 4 — Orchestrator (Day 3)
1. `orchestrator.py` — ties everything together, writes `data/metrics.jsonl`
2. Verify: full baseline → rollout → train → eval cycle completes

### Phase 5 — Dashboard (Day 4)
1. `dashboard/server.py` — FastAPI with metrics, tasks, training status endpoints
2. `dashboard/frontend/` — React pages: Overview, Tasks, Training, Trajectory
3. Verify: dashboard shows real data from completed cycles

### Phase 6 — Demo Prep (Day 5)
1. Run 2 full cycles overnight, save results
2. Tune `configs/training.yaml` hyperparams for best improvement curve
3. `scripts/run_demo.sh` — one-command demo launcher
4. Record fallback screenshots in case of live demo issues

---

## Key Design Decisions

**No Atropos:** Unsloth GRPO runs standalone. No need for Atropos API server,
no Tinker dependency. The reward function calls Docker directly.

**No teacher model:** Self-consistency from own rollouts. Execution is the oracle.

**vLLM paused during training:** DGX Spark has 128GB unified memory — enough to
run both, but pausing vLLM gives Unsloth ~35GB headroom for GRPO.

**Stratified eval split:** Lock the 30 eval tasks before any training. Never change
them. This is what makes the improvement measurement credible.

**Docker over Modal:** All TBLite task containers run on local Docker daemon.
Task images pulled once during setup, cached locally.

**LoRA only (rank 16):** Full fine-tuning would require model merge between cycles.
LoRA adapters are small (~200MB) and vLLM can hot-swap them in <30s.

---

## Dependencies

```
# Core
python>=3.12
torch>=2.4.0
unsloth>=2026.3.0         # SFT + GRPO
trl>=0.12.0               # GRPOTrainer interface
transformers>=4.47.0
peft>=0.14.0
datasets                  # TBLite download from HuggingFace
vllm>=0.7.0               # Inference server (separate process)

# Agent + benchmark
docker                    # Docker SDK for Python (container management)
httpx                     # vLLM API client
fastapi + uvicorn         # Dashboard backend

# Frontend
node>=22
vite + react + tailwindcss + recharts
```
