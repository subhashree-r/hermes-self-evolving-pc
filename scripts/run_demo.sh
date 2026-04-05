#!/usr/bin/env bash
# 5-minute demo script — shows self-improvement live
# Requires: vLLM model downloaded, Docker running, TBLite tasks cached
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

echo "╔══════════════════════════════════════════════════════════════╗"
echo "║         Hermis — Local Self-Evolving Agent Demo              ║"
echo "╚══════════════════════════════════════════════════════════════╝"
echo ""

# ── Act 1: Start vLLM ─────────────────────────────────────────────
echo "▶ Act 1: Starting vLLM server (Qwen3-8B-AWQ)..."
python -c "
from training.vllm_manager import VLLMManager
mgr = VLLMManager()
mgr.start()
print('vLLM ready!')
" &
VLLM_PID=$!

# ── Act 2: Start dashboard ────────────────────────────────────────
echo "▶ Starting dashboard on http://localhost:7860 ..."
python -m dashboard.server &
DASH_PID=$!
sleep 2
echo "  Dashboard: http://localhost:7860"
echo ""

# ── Act 3: Baseline eval ──────────────────────────────────────────
echo "▶ Act 2: Running baseline evaluation (30 tasks)..."
python orchestrator.py baseline
echo ""

# ── Act 4: One training cycle ─────────────────────────────────────
echo "▶ Act 3: Running improvement cycle 1..."
echo "  This will:"
echo "   - Collect k=4 rollouts per training task"
echo "   - Run Unsloth SFT (~45s)"
echo "   - Run Unsloth GRPO with live Docker rewards (~3-5 min)"
echo "   - Hot-swap new LoRA adapter into vLLM"
python orchestrator.py cycle --cycle-n 1
echo ""

# ── Act 5: Show improvement ───────────────────────────────────────
echo "▶ Act 4: Results"
python -c "
from orchestrator import load_metrics
metrics = load_metrics()
if len(metrics) >= 2:
    base = metrics[0]
    latest = metrics[-1]
    base_rate = base.get('pass_rate') or base.get('pre_rate', 0)
    curr_rate = latest.get('post_rate') or latest.get('pass_rate', 0)
    delta = (curr_rate - base_rate) * 100
    print(f'  Baseline:  {base_rate:.1%}')
    print(f'  After C1:  {curr_rate:.1%}')
    print(f'  Improvement: {delta:+.1f} percentage points')
else:
    print('  Only 1 data point so far.')
"
echo ""
echo "▶ Dashboard: http://localhost:7860"
echo "  (All compute — model, data, training — ran locally on this machine)"
echo ""
echo "Press Ctrl+C to stop."
wait
