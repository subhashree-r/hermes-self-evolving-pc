"""FastAPI dashboard backend.

Endpoints:
  GET /api/metrics          → all cycle metrics from data/metrics.jsonl
  GET /api/metrics/latest   → most recent cycle metric
  GET /api/tasks            → eval task list + per-task latest results
  GET /api/training/status  → is training running? current cycle?
  GET /api/trajectory/{task_id}/{cycle}/{attempt}  → single trajectory
  GET /api/health           → vLLM health check pass-through
  POST /api/control/start   → trigger orchestrator (demo mode)

Static files (React build) served at /
"""
from __future__ import annotations

import json
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import uvicorn
import yaml
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

app = FastAPI(title="Hermis Dashboard", version="0.1.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

METRICS_PATH = Path("data/metrics.jsonl")
ROLLOUTS_DIR = Path("data/rollouts")
EVAL_TRAJ_DIR = Path("data/eval_trajectories")
SPLITS_DIR = Path("data/splits")
STATIC_DIR = Path("dashboard/frontend/dist")

_training_process: subprocess.Popen | None = None
_training_started_at: float | None = None


# ------------------------------------------------------------------ #
# Helpers                                                               #
# ------------------------------------------------------------------ #

def _load_metrics() -> list[dict]:
    if not METRICS_PATH.exists():
        return []
    lines = METRICS_PATH.read_text().splitlines()
    return [json.loads(l) for l in lines if l.strip()]


def _load_eval_tasks() -> list[dict]:
    p = SPLITS_DIR / "eval_tasks.json"
    if not p.exists():
        return []
    return json.loads(p.read_text())


def _load_task_results() -> dict[str, list[dict]]:
    """Map task_id → list of result dicts across cycles."""
    task_results: dict[str, list] = {}
    for metric in _load_metrics():
        cycle = metric.get("cycle", 0)
        for phase in ("pre", "post"):
            key = f"{phase}_results"
            for r in metric.get(key, []):
                tid = r["task_id"]
                task_results.setdefault(tid, [])
                task_results[tid].append({
                    "cycle": cycle,
                    "phase": phase,
                    "passed": r["passed"],
                    "elapsed_s": r.get("elapsed_s", 0),
                })
    return task_results


def _rollout_path(task_id: str, cycle_n: int) -> Path | None:
    p = ROLLOUTS_DIR / f"cycle{cycle_n}" / f"{task_id}.json"
    return p if p.exists() else None


# ------------------------------------------------------------------ #
# API routes                                                            #
# ------------------------------------------------------------------ #

@app.get("/api/metrics")
def get_metrics() -> list[dict]:
    return _load_metrics()


@app.get("/api/metrics/latest")
def get_latest_metric() -> dict:
    metrics = _load_metrics()
    if not metrics:
        raise HTTPException(404, "No metrics yet — run baseline first")
    return metrics[-1]


@app.get("/api/metrics/summary")
def get_summary() -> dict:
    """Return concise improvement summary across all cycles."""
    metrics = _load_metrics()
    if not metrics:
        return {"cycles": 0, "baseline": None, "latest": None, "delta_pp": 0}
    baseline = next((m for m in metrics if m.get("cycle") == 0), None)
    latest = metrics[-1]
    base_rate = baseline.get("pass_rate") or baseline.get("pre_rate", 0) if baseline else 0
    curr_rate = latest.get("post_rate") or latest.get("pass_rate", 0)
    return {
        "cycles": max(m.get("cycle", 0) for m in metrics),
        "baseline_rate": base_rate,
        "current_rate": curr_rate,
        "total_delta_pp": (curr_rate - base_rate) * 100,
        "per_cycle": [
            {
                "cycle": m.get("cycle"),
                "pre_rate": m.get("pre_rate") or m.get("pass_rate"),
                "post_rate": m.get("post_rate"),
                "delta_pp": m.get("delta_pp"),
            }
            for m in metrics
        ],
    }


@app.get("/api/tasks")
def get_tasks() -> list[dict]:
    """Return eval tasks with latest pass/fail status."""
    tasks = _load_eval_tasks()
    results = _load_task_results()
    enriched = []
    for t in tasks:
        tid = t["id"]
        history = results.get(tid, [])
        latest = history[-1] if history else None
        enriched.append({
            **t,
            "latest_passed": latest["passed"] if latest else None,
            "latest_cycle": latest["cycle"] if latest else None,
            "history": history,
        })
    return enriched


@app.get("/api/trajectory/{task_id}/{cycle_n}/{attempt}")
def get_trajectory(task_id: str, cycle_n: int, attempt: int) -> dict:
    rollout_file = _rollout_path(task_id, cycle_n)
    if not rollout_file:
        raise HTTPException(404, f"No rollout for {task_id} cycle {cycle_n}")
    data = json.loads(rollout_file.read_text())
    all_rollouts = data.get("successes", []) + data.get("failures", [])
    for r in all_rollouts:
        if r.get("attempt") == attempt:
            return r
    raise HTTPException(404, f"Attempt {attempt} not found for {task_id}")


# ------------------------------------------------------------------ #
# Compare: before vs after                                              #
# ------------------------------------------------------------------ #

def _eval_traj_labels() -> list[str]:
    """Return sorted list of saved eval trajectory labels."""
    if not EVAL_TRAJ_DIR.exists():
        return []
    return sorted(d.name for d in EVAL_TRAJ_DIR.iterdir() if d.is_dir())


def _load_eval_traj(label: str, task_id: str) -> dict | None:
    p = EVAL_TRAJ_DIR / label / f"{task_id}.json"
    if not p.exists():
        return None
    return json.loads(p.read_text())


def _strip_trajectory(traj: list[dict], max_chars: int = 800) -> list[dict]:
    """Trim long tool observations so the UI stays readable."""
    out = []
    for msg in traj:
        m = dict(msg)
        if m.get("role") == "tool" and len(m.get("content", "")) > max_chars:
            m["content"] = m["content"][:max_chars] + f"\n… [{len(msg['content']) - max_chars} chars]"
        out.append(m)
    return out


@app.get("/api/compare")
def get_compare(
    before_label: str | None = None,
    after_label: str | None = None,
    only_flips: bool = True,
) -> dict:
    """
    Return side-by-side before/after trajectories for eval tasks.

    Defaults to comparing the earliest saved label vs the latest.
    only_flips=true (default): only return tasks that changed pass/fail status.

    Response:
      {
        before_label, after_label,
        all_labels: [...],
        examples: [
          {
            task_id, instruction, difficulty, category,
            before: {passed, elapsed_s, trajectory, grade},
            after:  {passed, elapsed_s, trajectory, grade},
            flip: "fail→pass" | "pass→fail" | "same_pass" | "same_fail"
          }, ...
        ]
      }
    """
    labels = _eval_traj_labels()
    if not labels:
        return {"before_label": None, "after_label": None, "all_labels": [], "examples": []}

    before_label = before_label or labels[0]
    after_label = after_label or labels[-1]

    if before_label not in labels:
        raise HTTPException(400, f"Unknown label '{before_label}'. Available: {labels}")
    if after_label not in labels:
        raise HTTPException(400, f"Unknown label '{after_label}'. Available: {labels}")

    tasks = _load_eval_tasks()
    task_meta = {t["id"]: t for t in tasks}

    examples = []
    for task in tasks:
        tid = task["id"]
        before = _load_eval_traj(before_label, tid)
        after = _load_eval_traj(after_label, tid)
        if before is None or after is None:
            continue

        before_pass = before.get("passed", False)
        after_pass = after.get("passed", False)

        if before_pass and after_pass:
            flip = "same_pass"
        elif not before_pass and not after_pass:
            flip = "same_fail"
        elif not before_pass and after_pass:
            flip = "fail→pass"
        else:
            flip = "pass→fail"

        if only_flips and flip in ("same_pass", "same_fail"):
            continue

        examples.append({
            "task_id": tid,
            "instruction": task.get("instruction", ""),
            "difficulty": task.get("difficulty", ""),
            "category": task.get("category", ""),
            "flip": flip,
            "before": {
                "passed": before_pass,
                "elapsed_s": before.get("elapsed_s", 0),
                "grade": before.get("grade", {}),
                "trajectory": _strip_trajectory(before.get("trajectory", [])),
            },
            "after": {
                "passed": after_pass,
                "elapsed_s": after.get("elapsed_s", 0),
                "grade": after.get("grade", {}),
                "trajectory": _strip_trajectory(after.get("trajectory", [])),
            },
        })

    # Sort: fail→pass first (most interesting), then pass→fail, then rest
    order = {"fail→pass": 0, "pass→fail": 1, "same_pass": 2, "same_fail": 3}
    examples.sort(key=lambda e: (order.get(e["flip"], 9), e["difficulty"]))

    return {
        "before_label": before_label,
        "after_label": after_label,
        "all_labels": labels,
        "examples": examples,
    }


@app.get("/api/training/status")
def training_status() -> dict:
    global _training_process, _training_started_at
    if _training_process is None:
        return {"running": False, "elapsed_s": 0}
    poll = _training_process.poll()
    if poll is not None:
        _training_process = None
        return {"running": False, "exit_code": poll}
    elapsed = time.time() - (_training_started_at or time.time())
    return {"running": True, "elapsed_s": elapsed}


@app.post("/api/control/start")
def start_training(cycles: int = 1) -> dict:
    """Start orchestrator in background (demo convenience)."""
    global _training_process, _training_started_at
    if _training_process and _training_process.poll() is None:
        return {"status": "already_running"}
    cmd = [sys.executable, "-m", "orchestrator", "run"]
    _training_process = subprocess.Popen(cmd)
    _training_started_at = time.time()
    return {"status": "started", "pid": _training_process.pid}


@app.get("/api/health")
def health() -> dict:
    """Check vLLM health."""
    try:
        import httpx
        cfg = yaml.safe_load(Path("configs/model.yaml").read_text())
        resp = httpx.get(
            f"http://{cfg['vllm_host']}:{cfg['vllm_port']}/v1/models", timeout=3.0
        )
        vllm_ok = resp.status_code == 200
    except Exception:
        vllm_ok = False
    return {"status": "ok", "vllm": vllm_ok, "timestamp": time.time()}


# ------------------------------------------------------------------ #
# Static file serving (React frontend)                                  #
# ------------------------------------------------------------------ #

if STATIC_DIR.exists():
    app.mount("/assets", StaticFiles(directory=str(STATIC_DIR / "assets")), name="assets")

    @app.get("/{full_path:path}")
    def catch_all(full_path: str) -> FileResponse:
        index = STATIC_DIR / "index.html"
        return FileResponse(str(index))
else:
    @app.get("/")
    def root() -> dict:
        return {
            "message": "Dashboard backend running. Build the React frontend first.",
            "docs": "/docs",
        }


# ------------------------------------------------------------------ #
# Entry point                                                           #
# ------------------------------------------------------------------ #

def main() -> None:
    uvicorn.run(
        "dashboard.server:app",
        host="0.0.0.0",
        port=7860,
        reload=False,
        log_level="info",
    )


if __name__ == "__main__":
    main()
