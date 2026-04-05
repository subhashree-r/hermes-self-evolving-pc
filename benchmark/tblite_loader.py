"""Download and cache TBLite tasks from HuggingFace.

Dataset: NousResearch/openthoughts-tblite (100 tasks)
Schema:
  task_name      → id
  instruction    → instruction
  docker_image   → docker_image  (nousresearch/tblite-{name}:latest)
  category       → category
  difficulty     → difficulty    (normalised to easy/medium/hard/expert)
  test_sh        → test_sh       (bash script that runs pytest /tests/)
  tests_tar      → tests_tar     (base64 gzipped tar: test.sh + test_outputs.py)
  environment_tar → (Dockerfile only, not needed at runtime — dropped)
  agent_timeout_sec → agent_timeout_sec
"""
from __future__ import annotations

import json
import random
from collections import defaultdict
from pathlib import Path
from typing import Any

import yaml


def load_config() -> dict:
    return yaml.safe_load(Path("configs/benchmark.yaml").read_text())["tblite"]


def _normalize_difficulty(raw: str) -> str:
    """Map dataset difficulty labels to canonical set: easy/medium/hard/expert."""
    mapping = {
        "easy": "easy",
        "medium": "medium",
        "hard": "hard",
        "Hard": "hard",
        "very-hard": "expert",
        "expert": "expert",
    }
    return mapping.get(raw, "medium")


def download_tasks(cache_dir: str = "data/tasks") -> list[dict]:
    """Download TBLite tasks from HuggingFace and cache locally."""
    from datasets import load_dataset

    cache_path = Path(cache_dir) / "tblite_tasks.json"
    if cache_path.exists():
        print(f"Loading cached tasks from {cache_path}")
        return json.loads(cache_path.read_text())

    cfg = load_config()
    print(f"Downloading TBLite from HuggingFace ({cfg['hf_dataset']})...")
    ds = load_dataset(cfg["hf_dataset"], split=cfg.get("hf_split", "train"))

    tasks = []
    for item in ds:
        task: dict[str, Any] = {
            "id": item["task_name"],
            "instruction": item.get("instruction", ""),
            "docker_image": item.get("docker_image", "ubuntu:22.04"),
            "category": item.get("category", "general"),
            "difficulty": _normalize_difficulty(item.get("difficulty", "medium")),
            "test_sh": item.get("test_sh", ""),
            "tests_tar": item.get("tests_tar", ""),   # base64 gzipped tar → /tests/
            "agent_timeout_sec": item.get("agent_timeout_sec", 900.0),
        }
        tasks.append(task)

    cache_path.parent.mkdir(parents=True, exist_ok=True)
    cache_path.write_text(json.dumps(tasks, indent=2))
    print(f"Downloaded {len(tasks)} tasks → {cache_path}")
    return tasks


def make_stratified_split(
    tasks: list[dict],
    eval_counts: dict[str, int],
    splits_dir: str = "data/splits",
    seed: int = 42,
) -> tuple[list[dict], list[dict]]:
    """Split tasks into eval (held-out) and train pools.

    Stratified by difficulty so each level is represented in eval.
    Eval split is fixed forever — never changes between cycles.
    """
    splits_dir_path = Path(splits_dir)
    eval_path = splits_dir_path / "eval_tasks.json"
    train_path = splits_dir_path / "train_tasks.json"

    if eval_path.exists() and train_path.exists():
        print("Loading existing task split...")
        eval_tasks = json.loads(eval_path.read_text())
        train_tasks = json.loads(train_path.read_text())
        print(f"  eval={len(eval_tasks)} train={len(train_tasks)}")
        return eval_tasks, train_tasks

    print("Creating stratified task split...")
    random.seed(seed)

    by_difficulty: dict[str, list[dict]] = defaultdict(list)
    for t in tasks:
        by_difficulty[t["difficulty"]].append(t)

    eval_tasks = []
    for diff, count in eval_counts.items():
        pool = list(by_difficulty.get(diff, []))
        random.shuffle(pool)
        selected = pool[:count]
        eval_tasks.extend(selected)
        print(f"  eval {diff}: {len(selected)}/{count} requested")

    eval_ids = {t["id"] for t in eval_tasks}
    train_tasks = [t for t in tasks if t["id"] not in eval_ids]

    splits_dir_path.mkdir(parents=True, exist_ok=True)
    eval_path.write_text(json.dumps(eval_tasks, indent=2))
    train_path.write_text(json.dumps(train_tasks, indent=2))
    print(f"Split saved: eval={len(eval_tasks)} train={len(train_tasks)}")
    return eval_tasks, train_tasks


def load_split() -> tuple[list[dict], list[dict]]:
    """Load pre-computed split. Raises if split doesn't exist yet."""
    eval_path = Path("data/splits/eval_tasks.json")
    train_path = Path("data/splits/train_tasks.json")
    if not eval_path.exists():
        raise FileNotFoundError("Run setup first: python -m benchmark.tblite_loader")
    return json.loads(eval_path.read_text()), json.loads(train_path.read_text())


if __name__ == "__main__":
    cfg = load_config()
    tasks = download_tasks(cfg["cache_dir"])
    eval_tasks, train_tasks = make_stratified_split(
        tasks,
        eval_counts=cfg["eval_difficulty_counts"],
        splits_dir=cfg["splits_dir"],
    )
    print(f"\nReady: {len(eval_tasks)} eval tasks, {len(train_tasks)} train tasks")

    from collections import Counter
    print("\nEval difficulty breakdown:")
    for d, c in Counter(t["difficulty"] for t in eval_tasks).most_common():
        print(f"  {d}: {c}")
    print("\nTrain category breakdown (top 10):")
    for cat, c in Counter(t["category"] for t in train_tasks).most_common(10):
        print(f"  {cat}: {c}")
