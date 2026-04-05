"""Survey all 100 TBLite tasks to find simplest ones.
Run: python scripts/survey_tasks.py (no docker needed)
"""
import sys
sys.path.insert(0, ".")
from benchmark.tblite_loader import load_split

eval_tasks, train_tasks = load_split()
all_tasks = eval_tasks + train_tasks

print(f"Total tasks: {len(all_tasks)}")
print(f"Eval: {len(eval_tasks)}, Train: {len(train_tasks)}")

# Show difficulty distribution
from collections import Counter
diff_counts = Counter(t["difficulty"] for t in all_tasks)
print(f"\nDifficulty distribution: {dict(diff_counts)}")

# Show category distribution
cat_counts = Counter(t.get("category","?") for t in all_tasks)
print(f"\nCategory distribution:")
for cat, n in sorted(cat_counts.items(), key=lambda x: -x[1]):
    print(f"  {cat}: {n}")

# Show all easy tasks with their instructions (first 200 chars)
print(f"\n{'='*60}")
print("ALL EASY TASKS:")
print("="*60)
easy_tasks = [t for t in all_tasks if t["difficulty"] == "easy"]
for t in easy_tasks:
    print(f"\n--- {t['id']} ---")
    print(f"  category: {t.get('category','?')}")
    print(f"  instruction[:300]: {t['instruction'][:300]}")
    print(f"  instruction_len: {len(t['instruction'])}")
    # Check if it has a simple test
    test_sh = t.get("test_sh","")
    print(f"  test_sh_len: {len(test_sh)}")
