"""Split dataset.jsonl into train/val/test (80/10/10).

Usage: python data_prep.py
"""
import json
import random
from pathlib import Path

BASE = Path(__file__).parent
DATA = BASE / "data"
random.seed(42)

examples = [json.loads(l) for l in (DATA / "dataset.jsonl").read_text().splitlines() if l.strip()]
random.shuffle(examples)

n = len(examples)
n_train = int(n * 0.8)
n_val = int(n * 0.1)
train, val, test = examples[:n_train], examples[n_train:n_train + n_val], examples[n_train + n_val:]

for name, rows in [("train", train), ("val", val), ("test", test)]:
    out = DATA / f"{name}.jsonl"
    with out.open("w") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"{name}: {len(rows)} examples -> {out}")
