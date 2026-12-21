"""Validate the curated dataset and split it 80/10/10 into train, val and test.

Usage: python data_prep.py
Reads data/afyaplus_curated.jsonl and writes data/train.jsonl, data/val.jsonl,
data/test.jsonl and data/validation_report.txt
"""
import json
import random
from collections import Counter
from pathlib import Path

DATA = Path(__file__).parent / "data"
RAW = DATA / "afyaplus_curated.jsonl"
MIN_TOKENS, MAX_TOKENS = 20, 1024  # max matches max_seq_length in fine_tune.py


def approx_tokens(text):
    # rough rule: 1 token is about 4 characters of English text
    return len(text) // 4


def validate(row, line_no):
    errors = []
    msgs = row.get("messages")
    if not isinstance(msgs, list) or len(msgs) != 3:
        return [f"line {line_no}: needs exactly 3 messages"]
    if [m.get("role") for m in msgs] != ["system", "user", "assistant"]:
        errors.append(f"line {line_no}: roles must be system, user, assistant")
    for m in msgs:
        if not str(m.get("content", "")).strip():
            errors.append(f"line {line_no}: empty {m.get('role')} message")
    if not row.get("source"):
        errors.append(f"line {line_no}: missing source")
    tokens = approx_tokens(" ".join(m["content"] for m in msgs))
    if not MIN_TOKENS <= tokens <= MAX_TOKENS:
        errors.append(f"line {line_no}: {tokens} tokens is outside {MIN_TOKENS}-{MAX_TOKENS}")
    return errors


def main():
    lines = [l for l in RAW.read_text().splitlines() if l.strip()]
    rows, errors = [], []
    for i, line in enumerate(lines, 1):
        try:
            row = json.loads(line)
        except json.JSONDecodeError as e:
            errors.append(f"line {i}: bad JSON ({e})")
            continue
        errors += validate(row, i)
        rows.append(row)

    questions = [r["messages"][1]["content"].strip().lower() for r in rows]
    dupes = [q for q, c in Counter(questions).items() if c > 1]
    errors += [f"duplicate question: {q}" for q in dupes]

    tokens = [approx_tokens(" ".join(m["content"] for m in r["messages"])) for r in rows]

    random.seed(42)
    random.shuffle(rows)
    n = len(rows)
    n_train, n_val = int(n * 0.8), int(n * 0.1)
    splits = {"train": rows[:n_train], "val": rows[n_train:n_train + n_val], "test": rows[n_train + n_val:]}

    for name, part in splits.items():
        with (DATA / f"{name}.jsonl").open("w") as f:
            for r in part:
                f.write(json.dumps({"messages": r["messages"]}, ensure_ascii=False) + "\n")

    report = [
        "AfyaPlus dataset validation report",
        "==================================",
        f"Examples: {n}",
        f"Errors: {len(errors)}",
        *errors,
        f"Approx tokens per example: min {min(tokens)}, max {max(tokens)}, mean {sum(tokens) / n:.0f}",
        f"Allowed token range: {MIN_TOKENS}-{MAX_TOKENS}",
        "Examples per category:",
        *[f"  {k}: {v}" for k, v in Counter(r["category"] for r in rows).items()],
        "Split (80/10/10):",
        *[f"  {k}: {len(v)}" for k, v in splits.items()],
    ]
    (DATA / "validation_report.txt").write_text("\n".join(report) + "\n")
    print("\n".join(report))


if __name__ == "__main__":
    main()
