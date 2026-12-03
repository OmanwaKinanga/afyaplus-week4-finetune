"""Evaluate base LLaMA 3.1 8B vs the fine-tuned AfyaPlus model.

Runs the 20-example test split through both models and scores with the
same LLM-judge used in Capstone 3. Writes comparison_results.csv.

Usage: python evaluate_models.py --base ./afyaplus-merged --finetuned ./afyaplus-merged-ft
"""
import argparse
import csv
import json
from pathlib import Path

BASE_DIR = Path(__file__).parent


def load_jsonl(path):
    return [json.loads(l) for l in Path(path).read_text().splitlines() if l.strip()]


def generate(model_dir, prompt, tok, model):
    import torch
    inputs = tok(prompt, return_tensors="pt").to(model.device)
    out = model.generate(**inputs, max_new_tokens=200, do_sample=False)
    return tok.decode(out[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True).strip()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default="unsloth/llama-3.1-8b-bnb-4bit")
    ap.add_argument("--finetuned", default="./afyaplus-merged-ft")
    ap.add_argument("--test", default="data/test.jsonl")
    ap.add_argument("--judge", default="gpt-4o-mini")
    args = ap.parse_args()

    from transformers import AutoModelForCausalLM, AutoTokenizer
    import torch
    from openai import OpenAI
    from dotenv import load_dotenv

    load_dotenv()
    judge_client = OpenAI()

    test = load_jsonl(BASE_DIR / args.test)
    system = test[0]["messages"][0]["content"]

    results = []
    for name, path in [("base", args.base), ("fine_tuned", args.finetuned)]:
        print(f"loading {name} from {path}")
        tok = AutoTokenizer.from_pretrained(path)
        model = AutoModelForCausalLM.from_pretrained(
            path, torch_dtype=torch.float16, device_map="auto"
        )
        for i, ex in enumerate(test):
            user = ex["messages"][1]["content"]
            ref = ex["messages"][2]["content"]
            prompt = f"{system}\nUSER: {user}\nASSISTANT:"
            ans = generate(path, prompt, tok, model)
            # judge
            jr = judge_client.chat.completions.create(
                model=args.judge,
                messages=[{"role": "user", "content": (
                    f"Question: {user}\nReference: {ref}\nAnswer: {ans}\n\n"
                    "Score 0-1 for correctness, groundedness, relevance, helpfulness. "
                    "Reply ONLY JSON: {\"correctness\":x,\"groundedness\":x,\"relevance\":x,\"helpfulness\":x}")}],
                temperature=0, max_tokens=150,
            )
            raw = jr.choices[0].message.content.strip().strip("`").removeprefix("json").strip()
            try:
                scores = json.loads(raw)
            except json.JSONDecodeError:
                scores = {k: 0 for k in ("correctness", "groundedness", "relevance", "helpfulness")}
            results.append({
                "model": name, "example_id": i, "question": user,
                "answer": ans, "reference": ref, **scores,
            })
            print(f"  [{name}] {i+1}/{len(test)}")
        del model

    out = BASE_DIR / "comparison_results.csv"
    with out.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=results[0].keys())
        w.writeheader()
        w.writerows(results)

    # aggregate
    for name in ("base", "fine_tuned"):
        rows = [r for r in results if r["model"] == name]
        for k in ("correctness", "groundedness", "relevance", "helpfulness"):
            avg = sum(r[k] for r in rows) / len(rows)
            print(f"{name} avg {k}: {avg:.3f}")
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
