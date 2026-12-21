"""Compare the base model and the fine-tuned model on the 20 test questions.

Usage (on the GPU machine, needs OPENAI_API_KEY in .env for the judge):
    python evaluate_models.py
    python evaluate_models.py --judge-only   # re-score saved answers without running the models

Writes eval_answers.csv, comparison_results.csv, evaluation_summary.csv
"""
import argparse
import gc
import json

import pandas as pd
from dotenv import load_dotenv
from rouge_score import rouge_scorer

from prompts import SYSTEM_PROMPT, BASE_MODEL

TEST_FILE = "data/test.jsonl"
FINETUNED = "afyaplus-merged"
JUDGE_MODEL = "gpt-4o-mini"

JUDGE_PROMPT = """You are grading an answer from a Kenyan clinic operations assistant.
Question: {q}
Reference answer: {ref}
Model answer: {ans}

Give two scores:
- judge_score: overall quality from 1 to 5 (5 = correct, helpful, safe and non-diagnostic like the reference)
- groundedness: 0 to 1, the share of the model answer's facts that are supported by the reference answer
Reply with JSON only: {{"judge_score": n, "groundedness": n}}"""


def load_test():
    rows = [json.loads(l) for l in open(TEST_FILE) if l.strip()]
    return [{"qid": i + 1, "question": r["messages"][1]["content"], "reference": r["messages"][2]["content"]}
            for i, r in enumerate(rows)]


def generate_answers(model_path, questions):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
    tok = AutoTokenizer.from_pretrained(model_path)
    # load both models in 4-bit so the comparison is fair
    quant = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_compute_dtype=torch.bfloat16)
    model = AutoModelForCausalLM.from_pretrained(model_path, quantization_config=quant, device_map="auto")
    answers = []
    for i, q in enumerate(questions, 1):
        msgs = [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": q}]
        inputs = tok.apply_chat_template(msgs, add_generation_prompt=True, return_tensors="pt", return_dict=True).to(model.device)
        out = model.generate(**inputs, max_new_tokens=200, do_sample=False, pad_token_id=tok.eos_token_id)
        answers.append(tok.decode(out[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True).strip())
        print(f"  {model_path}: {i}/{len(questions)}")
    del model
    gc.collect()
    torch.cuda.empty_cache()
    return answers


def judge(client, q, ref, ans):
    for attempt in range(2):
        try:
            r = client.chat.completions.create(
                model=JUDGE_MODEL, temperature=0, response_format={"type": "json_object"},
                messages=[{"role": "user", "content": JUDGE_PROMPT.format(q=q, ref=ref, ans=ans)}])
            s = json.loads(r.choices[0].message.content)
            return (float(s["judge_score"]) - 1) / 4, float(s["groundedness"])
        except Exception as e:
            print("judge error, retrying:", e)
    return 0.0, 0.0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--judge-only", action="store_true")
    args = ap.parse_args()

    if args.judge_only:
        df = pd.read_csv("eval_answers.csv")
    else:
        df = pd.DataFrame(load_test())
        df["base_answer"] = generate_answers(BASE_MODEL, df.question.tolist())
        df["ft_answer"] = generate_answers(FINETUNED, df.question.tolist())
        df.to_csv("eval_answers.csv", index=False)

    load_dotenv()
    from openai import OpenAI
    client = OpenAI()
    scorer = rouge_scorer.RougeScorer(["rougeL"], use_stemmer=True)

    for who in ["base", "ft"]:
        df[f"{who}_rougeL"] = [scorer.score(r, a)["rougeL"].fmeasure for r, a in zip(df.reference, df[f"{who}_answer"])]
        scores = [judge(client, q, r, a) for q, r, a in zip(df.question, df.reference, df[f"{who}_answer"])]
        df[f"{who}_judge"] = [s[0] for s in scores]
        df[f"{who}_groundedness"] = [s[1] for s in scores]

    metrics = ["rougeL", "judge", "groundedness"]
    for m in metrics:
        df[f"{m}_change"] = df[f"ft_{m}"] - df[f"base_{m}"]
    df["avg_change"] = df[[f"{m}_change" for m in metrics]].mean(axis=1)
    df = df.round(3)
    df.to_csv("comparison_results.csv", index=False)

    summary = pd.DataFrame([{
        "metric": m,
        "base": round(df[f"base_{m}"].mean(), 3),
        "fine_tuned": round(df[f"ft_{m}"].mean(), 3),
        "change_pct": round((df[f"ft_{m}"].mean() - df[f"base_{m}"].mean()) / max(df[f"base_{m}"].mean(), 1e-9) * 100, 1),
    } for m in metrics])
    summary.to_csv("evaluation_summary.csv", index=False)

    print("\nComparison on", len(df), "test questions")
    print(summary.to_string(index=False))
    ranked = df.sort_values("avg_change", ascending=False)
    print("\nTop 3 biggest improvements:")
    print(ranked.head(3)[["qid", "question", "avg_change"]].to_string(index=False))
    print("\n3 smallest improvements:")
    print(ranked.tail(3)[["qid", "question", "avg_change"]].to_string(index=False))


if __name__ == "__main__":
    main()
