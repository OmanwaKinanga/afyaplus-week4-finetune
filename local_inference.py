"""Run the merged AfyaPlus model locally for a quick sanity check.

Usage: python local_inference.py --model ./afyaplus-merged
Then type questions; type 'quit' to exit.
"""
import argparse


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="./afyaplus-merged")
    args = ap.parse_args()

    from transformers import AutoModelForCausalLM, AutoTokenizer
    import torch

    tok = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForCausalLM.from_pretrained(
        args.model, torch_dtype=torch.float16, device_map="auto"
    )

    system = ("You are the AfyaPlus Health clinic assistant. Be polite, concise "
              "and accurate. Always verify insurance cover before confirming "
              "bookings, and tell callers to go to A&E immediately for emergencies.")

    history = []
    while True:
        user = input("\nYou: ").strip()
        if user.lower() in ("quit", "exit"):
            break
        history.append({"role": "user", "content": user})
        prompt = system + "\n"
        for m in history:
            prompt += f"{m['role'].upper()}: {m['content']}\n"
        prompt += "ASSISTANT:"
        inputs = tok(prompt, return_tensors="pt").to(model.device)
        out = model.generate(**inputs, max_new_tokens=200, do_sample=False)
        reply = tok.decode(out[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True).strip()
        history.append({"role": "assistant", "content": reply})
        print(f"\nAfyaPlus: {reply}")


if __name__ == "__main__":
    main()
