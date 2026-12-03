"""QLoRA fine-tune of LLaMA 3.1 8B on the AfyaPlus dataset.

Runs on Nebius (or any GPU instance with enough VRAM, ~16GB+).
Uses Unsloth for memory efficiency if available, otherwise plain HF Trainer.

Usage (on the GPU instance):
    pip install unsloth datasets trl peft bitsandbytes accelerate
    python fine_tune.py --data data/train.jsonl --out ./afyaplus-lora
"""
import argparse
import json
from pathlib import Path


def load_jsonl(path):
    return [json.loads(l) for l in Path(path).read_text().splitlines() if l.strip()]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/train.jsonl")
    ap.add_argument("--base", default="unsloth/llama-3.1-8b-bnb-4bit")
    ap.add_argument("--out", default="./afyaplus-lora")
    ap.add_argument("--epochs", type=float, default=3)
    ap.add_argument("--lr", type=float, default=2e-4)
    args = ap.parse_args()

    from unsloth import FastLanguageModel
    from trl import SFTTrainer, SFTConfig

    model, tokenizer = FastLanguageModel.from_pretrained(
        model_name=args.base,
        max_seq_length=1024,
        load_in_4bit=True,
    )
    model = FastLanguageModel.get_peft_model(
        model,
        r=16,
        lora_alpha=32,
        lora_dropout=0.05,
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj",
                        "gate_proj", "up_proj", "down_proj"],
    )

    def fmt(example):
        text = ""
        for m in example["messages"]:
            role = {"system": "system", "user": "user", "assistant": "assistant"}[m["role"]]
            text += f"<|start_header_id|>{role}<|end_header_id|>\n{m['content']}<|eot_id|>\n"
        return {"text": text}

    from datasets import Dataset
    rows = load_jsonl(args.data)
    ds = Dataset.from_list([fmt(r) for r in rows])

    trainer = SFTTrainer(
        model=model,
        tokenizer=tokenizer,
        train_dataset=ds,
        args=SFTConfig(
            output_dir=args.out,
            num_train_epochs=args.epochs,
            learning_rate=args.lr,
            per_device_train_batch_size=4,
            gradient_accumulation_steps=4,
            logging_steps=10,
            save_strategy="epoch",
            fp16=True,
        ),
    )
    trainer.train()
    model.save_pretrained(args.out)
    tokenizer.save_pretrained(args.out)
    print(f"LoRA adapter saved to {args.out}")


if __name__ == "__main__":
    main()
