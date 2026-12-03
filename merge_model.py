"""Merge the LoRA adapter into the base model and save a full model.

Usage: python merge_model.py --base unsloth/llama-3.1-8b-bnb-4bit --adapter ./afyaplus-lora --out ./afyaplus-merged
"""
import argparse


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default="unsloth/llama-3.1-8b-bnb-4bit")
    ap.add_argument("--adapter", default="./afyaplus-lora")
    ap.add_argument("--out", default="./afyaplus-merged")
    args = ap.parse_args()

    from unsloth import FastLanguageModel
    model, tokenizer = FastLanguageModel.from_pretrained(
        model_name=args.base,
        max_seq_length=1024,
        load_in_4bit=True,
    )
    model = FastLanguageModel.for_inference(model)
    model.load_adapter(args.adapter)
    model.save_pretrained_merged(args.out, tokenizer, save_method="merged_16bit")
    print(f"Merged model saved to {args.out}")


if __name__ == "__main__":
    main()
