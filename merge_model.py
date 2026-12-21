"""Merge the LoRA adapter into the base model and save a full 16-bit model.

Usage (on the GPU machine): python merge_model.py
Reads afyaplus-lora/ and writes afyaplus-merged/
"""
from unsloth import FastLanguageModel

ADAPTER = "afyaplus-lora"
OUT = "afyaplus-merged"

# Unsloth reads the base model name from the adapter config and loads both
model, tokenizer = FastLanguageModel.from_pretrained(
    model_name=ADAPTER, max_seq_length=1024, load_in_4bit=True)
model.save_pretrained_merged(OUT, tokenizer, save_method="merged_16bit")
print(f"Merged model saved to {OUT}/")
