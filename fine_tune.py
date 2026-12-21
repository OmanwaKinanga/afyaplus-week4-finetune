"""QLoRA fine-tune of LLaMA 3.1 8B Instruct on the AfyaPlus dataset.

Run on the GPU machine (inside tmux):
    python fine_tune.py

Saves the LoRA adapter to afyaplus-lora/, and trainer_state.json and
training_info.json to the project folder.
"""
import json
import time

import torch
from unsloth import FastLanguageModel, is_bfloat16_supported
from unsloth.chat_templates import get_chat_template
from datasets import load_dataset
from trl import SFTTrainer, SFTConfig

from prompts import BASE_MODEL

# Hyperparameters and why they were chosen
MAX_SEQ_LENGTH = 1024   # longest example is far below this, so nothing gets cut off
LORA_R = 16             # adapter rank: enough capacity for style + domain facts, still small (about 40M params)
LORA_ALPHA = 16         # alpha = r keeps the update scale at 1.0, the usual safe default
LORA_DROPOUT = 0        # small dataset trains for few steps; Unsloth is fastest with dropout 0
TARGET_MODULES = ["q_proj", "k_proj", "v_proj", "o_proj",   # attention layers
                  "gate_proj", "up_proj", "down_proj"]      # MLP layers, so the model learns domain wording
BATCH_SIZE = 4          # fits in 24 GB VRAM with a 4-bit 8B model
GRAD_ACCUM = 2          # effective batch of 8 -> 20 steps per epoch on 160 examples
EPOCHS = 3              # 160 examples: 1 epoch underfits, more than 3 starts memorising
LEARNING_RATE = 2e-4    # standard QLoRA learning rate for 8B models
WARMUP_STEPS = 5        # short warmup so the first updates are not too big
WEIGHT_DECAY = 0.01     # light regularisation against overfitting
EVAL_STEPS = 5          # check validation loss 12 times so the curve shows over/underfitting
SEED = 42


def main():
    start = time.time()
    model, tokenizer = FastLanguageModel.from_pretrained(
        model_name=BASE_MODEL, max_seq_length=MAX_SEQ_LENGTH, load_in_4bit=True)
    tokenizer = get_chat_template(tokenizer, chat_template="llama-3.1")
    model = FastLanguageModel.get_peft_model(
        model, r=LORA_R, lora_alpha=LORA_ALPHA, lora_dropout=LORA_DROPOUT,
        target_modules=TARGET_MODULES, bias="none",
        use_gradient_checkpointing="unsloth", random_state=SEED)

    def to_text(example):
        return {"text": tokenizer.apply_chat_template(example["messages"], tokenize=False)}

    train = load_dataset("json", data_files="data/train.jsonl", split="train").map(to_text)
    val = load_dataset("json", data_files="data/val.jsonl", split="train").map(to_text)

    trainer = SFTTrainer(
        model=model,
        processing_class=tokenizer,
        train_dataset=train,
        eval_dataset=val,
        args=SFTConfig(
            dataset_text_field="text",
            max_length=MAX_SEQ_LENGTH,
            per_device_train_batch_size=BATCH_SIZE,
            per_device_eval_batch_size=BATCH_SIZE,
            gradient_accumulation_steps=GRAD_ACCUM,
            num_train_epochs=EPOCHS,
            learning_rate=LEARNING_RATE,
            warmup_steps=WARMUP_STEPS,
            weight_decay=WEIGHT_DECAY,
            lr_scheduler_type="linear",
            optim="adamw_8bit",
            logging_steps=1,
            eval_strategy="steps",
            eval_steps=EVAL_STEPS,
            save_strategy="no",
            bf16=is_bfloat16_supported(),
            fp16=not is_bfloat16_supported(),
            seed=SEED,
            output_dir="outputs",
            report_to="none",
        ),
    )
    trainer.train()

    model.save_pretrained("afyaplus-lora")
    tokenizer.save_pretrained("afyaplus-lora")
    trainer.state.save_to_json("trainer_state.json")

    info = {
        "base_model": BASE_MODEL,
        "gpu": torch.cuda.get_device_name(0),
        "training_minutes": round((time.time() - start) / 60, 1),
        "train_examples": len(train),
        "val_examples": len(val),
        "total_steps": trainer.state.global_step,
    }
    with open("training_info.json", "w") as f:
        json.dump(info, f, indent=2)
    print(info)
    print("Adapter saved to afyaplus-lora/ and trainer_state.json written")


if __name__ == "__main__":
    main()
