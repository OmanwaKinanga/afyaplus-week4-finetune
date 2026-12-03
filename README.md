# AfyaPlus Fine-tuning (Capstone 4)

QLoRA fine-tune of LLaMA 3.1 8B for AfyaPlus clinic-assistant tasks.

## Layout
- `make_dataset.py` - generates `data/dataset.jsonl` (120 examples)
- `data_prep.py` - splits into train/val/test (80/10/10)
- `fine_tune.py` - QLoRA training (run on Nebius GPU)
- `merge_model.py` - merge adapter into base model
- `local_inference.py` - chat with the merged model locally
- `evaluate_models.py` - compare base vs fine-tuned on 20 test examples
- `comparison_results.csv` - evaluation output
- `memo.md` - findings

## Quick start
```bash
pip install unsloth datasets trl peft bitsandbytes accelerate
python make_dataset.py
python data_prep.py
python fine_tune.py --data data/train.jsonl --out ./afyaplus-lora
python merge_model.py --adapter ./afyaplus-lora --out ./afyaplus-merged
python local_inference.py --model ./afyaplus-merged
python evaluate_models.py --base unsloth/llama-3.1-8b-bnb-4bit --finetuned ./afyaplus-merged-ft
```
