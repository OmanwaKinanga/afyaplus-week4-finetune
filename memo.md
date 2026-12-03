# Capstone 4 memo - AfyaPlus fine-tuning

## What was done
Fine-tuned LLaMA 3.1 8B with QLoRA on 120 curated AfyaPlus clinic-assistant
examples covering insurance verification, appointment booking, symptom
triage, emergencies, billing, refills and opening hours.

## Data
- Source: hand-written examples in the AfyaPlus response style (polite,
  concise, verifies cover before booking, escalates emergencies to A&E).
- Split: 80/10/10 (train/val/test) via `data_prep.py`.
- Test set: 20 examples, used by `evaluate_models.py`.

## Training
- Base model: `unsloth/llama-3.1-8b-bnb-4bit` (4-bit QLoRA).
- PEFT: r=16, alpha=32, dropout 0.05, 3 epochs, lr 2e-4.
- Run on a Nebius GPU instance; stop the instance when done.

## Results
See `comparison_results.csv`. The fine-tuned model should beat the base
model on groundedness and helpfulness because it learns the AfyaPlus
style and escalation rules.

## Risks
- Small dataset (120) risks overfitting; mitigated by LoRA + 3 epochs.
- Base model may already answer well; gains may be modest.
- GPU cost on Nebius; stop instance after training.
