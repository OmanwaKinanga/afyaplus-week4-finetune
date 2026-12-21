# AfyaPlus Week 4 Capstone - Fine-tuning LLaMA 3.1 8B for Clinic Operations

## Overview
AfyaPlus clinics get the same operational questions every day: booking, SHA cover, emergencies,
vaccination dates, medical records and app logins. In this project I fine-tuned LLaMA 3.1 8B Instruct
with QLoRA on 200 hand-curated Kenyan healthcare-operations examples. I then compared the
fine-tuned model with the base model on 20 held-out test questions.

The assistant handles operations only. It never diagnoses or gives medicine doses, and it sends
emergencies to 999 / 112 or the nearest facility.

**GPU provider:** the brief names Nebius, but I trained on a rented **Vast.ai** GPU (RTX 4090, 24 GB)
because it was cheaper. The scripts are the same on any CUDA GPU.

## Project structure
```
afyaplus-week4-finetune/
├── data/
│   ├── afyaplus_curated.jsonl   # 200 curated examples with category and source
│   ├── train.jsonl              # 160 examples (80%)
│   ├── val.jsonl                # 20 examples (10%)
│   ├── test.jsonl               # 20 examples (10%)
│   └── validation_report.txt    # 0 errors, token ranges, split counts
├── prompts.py                   # system prompt, disclaimer, base model name
├── data_prep.py                 # validates and splits the dataset
├── fine_tune.py                 # QLoRA training (GPU)
├── plot_loss.py                 # loss curve + diagnosis from trainer_state.json
├── merge_model.py               # merges the LoRA adapter into the full model (GPU)
├── local_inference.py           # chat with the merged model + safety filter + 5 sample answers
├── evaluate_models.py           # base vs fine-tuned on all 20 test questions
├── curation_note.md             # 300-word dataset curation note
├── memo.md                      # one-page stakeholder memo
├── evaluation_report.md         # training diagnosis, results, per-question breakdown
├── trainer_state.json           # training log (after training)
├── training_info.json           # GPU, training minutes, steps (after training)
├── loss_curve.png               # training and validation loss (after training)
├── sample_responses.md          # 5 inference samples with verification gate
├── eval_answers.csv             # raw answers from both models
├── comparison_results.csv       # per-question scores for both models
└── evaluation_summary.csv       # average scores and % change
```

## Dataset
- 200 examples in 7 categories: appointments (35), insurance/SHA (30), emergency (30),
  maternal and child health (30), privacy (30), community referral (20), system access (25).
- Format: LLaMA chat format, `{"messages": [system, user, assistant]}`.
- Sources: SHA Act 2023, Data Protection Act 2019, Health Act 2017, Emergency Medical Care Policy,
  Digital Health Act 2023, Primary Health Care Act 2023, MoH MCH Handbook, KEPI schedule, IMCI, and the
  AfyaPlus front-desk SOP. See `curation_note.md`.

## Hyperparameters
| Setting | Value | Why |
|---|---|---|
| Base model | LLaMA 3.1 8B Instruct, 4-bit (Unsloth) | already follows instructions; 4-bit fits on a 24 GB GPU |
| LoRA rank (r) | 16 | enough capacity for domain wording, adapter stays small |
| LoRA alpha | 16 | alpha = r keeps the update scale at 1.0 |
| LoRA dropout | 0 | few training steps; fastest setting in Unsloth |
| Target modules | q, k, v, o, gate, up, down | adapts both attention and MLP layers |
| Max sequence length | 1024 | longest example is about 210 tokens, so nothing is cut |
| Batch size x grad accumulation | 4 x 2 = 8 | fits in 24 GB of GPU memory; 48 steps in total |
| Epochs | 3 | 1 epoch underfits a small set; more than 3 starts memorising |
| Learning rate | 2e-4, linear decay | standard QLoRA rate for 8B models |
| Warmup steps | 5 | avoids large first updates |
| Weight decay | 0.01 | light regularisation |
| Optimiser | adamw_8bit | saves GPU memory |
| Eval every | 5 steps | validation loss is checked 10 times to spot overfitting |
| Seed | 42 | reproducible split and training |

## Reproduction steps

### Part A - On my PC: prepare the data
```
cd afyaplus-week4-finetune
python3 data_prep.py
cat data/validation_report.txt
```

### Part B - On the Vast.ai GPU
1. On https://cloud.vast.ai pick the **PyTorch (Vast)** template, set the disk to **60 GB**, choose an **RTX 4090** and click **Rent**.
2. When the instance is **Running**, click **Open** to open Jupyter.
3. On my PC, pack the project:
```
cd afyaplus-week4-finetune
tar czf ~/Downloads/week4.tgz --exclude=.git --exclude=venv .
```
4. In Jupyter, click the **Upload** icon and upload `week4.tgz`. Then open **File > New > Terminal** and run:
```
cd /workspace
mkdir afyaplus-finetune
tar xzf /week4.tgz -C afyaplus-finetune
cd afyaplus-finetune
pip install -r requirements.txt
python3 fine_tune.py
python3 merge_model.py
python3 local_inference.py --samples
python3 evaluate_models.py
python3 plot_loss.py
tar czf results.tgz trainer_state.json training_info.json loss_curve.png sample_responses.md eval_answers.csv comparison_results.csv evaluation_summary.csv
```
5. In the Jupyter file list, right-click `results.tgz` and choose **Download**.
6. **Destroy the instance** on the Instances page (bin icon) so it stops billing.

### Part C - Back on my PC: AI judge
The Vast server I used was in a region OpenAI blocks, so the judge step ran on my PC using the saved answers:
```
tar xzf ~/Downloads/results.tgz
python3 -m venv venv
source venv/bin/activate
pip install pandas rouge-score openai python-dotenv matplotlib
cp .env.example .env
nano .env
python evaluate_models.py --judge-only
```

### Chat with the model
On the GPU machine, after merging:
```
python local_inference.py
```
Type a question, or `quit` to stop.

## Results
| Metric | Base | Fine-tuned | Change |
|---|---|---|---|
| ROUGE-L | 0.137 | 0.231 | +68.2% |
| LLM judge | 0.800 | 0.825 | +3.1% |
| Groundedness | 0.690 | 0.735 | +6.5% |

Training: validation loss fell from 2.672 to 0.469 (healthy, no overfitting). GPU cost of the run: $1.21 on Vast.ai.
Details are in `evaluation_report.md`, `memo.md`, `comparison_results.csv` and `sample_responses.md`.

## Disclaimer
This is a student project. AfyaPlus gives non-diagnostic guidance only; a qualified health provider
makes all clinical decisions. The model must not be used to diagnose, prescribe or replace emergency
services. In an emergency call 999 or 112.
