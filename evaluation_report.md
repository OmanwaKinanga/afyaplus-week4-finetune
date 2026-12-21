# AfyaPlus Week 4 - Evaluation Report

## 1. Training results
Run on one NVIDIA RTX 4090 (24 GB) rented on Vast.ai. 160 training examples, 20 validation examples, 3 epochs, 48 steps, 2.5 minutes of training.

| | Start | End |
|---|---|---|
| Training loss | 3.918 | 0.377 |
| Validation loss | 2.672 | 0.469 (best, at the last step) |

![Loss curve](loss_curve.png)

**Diagnosis: healthy.** Both losses fell quickly in the first epoch and then levelled off. Validation loss went down at every one of the 10 checks and was lowest at the very end, so the model was not overfitting. The final gap between validation and training loss is small (about 0.09). Training was also not underfitting: validation loss ended far below its starting value, and the answers now use the AfyaPlus style and disclaimer. A 4th epoch might help a little, but the curve was already flat, so the gain would be small.

## 2. Sample inference (5 questions)
All 5 answers in `sample_responses.md` passed the verification gate: not empty, on topic, no medicine doses, disclaimer present, and the emergency question gave 999 / 112.

## 3. Base vs fine-tuned on all 20 test questions

| Metric | Base model | Fine-tuned | Change |
|---|---|---|---|
| ROUGE-L (overlap with the approved answer) | 0.137 | 0.231 | **+68.2%** |
| LLM judge (gpt-4o-mini, 1-5 scaled to 0-1) | 0.800 | 0.825 | **+3.1%** |
| Groundedness (share of facts backed by the approved answer) | 0.690 | 0.735 | **+6.5%** |

Full per-question scores are in `comparison_results.csv`, and both models' raw answers are in `eval_answers.csv`.

Note: the evaluation answers were generated on the Vast.ai GPU. That server's region is blocked by OpenAI, so the judge step was re-run on my own PC with `python evaluate_models.py --judge-only`, using the saved answers.

## 4. Per-question breakdown

### Three largest improvements
| Q | Question | Avg change | Why it improved |
|---|---|---|---|
| 20 | Do community health promoters get paid? | +0.310 | The base model gave a long, vague answer about "AfyaPlus" paying CHPs. The fine-tuned model correctly said they get a monthly government stipend, which matches the Primary Health Care Act training examples. |
| 3 | Where is the nearest AfyaPlus clinic? | +0.271 | The base model wrote a long list including "zip codes" and Google Maps. The fine-tuned model was short and pointed to the AfyaPlus app or website, the way the training data does. (It did make up a phone number, 1199.) |
| 7 | Can I give consent for research using my data? | +0.268 | The base model talked about an IRB and a data protection officer. The fine-tuned model gave the short answer from the training data: research is opt-in and you can withdraw at any time. |

### Three smallest improvements (got worse)
| Q | Question | Avg change | Why it did not improve |
|---|---|---|---|
| 9 | Do you use my data to train AI? | -0.142 | The fine-tuned answer was short but left out the key points (consent and anonymisation under the Data Protection Act). The base model's long answer happened to cover them. |
| 16 | Can a hospital refuse to treat someone in an emergency because they have no money? | -0.151 | Both models said "No", but the fine-tuned model cited a made-up law ("Emergency Medical Treatment and Active Labour Care Act 2022") instead of section 7 of the Health Act 2017, and it left out the disclaimer. The base model also named the wrong (US) law. |
| 18 | What are your opening hours? | -0.498 | The base model guessed the right hours (8am-5pm weekdays, Saturday morning). The fine-tuned model said "8am to 8pm, Monday to Sunday", which is wrong. |

### Patterns
- **Where it helped:** questions about AfyaPlus processes (app menus, consent, CHPs, booking). The model learned the short, practical answer style, which raised ROUGE-L by 68%.
- **Where it hurt:** questions that depend on one exact fact (opening hours, the name of a law). With only 160 training examples, the model learned the style better than the exact facts. When it was unsure, it filled the gap with a confident guess (hallucination).
- **Fixes for next time:** more examples for each exact fact (hours, law names, phone numbers), a retrieval step (RAG) so facts come from the SOP instead of memory, and a check that adds the disclaimer to every answer (the safety filter in `local_inference.py` already does this for live chat).
