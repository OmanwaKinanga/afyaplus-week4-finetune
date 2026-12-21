# AfyaPlus Week 4 Stakeholder Memo - Fine-tuned Clinic Operations Assistant

**To:** Medical Director and Operations Manager, AfyaPlus Health
**From:** Omanwa Collins
**Date:** December 2026

## What we built
We took a free, open AI model (Meta's LLaMA 3.1 8B) and trained it further on 200 question-and-answer
examples written from Kenyan health laws and our own front-desk rules. The topics are booking, SHA
cover, emergencies, vaccination dates, privacy, community health promoters and app logins. The
assistant handles operations only: it does not diagnose or prescribe, it sends emergencies to 999 / 112,
and it ends health answers with a disclaimer that a qualified provider makes all clinical decisions.

## Did it get better?
We tested it on 20 questions it had never seen and compared it with the original model:
- **68% closer** to our approved answers in wording (ROUGE-L 0.137 to 0.231).
- **6.5% more** of its facts backed by our approved answers (groundedness 0.69 to 0.74).
- **3% higher** overall quality score from an independent AI grader (0.80 to 0.83).
- All 5 live test answers passed our safety check (no doses, disclaimer present, emergency number given).

Answers are now short and practical, like a good receptionist's, instead of long and generic. But it
still gets some exact facts wrong, such as our opening hours and the name of the emergency-care law.

## What it cost
Training took 2.5 minutes. The whole run (setup, training, merging and testing) used one rented
RTX 4090 GPU on Vast.ai for 39 minutes, for **$1.21**. The assignment named Nebius, but we used Vast.ai
because it was cheaper. Including a first attempt where a machine was left running idle, total GPU
spend was $12.97. The AI grading cost under $0.10.

## Next actions
1. **Add 300 more examples, focused on exact facts (opening hours per clinic, law names, contact
   numbers), and connect the assistant to our SOP documents so it looks facts up instead of guessing.**
   Wrong facts are its main weakness, and fixing them costs only a few dollars of GPU time.
2. **Run a 4-week staff-supervised pilot on the web chat at two clinics.** Staff approve each answer
   before it is sent, so we can measure how many front-desk questions it handles correctly before going live.

## Risk and mitigation
**Risk:** the model can state wrong information confidently (hallucination). In testing, it gave wrong
opening hours and named a law that does not exist. **Mitigation:** keep a human in the loop during the
pilot, keep the safety filter that blocks doses and adds the disclaimer, show answers only for
operational topics, and review a weekly sample of chats against the SOP.
