# AfyaPlus Week 4 Stakeholder Memo - Fine-tuned Clinic Operations Assistant

**To:** Medical Director and Operations Manager, AfyaPlus Health
**From:** Omanwa Collins
**Status:** DRAFT - numbers are filled in after the GPU run

## What we built
We took an open AI model (LLaMA 3.1 8B) and taught it AfyaPlus's own way of answering everyday
patient questions about booking, SHA cover, emergencies, vaccination dates, privacy and app logins.
We used 200 question-and-answer examples written from Kenyan health laws and our front-desk rules.
The assistant does not diagnose or prescribe. It sends emergencies to 999 / 112.

## Did it get better?
On 20 test questions it had never seen, compared with the original model:
- Closeness to our approved answers (ROUGE-L): [fill] -> [fill] ([fill]% change)
- Overall quality score from an AI grader: [fill] -> [fill] ([fill]% change)
- Answers backed by our approved facts (groundedness): [fill] -> [fill] ([fill]% change)

## What it cost
Training, merging and testing ran on one rented RTX 4090 GPU on Vast.ai for [fill] hours at
about $[fill]/hour, a total of about **$[fill]**. Grading with gpt-4o-mini cost under $0.10.

## Next actions
1. **Pilot it on the AfyaPlus web chat at two clinics for four weeks, with staff reviewing answers.**
   This shows whether it really cuts front-desk calls before we spend more.
2. **Add Kiswahili examples and refresh the SHA answers every quarter.** Many patients write in
   Kiswahili, and SHA rules change often, so this keeps answers useful and correct.

## Risk and mitigation
**Risk:** the model may still state wrong information confidently (hallucination), for example an
outdated SHA rule. **Mitigation:** keep a safety filter that blocks doses and diagnoses and adds the
disclaimer, show answers only for operational topics, and have staff review a weekly sample of chats.
