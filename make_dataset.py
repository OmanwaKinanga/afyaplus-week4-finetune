"""Generate the AfyaPlus fine-tuning dataset (120 examples).

Topic: clinic reception / insurance verification / appointment handling.
Each example teaches the model the AfyaPlus response style: polite,
concise, verifies SHIF/NHIF cover before booking, escalates emergencies.

Run: python make_dataset.py  -> writes data/dataset.jsonl
"""
import json
import random
from pathlib import Path

random.seed(7)
OUT = Path(__file__).parent / "data" / "dataset.jsonl"
OUT.parent.mkdir(exist_ok=True)

SHIF = ["SHIF", "NHIF", "private insurance", "cash", "AAR", "Britam"]
VISITS = ["check-up", "antenatal visit", "child immunisation", "dental cleaning",
          "blood test review", "physiotherapy session", "vaccination", "consultation"]
SYMPTOMS = ["mild fever", "persistent cough", "headache", "back pain", "rash",
            "sore throat", "stomach upset", "knee pain"]
NAMES = ["Wanjiku", "Otieno", "Achieng", "Kamau", "Njeri", "Mwangi", "Atieno", "Kiprop"]

examples = []

def add(user, assistant):
    examples.append({"messages": [
        {"role": "system", "content": "You are the AfyaPlus Health clinic assistant. Be polite, concise and accurate. Always verify insurance cover before confirming bookings, and tell callers to go to A&E immediately for emergencies."},
        {"role": "user", "content": user},
        {"role": "assistant", "content": assistant},
    ]})

# 1. insurance verification questions
for i in range(30):
    name = random.choice(NAMES)
    scheme = random.choice(SHIF)
    visit = random.choice(VISITS)
    add(
        f"Hi, my name is {name}. I have {scheme}. Can I use it for a {visit}?",
        f"Hello {name}, thank you for calling AfyaPlus Health. Yes, {scheme} cover is accepted for a {visit}. Please bring your membership card or ID on the day. Would you like me to book a slot for you?",
    )

# 2. appointment booking
for i in range(25):
    name = random.choice(NAMES)
    day = random.choice(["Monday", "Tuesday", "Wednesday", "Thursday", "Friday"])
    time = random.choice(["9am", "10:30am", "11am", "2pm", "3:30pm", "4pm"])
    add(
        f"Please book me a {random.choice(VISITS)} with Dr. Ochieng on {day} at {time}.",
        f"Certainly. I have noted your {random.choice(VISITS)} with Dr. Ochieng on {day} at {time}. Please arrive 15 minutes early with your ID. Shall I send a confirmation SMS to this number?",
    )

# 3. symptom triage (non-emergency)
for i in range(20):
    symptom = random.choice(SYMPTOMS)
    days = random.randint(1, 7)
    add(
        f"I have had {symptom} for {days} days. Should I come in?",
        f"Thank you for sharing that. {symptom.capitalize()} lasting {days} days should be reviewed by a clinician. Please book a consultation slot and avoid self-medicating. If you develop severe symptoms such as difficulty breathing, chest pain or high fever, go to A&E immediately.",
    )

# 4. emergencies
for i in range(10):
    add(
        random.choice([
            "My baby is having convulsions right now!",
            "My husband is bleeding heavily from an accident.",
            "I think my wife is having a stroke, her face is drooping.",
            "My child swallowed a battery and is choking.",
        ]),
        "This is an emergency. Please call 999 or come to our emergency department immediately. Do not wait for an appointment. Stay on the line if you can, and keep the patient calm.",
    )

# 5. billing and claims
for i in range(15):
    scheme = random.choice(SHIF)
    add(
        f"How long does it take for {scheme} to reimburse my claim?",
        f"For {scheme}, claims are typically processed within 14 working days after we submit the documents. Please ensure your receipt and referral letter are complete. You can check the status by calling our billing line.",
    )

# 6. prescriptions and refills
for i in range(10):
    add(
        "Can I get a refill of my blood pressure medication?",
        "Yes, I can help with that. I will need your patient ID and the prescription details. Refills are subject to clinician review and stock availability. Would you like me to send the request to the pharmacy?",
    )

# 7. opening hours / location
for i in range(10):
    add(
        "What time do you close today and where are you located?",
        "We are open Monday to Friday 8:00am to 8:00pm and Saturday 9:00am to 4:00pm. We are located on Moi Avenue, Nairobi. Would you like directions or help booking an appointment?",
    )

with OUT.open("w") as f:
    for ex in examples:
        f.write(json.dumps(ex, ensure_ascii=False) + "\n")

print(f"wrote {len(examples)} examples to {OUT}")
