"""Plot training and validation loss from trainer_state.json and give a quick diagnosis.

Usage: python plot_loss.py
Writes loss_curve.png
"""
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

history = json.load(open("trainer_state.json"))["log_history"]
train = [(h["step"], h["loss"]) for h in history if "loss" in h]
val = [(h["step"], h["eval_loss"]) for h in history if "eval_loss" in h]

plt.figure(figsize=(8, 5))
plt.plot(*zip(*train), label="training loss", alpha=0.7)
plt.plot(*zip(*val), "o-", label="validation loss")
plt.xlabel("step")
plt.ylabel("loss")
plt.title("AfyaPlus QLoRA fine-tune: loss curve")
plt.legend()
plt.grid(alpha=0.3)
plt.savefig("loss_curve.png", dpi=120, bbox_inches="tight")

first_train, last_train = train[0][1], train[-1][1]
best_val = min(v for _, v in val)
last_val = val[-1][1]
print(f"Training loss: {first_train:.3f} -> {last_train:.3f}")
print(f"Validation loss: {val[0][1]:.3f} -> {last_val:.3f} (best {best_val:.3f})")
print(f"Gap at end (val - train): {last_val - last_train:.3f}")

if last_train > 1.5 and last_val > 1.5:
    print("Diagnosis: underfit - both losses are still high")
elif last_val > best_val * 1.10 and last_train < last_val:
    print("Diagnosis: overfit - validation loss went back up while training loss kept falling")
else:
    print("Diagnosis: healthy - both losses fell and validation loss did not rise at the end")
print("Saved loss_curve.png")
