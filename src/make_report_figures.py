"""Create report figures from the final project's own saved outputs."""
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

PROJECT = Path(__file__).resolve().parents[1]
OUT = PROJECT / "outputs"
FIG = OUT / "figures"
DATA = PROJECT / "data"
LABELS = ["Clear Reply", "Ambivalent", "Clear Non-Reply"]

with open(OUT / "metrics_classical_and_efficiency.json", encoding="utf-8") as f:
    classical = json.load(f)
with open(OUT / "metrics_roberta.json", encoding="utf-8") as f:
    roberta = json.load(f)
train = pd.read_parquet(DATA / "qevasion/train.parquet")
test = pd.read_parquet(DATA / "qevasion/test.parquet")
sns.set_theme(style="whitegrid")

both = pd.concat([train.assign(split="train"), test.assign(split="test")], ignore_index=True)
plt.figure(figsize=(8.5, 5))
sns.countplot(data=both, x="clarity_label", hue="split", order=LABELS)
plt.xlabel("Clarity label"); plt.ylabel("Count"); plt.title("QEvasion label distribution")
plt.tight_layout(); plt.savefig(FIG / "qevasion_label_distribution.png", dpi=180); plt.close()

names = ["Majority", "TF-IDF + LR", "RoBERTa-base"]
q = classical["qevasion"]
acc = [q["majority"]["accuracy"], q["tfidf_lr_balanced"]["accuracy"], roberta["accuracy"]]
f1 = [q["majority"]["macro_f1"], q["tfidf_lr_balanced"]["macro_f1"], roberta["macro_f1"]]
x = np.arange(3)
plt.figure(figsize=(8.5, 5))
plt.bar(x - .18, acc, .36, label="Accuracy"); plt.bar(x + .18, f1, .36, label="Macro-F1")
plt.xticks(x, names); plt.ylim(0, .8); plt.ylabel("Score"); plt.title("QEvasion model comparison")
plt.legend(); plt.tight_layout(); plt.savefig(FIG / "qevasion_model_comparison.png", dpi=180); plt.close()

log = roberta["configuration"]["training_log"]
plt.figure(figsize=(8.5, 5))
plt.plot([r["epoch"] for r in log], [r["mean_train_loss"] for r in log], marker="o")
plt.xticks([1, 2, 3, 4, 5]); plt.xlabel("Epoch"); plt.ylabel("Mean training loss")
plt.title("RoBERTa-base fine-tuning curve")
plt.tight_layout(); plt.savefig(FIG / "roberta_training_curve.png", dpi=180); plt.close()

fig, axes = plt.subplots(1, 2, figsize=(12, 5))
for ax, key, title in zip(axes, ["direct_transfer", "adapted_full_seed42"],
                          ["Direct QEvasion → QNLI", "QNLI adapted (100%)"]):
    cm = np.asarray(classical["qnli"][key]["confusion_matrix"])
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", ax=ax,
                xticklabels=["entailment", "not-entailment"],
                yticklabels=["entailment", "not-entailment"])
    ax.set_title(title); ax.set_xlabel("Predicted"); ax.set_ylabel("Gold")
plt.tight_layout(); plt.savefig(FIG / "qnli_transfer_confusions.png", dpi=180); plt.close()
