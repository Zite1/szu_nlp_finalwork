"""Resource-aware reproduction of the EMNLP 2024 RoBERTa-base encoder baseline.

Paper-compatible core settings: RoBERTa-base, direct 3-way clarity labels,
non-truncated (<=512 token) training examples, 5 epochs, constant 1e-5 LR.
"""
from __future__ import annotations

import json
import os
import random
import time
from pathlib import Path

import numpy as np
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
import torch
from sklearn.metrics import accuracy_score, confusion_matrix, precision_recall_fscore_support
from torch.utils.data import DataLoader, Dataset
from transformers import AutoModelForSequenceClassification, AutoTokenizer


ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs"
MODEL_DIR = ROOT / "models" / "roberta-base"
LABELS = ["Clear Reply", "Ambivalent", "Clear Non-Reply"]
LABEL2ID = {x: i for i, x in enumerate(LABELS)}
SEED = 42
MAX_LENGTH = 512
BATCH_SIZE = 2
GRAD_ACCUM = 8
EPOCHS = 5
LR = 1e-5


def seed_all(seed=SEED):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


class PairDataset(Dataset):
    def __init__(self, df, tokenizer):
        self.q = df.question.fillna("").tolist()
        self.a = df.interview_answer.fillna("").tolist()
        self.y = [LABEL2ID[x] for x in df.clarity_label]
        self.tok = tokenizer

    def __len__(self): return len(self.y)

    def __getitem__(self, idx):
        item = self.tok(self.q[idx], self.a[idx], truncation=True,
                        max_length=MAX_LENGTH, padding=False)
        item["labels"] = self.y[idx]
        return item


def collate(tokenizer):
    def fn(rows):
        labels = torch.tensor([r.pop("labels") for r in rows], dtype=torch.long)
        batch = tokenizer.pad(rows, padding=True, return_tensors="pt")
        batch["labels"] = labels
        return batch
    return fn


@torch.inference_mode()
def predict(model, loader, device):
    model.eval(); gold, pred, probs = [], [], []
    for batch in loader:
        batch = {k: v.to(device) for k, v in batch.items()}
        logits = model(**batch).logits
        p = torch.softmax(logits, dim=-1)
        gold.extend(batch["labels"].cpu().tolist())
        pred.extend(p.argmax(-1).cpu().tolist())
        probs.extend(p.cpu().tolist())
    return np.asarray(gold), np.asarray(pred), np.asarray(probs)


def metrics(gold, pred):
    p, r, f, s = precision_recall_fscore_support(
        gold, pred, labels=list(range(3)), zero_division=0
    )
    return {
        "accuracy": float(accuracy_score(gold, pred)),
        "macro_precision": float(p.mean()), "macro_recall": float(r.mean()),
        "macro_f1": float(f.mean()),
        "per_class": {LABELS[i]: {"precision": float(p[i]), "recall": float(r[i]),
                                    "f1": float(f[i]), "support": int(s[i])}
                      for i in range(3)},
        "confusion_matrix": confusion_matrix(gold, pred, labels=list(range(3))).tolist(),
    }


def main():
    seed_all(); OUT.mkdir(exist_ok=True); MODEL_DIR.mkdir(parents=True, exist_ok=True)
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for the paper-style RoBERTa fine-tuning run")
    device = torch.device("cuda")
    pretrained_value = os.environ.get("ROBERTA_BASE_PATH", "FacebookAI/roberta-base")
    pretrained_dir = Path(pretrained_value)
    local_only = pretrained_dir.exists()
    model_source = pretrained_dir if local_only else pretrained_value
    tokenizer = AutoTokenizer.from_pretrained(model_source, local_files_only=local_only)
    raw_train = pd.read_parquet(ROOT / "data/qevasion/train.parquet")
    test = pd.read_parquet(ROOT / "data/qevasion/test.parquet")

    # Exactly mirror the paper's main truncation control: train only on pairs
    # whose untruncated tokenized length fits the encoder context window.
    lengths = []
    for q, a in zip(raw_train.question.fillna(""), raw_train.interview_answer.fillna("")):
        lengths.append(len(tokenizer(q, a, truncation=False, add_special_tokens=True)["input_ids"]))
    train = raw_train[np.asarray(lengths) <= MAX_LENGTH].reset_index(drop=True)

    train_ds = PairDataset(train, tokenizer); test_ds = PairDataset(test, tokenizer)
    train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True,
                              collate_fn=collate(tokenizer), num_workers=0,
                              generator=torch.Generator().manual_seed(SEED))
    test_loader = DataLoader(test_ds, batch_size=8, shuffle=False,
                             collate_fn=collate(tokenizer), num_workers=0)
    model = AutoModelForSequenceClassification.from_pretrained(
        model_source, local_files_only=local_only, num_labels=3,
        id2label={i: x for i, x in enumerate(LABELS)},
        label2id=LABEL2ID
    ).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=LR)
    scaler = torch.amp.GradScaler("cuda")
    log = []
    start = time.perf_counter()
    optimizer.zero_grad(set_to_none=True)
    for epoch in range(1, EPOCHS + 1):
        model.train(); running = 0.0
        for step, batch in enumerate(train_loader, 1):
            batch = {k: v.to(device) for k, v in batch.items()}
            with torch.amp.autocast("cuda", dtype=torch.float16):
                loss = model(**batch).loss / GRAD_ACCUM
            scaler.scale(loss).backward(); running += float(loss.item()) * GRAD_ACCUM
            if step % GRAD_ACCUM == 0 or step == len(train_loader):
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                scaler.step(optimizer); scaler.update(); optimizer.zero_grad(set_to_none=True)
        epoch_row = {"epoch": epoch, "mean_train_loss": running / len(train_loader),
                     "elapsed_seconds": time.perf_counter() - start,
                     "peak_vram_gb": torch.cuda.max_memory_allocated() / 1024**3}
        log.append(epoch_row); print(json.dumps(epoch_row), flush=True)

    gold, pred, probs = predict(model, test_loader, device)
    result = metrics(gold, pred)
    result["configuration"] = {
        "paper": "Thomas et al., Findings of EMNLP 2024",
        "model": "FacebookAI/roberta-base", "training_samples_total": len(raw_train),
        "training_samples_nontruncated": len(train), "test_samples": len(test),
        "max_length": MAX_LENGTH, "batch_size": BATCH_SIZE,
        "gradient_accumulation": GRAD_ACCUM, "effective_batch_size": BATCH_SIZE * GRAD_ACCUM,
        "epochs": EPOCHS, "learning_rate": LR, "scheduler": "constant",
        "seed": SEED, "device": torch.cuda.get_device_name(0),
        "runtime_seconds": time.perf_counter() - start,
        "training_log": log,
    }
    with open(OUT / "metrics_roberta.json", "w", encoding="utf-8") as f:
        json.dump(result, f, ensure_ascii=False, indent=2)
    out = test[["index", "question", "interview_answer", "clarity_label"]].rename(
        columns={"clarity_label": "gold"}
    )
    out["prediction"] = [LABELS[i] for i in pred]
    for i, label in enumerate(LABELS):
        out[f"prob_{label.lower().replace(' ', '_').replace('-', '_')}"] = probs[:, i]
    out.to_csv(OUT / "predictions_roberta.csv", index=False, encoding="utf-8-sig")
    cm = np.asarray(result["confusion_matrix"])
    plt.figure(figsize=(7, 6)); sns.heatmap(cm, annot=True, fmt="d", cmap="Oranges",
                                          xticklabels=LABELS, yticklabels=LABELS)
    plt.xlabel("Predicted"); plt.ylabel("Gold"); plt.title("Confusion matrix: RoBERTa-base")
    plt.tight_layout(); plt.savefig(OUT / "figures/confusion_roberta.png", dpi=180); plt.close()
    model.save_pretrained(MODEL_DIR); tokenizer.save_pretrained(MODEL_DIR)
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
