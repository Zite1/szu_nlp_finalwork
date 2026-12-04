"""Standalone final-project pipeline: baselines, transfer, and QNLI data efficiency.

All paths resolve inside final_project so this project can be copied or uploaded
without depending on the earlier course experiment directory.
"""
from __future__ import annotations

import argparse
import json
import os
import platform
import random
import time
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.dummy import DummyClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, precision_recall_fscore_support
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline


PROJECT = Path(__file__).resolve().parents[1]
DATA = PROJECT / "data"
OUT = PROJECT / "outputs"
FIG = OUT / "figures"
QE_LABELS = ["Clear Reply", "Ambivalent", "Clear Non-Reply"]
SEEDS = [13, 42, 77]
FRACTIONS = [0.10, 0.30, 1.00]


def set_seed(seed: int) -> None:
    random.seed(seed); np.random.seed(seed); os.environ["PYTHONHASHSEED"] = str(seed)


def pair_text(df: pd.DataFrame, left: str, right: str) -> pd.Series:
    return "[TEXT_A] " + df[left].fillna("").astype(str) + " [TEXT_B] " + df[right].fillna("").astype(str)


def make_model(seed: int, balanced: bool = False) -> Pipeline:
    return Pipeline([
        ("tfidf", TfidfVectorizer(lowercase=True, ngram_range=(1, 2), min_df=2,
                                  max_df=0.98, sublinear_tf=True, max_features=60000)),
        ("lr", LogisticRegression(C=2.0, class_weight="balanced" if balanced else None,
                                  max_iter=2000, solver="liblinear", random_state=seed)),
    ])


def metrics(gold, pred, labels) -> dict:
    p, r, f, support = precision_recall_fscore_support(
        gold, pred, labels=labels, zero_division=0
    )
    return {
        "accuracy": float(accuracy_score(gold, pred)),
        "macro_precision": float(p.mean()),
        "macro_recall": float(r.mean()),
        "macro_f1": float(f.mean()),
        "per_class": {
            str(labels[i]): {"precision": float(p[i]), "recall": float(r[i]),
                             "f1": float(f[i]), "support": int(support[i])}
            for i in range(len(labels))
        },
        "confusion_matrix": confusion_matrix(gold, pred, labels=labels).tolist(),
    }


def subset_stratified(df: pd.DataFrame, fraction: float, seed: int) -> pd.DataFrame:
    if fraction >= 1.0:
        return df.sample(frac=1.0, random_state=seed).reset_index(drop=True)
    selected, _ = train_test_split(
        df, train_size=fraction, random_state=seed, stratify=df["label"]
    )
    return selected.reset_index(drop=True)


def run_qevasion(train: pd.DataFrame, test: pd.DataFrame) -> dict:
    x_train = pair_text(train, "question", "interview_answer")
    x_test = pair_text(test, "question", "interview_answer")
    y_train, y_test = train.clarity_label, test.clarity_label
    dummy = DummyClassifier(strategy="most_frequent").fit(np.zeros((len(train), 1)), y_train)
    result = {"majority": metrics(y_test, dummy.predict(np.zeros((len(test), 1))), QE_LABELS)}
    start = time.perf_counter(); model = make_model(42, balanced=True).fit(x_train, y_train)
    pred = model.predict(x_test); prob = model.predict_proba(x_test)
    result["tfidf_lr_balanced"] = metrics(y_test, pred, QE_LABELS)
    result["tfidf_lr_balanced"]["runtime_seconds"] = time.perf_counter() - start
    result["tfidf_lr_balanced"]["features"] = len(model.named_steps["tfidf"].vocabulary_)
    table = test[["index", "question", "interview_answer", "clarity_label"]].rename(
        columns={"clarity_label": "gold"}
    )
    table["prediction"] = pred
    for i, label in enumerate(model.classes_):
        table[f"prob_{label.lower().replace(' ', '_').replace('-', '_')}"] = prob[:, i]
    table.to_csv(OUT / "predictions_qevasion_tfidf.csv", index=False, encoding="utf-8-sig")
    return result


def run_transfer_and_efficiency(qe_train: pd.DataFrame, qnli_train: pd.DataFrame,
                                qnli_val: pd.DataFrame) -> dict:
    q_train_x = pair_text(qnli_train, "question", "sentence")
    q_val_x = pair_text(qnli_val, "question", "sentence")
    q_val_y = qnli_val.label.astype(int)
    result = {"dataset": {"train_total": len(qnli_train), "validation": len(qnli_val),
                           "fractions": FRACTIONS, "seeds": SEEDS}}

    dummy = DummyClassifier(strategy="most_frequent").fit(
        np.zeros((len(qnli_train), 1)), qnli_train.label
    )
    result["majority"] = metrics(q_val_y, dummy.predict(np.zeros((len(qnli_val), 1))), [0, 1])

    # Direct reuse bridge: Clear Reply -> entailment (0); otherwise non-entailment (1).
    source_x = pair_text(qe_train, "question", "interview_answer")
    source_y = (qe_train.clarity_label != "Clear Reply").astype(int)
    direct = make_model(42, balanced=True).fit(source_x, source_y)
    direct_pred = direct.predict(q_val_x)
    result["direct_transfer"] = metrics(q_val_y, direct_pred, [0, 1])

    rows, full_predictions = [], None
    for fraction in FRACTIONS:
        for seed in SEEDS:
            set_seed(seed)
            subset = subset_stratified(qnli_train, fraction, seed)
            start = time.perf_counter()
            model = make_model(seed).fit(pair_text(subset, "question", "sentence"), subset.label.astype(int))
            pred = model.predict(q_val_x)
            m = metrics(q_val_y, pred, [0, 1])
            rows.append({"fraction": fraction, "percent": int(fraction * 100),
                         "seed": seed, "train_samples": len(subset),
                         "runtime_seconds": time.perf_counter() - start,
                         "features": len(model.named_steps["tfidf"].vocabulary_), **{
                             k: m[k] for k in ["accuracy", "macro_precision", "macro_recall", "macro_f1"]
                         }})
            if fraction == 1.0 and seed == 42:
                full_predictions = pred
                result["adapted_full_seed42"] = m
    runs = pd.DataFrame(rows)
    runs.to_csv(OUT / "data_efficiency_runs.csv", index=False, encoding="utf-8-sig")
    agg = runs.groupby(["fraction", "percent", "train_samples"], as_index=False).agg(
        accuracy_mean=("accuracy", "mean"), accuracy_std=("accuracy", "std"),
        macro_f1_mean=("macro_f1", "mean"), macro_f1_std=("macro_f1", "std"),
        runtime_mean=("runtime_seconds", "mean"), runtime_std=("runtime_seconds", "std")
    )
    agg.to_csv(OUT / "data_efficiency_summary.csv", index=False, encoding="utf-8-sig")
    result["data_efficiency_runs"] = rows
    result["data_efficiency_summary"] = agg.to_dict(orient="records")

    pred_table = qnli_val[["question", "sentence", "label"]].rename(columns={"label": "gold"})
    pred_table["direct_prediction"] = direct_pred
    pred_table["adapted_100pct_prediction"] = full_predictions
    pred_table.to_csv(OUT / "predictions_qnli.csv", index=False, encoding="utf-8-sig")

    plt.figure(figsize=(8, 5))
    plt.errorbar(agg.percent, agg.macro_f1_mean, yerr=agg.macro_f1_std.fillna(0),
                 marker="o", capsize=5, linewidth=2, label="Macro-F1")
    plt.errorbar(agg.percent, agg.accuracy_mean, yerr=agg.accuracy_std.fillna(0),
                 marker="s", capsize=5, linewidth=2, label="Accuracy")
    plt.xticks([10, 30, 100]); plt.ylim(0.45, 0.75)
    plt.xlabel("Percentage of labeled QNLI training data")
    plt.ylabel("Validation score"); plt.title("QNLI data-efficiency curve (3 seeds)")
    plt.grid(alpha=.25); plt.legend(); plt.tight_layout()
    plt.savefig(FIG / "qnli_data_efficiency.png", dpi=180); plt.close()
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--quick", action="store_true", help="Use 10/30/100% but one seed for smoke tests")
    args = parser.parse_args()
    global SEEDS
    if args.quick: SEEDS = [42]
    set_seed(42); OUT.mkdir(exist_ok=True); FIG.mkdir(exist_ok=True)
    qe_train = pd.read_parquet(DATA / "qevasion/train.parquet")
    qe_test = pd.read_parquet(DATA / "qevasion/test.parquet")
    q_train = pd.read_parquet(DATA / "qnli/train.parquet")
    q_val = pd.read_parquet(DATA / "qnli/validation.parquet")
    result = {
        "environment": {"python": platform.python_version(), "platform": platform.platform()},
        "configuration": {"tfidf_max_features": 60000, "ngram_range": [1, 2],
                          "min_df": 2, "max_df": 0.98, "C": 2.0},
        "qevasion": run_qevasion(qe_train, qe_test),
        "qnli": run_transfer_and_efficiency(qe_train, q_train, q_val),
    }
    with open(OUT / "metrics_classical_and_efficiency.json", "w", encoding="utf-8") as f:
        json.dump(result, f, ensure_ascii=False, indent=2)
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
