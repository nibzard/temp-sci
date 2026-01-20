#!/usr/bin/env python3
"""Train a baseline severity model and write evaluation metrics."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)

TRAIN_FILE = Path("data/processed/modeling_train.csv")
TEST_FILE = Path("data/processed/modeling_test.csv")
OUT_FILE = Path("data/metadata/model_performance.md")

TARGET_COL = "target_severe"
THRESHOLD = 0.5
SEED = 42


def load_split(path: Path) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(f"Missing dataset: {path}")
    return pd.read_csv(path)


def main() -> None:
    train_df = load_split(TRAIN_FILE)
    test_df = load_split(TEST_FILE)

    if TARGET_COL not in train_df.columns:
        raise KeyError(f"Missing target column: {TARGET_COL}")

    X_train = train_df.drop(columns=[TARGET_COL])
    y_train = train_df[TARGET_COL]
    X_test = test_df.drop(columns=[TARGET_COL])
    y_test = test_df[TARGET_COL]

    model = LogisticRegression(
        solver="liblinear",
        class_weight="balanced",
        max_iter=1000,
        random_state=SEED,
    )
    model.fit(X_train, y_train)

    probabilities = model.predict_proba(X_test)[:, 1]
    predictions = (probabilities >= THRESHOLD).astype(int)

    f1 = f1_score(y_test, predictions)
    roc_auc = roc_auc_score(y_test, probabilities)
    precision = precision_score(y_test, predictions)
    recall = recall_score(y_test, predictions)
    tn, fp, fn, tp = confusion_matrix(y_test, predictions).ravel()

    OUT_FILE.parent.mkdir(parents=True, exist_ok=True)
    lines = [
        "# Model performance (2017-2019)",
        "",
        "- Model: LogisticRegression (solver=liblinear, class_weight=balanced, max_iter=1000)",
        f"- Train rows: {len(train_df)}",
        f"- Test rows: {len(test_df)}",
        f"- Features: {X_train.shape[1]}",
        "- Positive class: target_severe (1 = Fatal or Serious)",
        f"- Decision threshold: {THRESHOLD:.2f}",
        "",
        "## Test metrics",
        f"- F1: {f1:.3f}",
        f"- ROC-AUC: {roc_auc:.3f}",
        f"- Precision: {precision:.3f}",
        f"- Recall: {recall:.3f}",
        "",
        "## Confusion matrix (threshold=0.50)",
        f"- True negatives: {tn}",
        f"- False positives: {fp}",
        f"- False negatives: {fn}",
        f"- True positives: {tp}",
    ]
    OUT_FILE.write_text("\n".join(lines) + "\n", encoding="utf-8")

    print(f"Wrote {OUT_FILE}")
    print(f"F1={f1:.3f} ROC-AUC={roc_auc:.3f}")


if __name__ == "__main__":
    main()
