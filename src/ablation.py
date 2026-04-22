"""
src/ablation.py
---------------
Ablation study: measures the contribution of each engineered feature by
removing it one at a time and recording PR-AUC on the held-out test set.

Run: python -m src.ablation
"""

import json
import logging
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score
from sklearn.model_selection import StratifiedKFold, train_test_split
from xgboost import XGBClassifier

logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
log = logging.getLogger(__name__)

PROCESSED_DIR = Path("data/processed")
FIGURES_DIR = Path("reports/figures")
REPORTS_DIR = Path("reports")


def evaluate_xgb(X_tr, y_tr, X_te, y_te, scale_pos_weight):
    model = XGBClassifier(
        n_estimators=300,
        max_depth=4,
        learning_rate=0.05,
        scale_pos_weight=scale_pos_weight,
        eval_metric="aucpr",
        random_state=42,
        verbosity=0,
    )
    model.fit(X_tr, y_tr, verbose=False)
    y_prob = model.predict_proba(X_te)[:, 1]
    return average_precision_score(y_te, y_prob)


def run_cv(X, y, scale_pos_weight, n_splits=5):
    """Stratified K-fold PR-AUC (used when positives < 20)."""
    cv = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=42)
    oof = np.zeros(len(y))
    for train_idx, val_idx in cv.split(X, y):
        model = XGBClassifier(
            n_estimators=300,
            max_depth=4,
            learning_rate=0.05,
            scale_pos_weight=scale_pos_weight,
            eval_metric="aucpr",
            random_state=42,
            verbosity=0,
        )
        model.fit(X.iloc[train_idx], y.iloc[train_idx], verbose=False)
        oof[val_idx] = model.predict_proba(X.iloc[val_idx])[:, 1]
    return average_precision_score(y, oof)


def main():
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)

    path = PROCESSED_DIR / "features.parquet"
    if not path.exists():
        raise FileNotFoundError(f"{path} not found. Run features.py first.")

    df = pd.read_parquet(path)
    feature_cols = [c for c in df.columns if c not in {"label", "year"}]
    X = df[feature_cols]
    y = df["label"]

    n_pos = int(y.sum())
    n_neg = int((y == 0).sum())
    scale_pos_weight = n_neg / n_pos

    use_cv = n_pos < 20
    n_splits = min(5, n_pos)

    log.info("Running ablation study — %d features, %d positives", len(feature_cols), n_pos)

    if not use_cv:
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, stratify=y, random_state=42
        )

    # Baseline: all features
    if use_cv:
        baseline_prauc = run_cv(X, y, scale_pos_weight, n_splits)
    else:
        baseline_prauc = evaluate_xgb(X_train, y_train, X_test, y_test, scale_pos_weight)
    log.info("Baseline PR-AUC (all features): %.4f", baseline_prauc)

    results = [{"feature_dropped": "none (baseline)", "pr_auc": baseline_prauc, "delta": 0.0}]

    for feat in feature_cols:
        remaining = [c for c in feature_cols if c != feat]
        X_drop = X[remaining]

        if use_cv:
            pr_auc = run_cv(X_drop, y, scale_pos_weight, n_splits)
        else:
            pr_auc = evaluate_xgb(X_train[remaining], y_train, X_test[remaining], y_test, scale_pos_weight)

        delta = pr_auc - baseline_prauc
        log.info("Drop %-35s → PR-AUC %.4f  (Δ %.4f)", feat, pr_auc, delta)
        results.append({"feature_dropped": feat, "pr_auc": pr_auc, "delta": delta})

    with open(REPORTS_DIR / "ablation.json", "w") as f:
        json.dump(results, f, indent=2)

    # Bar chart: delta PR-AUC when each feature is dropped
    dropped = [r for r in results if r["feature_dropped"] != "none (baseline)"]
    labels = [r["feature_dropped"].replace("_", "\n") for r in dropped]
    deltas = [r["delta"] for r in dropped]

    colors = ["#ef5350" if d < 0 else "#66bb6a" for d in deltas]

    fig, ax = plt.subplots(figsize=(9, 5))
    bars = ax.bar(labels, deltas, color=colors, edgecolor="white", linewidth=0.5)
    ax.axhline(0, color="white", linewidth=0.8, linestyle="--")
    ax.set_xlabel("Feature Dropped")
    ax.set_ylabel("ΔPR-AUC vs Baseline")
    ax.set_title(f"Ablation Study — Feature Contribution\n(Baseline PR-AUC = {baseline_prauc:.4f})")
    ax.tick_params(axis="x", labelsize=8)

    for bar, d in zip(bars, deltas):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.0003,
                f"{d:+.4f}", ha="center", va="bottom", fontsize=7)

    plt.tight_layout()
    fig.savefig(FIGURES_DIR / "ablation.png", dpi=150, bbox_inches="tight")
    plt.close(fig)

    log.info("Ablation results saved to reports/ablation.json")
    log.info("Ablation plot saved to reports/figures/ablation.png")


if __name__ == "__main__":
    main()
