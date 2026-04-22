"""
src/train_model.py
------------------
Trains an XGBoost classifier to detect fraudulent Medicare providers.
Evaluates with PR-AUC (primary), ROC-AUC, Precision@100, and confusion matrix.
Saves model, SHAP explainer, metrics JSON, and prediction parquet.

Run: python -m src.train_model
"""

import json
import logging
import pickle
from pathlib import Path

import matplotlib
matplotlib.use("Agg")  # non-interactive backend for saving plots
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap
import seaborn as sns
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    average_precision_score,
    classification_report,
    confusion_matrix,
    f1_score,
    roc_auc_score,
    precision_recall_curve,
    roc_curve,
)
from sklearn.metrics import make_scorer
from sklearn.model_selection import train_test_split, StratifiedKFold, RandomizedSearchCV
from xgboost import XGBClassifier

logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
log = logging.getLogger(__name__)

PROCESSED_DIR = Path("data/processed")
MODELS_DIR = Path("models")
FIGURES_DIR = Path("reports/figures")


def load_features() -> tuple[pd.DataFrame, pd.Series, list[str]]:
    """Load feature matrix, return X, y, feature_names."""
    path = PROCESSED_DIR / "features.parquet"
    if not path.exists():
        raise FileNotFoundError(f"{path} not found. Run features.py first.")

    df = pd.read_parquet(path)
    non_feature_cols = {"label", "year"}
    feature_cols = [c for c in df.columns if c not in non_feature_cols]
    X = df[feature_cols + (["year"] if "year" in df.columns else [])]
    y = df["label"]
    log.info("Loaded features: %d rows, %d features", len(df), len(feature_cols))
    log.info("Positive rate: %.2f%% (%d / %d)", 100 * y.mean(), y.sum(), len(y))
    if "year" in df.columns:
        log.info("Years present: %s", sorted(df["year"].unique().tolist()))
    return X, y, feature_cols


def find_best_threshold(y_true: np.ndarray, y_prob: np.ndarray) -> float:
    """Find the probability threshold that maximizes F1 on the given set."""
    thresholds = np.linspace(0.01, 0.99, 200)
    best_f1, best_thresh = 0.0, 0.5
    for t in thresholds:
        pred = (y_prob >= t).astype(int)
        f1 = f1_score(y_true, pred, zero_division=0)
        if f1 > best_f1:
            best_f1, best_thresh = f1, t
    return best_thresh


def precision_at_k(y_true: np.ndarray, y_prob: np.ndarray, k: int = 100) -> float:
    """Fraction of true positives in the top-k highest-risk predictions."""
    top_k_idx = np.argsort(y_prob)[::-1][:k]
    return float(y_true[top_k_idx].mean())


def save_pr_curve(y_test: np.ndarray, y_prob: np.ndarray) -> None:
    precision, recall, _ = precision_recall_curve(y_test, y_prob)
    pr_auc = average_precision_score(y_test, y_prob)
    fig, ax = plt.subplots(figsize=(7, 5))
    ax.plot(recall, precision, lw=2)
    ax.set_xlabel("Recall")
    ax.set_ylabel("Precision")
    ax.set_title(f"Precision-Recall Curve (AUC = {pr_auc:.3f})")
    ax.axhline(y=y_test.mean(), color="gray", linestyle="--", label="Random baseline")
    ax.legend()
    fig.savefig(FIGURES_DIR / "pr_curve.png", dpi=150, bbox_inches="tight")
    plt.close(fig)


def save_roc_curve(y_test: np.ndarray, y_prob: np.ndarray) -> None:
    fpr, tpr, _ = roc_curve(y_test, y_prob)
    roc_auc = roc_auc_score(y_test, y_prob)
    fig, ax = plt.subplots(figsize=(7, 5))
    ax.plot(fpr, tpr, lw=2)
    ax.plot([0, 1], [0, 1], "k--")
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.set_title(f"ROC Curve (AUC = {roc_auc:.3f})")
    fig.savefig(FIGURES_DIR / "roc_curve.png", dpi=150, bbox_inches="tight")
    plt.close(fig)


def save_confusion_matrix(y_test: np.ndarray, y_pred: np.ndarray) -> None:
    cm = confusion_matrix(y_test, y_pred)
    fig, ax = plt.subplots(figsize=(5, 4))
    disp = ConfusionMatrixDisplay(cm, display_labels=["Clean", "Fraud"])
    disp.plot(ax=ax, colorbar=False)
    ax.set_title("Confusion Matrix")
    fig.savefig(FIGURES_DIR / "confusion_matrix.png", dpi=150, bbox_inches="tight")
    plt.close(fig)


def tune_hyperparameters(X: pd.DataFrame, y: pd.Series, scale_pos_weight: float,
                         n_pos: int) -> dict:
    """
    RandomizedSearchCV for both XGBoost and Logistic Regression.
    Returns dict of best params for each model and saves tuning_results.json.
    Uses PR-AUC as the optimization metric (appropriate for extreme imbalance).
    """
    log.info("Running hyperparameter tuning (RandomizedSearchCV)...")
    scorer = make_scorer(average_precision_score, response_method="predict_proba")
    cv = StratifiedKFold(n_splits=min(5, n_pos), shuffle=True, random_state=42)

    # XGBoost search space
    xgb_params = {
        "n_estimators": [100, 200, 300, 500],
        "max_depth": [3, 4, 5, 6],
        "learning_rate": [0.01, 0.05, 0.1, 0.2],
        "subsample": [0.7, 0.8, 1.0],
        "colsample_bytree": [0.7, 0.8, 1.0],
    }
    xgb_base = XGBClassifier(
        scale_pos_weight=scale_pos_weight,
        eval_metric="aucpr",
        random_state=42,
        verbosity=0,
    )
    xgb_search = RandomizedSearchCV(
        xgb_base, xgb_params, n_iter=15, scoring=scorer,
        cv=cv, random_state=42, n_jobs=-1, refit=False,
    )
    xgb_search.fit(X, y)
    xgb_best = xgb_search.best_params_
    xgb_best_score = xgb_search.best_score_
    log.info("XGBoost best PR-AUC (CV): %.4f | params: %s", xgb_best_score, xgb_best)

    # Logistic Regression search space
    lr_params = {
        "clf__C": [0.001, 0.01, 0.1, 0.5, 1.0, 5.0, 10.0],
        "clf__solver": ["lbfgs", "liblinear"],
    }
    lr_base = Pipeline([
        ("scaler", StandardScaler()),
        ("clf", LogisticRegression(class_weight="balanced", max_iter=1000, random_state=42)),
    ])
    lr_search = RandomizedSearchCV(
        lr_base, lr_params, n_iter=10, scoring=scorer,
        cv=cv, random_state=42, n_jobs=-1, refit=False,
    )
    lr_search.fit(X, y)
    lr_best = lr_search.best_params_
    lr_best_score = lr_search.best_score_
    log.info("Logistic Regression best PR-AUC (CV): %.4f | params: %s", lr_best_score, lr_best)

    tuning_results = {
        "XGBoost": {"best_params": xgb_best, "best_cv_pr_auc": xgb_best_score},
        "LogisticRegression": {"best_params": lr_best, "best_cv_pr_auc": lr_best_score},
    }
    with open("reports/tuning_results.json", "w") as f:
        json.dump(tuning_results, f, indent=2)
    log.info("Tuning results saved to reports/tuning_results.json")
    return tuning_results


def compare_models(X: pd.DataFrame, y: pd.Series, scale_pos_weight: float,
                   n_pos: int) -> dict:
    """Train XGBoost and Logistic Regression, return comparison dict and save figure."""
    use_cv = n_pos < 20
    n_splits = min(5, n_pos)

    def _eval_model(model_obj, X_data, y_data):
        if use_cv:
            cv = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=42)
            oof = np.zeros(len(y_data))
            for tr, va in cv.split(X_data, y_data):
                model_obj.fit(X_data.iloc[tr], y_data.iloc[tr])
                oof[va] = model_obj.predict_proba(X_data.iloc[va])[:, 1]
            pr = average_precision_score(y_data, oof)
            roc = roc_auc_score(y_data, oof)
            return pr, roc
        else:
            X_tr, X_te, y_tr, y_te = train_test_split(
                X_data, y_data, test_size=0.2, stratify=y_data, random_state=42)
            model_obj.fit(X_tr, y_tr)
            prob = model_obj.predict_proba(X_te)[:, 1]
            return average_precision_score(y_te, prob), roc_auc_score(y_te, prob)

    xgb = XGBClassifier(
        n_estimators=300, max_depth=4, learning_rate=0.05,
        scale_pos_weight=scale_pos_weight, eval_metric="aucpr",
        random_state=42, verbosity=0,
    )
    lr = Pipeline([
        ("scaler", StandardScaler()),
        ("clf", LogisticRegression(
            class_weight="balanced", max_iter=1000, C=0.1,
            solver="lbfgs", random_state=42,
        )),
    ])

    log.info("Comparing models...")
    xgb_prauc, xgb_roc = _eval_model(xgb, X, y)
    lr_prauc, lr_roc = _eval_model(lr, X, y)

    eval_method = f"{n_splits}-fold CV" if use_cv else "80/20 split"
    comparison = {
        "evaluation": eval_method,
        "models": [
            {"name": "XGBoost", "pr_auc": xgb_prauc, "roc_auc": xgb_roc,
             "notes": f"scale_pos_weight={scale_pos_weight:.0f}, depth=4, lr=0.05"},
            {"name": "Logistic Regression", "pr_auc": lr_prauc, "roc_auc": lr_roc,
             "notes": "class_weight=balanced, C=0.1, StandardScaler"},
        ],
    }

    log.info("XGBoost     PR-AUC=%.4f  ROC-AUC=%.4f", xgb_prauc, xgb_roc)
    log.info("Logistic LR PR-AUC=%.4f  ROC-AUC=%.4f", lr_prauc, lr_roc)

    # Comparison bar chart
    model_names = ["XGBoost", "Logistic\nRegression"]
    pr_vals = [xgb_prauc, lr_prauc]
    roc_vals = [xgb_roc, lr_roc]
    x = np.arange(len(model_names))
    width = 0.35

    fig, axes = plt.subplots(1, 2, figsize=(10, 5))
    for ax, vals, metric in zip(axes, [pr_vals, roc_vals], ["PR-AUC", "ROC-AUC"]):
        bars = ax.bar(x, vals, width=0.5, color=["#4fc3f7", "#ef5350"], edgecolor="white")
        ax.set_xticks(x)
        ax.set_xticklabels(model_names)
        ax.set_ylabel(metric)
        ax.set_title(f"{metric} Comparison ({eval_method})")
        ax.set_ylim(0, max(vals) * 1.4)
        for bar, v in zip(bars, vals):
            ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + max(vals) * 0.02,
                    f"{v:.4f}", ha="center", va="bottom", fontsize=10)
    plt.tight_layout()
    fig.savefig(FIGURES_DIR / "model_comparison.png", dpi=150, bbox_inches="tight")
    plt.close(fig)

    with open("reports/model_comparison.json", "w") as f:
        json.dump(comparison, f, indent=2)
    log.info("Model comparison saved.")
    return comparison


def save_feature_importance(model: XGBClassifier, feature_names: list[str]) -> None:
    importances = model.feature_importances_
    fig, ax = plt.subplots(figsize=(7, 4))
    sorted_idx = np.argsort(importances)
    ax.barh([feature_names[i] for i in sorted_idx], importances[sorted_idx])
    ax.set_xlabel("Feature Importance (gain)")
    ax.set_title("XGBoost Feature Importances")
    fig.savefig(FIGURES_DIR / "feature_importance.png", dpi=150, bbox_inches="tight")
    plt.close(fig)


def save_shap_summary(explainer, X_test: pd.DataFrame) -> None:
    shap_values = explainer(X_test)
    fig, ax = plt.subplots(figsize=(9, 5))
    shap.summary_plot(shap_values, X_test, show=False)
    plt.savefig(FIGURES_DIR / "shap_summary.png", dpi=150, bbox_inches="tight")
    plt.close("all")


def main():
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)

    X_full, y, feature_cols = load_features()

    # Separate year column from features (used for temporal split, not as a model input)
    has_year = "year" in X_full.columns
    if has_year:
        year_col = X_full["year"]
        X = X_full[feature_cols]
    else:
        X = X_full[feature_cols]

    n_pos = int(y.sum())
    n_neg = int((y == 0).sum())
    scale_pos_weight = n_neg / n_pos if n_pos > 0 else 1.0
    log.info("scale_pos_weight = %.1f (neg=%d / pos=%d)", scale_pos_weight, n_neg, n_pos)

    # ── Temporal split (preferred when multi-year data is available) ──────────
    use_temporal = has_year and year_col.nunique() > 1 and (year_col == 2023).any()
    if use_temporal:
        train_mask = year_col < 2023
        test_mask  = year_col == 2023
        X_train, X_test = X[train_mask], X[test_mask]
        y_train, y_test = y[train_mask], y[test_mask]
        log.info("=== TEMPORAL SPLIT: train ≤2022 / test 2023 ===")
        log.info("Train: %d rows (%d pos) | Test: %d rows (%d pos)",
                 len(X_train), int(y_train.sum()), len(X_test), int(y_test.sum()))

        fold_model = XGBClassifier(
            n_estimators=500, max_depth=6, learning_rate=0.05,
            scale_pos_weight=scale_pos_weight, eval_metric="aucpr",
            early_stopping_rounds=30, random_state=42, verbosity=0,
        )
        fold_model.fit(X_train, y_train, eval_set=[(X_test, y_test)], verbose=False)

        y_prob = fold_model.predict_proba(X_test)[:, 1]
        pr_auc = average_precision_score(y_test, y_prob)
        roc_auc = roc_auc_score(y_test, y_prob)
        p_at_100 = precision_at_k(y_test.values, y_prob, k=min(100, len(y_test)))
        best_thresh = find_best_threshold(y_test.values, y_prob)
        y_pred = (y_prob >= best_thresh).astype(int)
        report = classification_report(y_test, y_pred, target_names=["Clean", "Fraud"],
                                       output_dict=True, zero_division=0)
        log.info("PR-AUC: %.4f | ROC-AUC: %.4f | P@100: %.4f", pr_auc, roc_auc, p_at_100)
        save_pr_curve(y_test.values, y_prob)
        save_roc_curve(y_test.values, y_prob)
        save_confusion_matrix(y_test.values, y_pred)
        metrics = {
            "evaluation": "temporal split (train ≤2022 / test 2023)",
            "pr_auc": pr_auc, "roc_auc": roc_auc, "precision_at_100": p_at_100,
            "n_train": int(len(X_train)), "n_test": int(len(X_test)),
            "n_pos_train": int(y_train.sum()), "n_pos_test": int(y_test.sum()),
            "classification_report": report,
        }

    # ── Fallback: cross-val or random split ───────────────────────────────────
    n_splits = min(5, n_pos)
    use_cv = (not use_temporal) and (n_pos < 20)

    if use_cv:
        log.info("Fewer than 20 positives — using %d-fold stratified CV for evaluation", n_splits)
        cv = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=42)
        oof_prob = np.zeros(len(y))
        for fold, (train_idx, val_idx) in enumerate(cv.split(X, y)):
            X_tr, X_val = X.iloc[train_idx], X.iloc[val_idx]
            y_tr, y_val = y.iloc[train_idx], y.iloc[val_idx]
            fold_model = XGBClassifier(
                n_estimators=300,
                max_depth=4,
                learning_rate=0.05,
                scale_pos_weight=scale_pos_weight,
                eval_metric="aucpr",
                random_state=42,
                verbosity=0,
            )
            fold_model.fit(X_tr, y_tr, verbose=False)
            oof_prob[val_idx] = fold_model.predict_proba(X_val)[:, 1]
            log.info("Fold %d: %d pos in val", fold + 1, y_val.sum())

        y_test_vals = y.values
        y_prob_cv = oof_prob
        pr_auc = average_precision_score(y_test_vals, y_prob_cv)
        roc_auc = roc_auc_score(y_test_vals, y_prob_cv)
        p_at_100 = precision_at_k(y_test_vals, y_prob_cv, k=min(100, len(y)))

        best_thresh = find_best_threshold(y_test_vals, y_prob_cv)
        y_pred_cv = (y_prob_cv >= best_thresh).astype(int)
        report = classification_report(y_test_vals, y_pred_cv, target_names=["Clean", "Fraud"],
                                       output_dict=True, zero_division=0)

        log.info("=== CROSS-VALIDATED EVALUATION RESULTS ===")
        log.info("PR-AUC (%d-fold CV): %.4f", n_splits, pr_auc)
        log.info("ROC-AUC:             %.4f", roc_auc)
        log.info("Precision@100:       %.4f", p_at_100)

        positive_rank_pct = np.mean([
            (y_prob_cv >= y_prob_cv[i]).mean() for i in np.where(y.values == 1)[0]
        ])
        log.info("Avg rank percentile of positives: %.1f%%", 100 * positive_rank_pct)

        # Save eval plots using OOF predictions
        save_pr_curve(y_test_vals, y_prob_cv)
        save_roc_curve(y_test_vals, y_prob_cv)
        save_confusion_matrix(y_test_vals, y_pred_cv)

        metrics = {
            "evaluation": f"{n_splits}-fold stratified CV (n_pos={n_pos})",
            "pr_auc": pr_auc,
            "roc_auc": roc_auc,
            "precision_at_100": p_at_100,
            "avg_positive_rank_pct": float(positive_rank_pct),
            "n_total": int(len(y)),
            "n_pos": n_pos,
            "classification_report": report,
        }
    elif not use_temporal:
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, stratify=y, random_state=42
        )
        log.info("Train: %d rows (%d pos) | Test: %d rows (%d pos)",
                 len(X_train), y_train.sum(), len(X_test), y_test.sum())

        fold_model = XGBClassifier(
            n_estimators=500,
            max_depth=6,
            learning_rate=0.05,
            scale_pos_weight=scale_pos_weight,
            eval_metric="aucpr",
            early_stopping_rounds=30,
            random_state=42,
            verbosity=0,
        )
        fold_model.fit(X_train, y_train, eval_set=[(X_test, y_test)], verbose=False)

        y_prob = fold_model.predict_proba(X_test)[:, 1]
        pr_auc = average_precision_score(y_test, y_prob)
        roc_auc = roc_auc_score(y_test, y_prob)
        p_at_100 = precision_at_k(y_test.values, y_prob, k=min(100, len(y_test)))
        best_thresh = find_best_threshold(y_test.values, y_prob)
        y_pred = (y_prob >= best_thresh).astype(int)
        report = classification_report(y_test, y_pred, target_names=["Clean", "Fraud"],
                                       output_dict=True, zero_division=0)
        log.info("PR-AUC: %.4f | ROC-AUC: %.4f", pr_auc, roc_auc)
        save_pr_curve(y_test.values, y_prob)
        save_roc_curve(y_test.values, y_prob)
        save_confusion_matrix(y_test.values, y_pred)
        metrics = {
            "evaluation": "80/20 train-test split",
            "pr_auc": pr_auc,
            "roc_auc": roc_auc,
            "precision_at_100": p_at_100,
            "n_train": int(len(X_train)),
            "n_test": int(len(X_test)),
            "n_pos_train": int(y_train.sum()),
            "n_pos_test": int(y_test.sum()),
            "classification_report": report,
        }

    with open("reports/metrics.json", "w") as f:
        json.dump(metrics, f, indent=2)

    # Hyperparameter tuning
    tune_hyperparameters(X, y, scale_pos_weight, n_pos)

    # Model comparison (XGBoost vs Logistic Regression)
    compare_models(X, y, scale_pos_weight, n_pos)

    # Train final model on ALL data for risk scoring
    log.info("Training final model on all %d providers for risk scores...", len(X))
    model = XGBClassifier(
        n_estimators=300,
        max_depth=4,
        learning_rate=0.05,
        scale_pos_weight=scale_pos_weight,
        random_state=42,
        verbosity=0,
    )
    model.fit(X, y, verbose=False)

    save_feature_importance(model, feature_cols)

    # SHAP
    log.info("Computing SHAP values (may take a moment)...")
    explainer = shap.TreeExplainer(model)

    # Use a sample of the data for SHAP summary plot (faster)
    X_sample = X.sample(min(500, len(X)), random_state=42)
    save_shap_summary(explainer, X_sample)

    # Predictions for all providers (used by Streamlit app)
    all_prob = model.predict_proba(X)[:, 1]
    predictions = pd.DataFrame(
        {"Prscrbr_NPI": X.index, "risk_score": all_prob, "true_label": y.values}
    )
    predictions.to_parquet(MODELS_DIR / "predictions.parquet", index=False)

    # Save model artifacts
    with open(MODELS_DIR / "xgb_model.pkl", "wb") as f:
        pickle.dump(model, f)
    with open(MODELS_DIR / "shap_explainer.pkl", "wb") as f:
        pickle.dump(explainer, f)
    with open(MODELS_DIR / "feature_list.json", "w") as f:
        json.dump(feature_cols, f)

    log.info("Artifacts saved to models/")
    log.info("Plots saved to reports/figures/")


if __name__ == "__main__":
    main()
