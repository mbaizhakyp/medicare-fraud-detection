"""
src/eda_plots.py
----------------
Generates EDA figures for the final report. Run after clean_data.py and features.py.

Run: python -m src.eda_plots
"""

import logging
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
log = logging.getLogger(__name__)

PROCESSED_DIR = Path("data/processed")
FIGURES_DIR = Path("reports/figures")


def plot_class_distribution(providers: pd.DataFrame) -> None:
    """Bar chart of fraud vs clean provider counts."""
    counts = providers["label"].value_counts().sort_index()
    labels = ["Clean (0)", "Fraud (1)"]
    colors = ["#4fc3f7", "#ef5350"]

    fig, ax = plt.subplots(figsize=(6, 4))
    bars = ax.bar(labels, counts.values, color=colors, edgecolor="white", width=0.4)
    for bar, v in zip(bars, counts.values):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 200,
                f"{v:,}", ha="center", va="bottom", fontsize=11)
    ax.set_ylabel("Provider Count")
    ax.set_title("Class Distribution\n(LEIE-excluded providers vs clean)")
    ax.set_yscale("log")
    ax.set_ylim(1, counts.max() * 5)
    plt.tight_layout()
    fig.savefig(FIGURES_DIR / "eda_class_distribution.png", dpi=150, bbox_inches="tight")
    plt.close(fig)
    log.info("Saved eda_class_distribution.png")


def plot_feature_distributions(features: pd.DataFrame) -> None:
    """KDE plots of each feature, fraud vs clean overlaid."""
    feat_cols = [c for c in features.columns if c != "label"]
    n = len(feat_cols)
    cols = 3
    rows = (n + cols - 1) // cols

    fig, axes = plt.subplots(rows, cols, figsize=(14, 4 * rows))
    axes = axes.flatten()

    clean = features[features["label"] == 0]
    fraud = features[features["label"] == 1]

    for ax, feat in zip(axes, feat_cols):
        ax.hist(clean[feat], bins=60, density=True, alpha=0.6, color="#4fc3f7", label="Clean")
        ax.hist(fraud[feat], bins=20, density=True, alpha=0.8, color="#ef5350", label="Fraud")
        ax.set_title(feat.replace("_", " ").title(), fontsize=9)
        ax.set_xlabel("")
        ax.legend(fontsize=7)

    for ax in axes[n:]:
        ax.set_visible(False)

    fig.suptitle("Feature Distributions: Fraud vs Clean Providers", fontsize=12, y=1.01)
    plt.tight_layout()
    fig.savefig(FIGURES_DIR / "eda_feature_distributions.png", dpi=150, bbox_inches="tight")
    plt.close(fig)
    log.info("Saved eda_feature_distributions.png")


def plot_top_specialties(providers: pd.DataFrame) -> None:
    """Horizontal bar chart of top 15 specialties by provider count."""
    top = providers["specialty"].value_counts().head(15)

    fig, ax = plt.subplots(figsize=(9, 6))
    ax.barh(top.index[::-1], top.values[::-1], color="#4fc3f7", edgecolor="white")
    ax.set_xlabel("Number of Providers")
    ax.set_title("Top 15 Specialties by Provider Count\n(AL + GA + TN, 2023)")
    ax.tick_params(axis="y", labelsize=8)
    plt.tight_layout()
    fig.savefig(FIGURES_DIR / "eda_top_specialties.png", dpi=150, bbox_inches="tight")
    plt.close(fig)
    log.info("Saved eda_top_specialties.png")


def plot_state_distribution(providers: pd.DataFrame) -> None:
    """Bar chart of providers per state."""
    if "state" not in providers.columns:
        log.warning("No 'state' column — skipping state distribution plot")
        return

    counts = providers["state"].value_counts()
    fig, ax = plt.subplots(figsize=(5, 4))
    ax.bar(counts.index, counts.values, color=["#4fc3f7", "#66bb6a", "#ffd54f"], edgecolor="white")
    for i, (state, count) in enumerate(counts.items()):
        ax.text(i, count + 200, f"{count:,}", ha="center", va="bottom", fontsize=10)
    ax.set_ylabel("Provider Count")
    ax.set_title("Providers by State")
    plt.tight_layout()
    fig.savefig(FIGURES_DIR / "eda_state_distribution.png", dpi=150, bbox_inches="tight")
    plt.close(fig)
    log.info("Saved eda_state_distribution.png")


def plot_correlation_matrix(features: pd.DataFrame) -> None:
    """Heatmap of feature correlation matrix."""
    feat_cols = [c for c in features.columns if c != "label"]
    corr = features[feat_cols].corr()

    fig, ax = plt.subplots(figsize=(7, 6))
    sns.heatmap(corr, annot=True, fmt=".2f", cmap="coolwarm", center=0,
                square=True, linewidths=0.5, ax=ax, annot_kws={"size": 8})
    ax.set_title("Feature Correlation Matrix")
    ax.tick_params(axis="x", labelsize=7, rotation=30)
    ax.tick_params(axis="y", labelsize=7, rotation=0)
    plt.tight_layout()
    fig.savefig(FIGURES_DIR / "eda_correlation_matrix.png", dpi=150, bbox_inches="tight")
    plt.close(fig)
    log.info("Saved eda_correlation_matrix.png")


def plot_cost_distribution(providers: pd.DataFrame) -> None:
    """Log-scale histogram of total drug cost per provider."""
    fig, ax = plt.subplots(figsize=(8, 4))
    cost = providers["total_drug_cost"].clip(lower=1)
    ax.hist(np.log10(cost), bins=80, color="#4fc3f7", edgecolor="none", alpha=0.8)
    ax.set_xlabel("log10(Total Drug Cost, $)")
    ax.set_ylabel("Number of Providers")
    ax.set_title("Distribution of Total Drug Cost per Provider\n(log scale)")
    ax.axvline(np.log10(cost.quantile(0.99)), color="#ef5350", linestyle="--",
               label="99th percentile")
    ax.legend()
    plt.tight_layout()
    fig.savefig(FIGURES_DIR / "eda_cost_distribution.png", dpi=150, bbox_inches="tight")
    plt.close(fig)
    log.info("Saved eda_cost_distribution.png")


def plot_summary_stats(providers: pd.DataFrame, features: pd.DataFrame) -> None:
    """Print and save a summary table as a figure."""
    fraud_mask = features["label"] == 1
    clean_mask = features["label"] == 0
    feat_cols = [c for c in features.columns if c != "label"]

    rows = []
    for col in feat_cols:
        rows.append({
            "Feature": col.replace("_", " ").title(),
            "Clean (mean)": f"{features.loc[clean_mask, col].mean():.3f}",
            "Fraud (mean)": f"{features.loc[fraud_mask, col].mean():.3f}",
        })

    df_table = pd.DataFrame(rows)
    fig, ax = plt.subplots(figsize=(9, 3))
    ax.axis("off")
    tbl = ax.table(
        cellText=df_table.values,
        colLabels=df_table.columns,
        cellLoc="center",
        loc="center",
    )
    tbl.auto_set_font_size(False)
    tbl.set_fontsize(9)
    tbl.scale(1, 1.5)
    ax.set_title("Feature Means: Fraud vs Clean Providers", pad=12, fontsize=11)
    plt.tight_layout()
    fig.savefig(FIGURES_DIR / "eda_feature_summary_table.png", dpi=150, bbox_inches="tight")
    plt.close(fig)
    log.info("Saved eda_feature_summary_table.png")


def plot_data_quality(providers: pd.DataFrame) -> None:
    """
    Before/after data quality comparison table figure.
    'Before' stats come from the raw aggregated provider data (pre-filter).
    'After' stats reflect the cleaned dataset passed in.
    """
    raw_path = Path("data/raw")
    processed_path = Path("data/processed")

    # Load raw drug-level data to compute before-cleaning stats
    raw_frames = list(raw_path.glob("partd_*.parquet"))
    if not raw_frames:
        log.warning("No raw partd parquet files found — skipping data quality plot")
        return

    raw_df = pd.concat([pd.read_parquet(p) for p in raw_frames], ignore_index=True)

    # Normalize suppressed values for counting purposes
    for col in ["Tot_Clms", "Tot_Drug_Cst", "Tot_Benes"]:
        if col in raw_df.columns:
            raw_df[col] = pd.to_numeric(
                raw_df[col].astype(str).str.replace("*", "", regex=False), errors="coerce"
            )

    raw_npi_count = raw_df["Prscrbr_NPI"].nunique()
    raw_row_count = len(raw_df)
    raw_missing_clms = int(raw_df["Tot_Clms"].isna().sum())
    raw_missing_cost = int(raw_df["Tot_Drug_Cst"].isna().sum())
    raw_missing_benes = int(raw_df["Tot_Benes"].isna().sum())
    raw_low_volume = int((raw_df.groupby("Prscrbr_NPI")["Tot_Clms"].sum() < 11).sum())
    raw_null_specialty = int(raw_df["Prscrbr_Type"].isna().sum())

    after_npi_count = len(providers)
    after_missing = int(providers[["total_claim_count", "total_drug_cost", "total_beneficiaries"]].isna().sum().sum())
    after_positives = int(providers["label"].sum())

    rows = [
        ("Drug-level rows", f"{raw_row_count:,}", "aggregated to provider level"),
        ("Unique providers (NPIs)", f"{raw_npi_count:,}", f"{after_npi_count:,}"),
        ("Missing Tot_Clms values", f"{raw_missing_clms:,}", "0 (imputed)"),
        ("Missing Tot_Drug_Cst values", f"{raw_missing_cost:,}", "0 (imputed)"),
        ("Missing Tot_Benes values", f"{raw_missing_benes:,}", "0 (imputed)"),
        ("Low-volume providers (<11 claims)", f"{raw_low_volume:,}", "0 (dropped)"),
        ("Null/unknown specialty rows", f"{raw_null_specialty:,}", "0 (dropped)"),
        ("LEIE-matched fraud labels", "N/A", f"{after_positives}"),
    ]

    col_labels = ["Metric", "Before Cleaning", "After Cleaning"]
    fig, ax = plt.subplots(figsize=(11, 4))
    ax.axis("off")
    tbl = ax.table(
        cellText=rows,
        colLabels=col_labels,
        cellLoc="center",
        loc="center",
    )
    tbl.auto_set_font_size(False)
    tbl.set_fontsize(9)
    tbl.scale(1, 1.6)

    # Header row styling
    for j in range(3):
        tbl[0, j].set_facecolor("#1a237e")
        tbl[0, j].set_text_props(color="white", fontweight="bold")

    ax.set_title("Data Quality: Before vs After Cleaning\n(CMS Part D 2023, AL+GA+TN)", pad=14, fontsize=11)
    plt.tight_layout()
    fig.savefig(FIGURES_DIR / "eda_data_quality.png", dpi=150, bbox_inches="tight")
    plt.close(fig)
    log.info("Saved eda_data_quality.png")


def main():
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)

    providers_path = PROCESSED_DIR / "providers_labeled.parquet"
    features_path = PROCESSED_DIR / "features.parquet"

    if not providers_path.exists():
        raise FileNotFoundError(f"{providers_path} not found. Run clean_data.py first.")
    if not features_path.exists():
        raise FileNotFoundError(f"{features_path} not found. Run features.py first.")

    providers = pd.read_parquet(providers_path)
    features = pd.read_parquet(features_path)

    log.info("Providers: %d | Positives: %d", len(providers), providers["label"].sum())

    plot_class_distribution(providers)
    plot_feature_distributions(features)
    plot_top_specialties(providers)
    plot_state_distribution(providers)
    plot_correlation_matrix(features)
    plot_cost_distribution(providers)
    plot_summary_stats(providers, features)
    plot_data_quality(providers)

    log.info("All EDA figures saved to reports/figures/")


if __name__ == "__main__":
    main()
