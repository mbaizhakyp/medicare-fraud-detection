"""
app.py — Medicare Fraud Risk Dashboard (Streamlit demo)
Run: streamlit run app.py
"""

import json
import pickle
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap
import streamlit as st

# ── Page config ──────────────────────────────────────────────────────────────
st.set_page_config(
    layout="wide",
    page_title="Medicare Fraud Detection",
    page_icon="🏥",
)

MODELS_DIR = Path("models")
PROCESSED_DIR = Path("data/processed")


# ── Data loading (cached) ─────────────────────────────────────────────────────

@st.cache_data
def load_predictions() -> pd.DataFrame:
    return pd.read_parquet(MODELS_DIR / "predictions.parquet")


@st.cache_data
def load_providers() -> pd.DataFrame:
    return pd.read_parquet(PROCESSED_DIR / "providers_labeled.parquet")


@st.cache_data
def load_long() -> pd.DataFrame:
    return pd.read_parquet(PROCESSED_DIR / "provider_drug_long.parquet")


@st.cache_data
def load_features() -> pd.DataFrame:
    return pd.read_parquet(PROCESSED_DIR / "features.parquet")


@st.cache_resource
def load_model():
    with open(MODELS_DIR / "xgb_model.pkl", "rb") as f:
        return pickle.load(f)


@st.cache_resource
def load_explainer():
    with open(MODELS_DIR / "shap_explainer.pkl", "rb") as f:
        return pickle.load(f)


@st.cache_data
def load_feature_names() -> list[str]:
    with open(MODELS_DIR / "feature_list.json") as f:
        return json.load(f)


def check_artifacts() -> bool:
    required = [
        MODELS_DIR / "predictions.parquet",
        MODELS_DIR / "xgb_model.pkl",
        MODELS_DIR / "shap_explainer.pkl",
        MODELS_DIR / "feature_list.json",
        PROCESSED_DIR / "providers_labeled.parquet",
        PROCESSED_DIR / "provider_drug_long.parquet",
        PROCESSED_DIR / "features.parquet",
    ]
    missing = [str(p) for p in required if not p.exists()]
    if missing:
        st.error("Missing model artifacts. Run the pipeline first:\n\n"
                 "```\npython -m src.clean_data\npython -m src.features\npython -m src.train_model\n```\n\n"
                 f"Missing files:\n" + "\n".join(f"- {m}" for m in missing))
        return False
    return True


# ── Sidebar ───────────────────────────────────────────────────────────────────

def sidebar():
    st.sidebar.title("🏥 Medicare Fraud Detection")
    view = st.sidebar.radio(
        "View",
        ["Overview", "Provider Table", "Provider Detail"],
    )
    st.sidebar.markdown("---")
    with st.sidebar.expander("About"):
        st.markdown(
            "**CS 551 — Graduate Data Science, Spring 2026**\n\n"
            "This dashboard uses an XGBoost model trained on CMS Medicare Part D "
            "prescriber data (Southeast US: AL, GA, TN — 2020–2023) to flag providers at high risk of "
            "Medicare fraud, using the OIG LEIE exclusion list as ground-truth labels.\n\n"
            "_Class project using public data only. Not for clinical or legal use._"
        )
    return view


# ── View 1: Overview ──────────────────────────────────────────────────────────

def view_overview(predictions: pd.DataFrame, providers: pd.DataFrame) -> None:
    st.title("Medicare Fraud Risk Dashboard")
    st.markdown(
        "This tool ranks Medicare Part D prescribers by their likelihood of fraudulent billing, "
        "using an XGBoost model trained on behavioral billing features."
    )
    st.markdown("---")

    high_risk = predictions[predictions["risk_score"] >= 0.5]
    total_cost = providers["total_drug_cost"].sum()

    col1, col2, col3 = st.columns(3)
    col1.metric("Total Providers Analyzed", f"{len(predictions):,}")
    col2.metric("Flagged High-Risk (score ≥ 0.5)", f"{len(high_risk):,}")
    col3.metric("Total Drug Spend", f"${total_cost / 1e6:.1f}M")

    st.markdown("### Risk Score Distribution")
    fig, ax = plt.subplots(figsize=(10, 4))
    ax.hist(predictions["risk_score"], bins=50, edgecolor="white", color="steelblue")
    ax.axvline(0.5, color="red", linestyle="--", label="High-risk threshold (0.5)")
    ax.set_xlabel("Risk Score (model probability of fraud)")
    ax.set_ylabel("Number of Providers")
    ax.set_title("Distribution of Fraud Risk Scores — Southeast US (AL, GA, TN) 2020–2023")
    ax.legend()
    st.pyplot(fig)
    plt.close(fig)

    st.markdown("### How it works")
    st.markdown(
        "The model uses 6 billing behavior features:\n"
        "- **Cost per beneficiary z-score** — how far above peers in the same specialty\n"
        "- **Drug entropy** — diversity of prescribed drugs (low = pill-mill signal)\n"
        "- **High-cost drug ratio** — fraction of claims for premium-priced drugs\n"
        "- **Log claim volume** — total claims (log-scaled)\n"
        "- **Brand-to-generic ratio** — preference for brand names over generics\n"
        "- **Drug rarity score** — claim-weighted mean rarity of prescribed drugs (bipartite network signal)\n\n"
        "Trained on 2020–2022 data; tested on held-out 2023 data (temporal split). "
        "Providers on the OIG LEIE exclusion list are used as ground-truth fraud labels."
    )


# ── View 2: Provider Table ────────────────────────────────────────────────────

def view_provider_table(predictions: pd.DataFrame, providers: pd.DataFrame) -> None:
    st.title("Provider Risk Table")

    # Merge predictions with provider info
    preds = predictions.copy()
    preds["Prscrbr_NPI"] = preds["Prscrbr_NPI"].astype(str).str.zfill(10)
    provs = providers.copy()
    provs["Prscrbr_NPI"] = provs["Prscrbr_NPI"].astype(str).str.zfill(10)

    merged = preds.merge(
        provs[["Prscrbr_NPI", "specialty", "total_claim_count", "total_drug_cost", "city"]],
        on="Prscrbr_NPI", how="left"
    )
    merged = merged.sort_values("risk_score", ascending=False)

    # Sidebar filters
    specialties = sorted(merged["specialty"].dropna().unique().tolist())
    selected_specialties = st.sidebar.multiselect("Specialty", specialties, default=[])
    score_range = st.sidebar.slider("Risk Score Range", 0.0, 1.0, (0.0, 1.0), 0.01)

    filtered = merged.copy()
    if selected_specialties:
        filtered = filtered[filtered["specialty"].isin(selected_specialties)]
    filtered = filtered[
        (filtered["risk_score"] >= score_range[0]) &
        (filtered["risk_score"] <= score_range[1])
    ]

    st.markdown(f"Showing **{min(50, len(filtered))}** of **{len(filtered):,}** providers")

    display_cols = {
        "Prscrbr_NPI": "NPI",
        "specialty": "Specialty",
        "city": "City",
        "total_claim_count": "Total Claims",
        "total_drug_cost": "Total Drug Cost ($)",
        "risk_score": "Risk Score",
        "true_label": "On LEIE",
    }
    show_df = filtered[list(display_cols.keys())].head(50).rename(columns=display_cols)
    show_df["Total Drug Cost ($)"] = show_df["Total Drug Cost ($)"].map("${:,.0f}".format)
    show_df["Risk Score"] = show_df["Risk Score"].map("{:.4f}".format)
    show_df["On LEIE"] = show_df["On LEIE"].map({1: "YES", 0: ""})

    st.dataframe(show_df, use_container_width=True, height=600)

    if len(filtered) > 50:
        if st.button("Load 50 more"):
            st.dataframe(
                filtered[list(display_cols.keys())].iloc[50:100].rename(columns=display_cols),
                use_container_width=True,
            )


# ── View 3: Provider Detail ───────────────────────────────────────────────────

def view_provider_detail(
    predictions: pd.DataFrame,
    providers: pd.DataFrame,
    long_df: pd.DataFrame,
    features_df: pd.DataFrame,
    model,
    explainer,
    feature_names: list[str],
) -> None:
    st.title("Provider Detail")

    # Normalize NPIs
    predictions = predictions.copy()
    predictions["Prscrbr_NPI"] = predictions["Prscrbr_NPI"].astype(str).str.zfill(10)
    providers = providers.copy()
    providers["Prscrbr_NPI"] = providers["Prscrbr_NPI"].astype(str).str.zfill(10)
    long_df = long_df.copy()
    long_df["Prscrbr_NPI"] = long_df["Prscrbr_NPI"].astype(str).str.zfill(10)

    # NPI input
    top_risk = predictions.sort_values("risk_score", ascending=False).head(20)["Prscrbr_NPI"].tolist()
    npi_input = st.text_input(
        "Enter Provider NPI (10 digits)",
        placeholder="e.g. " + (top_risk[0] if top_risk else "1234567890"),
    )
    if not npi_input:
        st.info("Enter a 10-digit NPI above to see provider details.")
        st.markdown("**Top 5 highest-risk providers:**")
        st.write(top_risk[:5])
        return

    npi = str(npi_input).strip().zfill(10)

    # Look up provider
    prov_row = providers[providers["Prscrbr_NPI"] == npi]
    pred_row = predictions[predictions["Prscrbr_NPI"] == npi]

    if prov_row.empty:
        st.error(f"NPI `{npi}` not found in the dataset. Check the number and try again.")
        return

    prov = prov_row.iloc[0]
    risk_score = pred_row["risk_score"].iloc[0] if not pred_row.empty else 0.0
    on_leie = int(pred_row["true_label"].iloc[0]) if not pred_row.empty else 0

    # Summary card
    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Specialty", prov.get("specialty", "N/A"))
    col2.metric("Total Claims", f"{prov.get('total_claim_count', 0):,.0f}")
    col3.metric("Total Drug Cost", f"${prov.get('total_drug_cost', 0):,.0f}")
    col4.metric("Risk Score", f"{risk_score:.4f}")

    if on_leie:
        st.error("⚠️ This provider appears on the OIG LEIE exclusion list.")
    else:
        st.success("✅ Provider not found on LEIE exclusion list.")

    st.markdown("---")

    # SHAP waterfall plot
    if npi in features_df.index:
        st.subheader("Why was this provider flagged? (SHAP explanation)")
        X_row = features_df.loc[[npi], feature_names]
        try:
            sv = explainer(X_row)
            fig, ax = plt.subplots(figsize=(9, 4))
            shap.plots.waterfall(sv[0], show=False)
            st.pyplot(plt.gcf())
            plt.close("all")
        except Exception as e:
            st.warning(f"Could not generate SHAP waterfall: {e}")
    else:
        st.warning("Feature data not available for this provider (filtered out during cleaning).")

    st.markdown("---")

    # Top drugs
    st.subheader("Top 10 Prescribed Drugs")
    prov_drugs = long_df[long_df["Prscrbr_NPI"] == npi].copy()
    if prov_drugs.empty:
        st.info("No drug-level data available for this provider.")
    else:
        prov_drugs["Tot_Clms"] = pd.to_numeric(
            prov_drugs["Tot_Clms"].astype(str).str.replace("*", "", regex=False), errors="coerce"
        )
        top_drugs = (
            prov_drugs.groupby("Brnd_Name")["Tot_Clms"]
            .sum()
            .sort_values(ascending=False)
            .head(10)
            .reset_index()
            .rename(columns={"Brnd_Name": "Drug", "Tot_Clms": "Total Claims"})
        )
        st.dataframe(top_drugs, use_container_width=True)


# ── Main ──────────────────────────────────────────────────────────────────────

def main():
    if not check_artifacts():
        st.stop()

    predictions = load_predictions()
    providers = load_providers()
    long_df = load_long()
    features_df = load_features()
    model = load_model()
    explainer = load_explainer()
    feature_names = load_feature_names()

    view = sidebar()

    if view == "Overview":
        view_overview(predictions, providers)
    elif view == "Provider Table":
        view_provider_table(predictions, providers)
    elif view == "Provider Detail":
        view_provider_detail(
            predictions, providers, long_df, features_df, model, explainer, feature_names
        )


if __name__ == "__main__":
    main()
