"""
src/features.py
---------------
Computes 4 engineered features per provider from the cleaned provider data.

Fraud-signal rationale is documented in each function's docstring
(these notes are intended for the report's Methodology section).

Run: python -m src.features
"""

import logging
from pathlib import Path

import numpy as np
import pandas as pd

logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
log = logging.getLogger(__name__)

PROCESSED_DIR = Path("data/processed")


def cost_per_beneficiary_zscore(providers: pd.DataFrame) -> pd.Series:
    """
    Z-score of cost-per-beneficiary within each specialty group.

    Fraud signal: A provider charging far more per patient than peers in the same
    specialty (e.g., 3+ std devs above the mean) may be billing for services not
    rendered, using higher-cost formulations unnecessarily, or upcoding.
    Within-specialty normalization removes the confound that some specialties
    (e.g., oncology) legitimately prescribe expensive drugs.
    """
    cost_per_bene = providers["total_drug_cost"] / providers["total_beneficiaries"].replace(0, np.nan)

    zscore = providers.groupby("specialty")["total_drug_cost"].transform(
        lambda x: (x - x.mean()) / (x.std() + 1e-9)
    )
    # Replace inf/NaN from single-member specialty groups with 0 (neutral)
    zscore = zscore.replace([np.inf, -np.inf], np.nan).fillna(0)
    return zscore.rename("cost_per_beneficiary_zscore")


def unique_drug_entropy(providers: pd.DataFrame, long_df: pd.DataFrame) -> pd.Series:
    """
    Shannon entropy of each provider's drug-prescription distribution.

    Fraud signal: Very low entropy means a provider prescribes almost exclusively
    one or a few drugs — a hallmark of pill-mill operations (e.g., prescribing
    only opioids). High entropy reflects legitimate diverse prescribing patterns.
    Formula: H = -sum(p_i * log(p_i)) where p_i = claims_i / total_claims.
    """
    # Normalize NPI in long_df to match providers
    long_df = long_df.copy()
    long_df["Prscrbr_NPI"] = long_df["Prscrbr_NPI"].astype(str).str.strip().str.zfill(10)
    long_df["Tot_Clms"] = pd.to_numeric(
        long_df["Tot_Clms"].astype(str).str.replace("*", "", regex=False), errors="coerce"
    ).fillna(0)

    def _entropy(group):
        counts = group["Tot_Clms"].values
        total = counts.sum()
        if total == 0:
            return 0.0
        p = counts / total
        p = p[p > 0]
        return float(-np.sum(p * np.log(p)))

    entropy_map = long_df.groupby("Prscrbr_NPI").apply(_entropy)
    result = providers["Prscrbr_NPI"].map(entropy_map).fillna(0)
    return result.rename("unique_drug_entropy")


def high_cost_drug_ratio(providers: pd.DataFrame, long_df: pd.DataFrame) -> pd.Series:
    """
    Fraction of a provider's claims that are for high-cost drugs.

    A drug is "high-cost" if its national median cost-per-claim exceeds the 90th
    percentile across all drugs. Fraud signal: providers heavily billing high-cost
    drugs, especially when generics are available, may be choosing premium-priced
    formulations to maximize reimbursement.
    """
    long_df = long_df.copy()
    long_df["Prscrbr_NPI"] = long_df["Prscrbr_NPI"].astype(str).str.strip().str.zfill(10)
    long_df["Tot_Clms"] = pd.to_numeric(
        long_df["Tot_Clms"].astype(str).str.replace("*", "", regex=False), errors="coerce"
    ).fillna(0)
    long_df["Tot_Drug_Cst"] = pd.to_numeric(
        long_df["Tot_Drug_Cst"].astype(str).str.replace("*", "", regex=False), errors="coerce"
    ).fillna(0)

    # Cost per claim per drug, national median
    long_df["cost_per_claim"] = np.where(
        long_df["Tot_Clms"] > 0, long_df["Tot_Drug_Cst"] / long_df["Tot_Clms"], np.nan
    )
    drug_median_cost = long_df.groupby("Brnd_Name")["cost_per_claim"].median()
    p90 = drug_median_cost.quantile(0.90)
    high_cost_drugs = set(drug_median_cost[drug_median_cost > p90].index)
    log.info("High-cost drugs (>90th pctile, median cost/claim > $%.0f): %d drugs", p90, len(high_cost_drugs))

    long_df["is_high_cost"] = long_df["Brnd_Name"].isin(high_cost_drugs)
    provider_high_cost = long_df.groupby("Prscrbr_NPI").apply(
        lambda g: g.loc[g["is_high_cost"], "Tot_Clms"].sum() / (g["Tot_Clms"].sum() + 1e-9)
    )
    result = providers["Prscrbr_NPI"].map(provider_high_cost).fillna(0)
    return result.rename("high_cost_drug_ratio")


def total_claim_count_log(providers: pd.DataFrame) -> pd.Series:
    """
    Log-transformed total claim count.

    Claim volume is heavily right-skewed — a few providers have orders of magnitude
    more claims than most. log1p compression makes this usable as a model feature
    and also captures the intuition that very high-volume providers can be either
    legitimate (large practice) or fraudulent (billing mills).
    """
    return np.log1p(providers["total_claim_count"]).rename("total_claim_count_log")


def brand_to_generic_ratio(providers: pd.DataFrame, long_df: pd.DataFrame) -> pd.Series:
    """
    Fraction of claims that are brand-name (vs generic) drugs.

    Fraud signal: fraudulent providers sometimes prescribe expensive brand-name
    drugs when cheaper generics exist, inflating reimbursement amounts. This
    feature captures systematic brand preference unexplained by clinical need.
    """
    long_df = long_df.copy()
    long_df["Prscrbr_NPI"] = long_df["Prscrbr_NPI"].astype(str).str.strip().str.zfill(10)
    long_df["Tot_Clms"] = pd.to_numeric(
        long_df["Tot_Clms"].astype(str).str.replace("*", "", regex=False), errors="coerce"
    ).fillna(0)

    # Brand name != generic name (rough proxy for brand-name prescription)
    if "Gnrc_Name" not in long_df.columns:
        log.warning("Gnrc_Name column not found — skipping brand_to_generic_ratio")
        return pd.Series(0.0, index=providers.index, name="brand_to_generic_ratio")

    long_df["is_brand"] = long_df["Brnd_Name"].str.lower() != long_df["Gnrc_Name"].str.lower()
    provider_brand = long_df.groupby("Prscrbr_NPI").apply(
        lambda g: g.loc[g["is_brand"], "Tot_Clms"].sum() / (g["Tot_Clms"].sum() + 1e-9)
    )
    result = providers["Prscrbr_NPI"].map(provider_brand).fillna(0.5)
    return result.rename("brand_to_generic_ratio")


def drug_rarity_score(providers: pd.DataFrame, long_df: pd.DataFrame) -> pd.Series:
    """
    Mean rarity of a provider's prescribed drugs, derived from the
    bipartite provider-drug network.

    For each drug, rarity = 1 / (number of providers who prescribe it).
    A provider's score is the claim-weighted average rarity across all their drugs.

    Fraud signal: fraudulent providers sometimes prescribe unusual drug combinations
    or rare high-cost compounds that few legitimate providers use. High rarity score
    indicates the provider's drug mix is atypical for the network — a graph-level
    anomaly not captured by billing volume or entropy alone.
    """
    long_df = long_df.copy()
    long_df["Prscrbr_NPI"] = long_df["Prscrbr_NPI"].astype(str).str.strip().str.zfill(10)
    long_df["Tot_Clms"] = pd.to_numeric(
        long_df["Tot_Clms"].astype(str).str.replace("*", "", regex=False), errors="coerce"
    ).fillna(0)

    # Number of distinct providers per drug (degree in bipartite graph)
    drug_provider_count = long_df.groupby("Brnd_Name")["Prscrbr_NPI"].nunique()
    total_providers = long_df["Prscrbr_NPI"].nunique()
    # Normalize: fraction of providers who prescribe this drug (0=rare, 1=universal)
    drug_prevalence = (drug_provider_count / total_providers).rename("prevalence")

    long_df["rarity"] = 1.0 - long_df["Brnd_Name"].map(drug_prevalence).fillna(1.0)

    # Claim-weighted mean rarity per provider
    def _weighted_rarity(g):
        w = g["Tot_Clms"].values
        r = g["rarity"].values
        total = w.sum()
        return float((w * r).sum() / total) if total > 0 else float(r.mean())

    rarity_map = long_df.groupby("Prscrbr_NPI").apply(_weighted_rarity)
    result = providers["Prscrbr_NPI"].map(rarity_map).fillna(0.5)
    return result.rename("drug_rarity_score")


def build_feature_matrix(providers: pd.DataFrame, long_df: pd.DataFrame) -> pd.DataFrame:
    """Assemble all features into one dataframe indexed by NPI (or NPI+year)."""
    log.info("Building feature matrix for %d provider-year rows", len(providers))
    providers = providers.copy()
    providers["Prscrbr_NPI"] = providers["Prscrbr_NPI"].astype(str).str.strip().str.zfill(10)

    has_year = "year" in providers.columns

    features = pd.DataFrame({"Prscrbr_NPI": providers["Prscrbr_NPI"].values})
    if has_year:
        features["year"] = providers["year"].values

    features["cost_per_beneficiary_zscore"] = cost_per_beneficiary_zscore(providers).values
    features["unique_drug_entropy"] = unique_drug_entropy(providers, long_df).values
    features["high_cost_drug_ratio"] = high_cost_drug_ratio(providers, long_df).values
    features["total_claim_count_log"] = total_claim_count_log(providers).values
    features["brand_to_generic_ratio"] = brand_to_generic_ratio(providers, long_df).values
    features["drug_rarity_score"] = drug_rarity_score(providers, long_df).values
    features["label"] = providers["label"].values

    features = features.set_index("Prscrbr_NPI")

    # Final NaN check
    nan_counts = features.isna().sum()
    if nan_counts.any():
        log.warning("NaNs in feature matrix:\n%s", nan_counts[nan_counts > 0])
        features = features.fillna(0)

    log.info("Feature matrix shape: %s", features.shape)
    log.info("Features: %s", features.columns.tolist())
    log.info("Label distribution:\n%s", features["label"].value_counts().to_string())
    return features


def main():
    providers_path = PROCESSED_DIR / "providers_labeled.parquet"
    long_path = PROCESSED_DIR / "provider_drug_long.parquet"

    if not providers_path.exists():
        raise FileNotFoundError(f"{providers_path} not found. Run clean_data.py first.")

    providers = pd.read_parquet(providers_path)
    long_df = pd.read_parquet(long_path)

    features = build_feature_matrix(providers, long_df)

    out_path = PROCESSED_DIR / "features.parquet"
    features.to_parquet(out_path)
    log.info("Saved features to %s", out_path)


if __name__ == "__main__":
    main()
