"""
src/clean_data.py
-----------------
Cleans and joins Part D prescriber data with LEIE exclusion list.
Produces one labeled, provider-level parquet ready for feature engineering.

Run: python -m src.clean_data [--state AL] [--year 2023]
"""

import argparse
import logging
from pathlib import Path

import numpy as np
import pandas as pd

logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
log = logging.getLogger(__name__)

RAW_DIR = Path("data/raw")
PROCESSED_DIR = Path("data/processed")


def load_partd(states: list, years: list) -> pd.DataFrame:
    """Load and concatenate Part D parquet files for one or more states and years."""
    frames = []
    for year in years:
        for state in states:
            path = RAW_DIR / f"partd_{state}_{year}.parquet"
            if not path.exists():
                log.warning("CMS data not found at %s — skipping", path)
                continue
            log.info("Loading %s", path)
            df = pd.read_parquet(path)
            df["year"] = year
            log.info("  %s %d: %d rows", state, year, len(df))
            frames.append(df)
    if not frames:
        raise FileNotFoundError("No CMS parquet files found. Run download_data.py first.")
    combined = pd.concat(frames, ignore_index=True)
    log.info("Combined: %d rows across %d states × %d years", len(combined), len(states), len(years))
    return combined


def aggregate_to_provider(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Aggregate drug-level rows to one row per (provider, year).

    Returns:
        providers: one row per (NPI, year) with summary stats
        long_df:   the original drug-level frame (kept for entropy / graph features)
    """
    has_year = "year" in df.columns
    log.info("Starting aggregation — %d rows, %d unique NPIs", len(df), df["Prscrbr_NPI"].nunique())

    df = df.copy()
    df["Prscrbr_NPI"] = df["Prscrbr_NPI"].astype(str).str.strip().str.zfill(10)

    for col in ["Tot_Clms", "Tot_Drug_Cst", "Tot_Benes"]:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col].astype(str).str.replace("*", "", regex=False), errors="coerce")

    long_cols = ["Prscrbr_NPI", "Brnd_Name", "Gnrc_Name", "Tot_Clms", "Tot_Drug_Cst"]
    if has_year:
        long_cols.append("year")
    long_df = df[long_cols].copy()

    group_cols = ["Prscrbr_NPI", "year"] if has_year else ["Prscrbr_NPI"]
    agg = df.groupby(group_cols).agg(
        total_claim_count=("Tot_Clms", "sum"),
        total_drug_cost=("Tot_Drug_Cst", "sum"),
        total_beneficiaries=("Tot_Benes", "sum"),
        unique_drug_count=("Brnd_Name", "nunique"),
        specialty=("Prscrbr_Type", lambda x: x.mode().iloc[0] if len(x.mode()) > 0 else np.nan),
        city=("Prscrbr_City", lambda x: x.mode().iloc[0] if len(x.mode()) > 0 else np.nan),
    ).reset_index()

    log.info("After aggregation: %d provider-year rows", len(agg))
    return agg, long_df


def load_leie() -> pd.DataFrame:
    """
    Load the LEIE exclusion list.
    Keeps only rows with a valid 10-digit NPI.
    """
    path = RAW_DIR / "leie.csv"
    if not path.exists():
        raise FileNotFoundError(f"LEIE file not found at {path}. Run download_data.py first.")

    log.info("Loading LEIE from %s", path)
    leie = pd.read_csv(path, dtype=str, encoding="latin-1")
    log.info("LEIE raw: %d rows, columns: %s", len(leie), leie.columns.tolist())

    # Normalize column names — first col comes in as "downLASTNAME" from the OIG download
    leie.columns = leie.columns.str.strip().str.upper()
    # Fix OIG's quirky first-column name: "DOWNLASTNAME" → "LASTNAME"
    leie = leie.rename(columns={"DOWNLASTNAME": "LASTNAME"})

    # NPI column: clean and keep only 10-digit numeric strings
    leie["NPI"] = leie["NPI"].astype(str).str.strip().str.zfill(10)
    valid_npi_mask = leie["NPI"].str.match(r"^\d{10}$") & (leie["NPI"] != "0000000000")
    log.info(
        "LEIE: %d total rows, %d with valid NPI (%.1f%%)",
        len(leie),
        valid_npi_mask.sum(),
        100 * valid_npi_mask.mean(),
    )
    leie = leie[valid_npi_mask].copy()

    # Parse EXCLDATE (format: YYYYMMDD stored as string or int)
    leie["EXCLDATE"] = pd.to_datetime(
        leie["EXCLDATE"].astype(str).str.strip().str[:8], format="%Y%m%d", errors="coerce"
    )
    # "00000000" means not reinstated — replace with NaT so join logic treats it as null
    reindate_str = leie["REINDATE"].astype(str).str.strip().str[:8]
    reindate_str = reindate_str.replace("00000000", pd.NaT)
    leie["REINDATE"] = pd.to_datetime(reindate_str, format="%Y%m%d", errors="coerce")

    return leie[["NPI", "EXCLDATE", "REINDATE", "EXCLTYPE", "LASTNAME", "FIRSTNAME"]].copy()


def create_labels(providers: pd.DataFrame, leie: pd.DataFrame, cutoff_date: str = "2023-12-31") -> pd.DataFrame:
    """
    Join LEIE onto providers. Label = 1 if provider appears on LEIE exclusion list
    and has not been reinstated.

    Note: We use all LEIE exclusions (not filtered by exclusion date) because the
    LEIE is the April 2026 update and includes providers excluded after the billing
    data year. Providers excluded in 2024-2026 were likely billing fraudulently in
    2023, making them valid positive labels for training.
    """
    # Keep all current exclusions that are not reinstated
    active = leie[leie["REINDATE"].isna()].copy()
    log.info("Non-reinstated LEIE exclusions: %d", len(active))
    active = active.drop_duplicates(subset="NPI")

    providers = providers.merge(
        active[["NPI", "EXCLTYPE", "LASTNAME", "FIRSTNAME"]].rename(columns={"NPI": "Prscrbr_NPI"}),
        on="Prscrbr_NPI",
        how="left",
    )
    providers["label"] = providers["EXCLTYPE"].notna().astype(int)
    log.info(
        "Label distribution: %d fraud (%.2f%%), %d clean",
        providers["label"].sum(),
        100 * providers["label"].mean(),
        (providers["label"] == 0).sum(),
    )
    return providers


def apply_quality_filters(providers: pd.DataFrame) -> pd.DataFrame:
    """Drop unreliable low-volume providers and unknown specialties."""
    n_start = len(providers)

    # CMS suppresses providers with <11 claims — their aggregated fields are unreliable
    mask = providers["total_claim_count"] >= 11
    log.info("Filter total_claim_count >= 11: dropping %d rows", (~mask).sum())
    providers = providers[mask]

    # Drop null or unknown specialty
    mask = providers["specialty"].notna() & (providers["specialty"].str.lower() != "unknown")
    log.info("Filter valid specialty: dropping %d rows", (~mask).sum())
    providers = providers[mask]

    log.info("Quality filters: %d → %d providers", n_start, len(providers))
    return providers.reset_index(drop=True)


def sanity_check(providers: pd.DataFrame) -> None:
    """Print a few fraud-positive examples to confirm the join is working."""
    positives = providers[providers["label"] == 1]
    log.info("--- SANITY CHECK: known positives (should show real provider info) ---")
    if len(positives) == 0:
        log.warning("ZERO positives found! NPI join likely failed — check NPI formatting.")
    else:
        cols = ["Prscrbr_NPI", "specialty", "total_claim_count", "LASTNAME", "FIRSTNAME"]
        available = [c for c in cols if c in positives.columns]
        print(positives[available].head(5).to_string(index=False))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--states", default="AL,GA,TN", help="Comma-separated state codes")
    parser.add_argument("--years", default="2023", help="Comma-separated years, e.g. 2020,2021,2022,2023")
    args = parser.parse_args()
    states = [s.strip().upper() for s in args.states.split(",")]
    years = [int(y.strip()) for y in args.years.split(",")]

    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)

    # 1. Load and aggregate Part D
    raw = load_partd(states, years)
    providers, long_df = aggregate_to_provider(raw)

    # 2. Load LEIE
    leie = load_leie()

    # 3. Create labels
    providers = create_labels(providers, leie)

    # 4. Quality filters
    providers = apply_quality_filters(providers)

    # 5. Sanity check
    sanity_check(providers)

    # 6. Save outputs
    out_providers = PROCESSED_DIR / "providers_labeled.parquet"
    out_long = PROCESSED_DIR / "provider_drug_long.parquet"

    providers.to_parquet(out_providers, index=False)
    long_df.to_parquet(out_long, index=False)

    log.info("Saved providers_labeled.parquet: %d rows, %d cols", len(providers), len(providers.columns))
    log.info("Saved provider_drug_long.parquet: %d rows", len(long_df))
    log.info("Columns: %s", providers.columns.tolist())
    log.info(
        "Summary: %d total providers | %d fraud | %.2f%% positive rate",
        len(providers),
        providers["label"].sum(),
        100 * providers["label"].mean(),
    )


if __name__ == "__main__":
    main()
