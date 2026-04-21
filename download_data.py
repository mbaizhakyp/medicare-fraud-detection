"""
download_data.py
----------------
Downloads Medicare Part D prescriber data (filtered by state) and the LEIE
exclusion list into data/raw/.

Run from project root:
    python download_data.py                    # defaults: Alabama, 2023
    python download_data.py --state TX --year 2023
    python download_data.py --bulk             # download full national CSV instead (slow, ~2-3 GB)

Requires: pip install requests pandas pyarrow tqdm
"""

import argparse
import sys
import time
from pathlib import Path

import pandas as pd
import requests
from tqdm import tqdm

# -----------------------------------------------------------------------------
# Constants
# -----------------------------------------------------------------------------
RAW_DIR = Path("data/raw")

LEIE_URL = "https://oig.hhs.gov/exclusions/downloadables/UPDATED.csv"

# CMS Part D Prescriber by Provider and Drug — dataset UUIDs per year
# (Verified April 2026 from https://catalog.data.gov/dataset/medicare-part-d-prescribers-by-provider-and-drug-ad73e)
CMS_API_BASE = "https://data.cms.gov/data-api/v1/dataset"
CMS_DATASET_IDS = {
    2023: "9552739e-3d05-4c1b-8eff-ecabf391e2e5",  # latest
    2022: "b101b457-ffa4-49bb-8fd9-27c1266086e2",
    2021: "f68114ed-f854-4ffc-9c6e-ed78b5e2f8d0",
    2020: "7795fe20-e80e-435a-a9ed-d2d65e05feeb",
}

# Bulk CSV download URLs (full national file, no filtering possible)
CMS_BULK_URLS = {
    2023: "https://data.cms.gov/sites/default/files/2025-04/0d5915ce-002c-4d87-bde8-24ffb08bb6cc/MUP_DPR_RY25_P04_V10_DY23_NPIBN.csv",
    2022: "https://data.cms.gov/sites/default/files/2024-05/18f82097-61a6-4889-9941-9a0b6ad7523c/MUP_DPR_RY24_P04_V10_DY22_NPIBN.csv",
    2021: "https://data.cms.gov/sites/default/files/2024-05/43359391-e7fa-40b9-9bd4-5dc295e18712/MUP_DPR_RY24_P04_V10_DY21_NPIBN.csv",
    2020: "https://data.cms.gov/sites/default/files/2024-05/75fecc51-c9e8-4904-b570-9da9dc101721/MUP_DPR_RY24_P04_V10_DY20_NPIBN.csv",
}

PAGE_SIZE = 5000  # CMS API max per page


# -----------------------------------------------------------------------------
# LEIE download
# -----------------------------------------------------------------------------
def download_leie(out_path: Path) -> None:
    """Download the OIG LEIE CSV (full exclusion list). ~15 MB."""
    print(f"[LEIE] Downloading from {LEIE_URL}")
    resp = requests.get(LEIE_URL, stream=True, timeout=60)
    resp.raise_for_status()

    total = int(resp.headers.get("content-length", 0))
    with open(out_path, "wb") as f, tqdm(
        total=total, unit="B", unit_scale=True, desc="LEIE"
    ) as pbar:
        for chunk in resp.iter_content(chunk_size=8192):
            f.write(chunk)
            pbar.update(len(chunk))

    # Quick sanity check
    df = pd.read_csv(out_path, dtype=str, nrows=5)
    print(f"[LEIE] Saved to {out_path}")
    print(f"[LEIE] Columns: {df.columns.tolist()}")
    print(f"[LEIE] Sample row:\n{df.iloc[0].to_dict()}")

    # Count rows (quick)
    row_count = sum(1 for _ in open(out_path, encoding="utf-8", errors="ignore")) - 1
    print(f"[LEIE] Total records: {row_count:,}")


# -----------------------------------------------------------------------------
# CMS download — API path (state-filtered, recommended)
# -----------------------------------------------------------------------------
def download_partd_api(state: str, year: int, out_path: Path) -> None:
    """
    Download Part D prescriber-by-drug for one state, one year, via the CMS API.
    Paginates in PAGE_SIZE chunks. Writes parquet (5x smaller than CSV).
    """
    if year not in CMS_DATASET_IDS:
        raise ValueError(
            f"Year {year} not supported. Available: {list(CMS_DATASET_IDS.keys())}"
        )

    dataset_id = CMS_DATASET_IDS[year]
    url = f"{CMS_API_BASE}/{dataset_id}/data"
    params = {
        "filter[Prscrbr_State_Abrvtn]": state,
        "size": PAGE_SIZE,
        "offset": 0,
    }

    print(f"[CMS] Downloading Part D {year} for state={state}")
    print(f"[CMS] Endpoint: {url}")

    all_rows = []
    offset = 0
    with tqdm(desc=f"CMS {state} {year}", unit="rows") as pbar:
        while True:
            params["offset"] = offset
            try:
                resp = requests.get(url, params=params, timeout=120)
                resp.raise_for_status()
            except requests.exceptions.RequestException as e:
                print(f"\n[CMS] API error at offset {offset}: {e}")
                print("[CMS] Tip: try --bulk to download the full national CSV instead.")
                sys.exit(1)

            page = resp.json()
            if not page:
                break

            all_rows.extend(page)
            pbar.update(len(page))
            offset += len(page)

            if len(page) < PAGE_SIZE:
                break  # last page

            time.sleep(0.1)  # be gentle to the API

    if not all_rows:
        print(f"[CMS] WARNING: no rows returned for state={state}, year={year}")
        print("[CMS] Check that the state abbreviation is correct (e.g. 'AL' not 'Alabama').")
        sys.exit(1)

    df = pd.DataFrame(all_rows)
    df.to_parquet(out_path, index=False)

    print(f"[CMS] Saved {len(df):,} rows to {out_path}")
    print(f"[CMS] Columns: {df.columns.tolist()}")
    print(f"[CMS] Unique providers (NPI): {df['Prscrbr_NPI'].nunique():,}")
    print(f"[CMS] File size: {out_path.stat().st_size / 1e6:.1f} MB")


# -----------------------------------------------------------------------------
# CMS download — bulk path (full national file, fallback)
# -----------------------------------------------------------------------------
def download_partd_bulk(year: int, state_filter: str, out_path: Path) -> None:
    """
    Download the full national CSV, then filter to one state, save as parquet.
    Streams in chunks so it doesn't blow up memory. Expect ~2-3 GB download.
    """
    if year not in CMS_BULK_URLS:
        raise ValueError(
            f"Year {year} not supported. Available: {list(CMS_BULK_URLS.keys())}"
        )

    url = CMS_BULK_URLS[year]
    tmp_path = out_path.with_suffix(".full.csv")

    print(f"[CMS-BULK] Downloading full national CSV for {year}")
    print(f"[CMS-BULK] URL: {url}")
    print(f"[CMS-BULK] This is a large file (~2-3 GB). Go make coffee.")

    resp = requests.get(url, stream=True, timeout=600)
    resp.raise_for_status()

    total = int(resp.headers.get("content-length", 0))
    with open(tmp_path, "wb") as f, tqdm(
        total=total, unit="B", unit_scale=True, desc=f"CMS bulk {year}"
    ) as pbar:
        for chunk in resp.iter_content(chunk_size=1024 * 1024):  # 1 MB chunks
            f.write(chunk)
            pbar.update(len(chunk))

    print(f"[CMS-BULK] Downloaded to {tmp_path}, now filtering to state={state_filter}")

    # Filter by state in chunks to avoid loading whole file to RAM
    filtered_frames = []
    for chunk_df in tqdm(
        pd.read_csv(tmp_path, dtype=str, chunksize=500_000),
        desc="Filtering",
    ):
        filtered = chunk_df[chunk_df["Prscrbr_State_Abrvtn"] == state_filter]
        if len(filtered) > 0:
            filtered_frames.append(filtered)

    if not filtered_frames:
        print(f"[CMS-BULK] WARNING: no rows for state={state_filter}")
        sys.exit(1)

    df = pd.concat(filtered_frames, ignore_index=True)
    df.to_parquet(out_path, index=False)

    print(f"[CMS-BULK] Saved {len(df):,} filtered rows to {out_path}")
    print(f"[CMS-BULK] You can delete {tmp_path} to save disk space.")


# -----------------------------------------------------------------------------
# Main
# -----------------------------------------------------------------------------
def main():
    parser = argparse.ArgumentParser(
        description="Download CMS Part D and LEIE data for fraud-detection project."
    )
    parser.add_argument(
        "--state", default="AL", help="Two-letter state abbreviation (default: AL)"
    )
    parser.add_argument(
        "--year",
        type=int,
        default=2023,
        choices=[2020, 2021, 2022, 2023],
        help="Data year (default: 2023, the newest available)",
    )
    parser.add_argument(
        "--bulk",
        action="store_true",
        help="Use bulk CSV download instead of API (slower but more reliable)",
    )
    parser.add_argument(
        "--skip-leie", action="store_true", help="Skip LEIE download"
    )
    parser.add_argument(
        "--skip-cms", action="store_true", help="Skip CMS download"
    )
    args = parser.parse_args()

    RAW_DIR.mkdir(parents=True, exist_ok=True)

    if not args.skip_leie:
        leie_path = RAW_DIR / "leie.csv"
        if leie_path.exists():
            print(f"[LEIE] {leie_path} exists, skipping. Delete to re-download.")
        else:
            download_leie(leie_path)
        print()

    if not args.skip_cms:
        cms_path = RAW_DIR / f"partd_{args.state}_{args.year}.parquet"
        if cms_path.exists():
            print(f"[CMS] {cms_path} exists, skipping. Delete to re-download.")
        else:
            if args.bulk:
                download_partd_bulk(args.year, args.state, cms_path)
            else:
                download_partd_api(args.state, args.year, cms_path)

    print("\n[DONE] All downloads complete. Files in data/raw/")


if __name__ == "__main__":
    main()
