# Data Download — Quickstart

You have two paths. Pick whichever is faster for you.

---

## Path 1: Just click the links in your browser (simplest, 5 min)

If you only want to get the files onto your machine quickly, download these directly. No Python needed.

### 1. LEIE exclusion list (~15 MB, the fraud "answer key")

**Direct download:** https://oig.hhs.gov/exclusions/downloadables/UPDATED.csv

This is the January 2026 update, refreshed monthly. The file is small — downloads in seconds. Save it as `leie.csv` somewhere you can find it.

**Schema / record layout:** https://oig.hhs.gov/exclusions/files/leie_record_layout.pdf

### 2. CMS Medicare Part D Prescribers by Provider and Drug (~2–3 GB per year)

You want the newest available year, which is **2023**. Pick one:

- **2023 (newest, recommended):** https://data.cms.gov/sites/default/files/2025-04/0d5915ce-002c-4d87-bde8-24ffb08bb6cc/MUP_DPR_RY25_P04_V10_DY23_NPIBN.csv
- **2022:** https://data.cms.gov/sites/default/files/2024-05/18f82097-61a6-4889-9941-9a0b6ad7523c/MUP_DPR_RY24_P04_V10_DY22_NPIBN.csv
- **2021:** https://data.cms.gov/sites/default/files/2024-05/43359391-e7fa-40b9-9bd4-5dc295e18712/MUP_DPR_RY24_P04_V10_DY21_NPIBN.csv
- **2020:** https://data.cms.gov/sites/default/files/2024-05/75fecc51-c9e8-4904-b570-9da9dc101721/MUP_DPR_RY24_P04_V10_DY20_NPIBN.csv

**Data dictionary (column definitions):** https://data.cms.gov/resources/medicare-part-d-prescribers-by-provider-and-drug-data-dictionary

**Landing page (browse all years / see metadata):** https://data.cms.gov/provider-summary-by-type-of-service/medicare-part-d-prescribers/medicare-part-d-prescribers-by-provider-and-drug

Heads up: these files are large (~2–3 GB each). Don't click all four. Just grab 2023. You can later add more years for the full report if time allows.

---

## Path 2: Run the Python script (recommended — filters by state, much smaller)

The script downloads only your state's data via the CMS API (~50–200 MB instead of 2–3 GB) and grabs the LEIE in one go.

### Setup

```bash
# From your project root
pip install requests pandas pyarrow tqdm
```

### Run it

```bash
# Default: Alabama, 2023
python download_data.py

# Other state / year
python download_data.py --state TX --year 2023

# If the API is slow or flaky, fall back to bulk download
python download_data.py --bulk

# Already got one of the files? Skip it
python download_data.py --skip-leie
python download_data.py --skip-cms
```

### What you'll get

```
data/raw/
├── leie.csv                         # ~15 MB, ~75K exclusion records
└── partd_AL_2023.parquet            # ~50-200 MB for Alabama, 500K-2M rows
```

The script prints column names and row counts after each download so you can sanity-check before moving on.

---

## Recommended approach for you

You're in Tuscaloosa, AL. Run the script with defaults (Alabama, 2023) — the state filter keeps the file small enough that everything downstream (cleaning, feature engineering, model training) will run in minutes instead of hours. If the CMS API misbehaves, re-run with `--bulk` and it'll grab the full national file then filter locally.

**Start the LEIE download right now in a browser tab while you set up the rest of the project.** It takes 10 seconds and is one less thing to wait on.

---

## If something goes wrong

- **"403 Forbidden" or "connection refused" on CMS**: the API occasionally rate-limits. Wait 60 seconds and retry, or use `--bulk`.
- **Zero rows returned from API**: double-check your state abbreviation is two uppercase letters (`AL`, not `Alabama` or `al`).
- **LEIE download returns HTML instead of CSV**: the OIG sometimes 302-redirects. The `requests` library follows redirects by default, so this should "just work" — if not, copy the URL into your browser and download manually.
- **Out of disk space on `--bulk`**: the full CSV is ~2.5 GB and the script keeps both the CSV and the filtered parquet temporarily. Free up 5 GB before running bulk mode.
