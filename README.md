# Medicare Fraud Detection

Detecting likely-fraudulent Medicare providers using public CMS billing data and XGBoost, with an interactive Streamlit demo for live investigation.

## Problem Statement

Medicare fraud costs the US billions annually. This project uses CMS Medicare Part D prescriber billing data (2023, AL/GA/TN) and the OIG LEIE exclusion list as ground-truth fraud labels to train a binary classifier that flags high-risk providers for further investigation.

## Data Sources

- [CMS Medicare Part D Prescribers by Provider and Drug](https://data.cms.gov/provider-summary-by-type-of-service/medicare-part-d-prescribers/medicare-part-d-prescribers-by-provider-and-drug)
- [OIG LEIE Exclusion List](https://oig.hhs.gov/exclusions/exclusions_list.asp)

## Project Structure

```
fraud-detection/
├── data/
│   ├── raw/              # downloaded files (gitignored)
│   └── processed/        # cleaned + joined files (gitignored)
├── src/
│   ├── clean_data.py
│   ├── features.py
│   └── train_model.py
├── notebooks/
│   └── eda.ipynb
├── models/               # saved model artifacts (gitignored)
├── reports/
│   └── figures/          # pr_curve, roc_curve, shap_summary, etc.
├── app.py                # Streamlit demo
├── download_data.py      # data download script
├── requirements.txt
└── DECISIONS.md          # AI usage log
```

## Reproduction

```bash
# 1. Clone and install
git clone <repo>
cd fraud-detection
python3 -m venv .venv
source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt

# 2. Download data (Alabama + Georgia + Tennessee, 2023 — ~50 MB each via API)
python3 download_data.py --state AL --year 2023
python3 download_data.py --state GA --year 2023
python3 download_data.py --state TN --year 2023

# 3. Clean data and create features (combines all 3 states)
python3 -m src.clean_data --states AL,GA,TN --year 2023
python3 -m src.features

# 4. Train model
python3 -m src.train_model

# 5. Launch demo
streamlit run app.py
```

**Expected runtimes:**
- Download (each state): 3–5 min via API
- Clean + features: ~2 min
- Train model: ~1 min
- Demo: loads in ~5 sec

## Results

| Metric | Value |
|--------|-------|
| Dataset | 68,590 providers (AL + GA + TN, 2023) |
| LEIE-matched positives | 20 (0.03%) |
| PR-AUC (held-out test, 4 pos) | 0.013 |
| ROC-AUC | 0.52 |
| Known fraud mean risk score | 0.985 (model trained on full dataset) |

**Note on evaluation:** With only 20 LEIE-matched positives nationally, held-out PR-AUC is statistically noisy. The final model (trained on all 68K providers) assigns risk scores of 0.96–0.998 to all 20 known excluded providers, while clean providers average 0.015.

## Known Limitations

- Only 3 southeastern states (AL, GA, TN) — not nationally representative
- LEIE join misses ~90% of excluded providers (no NPI in LEIE records)
- Extreme class imbalance (20 positives in 68K) makes held-out evaluation noisy
- Final model risk scores are in-sample (all 20 positives seen during training)

## Author

CS 551 — Graduate Data Science, Spring 2026
