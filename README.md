# Medicare Fraud Detection

How many records should an analyst review if they can only inspect a small fraction of Medicare Part D billing data? This course project compares two ways to shortlist prescribers from Alabama, Georgia and Tennessee using XGBoost.

[Explore the review queue](https://mbaizhakyp.com/workspace.html#medicare) · [Saved metrics](reports/metrics.json) · [Training code](src/train_model.py)

![Portfolio visualization of the 100 highest scores, with two exclusion-list matches highlighted](docs/review-queue.png)

## What an analyst can learn

Switch from **Top 100 scores** to **F1 cutoff** in the portfolio demo. In the 2023 evaluation, the smaller queue removes 83 records while retaining both matches. Both strategies miss 18 of the 20 matches in 68,590 records.

| Selection rule | Records to review | Matches | Precision | Recall |
| --- | ---: | ---: | ---: | ---: |
| Highest 100 scores | 100 | 2 | 2.00% | 10% |
| Threshold maximizing F1 | 17 | 2 | 11.76% | 10% |

The counts come from the [saved classification report](reports/metrics.json). At the selected threshold, 10% recall on 20 matches gives two hits. Dividing two by the reported precision gives 17 flagged records. The dot display groups outcomes and does not show individual ranks.

**What counts as a match?** The pipeline joins a prescriber's National Provider Identifier (NPI) to an active entry in the OIG exclusion list. An exclusion cannot establish fraudulent billing. Unmatched records can include missed links, and the list includes exclusions after the billing year. Treat this as a retrospective ranking exercise.

## From billing rows to scores

```mermaid
flowchart TD
    C[CMS Part D drug records] --> P[Aggregate by provider and year]
    O[OIG exclusion list] --> J[Join labels by NPI]
    P --> J
    J --> F[Build prescribing features]
    F --> T[Train on 2020–2022]
    T --> V[Evaluate on 2023]
    V --> R[Metrics and review queues]
    F --> M[Refit on all years]
    M --> S[Streamlit scores and SHAP explanations]
```

The temporal split uses 188,421 earlier records with 158 matches. On 2023 data, average precision was **0.0355** and ROC AUC was **0.8706**. With so few matches, the review table makes the cost of false positives easier to see.

![Precision and recall across score thresholds](reports/figures/pr_curve.png)

**Evaluation limits.** The training script uses 2023 for early stopping and threshold selection, so performance on a future year remains unknown. The local Streamlit app uses a separate model fitted on all years. Its provider detail view shows which features influenced an in-sample score. SHAP contributions do not explain why a provider was excluded.

## Reproduce the pipeline

Use Python in a fresh environment. The [CMS data](https://data.cms.gov/provider-summary-by-type-of-service/medicare-part-d-prescribers/medicare-part-d-prescribers-by-provider-and-drug) cover four years and three states. The [OIG list](https://oig.hhs.gov/exclusions/exclusions_list.asp) changes over time, so a fresh download can change labels and results. Running training rewrites local reports.

```bash
git clone https://github.com/mbaizhakyp/medicare-fraud-detection.git
cd medicare-fraud-detection
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt

for year in 2020 2021 2022 2023; do
  for state in AL GA TN; do
    python download_data.py --state "$state" --year "$year" || exit 1
  done
done

python -m src.clean_data --states AL,GA,TN --years 2020,2021,2022,2023
python -m src.features
python -m src.train_model
streamlit run app.py
```

Check that `reports/metrics.json` identifies a temporal split before comparing scores. A single year triggers a different evaluation path. For a code walkthrough, start with [label construction](src/clean_data.py), [features](src/features.py) and the [dashboard](app.py).

CS 551 — Graduate Data Science, Spring 2026
