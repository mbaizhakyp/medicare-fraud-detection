# Appendix A: AI Usage Log

All AI-assisted interactions during this project are documented below in the required structured format.

---

AI Log Entry #1
--------------------------------------------
Date:       2026-03-xx
Tool:       Claude (claude-sonnet-4-6, via Claude Code CLI)
Used by:    Margulan Baizhakyp
Phase:      Planning / Data Acquisition

PURPOSE:
Needed to understand the CMS Part D public API structure and determine
how to download prescriber-level billing data filtered by state.

PROMPT:
"Read @CLAUDE_CODE_INSTRUCTIONS.md @DOWNLOAD_README.md and figure out
what to do. I want to build a Medicare fraud detection project."

AI OUTPUT (Summary):
Claude read both instruction files and proposed a pipeline: download CMS
Part D data via the public API using state filters, join with OIG LEIE
exclusion list on NPI, engineer fraud-signal features, train XGBoost,
and deploy as a Streamlit dashboard.

YOUR ACTION:
Adopted the overall pipeline structure. Confirmed the CMS API endpoint
and LEIE data source matched what the instruction files described. Decided
to start with Alabama only, then expand.

FINAL RESULT:
download_data.py handles CMS API pagination and LEIE download. See
download_data.py, lines 1–120.

---

AI Log Entry #2
--------------------------------------------
Date:       2026-04-xx
Tool:       Claude (claude-sonnet-4-6, via Claude Code CLI)
Used by:    Margulan Baizhakyp
Phase:      Data Cleaning / Debugging

PURPOSE:
Zero LEIE-matched positives after joining — every excluded provider in
the 2023 Alabama data had an exclusion date after 2023, so the date
cutoff was filtering them all out.

PROMPT:
"We have 0 positives after the LEIE join. The label column is all zeros."

AI OUTPUT (Summary):
Diagnosed that src/clean_data.py applied an exclusion date cutoff
(EXCL_DATE <= 2023-12-31), but all LEIE records overlapping our NPI set
had 2024–2026 exclusion dates because the LEIE file is the April 2026
snapshot. Proposed removing the date cutoff entirely.

YOUR ACTION:
Removed the exclusion date filter. Verified that using the current LEIE
snapshot (all non-reinstated records) is correct — an excluded provider
is still excluded regardless of when the exclusion was recorded. Also
discovered the LEIE first column parses as "DOWNLASTNAME" after
.str.upper(); fixed with explicit rename.

FINAL RESULT:
src/clean_data.py, lines 60–95 (LEIE loading and join). Date cutoff
removed; REINDATE "00000000" replaced with pd.NaT.

---

AI Log Entry #3
--------------------------------------------
Date:       2026-04-xx
Tool:       Claude (claude-sonnet-4-6, via Claude Code CLI)
Used by:    Margulan Baizhakyp
Phase:      Data Cleaning / Feature Engineering

PURPOSE:
Alabama alone had only 5 LEIE-matched positives, causing the model to
collapse (PR-AUC ~0.0005). Needed more positive labels.

PROMPT:
"We only have 5 positives with Alabama data. The model is not learning
anything. Should I change the topic?"

AI OUTPUT (Summary):
Advised against changing the topic. Explained that label sparsity is
intrinsic to fraud detection — even production systems at CMS operate
at <0.1% positive rates. Proposed downloading Georgia and Tennessee to
reach ~20 positives, and switching to stratified K-fold CV for more
reliable evaluation with small positive counts.

YOUR ACTION:
Downloaded GA and TN data (each ~50 MB via CMS API). Updated
clean_data.py to accept --states AL,GA,TN and concatenate before
aggregating. Updated train_model.py to use StratifiedKFold when n_pos < 20.
Result: 20 positives across 68,590 providers.

FINAL RESULT:
src/clean_data.py --states parameter (lines 110–130). Multi-state data
at data/raw/. 20 LEIE-matched positives confirmed in reports/metrics.json.

---

AI Log Entry #4
--------------------------------------------
Date:       2026-04-xx
Tool:       Claude (claude-sonnet-4-6, via Claude Code CLI)
Used by:    Margulan Baizhakyp
Phase:      Feature Engineering

PURPOSE:
Needed to define fraud-signal features that are defensible and
interpretable, not just any features that happen to correlate.

PROMPT:
"Help me engineer features for fraud detection from CMS Part D billing data."

AI OUTPUT (Summary):
Proposed five features: (1) cost-per-beneficiary z-score within specialty
(removes specialty confound), (2) Shannon entropy of drug prescription mix
(pill-mill signal), (3) high-cost drug ratio vs 90th-percentile threshold,
(4) log-transformed claim count, (5) brand-to-generic ratio. Provided
implementation code for each.

YOUR ACTION:
Adopted all five features. Modified cost z-score to use within-specialty
groupby transform (not global). Added explicit handling of single-member
specialty groups (fill with 0). Modified entropy calculation to handle
CMS suppressed values (asterisk "*" in claim counts).

FINAL RESULT:
src/features.py, functions cost_per_beneficiary_zscore, unique_drug_entropy,
high_cost_drug_ratio, total_claim_count_log, brand_to_generic_ratio.

---

AI Log Entry #5
--------------------------------------------
Date:       2026-04-xx
Tool:       Claude (claude-sonnet-4-6, via Claude Code CLI)
Used by:    Margulan Baizhakyp
Phase:      Modeling

PURPOSE:
Needed to handle extreme class imbalance (20 positives in 68,590 providers)
without oversampling, which can cause data leakage in tree models.

PROMPT:
"How should I handle the class imbalance for XGBoost? Should I use SMOTE?"

AI OUTPUT (Summary):
Recommended scale_pos_weight = n_negatives / n_positives = 3428 instead
of SMOTE. Explained that SMOTE is designed for linear models; tree models
handle imbalance better through sample weighting. Also recommended using
PR-AUC as the primary metric (not accuracy or ROC-AUC) for extreme imbalance.

YOUR ACTION:
Adopted scale_pos_weight=3428. Used PR-AUC as primary evaluation metric.
Used eval_metric="aucpr" in XGBoost fitting. Added Precision@100 as a
secondary metric relevant to investigators working a prioritized list.

FINAL RESULT:
src/train_model.py, XGBClassifier initialization (lines 212–222).
Metrics reported in reports/metrics.json.

---

AI Log Entry #6
--------------------------------------------
Date:       2026-04-xx
Tool:       Claude (claude-sonnet-4-6, via Claude Code CLI)
Used by:    Margulan Baizhakyp
Phase:      Deployment

PURPOSE:
Needed to build a Streamlit dashboard that lets a user explore provider
risk scores and understand why a specific provider was flagged.

PROMPT:
"Help me build a Streamlit app with three views: overview histogram,
provider table, and provider detail with SHAP waterfall."

AI OUTPUT (Summary):
Generated app.py with three tabs using st.tabs(). Overview tab: histogram
of risk scores. Provider Table tab: filterable dataframe sorted by risk score
descending. Provider Detail tab: NPI text input → load provider data → call
shap.plots.waterfall → st.pyplot(). Used @st.cache_data and
@st.cache_resource decorators.

YOUR ACTION:
Adopted the structure. Modified the SHAP waterfall call to use
explainer(X_row) with sv[0] indexing. Added LEIE warning banner (red
st.error box) for confirmed fraud providers. Added top-10 drugs table
from the raw drug-level data.

FINAL RESULT:
app.py, complete file. Demo accessible at http://localhost:8501.

---

AI Log Entry #7
--------------------------------------------
Date:       2026-04-21
Tool:       Claude (claude-sonnet-4-6, via Claude Code CLI)
Used by:    Margulan Baizhakyp
Phase:      Writing / Presentation

PURPOSE:
Needed to create presentation slides and a timed script within the
6-minute hard limit discovered in presentation_plan_slides.pdf.

PROMPT:
"Can you make me a presentation with a script? The limit is 6 minutes."

AI OUTPUT (Summary):
Generated presentation.html (reveal.js, 6 slides) with speaker notes in
each slide, and PRESENTATION_SCRIPT.md with per-slide timing (title 20s,
problem 1min, pipeline 1:20, results 50s, demo 1:30, close 30s) totaling
5:30 with Q&A buffer. Included demo walkthrough instructions for NPI
1992883201.

YOUR ACTION:
Reviewed timing against the official rubric (signal at 5:30, mic cut at
6:30). Kept all content. Added NPI 1992883201 demo path to checklist.

FINAL RESULT:
presentation.html and PRESENTATION_SCRIPT.md at project root.

---

AI Log Entry #8
--------------------------------------------
Date:       2026-04-21
Tool:       Claude (claude-sonnet-4-6, via Claude Code CLI)
Used by:    Margulan Baizhakyp
Phase:      Modeling / Writing

PURPOSE:
Project requirements mandate at least 2 model families. Only XGBoost
existed. Also needed ablation study (CS 551 graduate requirement) and
EDA visualizations for the report.

PROMPT:
"proceed" (after gap analysis showing missing 2nd model, ablation, EDA)

AI OUTPUT (Summary):
Added logistic regression (Pipeline with StandardScaler + class_weight=
"balanced") to train_model.py with a compare_models() function that
saves model_comparison.json and model_comparison.png. Created
src/ablation.py (drop one feature at a time, record PR-AUC delta, save
ablation.png). Created src/eda_plots.py (7 figures: class distribution,
feature distributions, top specialties, correlation matrix, cost
distribution, summary stats table).

YOUR ACTION:
Ran all three scripts. Verified outputs in reports/figures/. The
comparison revealed logistic regression achieved higher PR-AUC (0.0123)
than XGBoost (0.0013) on the same 80/20 split — an honest and interesting
finding retained for the report's Results section.

FINAL RESULT:
src/train_model.py (compare_models function added), src/ablation.py,
src/eda_plots.py. 13 figures in reports/figures/.
