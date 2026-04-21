# Presentation Script — 6 MINUTES HARD LIMIT
### CS 551 | Session 3, Wed Apr 22, 2026 | 10:00–10:50 AM
### Instructor signals at 5:30. Mic cut at 6:30. No exceptions.

---

## TIMING OVERVIEW

| Slide | Content | Time | Cumulative |
|-------|---------|------|-----------|
| 1 | Title | 20s | 0:20 |
| 2 | Problem & Data | 1:00 | 1:20 |
| 3 | Pipeline & Methods | 1:20 | 2:40 |
| 4 | Results | 0:50 | 3:30 |
| 5 | **Live Demo** | 1:30 | 5:00 |
| 6 | Lessons & close | 0:30 | 5:30 |
| — | Q&A buffer | 0:30 | 6:00 |

**Practice with a timer. Stop at 5:30 if you're on slide 6. Never skip the demo.**

---

## SLIDE 1 — Title (~20 seconds)

> "Hi, I'm Margulan. My project is an end-to-end Medicare fraud detection system using publicly available federal billing data. I'll cover the problem, the pipeline I built, the results, and do a live demo. Let's go."

---

## SLIDE 2 — Problem & Data (~1 minute)

> "Medicare fraud costs 60 to 90 billion dollars a year — roughly 10 cents of every Medicare dollar. Current detection is almost entirely reactive: you need a tip or a whistleblower. My question is: can we flag risky providers from billing patterns they've already left behind?

> I used two public datasets. First, CMS publishes Medicare Part D prescriber billing at the drug level — I downloaded 2023 data for Alabama, Georgia, and Tennessee: 1.9 million records aggregated to 68,590 unique providers. Second, the OIG LEIE is the federal list of providers excluded for fraud — that's my ground truth. After joining on NPI, the provider identifier, I have 20 confirmed fraud providers out of 68,590. That's 0.03% — extreme class imbalance, which is expected in fraud detection."

---

## SLIDE 3 — Pipeline & Methods (~1 minute 20 seconds)

> "The pipeline is fully automated — four commands from a clean checkout. Let me walk through the key design choices.

> I engineer five billing-behavior features. Drug entropy is the most interesting: it's the Shannon entropy of each provider's prescription mix. A pill mill prescribing almost exclusively opioids has very low entropy. A legitimate doctor prescribing dozens of different drugs to different patients has high entropy. The cost z-score is computed within specialty — an oncologist spending ten thousand dollars per patient is normal; a family doctor doing the same is a red flag. Within-specialty normalization removes that confound.

> For modeling I used XGBoost with scale_pos_weight set to 3,428 — the ratio of negatives to positives. This tells the model each fraud case is worth 3,400 normal cases during training. No SMOTE needed for tree models."

---

## SLIDE 4 — Results (~50 seconds)

> "I want to be honest about evaluation. The held-out PR-AUC is 0.013 — that's 40 times better than the 0.0003 random baseline, but with only 4 positives in my test set, it's statistically noisy.

> What I can show more clearly is risk score separation: the final model assigns scores above 0.96 to all 20 known fraudsters, while the 68,000 clean providers average 0.015.

> Two limitations worth flagging: I couldn't implement beneficiary_concentration or weekend_claim_ratio from my proposal — they require patient-level data that the public CMS files don't include. And the final scores are in-sample for the 20 positives. The April 30 report adds temporal validation."

---

## SLIDE 5 — LIVE DEMO (~1 minute 30 seconds)

**[Alt-Tab to browser at http://localhost:8501 — have it open and ready BEFORE you present]**

> "Let me show the dashboard." **[Overview tab]**

> "This is the risk score distribution across all 68,000 providers. Almost everyone clusters near zero — there's a small high-risk tail on the right." **[~10s]**

> "Provider Table — sorted by risk score descending. The top of the list is entirely LEIE-flagged providers." **[~10s]**

> **[Provider Detail — type: 1992883201]**

> "NPI 1992883201. Internal Medicine. 13,171 claims. $378,000 in drug costs. Risk score: 0.9984. The red banner confirms they're on the LEIE exclusion list.

> The SHAP waterfall shows exactly why: log claim volume is the dominant driver at plus 5.98. This provider billed an extraordinary number of claims for their specialty. That's a specific, actionable lead for an investigator — not just 'this looks suspicious,' but 'here's precisely what to look at.'" **[~50s]**

**[Return to slides — slide 6]**

---

## SLIDE 6 — Lessons & Close (~30 seconds)

> "Key lesson: you can build a working, explainable fraud detection system from public federal data in a weekend. The bottleneck isn't the model — it's label sparsity. For the April 30 report I'll expand to national multi-year data, add temporal validation, an ablation study, and graph-based features. Thanks — I'm happy to take questions."

---

## LIKELY Q&A

**"Why only 20 positives — isn't that too few?"**
> "Yes, and I think it's important to be upfront about that. The sparsity comes from two things: we're using three states and one year, and only about 10% of LEIE records have a valid NPI. For the final report I'll expand to national multi-year data for around 400–500 positives. Even then, fraud detection is inherently imbalanced — it's the nature of the problem."

**"The final scores are in-sample — how do you know the model is learning patterns, not memorizing?"**
> "Fair point. The held-out PR-AUC of 0.013 — while noisy — is 40 times better than random, which suggests the model is picking up something real. The April 30 report adds time-based validation: train on 2020–2022, test on 2023, which is the right way to evaluate this."

**"Why not a simpler model like logistic regression?"**
> "XGBoost handles the extreme class imbalance well through scale_pos_weight, requires no feature scaling, and gives built-in feature importance — it's the right tool for tabular imbalanced data. I'll compare it against a logistic regression baseline in the ablation study."

---

## BEFORE YOU PRESENT — CHECKLIST

- [ ] Streamlit app running at http://localhost:8501 (run `streamlit run app.py`)
- [ ] Browser tab open to http://localhost:8501 — click through all 3 views once to warm cache
- [ ] Presentation open at presentation.html
- [ ] Press S to open speaker notes in second window
- [ ] Practice once with a timer — target 5:30 finish
- [ ] Know the demo NPI by heart: **1992883201**
