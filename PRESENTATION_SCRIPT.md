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
| 4 | Results | 1:00 | 3:40 |
| 5 | **Live Demo** | 1:30 | 5:10 |
| — | Q&A buffer | 0:50 | 6:00 |

**Practice with a timer. Stop at 5:30 if you're on slide 6. Never skip the demo.**

---

## SLIDE 1 — Title (~20 seconds)

> "Hi, I'm Margulan. My project is an end-to-end Medicare fraud detection system using publicly available federal billing data. I'll cover the problem, the pipeline I built, the results, and do a live demo. Let's go."

---

## SLIDE 2 — Problem & Data (~1 minute)

> "Medicare fraud costs 60 to 90 billion dollars a year — roughly 10 cents of every Medicare dollar. Current detection is almost entirely reactive: you need a tip or a whistleblower. My question is: can we flag risky providers from billing patterns they've already left behind?

> I used two public datasets. First, CMS publishes Medicare Part D prescriber billing at the drug level — I downloaded four years of data, 2020 through 2023, for Alabama, Georgia, and Tennessee: 7.3 million rows aggregated to 257,011 unique provider-year records. Second, the OIG LEIE is the federal list of providers excluded for fraud — that's my ground truth. After joining on NPI, I have 178 confirmed fraud providers out of 257,011. That's 0.07% — extreme class imbalance, which is expected in fraud detection. I use a temporal split: train on 2020–2022, test on 2023."

---

## SLIDE 3 — Pipeline & Methods (~1 minute 20 seconds)

> "The pipeline is fully automated — four commands from a clean checkout. Let me walk through the key design choices.

> I engineer six billing-behavior features. Drug entropy is the most interesting: it's the Shannon entropy of each provider's prescription mix. A pill mill prescribing almost exclusively opioids has very low entropy. The cost z-score is computed within specialty — an oncologist spending ten thousand dollars per patient is normal; a family doctor doing the same is a red flag. I also compute a drug rarity score — a graph-inspired feature from the bipartite provider-drug network: how often does this provider prescribe drugs that almost nobody else prescribes? I validated every feature with an ablation study — dropping brand-to-generic ratio, drug rarity, or high-cost drug ratio each reduced PR-AUC by over 0.035.

> For modeling I used XGBoost with scale_pos_weight set to 1,443 — the ratio of negatives to positives. I also ran Logistic Regression as a second model family. XGBoost wins decisively."

---

## SLIDE 4 — Results (~50 seconds)

> "The results use a strict temporal split — trained on 2020–2022, tested on 2023 data the model never saw. XGBoost PR-AUC is 0.036, which is 120 times better than random. Here's what that means practically: if you investigate the top 1,000 providers the model flags, you'd find about 84 real fraudsters. Picking 1,000 randomly would find roughly 1. Same investigators, same budget — 84 times more fraud uncovered.

> ROC-AUC of 0.871 confirms the model strongly ranks fraudsters above clean providers. Logistic Regression is much weaker at PR-AUC 0.002 — tree models handle the nonlinear feature interactions better."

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

> "Key lesson: multi-year data and a temporal split were the two biggest improvements — going from 20 to 178 positives made the model dramatically more reliable. The main bottleneck is still label sparsity — 90% of LEIE records can't be joined because they lack NPIs. The next frontier is a full graph neural network on the provider-drug network and national expansion. Thanks — happy to take questions."

---

## LIKELY Q&A

**"Why only 178 positives — isn't that too few?"**
> "It's sparse, yes. The core issue is that 90% of LEIE exclusion records have no NPI, so they can't be joined to CMS billing data. I expanded from 1 year to 4 years and 3 states to get from 20 to 178 — the next step is national expansion. Even then, fraud is inherently rare — that's the nature of the problem."

**"How do you know the model is learning patterns, not memorizing?"**
> "The temporal split is the key safeguard — the model was trained on 2020–2022 and tested on 2023 data it never saw. PR-AUC of 0.036 is 120 times better than the random baseline, which suggests the billing behavior patterns are stable year-over-year."

**"Why does XGBoost beat logistic regression so decisively?"**
> "The features have nonlinear interactions — for example, brand-to-generic ratio matters differently depending on specialty and claim volume. XGBoost captures those interactions naturally; logistic regression can't without manual feature crosses. The scale_pos_weight parameter also makes XGBoost more robust to extreme imbalance."

---

## BEFORE YOU PRESENT — CHECKLIST

- [ ] Streamlit app running at http://localhost:8501 (run `streamlit run app.py`)
- [ ] Browser tab open to http://localhost:8501 — click through all 3 views once to warm cache
- [ ] Presentation open at presentation.html
- [ ] Press S to open speaker notes in second window
- [ ] Practice once with a timer — target 5:30 finish
- [ ] Know the demo NPI by heart: **1992883201**
