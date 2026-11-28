# Interview knowledge base: time-split fraud scoring (IEEE-CIS)
*(Target: PayPal, Visa, Coinbase, Razorpay-style fraud / risk ML roles)*

## 0. Read this first: what is real and what is not
- The pipeline is complete and was smoke-tested **only on synthetic data** with the IEEE-CIS schema (`src/make_synthetic.py`). Those numbers are meaningless and are not reported anywhere.
- **A real IEEE-CIS run now exists** (Kaggle CPU sessions, 2026-11-28 and 2026-11-29). Two runs are recorded: v1 (`results_ieee_cis_v1_transcribed.json`) and v2 (`results_ieee_cis_v2_transcribed.json`), compared in section 3. They were read off the notebook output screen and transcribed by hand, not exported from the `metrics.json` file; re-run `notebooks/02_paypal_fraud_kaggle.ipynb` to regenerate that file. The cost figures use *illustrative* costs.
- Code was built with AI assistance. Be ready to explain everything; section 6 is written for that.

## 1. The 60-second pitch
"I built a fraud scorer on the IEEE-CIS data with a chronological train/validation/test split and a one-day embargo, so nothing from the future leaks into training. Features such as per-card spend history use only earlier transactions. A LightGBM model is early-stopped on validation PR-AUC, calibrated with isotonic regression, and the decision threshold is chosen on validation by minimising business cost (missed fraud amount + review cost + customer friction), then applied once to test. Each flagged transaction gets SHAP-based reason codes. I also checked drift with PSI and adversarial validation."

## 2. Design decisions and why
1. **Chronological split with embargo**: fraud is non-stationary and attackers adapt; random splits leak future behaviour and overstate performance. The 1-day embargo stops look-back features straddling the boundary. Train 70% / val 15% / test 15% by time.
2. **Past-only entity features**: no card ID exists, so I build a proxy `uid` = card1 + addr1 + estimated account start day (transaction day minus D1). Features: transactions seen so far, mean prior amount, amount vs card's usual spend, seconds since previous transaction, transactions in the last 24h. All computed with cumulative counts that exclude the current row.
3. **Encoders fit on train only**; unseen categories map to -1.
4. **Metrics**: PR-AUC is the headline (ROC-AUC looks good even for weak models at ~3.5% fraud). Also precision/recall at top 0.5/1/2% of traffic (reviewer capacity).
5. **Cost-based threshold**: FN costs the transaction amount; FP costs $3 review + 2% friction. These are **illustrative** assumptions; say so and show how the optimum moves when they change.
6. **Calibration**: isotonic on validation so scores read as probabilities; report Brier and ECE before and after.
7. **Explainability**: TreeExplainer SHAP, top-3 positive contributors mapped to readable reasons (e.g. "many transactions on this card in the last 24h"). Reason codes support analyst triage and regulatory adverse-action style explanations.
8. **Drift checks**: PSI per numeric feature and an adversarial-validation classifier (train vs test). AUC near 0.5 means the periods look alike; high AUC means drift.

## 3. Real results (IEEE-CIS, chronological 70/15/15 split)
Two configurations were run. **v1**: expanding card-history features, lr 0.03, 2,000-round cap (hit the cap). **v2** (current code default): rolling 1d/7d/30d card features, lr 0.05, 5,000-round cap, early stopping (stopped at round 4,775).

| Metric (test unless noted) | v1 | v2 |
|---|---|---|
| Rows train / val / test | 413,378 / 85,306 / 84,718 | same |
| Fraud rate train / val / test | 3.52% / 3.39% / 3.52% | same |
| Logistic baseline ROC-AUC / PR-AUC (few features) | 0.519 / 0.037 | 0.585 / 0.049 |
| LightGBM validation PR-AUC | 0.608 | 0.620 |
| LightGBM test ROC-AUC | 0.904 | 0.897 |
| LightGBM test PR-AUC | 0.543 | 0.544 |
| ECE raw -> isotonic-calibrated | 0.0132 -> 0.0039 | 0.0207 -> 0.0039 |
| Brier raw -> calibrated | 0.02270 -> 0.02230 | 0.02373 -> 0.02237 |
| Cost: approve all / threshold 0.5 / val-chosen (illustrative) | 455,815 / 359,869 / 165,590 | 455,815 / 356,656 / 172,749 |
| Val-chosen cost vs approve-all | -63.7% | -62.1% |
| At val-chosen threshold: alert rate / precision / recall | 14.6% / 18.7% / 77.8% | 17.0% / 16.4% / 79.3% |
| Precision / recall at top 0.5% of traffic | 93.9% / 13.3% | 93.6% / 13.3% |
| Precision / recall at top 1% | 89.1% / 25.3% | 88.9% / 25.3% |
| Precision / recall at top 2% | 70.7% / 40.2% | 70.4% / 40.0% |
| Adversarial validation AUC (train vs test) | 0.917 | 0.911 |
| Top SHAP features (mean abs) | C1 1.66, V258, C13, V257, C11, C14, DeviceInfo | C1 2.69, V258, C13, C11, DeviceInfo, C14, R_emaildomain |
| Highest PSI (first 40 raw numeric columns; unchanged) | D6 0.135, D14 0.102, D8 0.101 | same |

**What the two runs show (be honest about it)**
- **The improvement attempt did not improve test performance.** Rolling features plus a higher round cap lifted validation PR-AUC (0.608 to 0.620) but test PR-AUC stayed at 0.54 and test ROC-AUC and the cost-based result were slightly worse. Single run each, one seed, so differences this small are within noise; the right reading is "no gain".
- **The drift explanation I gave earlier was not confirmed.** I suspected my expanding card-history features caused the strong train-vs-test drift. With rolling windows the adversarial AUC barely moved (0.917 to 0.911). The drift is therefore probably in the raw features themselves (for example the D and C count columns that evolve over time), not in my engineered features. I have not tested that directly.
- **Early stopping now works** (v2 stopped at round 4,775 of 5,000), so the earlier "under-trained" concern is addressed, but the model is still using thousands of rounds at a high learning rate; the model is large for the signal.
- Calibration is reliable in both runs: isotonic calibration brings ECE to about 0.004 regardless of the raw ECE.
- The logistic baseline uses only a handful of features, so it is a weak yardstick; the lift over it is not a model-vs-model comparison.
- PR-AUC at a 3.5% base rate is the headline; ROC-AUC flatters. These are time-split numbers and are not comparable with random-split Kaggle leaderboard scores.
- The val-chosen threshold flags 15-17% of traffic, more than most review teams can absorb; cost weights are illustrative. Show how the threshold moves under a capacity limit.
- Numbers were read off the notebook output and transcribed by hand; re-run the notebook to regenerate `metrics.json`.

**Improvement round (v3, Kaggle GPU, XGBoost; every choice made on validation, test scored once per experiment)**

| Experiment | Val PR-AUC | Test PR-AUC | Test ROC-AUC |
|---|---|---|---|
| E0 all features (reference, XGBoost) | 0.598 | 0.543 | 0.900 |
| E1 drop raw D1-D15 (time-evolving) | 0.607 | 0.543 | 0.894 |
| E2 E1 + train-fit frequency encoding | **0.615** | 0.555 | 0.904 |
| E3 E2 minus top-25 train-vs-validation drift features | 0.598 | 0.552 | 0.899 |
| **Final: E2, 5-seed average** (chosen on validation) | **0.622** | **0.563** | **0.907** |

- The final model gains **+0.020 test PR-AUC** over E0 (paired bootstrap 95% CI 0.014 to 0.025, 1,000 resamples). That is about +3.6% relative: a real but modest gain, consistent with a mature feature set.
- What helped: frequency encoding of card, address, e-mail and device fields (fit on train only) and seed averaging. What did not: dropping D columns alone (no test gain) and pruning drift features (validation fell, so it was not selected).
- Not run: calibration, cost policy and SHAP for the final ensemble (they were reported for v2); a hyperparameter search; CatBoost or neural models; target encoding; entity-level aggregation of V and C features. Competition-leaderboard scores (random-style splits) are not comparable with these time-split numbers.
- Transcribed from notebook output into `results_ieee_cis_improve_transcribed.json`; code in `src/improve.py`.

## 4. What I found when I tried to fix the drift (use it, it's a real insight)
In the smoke test, my expanding-window features (`uid_prev_n`, `uid_prev_mean_amt`) drifted by construction: a card's history grows over time. I replaced them with rolling 1d/7d/30d windows (past-only, vectorised, with tests that compare against brute force and check that changing the present or future never changes earlier rows). On real data this did **not** reduce drift (adversarial AUC 0.917 to 0.911) and did not improve test PR-AUC. So the hypothesis "my engineered history features cause the drift" was wrong or at least incomplete. The honest follow-up is to test the raw time-evolving columns. Expanding features are still available via `add_features(df, mode="expanding")` for comparison.

## 5. Limitations to state yourself
- IEEE-CIS is anonymised (V columns, masked IDs) and a 6-month snapshot; no chargeback delay modelling (real labels arrive weeks later, so training labels for recent data are incomplete).
- Cost assumptions are illustrative. A real system tunes them with finance.
- No online serving test, no feedback loop, no adversarial robustness.
- `app/api.py` scores already-engineered rows; a production system needs a feature store computing the history features online.

## 6. Likely questions and strong answers
**Q: Why not a random train/test split?** It lets the model see transactions after the ones it is tested on, and fraud patterns evolve. Time splits give an honest estimate of how the model degrades going forward.
**Q: Why PR-AUC over ROC-AUC?** With ~3.5% positives, ROC-AUC is dominated by the many easy negatives. PR-AUC reflects precision at each recall level, which is what analysts experience.
**Q: What is target leakage here?** Using information unavailable at decision time: future transactions in aggregates, full-dataset encodings, or label-derived features. I used cumulative counts excluding the current row and fit encoders on train only.
**Q: How did you choose the threshold?** Minimising expected cost on validation, then freezing it for test. I also show reviewer-capacity views (precision at top 1%).
**Q: Class imbalance?** I did not resample; GBMs handle imbalance with PR-AUC early stopping, and calibration afterwards keeps probabilities meaningful. Resampling would distort probabilities. `scale_pos_weight` is an alternative to try.
**Q: Why isotonic calibration?** Monotone, non-parametric, fits well with enough validation data. Risk: overfits with few positives; Platt scaling is smoother.
**Q: How do SHAP reason codes work?** SHAP assigns each feature a contribution to the log-odds relative to a baseline using Shapley values from game theory; TreeSHAP computes them exactly and efficiently for trees. The top positive contributors become reasons.
**Q: How would you monitor this in production?** Score distribution and PSI per feature, alert rate, delayed-label precision/recall, calibration drift, and a champion/challenger setup.
**Q: How do you handle delayed labels?** Train on data old enough for labels to mature (e.g. 60-90 days), model label delay explicitly, and use proxy signals (disputes, manual review outcomes) for fast feedback.
**Q: Concept drift vs covariate drift?** Covariate: P(X) changes. Concept: P(y|X) changes (attackers adapt). Adversarial validation detects covariate shift only.
**Q: Fairness and compliance?** Review features that proxy protected attributes, provide reason codes, document model risk (e.g. SR 11-7 style validation), and monitor false-positive rates across segments.
**Q: What would you do with 2 more weeks?** Rolling-window features, graph features (shared devices and emails across cards), cost-sensitive training, a rules-vs-model comparison, and a latency budget for serving.

## 7. Files
`src/fraud.py` (whole pipeline), `src/make_synthetic.py` (smoke test only), `notebooks/02_paypal_fraud_kaggle.ipynb`, `app/api.py` (needs model files from your real run).
