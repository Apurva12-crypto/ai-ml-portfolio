# AI/ML portfolio: five projects

Built with AI assistance (Claude). Code is original; public datasets are credited. Design decisions, evaluation notes and references for each project are in its KNOWLEDGE_BASE.md.

| # | Project | Domain | What it shows | Status of results |
|---|---|---|---|---|
| 1 | 01_auric_selfaudit_rag | RAG reliability | Self-auditing multi-hop retrieval with calibrated abstention | Real numbers on a synthetic testbed; HotpotQA notebook untested |
| 2 | 02_paypal_fraud | Fraud risk | Time-split fraud scoring, cost-based thresholds, SHAP reasons | IEEE-CIS runs: v1/v2 test PR-AUC 0.54; v3 (freq-encoding, D-drop, 5-seed ensemble) 0.563, +0.020 (CI 0.014-0.025). Numbers transcribed from a Kaggle run and not reproducible from this repo; see KB |
| 3 | 03_honeywell_rul | Time-series RUL | RUL prediction on NASA C-MAPSS (GBM vs LSTM vs Transformer) | Real data, results produced in this workspace |
| 4 | 04_handshake_pii_synth | Data quality | PII scrubbing and synthetic-data quality filters | Real numbers on synthetic data; spaCy notebook untested |
| 5 | 05_support_triage_agent | Agent safety | Support-ticket triage agent: guardrails, prompt-injection tests, human-in-the-loop queue, webhook API | Offline TF-IDF backend, synthetic data; LLM backend written but not run; see its README |

## Honest status

- Not run here: anything needing Kaggle, HuggingFace or an LLM API. Notebooks marked UNTESTED are templates.
- docker compose and the Oracle deployment were not tested (no Docker daemon, no cloud login). See deploy/ORACLE_DEPLOY.md.
- Only report numbers that can be reproduced; those that cannot are labelled above.

## Tests

```
pip install pytest
python -m pytest -q 0*/tests   # about 1 minute; synthetic/smoke tests plus checks that committed results are self-consistent
```

Results page: https://apurva12-crypto.github.io/ai-ml-portfolio/ (docs/index.html). Live PII demo: https://pii-redaction-api.vercel.app/ (do not paste real personal data).

## Run

```
pip install torch scikit-learn pandas numpy lightgbm shap faker fastapi uvicorn
python 04_handshake_pii_synth/src/pii.py          # from inside that folder
python 03_honeywell_rul/src/rul.py --ds FD001     # from inside that folder
python 01_auric_selfaudit_rag/src/audit.py        # from inside that folder
```
