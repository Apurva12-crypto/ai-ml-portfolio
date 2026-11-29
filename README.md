# AI/ML portfolio: five evidence projects

Built with AI assistance (Claude). Everything is original code. Public datasets are credited; reference repos listed in `Repo_Evidence_Map.xlsx` were used for ideas only, not copied. **You must be able to explain every file: read each project's `KNOWLEDGE_BASE.md`.** If an interviewer asks how it was built, say it was built with AI assistance and that you can walk through every design decision.

| # | Project | Target roles | Status of results |
|---|---|---|---|
| 1 | `01_auric_selfaudit_rag` Self-auditing multi-hop retrieval with calibrated abstention | Auric Labs, RAG / agent reliability research | Real numbers, **synthetic testbed**; HotpotQA notebook untested |
| 2 | `02_paypal_fraud` Time-split fraud scoring, cost-based thresholds, SHAP reasons | PayPal, Visa, risk ML | Real IEEE-CIS runs: v1/v2 test PR-AUC 0.54; v3 (freq-encoding, D-drop, 5-seed ensemble) 0.563, +0.020 (CI 0.014-0.025); transcribed, see KB |
| 3 | `03_honeywell_rul` RUL prediction on NASA C-MAPSS (GBM vs LSTM vs Transformer) | Honeywell, aerospace / time-series ML | Real data, real results from this workspace |
| 4 | `04_handshake_pii_synth` PII scrubbing + synthetic-data quality filters | Handshake AI MTS, data / eval roles | Real numbers, **synthetic data**; spaCy notebook untested |
| 5 | `05_support_triage_agent` Support-ticket triage agent: guardrails, prompt-injection tests, human-in-the-loop queue, webhook API | GitLab Enterprise AI, applied AI / internal automation roles | Offline TF-IDF backend, **synthetic data**; LLM backend written but **not run**; see its README |

## Honest status
- Not run here: anything needing Kaggle, HuggingFace or an LLM API. Notebooks marked `UNTESTED` are templates.
- `docker compose` and the Oracle deployment were not tested (no Docker daemon, no cloud login). See `deploy/ORACLE_DEPLOY.md`.
- Never quote a number you did not produce or cannot reproduce.

## Tests
```bash
pip install pytest
python -m pytest -q 0*/tests   # about 1 minute; synthetic/smoke tests plus checks that committed results are self-consistent
```
Results page: `docs/index.html` (GitHub Pages). Live PII demo: https://pii-redaction-api.vercel.app/ (do not paste real personal data).

## Run
```bash
pip install torch scikit-learn pandas numpy lightgbm shap faker fastapi uvicorn
python 04_handshake_pii_synth/src/pii.py      # from inside that folder
python 03_honeywell_rul/src/rul.py --ds FD001 # from inside that folder
python 01_auric_selfaudit_rag/src/audit.py    # from inside that folder
```
