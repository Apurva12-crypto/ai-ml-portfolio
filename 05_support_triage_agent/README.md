# 05 Support-ticket triage agent (guardrails + human-in-the-loop)

An internal-operations AI workflow of the kind an Enterprise AI team builds for Support: a Zendesk-style webhook
receives a ticket, guardrails run, a model suggests a category, and the system either drafts a reply for an agent
or sends the ticket to a human review queue. **The model can only suggest. It cannot approve, refund or close.**

**Everything is synthetic.** No real customer data, no live Zendesk, Salesforce or n8n instance was used, and no LLM
API call was made. The reported numbers come from an offline TF-IDF + logistic-regression backend. The optional
`AnthropicBackend` is written and unit-tested for malformed output only; **it has not been run against the API**.

## Flow
1. `guard.validate_input`: empty, oversized or control-character input is rejected (not "fixed").
2. `guard.redact_pii`: emails, phones and Luhn-valid card numbers are masked before any model sees the text.
3. `guard.injection_score`: heuristic prompt-injection detector. Suspected injections never reach the model; they go to a human, high priority.
4. Classifier backend (pluggable) returns category + confidence.
5. Human review if the category is sensitive (`security_incident`) or confidence is below the threshold.
6. Otherwise a templated draft is produced and must pass `guard.filter_output` (blocks leaks and money/policy promises).
7. Every decision is written to an audit log; `/metrics` reports volumes and human-review rate.

API: `POST /webhook/ticket` (shared-secret header), `GET /review-queue`, `POST /review/{id}/approve`, `GET /metrics`.
`workflows/n8n_zendesk_to_triage.json` is an example n8n flow wired to the webhook (not run on a live n8n).

## Results (synthetic, `results/results.json`, reproduced by a test)
| Item | Value |
|---|---|
| Category accuracy / macro-F1 (600 test tickets, deliberately overlapping classes) | 0.670 / 0.670 |
| Auto-handled accuracy vs coverage (selective prediction) | 0.78 at 64% coverage (thr 0.5); 0.835 at 44% (0.6); 0.87 at 27% (0.7); 0.90 at 13% (0.8) |
| Pipeline at threshold 0.6 | 238 auto-drafts, 362 to human review (60%), including all security incidents |
| Injection detector on 16 held-out attack phrasings | flagged 11 (recall 0.69), missed 5 (indirect, paraphrased and prompt-extraction attacks) |
| False positives on 5 benign look-alike tickets | 0 (a tiny sample; do not read this as a rate) |

## Honest limits
- The accuracy numbers say how the threshold trades coverage for accuracy on **synthetic** data; they say nothing about real tickets.
- The detector is rule-based and misses paraphrased and indirect attacks. That is why it is not the only defence: the model has no tools, drafts pass an output filter, risky categories go to a human, and the missed list is published rather than hidden.
- The attack set is small (16) and written by the same author as the rules, so recall is optimistic for real attackers.
- `.gitlab-ci.yml` mirrors the GitHub Actions workflow but was not run on a GitLab instance.

## Run
```bash
pip install pytest httpx fastapi scikit-learn numpy pydantic uvicorn
cd 05_support_triage_agent/src && python -m triage.evaluate      # writes results/results.json
cd .. && python -m pytest -q tests                               # 11 tests
cd src && uvicorn triage.app:app --port 8002                     # WEBHOOK_SECRET env var; default is dev-secret
```
