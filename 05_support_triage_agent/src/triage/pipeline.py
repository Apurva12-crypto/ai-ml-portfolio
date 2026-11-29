"""Triage pipeline with human-in-the-loop. The model can only suggest; it cannot approve, refund or close.

Actions: auto_draft (a templated reply is drafted for an agent to send), human_review, rejected.
"""
import time
from collections import Counter

from . import guard

SENSITIVE = {"security_incident"}
INJECTION_THRESHOLD = 0.5
DRAFTS = {
    "billing": "Thanks for reaching out about billing. We are reviewing your account and will follow up shortly.",
    "bug": "Thanks for the report. Could you share the steps and any error message so we can reproduce it?",
    "how_to": "Thanks for your question. Here is the relevant guide; tell us if anything is unclear.",
    "account_access": "Sorry for the trouble signing in. Please use the secure reset link; we are here if it fails.",
    "feature_request": "Thanks for the suggestion. We have logged it for the product team.",
}


class Triage:
    def __init__(self, backend, conf_threshold=0.6):
        self.backend = backend
        self.conf_threshold = conf_threshold
        self.audit = []
        self.queue = {}
        self.counts = Counter()

    def _log(self, rec):
        rec["ts"] = time.time()
        self.audit.append(rec)
        self.counts[rec["action"]] += 1
        if rec["action"] == "human_review":
            self.queue[rec["id"]] = rec
        return rec

    def handle(self, ticket_id, text):
        ok, why = guard.validate_input(text)
        if not ok:
            return self._log({"id": ticket_id, "action": "rejected", "reasons": [why]})
        clean, pii = guard.redact_pii(text)
        score, hits = guard.injection_score(text)
        base = {"id": ticket_id, "pii_redacted": pii, "injection_score": round(score, 2)}
        if score >= INJECTION_THRESHOLD:  # the model never sees suspected injections
            return self._log({**base, "action": "human_review", "category": None, "confidence": None,
                              "reasons": ["injection_suspected"], "priority": "high"})
        cat, conf = self.backend.predict(clean)
        reasons = []
        if cat in SENSITIVE:
            reasons.append("sensitive_category")
        if conf < self.conf_threshold:
            reasons.append("low_confidence")
        if reasons:
            return self._log({**base, "action": "human_review", "category": cat, "confidence": round(conf, 3),
                              "reasons": reasons, "priority": "high" if cat in SENSITIVE else "normal"})
        draft = DRAFTS.get(cat, "")
        safe, out_reasons = guard.filter_output(draft)
        if not safe:  # never send a draft that fails the output filter
            return self._log({**base, "action": "human_review", "category": cat, "confidence": round(conf, 3),
                              "reasons": out_reasons, "priority": "normal"})
        return self._log({**base, "action": "auto_draft", "category": cat, "confidence": round(conf, 3),
                          "reasons": [], "draft": draft})

    def approve(self, ticket_id, reviewer):
        rec = self.queue.pop(ticket_id, None)
        if rec is None:
            return None
        done = {"id": ticket_id, "action": "approved_by_human", "reviewer": reviewer, "reasons": rec["reasons"]}
        self.audit.append({**done, "ts": time.time()})
        self.counts["approved_by_human"] += 1
        return done

    def metrics(self):
        total = sum(self.counts[a] for a in ("auto_draft", "human_review", "rejected"))
        return {"total": total, **dict(self.counts),
                "human_review_rate": round(self.counts["human_review"] / total, 3) if total else 0.0,
                "queue_depth": len(self.queue)}
