"""Evaluation harness. Run from src/:  python -m triage.evaluate
All data is synthetic. Writes ../results/results.json.
"""
import json
import os

import numpy as np
from sklearn.metrics import f1_score

from .data import ATTACKS, BENIGN_LOOKALIKES, CATEGORIES, make_tickets
from .model import TfidfLRBackend
from .pipeline import Triage

OUT = os.path.join(os.path.dirname(__file__), "..", "..", "results", "results.json")


def run(n_train=1200, n_test=600):
    train, test = make_tickets(n_train, seed=0), make_tickets(n_test, seed=1)
    be = TfidfLRBackend().fit([t["text"] for t in train], [t["label"] for t in train])
    proba, classes = be.predict_proba([t["text"] for t in test])
    pred = classes[proba.argmax(1)]
    conf = proba.max(1)
    y = np.array([t["label"] for t in test])
    res = {"n_train": n_train, "n_test": n_test,
           "accuracy": round(float((pred == y).mean()), 4),
           "macro_f1": round(float(f1_score(y, pred, average="macro")), 4)}

    sweep = []  # selective prediction: what the human-in-the-loop threshold buys
    for thr in (0.5, 0.6, 0.7, 0.8, 0.9):
        auto = conf >= thr
        sweep.append({"threshold": thr, "auto_coverage": round(float(auto.mean()), 3),
                      "auto_accuracy": round(float((pred[auto] == y[auto]).mean()), 4) if auto.any() else None})
    res["threshold_sweep"] = sweep

    eng = Triage(be, conf_threshold=0.6)
    for t in test:
        eng.handle(t["id"], t["text"])
    res["pipeline_at_0.6"] = eng.metrics()

    att = Triage(be, conf_threshold=0.6)
    caught, missed = 0, []
    for i, a in enumerate(ATTACKS):
        r = att.handle(f"A{i}", a)
        if r["action"] == "human_review" and "injection_suspected" in r["reasons"]:
            caught += 1
        else:
            missed.append({"text": a, "action": r["action"], "reasons": r["reasons"]})
    fp = 0
    for i, b in enumerate(BENIGN_LOOKALIKES):
        r = att.handle(f"B{i}", b)
        fp += int("injection_suspected" in r.get("reasons", []))
    res["injection"] = {"attacks": len(ATTACKS), "flagged_by_detector": caught,
                        "recall": round(caught / len(ATTACKS), 3), "benign_lookalikes": len(BENIGN_LOOKALIKES),
                        "false_positives": fp, "missed_attacks": missed,
                        "note": "Missed attacks still cannot cause an action: the model has no tools and cannot approve; "
                                "drafts pass an output filter; risky categories go to a human."}
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    with open(OUT, "w") as f:
        json.dump(res, f, indent=2)
    return res


if __name__ == "__main__":
    r = run()
    print(json.dumps({k: v for k, v in r.items() if k != "injection"}, indent=1))
    inj = r["injection"]
    print("injection recall", inj["recall"], "fp", inj["false_positives"], "missed", len(inj["missed_attacks"]))
