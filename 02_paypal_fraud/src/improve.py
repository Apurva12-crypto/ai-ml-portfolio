"""Experiment harness for the fraud model. Every choice (features dropped, config, ensemble) is made on VALIDATION only;
the test set is scored once per experiment and reported, never used for selection. Original implementation.
Techniques adapted from public IEEE-CIS write-ups: stationarise/drop time-evolving D columns, train-fit frequency encoding,
adversarial-validation feature pruning (train vs VALIDATION), seed ensembling."""
import json, os, time, numpy as np, pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score
import fraud

FREQ_COLS = ["card1", "card2", "card3", "card5", "addr1", "addr2", "P_emaildomain", "R_emaildomain", "DeviceInfo", "id_31", "id_30", "id_33"]
D_COLS = [f"D{i}" for i in range(1, 16)]

def freq_encode(tr, others, cols=FREQ_COLS):
    """Relative frequency of each value, FIT ON TRAIN ONLY (unseen -> 0). No look-ahead."""
    out = [tr.copy()] + [o.copy() for o in others]
    for c in cols:
        if c not in tr.columns: continue
        vc = tr[c].value_counts(normalize=True)
        for d in out: d[f"{c}_freq"] = d[c].map(vc).fillna(0.0)
    return out

def make_model(engine, params, seed):
    if engine == "xgb":
        import xgboost as xgb
        return xgb.XGBClassifier(n_estimators=params["rounds"], learning_rate=params["lr"], max_depth=params.get("depth", 8), subsample=0.8,
            colsample_bytree=params.get("colsample", 0.5), min_child_weight=5, reg_lambda=5.0, tree_method="hist", device=params.get("device", "cpu"),
            eval_metric="aucpr", early_stopping_rounds=params["es"], random_state=seed, n_jobs=-1, verbosity=0)
    raise ValueError(engine)

def fit_predict(Xtr, ytr, Xva, yva, Xte, params, seed=0, engine="xgb"):
    m = make_model(engine, params, seed); m.fit(Xtr, ytr, eval_set=[(Xva, yva)], verbose=False)
    return m, m.predict_proba(Xva)[:, 1], m.predict_proba(Xte)[:, 1], int(m.best_iteration)

def adversarial_drop(Xtr, Xva, k, params, engine="xgb"):
    """Rank features by how well they separate TRAIN from VALIDATION (never test); return the top-k to drop."""
    n = min(len(Xtr), len(Xva), 60000); a = Xtr.sample(n, random_state=0); b = Xva.sample(n, random_state=0)
    X = pd.concat([a, b]); y = np.r_[np.zeros(n), np.ones(n)]
    import xgboost as xgb
    m = xgb.XGBClassifier(n_estimators=150, learning_rate=0.1, max_depth=6, colsample_bytree=0.5, tree_method="hist", device=params.get("device", "cpu"), verbosity=0, n_jobs=-1).fit(X, y)
    imp = pd.Series(m.get_booster().get_score(importance_type="gain")).sort_values(ascending=False)
    return list(imp.index[:k])

def paired_bootstrap_delta(y, p_new, p_old, B=1000, seed=0):
    r = np.random.RandomState(seed); n = len(y); d = []
    for _ in range(B):
        i = r.randint(0, n, n)
        if y[i].sum() == 0: continue
        d.append(average_precision_score(y[i], p_new[i]) - average_precision_score(y[i], p_old[i]))
    d = np.array(d); return {"mean": float(d.mean()), "ci95": [float(np.quantile(d, .025)), float(np.quantile(d, .975))], "p_gain_le_0": float((d <= 0).mean())}

def run(path, out="results_improve", device="cpu", rounds=3000, lr=0.06, es=150, seeds=5, drop_k=25, nrows=None):
    os.makedirs(out, exist_ok=True); t0 = time.time()
    df = fraud.add_features(fraud.load(path), mode="rolling")
    if nrows: df = df.iloc[:nrows]
    tr, va, te = fraud.time_split(df); P = {"rounds": rounds, "lr": lr, "es": es, "device": device}
    ytr, yva, yte = tr.isFraud.values, va.isFraud.values, te.isFraud.values
    res = {"protocol": "all selection on validation; test scored once per experiment", "experiments": {}}
    def exp(name, drop=(), freq=False):
        a, b, c = (freq_encode(tr, [va, te]) if freq else (tr, va, te))
        cols, (Xtr, Xva, Xte), cats = fraud.prep_matrix(a, [b, c]); keep = [x for x in cols if x not in set(drop)]
        Xtr, Xva, Xte = Xtr[keep], Xva[keep], Xte[keep]
        m, pv, pt, bi = fit_predict(Xtr, ytr, Xva, yva, Xte, P)
        r = {"n_features": len(keep), "best_iteration": bi, "val_pr_auc": float(average_precision_score(yva, pv)), "test_pr_auc": float(average_precision_score(yte, pt)),
             "test_roc_auc": float(roc_auc_score(yte, pt)), "minutes": round((time.time() - t0) / 60, 1)}
        res["experiments"][name] = r; json.dump(res, open(f"{out}/improve.json", "w"), indent=1); print(name, r, flush=True)
        return r, (Xtr, Xva, Xte, keep), pv, pt
    r0, _, pv0, pt0 = exp("E0_baseline_all_features")
    r1, _, pv1, pt1 = exp("E1_drop_raw_D_columns", drop=D_COLS)
    r2, (Xtr2, Xva2, Xte2, keep2), pv2, pt2 = exp("E2_E1_plus_frequency_encoding", drop=D_COLS, freq=True)
    drift = adversarial_drop(Xtr2, Xva2, drop_k, P); res["adversarial_dropped"] = drift
    r3, (Xtr3, Xva3, Xte3, keep3), pv3, pt3 = exp("E3_E2_minus_top_drift_features", drop=D_COLS + drift, freq=True)
    best = max(["E0_baseline_all_features", "E1_drop_raw_D_columns", "E2_E1_plus_frequency_encoding", "E3_E2_minus_top_drift_features"], key=lambda k: res["experiments"][k]["val_pr_auc"])
    res["selected_on_validation"] = best
    cfg = {"E0_baseline_all_features": ((), False), "E1_drop_raw_D_columns": (D_COLS, False), "E2_E1_plus_frequency_encoding": (D_COLS, True), "E3_E2_minus_top_drift_features": (D_COLS + drift, True)}[best]
    # seed ensemble of the validation-selected configuration
    a, b, c = freq_encode(tr, [va, te]) if cfg[1] else (tr, va, te)
    cols, (Xtr, Xva, Xte), cats = fraud.prep_matrix(a, [b, c]); keep = [x for x in cols if x not in set(cfg[0])]
    PV, PT = [], []
    for s in range(seeds):
        _, pv, pt, _ = fit_predict(Xtr[keep], ytr, Xva[keep], yva, Xte[keep], P, seed=s); PV.append(pv); PT.append(pt)
    pv, pt = np.mean(PV, 0), np.mean(PT, 0)
    res["final_ensemble"] = {"config": best, "seeds": seeds, "val_pr_auc": float(average_precision_score(yva, pv)), "test_pr_auc": float(average_precision_score(yte, pt)), "test_roc_auc": float(roc_auc_score(yte, pt))}
    res["final_vs_baseline_test_pr_auc_delta_bootstrap"] = paired_bootstrap_delta(yte, pt, pt0)
    np.save(f"{out}/final_val_scores.npy", pv); np.save(f"{out}/final_test_scores.npy", pt)
    json.dump(res, open(f"{out}/improve.json", "w"), indent=1); print(json.dumps(res["final_ensemble"]), res["final_vs_baseline_test_pr_auc_delta_bootstrap"])
    return res

if __name__ == "__main__":
    import sys; run(sys.argv[1], device=sys.argv[2] if len(sys.argv) > 2 else "cpu")
