"""Chronological synthetic anomaly experiment; separate from registry models."""
from pathlib import Path
import argparse
import json
import platform
from time import perf_counter_ns

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.calibration import calibration_curve
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (average_precision_score, roc_auc_score,
                             brier_score_loss, precision_recall_curve)
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


def prepare(df):
    df = df.copy()
    df["occurred_at"] = pd.to_datetime(df["occurred_at"])
    df = df.sort_values("occurred_at", kind="stable")
    ts = df["occurred_at"]
    X = pd.DataFrame({"log_amount": np.log1p(df["amount"].astype(float)),
                      "quantity": df["quantity"].astype(float),
                      "hour_sin": np.sin(2*np.pi*ts.dt.hour/24),
                      "hour_cos": np.cos(2*np.pi*ts.dt.hour/24),
                      "weekend": (ts.dt.dayofweek >= 5).astype(float)})
    for channel in ("web", "mobile", "in_person", "api"):
        X[channel] = (df["channel"] == channel).astype(float)
    return X.reset_index(drop=True), df["is_anomaly"].astype(int).to_numpy(), ts.reset_index(drop=True)


def cost_policy(yv, pv, yt, pt, false_alert_cost=5., missed_cost=200.):
    """Choose threshold on validation only; costs are hypothetical USD."""
    def counts(y, p, t):
        flagged = p >= t
        return int(np.sum((y == 0) & flagged)), int(np.sum((y == 1) & ~flagged))
    candidates = np.r_[np.unique(pv), np.nextafter(1., 2.)]
    def loss(t):
        fp, fn = counts(yv, pv, t)
        return false_alert_cost*fp + missed_cost*fn
    threshold = float(min(candidates, key=loss))
    fp, fn = counts(yt, pt, threshold)
    return {"threshold": threshold, "test_false_alerts": fp, "test_missed": fn,
            "test_cost_usd": false_alert_cost*fp + missed_cost*fn,
            "no_alert_cost_usd": missed_cost*int(yt.sum()),
            "false_alert_cost_usd": false_alert_cost, "missed_cost_usd": missed_cost}


def bootstrap_ap(y, p, repeats=300):
    rng = np.random.default_rng(42)
    values = []
    for _ in range(repeats):
        i = rng.integers(0, len(y), len(y))
        if len(np.unique(y[i])) == 2:
            values.append(average_precision_score(y[i], p[i]))
    return np.percentile(values, [2.5, 97.5]).tolist() if values else None


def run(path, output):
    X, y, ts = prepare(pd.read_parquet(path))
    val_cutoff = ts.iloc[int(len(ts)*0.6)]
    cutoff = ts.iloc[int(len(ts)*0.8)]
    train = (ts < val_cutoff).to_numpy()
    val = ((ts >= val_cutoff) & (ts < cutoff)).to_numpy()
    test = (ts >= cutoff).to_numpy()
    if any(len(np.unique(y[m])) != 2 for m in (train, val, test)):
        raise ValueError("All temporal splits need both classes; generate more transactions.")
    models = {
        "Prevalence baseline": DummyClassifier(strategy="prior"),
        "Logistic regression": make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000, random_state=42)),
        "Gradient boosting": HistGradientBoostingClassifier(random_state=42, max_iter=100),
    }
    out = Path(output)
    out.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots()
    fig_cal, ax_cal = plt.subplots()
    ax.axhline(y[test].mean(), linestyle="--", color="gray", label="Test prevalence")
    ax_cal.plot([0,1], [0,1], "--", color="gray")
    report = {"dataset": str(path), "cutoff": str(cutoff), "train_rows": int(train.sum()),
              "validation_rows": int(val.sum()), "validation_cutoff": str(val_cutoff), "test_rows": int(test.sum()), "test_prevalence": float(y[test].mean()), "models": {}}
    predictions = pd.DataFrame({"label": y[test]})
    for name, model in models.items():
        model.fit(X.loc[train], y[train])
        p = model.predict_proba(X.loc[test])[:,1]
        predictions[name] = p
        pv = model.predict_proba(X.loc[val])[:,1]
        decision = cost_policy(y[val], pv, y[test], p)
        ci = bootstrap_ap(y[test], p)
        precision, recall, _ = precision_recall_curve(y[test], p)
        ap = average_precision_score(y[test], p)
        ax.step(recall, precision, where="post", label=f"{name} (AP={ap:.3f})")
        observed, predicted = calibration_curve(y[test], p, n_bins=10, strategy="quantile")
        ax_cal.plot(predicted, observed, marker="o", label=name)
        row = X.loc[test].iloc[:1]
        for _ in range(10):
            model.predict_proba(row)
        timings = []
        for _ in range(100):
            start = perf_counter_ns()
            model.predict_proba(row)
            timings.append((perf_counter_ns()-start)/1e6)
        report["models"][name] = {"average_precision": float(ap),
            "roc_auc": float(roc_auc_score(y[test], p)), "brier": float(brier_score_loss(y[test], p)),
            "ap_bootstrap_95": ci, "cost_policy": decision,
            "single_row_ms_p50": float(np.percentile(timings,50)),
            "single_row_ms_p95": float(np.percentile(timings,95)),
            "single_row_ms_p99": float(np.percentile(timings,99))}
    ax.set(xlabel="Recall", ylabel="Precision", title="Temporal holdout — synthetic anomalies")
    ax_cal.set(xlabel="Mean predicted probability", ylabel="Observed fraction", title="Holdout calibration")
    for f, a, name in [(fig,ax,"precision_recall"),(fig_cal,ax_cal,"calibration")]:
        a.legend()
        f.tight_layout()
        f.savefig(out / (name+".png"), dpi=150)
        plt.close(f)
    report["benchmark_environment"] = {"platform": platform.platform(), "python": platform.python_version(),
        "scope": "100 sequential warm single-row sklearn predictions; excludes HTTP and database"}
    predictions.to_csv(out/"predictions.csv", index=False)
    (out/"metrics.json").write_text(json.dumps(report, indent=2))
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", default="data/raw/transactions.parquet")
    parser.add_argument("--output", default="reports/anomaly")
    args = parser.parse_args()
    print(json.dumps(run(args.data, args.output), indent=2))
