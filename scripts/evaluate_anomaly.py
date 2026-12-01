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


def run(path, output):
    X, y, ts = prepare(pd.read_parquet(path))
    cutoff = ts.iloc[int(len(ts)*0.8)]
    train = (ts < cutoff).to_numpy()
    test = ~train
    if len(np.unique(y[train])) != 2 or len(np.unique(y[test])) != 2:
        raise ValueError("Both temporal splits need both classes; generate more transactions.")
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
              "test_rows": int(test.sum()), "test_prevalence": float(y[test].mean()), "models": {}}
    predictions = pd.DataFrame({"label": y[test]})
    for name, model in models.items():
        model.fit(X.loc[train], y[train])
        p = model.predict_proba(X.loc[test])[:,1]
        predictions[name] = p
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
