"""Offline CPU transformer experiment with a matched chronological baseline."""
import argparse
import json
from pathlib import Path
from time import perf_counter_ns

import numpy as np
import pandas as pd
import torch
from safetensors.torch import save_file
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import average_precision_score, roc_auc_score, brier_score_loss
from sklearn.preprocessing import StandardScaler

from app.ml.models.transaction_transformer import (
    FEATURES, TransactionTransformer, batch, prepare_sequences, temporal_split)


def metrics(y, p):
    return {"average_precision": float(average_precision_score(y, p)),
            "roc_auc": float(roc_auc_score(y, p)), "brier": float(brier_score_loss(y, p))}


def run(path, output, epochs=3, history=16, max_rows=50000):
    if not 1 <= epochs <= 20 or not 10 <= max_rows <= 100000:
        raise ValueError("Invalid experiment resource limits")
    torch.manual_seed(42)
    torch.set_num_threads(2)
    rng = np.random.default_rng(42)
    frame = pd.read_parquet(path, columns=["occurred_at", "customer_id", "amount",
                                          "quantity", "channel", "is_anomaly"])
    if len(frame) > max_rows:
        raise ValueError("Dataset exceeds limit; generate a smaller synthetic dataset")
    x, idx, y, ts = prepare_sequences(frame, history)
    train, val, test = temporal_split(ts, y)
    scaler = StandardScaler().fit(x[train])
    x = scaler.transform(x).astype(np.float32)
    model = TransactionTransformer(history)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.001)
    pos = y[train].sum()
    loss = torch.nn.BCEWithLogitsLoss(pos_weight=torch.tensor([(len(train)-pos)/pos], dtype=torch.float32))
    best, state = -1., None

    def predict(rows):
        model.eval()
        with torch.inference_mode():
            return np.concatenate([model(*batch(x, idx, rows[i:i+128])).sigmoid().numpy()
                                   for i in range(0, len(rows), 128)])

    for _ in range(epochs):
        model.train()
        order = rng.permutation(train)
        for i in range(0, len(order), 128):
            rows = order[i:i+128]
            optimizer.zero_grad()
            error = loss(model(*batch(x, idx, rows)), torch.tensor(y[rows], dtype=torch.float32))
            error.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.)
            optimizer.step()
        ap = average_precision_score(y[val], predict(val))
        if ap > best:
            best = ap
            state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    model.load_state_dict(state)
    p = predict(test)
    baseline = HistGradientBoostingClassifier(random_state=42).fit(x[train], y[train])
    baseline_p = baseline.predict_proba(x[test])[:, 1]
    row = test[:1]
    for _ in range(5):
        predict(row)
    times = []
    for _ in range(30):
        start = perf_counter_ns()
        predict(row)
        times.append((perf_counter_ns()-start)/1e6)
    out = Path(output)
    out.mkdir(parents=True, exist_ok=False)
    save_file(state, str(out/"model.safetensors"))
    report = {"scope": "synthetic chronological research; no automatic promotion",
              "seed": 42, "history": history, "epochs": epochs, "features": FEATURES,
              "train_rows": len(train), "validation_rows": len(val), "test_rows": len(test),
              "test_positives": int(y[test].sum()), "validation_cutoff": str(ts.iloc[val[0]]),
              "test_cutoff": str(ts.iloc[test[0]]), "transformer": metrics(y[test], p),
              "gradient_boosting_current_transaction": metrics(y[test], baseline_p),
              "transformer_warm_single_row_ms": dict(zip(("p50","p95","p99"),
                    map(float, np.percentile(times,[50,95,99])))),
              "scaler_mean": scaler.mean_.tolist(), "scaler_scale": scaler.scale_.tolist(),
              "torch_version": str(torch.__version__)}
    (out/"metrics.json").write_text(json.dumps(report, indent=2, allow_nan=False))
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", default="data/raw/transactions.parquet")
    parser.add_argument("--output", default="reports/transaction-transformer")
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--history", type=int, default=16)
    parser.add_argument("--max-rows", type=int, default=50000)
    args = parser.parse_args()
    print(json.dumps(run(args.data, args.output, args.epochs, args.history, args.max_rows), indent=2))
