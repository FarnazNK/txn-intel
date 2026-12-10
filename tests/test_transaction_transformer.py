import numpy as np
import pandas as pd
import torch
from safetensors.torch import save_file, load_file

from app.ml.models.transaction_transformer import (
    TransactionTransformer, batch, prepare_sequences, temporal_split)


def fixture():
    return pd.DataFrame({"occurred_at": pd.date_range("2025-01-01", periods=30, freq="h"),
                         "customer_id": [1, 2]*15, "amount": np.arange(30)+1,
                         "quantity": 1, "channel": "web", "is_anomaly": [0,0,1]*10})


def test_causal_history_and_splits():
    df = fixture()
    df.loc[2, "occurred_at"] = df.loc[0, "occurred_at"]
    x, idx, y, ts = prepare_sequences(df, 4)
    for i, ids in enumerate(idx):
        for j in ids[:-1]:
            if j >= 0:
                assert ts.iloc[j] < ts.iloc[i]
                ordered = df.sort_values("occurred_at", kind="stable").reset_index(drop=True)
                assert ordered.iloc[j].customer_id == ordered.iloc[i].customer_id
    train, val, test = temporal_split(ts, y)
    assert ts.iloc[train[-1]] < ts.iloc[val[0]] < ts.iloc[test[0]]


def test_forward_and_safe_roundtrip(tmp_path):
    x, idx, _, _ = prepare_sequences(fixture(), 4)
    values, mask = batch(x, idx, np.arange(4))
    model = TransactionTransformer(4).eval()
    with torch.inference_mode():
        expected = model(values, mask)
    assert expected.shape == (4,)
    assert torch.isfinite(expected).all()
    path = tmp_path / "model.safetensors"
    save_file(model.state_dict(), str(path))
    restored = TransactionTransformer(4).eval()
    restored.load_state_dict(load_file(str(path)))
    with torch.inference_mode():
        torch.testing.assert_close(expected, restored(values, mask))
