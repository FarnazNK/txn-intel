"""Small Hugging Face BERT encoder for causal transaction histories."""
from __future__ import annotations

import numpy as np
import pandas as pd
import torch
from torch import nn
from transformers import BertConfig, BertModel

FEATURES = ("log_amount", "quantity", "hour_sin", "hour_cos", "weekend",
            "web", "mobile", "in_person", "api")


def prepare_sequences(frame, history=16):
    """Only strictly earlier same-customer rows enter a target's history."""
    if not 1 <= history <= 64:
        raise ValueError("history must be in [1, 64]")
    df = frame.sort_values("occurred_at", kind="stable").reset_index(drop=True).copy()
    ts = pd.to_datetime(df["occurred_at"], utc=True, errors="raise")
    df["occurred_at"] = ts
    amount = df["amount"].to_numpy(dtype=float)
    quantity = df["quantity"].to_numpy(dtype=float)
    if not np.isfinite(amount).all() or not np.isfinite(quantity).all() or (amount < 0).any():
        raise ValueError("Invalid transaction features")
    if ts.isna().any() or df["customer_id"].isna().any():
        raise ValueError("Missing timestamp or customer")
    x = np.column_stack([np.log1p(amount), quantity, np.sin(2*np.pi*ts.dt.hour/24),
                         np.cos(2*np.pi*ts.dt.hour/24), ts.dt.dayofweek >= 5,
                         *[(df["channel"] == c) for c in FEATURES[5:]]]).astype(np.float32)
    labels = df["is_anomaly"].to_numpy()
    if not np.isin(labels, [0, 1]).all():
        raise ValueError("Expected binary anomaly labels")
    # Index matrix avoids materializing every historical feature vector.
    indices = np.full((len(df), history + 1), -1, dtype=np.int64)
    from collections import defaultdict, deque
    past = defaultdict(lambda: deque(maxlen=history))
    for _, group in df.groupby("occurred_at", sort=False):
        for i, customer in zip(group.index, group["customer_id"]):
            previous = list(past[customer])
            indices[i, :len(previous)] = previous
            indices[i, -1] = i
        # Timestamp ties must never see each other.
        for i, customer in zip(group.index, group["customer_id"]):
            past[customer].append(i)
    return x, indices, labels.astype(np.int64), ts


def temporal_split(ts, labels):
    if len(ts) < 10:
        raise ValueError("Insufficient transactions")
    a, b = ts.iloc[int(len(ts)*0.6)], ts.iloc[int(len(ts)*0.8)]
    splits = [np.flatnonzero(ts < a), np.flatnonzero((ts >= a) & (ts < b)),
              np.flatnonzero(ts >= b)]
    if any(len(np.unique(labels[s])) != 2 for s in splits):
        raise ValueError("Each chronological partition requires both classes")
    return splits


class TransactionTransformer(nn.Module):
    def __init__(self, history=16):
        super().__init__()
        self.projection = nn.Linear(len(FEATURES), 32)
        self.encoder = BertModel(BertConfig(vocab_size=1, hidden_size=32,
            num_hidden_layers=2, num_attention_heads=4, intermediate_size=64,
            max_position_embeddings=history+1, hidden_dropout_prob=0.1,
            attention_probs_dropout_prob=0.1), add_pooling_layer=False)
        self.head = nn.Linear(32, 1)

    def forward(self, x, mask):
        encoded = self.encoder(inputs_embeds=self.projection(x),
                               attention_mask=mask.long()).last_hidden_state
        return self.head(encoded[:, -1]).squeeze(-1)


def batch(x, indices, rows):
    ids = indices[rows]
    mask = ids >= 0
    values = x[np.maximum(ids, 0)].copy()
    values[~mask] = 0
    return torch.from_numpy(values), torch.from_numpy(mask)
