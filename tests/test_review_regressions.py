import numpy as np
import pytest
from pydantic import ValidationError

from app.api.schemas import AnomalyRequest, RecommendRequest, TicketSearchRequest
from app.monitoring.drift import psi


def test_psi_counts_out_of_range_observations():
    ref = np.arange(100, dtype=float)
    assert psi(ref, np.arange(100, dtype=float) + 1000) > 0.2


@pytest.mark.parametrize("n", [0, -1, 101])
def test_recommendation_bounds(n):
    with pytest.raises(ValidationError):
        RecommendRequest(customer_id=1, n=n)


def test_reject_nonfinite_features():
    with pytest.raises(ValidationError):
        AnomalyRequest(transaction_features={"amount": float("nan")})


def test_search_bounds():
    with pytest.raises(ValidationError):
        TicketSearchRequest(query="test", k=101)


def test_churn_threshold_frozen():
    from app.ml.models.churn import evaluate, select_threshold
    yv = np.array([0, 0, 1, 1])
    pv = np.array([0.1, 0.2, 0.3, 0.4])
    threshold = select_threshold(yv, pv)
    result = evaluate(np.array([0, 1, 0, 1]), np.array([0.1, 0.9, 0.8, 0.95]), threshold)
    assert result["best_threshold"] == threshold
