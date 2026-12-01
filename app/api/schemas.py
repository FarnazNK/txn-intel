from datetime import datetime
from typing import Any

from pydantic import BaseModel, Field, FiniteFloat


class ChurnRequest(BaseModel):
    customer_id: int = Field(gt=0)


class ChurnResponse(BaseModel):
    customer_id: int
    churn_probability: float = Field(..., ge=0.0, le=1.0)
    risk_band: str
    model_version: str
    features: dict[str, Any]


class AnomalyRequest(BaseModel):
    transaction_features: dict[str, FiniteFloat] = Field(min_length=1, max_length=64)


class AnomalyResponse(BaseModel):
    anomaly_score: float = Field(..., ge=0.0, le=1.0)
    is_anomalous: bool
    threshold: float
    model_version: str


class RecommendRequest(BaseModel):
    customer_id: int = Field(gt=0)
    n: int = Field(default=10, ge=1, le=100)


class RecommendItem(BaseModel):
    product_id: int
    score: float


class RecommendResponse(BaseModel):
    customer_id: int
    items: list[RecommendItem]
    model_version: str


class TicketSearchRequest(BaseModel):
    query: str = Field(min_length=1, max_length=2000)
    k: int = Field(default=10, ge=1, le=100)
    merchant_id: int | None = Field(default=None, gt=0)


class TicketSearchHit(BaseModel):
    ticket_id: int
    merchant_id: int
    customer_id: int
    category: str
    subject: str
    similarity: float


class TicketSearchResponse(BaseModel):
    hits: list[TicketSearchHit]


class AgentRequest(BaseModel):
    question: str = Field(min_length=1, max_length=8000)


class AgentToolCall(BaseModel):
    tool: str
    input: dict[str, Any]
    result_summary: str


class AgentResponseModel(BaseModel):
    answer: str
    turns: int
    tool_calls: list[AgentToolCall]


class HealthResponse(BaseModel):
    status: str
    models: dict[str, str | None]
    timestamp: datetime
