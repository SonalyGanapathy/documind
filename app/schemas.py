"""Request and response models for the API."""

from datetime import datetime

from pydantic import BaseModel, Field


class AskRequest(BaseModel):
    question: str = Field(min_length=3, max_length=2000, examples=["What is the refund policy?"])


class AskResponse(BaseModel):
    answer: str
    citations: list[str]
    grounded: bool = Field(description="True if the answer passed the self-check.")
    rewrites: int = Field(description="How many times the agent rewrote the search query.")
    cached: bool
    latency_ms: int


class DocumentOut(BaseModel):
    id: str
    filename: str
    chunks: int
    created_at: datetime


class HealthResponse(BaseModel):
    status: str
    vector_backend: str
    cache_enabled: bool
