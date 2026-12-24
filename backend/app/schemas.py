"""Pydantic schemas for the nanoGPT Lab FastAPI endpoints."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field

ModelKind = Literal["char", "bpe"]


class ModelInfo(BaseModel):
    vocab_size: int
    block_size: int
    n_layer: int
    n_head: int
    n_embd: int
    param_count: int


class HealthResponse(BaseModel):
    status: str
    device: str
    models: dict[ModelKind, ModelInfo | None]


class TokenizeCompareRequest(BaseModel):
    text: str = Field(max_length=10000)


class TokenizedView(BaseModel):
    tokens: list[str]
    ids: list[int]
    count: int


class TokenizeCompareResponse(BaseModel):
    char: TokenizedView
    bpe: TokenizedView
    compression_ratio: float


class GenerateRequest(BaseModel):
    model: ModelKind = "bpe"
    prompt: str = Field(min_length=1)
    max_new_tokens: int = Field(default=64, ge=1, le=256)
    temperature: float = Field(default=0.8, ge=0.05, le=3.0)
    top_k: int = Field(default=10, ge=1, le=512)
