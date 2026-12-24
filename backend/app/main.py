"""FastAPI application exposing nanoGPT inference, tokenization, and attention streams."""

from __future__ import annotations

from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse

from backend.app.engine import ModelRegistry
from backend.app.schemas import (
    GenerateRequest,
    HealthResponse,
    TokenizeCompareRequest,
    TokenizeCompareResponse,
)


def create_app(artifacts_dir: Path | None = None) -> FastAPI:
    resolved_artifacts = artifacts_dir or (Path(__file__).resolve().parents[2] / "artifacts")

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        app.state.registry = ModelRegistry(artifacts_dir=resolved_artifacts)
        yield

    app = FastAPI(
        title="nanoGPT Lab & Attention Inspector",
        version="0.1.0",
        lifespan=lifespan,
        docs_url=None,
        redoc_url=None,
        openapi_url=None,
    )
    app.add_middleware(
        CORSMiddleware,
        allow_origins=["http://localhost:5173", "http://127.0.0.1:5173"],
        allow_credentials=False,
        allow_methods=["GET", "POST"],
        allow_headers=["Content-Type"],
    )

    @app.middleware("http")
    async def add_security_headers(request: Request, call_next):
        response = await call_next(request)
        response.headers.setdefault("X-Content-Type-Options", "nosniff")
        response.headers.setdefault("X-Frame-Options", "DENY")
        response.headers.setdefault("Referrer-Policy", "strict-origin-when-cross-origin")
        return response

    @app.get("/api/health", response_model=HealthResponse)
    def health(request: Request) -> HealthResponse:
        registry: ModelRegistry = request.app.state.registry
        return HealthResponse(
            status="ok",
            device=registry.device,
            models={kind: (loaded.info if loaded else None) for kind, loaded in registry.models.items()},
        )

    @app.get("/api/benchmarks")
    def benchmarks(request: Request) -> dict:
        registry: ModelRegistry = request.app.state.registry
        return registry.get_benchmarks()

    @app.post("/api/tokenize/compare", response_model=TokenizeCompareResponse)
    def tokenize_compare(body: TokenizeCompareRequest, request: Request) -> TokenizeCompareResponse:
        registry: ModelRegistry = request.app.state.registry
        return registry.tokenize_compare(body.text)

    @app.post("/api/generate/stream")
    def generate_stream(body: GenerateRequest, request: Request) -> StreamingResponse:
        registry: ModelRegistry = request.app.state.registry
        loaded, prompt_ids, effective_max, clamped = registry.prepare_generation(body)
        return StreamingResponse(
            registry.stream_generation(
                loaded=loaded,
                prompt_ids=prompt_ids,
                effective_max=effective_max,
                clamped=clamped,
                temperature=body.temperature,
                top_k=body.top_k,
            ),
            media_type="text/event-stream",
            headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
        )

    return app


app = create_app()
