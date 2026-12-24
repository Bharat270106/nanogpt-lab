"""FastAPI application exposing nanoGPT inference, tokenization, and attention streams."""

from __future__ import annotations

from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles

from app.engine import ModelRegistry
from app.schemas import (
    GenerateRequest,
    HealthResponse,
    TokenizeCompareRequest,
    TokenizeCompareResponse,
)


def create_app(artifacts_dir: Path | None = None, frontend_dist_dir: Path | None = None) -> FastAPI:
    backend_root = Path(__file__).resolve().parents[1]
    repo_root = backend_root.parent
    default_artifacts = backend_root / "artifacts"
    if not default_artifacts.exists():
        default_artifacts = repo_root / "artifacts"
    resolved_artifacts = artifacts_dir or default_artifacts
    resolved_dist = frontend_dist_dir or (repo_root / "frontend" / "dist")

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

    if (resolved_dist / "assets").is_dir():
        app.mount("/assets", StaticFiles(directory=str(resolved_dist / "assets")), name="assets")
    index_html = resolved_dist / "index.html"
    if index_html.is_file():

        @app.get("/{full_path:path}")
        def serve_spa(full_path: str):
            if full_path == "api" or full_path.startswith("api/"):
                raise HTTPException(status_code=404, detail="Not Found")
            return FileResponse(index_html)

    return app


app = create_app()
