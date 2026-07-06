"""
FastAPI application — Phase 8.

Wires together all pipeline phases as a REST API:
  /health                  — liveness probe
  /api/v1/info             — system info
  /api/v1/detect/*         — drift detection (config, plan, upload, rules)
  /api/v1/analyse/*        — LLM analysis (single + batch)
  /api/v1/remediate/*      — patch generation (single, validated, batch)
  /api/v1/validate/hcl     — Terraform sandbox validation

Run with:
  uvicorn backend.api.main:app --reload --port 8000
"""

from __future__ import annotations

from contextlib import asynccontextmanager
from typing import AsyncIterator

from fastapi import FastAPI, Request, status
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from backend.api.routers import analyse, detect, evaluate, health, remediate, validate
from backend.utils.config import settings
from backend.utils.logger import configure_logging, get_logger

logger = get_logger(__name__)


# ── Lifespan ──────────────────────────────────────────────────────────────────

@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    """Warm up shared dependencies on startup; log shutdown on exit."""
    configure_logging(debug=settings.debug)
    logger.info(
        "api_startup",
        version="0.1.0",
        llm_mode=settings.llm_mode,
        debug=settings.debug,
    )
    # Eagerly initialise the rule engine (fast) on startup so first request
    # doesn't pay the init cost. LLM engine stays lazy (may load model weights).
    from backend.api.dependencies import _get_rule_engine
    _get_rule_engine()
    yield
    logger.info("api_shutdown")


# ── App ───────────────────────────────────────────────────────────────────────

app = FastAPI(
    title="Semantic Drift Detection API",
    description=(
        "LLM-powered Terraform IaC drift detection — Heriot-Watt University MSc AI Dissertation.\n\n"
        "Detects semantic drift in Infrastructure-as-Code using rule-based (Approach A), "
        "zero-shot LLM (Approach B), and LoRA fine-tuned LLM (Approach C) analysis."
    ),
    version="0.1.0",
    docs_url="/docs",
    redoc_url="/redoc",
    openapi_url="/openapi.json",
    lifespan=lifespan,
)

# ── Middleware ────────────────────────────────────────────────────────────────

app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://localhost:3000",
        "http://localhost:3001",
        "http://127.0.0.1:3000",
    ],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# ── Global exception handler ──────────────────────────────────────────────────

@app.exception_handler(Exception)
async def global_exception_handler(request: Request, exc: Exception) -> JSONResponse:
    logger.error("unhandled_exception", path=request.url.path, error=str(exc))
    return JSONResponse(
        status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
        content={"detail": "Internal server error", "type": type(exc).__name__},
    )


# ── Routers ───────────────────────────────────────────────────────────────────

app.include_router(health.router)
app.include_router(detect.router)
app.include_router(analyse.router)
app.include_router(remediate.router)
app.include_router(validate.router)
app.include_router(evaluate.router)
