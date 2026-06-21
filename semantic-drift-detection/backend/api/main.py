"""FastAPI application entry point — stub for Phase 8."""

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from backend.utils.config import settings
from backend.utils.logger import configure_logging

configure_logging(debug=settings.debug)

app = FastAPI(
    title="Semantic Drift Detection API",
    description="LLM-powered Terraform IaC drift detection — Heriot-Watt University MSc AI Dissertation",
    version="0.1.0",
    docs_url="/docs",
    redoc_url="/redoc",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:3000"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/health")
async def health() -> dict[str, str]:
    return {"status": "ok", "service": "semantic-drift-detection"}
