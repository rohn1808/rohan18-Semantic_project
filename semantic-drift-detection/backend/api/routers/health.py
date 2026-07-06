"""Health and system info endpoints."""

from fastapi import APIRouter

from backend.api.schemas.responses import HealthResponse, InfoResponse
from backend.utils.config import settings

router = APIRouter(tags=["System"])


@router.get("/health", response_model=HealthResponse, summary="Health check")
async def health() -> HealthResponse:
    return HealthResponse(status="ok", service="semantic-drift-detection")


@router.get("/api/v1/info", response_model=InfoResponse, summary="System information")
async def info() -> InfoResponse:
    llm_model = settings.ollama_model if settings.llm_backend == "ollama" else settings.llm_model_name
    return InfoResponse(
        service="semantic-drift-detection",
        version="0.1.0",
        llm_mode=settings.llm_mode,
        llm_model=llm_model,
        debug=settings.debug,
        environment="development" if settings.debug else "production",
        phases_complete=[
            "Phase 0: Project Setup",
            "Phase 1: Terraform Parser",
            "Phase 2: Rule Engine",
            "Phase 3: LLM Reasoning Engine",
            "Phase 4: Synthetic Dataset Generator",
            "Phase 5: LoRA Fine-Tuning Pipeline",
            "Phase 6: Remediation Patch Generator",
            "Phase 7: Terraform Validation Sandbox",
            "Phase 8: FastAPI Backend",
            "Phase 9: Evaluation Framework",
        ],
    )
