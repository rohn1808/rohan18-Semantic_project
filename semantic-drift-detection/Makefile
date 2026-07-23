.PHONY: up down restart test lint format typecheck train benchmark generate-dataset clean logs help

# ── Docker ────────────────────────────────────────────────────────────────────
up:
	docker compose up --build -d
	@echo "Services started: http://localhost:3000 (frontend)  http://localhost:8000/docs (API)"

up-local-llm:
	docker compose --profile local-llm up --build -d

down:
	docker compose down

restart:
	docker compose restart

logs:
	docker compose logs -f

# ── Testing ───────────────────────────────────────────────────────────────────
test:
	pytest tests/ -v --cov=backend --cov-report=term-missing

test-unit:
	pytest tests/ -v -m "not integration"

test-integration:
	pytest tests/ -v -m "integration"

# ── Code Quality ──────────────────────────────────────────────────────────────
lint:
	ruff check backend/ tests/

format:
	black backend/ tests/
	ruff check --fix backend/ tests/

typecheck:
	mypy backend/

# ── ML Pipeline ──────────────────────────────────────────────────────────────
generate-dataset:
	python -m backend.datasets.generator --count 1200 --output data/synthetic_dataset/

train:
	python -m backend.llm.finetune --config backend/llm/train_config.yaml

benchmark:
	python -m backend.evaluation.benchmark --dataset data/synthetic_dataset/test.jsonl

# ── Dev Server ────────────────────────────────────────────────────────────────
dev-backend:
	uvicorn backend.api.main:app --reload --host 0.0.0.0 --port 8000

dev-frontend:
	cd frontend && npm run dev

# ── Cleanup ───────────────────────────────────────────────────────────────────
clean:
	find . -type d -name __pycache__ -exec rm -rf {} + 2>/dev/null || true
	find . -type d -name .pytest_cache -exec rm -rf {} + 2>/dev/null || true
	find . -type d -name .mypy_cache -exec rm -rf {} + 2>/dev/null || true
	find . -name "*.pyc" -delete 2>/dev/null || true
	docker compose down --volumes 2>/dev/null || true

help:
	@echo ""
	@echo "Semantic Drift Detection — available commands:"
	@echo ""
	@echo "  make up               Start all services (Docker)"
	@echo "  make down             Stop all services"
	@echo "  make test             Run full test suite"
	@echo "  make lint             Lint Python code"
	@echo "  make format           Auto-format code"
	@echo "  make typecheck        Run mypy type checker"
	@echo "  make generate-dataset Generate 1200 synthetic drift scenarios"
	@echo "  make train            Run LoRA fine-tuning"
	@echo "  make benchmark        Run evaluation against test.jsonl"
	@echo "  make dev-backend      Start FastAPI dev server"
	@echo "  make dev-frontend     Start Next.js dev server"
	@echo "  make clean            Remove cache files and volumes"
	@echo ""
