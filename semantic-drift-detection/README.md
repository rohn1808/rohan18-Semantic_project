# Semantic Drift Detection in Infrastructure-as-Code using Large Language Models

**MSc Artificial Intelligence Dissertation**
**Heriot-Watt University | 2025–2026**
**Author: Rohan Gupta**

---

## Overview

This project introduces an intelligent hybrid drift detection framework for Terraform IaC systems that combines traditional rule-based detection with semantic reasoning powered by Large Language Models (LLMs).

Infrastructure-as-Code systems suffer from **configuration drift** — deployed infrastructure diverging from declared Terraform config due to manual cloud console changes, auto-scaling modifications, security policy changes, and team collaboration conflicts. Traditional tools perform only structural/syntax-level comparison and cannot understand semantic meaning, assess severity intelligently, or generate safe remediation patches.

This system bridges that gap by introducing LLM-based semantic intelligence into the drift detection pipeline.

---

## Research Contribution

Three approaches are evaluated and compared:

| Approach | Method | Description |
|----------|--------|-------------|
| A | Rule-Based | Deterministic heuristics (baseline) |
| B | Zero-Shot LLM | Direct prompting without examples |
| C | Fine-Tuned LLM | LoRA adapter trained on drift dataset |

**Research targets:** F1 > 0.87 · 30–40% false positive reduction vs baseline

---

## System Architecture

```
Terraform Configurations (.tf files + state)
        ↓
State Acquisition Layer        [parse .tf, state, plan output]
        ↓
Rule-Based Drift Detector      [baseline: heuristics + static rules]
        ↓
LLM Reasoning Engine           [zero-shot → few-shot → fine-tuned]
        ↓
Severity Classification        [Critical / High / Medium / Low]
        ↓
Patch Generation Engine        [Terraform HCL remediation]
        ↓
Terraform Validation Sandbox   [validate + plan in Docker]
        ↓
Evaluation Framework           [metrics, charts, benchmarks]
        ↓
Web Dashboard                  [React/Next.js cyberpunk UI]
```

---

## Tech Stack

| Layer | Technology |
|-------|-----------|
| Backend API | Python 3.11 · FastAPI · Pydantic v2 |
| AI/ML | HuggingFace Transformers · PEFT/LoRA · QLoRA · Sentence Transformers |
| Base Model | Llama-3-8B-Instruct or Mistral-7B-Instruct |
| IaC Parsing | python-hcl2 · Terraform CLI |
| Frontend | Next.js 14 · React · Tailwind CSS · Recharts |
| Database | SQLite (dev) · PostgreSQL (prod) |
| DevOps | Docker · Docker Compose · GitHub Actions |

---

## Project Structure

```
semantic-drift-detection/
├── backend/
│   ├── api/                   # FastAPI routes and schemas
│   ├── llm/                   # LLM engine, prompts, fine-tuning
│   ├── drift_detection/       # Rule-based + semantic detectors
│   ├── remediation/           # Patch generator
│   ├── validation/            # Terraform sandbox
│   ├── datasets/              # Synthetic dataset generator
│   ├── evaluation/            # Metrics, benchmarks, charts
│   └── utils/                 # Logging, config, helpers
├── frontend/                  # Next.js dashboard (cyberpunk UI)
├── terraform_examples/        # Sample .tf files for testing
├── synthetic_dataset/         # Generated JSONL drift scenarios
├── notebooks/                 # Research Jupyter notebooks
├── docker/                    # Dockerfiles per service
├── docs/                      # Architecture diagrams, API docs
└── tests/                     # Unit + integration tests
```

---

## Quick Start

### Prerequisites

- Python 3.11+
- Node.js 20+
- Docker + Docker Compose
- Terraform CLI ≥ 1.5
- GPU recommended for fine-tuning (CUDA 11.8+)

### 1. Clone and configure

```bash
git clone https://github.com/RohanGupta1808/rohan18-Semantic_project.git
cd rohan18-Semantic_project/semantic-drift-detection
cp .env.example .env
# Edit .env with your API keys and model paths
```

### 2. Start all services

```bash
make up
```

- Frontend: http://localhost:3000
- API docs: http://localhost:8000/docs

### 3. Generate dataset

```bash
make generate-dataset
```

### 4. Run fine-tuning (requires GPU)

```bash
make train
```

### 5. Run evaluation benchmark

```bash
make benchmark
```

---

## Development

```bash
# Install Python deps
pip install -r requirements.txt

# Run backend dev server
make dev-backend

# Run frontend dev server
make dev-frontend

# Run tests
make test

# Lint code
make lint
```

---

## Build Phases

| Phase | Module | Status |
|-------|--------|--------|
| 0 | Project Scaffold | ✅ Complete |
| 1 | Terraform Drift Parser | 🔜 Upcoming |
| 2 | Rule-Based Drift Engine | 🔜 Upcoming |
| 3 | LLM Reasoning Engine | 🔜 Upcoming |
| 4 | Synthetic Dataset Generator | 🔜 Upcoming |
| 5 | LoRA Fine-Tuning Pipeline | 🔜 Upcoming |
| 6 | Remediation Patch Generator | 🔜 Upcoming |
| 7 | Terraform Validation Sandbox | 🔜 Upcoming |
| 8 | FastAPI Backend | 🔜 Upcoming |
| 9 | Evaluation Framework | 🔜 Upcoming |
| 10 | Web Dashboard | 🔜 Upcoming |
| 11 | Docker Deployment | 🔜 Upcoming |
| 12 | Documentation & Research Artefacts | 🔜 Upcoming |

---

## Research Context

- **University:** Heriot-Watt University
- **Programme:** MSc Artificial Intelligence (2025–2026)
- **Dissertation title:** Semantic Drift Detection in Infrastructure-as-Code using Large Language Models
- **Dataset:** 1200+ synthetic Terraform drift scenarios (AWS · Azure · GCP)
- **Evaluation:** Precision · Recall · F1 · Latency P50/P95/P99 · Patch Success Rate

---

## License

MIT License — see [LICENSE](LICENSE)
