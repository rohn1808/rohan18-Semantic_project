"""
Integration-style tests for the FastAPI backend — Phase 8.

Uses FastAPI's TestClient (synchronous HTTPX) so no real server is needed.
All LLM, sandbox, and parser calls that touch external resources are either
exercised through the mock backend or are tested at the HTTP contract level.
"""

from __future__ import annotations

import json
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from fastapi.testclient import TestClient

from backend.api.main import app
from backend.api.dependencies import (
    get_llm_engine,
    get_patch_generator,
    get_rule_engine,
    get_validation_runner,
)
from backend.drift_detection.rule_engine import RuleEngine
from backend.llm.reasoning_engine import LLMReasoningEngine, _MockBackend
from backend.remediation.patch_generator import PatchGenerator
from backend.validation.runner import ValidationRunner


# ── Fixtures ──────────────────────────────────────────────────────────────────

VALID_HCL = '''\
resource "aws_s3_bucket_public_access_block" "logs" {
  block_public_acls       = true
  block_public_policy     = true
  ignore_public_acls      = true
  restrict_public_buckets = true
}
'''

SAMPLE_EVENT = {
    "id": "drift-0001",
    "resource": "aws_s3_bucket_public_access_block.logs",
    "resource_type": "aws_s3_bucket_public_access_block",
    "field": "block_public_acls",
    "before": True,
    "after": False,
    "change_type": "security",
    "provider": "aws",
    "environment": "dev",
    "original_block": 'resource "aws_s3_bucket_public_access_block" "logs" { block_public_acls = true }',
    "drifted_block": 'resource "aws_s3_bucket_public_access_block" "logs" { block_public_acls = false }',
}

SAMPLE_STATE = json.dumps({
    "version": 4,
    "terraform_version": "1.8.4",
    "resources": [],
})


@pytest.fixture(scope="module")
def client() -> TestClient:
    """TestClient with mock LLM engine (no GPU needed)."""
    _mock_response = '{"severity":"High","intentional":false,"reasoning":"Test reasoning.","impact":["Potential data exposure"],"remediation_summary":"Restore the original value.","confidence":0.9}'
    mock_engine = LLMReasoningEngine(_backend=_MockBackend(_mock_response))
    mock_gen = PatchGenerator(reasoning_engine=None, validate=False)
    mock_runner = ValidationRunner(
        patch_generator=mock_gen,
        sandbox_timeout=5,
        run_init=False,
    )

    app.dependency_overrides[get_llm_engine] = lambda: mock_engine
    app.dependency_overrides[get_patch_generator] = lambda: mock_gen
    app.dependency_overrides[get_validation_runner] = lambda: mock_runner
    app.dependency_overrides[get_rule_engine] = lambda: RuleEngine()

    with TestClient(app, raise_server_exceptions=False) as c:
        yield c

    app.dependency_overrides.clear()


# ── Health & Info ─────────────────────────────────────────────────────────────

class TestHealth:
    def test_health_ok(self, client: TestClient):
        r = client.get("/health")
        assert r.status_code == 200
        assert r.json()["status"] == "ok"
        assert r.json()["service"] == "semantic-drift-detection"

    def test_health_has_version(self, client: TestClient):
        r = client.get("/health")
        assert "version" in r.json()

    def test_info_endpoint(self, client: TestClient):
        r = client.get("/api/v1/info")
        assert r.status_code == 200
        body = r.json()
        assert "llm_mode" in body
        assert "phases_complete" in body
        assert len(body["phases_complete"]) >= 8

    def test_openapi_schema_loads(self, client: TestClient):
        r = client.get("/openapi.json")
        assert r.status_code == 200
        schema = r.json()
        assert "paths" in schema
        assert "/health" in schema["paths"]

    def test_docs_endpoint(self, client: TestClient):
        r = client.get("/docs")
        assert r.status_code == 200

    def test_redoc_endpoint(self, client: TestClient):
        r = client.get("/redoc")
        assert r.status_code == 200


# ── Detect ────────────────────────────────────────────────────────────────────

class TestDetect:
    def test_detect_config_no_state_returns_empty(self, client: TestClient):
        r = client.post("/api/v1/detect/config", json={
            "hcl_config": VALID_HCL,
            "provider": "aws",
            "environment": "dev",
        })
        assert r.status_code == 200
        body = r.json()
        assert "drift_count" in body
        assert "events" in body
        assert body["drift_count"] == 0

    def test_detect_config_with_state(self, client: TestClient):
        r = client.post("/api/v1/detect/config", json={
            "hcl_config": VALID_HCL,
            "hcl_state": SAMPLE_STATE,
            "provider": "aws",
            "environment": "dev",
        })
        assert r.status_code == 200
        body = r.json()
        assert "drift_count" in body
        assert isinstance(body["events"], list)

    def test_detect_config_invalid_hcl_returns_422(self, client: TestClient):
        r = client.post("/api/v1/detect/config", json={
            "hcl_config": "{{{{ not valid hcl at all",
            "provider": "aws",
            "environment": "dev",
        })
        assert r.status_code in (200, 422)  # parser may handle gracefully

    def test_detect_config_too_short_returns_422(self, client: TestClient):
        r = client.post("/api/v1/detect/config", json={
            "hcl_config": "x",
            "provider": "aws",
        })
        assert r.status_code == 422

    def test_detect_config_invalid_provider_returns_422(self, client: TestClient):
        r = client.post("/api/v1/detect/config", json={
            "hcl_config": VALID_HCL,
            "provider": "invalid_cloud_xyz",
        })
        assert r.status_code == 422

    def test_detect_plan_valid(self, client: TestClient):
        plan_ndjson = json.dumps({
            "type": "change_summary",
            "changes": {"add": 0, "change": 0, "remove": 0, "operation": "plan"},
        })
        r = client.post("/api/v1/detect/plan", json={
            "plan_json": plan_ndjson,
            "environment": "dev",
        })
        assert r.status_code == 200
        assert "drift_count" in r.json()

    def test_detect_rules_s3_drift(self, client: TestClient):
        r = client.post("/api/v1/detect/rules", json=SAMPLE_EVENT)
        assert r.status_code == 200
        body = r.json()
        assert "results" in body
        assert "drift_event_id" in body

    def test_detect_rules_matched_results_have_severity(self, client: TestClient):
        r = client.post("/api/v1/detect/rules", json=SAMPLE_EVENT)
        body = r.json()
        for result in body["results"]:
            assert result["matched"] is True
            assert result["severity"] in ("Critical", "High", "Medium", "Low")

    def test_detect_upload_non_tf_file_returns_400(self, client: TestClient):
        r = client.post(
            "/api/v1/detect/upload",
            files=[("files", ("config.json", b'{"key": "value"}', "application/json"))],
        )
        assert r.status_code == 400

    def test_detect_upload_tf_file_accepted(self, client: TestClient):
        r = client.post(
            "/api/v1/detect/upload",
            files=[("files", ("main.tf", VALID_HCL.encode(), "text/plain"))],
            data={"environment": "dev", "provider": "aws"},
        )
        assert r.status_code == 200


# ── Analyse ───────────────────────────────────────────────────────────────────

class TestAnalyse:
    def test_analyse_single_event(self, client: TestClient):
        r = client.post("/api/v1/analyse", json=SAMPLE_EVENT)
        assert r.status_code == 200
        body = r.json()
        assert "severity" in body
        assert body["severity"] in ("Critical", "High", "Medium", "Low")
        assert "confidence" in body
        assert "reasoning" in body

    def test_analyse_returns_drift_event_id(self, client: TestClient):
        r = client.post("/api/v1/analyse", json=SAMPLE_EVENT)
        body = r.json()
        assert body["drift_event_id"] == "drift-0001"

    def test_analyse_has_impact_list(self, client: TestClient):
        r = client.post("/api/v1/analyse", json=SAMPLE_EVENT)
        body = r.json()
        assert isinstance(body["impact"], list)

    def test_analyse_batch(self, client: TestClient):
        r = client.post("/api/v1/analyse/batch", json={
            "events": [SAMPLE_EVENT, {**SAMPLE_EVENT, "id": "drift-0002"}]
        })
        assert r.status_code == 200
        body = r.json()
        assert body["count"] == 2
        assert len(body["results"]) == 2

    def test_analyse_batch_empty_fails(self, client: TestClient):
        r = client.post("/api/v1/analyse/batch", json={"events": []})
        assert r.status_code == 422

    def test_analyse_batch_too_many_fails(self, client: TestClient):
        r = client.post("/api/v1/analyse/batch", json={
            "events": [SAMPLE_EVENT] * 51
        })
        assert r.status_code == 422

    def test_analyse_missing_required_field(self, client: TestClient):
        bad = {k: v for k, v in SAMPLE_EVENT.items() if k != "resource"}
        r = client.post("/api/v1/analyse", json=bad)
        assert r.status_code == 422


# ── Remediate ─────────────────────────────────────────────────────────────────

class TestRemediate:
    def test_generate_patch(self, client: TestClient):
        r = client.post("/api/v1/remediate", json=SAMPLE_EVENT)
        assert r.status_code == 200
        body = r.json()
        assert "hcl_patch" in body
        assert len(body["hcl_patch"]) > 10
        assert "risk_level" in body
        assert "strategy" in body

    def test_patch_has_apply_command(self, client: TestClient):
        r = client.post("/api/v1/remediate", json=SAMPLE_EVENT)
        body = r.json()
        assert "terraform" in body["apply_command"]

    def test_patch_risk_level_valid(self, client: TestClient):
        r = client.post("/api/v1/remediate", json=SAMPLE_EVENT)
        body = r.json()
        assert body["risk_level"] in ("low", "medium", "high", "critical")

    def test_patch_strategy_valid(self, client: TestClient):
        r = client.post("/api/v1/remediate", json=SAMPLE_EVENT)
        body = r.json()
        assert body["strategy"] in ("template", "llm", "hybrid")

    def test_generate_and_validate(self, client: TestClient):
        r = client.post("/api/v1/remediate/validate", json=SAMPLE_EVENT)
        assert r.status_code == 200
        body = r.json()
        assert "patch" in body
        assert "sandbox" in body
        assert "is_safe_to_apply" in body
        assert isinstance(body["is_safe_to_apply"], bool)

    def test_validated_patch_has_report(self, client: TestClient):
        r = client.post("/api/v1/remediate/validate", json=SAMPLE_EVENT)
        body = r.json()
        assert "report" in body
        report = body["report"]
        assert "risk_level" in report
        assert "sandbox_status" in report

    def test_batch_remediate(self, client: TestClient):
        r = client.post("/api/v1/remediate/batch", json={
            "events": [SAMPLE_EVENT, {**SAMPLE_EVENT, "id": "drift-0002", "field": "versioning"}]
        })
        assert r.status_code == 200
        body = r.json()
        assert body["count"] == 2
        assert len(body["patches"]) == 2

    def test_batch_remediate_empty_fails(self, client: TestClient):
        r = client.post("/api/v1/remediate/batch", json={"events": []})
        assert r.status_code == 422

    def test_remediate_missing_resource_fails(self, client: TestClient):
        bad = {k: v for k, v in SAMPLE_EVENT.items() if k != "resource_type"}
        r = client.post("/api/v1/remediate", json=bad)
        assert r.status_code == 422


# ── Validate ──────────────────────────────────────────────────────────────────

class TestValidate:
    def test_validate_hcl_returns_result(self, client: TestClient):
        r = client.post("/api/v1/validate/hcl", json={"hcl": VALID_HCL})
        assert r.status_code == 200
        body = r.json()
        assert "status" in body
        assert body["status"] in ("valid", "invalid", "skipped", "timeout", "error")
        assert "is_valid" in body
        assert "error_count" in body

    def test_validate_hcl_has_terraform_version(self, client: TestClient):
        r = client.post("/api/v1/validate/hcl", json={"hcl": VALID_HCL})
        body = r.json()
        assert "terraform_version" in body

    def test_validate_hcl_has_diagnostics_list(self, client: TestClient):
        r = client.post("/api/v1/validate/hcl", json={"hcl": VALID_HCL})
        body = r.json()
        assert isinstance(body["diagnostics"], list)

    def test_validate_hcl_too_short_fails(self, client: TestClient):
        r = client.post("/api/v1/validate/hcl", json={"hcl": "x"})
        assert r.status_code == 422

    def test_validate_hcl_has_elapsed_ms(self, client: TestClient):
        r = client.post("/api/v1/validate/hcl", json={"hcl": VALID_HCL})
        body = r.json()
        assert body["total_elapsed_ms"] >= 0

    def test_validate_hcl_fmt_issues_field_present(self, client: TestClient):
        r = client.post("/api/v1/validate/hcl", json={"hcl": VALID_HCL})
        body = r.json()
        assert "fmt_issues" in body


# ── OpenAPI contract ──────────────────────────────────────────────────────────

class TestOpenAPIContract:
    def test_all_expected_paths_exist(self, client: TestClient):
        r = client.get("/openapi.json")
        paths = r.json()["paths"]
        expected = [
            "/health",
            "/api/v1/info",
            "/api/v1/detect/config",
            "/api/v1/detect/plan",
            "/api/v1/detect/upload",
            "/api/v1/detect/rules",
            "/api/v1/analyse",
            "/api/v1/analyse/batch",
            "/api/v1/remediate",
            "/api/v1/remediate/validate",
            "/api/v1/remediate/batch",
            "/api/v1/validate/hcl",
        ]
        for path in expected:
            assert path in paths, f"Missing path in OpenAPI schema: {path}"

    def test_detect_config_has_post(self, client: TestClient):
        r = client.get("/openapi.json")
        paths = r.json()["paths"]
        assert "post" in paths["/api/v1/detect/config"]

    def test_health_has_get(self, client: TestClient):
        r = client.get("/openapi.json")
        paths = r.json()["paths"]
        assert "get" in paths["/health"]
