"""
Unit tests for Phase 7 — Terraform Validation Sandbox.

All subprocess calls are mocked — no Terraform binary required.
Covers: models, diagnostic parsing, fmt parsing, TerraformSandbox
(valid / invalid / timeout / not-found paths), ValidationRunner,
and ValidatedPatch.
"""

from __future__ import annotations

import asyncio
import json
import subprocess
from unittest.mock import MagicMock

import pytest

from backend.drift_detection.models import ChangeType, Provider, TerraformDriftEvent
from backend.remediation.patch_generator import PatchGenerator
from backend.validation.models import (
    CommandResult,
    Diagnostic,
    DiagnosticSeverity,
    SandboxValidationResult,
    TerraformCommand,
    ValidationStatus,
)
from backend.validation.runner import (
    ValidatedPatch,
    ValidationRunner,
    _map_status,
)
from backend.validation.sandbox import (
    TerraformSandbox,
    _parse_fmt_diff,
    _parse_validate_json,
    validate_hcl_patch,
)


# ── Fixtures ──────────────────────────────────────────────────────────────────

VALID_HCL = '''\
resource "aws_s3_bucket_public_access_block" "logs" {
  block_public_acls       = true
  block_public_policy     = true
  ignore_public_acls      = true
  restrict_public_buckets = true
}
'''

INVALID_HCL = """\
resource "aws_s3_bucket" "broken {
  versioning { enabled = true
"""

VERSION_JSON = json.dumps({"terraform_version": "1.8.4", "platform": "linux_amd64"})

VALID_VALIDATE_JSON = json.dumps({
    "valid": True,
    "error_count": 0,
    "warning_count": 0,
    "diagnostics": [],
})

INVALID_VALIDATE_JSON = json.dumps({
    "valid": False,
    "error_count": 1,
    "warning_count": 0,
    "diagnostics": [{
        "severity": "error",
        "summary": "Argument or block definition required",
        "detail": "An argument or block definition is required here.",
        "range": {
            "filename": "main.tf",
            "start": {"line": 1, "column": 35, "byte": 34},
            "end": {"line": 1, "column": 36, "byte": 35},
        },
    }],
})

WARN_VALIDATE_JSON = json.dumps({
    "valid": True,
    "error_count": 0,
    "warning_count": 1,
    "diagnostics": [{
        "severity": "warning",
        "summary": "Deprecated attribute",
        "detail": "This attribute is deprecated.",
        "range": {"filename": "main.tf", "start": {"line": 5, "column": 3}},
    }],
})


def _make_completed(stdout: str = "", stderr: str = "", returncode: int = 0):
    r = MagicMock(spec=subprocess.CompletedProcess)
    r.stdout = stdout
    r.stderr = stderr
    r.returncode = returncode
    return r


def _make_runner(
    version_out: str = VERSION_JSON,
    init_rc: int = 0,
    validate_out: str = VALID_VALIDATE_JSON,
    validate_rc: int = 0,
    fmt_out: str = "",
    fmt_rc: int = 0,
):
    """Build a mock subprocess runner that returns pre-canned responses."""
    def runner(cmd, cwd, timeout, env=None):
        if "version" in cmd:
            return _make_completed(stdout=version_out)
        if "init" in cmd:
            return _make_completed(returncode=init_rc, stderr="" if init_rc == 0 else "init failed")
        if "validate" in cmd:
            return _make_completed(stdout=validate_out, returncode=validate_rc)
        if "fmt" in cmd:
            return _make_completed(stdout=fmt_out, returncode=fmt_rc)
        return _make_completed()
    return runner


def _make_event(
    resource_type: str = "aws_s3_bucket_public_access_block",
    field: str = "block_public_acls",
    environment: str = "dev",
) -> TerraformDriftEvent:
    rname = "logs"
    return TerraformDriftEvent(
        id="drift-0001",
        resource=f"{resource_type}.{rname}",
        resource_type=resource_type,
        field=field,
        before=True,
        after=False,
        change_type=ChangeType.SECURITY,
        provider=Provider.AWS,
        environment=environment,
        original_block=f'resource "{resource_type}" "{rname}" {{\n  {field} = true\n}}',
        drifted_block=f'resource "{resource_type}" "{rname}" {{\n  {field} = false\n}}',
    )


# ── Diagnostic model ──────────────────────────────────────────────────────────

class TestDiagnosticModel:
    def test_error_is_error(self):
        d = Diagnostic(severity=DiagnosticSeverity.ERROR, summary="bad syntax")
        assert d.is_error() is True

    def test_warning_is_not_error(self):
        d = Diagnostic(severity=DiagnosticSeverity.WARNING, summary="deprecated")
        assert d.is_error() is False

    def test_optional_fields_default_none(self):
        d = Diagnostic(severity=DiagnosticSeverity.ERROR, summary="oops")
        assert d.line is None
        assert d.column is None
        assert d.filename is None


# ── CommandResult model ───────────────────────────────────────────────────────

class TestCommandResult:
    def test_succeeded_true_on_zero_exit(self):
        r = CommandResult(
            command=TerraformCommand.VALIDATE,
            returncode=0,
            stdout="",
            stderr="",
            elapsed_ms=10.0,
        )
        assert r.succeeded is True

    def test_succeeded_false_on_nonzero(self):
        r = CommandResult(
            command=TerraformCommand.VALIDATE,
            returncode=1,
            stdout="",
            stderr="error",
            elapsed_ms=10.0,
        )
        assert r.succeeded is False

    def test_succeeded_false_on_timeout(self):
        r = CommandResult(
            command=TerraformCommand.VALIDATE,
            returncode=0,
            stdout="",
            stderr="",
            elapsed_ms=30000.0,
            timed_out=True,
        )
        assert r.succeeded is False


# ── SandboxValidationResult ───────────────────────────────────────────────────

class TestSandboxValidationResult:
    def _make(self, **kw) -> SandboxValidationResult:
        defaults = dict(
            hcl_snippet="resource {}",
            status=ValidationStatus.VALID,
            is_valid=True,
        )
        return SandboxValidationResult(**{**defaults, **kw})

    def test_errors_filters_diagnostics(self):
        r = self._make(
            diagnostics=[
                Diagnostic(severity=DiagnosticSeverity.ERROR, summary="e1"),
                Diagnostic(severity=DiagnosticSeverity.WARNING, summary="w1"),
            ]
        )
        assert len(r.errors()) == 1
        assert len(r.warnings()) == 1

    def test_summary_keys(self):
        r = self._make()
        s = r.summary()
        assert "status" in s
        assert "is_valid" in s
        assert "error_count" in s
        assert "terraform_version" in s

    def test_status_skipped(self):
        r = self._make(status=ValidationStatus.SKIPPED, is_valid=False)
        assert r.status == ValidationStatus.SKIPPED


# ── Parsers ───────────────────────────────────────────────────────────────────

class TestParseValidateJson:
    def test_valid_json_empty_diagnostics(self):
        result = _parse_validate_json(VALID_VALIDATE_JSON)
        assert result == []

    def test_error_diagnostic_parsed(self):
        result = _parse_validate_json(INVALID_VALIDATE_JSON)
        assert len(result) == 1
        assert result[0].severity == DiagnosticSeverity.ERROR
        assert "Argument" in result[0].summary
        assert result[0].line == 1

    def test_warning_diagnostic_parsed(self):
        result = _parse_validate_json(WARN_VALIDATE_JSON)
        assert len(result) == 1
        assert result[0].severity == DiagnosticSeverity.WARNING

    def test_empty_stdout_returns_empty(self):
        assert _parse_validate_json("") == []

    def test_invalid_json_returns_empty(self):
        assert _parse_validate_json("not json {{{") == []

    def test_missing_range_handled(self):
        raw = json.dumps({
            "diagnostics": [{
                "severity": "error",
                "summary": "oops",
            }]
        })
        result = _parse_validate_json(raw)
        assert len(result) == 1
        assert result[0].line is None


class TestParseFmtDiff:
    def test_no_issues_on_zero_exit(self):
        has_issues, diff = _parse_fmt_diff("", 0)
        assert has_issues is False
        assert diff == ""

    def test_issues_on_nonzero_exit(self):
        diff_text = "--- a/main.tf\n+++ b/main.tf\n@@ -1 +1 @@\n"
        has_issues, diff = _parse_fmt_diff(diff_text, 1)
        assert has_issues is True
        assert "main.tf" in diff


# ── TerraformSandbox ──────────────────────────────────────────────────────────

class TestTerraformSandbox:
    def test_valid_hcl_returns_valid_status(self):
        runner = _make_runner()
        result = asyncio.run(
            validate_hcl_patch(VALID_HCL, run_init=True, subprocess_runner=runner)
        )
        assert result.status == ValidationStatus.VALID
        assert result.is_valid is True
        assert result.error_count == 0

    def test_invalid_hcl_returns_invalid_status(self):
        runner = _make_runner(
            validate_out=INVALID_VALIDATE_JSON,
            validate_rc=1,
        )
        result = asyncio.run(
            validate_hcl_patch(INVALID_HCL, run_init=True, subprocess_runner=runner)
        )
        assert result.status == ValidationStatus.INVALID
        assert result.is_valid is False
        assert result.error_count == 1

    def test_terraform_not_found_returns_skipped(self):
        def runner(cmd, cwd, timeout, env=None):
            raise FileNotFoundError("terraform not found")
        result = asyncio.run(
            validate_hcl_patch(VALID_HCL, run_init=False, subprocess_runner=runner)
        )
        assert result.status == ValidationStatus.SKIPPED

    def test_timeout_returns_timeout_status(self):
        def runner(cmd, cwd, timeout, env=None):
            if "version" in cmd:
                return _make_completed(stdout=VERSION_JSON)
            raise subprocess.TimeoutExpired(cmd, timeout)
        result = asyncio.run(
            validate_hcl_patch(VALID_HCL, run_init=True, subprocess_runner=runner, timeout=1)
        )
        assert result.status == ValidationStatus.TIMEOUT
        assert result.is_valid is False

    def test_init_failure_returns_invalid(self):
        runner = _make_runner(init_rc=1)
        result = asyncio.run(
            validate_hcl_patch(VALID_HCL, run_init=True, subprocess_runner=runner)
        )
        assert result.status == ValidationStatus.INVALID
        assert result.is_valid is False
        assert result.error_count >= 1

    def test_fmt_issues_flagged(self):
        runner = _make_runner(fmt_out="--- a/main.tf\n+++ b/main.tf", fmt_rc=1)
        result = asyncio.run(
            validate_hcl_patch(VALID_HCL, run_init=True, subprocess_runner=runner)
        )
        assert result.fmt_issues is True
        # But HCL is still syntactically valid
        assert result.status == ValidationStatus.VALID

    def test_version_extracted(self):
        runner = _make_runner()
        result = asyncio.run(
            validate_hcl_patch(VALID_HCL, run_init=False, subprocess_runner=runner)
        )
        assert result.terraform_version == "1.8.4"

    def test_no_init_skips_init_command(self):
        commands_called = []
        def runner(cmd, cwd, timeout, env=None):
            commands_called.append(cmd[1] if len(cmd) > 1 else cmd[0])
            if "version" in cmd:
                return _make_completed(stdout=VERSION_JSON)
            return _make_completed(stdout=VALID_VALIDATE_JSON)
        asyncio.run(
            validate_hcl_patch(VALID_HCL, run_init=False, subprocess_runner=runner)
        )
        assert "init" not in commands_called

    def test_context_manager_cleanup(self):
        runner = _make_runner()
        sandbox = TerraformSandbox(run_init=False, subprocess_runner=runner)

        async def run():
            async with sandbox as sb:
                workdir = sb._workdir
                assert workdir is not None
                assert workdir.exists()
            return workdir

        workdir = asyncio.run(run())
        assert not workdir.exists()

    def test_hcl_snippet_truncated_to_500(self):
        long_hcl = "x" * 2000
        runner = _make_runner()
        result = asyncio.run(
            validate_hcl_patch(long_hcl, run_init=False, subprocess_runner=runner)
        )
        assert len(result.hcl_snippet) <= 500

    def test_warning_does_not_fail_validation(self):
        runner = _make_runner(validate_out=WARN_VALIDATE_JSON)
        result = asyncio.run(
            validate_hcl_patch(VALID_HCL, run_init=False, subprocess_runner=runner)
        )
        assert result.status == ValidationStatus.VALID
        assert result.is_valid is True
        assert result.warning_count == 1
        assert result.error_count == 0

    def test_summary_structure(self):
        runner = _make_runner()
        result = asyncio.run(
            validate_hcl_patch(VALID_HCL, run_init=False, subprocess_runner=runner)
        )
        s = result.summary()
        assert "status" in s
        assert "is_valid" in s
        assert "error_count" in s
        assert "fmt_issues" in s

    def test_elapsed_ms_positive(self):
        runner = _make_runner()
        result = asyncio.run(
            validate_hcl_patch(VALID_HCL, run_init=False, subprocess_runner=runner)
        )
        assert result.total_elapsed_ms >= 0


# ── ValidationRunner ──────────────────────────────────────────────────────────

class TestValidationRunner:
    def _make_runner_obj(self, mock_subprocess=None) -> ValidationRunner:
        return ValidationRunner(
            patch_generator=PatchGenerator(validate=False),
            sandbox_timeout=5,
            run_init=False,
            subprocess_runner=mock_subprocess or _make_runner(),
        )

    def test_validate_event_returns_validated_patch(self):
        event = _make_event()
        runner = self._make_runner_obj()
        result = asyncio.run(runner.validate_event(event))
        assert isinstance(result, ValidatedPatch)
        assert isinstance(result.patch, object)
        assert isinstance(result.sandbox_result, SandboxValidationResult)

    def test_sandbox_valid_marks_patch_valid(self):
        event = _make_event()
        runner = self._make_runner_obj()
        result = asyncio.run(runner.validate_event(event))
        assert result.sandbox_result.status == ValidationStatus.VALID

    def test_sandbox_invalid_marks_not_safe(self):
        event = _make_event()
        mock = _make_runner(validate_out=INVALID_VALIDATE_JSON, validate_rc=1)
        runner = self._make_runner_obj(mock)
        result = asyncio.run(runner.validate_event(event))
        assert result.is_safe_to_apply is False

    def test_skipped_sandbox_is_safe_to_apply(self):
        def _not_found(cmd, cwd, timeout, env=None):
            raise FileNotFoundError
        runner = self._make_runner_obj(_not_found)
        event = _make_event()
        result = asyncio.run(runner.validate_event(event))
        assert result.is_safe_to_apply is True

    def test_report_contains_expected_keys(self):
        event = _make_event()
        runner = self._make_runner_obj()
        result = asyncio.run(runner.validate_event(event))
        report = result.report()
        assert "resource" in report
        assert "risk_level" in report
        assert "sandbox_status" in report
        assert "is_safe_to_apply" in report

    def test_batch_validate_returns_correct_count(self):
        events = [_make_event() for _ in range(4)]
        runner = self._make_runner_obj()
        results = asyncio.run(runner.validate_batch(events))
        assert len(results) == 4

    def test_quick_syntax_check(self):
        runner = self._make_runner_obj()
        result = asyncio.run(runner.quick_syntax_check(VALID_HCL))
        assert isinstance(result, SandboxValidationResult)

    def test_error_diagnostics_populate_validation_error(self):
        event = _make_event()
        mock = _make_runner(validate_out=INVALID_VALIDATE_JSON, validate_rc=1)
        runner = self._make_runner_obj(mock)
        result = asyncio.run(runner.validate_event(event))
        assert result.patch.validation_error is not None
        assert len(result.patch.validation_error) > 0


class TestMapStatus:
    def test_valid_maps_to_valid(self):
        from backend.remediation.models import ValidationStatus as PVS
        assert _map_status(ValidationStatus.VALID) == PVS.VALID

    def test_invalid_maps_to_invalid_syntax(self):
        from backend.remediation.models import ValidationStatus as PVS
        assert _map_status(ValidationStatus.INVALID) == PVS.INVALID_SYNTAX

    def test_skipped_maps_to_skipped(self):
        from backend.remediation.models import ValidationStatus as PVS
        assert _map_status(ValidationStatus.SKIPPED) == PVS.SKIPPED

    def test_timeout_maps_to_skipped(self):
        from backend.remediation.models import ValidationStatus as PVS
        assert _map_status(ValidationStatus.TIMEOUT) == PVS.SKIPPED
