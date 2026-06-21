"""Pydantic models for the Terraform Validation Sandbox."""

from __future__ import annotations

from datetime import datetime, timezone
from enum import Enum
from typing import Any

from pydantic import BaseModel, Field


class TerraformCommand(str, Enum):
    VALIDATE = "validate"
    FMT_CHECK = "fmt"
    INIT = "init"
    PLAN = "plan"


class DiagnosticSeverity(str, Enum):
    ERROR = "error"
    WARNING = "warning"
    INFO = "info"


class Diagnostic(BaseModel):
    """A single error or warning from `terraform validate -json`."""

    severity: DiagnosticSeverity
    summary: str
    detail: str = ""
    filename: str | None = None
    line: int | None = None
    column: int | None = None

    def is_error(self) -> bool:
        return self.severity == DiagnosticSeverity.ERROR


class CommandResult(BaseModel):
    """Raw output from a single terraform subprocess call."""

    command: TerraformCommand
    returncode: int
    stdout: str
    stderr: str
    elapsed_ms: float
    timed_out: bool = False

    @property
    def succeeded(self) -> bool:
        return self.returncode == 0 and not self.timed_out


class ValidationStatus(str, Enum):
    VALID = "valid"
    INVALID = "invalid"
    SKIPPED = "skipped"       # terraform binary not available
    TIMEOUT = "timeout"
    ERROR = "error"           # unexpected sandbox error


class SandboxValidationResult(BaseModel):
    """
    Aggregated result from running the full validation suite
    (init + validate + fmt-check) on an HCL patch.
    """

    hcl_snippet: str
    status: ValidationStatus
    is_valid: bool

    diagnostics: list[Diagnostic] = Field(default_factory=list)
    fmt_issues: bool = False
    fmt_diff: str = ""

    command_results: list[CommandResult] = Field(default_factory=list)
    total_elapsed_ms: float = 0.0
    validated_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))

    # Which terraform binary was used (version string or "not_found")
    terraform_version: str = "unknown"

    error_count: int = 0
    warning_count: int = 0

    def errors(self) -> list[Diagnostic]:
        return [d for d in self.diagnostics if d.is_error()]

    def warnings(self) -> list[Diagnostic]:
        return [d for d in self.diagnostics if not d.is_error()]

    def summary(self) -> dict[str, Any]:
        return {
            "status": self.status.value,
            "is_valid": self.is_valid,
            "error_count": self.error_count,
            "warning_count": self.warning_count,
            "fmt_issues": self.fmt_issues,
            "total_elapsed_ms": round(self.total_elapsed_ms, 1),
            "terraform_version": self.terraform_version,
        }
