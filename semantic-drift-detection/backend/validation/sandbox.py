"""
Terraform Validation Sandbox — Phase 7.

Writes HCL content to a temporary directory, runs terraform validate and
terraform fmt in an isolated subprocess, then parses the JSON output into
structured diagnostics.

Design
------
- subprocess_runner is injected so tests can mock Terraform without needing
  the binary installed.
- The sandbox creates a minimal stub provider config so terraform init
  can proceed without network access (using required_providers with
  version constraints only, no actual provider downloads).
- All temp files are deleted in __exit__ / cleanup().

Usage
-----
    from backend.validation.sandbox import TerraformSandbox

    async with TerraformSandbox() as sb:
        result = await sb.validate(hcl_patch)
        print(result.status, result.error_count)
"""

from __future__ import annotations

import asyncio
import json
import shutil
import subprocess
import tempfile
import time
from pathlib import Path
from typing import Any, Callable

from backend.utils.logger import get_logger
from backend.validation.models import (
    CommandResult,
    Diagnostic,
    DiagnosticSeverity,
    SandboxValidationResult,
    TerraformCommand,
    ValidationStatus,
)

logger = get_logger(__name__)

# Minimal provider stubs so `terraform init` works offline (source-only, no download)
_STUB_PROVIDERS_HCL = """\
terraform {
  required_providers {
    aws = {
      source  = "hashicorp/aws"
      version = ">= 4.0"
    }
    azurerm = {
      source  = "hashicorp/azurerm"
      version = ">= 3.0"
    }
    google = {
      source  = "hashicorp/google"
      version = ">= 4.0"
    }
  }
}
"""

# Timeout for each terraform subprocess call (seconds)
DEFAULT_TIMEOUT = 30


# ── Subprocess abstraction ────────────────────────────────────────────────────

SubprocessRunner = Callable[..., subprocess.CompletedProcess]


def _default_runner(
    cmd: list[str],
    cwd: str,
    timeout: int,
    env: dict | None,
) -> subprocess.CompletedProcess:
    return subprocess.run(
        cmd,
        cwd=cwd,
        capture_output=True,
        text=True,
        timeout=timeout,
        env=env,
    )


# ── Parser for terraform validate -json ──────────────────────────────────────

def _parse_validate_json(stdout: str) -> list[Diagnostic]:
    """Parse `terraform validate -json` output into Diagnostic objects."""
    if not stdout.strip():
        return []
    try:
        data = json.loads(stdout)
    except json.JSONDecodeError:
        return []

    diagnostics: list[Diagnostic] = []
    for raw in data.get("diagnostics", []):
        sev_str = raw.get("severity", "error").lower()
        sev = DiagnosticSeverity.ERROR if sev_str == "error" else DiagnosticSeverity.WARNING

        rng = raw.get("range") or {}
        start = rng.get("start") or {}

        diagnostics.append(
            Diagnostic(
                severity=sev,
                summary=raw.get("summary", ""),
                detail=raw.get("detail", ""),
                filename=rng.get("filename"),
                line=start.get("line"),
                column=start.get("column"),
            )
        )
    return diagnostics


def _parse_fmt_diff(stdout: str, returncode: int) -> tuple[bool, str]:
    """
    `terraform fmt -check -diff` exits 1 when files need reformatting.
    Returns (has_issues, diff_text).
    """
    has_issues = returncode != 0
    return has_issues, stdout.strip()


def _terraform_version(runner: SubprocessRunner, cwd: str) -> str:
    """Return the terraform version string or 'not_found'."""
    try:
        result = runner(["terraform", "version", "-json"], cwd=cwd, timeout=10, env=None)
        data = json.loads(result.stdout)
        return data.get("terraform_version", "unknown")
    except Exception:
        return "not_found"


# ── TerraformSandbox ──────────────────────────────────────────────────────────

class TerraformSandbox:
    """
    Async context manager that spins up a temp workspace, runs terraform
    validate + fmt-check on arbitrary HCL, and tears down on exit.

    Parameters
    ----------
    timeout : int
        Per-command subprocess timeout in seconds.
    run_init : bool
        If True, run `terraform init -backend=false` before validate.
        Set False for fast unit tests.
    subprocess_runner : SubprocessRunner | None
        Inject a mock runner for tests.
    """

    def __init__(
        self,
        timeout: int = DEFAULT_TIMEOUT,
        run_init: bool = True,
        subprocess_runner: SubprocessRunner | None = None,
    ) -> None:
        self.timeout = timeout
        self.run_init = run_init
        self._runner = subprocess_runner or _default_runner
        self._workdir: Path | None = None

    # ── Context manager ───────────────────────────────────────────────────────

    async def __aenter__(self) -> "TerraformSandbox":
        self._workdir = Path(tempfile.mkdtemp(prefix="tf_sandbox_"))
        logger.debug("sandbox_created", workdir=str(self._workdir))
        return self

    async def __aexit__(self, *_: Any) -> None:
        self.cleanup()

    def cleanup(self) -> None:
        if self._workdir and self._workdir.exists():
            shutil.rmtree(self._workdir, ignore_errors=True)
            logger.debug("sandbox_cleaned", workdir=str(self._workdir))
        self._workdir = None

    # ── Public API ────────────────────────────────────────────────────────────

    async def validate(self, hcl: str) -> SandboxValidationResult:
        """
        Run the full validation suite on `hcl`:
        1. Write hcl + stub providers to workdir
        2. terraform init -backend=false (if run_init=True)
        3. terraform validate -json
        4. terraform fmt -check -diff
        """
        if self._workdir is None:
            raise RuntimeError("Use TerraformSandbox as an async context manager.")

        hcl = hcl.strip()
        workdir = str(self._workdir)
        t_total_start = time.monotonic()

        # Write files
        (self._workdir / "main.tf").write_text(hcl, encoding="utf-8")
        (self._workdir / "providers.tf").write_text(_STUB_PROVIDERS_HCL, encoding="utf-8")

        # Detect terraform
        tf_version = await asyncio.get_event_loop().run_in_executor(
            None, lambda: _terraform_version(self._runner, workdir)
        )
        if tf_version == "not_found":
            return SandboxValidationResult(
                hcl_snippet=hcl[:500],
                status=ValidationStatus.SKIPPED,
                is_valid=False,
                terraform_version="not_found",
                total_elapsed_ms=0.0,
            )

        command_results: list[CommandResult] = []
        diagnostics: list[Diagnostic] = []
        fmt_issues = False
        fmt_diff = ""

        # 1. terraform init
        if self.run_init:
            init_result = await self._run_cmd(
                ["terraform", "init", "-backend=false", "-no-color"],
                workdir,
            )
            command_results.append(init_result)
            if not init_result.succeeded:
                return self._build_result(
                    hcl, tf_version, command_results,
                    diagnostics=[Diagnostic(
                        severity=DiagnosticSeverity.ERROR,
                        summary="terraform init failed",
                        detail=init_result.stderr or init_result.stdout,
                    )],
                    fmt_issues=False,
                    fmt_diff="",
                    t_start=t_total_start,
                    timed_out=init_result.timed_out,
                )

        # 2. terraform validate -json
        val_result = await self._run_cmd(
            ["terraform", "validate", "-json", "-no-color"],
            workdir,
        )
        command_results.append(val_result)

        if val_result.timed_out:
            return self._build_result(
                hcl, tf_version, command_results,
                diagnostics=[], fmt_issues=False, fmt_diff="",
                t_start=t_total_start, timed_out=True,
            )

        diagnostics = _parse_validate_json(val_result.stdout)

        # 3. terraform fmt -check -diff
        fmt_result = await self._run_cmd(
            ["terraform", "fmt", "-check", "-diff", "-no-color"],
            workdir,
        )
        command_results.append(fmt_result)
        fmt_issues, fmt_diff = _parse_fmt_diff(fmt_result.stdout, fmt_result.returncode)

        return self._build_result(
            hcl, tf_version, command_results,
            diagnostics=diagnostics,
            fmt_issues=fmt_issues,
            fmt_diff=fmt_diff,
            t_start=t_total_start,
            timed_out=False,
        )

    # ── Internal ──────────────────────────────────────────────────────────────

    async def _run_cmd(self, cmd: list[str], cwd: str) -> CommandResult:
        t_start = time.monotonic()
        timed_out = False
        try:
            completed = await asyncio.get_event_loop().run_in_executor(
                None,
                lambda: self._runner(cmd, cwd=cwd, timeout=self.timeout, env=None),
            )
            returncode = completed.returncode
            stdout = completed.stdout or ""
            stderr = completed.stderr or ""
        except subprocess.TimeoutExpired:
            timed_out = True
            returncode = -1
            stdout = ""
            stderr = f"Command timed out after {self.timeout}s"
        except FileNotFoundError:
            # terraform not on PATH
            returncode = 127
            stdout = ""
            stderr = "terraform: command not found"
        except Exception as exc:
            returncode = -2
            stdout = ""
            stderr = str(exc)

        elapsed_ms = (time.monotonic() - t_start) * 1000
        command = TerraformCommand.VALIDATE
        if "init" in cmd:
            command = TerraformCommand.INIT
        elif "fmt" in cmd:
            command = TerraformCommand.FMT_CHECK

        return CommandResult(
            command=command,
            returncode=returncode,
            stdout=stdout,
            stderr=stderr,
            elapsed_ms=round(elapsed_ms, 1),
            timed_out=timed_out,
        )

    def _build_result(
        self,
        hcl: str,
        tf_version: str,
        command_results: list[CommandResult],
        diagnostics: list[Diagnostic],
        fmt_issues: bool,
        fmt_diff: str,
        t_start: float,
        timed_out: bool,
    ) -> SandboxValidationResult:
        total_ms = (time.monotonic() - t_start) * 1000
        errors = [d for d in diagnostics if d.is_error()]
        warnings = [d for d in diagnostics if not d.is_error()]

        if timed_out:
            status = ValidationStatus.TIMEOUT
            is_valid = False
        elif any(r.returncode == 127 for r in command_results):
            status = ValidationStatus.SKIPPED
            is_valid = False
        elif errors:
            status = ValidationStatus.INVALID
            is_valid = False
        else:
            status = ValidationStatus.VALID
            is_valid = True

        logger.info(
            "sandbox_validation_done",
            status=status.value,
            errors=len(errors),
            warnings=len(warnings),
            fmt_issues=fmt_issues,
            elapsed_ms=round(total_ms, 1),
        )

        return SandboxValidationResult(
            hcl_snippet=hcl[:500],
            status=status,
            is_valid=is_valid,
            diagnostics=diagnostics,
            fmt_issues=fmt_issues,
            fmt_diff=fmt_diff,
            command_results=command_results,
            total_elapsed_ms=round(total_ms, 1),
            terraform_version=tf_version,
            error_count=len(errors),
            warning_count=len(warnings),
        )


# ── Standalone validate helper ────────────────────────────────────────────────

async def validate_hcl_patch(
    hcl: str,
    timeout: int = DEFAULT_TIMEOUT,
    run_init: bool = True,
    subprocess_runner: SubprocessRunner | None = None,
) -> SandboxValidationResult:
    """
    One-shot async function: spin up a sandbox, validate, and return.
    Suitable for use in the FastAPI endpoint without managing context manually.
    """
    async with TerraformSandbox(
        timeout=timeout,
        run_init=run_init,
        subprocess_runner=subprocess_runner,
    ) as sb:
        return await sb.validate(hcl)
