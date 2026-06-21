"""
Terraform state acquisition layer.

Parses .tf config files, terraform.tfstate JSON, and terraform plan -json
output into normalized ParsedResource objects, then diffs them to produce
TerraformDriftEvent instances for downstream analysis.
"""

import json
import re
import uuid
from pathlib import Path
from typing import Any

import hcl2

from backend.drift_detection.models import (
    ChangeType,
    ParsedResource,
    Provider,
    TerraformDriftEvent,
)
from backend.utils.logger import get_logger

logger = get_logger(__name__)

# ── Attribute → ChangeType heuristic mapping ──────────────────────────────────
_CHANGE_TYPE_HINTS: list[tuple[re.Pattern[str], ChangeType]] = [
    (re.compile(r"public|acl|block_public", re.I), ChangeType.SECURITY),
    (re.compile(r"ingress|egress|cidr|port|sg|security_group", re.I), ChangeType.NETWORK),
    (re.compile(r"iam|role|policy|permission|assume", re.I), ChangeType.IAM),
    (re.compile(r"encrypt|kms|key|ssl|tls|certificate", re.I), ChangeType.ENCRYPTION),
    (re.compile(r"log|audit|trail|monitor|metric", re.I), ChangeType.LOGGING),
    (re.compile(r"instance_type|size|count|capacity|scaling", re.I), ChangeType.SCALING),
    (re.compile(r"tag|label|annotation", re.I), ChangeType.CONFIGURATION),
]

_PROVIDER_PREFIXES: dict[str, Provider] = {
    "aws_": Provider.AWS,
    "azurerm_": Provider.AZURE,
    "google_": Provider.GCP,
}


def _infer_provider(resource_type: str) -> Provider:
    for prefix, provider in _PROVIDER_PREFIXES.items():
        if resource_type.startswith(prefix):
            return provider
    return Provider.UNKNOWN


def _infer_change_type(field: str) -> ChangeType:
    for pattern, change_type in _CHANGE_TYPE_HINTS:
        if pattern.search(field):
            return change_type
    return ChangeType.UNKNOWN


def _flatten(obj: Any, prefix: str = "") -> dict[str, Any]:
    """Recursively flatten nested dicts/lists into dot-separated keys."""
    items: dict[str, Any] = {}
    if isinstance(obj, dict):
        for k, v in obj.items():
            new_key = f"{prefix}.{k}" if prefix else k
            if isinstance(v, (dict, list)):
                items.update(_flatten(v, new_key))
            else:
                items[new_key] = v
    elif isinstance(obj, list):
        for i, v in enumerate(obj):
            new_key = f"{prefix}.{i}" if prefix else str(i)
            if isinstance(v, (dict, list)):
                items.update(_flatten(v, new_key))
            else:
                items[new_key] = v
    else:
        items[prefix] = obj
    return items


# ── TFConfigParser ────────────────────────────────────────────────────────────

class TFConfigParser:
    """
    Parses Terraform .tf source files using python-hcl2.

    Handles single files or entire directories of .tf files and returns
    a list of normalized ParsedResource objects.
    """

    def parse_file(self, path: str | Path) -> list[ParsedResource]:
        path = Path(path)
        with path.open("r", encoding="utf-8") as fh:
            try:
                data = hcl2.load(fh)
            except Exception as exc:
                logger.error("hcl2_parse_failed", file=str(path), error=str(exc))
                return []
        return self._extract_resources(data, str(path))

    def parse_directory(self, directory: str | Path) -> list[ParsedResource]:
        resources: list[ParsedResource] = []
        for tf_file in sorted(Path(directory).glob("*.tf")):
            resources.extend(self.parse_file(tf_file))
        return resources

    def _extract_resources(
        self, data: dict[str, Any], source: str
    ) -> list[ParsedResource]:
        resources: list[ParsedResource] = []
        for resource_block in data.get("resource", []):
            for rtype_raw, instances in resource_block.items():
                rtype = rtype_raw.strip('"')
                for rname_raw, attrs_list in instances.items():
                    rname = rname_raw.strip('"')
                    attrs = attrs_list[0] if isinstance(attrs_list, list) else attrs_list
                    resources.append(
                        ParsedResource(
                            resource_type=rtype,
                            resource_name=rname,
                            address=f"{rtype}.{rname}",
                            attributes=attrs,
                            raw_hcl=f'resource "{rtype}" "{rname}" {{ ... }}',
                            provider=_infer_provider(rtype),
                        )
                    )
        logger.info("tf_config_parsed", source=source, count=len(resources))
        return resources


# ── TFStateParser ─────────────────────────────────────────────────────────────

class TFStateParser:
    """
    Parses terraform.tfstate JSON files.

    Extracts the current live attributes of every managed resource instance.
    """

    def parse_file(self, path: str | Path) -> list[ParsedResource]:
        path = Path(path)
        try:
            raw = json.loads(path.read_text(encoding="utf-8"))
        except Exception as exc:
            logger.error("state_parse_failed", file=str(path), error=str(exc))
            return []
        return self._extract_resources(raw)

    def parse_string(self, content: str) -> list[ParsedResource]:
        try:
            raw = json.loads(content)
        except json.JSONDecodeError as exc:
            logger.error("state_parse_string_failed", error=str(exc))
            return []
        return self._extract_resources(raw)

    def _extract_resources(self, state: dict[str, Any]) -> list[ParsedResource]:
        resources: list[ParsedResource] = []
        for res in state.get("resources", []):
            rtype: str = res.get("type", "")
            rname: str = res.get("name", "")
            for instance in res.get("instances", []):
                attrs: dict[str, Any] = instance.get("attributes", {})
                resources.append(
                    ParsedResource(
                        resource_type=rtype,
                        resource_name=rname,
                        address=f"{rtype}.{rname}",
                        attributes=attrs,
                        provider=_infer_provider(rtype),
                    )
                )
        logger.info("tf_state_parsed", count=len(resources))
        return resources


# ── TFPlanParser ──────────────────────────────────────────────────────────────

class TFPlanParser:
    """
    Parses `terraform plan -json` machine-readable output.

    Extracts resource_changes and translates them into (before, after) attribute
    pairs that the DriftExtractor can diff.
    """

    def parse_file(self, path: str | Path) -> list[dict[str, Any]]:
        path = Path(path)
        changes: list[dict[str, Any]] = []
        try:
            for line in path.read_text(encoding="utf-8").splitlines():
                line = line.strip()
                if not line:
                    continue
                obj = json.loads(line)
                changes.extend(self._extract_changes(obj))
        except Exception as exc:
            logger.error("plan_parse_failed", file=str(path), error=str(exc))
        return changes

    def parse_string(self, content: str) -> list[dict[str, Any]]:
        changes: list[dict[str, Any]] = []
        for line in content.splitlines():
            line = line.strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
                changes.extend(self._extract_changes(obj))
            except json.JSONDecodeError:
                continue
        return changes

    def _extract_changes(self, obj: dict[str, Any]) -> list[dict[str, Any]]:
        results: list[dict[str, Any]] = []
        # Terraform plan -json emits a "resource_drift" or "resource_changes" key
        for key in ("resource_changes", "resource_drift"):
            for change in obj.get(key, []):
                address: str = change.get("address", "")
                rtype: str = change.get("type", "")
                actions: list[str] = change.get("change", {}).get("actions", [])
                before: dict[str, Any] = change.get("change", {}).get("before") or {}
                after: dict[str, Any] = change.get("change", {}).get("after") or {}
                if "no-op" in actions:
                    continue
                results.append(
                    {
                        "address": address,
                        "resource_type": rtype,
                        "actions": actions,
                        "before": before,
                        "after": after,
                        "provider": _infer_provider(rtype),
                    }
                )
        return results


# ── DriftExtractor ────────────────────────────────────────────────────────────

class DriftExtractor:
    """
    Compares declared config (ParsedResource list) against live state
    (ParsedResource list) to produce TerraformDriftEvent instances.

    Also accepts plan output directly from TFPlanParser.
    """

    def extract_from_config_and_state(
        self,
        declared: list[ParsedResource],
        live: list[ParsedResource],
        environment: str = "unknown",
    ) -> list[TerraformDriftEvent]:
        """Diff declared config vs live state attribute by attribute."""
        live_index = {r.address: r for r in live}
        events: list[TerraformDriftEvent] = []

        for decl in declared:
            live_res = live_index.get(decl.address)
            if live_res is None:
                continue  # resource not yet deployed — not drift

            decl_flat = _flatten(decl.attributes)
            live_flat = _flatten(live_res.attributes)

            all_keys = set(decl_flat) | set(live_flat)
            for field in all_keys:
                decl_val = decl_flat.get(field)
                live_val = live_flat.get(field)
                if decl_val == live_val:
                    continue
                # Values differ → drift detected
                events.append(
                    TerraformDriftEvent(
                        id=f"drift-{uuid.uuid4().hex[:8]}",
                        resource=decl.address,
                        resource_type=decl.resource_type,
                        field=field,
                        before=decl_val,
                        after=live_val,
                        change_type=_infer_change_type(field),
                        provider=decl.provider,
                        environment=environment,
                        original_block=decl.raw_hcl,
                        drifted_block=live_res.raw_hcl,
                    )
                )

        logger.info("drift_extraction_complete", event_count=len(events))
        return events

    def extract_from_plan(
        self,
        plan_changes: list[dict[str, Any]],
        environment: str = "unknown",
    ) -> list[TerraformDriftEvent]:
        """Convert TFPlanParser output into TerraformDriftEvent list."""
        events: list[TerraformDriftEvent] = []

        for change in plan_changes:
            address: str = change["address"]
            rtype: str = change["resource_type"]
            provider = change["provider"]
            before_flat = _flatten(change["before"])
            after_flat = _flatten(change["after"])

            all_keys = set(before_flat) | set(after_flat)
            for field in all_keys:
                b_val = before_flat.get(field)
                a_val = after_flat.get(field)
                if b_val == a_val:
                    continue
                events.append(
                    TerraformDriftEvent(
                        id=f"drift-{uuid.uuid4().hex[:8]}",
                        resource=address,
                        resource_type=rtype,
                        field=field,
                        before=b_val,
                        after=a_val,
                        change_type=_infer_change_type(field),
                        provider=provider,
                        environment=environment,
                    )
                )

        logger.info("plan_drift_extraction_complete", event_count=len(events))
        return events
