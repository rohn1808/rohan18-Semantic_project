"""
Grounding KB builder — parses KICS, Checkov, and tfsec/Trivy into one
unified policy knowledge base (the label authority).

Severity authority : KICS (clean metadata.json) + tfsec/Trivy (Rego METADATA)
Coverage / rationale: Checkov (no OSS severity) + tfsec remediation text

Usage
-----
    python -m backend.grounding.build_kb            # uses default paths
    python -m backend.grounding.build_kb --provider aws --sources <dir> --out <dir>
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

from backend.drift_detection.models import Provider
from backend.grounding.models import (
    GroundingKB,
    PolicyRecord,
    PolicySource,
    normalize_severity,
)
from backend.utils.logger import get_logger

logger = get_logger(__name__)

# Repo root = four levels up from this file: backend/grounding/build_kb.py → project root
_REPO_ROOT = Path(__file__).resolve().parents[3]

_RESOURCE_RE = re.compile(r'resource\s+"([a-z0-9_]+)"', re.IGNORECASE)
_PROVIDER_MAP = {"aws": Provider.AWS, "azure": Provider.AZURE, "gcp": Provider.GCP}


def _provider_enum(raw: str) -> Provider:
    return _PROVIDER_MAP.get((raw or "").lower(), Provider.UNKNOWN)


def _to_float(v) -> float | None:
    try:
        return float(v)
    except (TypeError, ValueError):
        return None


def _rel(path: Path, repo_root: Path) -> str:
    try:
        return str(path.relative_to(repo_root))
    except ValueError:
        return str(path)


def _resource_types_from_tf(test_dir: Path) -> list[str]:
    """Extract terraform resource types from a directory of .tf fixtures."""
    types: set[str] = set()
    if not test_dir.exists():
        return []
    for tf in test_dir.glob("*.tf"):
        try:
            txt = tf.read_text(encoding="utf-8", errors="ignore")
        except OSError:
            continue
        types.update(_RESOURCE_RE.findall(txt))
    return sorted(types)


# ── KICS parser (severity authority) ────────────────────────────────────────────

def parse_kics(kics_root: Path, provider: str, repo_root: Path) -> list[PolicyRecord]:
    records: list[PolicyRecord] = []
    qroot = kics_root / "assets" / "queries" / "terraform" / provider
    if not qroot.exists():
        logger.warning("kics_provider_dir_missing", path=str(qroot))
        return records

    for meta_path in sorted(qroot.glob("*/metadata.json")):
        try:
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            continue
        qdir = meta_path.parent
        test_dir = qdir / "test"
        pos = sorted(_rel(p, repo_root) for p in test_dir.glob("positive*.tf")) if test_dir.exists() else []
        neg = sorted(_rel(p, repo_root) for p in test_dir.glob("negative*.tf")) if test_dir.exists() else []
        sev_raw = meta.get("severity", "")
        source_id = meta.get("id", qdir.name)
        records.append(
            PolicyRecord(
                policy_uid=f"kics:{source_id[:8]}",
                source=PolicySource.KICS,
                source_id=source_id,
                title=meta.get("queryName", qdir.name),
                severity=normalize_severity(sev_raw),
                severity_raw=str(sev_raw),
                category=meta.get("category", ""),
                provider=_provider_enum(meta.get("cloudProvider", provider)),
                resource_types=_resource_types_from_tf(test_dir),
                description=meta.get("descriptionText", ""),
                cwe=str(meta.get("cwe", "")),
                risk_score=_to_float(meta.get("riskScore")),
                reference_url=meta.get("descriptionUrl", ""),
                example_violating=pos,
                example_compliant=neg,
                source_path=_rel(qdir, repo_root),
            )
        )
    logger.info("kics_parsed", provider=provider, count=len(records))
    return records


# ── Checkov parser (coverage / rationale; no OSS severity) ───────────────────────

_CKV_ID = re.compile(r'\bid\s*=\s*["\'](CKV[0-9A-Z_]+)["\']')
_CKV_NAME = re.compile(r'\bname\s*=\s*["\'](.+?)["\']')
_CKV_RES = re.compile(r'supported_resources\s*=\s*[\[\(]([^\]\)]*)[\]\)]', re.DOTALL)
_CKV_CAT = re.compile(r'CheckCategories\.([A-Z_]+)')
_STR_ITEM = re.compile(r'["\']([a-z0-9_]+)["\']')
_DOCSTRING = re.compile(r'"""(.*?)"""', re.DOTALL)


def parse_checkov(checkov_root: Path, provider: str, repo_root: Path) -> list[PolicyRecord]:
    records: list[PolicyRecord] = []
    checks_dir = checkov_root / "checkov" / "terraform" / "checks"
    if not checks_dir.exists():
        logger.warning("checkov_dir_missing", path=str(checks_dir))
        return records

    prov_token = provider.upper()  # AWS / AZURE / GCP → matches CKV_AWS_ etc.
    for py in checks_dir.rglob("*.py"):
        if py.name == "__init__.py":
            continue
        try:
            txt = py.read_text(encoding="utf-8", errors="ignore")
        except OSError:
            continue
        mid = _CKV_ID.search(txt)
        if not mid:
            continue
        cid = mid.group(1)
        path_norm = str(py).replace("\\", "/")
        if prov_token not in cid and f"/{provider}/" not in path_norm.lower():
            continue
        name_m = _CKV_NAME.search(txt)
        res_m = _CKV_RES.search(txt)
        res_types = [r for r in _STR_ITEM.findall(res_m.group(1)) if "_" in r] if res_m else []
        doc_m = _DOCSTRING.search(txt)
        rationale = " ".join(doc_m.group(1).split()) if doc_m else ""
        records.append(
            PolicyRecord(
                policy_uid=f"checkov:{cid}",
                source=PolicySource.CHECKOV,
                source_id=cid,
                title=name_m.group(1) if name_m else cid,
                severity=None,
                severity_raw="",
                category=", ".join(dict.fromkeys(_CKV_CAT.findall(txt))),
                provider=_provider_enum(provider),
                resource_types=sorted(set(res_types)),
                description=rationale,
                source_path=_rel(py, repo_root),
            )
        )
    logger.info("checkov_parsed", provider=provider, count=len(records))
    return records


# ── tfsec / Trivy parser (severity + remediation) ────────────────────────────────

def _parse_rego_metadata(txt: str) -> dict | None:
    """Extract and YAML-parse the `# METADATA` comment block from a Rego file."""
    import yaml

    lines = txt.splitlines()
    start = next((i for i, ln in enumerate(lines) if ln.strip() == "# METADATA"), None)
    if start is None:
        return None
    body: list[str] = []
    for ln in lines[start + 1:]:
        if ln.lstrip().startswith("#"):
            stripped = ln.lstrip()[1:]           # drop the leading '#'
            body.append(stripped[1:] if stripped.startswith(" ") else stripped)
        else:
            break
    try:
        data = yaml.safe_load("\n".join(body))
        return data if isinstance(data, dict) else None
    except yaml.YAMLError:
        return None


def _avd_from_aliases(custom: dict) -> str:
    for a in custom.get("aliases", []) or []:
        if isinstance(a, str) and a.upper().startswith("AVD-"):
            return a
    return ""


def _first_related(meta: dict) -> str:
    rr = meta.get("related_resources")
    if isinstance(rr, list) and rr:
        first = rr[0]
        if isinstance(first, str):
            return first
        if isinstance(first, dict):
            return first.get("ref", "")
    return ""


def parse_tfsec(trivy_root: Path, provider: str, repo_root: Path) -> list[PolicyRecord]:
    records: list[PolicyRecord] = []
    checks_dir = trivy_root / "checks"
    if not checks_dir.exists():
        logger.warning("trivy_checks_dir_missing", path=str(checks_dir))
        return records

    for rego in checks_dir.rglob("*.rego"):
        if rego.name.endswith("_test.rego"):
            continue
        if f"/{provider}/" not in str(rego).replace("\\", "/").lower():
            continue
        try:
            txt = rego.read_text(encoding="utf-8", errors="ignore")
        except OSError:
            continue
        meta = _parse_rego_metadata(txt)
        if not meta:
            continue
        custom = meta.get("custom", {}) or {}
        avd = custom.get("avd_id") or _avd_from_aliases(custom) or custom.get("id") or custom.get("long_id") or ""
        if not avd:
            continue
        sev_raw = str(custom.get("severity", ""))
        remediation = custom.get("recommended_action") or custom.get("recommended_actions") or ""
        records.append(
            PolicyRecord(
                policy_uid=f"tfsec:{avd}",
                source=PolicySource.TFSEC,
                source_id=str(avd),
                title=str(meta.get("title", avd)),
                severity=normalize_severity(sev_raw),
                severity_raw=sev_raw,
                category=str(custom.get("service", "")),
                provider=_provider_enum(provider),
                resource_types=[],
                description=str(meta.get("description", "")).strip(),
                remediation=str(remediation).strip(),
                reference_url=_first_related(meta),
                source_path=_rel(rego, repo_root),
            )
        )
    logger.info("tfsec_parsed", provider=provider, count=len(records))
    return records


# ── Builder ──────────────────────────────────────────────────────────────────────

def build_kb(sources_dir: Path, provider: str, repo_root: Path) -> GroundingKB:
    """Parse all three sources for one provider into a unified GroundingKB."""
    records: list[PolicyRecord] = []
    records += parse_kics(sources_dir / "kics", provider, repo_root)
    records += parse_checkov(sources_dir / "checkov", provider, repo_root)
    records += parse_tfsec(sources_dir / "trivy-checks", provider, repo_root)
    kb = GroundingKB(providers=[provider], records=records)
    logger.info(
        "kb_built",
        total=len(records),
        by_source=kb.by_source(),
        by_severity=kb.by_severity(),
        severity_labelled=kb.severity_labelled_count(),
    )
    return kb


# ── Writers ────────────────────────────────────────────────────────────────────

def write_json(kb: GroundingKB, out_dir: Path) -> Path:
    out = out_dir / "grounding_kb.json"
    out.write_text(kb.model_dump_json(indent=2), encoding="utf-8")
    return out


def write_resource_index(kb: GroundingKB, out_dir: Path) -> Path:
    out = out_dir / "resource_severity_index.json"
    out.write_text(json.dumps(kb.resource_index(), indent=2), encoding="utf-8")
    return out


def write_summary_xlsx(kb: GroundingKB, out_dir: Path) -> Path:
    from openpyxl import Workbook
    from openpyxl.styles import Alignment, Font, PatternFill
    from openpyxl.utils import get_column_letter

    wb = Workbook()
    hf = PatternFill("solid", fgColor="1F3864")
    hfont = Font(name="Arial", bold=True, color="FFFFFF", size=11)

    # Overview
    ov = wb.active
    ov.title = "Overview"
    ov.append(["Grounding Knowledge Base — Overview"])
    ov["A1"].font = Font(name="Arial", bold=True, size=13)
    ov.append([])
    ov.append(["Total policies", len(kb.records)])
    ov.append(["Severity-labelled", kb.severity_labelled_count()])
    ov.append([])
    for title, d in (("By source", kb.by_source()), ("By severity", kb.by_severity())):
        ov.append([title, "Count"])
        r = ov.max_row
        for c in (1, 2):
            ov.cell(row=r, column=c).font = hfont
            ov.cell(row=r, column=c).fill = hf
        for k, v in sorted(d.items(), key=lambda x: -x[1]):
            ov.append([k, v])
        ov.append([])
    for row in ov.iter_rows():
        for cell in row:
            if cell.font.name != "Arial":
                cell.font = Font(name="Arial", size=10)
    ov.column_dimensions["A"].width = 22
    ov.column_dimensions["B"].width = 12

    # Policies
    ws = wb.create_sheet("Policies")
    headers = ["Policy UID", "Source", "Source ID", "Title", "Severity", "Severity (raw)",
               "Category", "Provider", "Resource Types", "CWE", "Risk", "Description",
               "Remediation", "# Violating", "# Compliant", "Reference URL"]
    ws.append(headers)
    for c in range(1, len(headers) + 1):
        ws.cell(row=1, column=c).fill = hf
        ws.cell(row=1, column=c).font = hfont
        ws.cell(row=1, column=c).alignment = Alignment(horizontal="center", vertical="center")
    for r in sorted(kb.records, key=lambda x: (x.source.value, x.source_id)):
        ws.append([
            r.policy_uid, r.source.value, r.source_id, r.title,
            r.severity.value if r.severity else "", r.severity_raw, r.category,
            r.provider.value, ", ".join(r.resource_types), r.cwe,
            r.risk_score if r.risk_score is not None else "",
            r.description[:500], r.remediation[:300],
            len(r.example_violating), len(r.example_compliant), r.reference_url,
        ])
    for row in ws.iter_rows(min_row=2):
        for cell in row:
            cell.font = Font(name="Arial", size=9)
            cell.alignment = Alignment(vertical="top", wrap_text=cell.column in (4, 12, 13))
    widths = [16, 9, 16, 40, 10, 12, 22, 9, 34, 8, 6, 60, 45, 10, 10, 46]
    for i, w in enumerate(widths, 1):
        ws.column_dimensions[get_column_letter(i)].width = w
    ws.freeze_panes = "A2"
    ws.auto_filter.ref = f"A1:{get_column_letter(len(headers))}{ws.max_row}"

    out = out_dir / "grounding_kb_summary.xlsx"
    wb.save(out)
    return out


# ── CLI ──────────────────────────────────────────────────────────────────────────

def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Build the grounding / label-authority KB")
    parser.add_argument("--provider", default="aws", choices=["aws", "azure", "gcp"])
    parser.add_argument("--sources", default=str(_REPO_ROOT / "datasource" / "policy_sources"))
    parser.add_argument("--repo-root", default=str(_REPO_ROOT))
    parser.add_argument("--out", default=str(Path(__file__).resolve().parent / "kb"))
    args = parser.parse_args(argv)

    sources_dir = Path(args.sources)
    repo_root = Path(args.repo_root)
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    kb = build_kb(sources_dir, args.provider, repo_root)
    paths = {
        "json": write_json(kb, out_dir),
        "resource_index": write_resource_index(kb, out_dir),
        "summary_xlsx": write_summary_xlsx(kb, out_dir),
    }

    idx = kb.resource_index()
    print("\n" + "=" * 62)
    print(f"  GROUNDING KB BUILT — provider: {args.provider}")
    print("=" * 62)
    print(f"  Total policies      : {len(kb.records)}")
    print(f"  Severity-labelled   : {kb.severity_labelled_count()}")
    print(f"  By source           : {kb.by_source()}")
    print(f"  By severity         : {kb.by_severity()}")
    print(f"  Distinct resources  : {len(idx)}")
    print("  Outputs:")
    for k, v in paths.items():
        print(f"    {k:<15} {v}")
    print("=" * 62 + "\n")


if __name__ == "__main__":
    main()
