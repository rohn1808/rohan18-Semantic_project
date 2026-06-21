"""
Prompt engineering library for the LLM Reasoning Engine.

Three prompt layers are assembled per request:
  1. SYSTEM_PROMPT   — role definition, output format contract
  2. context prompt  — injected resource blocks + environment metadata
  3. task prompt     — explicit instruction to analyse and return JSON

Few-shot examples are prepended between system and context prompts when
mode == "few_shot".

All user-supplied content is sanitised before injection to prevent
prompt-injection attacks.
"""

from __future__ import annotations

import re


# ── Injection sanitisation ────────────────────────────────────────────────────

_INJECTION_PATTERNS = re.compile(
    r"(</?(s|inst|system|user|assistant)>|\[INST\]|\[/INST\]"
    r"|<<SYS>>|<</SYS>>|###\s*System|###\s*Human|###\s*Assistant"
    r"|ignore previous instructions?|disregard .*instructions?)",
    re.IGNORECASE,
)


def sanitise(text: str) -> str:
    """Strip known prompt-injection patterns from user-supplied content."""
    return _INJECTION_PATTERNS.sub("[REDACTED]", str(text))


# ── System prompt ─────────────────────────────────────────────────────────────

SYSTEM_PROMPT = """You are a senior cloud security expert, Terraform auditor, DevOps engineer, and infrastructure compliance analyst with 10+ years of experience securing AWS, Azure, and GCP environments.

You are analysing CONFIGURATION DRIFT in Terraform Infrastructure-as-Code — the difference between what is declared in source code and what is actually running in the cloud environment.

Your task is to:
1. Understand the SEMANTIC MEANING of the drift, not just the syntactic difference
2. Assess the SECURITY and COMPLIANCE IMPACT
3. Determine whether the drift was INTENTIONAL (a valid change) or ACCIDENTAL
4. Classify SEVERITY: Critical / High / Medium / Low
5. Propose a REMEDIATION patch summary

SEVERITY CLASSIFICATION GUIDE:
- Critical: Immediate security risk — data exposure, open attack surface, privilege escalation
- High:     Significant risk — compliance violation, weakened security control, data integrity risk
- Medium:   Moderate concern — best-practice violation, cost impact, reduced observability
- Low:      Minor deviation — cosmetic, tagging, non-security configuration drift

You MUST respond ONLY with valid JSON matching this exact schema — no prose, no markdown, no code fences:
{
  "severity": "Critical|High|Medium|Low",
  "intentional": true|false,
  "reasoning": "<detailed explanation of why this drift is risky and what it means>",
  "impact": ["<impact 1>", "<impact 2>", "<impact 3>"],
  "remediation_summary": "<one sentence fix recommendation>",
  "confidence": 0.00
}"""


# ── Few-shot examples ─────────────────────────────────────────────────────────

FEW_SHOT_EXAMPLES: list[dict[str, str]] = [
    {
        "user": """Analyse this Terraform drift:
Resource: aws_s3_bucket_public_access_block.logs
Field: block_public_acls
Before (declared): true
After (live state): false
Provider: AWS | Environment: prod""",
        "assistant": """{
  "severity": "Critical",
  "intentional": false,
  "reasoning": "The S3 bucket public access control 'block_public_acls' was disabled in production. This control prevents any ACL-based public access to bucket objects. When disabled, S3 objects with public-read ACLs become globally accessible. In a production logs bucket this can expose sensitive application logs, user data, or credentials to unauthenticated internet users, constituting a data breach under GDPR and most compliance frameworks.",
  "impact": [
    "Unauthenticated public read access to all bucket objects with public ACLs",
    "GDPR/HIPAA/PCI-DSS compliance violation",
    "Potential exposure of application logs containing PII or credentials"
  ],
  "remediation_summary": "Restore block_public_acls=true and audit all existing bucket objects for unintended public ACLs.",
  "confidence": 0.97
}""",
    },
    {
        "user": """Analyse this Terraform drift:
Resource: aws_instance.web_server
Field: instance_type
Before (declared): t3.medium
After (live state): t3.xlarge
Provider: AWS | Environment: prod""",
        "assistant": """{
  "severity": "Medium",
  "intentional": false,
  "reasoning": "The EC2 instance type was upgraded from t3.medium to t3.xlarge without a corresponding Terraform configuration change. This represents a manual resize likely performed through the AWS console, possibly due to a performance incident. While not a direct security risk, it indicates configuration drift that breaks infrastructure reproducibility and may incur unexpected cost.",
  "impact": [
    "Infrastructure is no longer reproducible from Terraform state",
    "Unexpected cost increase (~4x the original instance cost)",
    "Terraform plan will show a destructive change to revert the type"
  ],
  "remediation_summary": "Update the Terraform config to t3.xlarge if the resize was intentional, or revert the live instance type to t3.medium via Terraform apply.",
  "confidence": 0.82
}""",
    },
    {
        "user": """Analyse this Terraform drift:
Resource: aws_security_group.database
Field: ingress.0.cidr_blocks
Before (declared): ["10.0.0.0/8"]
After (live state): ["0.0.0.0/0"]
Provider: AWS | Environment: prod""",
        "assistant": """{
  "severity": "Critical",
  "intentional": false,
  "reasoning": "The database security group ingress was changed from a private subnet CIDR (10.0.0.0/8) to the entire internet (0.0.0.0/0). This exposes the database port directly to the public internet. An attacker can now attempt brute-force, SQL injection, or exploitation of database vulnerabilities directly. This is one of the most critical misconfigurations possible in a cloud environment.",
  "impact": [
    "Database directly accessible from the public internet",
    "Attack surface for SQL injection, brute-force, and CVE exploitation",
    "Likely violates PCI-DSS requirement 1.3 (no direct inbound internet to CDE)"
  ],
  "remediation_summary": "Immediately revert ingress CIDR to private subnet range and investigate whether any unauthorised access occurred during the exposure window.",
  "confidence": 0.99
}""",
    },
    {
        "user": """Analyse this Terraform drift:
Resource: aws_db_instance.primary
Field: storage_encrypted
Before (declared): true
After (live state): false
Provider: AWS | Environment: prod""",
        "assistant": """{
  "severity": "High",
  "intentional": false,
  "reasoning": "Encryption at rest was disabled on the production RDS instance. AWS RDS does not allow disabling encryption on a running instance — this drift most likely indicates the database was recreated without encryption (e.g. from a snapshot restore without the encrypt flag). Data is now stored unencrypted on disk. This violates encryption-at-rest requirements under GDPR, HIPAA, PCI-DSS, and SOC2.",
  "impact": [
    "Database data stored unencrypted on EBS volumes",
    "Compliance violation under GDPR, HIPAA, PCI-DSS",
    "Physical media theft could expose plaintext data"
  ],
  "remediation_summary": "Create an encrypted snapshot of the current instance and restore to a new encrypted RDS instance; update Terraform state to reflect the new resource.",
  "confidence": 0.95
}""",
    },
    {
        "user": """Analyse this Terraform drift:
Resource: aws_s3_bucket.assets
Field: tags.Environment
Before (declared): "prod"
After (live state): null
Provider: AWS | Environment: prod""",
        "assistant": """{
  "severity": "Low",
  "intentional": false,
  "reasoning": "The 'Environment' tag was removed from the S3 bucket. Tags are metadata and do not affect runtime security, but mandatory tags are used for cost allocation, compliance reporting, and automated governance policies. Missing the Environment tag may cause the bucket to be excluded from compliance scans or cost reports.",
  "impact": [
    "Broken cost allocation in AWS Cost Explorer",
    "Resource excluded from environment-based governance policies",
    "May trigger automated compliance audit findings"
  ],
  "remediation_summary": "Restore the Environment=prod tag via Terraform and enforce mandatory tags using AWS Tag Policies or a Sentinel policy.",
  "confidence": 0.78
}""",
    },
]


# ── Prompt builders ───────────────────────────────────────────────────────────

def build_context_prompt(
    resource: str,
    resource_type: str,
    field: str,
    before: object,
    after: object,
    provider: str,
    environment: str,
    original_block: str = "",
    drifted_block: str = "",
) -> str:
    """Build the per-request context section injected into the prompt."""
    parts = [
        "Analyse this Terraform drift:",
        f"Resource: {sanitise(resource)}",
        f"Resource type: {sanitise(resource_type)}",
        f"Field: {sanitise(field)}",
        f"Before (declared in Terraform): {sanitise(str(before))}",
        f"After (live cloud state): {sanitise(str(after))}",
        f"Provider: {sanitise(provider.upper())} | Environment: {sanitise(environment)}",
    ]
    if original_block:
        parts += [
            "\nDeclared Terraform config:",
            f"```hcl\n{sanitise(original_block)}\n```",
        ]
    if drifted_block:
        parts += [
            "\nLive (drifted) config:",
            f"```hcl\n{sanitise(drifted_block)}\n```",
        ]
    return "\n".join(parts)


def build_task_prompt() -> str:
    return (
        "Based on the drift above, provide your security analysis as valid JSON only. "
        "No explanation outside the JSON object."
    )


def build_few_shot_messages() -> list[dict[str, str]]:
    """Return the few-shot examples formatted as chat messages."""
    messages: list[dict[str, str]] = []
    for example in FEW_SHOT_EXAMPLES:
        messages.append({"role": "user", "content": example["user"]})
        messages.append({"role": "assistant", "content": example["assistant"]})
    return messages


def build_messages(
    context: str,
    mode: str = "zero_shot",
) -> list[dict[str, str]]:
    """
    Assemble the full chat message list for the LLM.

    zero_shot  → [system, user]
    few_shot   → [system, example_user, example_asst, ..., user]
    fine_tuned → [system, user]  (adapter handles specialisation)
    """
    messages: list[dict[str, str]] = [
        {"role": "system", "content": SYSTEM_PROMPT}
    ]
    if mode == "few_shot":
        messages.extend(build_few_shot_messages())
    messages.append({"role": "user", "content": context})
    return messages
