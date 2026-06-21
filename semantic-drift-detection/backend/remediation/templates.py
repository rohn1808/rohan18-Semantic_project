"""
HCL patch templates for common drift types.

Each template is a callable that accepts the drift event fields and returns
a (hcl_patch, explanation, risk_level, requires_recreation) tuple.
Templates are matched by (resource_type_prefix, field_name) key.
"""

from __future__ import annotations

import textwrap
from typing import Any, Callable

from backend.remediation.models import RiskLevel


PatchTuple = tuple[str, str, RiskLevel, bool]
TemplateFn = Callable[[str, str, str, Any, Any], PatchTuple]


def _dedent(text: str) -> str:
    return textwrap.dedent(text).strip()


# ── AWS S3 ────────────────────────────────────────────────────────────────────

def _s3_block_public_acls(resource_name: str, resource_type: str, field: str, before: Any, after: Any) -> PatchTuple:
    hcl = _dedent(f"""
        resource "{resource_type}" "{resource_name}" {{
          block_public_acls       = true
          block_public_policy     = true
          ignore_public_acls      = true
          restrict_public_buckets = true
        }}
    """)
    return (
        hcl,
        f"Restores full S3 public access block on '{resource_name}'. "
        "All four public-access controls are set to true to prevent accidental exposure.",
        RiskLevel.HIGH,
        False,
    )


def _s3_versioning(resource_name: str, resource_type: str, field: str, before: Any, after: Any) -> PatchTuple:
    hcl = _dedent(f"""
        resource "{resource_type}" "{resource_name}" {{
          versioning {{
            enabled = true
          }}
        }}
    """)
    return (
        hcl,
        f"Re-enables S3 versioning on '{resource_name}'. "
        "Existing object versions are retained; no data loss expected.",
        RiskLevel.MEDIUM,
        False,
    )


def _s3_server_side_encryption(resource_name: str, resource_type: str, field: str, before: Any, after: Any) -> PatchTuple:
    hcl = _dedent(f"""
        resource "{resource_type}" "{resource_name}" {{
          server_side_encryption_configuration {{
            rule {{
              apply_server_side_encryption_by_default {{
                sse_algorithm = "aws:kms"
              }}
              bucket_key_enabled = true
            }}
          }}
        }}
    """)
    return (
        hcl,
        f"Restores AES256/KMS server-side encryption on '{resource_name}'. "
        "New objects will be encrypted; existing unencrypted objects are not retroactively affected.",
        RiskLevel.MEDIUM,
        False,
    )


def _s3_logging(resource_name: str, resource_type: str, field: str, before: Any, after: Any) -> PatchTuple:
    hcl = _dedent(f"""
        resource "{resource_type}" "{resource_name}" {{
          logging {{
            target_bucket = "<access-logs-bucket>"
            target_prefix = "{resource_name}/"
          }}
        }}
    """)
    return (
        hcl,
        f"Re-enables access logging on '{resource_name}'. "
        "Replace <access-logs-bucket> with your designated log bucket name.",
        RiskLevel.LOW,
        False,
    )


# ── AWS EC2 / Security Groups ─────────────────────────────────────────────────

def _sg_ingress_open(resource_name: str, resource_type: str, field: str, before: Any, after: Any) -> PatchTuple:
    hcl = _dedent(f"""
        resource "{resource_type}" "{resource_name}" {{
          # Remove or restrict the overly-permissive ingress rule.
          # Replace 0.0.0.0/0 with your organisation's CIDR range.
          ingress {{
            from_port   = 22
            to_port     = 22
            protocol    = "tcp"
            cidr_blocks = ["10.0.0.0/8"]
            description = "SSH from internal network only"
          }}
        }}
    """)
    return (
        hcl,
        f"Restricts SSH ingress on security group '{resource_name}' to internal CIDR. "
        "Update cidr_blocks to match your organisation's VPN or bastion CIDR.",
        RiskLevel.HIGH,
        False,
    )


def _sg_egress_open(resource_name: str, resource_type: str, field: str, before: Any, after: Any) -> PatchTuple:
    hcl = _dedent(f"""
        resource "{resource_type}" "{resource_name}" {{
          egress {{
            from_port   = 0
            to_port     = 0
            protocol    = "-1"
            cidr_blocks = ["10.0.0.0/8"]
            description = "Restrict egress to internal network"
          }}
        }}
    """)
    return (
        hcl,
        f"Restricts unrestricted egress on security group '{resource_name}'. "
        "Limits outbound traffic to the internal network range.",
        RiskLevel.HIGH,
        False,
    )


def _ec2_instance_type(resource_name: str, resource_type: str, field: str, before: Any, after: Any) -> PatchTuple:
    hcl = _dedent(f"""
        resource "{resource_type}" "{resource_name}" {{
          instance_type = "{before}"

          # NOTE: Changing instance_type requires a stop/start of the instance.
          lifecycle {{
            ignore_changes = [instance_type]
          }}
        }}
    """)
    return (
        hcl,
        f"Reverts EC2 instance type for '{resource_name}' from '{after}' back to '{before}'. "
        "This requires a stop/start cycle; brief downtime is expected.",
        RiskLevel.HIGH,
        True,
    )


def _ec2_ebs_encrypted(resource_name: str, resource_type: str, field: str, before: Any, after: Any) -> PatchTuple:
    hcl = _dedent(f"""
        resource "{resource_type}" "{resource_name}" {{
          root_block_device {{
            encrypted   = true
            volume_type = "gp3"
          }}

          ebs_block_device {{
            device_name = "/dev/sdf"
            encrypted   = true
            volume_type = "gp3"
          }}
        }}
    """)
    return (
        hcl,
        f"Enables EBS encryption on '{resource_name}'. "
        "Existing unencrypted volumes must be snapshotted and re-created; plan downtime accordingly.",
        RiskLevel.CRITICAL,
        True,
    )


# ── AWS RDS ───────────────────────────────────────────────────────────────────

def _rds_multi_az(resource_name: str, resource_type: str, field: str, before: Any, after: Any) -> PatchTuple:
    hcl = _dedent(f"""
        resource "{resource_type}" "{resource_name}" {{
          multi_az = true

          # Enabling Multi-AZ triggers a brief failover; schedule in maintenance window.
        }}
    """)
    return (
        hcl,
        f"Re-enables Multi-AZ on RDS instance '{resource_name}'. "
        "AWS will perform a brief failover to synchronise the standby; schedule in a maintenance window.",
        RiskLevel.MEDIUM,
        False,
    )


def _rds_backup_retention(resource_name: str, resource_type: str, field: str, before: Any, after: Any) -> PatchTuple:
    hcl = _dedent(f"""
        resource "{resource_type}" "{resource_name}" {{
          backup_retention_period = 7
          backup_window           = "03:00-04:00"
        }}
    """)
    return (
        hcl,
        f"Restores 7-day backup retention on RDS instance '{resource_name}'. "
        "Setting retention to 0 disables automated backups entirely.",
        RiskLevel.MEDIUM,
        False,
    )


def _rds_storage_encrypted(resource_name: str, resource_type: str, field: str, before: Any, after: Any) -> PatchTuple:
    hcl = _dedent(f"""
        resource "{resource_type}" "{resource_name}" {{
          storage_encrypted = true
          kms_key_id        = "<your-kms-key-arn>"

          # IMPORTANT: storage_encrypted cannot be changed on an existing instance.
          # You must: snapshot → restore from snapshot with encryption → swap endpoint.
          lifecycle {{
            prevent_destroy = true
          }}
        }}
    """)
    return (
        hcl,
        f"Enables storage encryption on RDS '{resource_name}'. "
        "CRITICAL: encryption cannot be enabled in-place. Snapshot the instance, "
        "restore with encryption enabled, then update the connection string.",
        RiskLevel.CRITICAL,
        True,
    )


def _rds_publicly_accessible(resource_name: str, resource_type: str, field: str, before: Any, after: Any) -> PatchTuple:
    hcl = _dedent(f"""
        resource "{resource_type}" "{resource_name}" {{
          publicly_accessible = false
        }}
    """)
    return (
        hcl,
        f"Removes public accessibility from RDS instance '{resource_name}'. "
        "Existing connections from the public internet will be terminated.",
        RiskLevel.HIGH,
        False,
    )


# ── AWS IAM ───────────────────────────────────────────────────────────────────

def _iam_mfa_active(resource_name: str, resource_type: str, field: str, before: Any, after: Any) -> PatchTuple:
    hcl = _dedent(f"""
        # Enforce MFA via IAM policy condition.
        resource "aws_iam_policy" "require_mfa_{resource_name}" {{
          name        = "RequireMFA-{resource_name}"
          description = "Deny all actions if MFA is not present"

          policy = jsonencode({{
            Version = "2012-10-17"
            Statement = [{{
              Sid       = "DenyWithoutMFA"
              Effect    = "Deny"
              NotAction = ["iam:CreateVirtualMFADevice", "iam:EnableMFADevice",
                           "iam:GetUser", "iam:ListMFADevices",
                           "iam:ListVirtualMFADevices", "sts:GetSessionToken"]
              Resource  = "*"
              Condition = {{
                BoolIfExists = {{"aws:MultiFactorAuthPresent" = "false"}}
              }}
            }}]
          }})
        }}
    """)
    return (
        hcl,
        f"Adds an IAM policy that denies API calls without MFA for '{resource_name}'. "
        "Attach this policy to the affected IAM user or group.",
        RiskLevel.MEDIUM,
        False,
    )


def _iam_password_policy(resource_name: str, resource_type: str, field: str, before: Any, after: Any) -> PatchTuple:
    hcl = _dedent(f"""
        resource "aws_iam_account_password_policy" "{resource_name}" {{
          minimum_password_length        = 14
          require_uppercase_characters   = true
          require_lowercase_characters   = true
          require_numbers                = true
          require_symbols                = true
          allow_users_to_change_password = true
          max_password_age               = 90
          password_reuse_prevention      = 5
        }}
    """)
    return (
        hcl,
        "Applies a CIS-compliant IAM password policy to the account. "
        "Minimum 14 characters, complexity requirements, 90-day expiry.",
        RiskLevel.LOW,
        False,
    )


# ── Tagging ───────────────────────────────────────────────────────────────────

def _missing_tags(resource_name: str, resource_type: str, field: str, before: Any, after: Any) -> PatchTuple:
    hcl = _dedent(f"""
        resource "{resource_type}" "{resource_name}" {{
          tags = {{
            Environment = "production"
            ManagedBy   = "terraform"
            Owner       = "<team-name>"
            CostCenter  = "<cost-center-id>"
          }}
        }}
    """)
    return (
        hcl,
        f"Adds mandatory tags to '{resource_name}'. "
        "Update Environment, Owner, and CostCenter to match your tagging standard.",
        RiskLevel.LOW,
        False,
    )


# ── Azure ─────────────────────────────────────────────────────────────────────

def _azurerm_storage_https_only(resource_name: str, resource_type: str, field: str, before: Any, after: Any) -> PatchTuple:
    hcl = _dedent(f"""
        resource "{resource_type}" "{resource_name}" {{
          enable_https_traffic_only = true
          min_tls_version           = "TLS1_2"
        }}
    """)
    return (
        hcl,
        f"Enforces HTTPS-only traffic on Azure storage account '{resource_name}'. "
        "HTTP connections will be rejected and TLS 1.2 is set as the minimum version.",
        RiskLevel.MEDIUM,
        False,
    )


def _azurerm_sql_threat_detection(resource_name: str, resource_type: str, field: str, before: Any, after: Any) -> PatchTuple:
    hcl = _dedent(f"""
        resource "{resource_type}" "{resource_name}" {{
          threat_detection_policy {{
            state                      = "Enabled"
            email_account_admins       = true
            retention_days             = 30
          }}
        }}
    """)
    return (
        hcl,
        f"Enables Azure SQL threat detection on '{resource_name}'. "
        "Alerts will be sent to account admins and logs retained for 30 days.",
        RiskLevel.LOW,
        False,
    )


# ── GCP ──────────────────────────────────────────────────────────────────────

def _gcp_storage_uniform_access(resource_name: str, resource_type: str, field: str, before: Any, after: Any) -> PatchTuple:
    hcl = _dedent(f"""
        resource "{resource_type}" "{resource_name}" {{
          uniform_bucket_level_access = true
        }}
    """)
    return (
        hcl,
        f"Enables uniform bucket-level access on GCS bucket '{resource_name}'. "
        "Object-level ACLs are disabled; IAM controls all access.",
        RiskLevel.MEDIUM,
        False,
    )


# ── Template registry ─────────────────────────────────────────────────────────

# Key format: (resource_type_prefix, field_name)
# Prefix matching: resource_type.startswith(prefix)
TEMPLATE_REGISTRY: dict[tuple[str, str], TemplateFn] = {
    # S3
    ("aws_s3_bucket_public_access_block", "block_public_acls"): _s3_block_public_acls,
    ("aws_s3_bucket_public_access_block", "block_public_policy"): _s3_block_public_acls,
    ("aws_s3_bucket_public_access_block", "ignore_public_acls"): _s3_block_public_acls,
    ("aws_s3_bucket_public_access_block", "restrict_public_buckets"): _s3_block_public_acls,
    ("aws_s3_bucket", "versioning"): _s3_versioning,
    ("aws_s3_bucket", "server_side_encryption_configuration"): _s3_server_side_encryption,
    ("aws_s3_bucket", "logging"): _s3_logging,
    # Security Groups
    ("aws_security_group", "ingress"): _sg_ingress_open,
    ("aws_security_group", "egress"): _sg_egress_open,
    # EC2
    ("aws_instance", "instance_type"): _ec2_instance_type,
    ("aws_instance", "ebs_optimized"): _ec2_ebs_encrypted,
    ("aws_instance", "root_block_device"): _ec2_ebs_encrypted,
    # RDS
    ("aws_db_instance", "multi_az"): _rds_multi_az,
    ("aws_db_instance", "backup_retention_period"): _rds_backup_retention,
    ("aws_db_instance", "storage_encrypted"): _rds_storage_encrypted,
    ("aws_db_instance", "publicly_accessible"): _rds_publicly_accessible,
    # IAM
    ("aws_iam_user", "mfa_active"): _iam_mfa_active,
    ("aws_iam_account_password_policy", "minimum_password_length"): _iam_password_policy,
    # Tags (any resource type)
    ("", "tags"): _missing_tags,
    # Azure
    ("azurerm_storage_account", "enable_https_traffic_only"): _azurerm_storage_https_only,
    ("azurerm_sql_server", "threat_detection_policy"): _azurerm_sql_threat_detection,
    # GCP
    ("google_storage_bucket", "uniform_bucket_level_access"): _gcp_storage_uniform_access,
}


def lookup_template(resource_type: str, field: str) -> TemplateFn | None:
    """
    Find the best-matching template function for a (resource_type, field) pair.

    Matching order:
    1. Exact (resource_type, field) key
    2. (resource_type_prefix, field) where resource_type starts with prefix
    3. ("", field) catch-all by field name only
    """
    exact = TEMPLATE_REGISTRY.get((resource_type, field))
    if exact:
        return exact

    for (rtype_prefix, rfield), fn in TEMPLATE_REGISTRY.items():
        if rtype_prefix and resource_type.startswith(rtype_prefix) and rfield == field:
            return fn

    return TEMPLATE_REGISTRY.get(("", field))
