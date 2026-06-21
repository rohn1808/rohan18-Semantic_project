"""
HCL resource templates and mutation definitions for synthetic dataset generation.

Each template is a dict with:
  - resource_type  : Terraform resource type string
  - provider       : aws | azure | gcp
  - base_hcl       : clean/secure declared configuration
  - mutations      : list of MutationDef describing each possible drift

A MutationDef captures everything needed to produce one labeled JSONL record.
"""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass
class MutationDef:
    """Describes a single drift mutation applied to a base HCL template."""

    drift_type: str
    field_changed: str
    before_value: str
    after_value: str
    severity: str
    drifted_hcl_fn: str          # key into the template's drifted_variants dict
    explanation: str
    remediation_patch: str
    tags: list[str] = field(default_factory=list)
    intentional: bool = False


@dataclass
class ResourceTemplate:
    """Base template + all possible mutations for one resource type."""

    resource_type: str
    provider: str
    resource_names: list[str]    # pool of realistic resource names
    base_hcl: str                # secure/declared HCL
    drifted_variants: dict[str, str]   # key → drifted HCL
    mutations: list[MutationDef]


# ─────────────────────────────────────────────────────────────────────────────
# AWS TEMPLATES
# ─────────────────────────────────────────────────────────────────────────────

AWS_S3_BUCKET = ResourceTemplate(
    resource_type="aws_s3_bucket_public_access_block",
    provider="aws",
    resource_names=["logs", "assets", "backups", "data", "media", "reports", "artifacts", "audit"],
    base_hcl="""\
resource "aws_s3_bucket_public_access_block" "{name}" {{
  bucket                  = aws_s3_bucket.{name}.id
  block_public_acls       = true
  block_public_policy     = true
  ignore_public_acls      = true
  restrict_public_buckets = true
}}""",
    drifted_variants={
        "public_acls": """\
resource "aws_s3_bucket_public_access_block" "{name}" {{
  bucket                  = aws_s3_bucket.{name}.id
  block_public_acls       = false
  block_public_policy     = false
  ignore_public_acls      = false
  restrict_public_buckets = false
}}""",
        "acl_only": """\
resource "aws_s3_bucket_public_access_block" "{name}" {{
  bucket                  = aws_s3_bucket.{name}.id
  block_public_acls       = false
  block_public_policy     = true
  ignore_public_acls      = true
  restrict_public_buckets = true
}}""",
    },
    mutations=[
        MutationDef(
            drift_type="public_access_enabled",
            field_changed="block_public_acls",
            before_value="true",
            after_value="false",
            severity="Critical",
            drifted_hcl_fn="public_acls",
            explanation=(
                "All S3 public access controls were disabled, exposing bucket objects "
                "to unauthenticated internet access. This constitutes a critical data "
                "exposure risk and violates GDPR, HIPAA, and PCI-DSS requirements."
            ),
            remediation_patch="""\
resource "aws_s3_bucket_public_access_block" "{name}_fix" {{
  bucket                  = aws_s3_bucket.{name}.id
  block_public_acls       = true
  block_public_policy     = true
  ignore_public_acls      = true
  restrict_public_buckets = true
}}""",
            tags=["s3", "public-access", "cis", "gdpr", "critical"],
        ),
        MutationDef(
            drift_type="partial_public_access",
            field_changed="block_public_acls",
            before_value="true",
            after_value="false",
            severity="High",
            drifted_hcl_fn="acl_only",
            explanation=(
                "S3 block_public_acls was disabled while other controls remain. "
                "Objects with public-read ACLs are now accessible to the internet."
            ),
            remediation_patch="""\
# Restore block_public_acls to true
resource "aws_s3_bucket_public_access_block" "{name}" {{
  bucket            = aws_s3_bucket.{name}.id
  block_public_acls = true
}}""",
            tags=["s3", "public-access", "acl"],
        ),
    ],
)

AWS_S3_ENCRYPTION = ResourceTemplate(
    resource_type="aws_s3_bucket_server_side_encryption_configuration",
    provider="aws",
    resource_names=["logs", "data", "backups", "assets", "archive", "exports"],
    base_hcl="""\
resource "aws_s3_bucket_server_side_encryption_configuration" "{name}" {{
  bucket = aws_s3_bucket.{name}.id
  rule {{
    apply_server_side_encryption_by_default {{
      sse_algorithm     = "aws:kms"
      kms_master_key_id = aws_kms_key.s3.arn
    }}
  }}
}}""",
    drifted_variants={
        "no_encryption": """\
resource "aws_s3_bucket_server_side_encryption_configuration" "{name}" {{
  bucket = aws_s3_bucket.{name}.id
  rule {{
    apply_server_side_encryption_by_default {{
      sse_algorithm = "AES256"
    }}
  }}
}}""",
    },
    mutations=[
        MutationDef(
            drift_type="kms_key_removed",
            field_changed="kms_master_key_id",
            before_value="aws_kms_key.s3.arn",
            after_value="null",
            severity="High",
            drifted_hcl_fn="no_encryption",
            explanation=(
                "The customer-managed KMS key was removed from S3 bucket encryption. "
                "The bucket now uses AWS-managed AES256 without explicit key rotation "
                "policy, reducing encryption control and auditability."
            ),
            remediation_patch="""\
resource "aws_s3_bucket_server_side_encryption_configuration" "{name}" {{
  bucket = aws_s3_bucket.{name}.id
  rule {{
    apply_server_side_encryption_by_default {{
      sse_algorithm     = "aws:kms"
      kms_master_key_id = aws_kms_key.s3.arn
    }}
  }}
}}""",
            tags=["s3", "encryption", "kms", "compliance"],
        ),
    ],
)

AWS_SECURITY_GROUP = ResourceTemplate(
    resource_type="aws_security_group",
    provider="aws",
    resource_names=["web", "app", "db", "cache", "bastion", "mgmt", "api", "worker"],
    base_hcl="""\
resource "aws_security_group" "{name}" {{
  name        = "{name}-sg"
  description = "Security group for {name} tier"
  vpc_id      = var.vpc_id

  ingress {{
    from_port       = 443
    to_port         = 443
    protocol        = "tcp"
    cidr_blocks     = ["10.0.0.0/8"]
    description     = "Internal HTTPS only"
  }}

  egress {{
    from_port   = 0
    to_port     = 0
    protocol    = "-1"
    cidr_blocks = ["10.0.0.0/8"]
  }}

  tags = {{ Environment = "prod", Tier = "{name}" }}
}}""",
    drifted_variants={
        "open_ingress": """\
resource "aws_security_group" "{name}" {{
  name        = "{name}-sg"
  description = "Security group for {name} tier"
  vpc_id      = var.vpc_id

  ingress {{
    from_port   = 0
    to_port     = 0
    protocol    = "-1"
    cidr_blocks = ["0.0.0.0/0"]
    description = "Allow all inbound"
  }}

  egress {{
    from_port   = 0
    to_port     = 0
    protocol    = "-1"
    cidr_blocks = ["0.0.0.0/0"]
  }}

  tags = {{ Environment = "prod", Tier = "{name}" }}
}}""",
        "open_ssh": """\
resource "aws_security_group" "{name}" {{
  name   = "{name}-sg"
  vpc_id = var.vpc_id

  ingress {{
    from_port   = 22
    to_port     = 22
    protocol    = "tcp"
    cidr_blocks = ["0.0.0.0/0"]
    description = "SSH open to internet"
  }}

  ingress {{
    from_port   = 443
    to_port     = 443
    protocol    = "tcp"
    cidr_blocks = ["10.0.0.0/8"]
  }}

  egress {{
    from_port   = 0
    to_port     = 0
    protocol    = "-1"
    cidr_blocks = ["10.0.0.0/8"]
  }}

  tags = {{ Environment = "prod" }}
}}""",
        "open_egress": """\
resource "aws_security_group" "{name}" {{
  name   = "{name}-sg"
  vpc_id = var.vpc_id

  ingress {{
    from_port   = 443
    to_port     = 443
    protocol    = "tcp"
    cidr_blocks = ["10.0.0.0/8"]
  }}

  egress {{
    from_port   = 0
    to_port     = 0
    protocol    = "-1"
    cidr_blocks = ["0.0.0.0/0"]
  }}

  tags = {{ Environment = "prod" }}
}}""",
        "rdp_open": """\
resource "aws_security_group" "{name}" {{
  name   = "{name}-sg"
  vpc_id = var.vpc_id

  ingress {{
    from_port   = 3389
    to_port     = 3389
    protocol    = "tcp"
    cidr_blocks = ["0.0.0.0/0"]
    description = "RDP open to internet"
  }}

  egress {{
    from_port   = 0
    to_port     = 0
    protocol    = "-1"
    cidr_blocks = ["10.0.0.0/8"]
  }}
}}""",
    },
    mutations=[
        MutationDef(
            drift_type="open_ingress_all_traffic",
            field_changed="ingress.cidr_blocks",
            before_value='["10.0.0.0/8"]',
            after_value='["0.0.0.0/0"]',
            severity="Critical",
            drifted_hcl_fn="open_ingress",
            explanation=(
                "Security group now allows all inbound traffic from 0.0.0.0/0 on all ports. "
                "This opens every service on the instance to the public internet, creating "
                "a critical attack surface for network-based exploitation."
            ),
            remediation_patch="""\
# Remove open ingress rule and restore private CIDR
resource "aws_security_group_rule" "{name}_ingress_fix" {{
  type              = "ingress"
  from_port         = 443
  to_port           = 443
  protocol          = "tcp"
  cidr_blocks       = ["10.0.0.0/8"]
  security_group_id = aws_security_group.{name}.id
}}""",
            tags=["security-group", "ingress", "open-port", "cis"],
        ),
        MutationDef(
            drift_type="ssh_open_to_internet",
            field_changed="ingress.from_port",
            before_value="443",
            after_value="22",
            severity="Critical",
            drifted_hcl_fn="open_ssh",
            explanation=(
                "SSH port 22 is now open to the entire internet (0.0.0.0/0). "
                "This is a primary attack vector for brute-force credential attacks "
                "and is consistently exploited in cloud infrastructure compromises."
            ),
            remediation_patch="""\
# Remove SSH ingress from internet; use bastion or SSM instead
resource "aws_security_group_rule" "{name}_remove_ssh" {{
  type              = "ingress"
  from_port         = 22
  to_port           = 22
  protocol          = "tcp"
  cidr_blocks       = ["10.0.0.0/8"]  # restrict to internal only
  security_group_id = aws_security_group.{name}.id
}}""",
            tags=["security-group", "ssh", "port-22", "cis"],
        ),
        MutationDef(
            drift_type="unrestricted_egress",
            field_changed="egress.cidr_blocks",
            before_value='["10.0.0.0/8"]',
            after_value='["0.0.0.0/0"]',
            severity="Medium",
            drifted_hcl_fn="open_egress",
            explanation=(
                "Egress was changed from private subnets only to unrestricted internet. "
                "Unrestricted egress enables data exfiltration and C2 communications "
                "if the instance is compromised."
            ),
            remediation_patch="""\
# Restrict egress to known destinations
resource "aws_security_group_rule" "{name}_egress_fix" {{
  type              = "egress"
  from_port         = 443
  to_port           = 443
  protocol          = "tcp"
  cidr_blocks       = ["10.0.0.0/8"]
  security_group_id = aws_security_group.{name}.id
}}""",
            tags=["security-group", "egress", "data-exfiltration"],
        ),
        MutationDef(
            drift_type="rdp_open_to_internet",
            field_changed="ingress.from_port",
            before_value="443",
            after_value="3389",
            severity="Critical",
            drifted_hcl_fn="rdp_open",
            explanation=(
                "RDP port 3389 is now exposed to the internet. RDP exposure is a primary "
                "entry point for ransomware campaigns and is actively scanned by threat actors."
            ),
            remediation_patch="""\
# Remove public RDP; use VPN or AWS Systems Manager Session Manager
resource "aws_security_group_rule" "{name}_rdp_restrict" {{
  type              = "ingress"
  from_port         = 3389
  to_port           = 3389
  protocol          = "tcp"
  cidr_blocks       = ["10.0.0.0/8"]
  security_group_id = aws_security_group.{name}.id
}}""",
            tags=["security-group", "rdp", "port-3389", "ransomware"],
        ),
    ],
)

AWS_EC2_INSTANCE = ResourceTemplate(
    resource_type="aws_instance",
    provider="aws",
    resource_names=["web", "app", "worker", "api", "batch", "scheduler", "bastion", "proxy"],
    base_hcl="""\
resource "aws_instance" "{name}" {{
  ami                    = var.ami_id
  instance_type          = "t3.medium"
  subnet_id              = var.private_subnet_id
  monitoring             = true
  ebs_optimized          = true

  root_block_device {{
    encrypted   = true
    volume_type = "gp3"
    volume_size = 20
  }}

  metadata_options {{
    http_tokens = "required"
    http_endpoint = "enabled"
  }}

  tags = {{ Name = "{name}", Environment = "prod", Team = "platform" }}
}}""",
    drifted_variants={
        "instance_type": """\
resource "aws_instance" "{name}" {{
  ami           = var.ami_id
  instance_type = "t3.xlarge"
  subnet_id     = var.private_subnet_id
  monitoring    = false

  root_block_device {{
    encrypted   = true
    volume_type = "gp3"
    volume_size = 20
  }}

  metadata_options {{
    http_tokens = "required"
  }}

  tags = {{ Name = "{name}", Environment = "prod", Team = "platform" }}
}}""",
        "imds_v1": """\
resource "aws_instance" "{name}" {{
  ami           = var.ami_id
  instance_type = "t3.medium"
  subnet_id     = var.private_subnet_id
  monitoring    = true

  metadata_options {{
    http_tokens   = "optional"
    http_endpoint = "enabled"
  }}

  tags = {{ Name = "{name}", Environment = "prod" }}
}}""",
        "no_encryption": """\
resource "aws_instance" "{name}" {{
  ami           = var.ami_id
  instance_type = "t3.medium"
  subnet_id     = var.private_subnet_id
  monitoring    = true

  root_block_device {{
    encrypted   = false
    volume_type = "gp2"
    volume_size = 20
  }}

  tags = {{ Name = "{name}", Environment = "prod" }}
}}""",
        "monitoring_off": """\
resource "aws_instance" "{name}" {{
  ami           = var.ami_id
  instance_type = "t3.medium"
  subnet_id     = var.private_subnet_id
  monitoring    = false

  root_block_device {{
    encrypted   = true
    volume_type = "gp3"
    volume_size = 20
  }}

  tags = {{ Name = "{name}", Environment = "prod" }}
}}""",
    },
    mutations=[
        MutationDef(
            drift_type="instance_type_changed",
            field_changed="instance_type",
            before_value="t3.medium",
            after_value="t3.xlarge",
            severity="Medium",
            drifted_hcl_fn="instance_type",
            explanation=(
                "EC2 instance type was manually resized from t3.medium to t3.xlarge "
                "outside of Terraform. This breaks infrastructure reproducibility and "
                "increases cost by approximately 4x without an approved change record."
            ),
            remediation_patch="""\
# If resize was intentional, update Terraform config:
resource "aws_instance" "{name}" {{
  instance_type = "t3.xlarge"  # update to match live state
}}
# Otherwise restore via: terraform apply""",
            tags=["ec2", "instance-type", "cost", "scaling"],
        ),
        MutationDef(
            drift_type="imdsv1_enabled",
            field_changed="metadata_options.http_tokens",
            before_value="required",
            after_value="optional",
            severity="High",
            drifted_hcl_fn="imds_v1",
            explanation=(
                "IMDSv2 (required tokens) was downgraded to IMDSv1 (optional). "
                "IMDSv1 allows SSRF attacks to steal instance credentials via the metadata "
                "service, as exploited in high-profile cloud breaches."
            ),
            remediation_patch="""\
resource "aws_instance" "{name}" {{
  metadata_options {{
    http_tokens   = "required"
    http_endpoint = "enabled"
  }}
}}""",
            tags=["ec2", "imds", "ssrf", "credentials", "cis"],
        ),
        MutationDef(
            drift_type="ebs_encryption_disabled",
            field_changed="root_block_device.encrypted",
            before_value="true",
            after_value="false",
            severity="High",
            drifted_hcl_fn="no_encryption",
            explanation=(
                "EBS root volume encryption was disabled. Data on the root volume is now "
                "stored in plaintext and could be exposed via volume detachment or "
                "snapshot sharing."
            ),
            remediation_patch="""\
resource "aws_instance" "{name}" {{
  root_block_device {{
    encrypted   = true
    volume_type = "gp3"
  }}
}}""",
            tags=["ec2", "ebs", "encryption", "at-rest"],
        ),
        MutationDef(
            drift_type="monitoring_disabled",
            field_changed="monitoring",
            before_value="true",
            after_value="false",
            severity="Medium",
            drifted_hcl_fn="monitoring_off",
            explanation=(
                "Detailed CloudWatch monitoring was disabled on the EC2 instance. "
                "This reduces metric granularity from 1 minute to 5 minutes, "
                "degrading incident detection and auto-scaling responsiveness."
            ),
            remediation_patch="""\
resource "aws_instance" "{name}" {{
  monitoring = true
}}""",
            tags=["ec2", "monitoring", "cloudwatch", "observability"],
        ),
    ],
)

AWS_RDS = ResourceTemplate(
    resource_type="aws_db_instance",
    provider="aws",
    resource_names=["primary", "replica", "analytics", "reporting", "app_db", "user_db"],
    base_hcl="""\
resource "aws_db_instance" "{name}" {{
  identifier              = "{name}-db"
  engine                  = "postgres"
  engine_version          = "15.3"
  instance_class          = "db.t3.medium"
  allocated_storage       = 100
  storage_encrypted       = true
  kms_key_id              = aws_kms_key.rds.arn
  deletion_protection     = true
  publicly_accessible     = false
  backup_retention_period = 7
  enabled_cloudwatch_logs_exports = ["postgresql", "upgrade"]
  tags = {{ Environment = "prod" }}
}}""",
    drifted_variants={
        "public": """\
resource "aws_db_instance" "{name}" {{
  identifier          = "{name}-db"
  engine              = "postgres"
  instance_class      = "db.t3.medium"
  storage_encrypted   = true
  deletion_protection = false
  publicly_accessible = true
  backup_retention_period = 7
  tags = {{ Environment = "prod" }}
}}""",
        "no_encryption": """\
resource "aws_db_instance" "{name}" {{
  identifier          = "{name}-db"
  engine              = "postgres"
  instance_class      = "db.t3.medium"
  storage_encrypted   = false
  deletion_protection = true
  publicly_accessible = false
  backup_retention_period = 7
  tags = {{ Environment = "prod" }}
}}""",
        "no_backup": """\
resource "aws_db_instance" "{name}" {{
  identifier          = "{name}-db"
  engine              = "postgres"
  instance_class      = "db.t3.medium"
  storage_encrypted   = true
  deletion_protection = true
  publicly_accessible = false
  backup_retention_period = 0
  tags = {{ Environment = "prod" }}
}}""",
        "no_logs": """\
resource "aws_db_instance" "{name}" {{
  identifier          = "{name}-db"
  engine              = "postgres"
  instance_class      = "db.t3.medium"
  storage_encrypted   = true
  deletion_protection = true
  publicly_accessible = false
  backup_retention_period = 7
  enabled_cloudwatch_logs_exports = []
  tags = {{ Environment = "prod" }}
}}""",
    },
    mutations=[
        MutationDef(
            drift_type="rds_publicly_accessible",
            field_changed="publicly_accessible",
            before_value="false",
            after_value="true",
            severity="Critical",
            drifted_hcl_fn="public",
            explanation=(
                "RDS instance is now publicly accessible from the internet. "
                "A production database exposed to the internet is directly targetable "
                "for credential brute-force, SQL injection, and CVE exploitation."
            ),
            remediation_patch="""\
resource "aws_db_instance" "{name}" {{
  publicly_accessible = false
  deletion_protection = true
}}""",
            tags=["rds", "database", "public-access", "critical"],
        ),
        MutationDef(
            drift_type="rds_encryption_disabled",
            field_changed="storage_encrypted",
            before_value="true",
            after_value="false",
            severity="High",
            drifted_hcl_fn="no_encryption",
            explanation=(
                "RDS storage encryption was disabled. Database data is now stored "
                "unencrypted on EBS volumes, violating GDPR, HIPAA, and PCI-DSS "
                "encryption-at-rest requirements."
            ),
            remediation_patch="""\
# RDS encryption cannot be enabled on a running instance.
# Snapshot, restore to new encrypted instance, update Terraform state.
resource "aws_db_instance" "{name}_encrypted" {{
  snapshot_identifier = aws_db_snapshot.{name}_backup.id
  storage_encrypted   = true
  kms_key_id          = aws_kms_key.rds.arn
}}""",
            tags=["rds", "encryption", "compliance", "gdpr"],
        ),
        MutationDef(
            drift_type="rds_backup_disabled",
            field_changed="backup_retention_period",
            before_value="7",
            after_value="0",
            severity="High",
            drifted_hcl_fn="no_backup",
            explanation=(
                "RDS automated backups were disabled (retention period set to 0). "
                "Without backups, a database failure or ransomware attack would result "
                "in permanent data loss."
            ),
            remediation_patch="""\
resource "aws_db_instance" "{name}" {{
  backup_retention_period = 7
  backup_window           = "03:00-04:00"
}}""",
            tags=["rds", "backup", "disaster-recovery", "availability"],
        ),
        MutationDef(
            drift_type="rds_logging_disabled",
            field_changed="enabled_cloudwatch_logs_exports",
            before_value='["postgresql", "upgrade"]',
            after_value="[]",
            severity="Medium",
            drifted_hcl_fn="no_logs",
            explanation=(
                "CloudWatch log exports were disabled on the RDS instance. "
                "Without database logs, SQL injection attacks and privilege escalation "
                "attempts cannot be detected or audited."
            ),
            remediation_patch="""\
resource "aws_db_instance" "{name}" {{
  enabled_cloudwatch_logs_exports = ["postgresql", "upgrade", "error"]
}}""",
            tags=["rds", "logging", "audit", "compliance"],
        ),
    ],
)

AWS_IAM = ResourceTemplate(
    resource_type="aws_iam_policy",
    provider="aws",
    resource_names=["app_policy", "service_policy", "readonly_policy", "deploy_policy", "lambda_policy"],
    base_hcl="""\
resource "aws_iam_policy" "{name}" {{
  name        = "{name}"
  description = "Least-privilege policy"

  policy = jsonencode({{
    Version = "2012-10-17"
    Statement = [
      {{
        Effect   = "Allow"
        Action   = ["s3:GetObject", "s3:PutObject"]
        Resource = "arn:aws:s3:::company-bucket/*"
      }}
    ]
  }})
}}""",
    drifted_variants={
        "wildcard": """\
resource "aws_iam_policy" "{name}" {{
  name = "{name}"

  policy = jsonencode({{
    Version = "2012-10-17"
    Statement = [
      {{
        Effect   = "Allow"
        Action   = "*"
        Resource = "*"
      }}
    ]
  }})
}}""",
        "admin": """\
resource "aws_iam_policy" "{name}" {{
  name = "{name}"

  policy = jsonencode({{
    Version = "2012-10-17"
    Statement = [
      {{
        Effect = "Allow"
        Action = ["iam:*", "s3:*", "ec2:*"]
        Resource = "*"
      }}
    ]
  }})
}}""",
    },
    mutations=[
        MutationDef(
            drift_type="iam_wildcard_action",
            field_changed="policy.Statement.Action",
            before_value='["s3:GetObject", "s3:PutObject"]',
            after_value='"*"',
            severity="High",
            drifted_hcl_fn="wildcard",
            explanation=(
                "IAM policy was modified to grant all actions (*) on all resources (*). "
                "This effectively makes any attached principal an AWS administrator, "
                "enabling full privilege escalation and lateral movement."
            ),
            remediation_patch="""\
resource "aws_iam_policy" "{name}" {{
  policy = jsonencode({{
    Version = "2012-10-17"
    Statement = [
      {{
        Effect   = "Allow"
        Action   = ["s3:GetObject", "s3:PutObject"]
        Resource = "arn:aws:s3:::company-bucket/*"
      }}
    ]
  }})
}}""",
            tags=["iam", "wildcard", "privilege-escalation", "cis"],
        ),
        MutationDef(
            drift_type="iam_excessive_permissions",
            field_changed="policy.Statement.Action",
            before_value='["s3:GetObject"]',
            after_value='["iam:*", "s3:*", "ec2:*"]',
            severity="High",
            drifted_hcl_fn="admin",
            explanation=(
                "IAM policy was broadened from S3 read-only to include full IAM, S3, "
                "and EC2 access. This violates the principle of least privilege and "
                "enables privilege escalation by attaching admin-level policies."
            ),
            remediation_patch="""\
resource "aws_iam_policy" "{name}" {{
  policy = jsonencode({{
    Statement = [{{
      Effect   = "Allow"
      Action   = ["s3:GetObject"]
      Resource = "arn:aws:s3:::company-bucket/*"
    }}]
  }})
}}""",
            tags=["iam", "excessive-permissions", "least-privilege"],
        ),
    ],
)

AWS_LAMBDA = ResourceTemplate(
    resource_type="aws_lambda_function",
    provider="aws",
    resource_names=["api_handler", "processor", "worker", "notifier", "transformer", "validator"],
    base_hcl="""\
resource "aws_lambda_function" "{name}" {{
  function_name = "{name}"
  runtime       = "python3.11"
  handler       = "index.handler"
  role          = aws_iam_role.lambda.arn
  timeout       = 30
  memory_size   = 256

  environment {{
    variables = {{
      LOG_LEVEL = "INFO"
    }}
  }}

  tracing_config {{
    mode = "Active"
  }}

  reserved_concurrent_executions = 100
}}""",
    drifted_variants={
        "no_tracing": """\
resource "aws_lambda_function" "{name}" {{
  function_name = "{name}"
  runtime       = "python3.11"
  handler       = "index.handler"
  role          = aws_iam_role.lambda.arn
  timeout       = 900
  memory_size   = 3008

  tracing_config {{
    mode = "PassThrough"
  }}

  reserved_concurrent_executions = -1
}}""",
    },
    mutations=[
        MutationDef(
            drift_type="lambda_tracing_disabled",
            field_changed="tracing_config.mode",
            before_value="Active",
            after_value="PassThrough",
            severity="Medium",
            drifted_hcl_fn="no_tracing",
            explanation=(
                "Lambda X-Ray tracing was disabled and concurrency limits removed. "
                "Without tracing, performance bottlenecks and error propagation are "
                "invisible. Removing concurrency limits risks DDoS amplification."
            ),
            remediation_patch="""\
resource "aws_lambda_function" "{name}" {{
  tracing_config {{
    mode = "Active"
  }}
  reserved_concurrent_executions = 100
}}""",
            tags=["lambda", "tracing", "observability", "concurrency"],
        ),
    ],
)

# ─────────────────────────────────────────────────────────────────────────────
# AZURE TEMPLATES
# ─────────────────────────────────────────────────────────────────────────────

AZURE_STORAGE = ResourceTemplate(
    resource_type="azurerm_storage_account",
    provider="azure",
    resource_names=["appdata", "backups", "logs", "media", "archive", "exports"],
    base_hcl="""\
resource "azurerm_storage_account" "{name}" {{
  name                     = "{name}storage"
  resource_group_name      = var.resource_group_name
  location                 = var.location
  account_tier             = "Standard"
  account_replication_type = "GRS"

  enable_https_traffic_only       = true
  min_tls_version                 = "TLS1_2"
  allow_nested_items_to_be_public = false

  blob_properties {{
    delete_retention_policy {{
      days = 30
    }}
  }}

  tags = {{ Environment = "prod" }}
}}""",
    drifted_variants={
        "https_disabled": """\
resource "azurerm_storage_account" "{name}" {{
  name                     = "{name}storage"
  resource_group_name      = var.resource_group_name
  location                 = var.location
  account_tier             = "Standard"
  account_replication_type = "LRS"

  enable_https_traffic_only       = false
  min_tls_version                 = "TLS1_0"
  allow_nested_items_to_be_public = true

  tags = {{ Environment = "prod" }}
}}""",
    },
    mutations=[
        MutationDef(
            drift_type="azure_https_disabled",
            field_changed="enable_https_traffic_only",
            before_value="true",
            after_value="false",
            severity="High",
            drifted_hcl_fn="https_disabled",
            explanation=(
                "Azure Storage Account now allows HTTP traffic and TLS 1.0. "
                "Data in transit is no longer encrypted, enabling man-in-the-middle "
                "attacks and violating Azure Security Benchmark controls."
            ),
            remediation_patch="""\
resource "azurerm_storage_account" "{name}" {{
  enable_https_traffic_only       = true
  min_tls_version                 = "TLS1_2"
  allow_nested_items_to_be_public = false
}}""",
            tags=["azure", "storage", "https", "tls", "encryption-in-transit"],
        ),
    ],
)

AZURE_NSG = ResourceTemplate(
    resource_type="azurerm_network_security_group",
    provider="azure",
    resource_names=["web_nsg", "app_nsg", "db_nsg", "mgmt_nsg", "api_nsg"],
    base_hcl="""\
resource "azurerm_network_security_group" "{name}" {{
  name                = "{name}"
  location            = var.location
  resource_group_name = var.resource_group_name

  security_rule {{
    name                       = "allow-https"
    priority                   = 100
    direction                  = "Inbound"
    access                     = "Allow"
    protocol                   = "Tcp"
    source_port_range          = "*"
    destination_port_range     = "443"
    source_address_prefix      = "10.0.0.0/8"
    destination_address_prefix = "*"
  }}

  tags = {{ Environment = "prod" }}
}}""",
    drifted_variants={
        "open_ssh": """\
resource "azurerm_network_security_group" "{name}" {{
  name                = "{name}"
  location            = var.location
  resource_group_name = var.resource_group_name

  security_rule {{
    name                       = "allow-ssh"
    priority                   = 100
    direction                  = "Inbound"
    access                     = "Allow"
    protocol                   = "Tcp"
    source_port_range          = "*"
    destination_port_range     = "22"
    source_address_prefix      = "*"
    destination_address_prefix = "*"
  }}

  tags = {{ Environment = "prod" }}
}}""",
    },
    mutations=[
        MutationDef(
            drift_type="azure_nsg_ssh_open",
            field_changed="security_rule.source_address_prefix",
            before_value="10.0.0.0/8",
            after_value="*",
            severity="Critical",
            drifted_hcl_fn="open_ssh",
            explanation=(
                "Azure NSG now allows SSH (port 22) from any source address (*). "
                "This is a critical misconfiguration actively exploited for initial "
                "access in Azure cloud environments."
            ),
            remediation_patch="""\
resource "azurerm_network_security_group" "{name}" {{
  security_rule {{
    name                  = "allow-ssh-internal"
    source_address_prefix = "10.0.0.0/8"
    destination_port_range = "22"
    access                = "Allow"
  }}
}}""",
            tags=["azure", "nsg", "ssh", "ingress", "critical"],
        ),
    ],
)

AZURE_KEY_VAULT = ResourceTemplate(
    resource_type="azurerm_key_vault",
    provider="azure",
    resource_names=["app_vault", "secrets_vault", "cert_vault", "key_vault", "prod_vault"],
    base_hcl="""\
resource "azurerm_key_vault" "{name}" {{
  name                       = "{name}"
  location                   = var.location
  resource_group_name        = var.resource_group_name
  tenant_id                  = var.tenant_id
  sku_name                   = "premium"

  soft_delete_retention_days  = 90
  purge_protection_enabled    = true
  enable_rbac_authorization   = true

  network_acls {{
    default_action = "Deny"
    bypass         = "AzureServices"
    ip_rules       = []
  }}

  tags = {{ Environment = "prod" }}
}}""",
    drifted_variants={
        "no_purge_protection": """\
resource "azurerm_key_vault" "{name}" {{
  name                = "{name}"
  location            = var.location
  resource_group_name = var.resource_group_name
  tenant_id           = var.tenant_id
  sku_name            = "standard"

  soft_delete_retention_days = 7
  purge_protection_enabled   = false
  enable_rbac_authorization  = false

  network_acls {{
    default_action = "Allow"
    bypass         = "None"
  }}

  tags = {{ Environment = "prod" }}
}}""",
    },
    mutations=[
        MutationDef(
            drift_type="azure_keyvault_purge_protection_disabled",
            field_changed="purge_protection_enabled",
            before_value="true",
            after_value="false",
            severity="High",
            drifted_hcl_fn="no_purge_protection",
            explanation=(
                "Azure Key Vault purge protection was disabled, reducing soft-delete "
                "retention from 90 to 7 days and opening network access to all IPs. "
                "Secrets can now be permanently deleted and the vault is accessible "
                "from the public internet."
            ),
            remediation_patch="""\
resource "azurerm_key_vault" "{name}" {{
  purge_protection_enabled   = true
  soft_delete_retention_days = 90
  network_acls {{
    default_action = "Deny"
  }}
}}""",
            tags=["azure", "key-vault", "purge-protection", "secrets"],
        ),
    ],
)

# ─────────────────────────────────────────────────────────────────────────────
# GCP TEMPLATES
# ─────────────────────────────────────────────────────────────────────────────

GCP_GCS_BUCKET = ResourceTemplate(
    resource_type="google_storage_bucket",
    provider="gcp",
    resource_names=["data_bucket", "logs_bucket", "backup_bucket", "assets_bucket", "archive_bucket"],
    base_hcl="""\
resource "google_storage_bucket" "{name}" {{
  name          = "{name}-${{var.project_id}}"
  location      = "US"
  storage_class = "STANDARD"

  uniform_bucket_level_access = true
  public_access_prevention    = "enforced"

  versioning {{
    enabled = true
  }}

  lifecycle_rule {{
    action {{ type = "Delete" }}
    condition {{ age = 365 }}
  }}

  labels = {{ environment = "prod" }}
}}""",
    drifted_variants={
        "public": """\
resource "google_storage_bucket" "{name}" {{
  name          = "{name}-${{var.project_id}}"
  location      = "US"
  storage_class = "STANDARD"

  uniform_bucket_level_access = false
  public_access_prevention    = "inherited"

  versioning {{
    enabled = false
  }}

  labels = {{ environment = "prod" }}
}}""",
    },
    mutations=[
        MutationDef(
            drift_type="gcs_public_access",
            field_changed="public_access_prevention",
            before_value="enforced",
            after_value="inherited",
            severity="Critical",
            drifted_hcl_fn="public",
            explanation=(
                "GCS bucket public access prevention was changed from 'enforced' to "
                "'inherited', and uniform bucket-level access was disabled. The bucket "
                "may now be publicly accessible depending on IAM policies and ACLs."
            ),
            remediation_patch="""\
resource "google_storage_bucket" "{name}" {{
  uniform_bucket_level_access = true
  public_access_prevention    = "enforced"
}}""",
            tags=["gcp", "gcs", "public-access", "critical"],
        ),
    ],
)

GCP_GCE = ResourceTemplate(
    resource_type="google_compute_instance",
    provider="gcp",
    resource_names=["web_server", "app_server", "worker", "bastion", "api_server"],
    base_hcl="""\
resource "google_compute_instance" "{name}" {{
  name         = "{name}"
  machine_type = "e2-medium"
  zone         = var.zone

  boot_disk {{
    initialize_params {{
      image     = "debian-cloud/debian-11"
      disk_type = "pd-ssd"
    }}
    kms_key_self_link = var.kms_key
  }}

  shielded_instance_config {{
    enable_secure_boot          = true
    enable_vtpm                 = true
    enable_integrity_monitoring = true
  }}

  metadata = {{
    block-project-ssh-keys = "true"
    enable-oslogin         = "true"
  }}

  labels = {{ environment = "prod" }}
}}""",
    drifted_variants={
        "no_shielded": """\
resource "google_compute_instance" "{name}" {{
  name         = "{name}"
  machine_type = "e2-standard-4"
  zone         = var.zone

  boot_disk {{
    initialize_params {{
      image     = "debian-cloud/debian-11"
      disk_type = "pd-standard"
    }}
  }}

  shielded_instance_config {{
    enable_secure_boot          = false
    enable_vtpm                 = false
    enable_integrity_monitoring = false
  }}

  metadata = {{
    block-project-ssh-keys = "false"
  }}

  labels = {{ environment = "prod" }}
}}""",
    },
    mutations=[
        MutationDef(
            drift_type="gce_shielded_vm_disabled",
            field_changed="shielded_instance_config.enable_secure_boot",
            before_value="true",
            after_value="false",
            severity="High",
            drifted_hcl_fn="no_shielded",
            explanation=(
                "GCE Shielded VM features (Secure Boot, vTPM, Integrity Monitoring) "
                "were disabled. The machine type was also upsized and SSH key blocking "
                "was removed. Shielded VM protects against boot-level malware and "
                "rootkits."
            ),
            remediation_patch="""\
resource "google_compute_instance" "{name}" {{
  shielded_instance_config {{
    enable_secure_boot          = true
    enable_vtpm                 = true
    enable_integrity_monitoring = true
  }}
  metadata = {{
    block-project-ssh-keys = "true"
    enable-oslogin         = "true"
  }}
}}""",
            tags=["gcp", "gce", "shielded-vm", "secure-boot"],
        ),
    ],
)

GCP_IAM = ResourceTemplate(
    resource_type="google_project_iam_member",
    provider="gcp",
    resource_names=["app_sa", "deploy_sa", "monitoring_sa", "backup_sa", "ci_sa"],
    base_hcl="""\
resource "google_project_iam_member" "{name}" {{
  project = var.project_id
  role    = "roles/storage.objectViewer"
  member  = "serviceAccount:${{var.sa_email}}"
}}""",
    drifted_variants={
        "owner": """\
resource "google_project_iam_member" "{name}" {{
  project = var.project_id
  role    = "roles/owner"
  member  = "serviceAccount:${{var.sa_email}}"
}}""",
    },
    mutations=[
        MutationDef(
            drift_type="gcp_iam_privilege_escalation",
            field_changed="role",
            before_value="roles/storage.objectViewer",
            after_value="roles/owner",
            severity="Critical",
            drifted_hcl_fn="owner",
            explanation=(
                "GCP IAM role was escalated from a limited viewer role to 'roles/owner', "
                "granting full project-level access to the service account. This enables "
                "complete privilege escalation across all GCP services in the project."
            ),
            remediation_patch="""\
resource "google_project_iam_member" "{name}" {{
  project = var.project_id
  role    = "roles/storage.objectViewer"
  member  = "serviceAccount:${{var.sa_email}}"
}}""",
            tags=["gcp", "iam", "privilege-escalation", "owner", "critical"],
        ),
    ],
)

# ─────────────────────────────────────────────────────────────────────────────
# Tag/Governance templates (cross-provider, Low severity variety)
# ─────────────────────────────────────────────────────────────────────────────

AWS_TAG_DRIFT = ResourceTemplate(
    resource_type="aws_instance",
    provider="aws",
    resource_names=["web", "app", "worker", "api", "cache", "queue", "monitor", "proxy"],
    base_hcl="""\
resource "aws_instance" "{name}" {{
  ami           = var.ami_id
  instance_type = "t3.medium"

  tags = {{
    Name        = "{name}"
    Environment = "prod"
    Owner       = "platform-team"
    CostCenter  = "engineering"
    Backup      = "required"
  }}
}}""",
    drifted_variants={
        "missing_tags": """\
resource "aws_instance" "{name}" {{
  ami           = var.ami_id
  instance_type = "t3.medium"

  tags = {{
    Name = "{name}"
  }}
}}""",
    },
    mutations=[
        MutationDef(
            drift_type="required_tags_removed",
            field_changed="tags.Environment",
            before_value='"prod"',
            after_value="null",
            severity="Low",
            drifted_hcl_fn="missing_tags",
            explanation=(
                "Required tags (Environment, Owner, CostCenter, Backup) were removed "
                "from the EC2 instance. Missing tags break cost allocation reporting, "
                "automated compliance scans, and backup policy enforcement."
            ),
            remediation_patch="""\
resource "aws_instance" "{name}" {{
  tags = {{
    Name        = "{name}"
    Environment = "prod"
    Owner       = "platform-team"
    CostCenter  = "engineering"
    Backup      = "required"
  }}
}}""",
            tags=["tags", "governance", "cost-allocation", "compliance"],
        ),
    ],
)

# ─────────────────────────────────────────────────────────────────────────────
# Master template registry
# ─────────────────────────────────────────────────────────────────────────────

ALL_TEMPLATES: list[ResourceTemplate] = [
    AWS_S3_BUCKET,
    AWS_S3_ENCRYPTION,
    AWS_SECURITY_GROUP,
    AWS_EC2_INSTANCE,
    AWS_RDS,
    AWS_IAM,
    AWS_LAMBDA,
    AWS_TAG_DRIFT,
    AZURE_STORAGE,
    AZURE_NSG,
    AZURE_KEY_VAULT,
    GCP_GCS_BUCKET,
    GCP_GCE,
    GCP_IAM,
]
