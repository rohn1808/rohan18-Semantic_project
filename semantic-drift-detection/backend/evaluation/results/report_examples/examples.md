# Qualitative Evaluation — Fine-tuned Qwen2.5-Coder-3B (Approach C)

**Model:** `semantic-drift`  ·  **Test set:** `data/grounded_dataset_augmented/test.jsonl` (policy-disjoint — the governing policies were never seen in training)  ·  **Examples shown:** 10

**Severity accuracy (these examples):** 4/10 (40%)  ·  **Risk-score MAE:** 1.68 (0–10 scale)

## Summary

| # | Resource | Drift | Governing policy (CWE) | True | Predicted | ✓ |
|---|----------|-------|------------------------|------|-----------|:-:|
| 1 | `aws_s3_bucket_policy` | introduce | S3 Bucket Allows Delete Action From All Principals (CWE-732) | Critical (8.8) | Medium (7.5) | ✗ |
| 2 | `aws_sqs_queue` | introduce | SQS Queue Exposed (CWE-200) | High (7.7) | High (8.0) | ✓ |
| 3 | `aws_cloudwatch_log_metric_filter` | introduce | CloudWatch S3 policy Change Alarm Missing (CWE-778) | Medium (5.1) | Low (3.8) | ✗ |
| 4 | `aws_autoscaling_group` | introduce | Autoscaling Groups Supply Tags (CWE-665) | Low (3.2) | Low (1.4) | ✓ |
| 5 | `aws_ecr_repository` | introduce | ECR Repository Is Publicly Accessible (CWE-668) | Critical (9.4) | ? (—) | ✗ |
| 6 | `aws_elb` | introduce | ELB Using Weak Ciphers (CWE-326) | High (7.1) | Medium (5.9) | ✗ |
| 7 | `aws_api_gateway_deployment` | introduce | API Gateway Deployment Without Access Log Setting (CWE-778) | Medium (5.1) | Low (3.0) | ✗ |
| 8 | `aws_ecs_service` | benign | ECS Service Admin Role Is Present (CWE-732) | Low (0.5) | Low (3.0) | ✓ |
| 9 | `aws_launch_configuration` | introduce | User Data Contains Encoded Private Key (CWE-326) | High (7.5) | High (7.2) | ✓ |
| 10 | `aws_s3_bucket` | introduce | S3 Bucket with Unsecured CORS Rule (CWE-710) | Medium (5.8) | Low (1.5) | ✗ |

## Worked examples

### Example 1 — `aws_s3_bucket_policy` · introduce drift

**Governing policy:** S3 Bucket Allows Delete Action From All Principals · CWE-732 · KICS `ffdf4b37-7703-4dfe-a682-9d2e99bc6c09`

**Before (declared / compliant):**

```hcl
# test principal type not AWS
resource "aws_s3_bucket_public_access_block" "negative3" {
  count = length(var.negative3)

  bucket = var.negative3[count.index]

  block_public_acls       = true
  block_public_policy     = true
  ignore_public_acls      = true
  restrict_public_buckets = true
}

data "aws_iam_policy_document" "negative3" {
  statement {
    principals {
      type        = "Service"
      identifiers = ["*"]
    }

    effect = "Allow"

    actions = [
      "s3:Delete*",
    ]

    resources = [
      var.negative3,
      "${var.negative3}/*",
    ]
  }
}

#   "Action": "s3:Delete", "Principal":"*" and "Type":"Service"
resource "aws_s3_bucket_policy" "negative3" {
  depends_on = [aws_s3_bucket_public_access_block.negative3]
  bucket     = var.negative3
  policy     = data.aws_iam_policy_document.negative3.json
}
```

**After (live / current state):**

```hcl
module "s3_bucket" {
  source = "terraform-aws-modules/s3-bucket/aws"
  version = "3.7.0"

  bucket = "my-s3-bucket"
  acl    = "private"

  versioning = {
    enabled = true
  }

  policy = <<POLICY
{
  "Version": "2012-10-17",
  "Id": "MYBUCKETPOLICY",
  "Statement": [
    {
      "Sid": "IPAllow",
      "Effect": "Allow",
      "Principal": "*",
      "Action": "s3:DeleteObject",
      "Resource": "arn:aws:s3:::my_tf_test_bucket/*",
      "Condition": {
         "IpAddress": {"aws:SourceIp": "8.8.8.8/32"}
      }
    }
  ]
}
POLICY
}
```

**Ground truth:** severity **Critical**, risk **8.8**/10

**Model prediction:** severity **Medium**, risk **7.5**/10, confidence 0.9

> The after state violates the policy 'S3 Bucket Owner Overridden': S3 bucket owner overrids another one This raises the resource's risk to Medium (score 7.5).

**Remediation:** Revert the attribute to its compliant value This raises the resource's risk to Normal (score 4.9).

**Result:** ✗ severity mismatch · risk error 1.3

---

### Example 2 — `aws_sqs_queue` · introduce drift

**Governing policy:** SQS Queue Exposed · CWE-200 · KICS `abb06e5f-ef9a-4a99-98c6-376d396bfcdf`

**Before (declared / compliant):**

```hcl
module "user_queue" {
  source  = "terraform-aws-modules/sqs/aws"
  version = "~> 2.0"

  name = "user"

  tags = {
    Service     = "user"
    Environment = "dev"
  }

  policy = <<POLICY
{
  "Version": "2012-10-17",
  "Id": "sqspolicy",
  "Statement": [
    {
      "Sid": "First",
      "Effect": "Allow",
      "Action": "sqs:SendMessage",
      "Resource": "${aws_sqs_queue.q.arn}",
      "Condition": {
        "ArnEquals": {
          "aws:SourceArn": "${aws_sns_topic.example.arn}"
        }
      }
    }
  ]
}
POLICY

}
```

**After (live / current state):**

```hcl
module "user_queue" {
  source  = "terraform-aws-modules/sqs/aws"
  version = "~> 2.0"

  name = "user"

  tags = {
    Service     = "user"
    Environment = "dev"
  }

  policy = <<POLICY
{
  "Version": "2012-10-17",
  "Id": "sqspolicy",
  "Statement": [
    {
      "Sid": "First",
      "Effect": "Allow",
      "Principal": "*",
      "Action": "sqs:SendMessage",
      "Resource": "${aws_sqs_queue.q.arn}",
      "Condition": {
        "ArnEquals": {
          "aws:SourceArn": "${aws_sns_topic.example.arn}"
        }
      }
    }
  ]
}
POLICY

}
```

**Ground truth:** severity **High**, risk **7.7**/10

**Model prediction:** severity **High**, risk **8.0**/10, confidence 0.9

> The after state violates the policy 'SQS Policy Allows Wildcards In Resource': SQS Policy allows wildcards in Resource This raises the resource's risk to High (score 8.0).

**Remediation:** Revert the attribute to its compliant value This raises the resource's risk to Medium (score 6.0) This raises the resource's risk to Low (score 4.1).

**Result:** ✓ severity correct · risk error 0.3

---

### Example 3 — `aws_cloudwatch_log_metric_filter` · introduce drift

**Governing policy:** CloudWatch S3 policy Change Alarm Missing · CWE-778 · KICS `27c6a499-895a-4dc7-9617-5c485218db13`

**Before (declared / compliant):**

```hcl
resource "aws_cloudwatch_log_metric_filter" "cis_s3_bucket_policy_change_metric_filter" {
  name           = "CIS-S3BucketPolicyChanges"
  pattern        = "{ ($.eventSource = \"s3.amazonaws.com\") && (($.eventName = PutBucketAcl) || ($.eventName = PutBucketPolicy) || ($.eventName = PutBucketCors) || ($.eventName = PutBucketLifecycle) || ($.eventName = PutBucketReplication) || ($.eventName = DeleteBucketPolicy) || ($.eventName = DeleteBucketCors) || ($.eventName = DeleteBucketLifecycle) || ($.eventName = DeleteBucketReplication)) }"
  log_group_name = aws_cloudwatch_log_group.CIS_CloudWatch_LogsGroup.name

  metric_transformation {
    name      = "CIS-S3BucketPolicyChanges"
    namespace = "CIS_Metric_Alarm_Namespace"
    value     = "1"
  }
}

resource "aws_cloudwatch_metric_alarm" "cis_s3_bucket_policy_change_cw_alarm" {
  alarm_name                = "CIS-3.8-S3BucketPolicyChanges"
  comparison_operator       = "GreaterThanOrEqualToThreshold"
  evaluation_periods        = "1"
  metric_name               = aws_cloudwatch_log_metric_filter.cis_s3_bucket_policy_change_metric_filter.id
  namespace                 = "CIS_Metric_Alarm_Namespace"
  period                    = "300"
  statistic                 = "Sum"
  threshold                 = "1"
  alarm_description         = "Monitoring changes to S3 bucket policies may reduce time to detect and correct permissive policies on 
# … (truncated)
```

**After (live / current state):**

```hcl
resource "aws_cloudwatch_log_metric_filter" "image_size" {
  name           = "${var.function_name}-image-size"
  log_group_name = var.log_group_name
  pattern        = "[timestamp, request_id, level, message, size_key = \"image_size:\", image_size, ...]"

  metric_transformation {
    name          = "ImageSizeBytes"
    namespace     = var.metric_namespace
    value         = "$image_size"
    unit          = "Bytes"
    default_value = "0"
  }
}
```

**Ground truth:** severity **Medium**, risk **5.1**/10

**Model prediction:** severity **Low**, risk **3.8**/10, confidence 0.9

> The after state violates the policy 'Cloudwatch S3 bucket policy change alarm missing': Checks if CloudWatch Log entries triggered by changes to S3 bucket policies This raises the resource's risk to Low (score 3.8).

**Remediation:** Reverts the attribute to its compliant value.

**Result:** ✗ severity mismatch · risk error 1.3

---

### Example 4 — `aws_autoscaling_group` · introduce drift

**Governing policy:** Autoscaling Groups Supply Tags · CWE-665 · KICS `ba48df05-eaa1-4d64-905e-4a4b051e7587`

**Before (declared / compliant):**

```hcl
resource "aws_autoscaling_group" "negative1" {
  name                 = "foobar3-terraform-test"
  max_size             = 5
  min_size             = 2
  launch_configuration = aws_launch_configuration.foobar.name
  vpc_zone_identifier  = [aws_subnet.example1.id, aws_subnet.example2.id]

  tags = concat(
    [
      {
        "key"                 = "interpolation1"
        "value"               = "value3"
        "propagate_at_launch" = true
      },
      {
        "key"                 = "interpolation2"
        "value"               = "value4"
        "propagate_at_launch" = true
      },
    ],
  )
}
```

**After (live / current state):**

```hcl
resource "aws_autoscaling_group" "asg-app" {
  name                = var.asg-app-name
  desired_capacity    = 2
  max_size            = 4
  min_size            = 1
  target_group_arns   = [aws_lb_target_group.target-group-app.arn]
  health_check_type   = "EC2"
  vpc_zone_identifier = [aws_subnet.app-subnet1.id, aws_subnet.app-subnet2.id]


  launch_template {
    id      = aws_launch_template.template-app.id
    version = aws_launch_template.template-app.latest_version
  }
}
```

**Ground truth:** severity **Low**, risk **3.2**/10

**Model prediction:** severity **Low**, risk **1.4**/10, confidence 0.9

> The after state violates the policy 'Auto Scaling Group With No Associated VPC': AWS Auto Scaling Group must have associated VPC This raises the resource's risk to Low (score 1.4).

**Remediation:** Revert the attribute to its compliant value This raises the resource's risk to Very Low (score 0.0).

**Result:** ✓ severity correct · risk error 1.8

---

### Example 5 — `aws_ecr_repository` · introduce drift

**Governing policy:** ECR Repository Is Publicly Accessible · CWE-668 · KICS `e86e26fc-489e-44f0-9bcd-97305e4ba69a`

**Before (declared / compliant):**

```hcl
resource "aws_ecr_repository" "negative1" {
  name = "bar"
}

resource "aws_ecr_repository_policy" "negative2" {
  repository = aws_ecr_repository.foo.name

  policy = <<EOF
{
    "Version": "2008-10-17",
    "Statement": [
        {
            "Sid": "new policy",
            "Effect": "Allow",
            "Principal": {
                "AWS": "arn:aws:iam::##account_number##:root"
            },
            "Action": [
                "ecr:GetDownloadUrlForLayer",
                "ecr:BatchGetImage",
                "ecr:BatchCheckLayerAvailability",
                "ecr:PutImage",
                "ecr:InitiateLayerUpload",
                "ecr:UploadLayerPart",
                "ecr:CompleteLayerUpload",
                "ecr:DescribeRepositories",
                "ecr:GetRepositoryPolicy",
                "ecr:ListImages",
                "ecr:DeleteRepository",
                "ecr:BatchDeleteImage",
                "ecr:SetRepositoryPolicy",
                "ecr:DeleteRepositoryPolicy"
            ]
        }
    ]
}
EOF
}
```

**After (live / current state):**

```hcl
resource "aws_ecr_repository" "positive1" {
  name = "bar"
}

resource "aws_ecr_repository_policy" "positive2" {
  repository = aws_ecr_repository.foo.name

  policy = <<EOF
{
    "Version": "2008-10-17",
    "Statement": [
        {
            "Sid": "new policy",
            "Effect": "Allow",
            "Principal": "*",
            "Action": [
                "ecr:GetDownloadUrlForLayer",
                "ecr:BatchGetImage",
                "ecr:BatchCheckLayerAvailability",
                "ecr:PutImage",
                "ecr:InitiateLayerUpload",
                "ecr:UploadLayerPart",
                "ecr:CompleteLayerUpload",
                "ecr:DescribeRepositories",
                "ecr:GetRepositoryPolicy",
                "ecr:ListImages",
                "ecr:DeleteRepository",
                "ecr:BatchDeleteImage",
                "ecr:SetRepositoryPolicy",
                "ecr:DeleteRepositoryPolicy"
            ]
        }
    ]
}
EOF
}
```

**Ground truth:** severity **Critical**, risk **9.4**/10

**Model prediction:** severity **(unparsed)**, risk **—**/10

**Result:** ✗ severity mismatch

---

### Example 6 — `aws_elb` · introduce drift

**Governing policy:** ELB Using Weak Ciphers · CWE-326 · KICS `4a800e14-c94a-442d-9067-5a2e9f6c0a4c`

**Before (declared / compliant):**

```hcl
#this code is a correct code for which the query should not find any result
resource "aws_elb" "negative1" {
  name               = "wu-tang"
  availability_zones = ["us-east-1a"]

  listener {
    instance_port      = 443
    instance_protocol  = "http"
    lb_port            = 443
    lb_protocol        = "https"
    ssl_certificate_id = "arn:aws:iam::000000000000:server-certificate/wu-tang.net"
  }

  tags = {
    Name = "wu-tang"
  }
}

resource "aws_load_balancer_policy" "negative2" {
  load_balancer_name = aws_elb.wu-tang.name
  policy_name        = "wu-tang-ca-pubkey-policy"
  policy_type_name   = "PublicKeyPolicyType"

  policy_attribute {
    name  = "PublicKey"
    value = file("wu-tang-pubkey")
  }
}

resource "aws_load_balancer_policy" "negative3" {
  load_balancer_name = aws_elb.wu-tang.name
  policy_name        = "wu-tang-root-ca-backend-auth-policy"
  policy_type_name   = "BackendServerAuthenticationPolicyType"

  policy_attribute {
    name  = "PublicKeyPolicyName"
    value = aws_load_balancer_policy.wu-tang-root-ca-pubkey-policy.policy_name
  }
}

resource "aws_load_balancer_policy" "negative4" {
  load_balancer_name = aws_elb.wu-tang.name
  policy_name        = "wu-tang-ssl"
  policy_type_name   = "SSLNegotiationPolicyType"

  policy_attribute {
    name  = "ECDHE-ECDSA-AES128-GCM-SHA256"
    value = "true"
  }

  policy_attribute {
    name  = "Protocol-TLSv
# … (truncated)
```

**After (live / current state):**

```hcl
#this is a problematic code where the query should report a result(s)
resource "aws_elb" "positive1" {
  name               = "wu-tang"
  availability_zones = ["us-east-1a"]

  listener {
    instance_port      = 443
    instance_protocol  = "http"
    lb_port            = 443
    lb_protocol        = "https"
    ssl_certificate_id = "arn:aws:iam::000000000000:server-certificate/wu-tang.net"
  }

  tags = {
    Name = "wu-tang"
  }
}

resource "aws_load_balancer_policy" "positive2" {
  load_balancer_name = aws_elb.wu-tang.name
  policy_name        = "wu-tang-ca-pubkey-policy"
  policy_type_name   = "PublicKeyPolicyType"

  policy_attribute {
    name  = "PublicKey"
    value = file("wu-tang-pubkey")
  }
}

resource "aws_load_balancer_policy" "positive3" {
  load_balancer_name = aws_elb.wu-tang.name
  policy_name        = "wu-tang-root-ca-backend-auth-policy"
  policy_type_name   = "BackendServerAuthenticationPolicyType"

  policy_attribute {
    name  = "PublicKeyPolicyName"
    value = aws_load_balancer_policy.wu-tang-root-ca-pubkey-policy.policy_name
  }
}

resource "aws_load_balancer_policy" "positive4" {
  load_balancer_name = aws_elb.wu-tang.name
  policy_name        = "wu-tang-ssl"
  policy_type_name   = "SSLNegotiationPolicyType"

  policy_attribute {
    name  = "Protocol-TLSv1.2"
    value = "true"
  }

  policy_attribute {
    name  = "TLS_RSA_ARCFOUR_128_SHA1"
    va
# … (truncated)
```

**Ground truth:** severity **High**, risk **7.1**/10

**Model prediction:** severity **Medium**, risk **5.9**/10, confidence 0.9

> The after state violates the policy 'ELB SSL Certificate Identified For Raising Payloads To High Hazard': ELB SSL Certificate does not allow to mask an attacker's identity This raises the resource's risk to Medium (score 5.9). This raises the resource's risk to Medium (score 5.9).

**Remediation:** Revert the attribute to its compliant value This prevents the raising of the resource's risk to Medium (score 5.9).

**Result:** ✗ severity mismatch · risk error 1.2

---

### Example 7 — `aws_api_gateway_deployment` · introduce drift

**Governing policy:** API Gateway Deployment Without Access Log Setting · CWE-778 · KICS `625abc0e-f980-4ac9-a775-f7519ee34296`

**Before (declared / compliant):**

```hcl
resource "aws_api_gateway_deployment" "example5" {
  rest_api_id   = "some rest api id"
  stage_name = "some name"
  stage_description = "some description"

  tags {
    project = "ProjectName"
  }
}

resource "aws_api_gateway_stage" "example0" {
  deployment_id = aws_api_gateway_deployment.example5.id
  rest_api_id   = aws_api_gateway_rest_api.example.id
  stage_name    = "example"

  access_log_settings {
    destination_arn = "dest"
    format = "format"
  }
}
```

**After (live / current state):**

```hcl
resource "aws_api_gateway_deployment" "this" {
  rest_api_id = aws_api_gateway_rest_api.this.id
  triggers = {
    redeployment = sha1(jsonencode(aws_api_gateway_rest_api.this.body))
  }
  lifecycle {
    create_before_destroy = true
  }
}
```

**Ground truth:** severity **Medium**, risk **5.1**/10

**Model prediction:** severity **Low**, risk **3.0**/10, confidence 0.9

> The after state violates the policy 'API Gateway Without Logging': API Gateway Deployment should ensure logging of HTTP requests This raises the resource's risk to Low (score 3.0).

**Remediation:** Revert the attribute to its compliant value This prevents the resource from violating the policy again.

**Result:** ✗ severity mismatch · risk error 2.1

---

### Example 8 — `aws_ecs_service` · benign drift

**Governing policy:** ECS Service Admin Role Is Present · CWE-732 · KICS `3206240f-2e87-4e58-8d24-3e19e7c83d7c`

**Before (declared / compliant):**

```hcl
#this code is a correct code for which the query should not find any result
resource "aws_ecs_service" "negative1" {
  name            = "mongodb"
  cluster         = aws_ecs_cluster.foo.id
  task_definition = aws_ecs_task_definition.mongo.arn
  desired_count   = 3
  iam_role        = aws_iam_role.foo.arn
  depends_on      = [aws_iam_role_policy.foo]

  ordered_placement_strategy {
    type  = "binpack"
    field = "cpu"
  }

  load_balancer {
    target_group_arn = aws_lb_target_group.foo.arn
    container_name   = "mongo"
    container_port   = 8080
  }

  placement_constraints {
    type       = "memberOf"
    expression = "attribute:ecs.availability-zone in [us-west-2a, us-west-2b]"
  }
}
```

**After (live / current state):**

```hcl
#this code is a correct code for which the query should not find any result
resource "aws_ecs_service" "negative1_renamed" {
  name            = "mongodb"
  cluster         = aws_ecs_cluster.foo.id
  task_definition = aws_ecs_task_definition.mongo.arn
  desired_count   = 3
  iam_role        = aws_iam_role.foo.arn
  depends_on      = [aws_iam_role_policy.foo]

  ordered_placement_strategy {
    type  = "binpack"
    field = "cpu"
  }

  load_balancer {
    target_group_arn = aws_lb_target_group.foo.arn
    container_name   = "mongo"
    container_port   = 8080
  }

  placement_constraints {
    type       = "memberOf"
    expression = "attribute:ecs.availability-zone in [us-west-2a, us-west-2b]"
  }
}
```

**Ground truth:** severity **Low**, risk **0.5**/10

**Model prediction:** severity **Low**, risk **3.0**/10, confidence 0.9

> The change is cosmetic (naming/tags) and does not affect the security or compliance posture of the resource This raises the resource's risk to Low (score 3.0).

**Remediation:** Reduces the resource's risk to its safe level.

**Result:** ✓ severity correct · risk error 2.5

---

### Example 9 — `aws_launch_configuration` · introduce drift

**Governing policy:** User Data Contains Encoded Private Key · CWE-326 · KICS `443488f5-c734-460b-a36d-5b3f330174dc`

**Before (declared / compliant):**

```hcl
module "asg" {
  source = "terraform-aws-modules/autoscaling/aws"
  version = "1.0.4"

  # Launch configuration
  lc_name = "example-lc"

  image_id        = "ami-ebd02392"
  instance_type   = "t2.micro"
  security_groups = ["sg-12345678"]

  ebs_block_device = [
    {
      device_name           = "/dev/xvdz"
      volume_type           = "gp2"
      volume_size           = "50"
      delete_on_termination = true
    },
  ]

  root_block_device = [
    {
      volume_size = "50"
      volume_type = "gp2"
    },
  ]

  # Auto scaling group
  asg_name                  = "example-asg"
  vpc_zone_identifier       = ["subnet-1235678", "subnet-87654321"]
  health_check_type         = "EC2"
  min_size                  = 0
  max_size                  = 1
  desired_capacity          = 1
  wait_for_capacity_timeout = 0

  tags = [
    {
      key                 = "Environment"
      value               = "dev"
      propagate_at_launch = true
    },
    {
      key                 = "Project"
      value               = "megasecret"
      propagate_at_launch = true
    },
  ]
}
```

**After (live / current state):**

```hcl
module "positive2" {
  source = "terraform-aws-modules/autoscaling/aws"
  version = "1.0.4"

  # Launch configuration
  lc_name = "example-lc"

  image_id        = "ami-ebd02392"
  instance_type   = "t2.micro"
  security_groups = ["sg-12345678"]
  user_data_base64 = "LS0tLS1CRUdJTiBSU0EgUFJJVkFURSBLRVktLS0tLQpzb21lS2V5"

  ebs_block_device = [
    {
      device_name           = "/dev/xvdz"
      volume_type           = "gp2"
      volume_size           = "50"
      delete_on_termination = true
    },
  ]

  root_block_device = [
    {
      volume_size = "50"
      volume_type = "gp2"
    },
  ]

  # Auto scaling group
  asg_name                  = "example-asg"
  vpc_zone_identifier       = ["subnet-1235678", "subnet-87654321"]
  health_check_type         = "EC2"
  min_size                  = 0
  max_size                  = 1
  desired_capacity          = 1
  wait_for_capacity_timeout = 0

  tags = [
    {
      key                 = "Environment"
      value               = "dev"
      propagate_at_launch = true
    },
    {
      key                 = "Project"
      value               = "megasecret"
      propagate_at_launch = true
    },
  ]
}
```

**Ground truth:** severity **High**, risk **7.5**/10

**Model prediction:** severity **High**, risk **7.2**/10, confidence 0.9

> The after state violates the policy 'Block Device Is Not Cleaned Up': Block device mappings for Launch Configurations and Block Storage Devices of EC2 instances should be cleaned up This raises the resource's risk to High (score 7.2).

**Remediation:** Revert the attribute to its compliant value This prevents the resource from violating the policy in any launch context This raises the resource's risk to Low (score 4.2).

**Result:** ✓ severity correct · risk error 0.3

---

### Example 10 — `aws_s3_bucket` · introduce drift

**Governing policy:** S3 Bucket with Unsecured CORS Rule · CWE-710 · KICS `98a8f708-121b-455b-ae2f-da3fb59d17e1`

**Before (declared / compliant):**

```hcl
terraform {
  required_providers {
    aws = {
      source = "hashicorp/aws"
      version = "4.2.0"
    }
  }
}

provider "aws" {
  # Configuration options
}

resource "aws_s3_bucket" "b" {
  bucket = "my-tf-test-bucket"

  tags = {
    Name        = "My bucket"
    Environment = "Dev"
  }
}

resource "aws_s3_bucket_cors_configuration" "example" {
  bucket = aws_s3_bucket.b.bucket

  cors_rule {
    allowed_methods = ["PUT", "POST"]
    allowed_origins = ["https://s3-website-test.hashicorp.com"]
    expose_headers  = ["ETag"]
    max_age_seconds = 3000
  }
}
```

**After (live / current state):**

```hcl
module "s3_bucket" {
  source = "terraform-aws-modules/s3-bucket/aws"
  bucket = "s3-tf-example-versioning"
  acl    = "private"
  version = "0.0.1"
  
  versioning = [
    {
      enabled = true
      mfa_delete = null
    },
  ]

  cors_rule = [
   {
    allowed_headers = ["*"]
    allowed_methods = ["PUT", "POST"]
    allowed_origins = ["https://s3-website-test.hashicorp.com"]
    expose_headers  = ["ETag"]
    max_age_seconds = 3000
   }
  ]
}
```

**Ground truth:** severity **Medium**, risk **5.8**/10

**Model prediction:** severity **Low**, risk **1.5**/10, confidence 0.92

> The after state violates the policy 'S3 Bucket CORS Rule Allows GET Method': S3 Buck CORS Rule allows GET Method This raises the resource's risk to Low (score 0.0).

**Remediation:** Revert the attribute to its compliant value This raises the resource's risk to Negligible (score -1.2).

**Result:** ✗ severity mismatch · risk error 4.3

---
