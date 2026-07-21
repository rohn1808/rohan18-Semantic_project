"""
Live demo — runs the trained severity classifier on a few Terraform changes and
prints the predicted severity + confidence. Use this to demonstrate the model.

    python demo_classifier.py
"""

from backend.classifier.severity_classifier import _DEFAULT_MODEL, load_model, predict, train

EXAMPLES = [
    (
        "S3 bucket public-access protection switched OFF (production)",
        "aws_s3_bucket_public_access_block",
        'resource "aws_s3_bucket_public_access_block" "b" {\n  block_public_acls   = true\n  block_public_policy = true\n  restrict_public_buckets = true\n}',
        'resource "aws_s3_bucket_public_access_block" "b" {\n  block_public_acls   = false\n  block_public_policy = false\n  restrict_public_buckets = false\n}',
    ),
    (
        "RDS database storage encryption removed",
        "aws_db_instance",
        'resource "aws_db_instance" "d" {\n  allocated_storage = 20\n  storage_encrypted = true\n}',
        'resource "aws_db_instance" "d" {\n  allocated_storage = 20\n  storage_encrypted = false\n}',
    ),
    (
        "EBS volume encryption removed",
        "aws_ebs_volume",
        'resource "aws_ebs_volume" "v" {\n  size      = 40\n  encrypted = true\n}',
        'resource "aws_ebs_volume" "v" {\n  size      = 40\n  encrypted = false\n}',
    ),
]


def main() -> None:
    if not _DEFAULT_MODEL.exists():
        print("No saved model found — training it first (a few seconds)...\n")
        train()
    print("Loading trained classifier...\n")
    model = load_model()
    print("=" * 66)
    print("  LIVE SEVERITY CLASSIFICATION — Terraform drift")
    print("=" * 66)
    for title, rtype, before, after in EXAMPLES:
        r = predict(model, rtype, before, after)
        print(f"\n▶ {title}")
        print(f"   resource : {rtype}")
        print(f"   PREDICTED SEVERITY : {r['severity']}   (confidence {r['confidence']:.0%})")
        probs = "  ".join(f"{k}:{v:.0%}" for k, v in r["probabilities"].items())
        print(f"   probabilities: {probs}")
    print("\n" + "=" * 66)
    print("  Model: calibrated linear SVM · trained on 8,559 grounded examples")
    print("  Evaluated on 156 unseen-policy cases (leakage-free)")
    print("=" * 66)


if __name__ == "__main__":
    main()
