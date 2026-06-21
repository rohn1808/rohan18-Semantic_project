resource "aws_security_group" "database" {
  name        = "database-sg"
  description = "Security group for RDS database — restricted access"
  vpc_id      = "vpc-0123456789abcdef0"

  ingress {
    from_port       = 5432
    to_port         = 5432
    protocol        = "tcp"
    security_groups = [aws_security_group.web.id]
    description     = "Allow PostgreSQL from web tier only"
  }

  egress {
    from_port   = 0
    to_port     = 0
    protocol    = "-1"
    cidr_blocks = ["0.0.0.0/0"]
  }

  tags = {
    Environment = "prod"
    Tier        = "database"
  }
}
