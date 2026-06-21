FROM alpine:3.19

ARG TERRAFORM_VERSION=1.8.4

RUN apk add --no-cache curl unzip ca-certificates && \
    curl -fsSL "https://releases.hashicorp.com/terraform/${TERRAFORM_VERSION}/terraform_${TERRAFORM_VERSION}_linux_amd64.zip" \
         -o /tmp/terraform.zip && \
    unzip /tmp/terraform.zip -d /usr/local/bin/ && \
    rm /tmp/terraform.zip && \
    terraform version

# Sandbox user — no root
RUN addgroup -S sandbox && adduser -S sandbox -G sandbox
USER sandbox

WORKDIR /workspace

# Entrypoint is called by the backend sandbox controller per-request
CMD ["sh"]
