# Acme Cloud — Product Overview

Acme Cloud is a managed platform for deploying and scaling containerized applications without managing servers.

## Key features

- **One-click deploys** from a GitHub repository.
- **Autoscaling** based on CPU and request volume.
- **Managed databases** — PostgreSQL, MySQL, and Redis.
- **Observability** — built-in logs, metrics, and alerting.
- **Preview environments** spun up automatically for every pull request.

## How it works

You connect a Git repository, Acme Cloud detects the stack, builds a container image, and deploys it behind a load balancer with a free TLS certificate. Each push triggers a new build and a zero-downtime rolling deploy.

## Limits

- The Starter plan supports up to 3 services and 1 GB of memory per service.
- The Growth plan supports up to 25 services and 8 GB of memory per service.
- Enterprise has no hard service limits and supports dedicated infrastructure.

## Integrations

Acme Cloud integrates with GitHub, GitLab, Slack (deploy notifications), and Datadog (metrics export).
