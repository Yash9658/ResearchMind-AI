# PulseGrid Local Development and CI Guide

## 1. Local Docker Environment
Engineers bootstrap the full PulseGrid stack locally via Docker Compose, launching PostgreSQL 16, Redis 7, mock Kafka/webhook receivers, the API service, and the web client. Developers copy `.env.example` to `.env`, apply schema migrations, and run idempotent fixture seeding scripts before starting live request testing.

Local API instances default to port `8080` with hot reload enabled and structured JSON logs printed to stdout. Redis rate limits remain enabled locally so developers exercise the exact same `429` headers and fallback behavior tested in staging.

## 2. Continuous Integration Pipeline Gates
Every pull request targeting `main` runs five mandatory automated checks before merge protection allows approval:
1. Type checking and static lint analysis with zero warnings permitted.
2. Unit and API integration tests running against ephemeral PostgreSQL and Redis service containers.
3. Dependency vulnerability and secret-scanning checks blocking leaked tokens or critical CVEs.
4. Production container image builds verifying non-root user execution and healthcheck definitions.
5. Smoke test execution confirming `/healthz` and `/readyz` respond with HTTP `200` within `10 seconds`.

Pull requests failing any gate cannot bypass merge protection without documented incident-commander sign-off.

## 3. Staging Promotion and Feature Flags
Merges to `main` deploy automatically to the shared staging cluster within `15 minutes` using the standard Helm chart. New endpoints ship behind workspace-scoped feature flags defaulting to `false`, allowing QA verification against seeded test tenants before enabling progressive canary rollouts in production.
