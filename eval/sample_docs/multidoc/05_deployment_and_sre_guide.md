# PulseGrid Deployment and SRE Guide

## 1. Helm Chart and Kubernetes Autoscaling
Production workloads deploy to Amazon EKS using internal Helm chart `pulsegrid-api v2.14.3` stored in the OCI registry. Each API pod requests `500m` CPU and `768 MiB` memory, runs as non-root UID `10001`, and exposes liveness/readiness endpoints on port `8080` (`/healthz` and `/readyz`).

Horizontal Pod Autoscaling (HPA) regulates API capacity between `minReplicas=3` and `maxReplicas=24`, targeting average CPU utilization of `65%`. Scale-up permits doubling pod count every `60 seconds`, whereas scale-down applies a `300-second` stabilization window to prevent flapping after burst traffic. Operators modifying `maxReplicas` must cross-check PostgreSQL connection budgets against PgBouncer (`PGBOUNCER_DEFAULT_POOL=40` under transaction pooling) so pod fan-out never exhausts database connections during traffic surges.

## 2. Progressive Canary Rollouts
Release promotion is managed by Argo Rollouts rather than raw Kubernetes rolling updates. New container images advance through four gated canary weights: `5%`, `25%`, `50%`, and `100%` of live ingress traffic. Each step pauses for `10 minutes` while automated analysis queries Prometheus for error ratios and tail latency.

Automatic rollback triggers immediately if HTTP `5xx` error ratio exceeds `1.0%` over two consecutive `2-minute` windows, if readiness probes fail on more than `20%` of canary pods, or if p99 latency exceeds `850 ms` relative to the stable baseline. Emergency hotfixes may skip the `50%` pause only with documented approval from the Engineering Manager on call.

## 3. Monitoring, Prometheus Alerts, and SLOs
PulseGrid guarantees a `99.95%` monthly availability Service Level Objective (SLO) for core API endpoints, translating to an error budget of `43.8 minutes` of total downtime equivalent per 30-day rolling month. Teams burning more than `20%` of the monthly budget in under `24 hours` enter a temporary release freeze dedicated to reliability work.

Critical Prometheus alerts page the primary SRE rotation via PagerDuty:
- `HighP99Latency`: Fires when rolling p99 API latency exceeds `850 ms` for `5m` (`for: 5m`). Investigate Redis hit rate, slow PostgreSQL statements, and downstream Kafka producer backpressure.
- `StripeWebhookBacklog`: Fires after `5` consecutive webhook delivery failures in the billing service.
- `PgBouncerWaitingClients`: Fires when queued client connections exceed `15` for `2m`, serving as an early warning ahead of pool exhaustion.

## 4. Redis Operational Guidelines
Production Redis runs as a `3-node` replicated cluster with AOF persistence disabled for ephemeral cache shards and enabled for rate-limit state shards. Cache keys must always declare explicit TTLs—never persist unbounded keys without expiration. During migrations or key schema renames, deploy dual-read fallbacks first so deployments never flush hot prefixes globally.

Memory usage alerts trigger at `75%` warning and `88%` critical thresholds, with eviction policy `allkeys-lru` restricted exclusively to cache shards (`maxmemory-policy noeviction` for rate-limit keys so quotas cannot silently reset under pressure).

## 5. Backup Verification and Disaster Recovery
PostgreSQL continuous WAL archiving pushes encrypted backups to cross-region object storage every `5 minutes`, enabling Point-in-Time Recovery (PITR) with a `15-minute` RPO and `45-minute` RTO. An automated restore drill executes every Sunday at `03:00 UTC` into an isolated VPC, validating table checksums and running smoke queries against synthetic workspace fixtures. Failed restore drills open a `SEV-2` ticket automatically before Monday standup.
