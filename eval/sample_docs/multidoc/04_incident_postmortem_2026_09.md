# Incident Postmortem: INC-2026-0914

## 1. Executive Summary
- **Incident ID:** `INC-2026-0914`
- **Date:** September 14, 2026
- **Severity:** SEV-1 (major production API degradation)
- **Peak Customer Impact:** `18.4%` HTTP `503` error rate on core read/write APIs
- **Duration / MTTR:** `47 minutes` (`14:12 UTC` to `14:59 UTC`)
- **Primary Trigger:** PostgreSQL connection pool exhaustion following a sudden burst of uncached retry traffic

No customer data was lost or corrupted, and webhook events buffered cleanly in Stripe and Kafka queues throughout the outage window.

## 2. Detailed UTC Timeline
- **14:06 UTC:** Automated deployment rolled out `pulsegrid-api v2.14.2` to `us-east-1`, unintentionally clearing a hot Redis prefix used for workspace metadata lookups.
- **14:12 UTC:** Cache misses surged `14x` against primary PostgreSQL. API pods quickly saturated per-pod connection pools (`PG_POOL_MAX=18`), pushing total active backend connections past PgBouncer capacity. Prometheus alert `HighP99Latency` fired at `14:13 UTC`.
- **14:18 UTC:** On-call SRE declared SEV-1 (`INC-2026-0914`) and paused ongoing canary promotion. Requests waiting on PgBouncer timed out after `5 seconds`, returning HTTP `503` and provoking aggressive client retries lacking jitter.
- **14:29 UTC:** Database engineer temporarily capped non-critical analytics batch workers and raised `PGBOUNCER_DEFAULT_POOL=40` (previously `22`), preventing immediate lockups on authentication queries.
- **14:41 UTC:** SRE rolled back the offending Redis prefix change and reduced `PG_POOL_MAX` per pod via emergency config patch while re-enabling edge rate limiting on bursty tenant keys.
- **14:59 UTC:** Error rate returned below `0.1%`, p99 latency dropped from `4,120 ms` to `240 ms`, and the incident was resolved.

## 3. Root Cause Analysis
Three compounding factors converted a minor cache-invalidation bug into a `47-minute` outage:
1. **Unbounded pod-to-database fan-out:** Horizontal scaling multiplied `PG_POOL_MAX=18` across `24` burst pods (`432` theoretical client slots) against a PgBouncer pool sized for only `22` server connections (`PGBOUNCER_DEFAULT_POOL`).
2. **Thundering-herd retries:** Client SDK releases prior to `v4.1.2` retried HTTP `503` responses with fixed `250 ms` spacing and zero jitter, amplifying load during saturation.
3. **Cold-prefix deployment hazard:** A config key rename flushed Redis workspace caches globally instead of dual-reading old and new key versions.

## 4. Action Items and Owners
- **AI-101 (Done):** Introduce dual-read Redis key migrations with a `24-hour` overlap before deprecating legacy cache prefixes. Owner: Platform Core.
- **AI-102 (Done):** Cap per-pod database pools to `PG_POOL_MAX=8` in Helm defaults and increase `PGBOUNCER_DEFAULT_POOL=40` with transaction pooling enabled. Owner: SRE Database Team.
- **AI-103 (Done):** Add randomized exponential backoff and jitter to `pulsegrid-py` and `@pulsegrid/sdk`, enforcing minimum retry delay floors on HTTP `429` and `503`. Owner: SDK Team.
- **AI-104 (In Progress):** Add synthetic cache-cold load tests to the pre-release pipeline simulating `0%` Redis hit rate against staging PgBouncer before promoting releases. Owner: QA Reliability.

## 5. Lessons Learned
Our SLO monthly error budget (`43.8 minutes` at `99.95%` availability) was fully consumed in a single event (`47 minutes` total outage). Alerting detected the spike rapidly within `60 seconds` of cache flush, confirming observability health, while pool sizing math and retry jitter needed architectural hardening rather than ad-hoc scaling.
