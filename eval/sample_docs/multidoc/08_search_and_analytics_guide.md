# PulseGrid Search and Analytics Guide

## 1. Search Index Topology
Interactive log and event search inside the PulseGrid dashboard runs on a multi-AZ OpenSearch cluster separate from primary PostgreSQL OLTP tables. Daily time-series indices rotate automatically under alias `logs-write`, sized at `3` primary shards and `1` replica shard targeting `20–30 GB` per shard for balanced heap usage.

Queries spanning more than `30 days` automatically route to warm compressed shards backed by object storage. Heavy aggregations enforce a strict `10-second` query timeout (`SEARCH_TIMEOUT_MS=10000`) and cap concurrent expensive queries per tenant using Redis semaphore keys.

## 2. Reindexing and Cache Invalidation
Mapping updates require creating a fresh index version, enabling dual-write from stream consumers, backfilling historical slices, and atomically swapping the read alias once document counts match within `0.01%`. Direct in-place mapping deletions are blocked by cluster policy.

Top dashboard summary widgets cache aggregated metrics in Redis for `45 seconds` to absorb repetitive browser polling during incident reviews. Cache invalidation hooks run asynchronously after batch compaction finishes so charts reflect corrected backfill totals without overloading search replicas.

## 3. Latency Targets and Guardrails
Dashboard search targets a p50 latency under `120 ms` and p95 latency under `600 ms` across standard `7-day` queries. Unbounded leading-wildcard regex queries are rejected with HTTP `400` (`ERR_SEARCH_4008`) to protect cluster CPU from pathological backtracking. Tenants exceeding `60` search queries per minute receive HTTP `429` with `Retry-After` guidance.
