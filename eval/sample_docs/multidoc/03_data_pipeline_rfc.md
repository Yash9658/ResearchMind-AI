# PulseGrid Data Pipeline RFC

## 1. Ingestion Topology and Kafka Topics
PulseGrid collects product telemetry, billing ledger updates, and security audit records through a unified event-streaming backbone built on Apache Kafka and Apache Iceberg. Producers publish Avro-encoded messages to primary topic `events.ingest.v3`, partitioned into `12` partitions keyed by `workspace_id` to guarantee per-workspace ordering without hot-spotting single consumers.

Messages carry a mandatory envelope containing `event_id`, `workspace_id`, `schema_version`, `event_ts`, and `producer_service`. Downstream stream processors execute idempotent deduplication over a rolling `24-hour` window using RocksDB state stores backed by durable S3 checkpoints. Consumers committing offsets ahead of sink confirmation are strictly prohibited.

## 2. Micro-Batching, Flush Intervals, and Latency Targets
The Iceberg writer service buffers validated events in memory before flushing Parquet files to object storage. Flush triggers operate on whichever threshold arrives first: `BATCH_FLUSH_MS=2500` milliseconds, `32 MB` compressed payload size, or `50000` records per partition buffer.

Tuning `BATCH_FLUSH_MS=2500` balances end-to-end dashboard freshness against small-file proliferation in object storage. Lowering the flush interval below `1000 ms` increases S3 `PUT` API costs and Iceberg metadata commit contention during high-traffic spikes, whereas raising it above `10000 ms` violates the product SLA requiring analytics updates within `15 seconds` of ingestion.

## 3. Dead-Letter Queue and Malformed Events
Events failing Avro schema validation, missing required workspace identifiers, or exceeding the `512 KB` maximum record size are never dropped silently. After `3` transient retry attempts with exponential backoff (`200 ms`, `800 ms`, `3200 ms`), unprocessable payloads are routed to dead-letter queue topic `dlq.ingest.v3` enriched with `error_code`, `failed_stage`, and `original_offset` headers.

On-call data engineers receive a warning alert whenever `dlq.ingest.v3` accumulates more than `100` messages within a `10-minute` interval. Messages in `dlq.ingest.v3` are retained for `30 days` so schema fixes can be validated against real offending payloads before replaying corrected records.

## 4. Apache Iceberg Compaction and Retention
Uncompacted streaming writes accumulate small Parquet files that degrade analytical query latency. A scheduled Spark maintenance job executes bin-pack compaction every `6 hours`, targeting `target-file-size-bytes=134217728` (`128 MB`) across partitions updated in the preceding `48 hours`.

Snapshot expiration runs daily, retaining `7 days` of historical Iceberg snapshots to support point-in-time debugging and rollback. Orphan file cleanup deletes unreferenced Parquet fragments older than `72 hours`, avoiding race conditions with long-running analytical readers or backfill tasks.

## 5. Schema Evolution and Backfill Procedure
Backward-compatible changes (adding nullable columns with defaults or widening integer types) deploy automatically after passing Confluent Schema Registry checks. Breaking changes—such as renaming fields, removing required keys, or narrowing types—require publishing a new major topic version (for example, `v4`) alongside dual-write migration for at least `14 days`.

Historical reprocessing uses the pipeline CLI tool with explicit time bounds: `pg-pipe backfill --topic events.ingest.v3 --replay-window 2026-09-01T00:00Z/2026-09-02T00:00Z --concurrency 4`. Backfill workers write into a staging namespace before running row-count and checksum parity checks; operators must never point `--replay-window` directly at live production partitions without verifying PostgreSQL sink capacity and Redis rate limits first.
