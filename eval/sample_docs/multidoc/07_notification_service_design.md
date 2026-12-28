# PulseGrid Notification Service Design

## 1. Delivery Channels and Queue Architecture
The notification worker delivers transactional emails, SMS security alerts, and outbound customer webhooks asynchronously. Producers enqueue JSON jobs into regional SQS queues segmented by urgency: `notify.critical` for password resets and MFA challenges, and `notify.standard` for weekly usage digests and billing reminders.

Each delivery job carries a unique `notification_id` stored in Redis under key `notify:dedup:{notification_id}` with a `24-hour` TTL so worker restarts never send duplicate emails or SMS codes. If Redis is degraded, workers fall back to PostgreSQL table `notification_deliveries` using a unique constraint on `notification_id`.

## 2. Outbound Customer Webhooks and Retries
Customer-registered webhooks receive signed HTTP `POST` callbacks containing header `X-PulseGrid-Signature-256` and timestamp header `X-PulseGrid-Timestamp`. Target endpoints must acknowledge receipt with HTTP `2xx` within `5 seconds` (`WEBHOOK_TIMEOUT_MS=5000`); slower connections are aborted to protect worker thread pools.

Failed webhook deliveries retry using exponential backoff across `6` attempts spanning roughly `12 hours` (`30s`, `2m`, `10m`, `1h`, `3h`, `8h`). Endpoints failing consecutively for `72 hours` are automatically disabled until a workspace `ADMIN` re-enables them inside the settings dashboard.

## 3. Template Versioning and Rate Limits
Email and SMS templates are version-controlled under `templates/v2/` with localized fallbacks defaulting to `en-US`. Per-recipient rate limits cap non-critical notification emails at `10` messages per hour and SMS challenges at `5` messages per `15 minutes` to prevent abuse and carrier throttling. Bounce notifications from the upstream mail provider mark addresses `SUPPRESSED` automatically after `2` hard bounces.
