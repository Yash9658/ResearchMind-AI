# PulseGrid API Release Notes (v4 Series)

## 1. Release v4.2.0 (November 2026)
- **Cursor pagination standardization:** All high-volume list endpoints (`/v4/events`, `/v4/audit-logs`, `/v4/invoices`) now standardize on opaque cursor pagination returning `next_cursor` and `has_more`, with a strict maximum page size of `limit=100` (default `25`). Legacy `offset` parameters are deprecated on these routes and will be rejected after sunset.
- **Rate-limit headers:** Responses now include RFC-aligned `X-RateLimit-Limit`, `X-RateLimit-Remaining`, and `X-RateLimit-Reset` (Unix epoch seconds). Requests exceeding tenant quotas receive HTTP `429` with structured body error code `ERR_API_4290` and a `Retry-After` integer header.
- **SDK compatibility:** JavaScript/TypeScript clients must upgrade to `@pulsegrid/sdk >= 4.2.0` to take advantage of automatic cursor iteration and jittered `429`/`503` backoff. Python clients require `pulsegrid-py >= 4.1.2` for jittered retry safety.

## 2. Release v4.1.5 (October 2026)
- **Deprecations and Sunset headers:** Legacy v3 endpoints (`/v3/workspaces`, `/v3/usage`) now emit `Deprecation: true` alongside `Sunset: 2027-03-01` HTTP headers so integrators receive machine-readable migration notices. Complete v3 shutdown is scheduled for March 1, 2027.
- **Auth observability improvements:** Added clearer diagnostic context to `ERR_AUTH_4017` responses indicating whether a signing key expired normally or was manually revoked, without leaking internal JWKS key material.
- **Bug fixes:** Fixed webhook timestamp parsing for clients emitting fractional ISO-8601 offsets and eliminated sporadic duplicate invoice line items on concurrent seat-update calls.

## 3. Release v4.0.0 — Breaking Changes (August 2026)
- **Authentication header enforcement:** Removed query-parameter API keys (`?api_key=...`) entirely across all public endpoints. Requests must supply `Authorization: Bearer <token>`; legacy query keys return HTTP `401`.
- **Canonical error envelope:** Unified all `4xx`/`5xx` JSON error bodies under `{ "error": { "code", "message", "correlation_id" } }`, removing inconsistent top-level `msg` and `detail` fields.
- **Timestamp format:** Standardized every API response timestamp to UTC ISO-8601 ending in `Z` (`2026-08-19T09:15:30Z`), eliminating local-timezone offset variations.
- **Webhook signature header:** Renamed `X-PG-Signature` to `X-PulseGrid-Signature-256` with HMAC-SHA256 hex digest verification. Dual signing remains active only for workspaces migrating off v3 webhooks prior to `2027-03-01`.

## 4. Migration Checklist for Integrators
Teams upgrading from `v3.x` to `v4.2.0` should execute the following steps in staging before cutting over production traffic:
1. Replace query-string credentials with `Authorization: Bearer <token>` headers and rotate any `svc_` service account tokens exposed in historical logs.
2. Switch list loops from `offset`/`page` counters to `next_cursor` until `has_more` returns `false`, capping requests at `limit=100`.
3. Update client error parsers to inspect `error.code` (such as `ERR_API_4290` or `ERR_AUTH_4017`) and respect `X-RateLimit-Reset` plus jittered backoff on HTTP `429` and `503`.
4. Upgrade client libraries to `@pulsegrid/sdk >= 4.2.0` or `pulsegrid-py >= 4.1.2`.
5. Validate removal of any `/v3/*` routes ahead of `Sunset: 2027-03-01`.
