# PulseGrid Billing and Stripe Integration Spec

## 1. Subscription Plans and Proration Rules
PulseGrid bills workspaces monthly or annually in USD or EUR using Stripe Subscriptions. Active tiers include `Starter` (`$29/seat/month`), `Growth` (`$79/seat/month`), and `Enterprise` (custom annual contract). Seat changes take effect immediately inside the application while Stripe computes time-weighted proration down to the exact second.

Upgrading mid-cycle generates an immediate pending invoice item credited with the unused portion of the prior plan. Downgrading reduces seat allocations at the start of the next billing period (`proration_behavior=none`) unless an administrator submits an exception request approved by Finance. Annual contracts default to prepaid invoicing with Net-30 payment terms.

## 2. Webhook Verification and Idempotency
All Stripe webhook events arrive at `POST /webhooks/stripe` and must pass HMAC signature verification over the raw request body prior to JSON parsing. Timestamp drift tolerance is configured via `STRIPE_WEBHOOK_TOLERANCE_SEC=300`; payloads older than five minutes are rejected with HTTP `400` and logged as `stripe.webhook.stale_timestamp`.

Because Stripe retries webhooks on timeouts and transient `5xx` responses for up to `72 hours`, every incoming `evt_*` identifier is inserted into PostgreSQL table `stripe_webhook_events` under a unique primary key constraint before mutating subscription state. Duplicate deliveries immediately return HTTP `200` with `{"duplicate": true}` without re-running entitlement logic. Out-of-order updates are prevented by comparing the incoming event Unix timestamp against `subscriptions.last_stripe_event_created`.

## 3. Failed Payment Dunning and Grace Periods
When an automatic renewal charge fails, the workspace enters status `PAST_DUE` rather than shutting off access immediately. Automated email reminders and card retries follow a fixed dunning schedule of `3, 7, and 14 days` after the initial failed attempt.

During the first `14 days`, existing read and write API traffic continues normally while administrators see a persistent billing banner inside the dashboard. If payment still fails on day `14`, the workspace transitions to `SUSPENDED`: write mutations return HTTP `402` with error code `ERR_BILL_2041`, while read-only data export remains accessible for `30 additional days` before automated archival begins.

## 4. Invoicing, Tax Handling, and VAT Compliance
Generated invoices use sequential identifiers formatted as `INV-YYYY-NNN` (for example, reference sample `INV-2026-884` for Q3 audit reconciliation). PDF copies are rendered asynchronously, stored in encrypted object storage for `7 years`, and emailed to the billing contact recorded on the workspace account.

European Union business customers supplying a validated VIES tax identifier qualify for `0%` reverse-charge VAT, annotated on invoice footers as `VAT Reverse Charge — Article 196`. Invalid or unverified VAT identifiers fall back to the customer's country statutory rate until re-validated. All finalized invoice mutations publish structured financial ledger events downstream to Kafka topic `events.ingest.v3` so revenue dashboards remain reconciled with Stripe settlements.

## 5. Redis Caching, Quotas, and Refunds
Workspace plan entitlement lookups are cached in Redis under key `billing:entitlement:{workspace_id}` with a `120-second` TTL and invalidated immediately whenever a `customer.subscription.updated` or `invoice.payment_failed` webhook commits. If Redis is temporarily unreachable, the billing middleware fails open to PostgreSQL with a `2-second` query timeout to prevent blocking paid API requests.

Refunds above `$500` require dual approval from a `FINANCE_ADMIN` role and trigger a corresponding credit note linked to the original invoice ID. Partial refunds adjust usage-based overage lines only after confirming the overage period is closed. Webhook processing failures breaching `5` consecutive attempts page the on-call payments engineer via Prometheus alert `StripeWebhookBacklog`.
