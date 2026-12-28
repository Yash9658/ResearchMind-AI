# PulseGrid Auth and RBAC Runbook

## 1. Overview and Token Architecture
PulseGrid authenticates external API consumers, browser sessions, and internal microservices using asymmetric RS256 JSON Web Tokens (JWTs) issued by the `identity-api` service. Public signing keys are exposed at `/.well-known/jwks.json` with a cache header of `Cache-Control: public, max-age=600`.

Access tokens remain valid for `15 minutes` (`ACCESS_TOKEN_TTL_SEC=900`), while opaque refresh tokens last `14 days` (`REFRESH_TOKEN_TTL_SEC=1209600`) and are stored hashed with SHA-256 in PostgreSQL table `refresh_tokens`. Presenting a previously rotated refresh token triggers reuse detection, immediately revoking the entire token family for that user and emitting audit event `auth.refresh.reuse_detected`.

## 2. Signing Key Rotation Procedure
Signing keys rotate automatically on a rolling schedule controlled by `KID_ROTATION_HOURS=24`. During rotation, both the newly minted active key and the two preceding keys remain published in the JWKS document for a `36-hour` grace window so in-flight tokens validate cleanly without forced logouts.

If an emergency compromise is suspected, operators must trigger manual revocation via `pgctl auth rotate-keys --revoke-previous --reason INC-REF`. Emergency rotation clears the grace window immediately and forces clients to obtain fresh tokens on their next API call. Services caching JWKS keys must refresh within `60 seconds` upon encountering an unknown `kid` header.

## 3. Common Auth Error Codes and Remediation
Clients encountering authentication failures receive structured JSON errors containing an internal code and correlation ID:

- `ERR_AUTH_4011`: Expired access token. Clients should call `POST /v4/auth/refresh` once before forcing interactive login.
- `ERR_AUTH_4014`: Invalid audience (`aud`) claim. Confirm the request targets the environment matching the token issuer (`api.pulsegrid.io` vs. `staging-api.pulsegrid.io`).
- `ERR_AUTH_4017`: Unknown or revoked signing key identifier (`kid`). Verify that the downstream verifier did not pin a stale JWKS snapshot and check Redis key `auth:jwks:version`.
- `ERR_AUTH_4032`: Insufficient role-based permission for the requested workspace resource. Inspect the user's effective role bindings in `workspace_memberships`.

When debugging `ERR_AUTH_4017`, never disable signature verification in staging or production. Instead, compare the token header `kid` against the live JWKS response and restart stalled verifier pods only after confirming the new key appears in the endpoint.

## 4. Role-Based Access Control and Service Accounts
Workspace permissions follow four hierarchical roles: `OWNER`, `ADMIN`, `EDITOR`, and `VIEWER`. Role assignments propagate across edge gateways within `5 seconds` via Redis pub/sub channel `auth:rbac:invalidate`. Only `OWNER` accounts may delete a workspace, manage billing contacts, or assign another `OWNER`.

Non-human automation uses scoped service accounts prefixed with `svc_` (for example, `svc_ci_deployer`). Service account API secrets expire every `90 days` by default (`SERVICE_TOKEN_MAX_DAYS=90`), cannot be converted into interactive browser sessions, and require explicit IP allowlists when holding `ADMIN` permissions. Every secret creation and revocation emits an immutable record to the audit stream `events.audit.v1`.

## 5. SAML 2.0 Single Sign-On and Edge Rate Limits
Enterprise workspaces configure SAML 2.0 SSO using Assertion Consumer Service (ACS) URL `https://auth.pulsegrid.io/saml/acs/{workspace_id}` and entity ID `urn:pulsegrid:saml:prod`. Assertions must include both `email` and `groups` attributes and enforce clock skew tolerance of at most `120 seconds`.

Login and token-refresh endpoints enforce strict per-tenant sliding-window rate limits backed by Redis keyspace `auth:rl:{tenant_id}:{bucket}` to mitigate credential stuffing. Default limits permit `30` login attempts per minute per IP and `120` token refreshes per minute per tenant. Breaches return HTTP `429` with a `Retry-After` header and metric `auth_rate_limit_rejections_total`.
