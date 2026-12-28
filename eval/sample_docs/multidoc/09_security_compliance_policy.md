# PulseGrid Security and Compliance Policy

## 1. Encryption and Key Management
All customer data at rest in PostgreSQL, object storage, and encrypted backups uses AES-256 managed through regional KMS customer-managed keys rotated annually. Network traffic across public edges and internal east-west Kubernetes pods enforces TLS 1.3 minimum; plaintext HTTP connections redirect permanently to HTTPS or drop at the ingress controller.

Application secrets live inside a managed secrets vault injected at pod startup and never appear in container images, `.env` commits, or CI logs. Production engineers have zero standing write access to customer databases; break-glass access requires manager approval, MFA verification, and expires automatically after `2 hours`.

## 2. Vulnerability Remediation SLAs
Container images and language dependencies undergo automated scanning on every pull request and nightly rebuild. Remediation deadlines depend on CVSS severity:
- **Critical (9.0–10.0):** Patch and deploy within `48 hours`.
- **High (7.0–8.9):** Patch within `7 calendar days`.
- **Medium (4.0–6.9):** Patch within `30 calendar days`.
- **Low (0.1–3.9):** Track in standard quarterly maintenance backlog.

Quarterly RBAC access reviews verify least-privilege membership across `OWNER` and `ADMIN` bindings, and all dormant internal accounts inactive for `60 days` are automatically deactivated.

## 3. Audit Logging and Security Reporting
Immutable audit events capture logins, role modifications, token revocations, and export downloads, retained in cold encrypted storage for `365 days` to support internal compliance reviews and customer evidence requests. Suspected security incidents trigger escalation to the on-call security lead within `15 minutes` of initial detection.
