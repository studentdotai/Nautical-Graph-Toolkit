# Security Threat Model: `<System or Feature Name>`

- **Repository / Component**: `<repo-name / module-path>`
- **Last Reviewed**: `<YYYY-MM-DD>`
- **Architecture Stack**: `<e.g., Flutter Mobile + Angular Web + Django/DRF API + PostgreSQL/Redis/Celery>`
- **Security Classification**: `<Confidential / Multi-Tenant Production>`
- **Run Mode & Boundary Profile**: `<Web service (Profile A) / CLI or local pipeline (Profile B) / LLM-RAG (Profile C) / mix>`
- **Attacker Capabilities**: `<who can reach which entry points, and what they control>`
- **Attacker Non-Capabilities**: `<what is out of reach, e.g. no network access to loopback services>`
- **Key Assumptions (confirmed / unconfirmed)**: `<1–3 assumptions that drive the ranking, and whether the user confirmed them>`

---

## 1. Scope & Crown-Jewel Assets

| Asset ID | Asset Name | Tier (`1-3`) | Storage / Runtime Location | Security Properties (`C / I / A`) |
| :--- | :--- | :--- | :--- | :--- |
| `ASSET-01` | Authentication Signing Keys & OAuth Secrets | Tier 1 | Environment / Secret Manager (`settings.py`) | Confidentiality, Integrity |
| `ASSET-02` | Multi-Tenant Customer & Financial Records | Tier 2 | PostgreSQL (`apps/*/models.py`) | Confidentiality, Integrity, Tenant Isolation |
| `ASSET-03` | Asynchronous Job Queue & Payment Webhooks | Tier 3 | Redis Broker / Celery (`apps/*/tasks.py`) | Integrity, Availability, Non-Repudiation |

---

## 2. Trust Boundaries & Data Flow Diagram

> The rows below are the Profile A (web service) example. For a CLI/pipeline or LLM/RAG system, replace them with the Profile B or C boundaries from `references/stride-and-trust-boundaries.md` section 6.

| Boundary ID | Boundary Name | Source Zone | Destination Zone | Enforcement Mechanism |
| :--- | :--- | :--- | :--- | :--- |
| `TB-1` | Public Client Edge | Untrusted Mobile/Browser | Reverse Proxy / WAF | TLS 1.3, Rate Limiting, CORS, CSP |
| `TB-2` | Application API Gateway | Reverse Proxy / WAF | Django / DRF Views | JWT/Session AuthN, Tenant AuthZ, Input Validation |
| `TB-3` | External Webhook Boundary | 3rd-Party Partner / Stripe | Django Webhook Views | HMAC-SHA256 Signature, 300s Timestamp Window, Idempotency Key |
| `TB-4` | Data & Async Worker Boundary | Django Web Workers | PostgreSQL / Redis / Celery | Parameterized ORM, `select_for_update()`, Tenant Context Re-validation |

```mermaid
flowchart LR
    subgraph Untrusted["TB-1: Untrusted Clients & External Senders"]
        Client["Flutter / Angular Client"]
        Partner["3rd-Party Webhook Sender"]
    end

    subgraph Edge["TB-2: Edge / Reverse Proxy"]
        Proxy["Nginx / Cloud WAF"]
    end

    subgraph App["TB-4: Django Application & Async Tier"]
        API["Django / DRF ViewSets"]
        Worker["Celery Worker"]
    end

    subgraph Data["TB-5: Persistence Tier"]
        DB[("PostgreSQL")]
        Cache[("Redis")]
    end

    Client -->|"HTTPS + Auth Token"| Proxy
    Partner -->|"HTTPS + HMAC Signature"| Proxy
    Proxy -->|"Sanitized Request"| API
    API -->|"Tenant-Scoped ORM"| DB
    API -->|"Task Enqueue"| Cache
    Cache -->|"Async Execution"| Worker
    Worker -->|"Tenant-Scoped ORM"| DB
```

---

## 3. Entry Point Inventory

| Entry ID | Route / Channel | File & Symbol | AuthN Required | AuthZ / Tenant Scope | Rate Limit |
| :--- | :--- | :--- | :--- | :--- | :--- |
| `EP-01` | `POST /api/v1/auth/token/` | `apps/authn/views.py::TokenObtainView` | Public | N/A | `5/min` per IP + account |
| `EP-02` | `GET/PATCH /api/v1/orders/<uuid>/` | `apps/orders/views.py::OrderViewSet` | JWT / Session | `IsTenantMember` + `filter(tenant=request.tenant)` | `120/min` per user |
| `EP-03` | `POST /api/v1/webhooks/stripe/` | `apps/billing/webhooks.py::stripe_webhook` | HMAC-SHA256 | Event `account_id` mapped to tenant | `300/min` per IP |
| `EP-04` | `celery: process_order_payout` | `apps/orders/tasks.py::process_order_payout` | Internal Broker | Re-validates `order.tenant_id` & status | Concurrency bounded |

---

## 4. STRIDE Threat Register & Prioritized Mitigations

*Scoring: `Risk Score = Likelihood (1-3) x Impact (1-3)` -> `9` Critical, `6` High, `3-4` Medium, `1-2` Low.*

| Threat ID | Boundary / Entry | STRIDE | Threat Description & Code Location | L (`1-3`) | I (`1-3`) | Score | Preventive & Detective Controls | Verification Test |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| `THR-01` | `TB-2` / `EP-02` | **I / E** | Cross-tenant BOLA if `OrderViewSet` queries `Order.objects.all()` without filtering by `request.user.tenant_id`. | 3 | 3 | **9 (Critical)** | Override `get_queryset()` to filter by `request.user.tenant_id`; log cross-tenant 404s. | `tests/security/test_order_bola.py` |
| `THR-02` | `TB-3` / `EP-03` | **S / T** | Forged or replayed webhook payload triggering duplicate payouts if HMAC timestamp & event ID are not checked. | 2 | 3 | **6 (High)** | Validate `hmac.compare_digest` over timestamp+body, reject `>300s` drift, lock `event_id` in Redis/DB. | `tests/security/test_webhook_replay.py` |
| `THR-03` | `TB-4` / `EP-04` | **T** | Concurrent withdrawal requests bypass balance check due to missing row lock in `process_order_payout`. | 2 | 3 | **6 (High)** | Wrap balance check & debit in `transaction.atomic()` with `select_for_update()`. | `tests/security/test_payout_concurrency.py` |
| `THR-04` | `TB-1` / `EP-01` | **D / S** | Credential stuffing against `/api/v1/auth/token/` if only per-IP throttling is configured behind NAT/proxies. | 2 | 2 | **4 (Medium)** | Enforce dual rate limiting (IP + normalized username hash) and progressive lockout alerts. | `tests/security/test_auth_throttling.py` |

---

## 5. Residual Risks & Sign-Off Checklist

- [ ] All Critical (`9`) and High (`6`) threats have implemented code controls and passing automated regression tests.
- [ ] All privileged mutations (`EP-02`, `EP-03`, `EP-04`) emit structured events to the immutable security audit log.
- [ ] Residual Medium/Low risks are documented with explicit owner acceptance and monitoring thresholds.
