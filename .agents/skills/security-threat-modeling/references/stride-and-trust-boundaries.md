# STRIDE Threat Modeling & Trust Boundary Reference

## Table of Contents
1. [Full-Stack Trust Boundary Architecture](#1-full-stack-trust-boundary-architecture)
2. [Entry Point Discovery Commands](#2-entry-point-discovery-commands)
3. [STRIDE-by-Component Analysis Matrix](#3-stride-by-component-analysis-matrix)
4. [Code-Level Vulnerable vs. Mitigated Patterns](#4-code-level-vulnerable-vs-mitigated-patterns)
5. [Attack Tree Construction & Risk Calibration](#5-attack-tree-construction--risk-calibration)
6. [Boundary Profiles for Non-Web Systems (CLI, Pipelines, LLM/RAG)](#6-boundary-profiles-for-non-web-systems-cli-pipelines-llmrag)

---

## 1. Full-Stack Trust Boundary Architecture

When threat modeling a modern multi-platform system (Flutter Mobile + Angular SPA + Django/DRF API + PostgreSQL/Redis/Celery + 3rd-Party Webhooks), partition the system into five explicit trust zones:

```mermaid
flowchart LR
    subgraph TB1["TB-1: Untrusted Client Zone"]
        Flutter["Flutter Mobile App<br/>(iOS / Android)"]
        Angular["Angular 17+ SPA<br/>(Browser DOM)"]
    end

    subgraph TB2["TB-2: Edge & Reverse Proxy"]
        WAF["CDN / Cloud WAF / Nginx<br/>(TLS Termination, Rate Limit)"]
    end

    subgraph TB3["TB-3: External Third-Party Zone"]
        Webhook["3rd-Party Webhooks<br/>(Stripe, OAuth, Partner APIs)"]
    end

    subgraph TB4["TB-4: Application Compute Zone"]
        Django["Django / DRF API<br/>(AuthN, AuthZ, Validation)"]
        Celery["Celery Workers<br/>(Async Tasks & Scheduled Jobs)"]
    end

    subgraph TB5["TB-5: Data & State Zone"]
        Postgres[("PostgreSQL<br/>(Tenant Data & Audit Log)")]
        Redis[("Redis<br/>(Cache, Broker, Locks)")]
        ObjectStore[("S3 / GCS<br/>(Private Object Storage)")]
    end

    Flutter -->|"HTTPS + Bearer/DPoP + Pinning"| WAF
    Angular -->|"HTTPS + SameSite Cookie / PKCE"| WAF
    WAF -->|"Forwarded Headers + mTLS"| Django
    Webhook -->|"HTTPS + HMAC-SHA256 + Timestamp"| WAF
    Django <-->|"Parameterized SQL + Row Lock"| Postgres
    Django <-->|"TLS + Auth Redis Protocol"| Redis
    Redis -->|"Serialized Task Payload"| Celery
    Celery <-->|"Parameterized SQL"| Postgres
    Django <-->|"Presigned URLs / IAM Role"| ObjectStore
```

---

## 2. Entry Point Discovery Commands

Before scoring threats, run targeted searches across the repository to ground the threat model in real code paths:

```bash
# 1. Discover Django/DRF URL routes, views, and permission configurations
rg -n "path\(|re_path\(|register\(" --glob "*urls*.py"
rg -n "permission_classes|authentication_classes|AllowAny|csrf_exempt" --glob "*.py"

# 2. Discover raw SQL, unsafe deserialization, outbound HTTP (SSRF), and shell calls
rg -n "raw\(|extra\(|RawSQL|cursor\.execute|pickle\.loads|yaml\.load\(|subprocess|requests\.(get|post)|httpx\." --glob "*.py"

# 3. Discover Celery tasks and webhook endpoints
rg -n "@shared_task|@app\.task|webhook|stripe|signature" --glob "*.py"

# 4. Discover Angular DOM sinks, auth interceptors, and storage usage
rg -n "bypassSecurityTrust|innerHTML|localStorage|sessionStorage|HttpInterceptor" --glob "*.ts"

# 5. Discover Flutter deep links, local storage, and TLS overrides
rg -n "badCertificateCallback|SharedPreferences|FlutterSecureStorage|MethodChannel" --glob "*.dart"
```

---

## 3. STRIDE-by-Component Analysis Matrix

| STRIDE Category | Security Property Violated | Stack-Specific Threat Scenarios | Primary Architectural Mitigations |
| :--- | :--- | :--- | :--- |
| **S — Spoofing** | Authentication | • Forged `X-Forwarded-For` bypassing IP rate limits<br/>• Unsigned third-party webhook requests<br/>• Unverified custom URI scheme hijacking OAuth callback on mobile | • Configure `SECURE_PROXY_SSL_HEADER` & trusted proxy count<br/>• Verify `HMAC-SHA256` over raw body + timestamp tolerance<br/>• Use verified App Links (`assetlinks.json`) / Universal Links (`apple-app-site-association`) + PKCE |
| **T — Tampering** | Integrity | • DRF serializer mass assignment mutating `role` or `is_staff`<br/>• Double-spend race condition on wallet/inventory endpoints<br/>• Tampered task arguments in Redis broker | • Explicit `read_only_fields` or dedicated input serializers<br/>• `transaction.atomic()` + `select_for_update()` on state transitions<br/>• Sign Celery messages or pass only immutable IDs and re-fetch state from PostgreSQL |
| **R — Repudiation** | Non-Repudiation | • Admin modifies user permissions or payouts without audit trail<br/>• Disputed API deletion or credential change with no actor attribution | • Append-only `SecurityAuditLog` table recording `actor_id`, `tenant_id`, `ip`, `user_agent`, `action`, `before/after` diff, and request correlation ID |
| **I — Information Disclosure** | Confidentiality | • BOLA/IDOR via `Model.objects.get(id=pk)` across tenants<br/>• Returning password hashes, internal tokens, or PII in nested serializers<br/>• Presigned S3 URLs with overly long TTLs leaked in Referer headers | • Mandatory tenant-scoped `get_queryset()` filtered by `request.user.tenant_id`<br/>• Strict output DTOs/serializers excluding internal fields<br/>• Short-lived presigned URLs (`<= 300s`) + `Referrer-Policy: no-referrer` |
| **D — Denial of Service** | Availability | • Unbounded `?page_size=1000000` exhausting DB/memory<br/>• Unthrottled password reset / SMS OTP triggering financial/CPU exhaustion<br/>• Zip bomb / decompression bomb or synchronous PDF rendering in web workers | • Enforce `max_page_size = 100` in DRF pagination<br/>• Multi-dimensional rate limiting (IP + account identifier + sliding window)<br/>• Stream uploads with strict byte caps and offload heavy processing to bounded Celery queues |
| **E — Elevation of Privilege** | Authorization | • View checks `IsAuthenticated` but omits `has_object_permission` on custom `@action`<br/>• Role claim trusted from client-supplied header or mutable JWT payload | • Enforce object-level permissions inside both `get_object()` and service layer<br/>• Resolve roles and permissions server-side from database/cache per request |

---

## 4. Code-Level Vulnerable vs. Mitigated Patterns

### 4.1 Crossing TB-3: Inbound Webhook Verification & Replay Protection

```python
# ❌ VULNERABLE: Trusts parsed JSON payload, uses non-constant-time comparison, and lacks replay protection
@csrf_exempt
def payment_webhook_vulnerable(request):
    sig = request.headers.get("X-Partner-Signature", "")
    expected = hmac.new(settings.WEBHOOK_SECRET.encode(), request.body, hashlib.sha256).hexdigest()
    if sig != expected:  # Vulnerable to timing attacks & replay attacks
        return HttpResponseForbidden()
    data = json.loads(request.body)
    process_payout(data["account_id"], data["amount"])
    return HttpResponse(status=200)
```

```python
# ✅ MITIGATED: Constant-time HMAC over timestamp + raw body, 5-minute replay window, and atomic idempotency lock
import hashlib
import hmac
import time
from django.conf import settings
from django.core.cache import cache
from django.db import transaction
from django.http import HttpResponse, HttpResponseForbidden
from django.views.decorators.csrf import csrf_exempt
from django.views.decorators.http import require_POST

REPLAY_WINDOW_SECONDS = 300

@csrf_exempt
@require_POST
def payment_webhook_secure(request):
    signature = request.headers.get("X-Partner-Signature", "")
    timestamp_str = request.headers.get("X-Partner-Timestamp", "")
    event_id = request.headers.get("X-Partner-Event-Id", "")

    try:
        timestamp = int(timestamp_str)
    except ValueError:
        return HttpResponseForbidden("Invalid timestamp")

    if abs(int(time.time()) - timestamp) > REPLAY_WINDOW_SECONDS:
        return HttpResponseForbidden("Expired webhook timestamp")

    signed_payload = f"{timestamp}.".encode("utf-8") + request.body
    expected_sig = hmac.new(
        settings.WEBHOOK_SECRET.encode("utf-8"),
        signed_payload,
        hashlib.sha256,
    ).hexdigest()

    if not hmac.compare_digest(signature, expected_sig):
        return HttpResponseForbidden("Invalid signature")

    # Enforce idempotency across retries/replays
    if not event_id or not cache.add(f"webhook_event:{event_id}", "1", timeout=86400):
        return HttpResponse(status=200)  # Already processed safely

    with transaction.atomic():
        process_payout_idempotent(event_id=event_id, raw_body=request.body)
    return HttpResponse(status=200)
```

### 4.2 Crossing TB-4: Concurrency & TOCTOU Protection in Financial / Quota Mutations

```python
# ❌ VULNERABLE: Read-modify-write without row locking allows parallel requests to bypass balance checks (Tampering)
def withdraw_funds_vulnerable(wallet_id: int, amount: int) -> None:
    wallet = Wallet.objects.get(id=wallet_id)
    if wallet.balance < amount:
        raise ValidationError("Insufficient funds")
    wallet.balance -= amount
    wallet.save(update_fields=["balance"])
```

```python
# ✅ MITIGATED: Tenant-scoped row lock (select_for_update) inside an atomic transaction
from django.db import transaction
from django.db.models import F

def withdraw_funds_secure(*, tenant_id: int, wallet_id: int, amount: int, actor_id: int) -> Wallet:
    if amount <= 0:
        raise ValidationError("Amount must be positive")
    with transaction.atomic():
        wallet = (
            Wallet.objects.select_for_update()
            .filter(id=wallet_id, tenant_id=tenant_id, is_active=True)
            .first()
        )
        if wallet is None:
            raise PermissionDenied("Wallet not found in tenant scope")
        if wallet.balance < amount:
            raise ValidationError("Insufficient funds")

        wallet.balance = F("balance") - amount
        wallet.save(update_fields=["balance", "updated_at"])
        wallet.refresh_from_db()

        SecurityAuditLog.objects.create(
            tenant_id=tenant_id,
            actor_id=actor_id,
            action="WALLET_WITHDRAWAL",
            target_id=str(wallet.id),
            metadata={"amount": amount, "remaining_balance": wallet.balance},
        )
        return wallet
```

---

## 5. Attack Tree Construction & Risk Calibration

For each critical asset, structure an Attack Tree in Markdown or Mermaid to identify single points of failure:

```text
Root Goal: Unauthorized Access to Another Tenant's Financial Report (Asset Tier 1/2)
├── Path A (OR): Exploit BOLA/IDOR in Synchronous Report Endpoint [Likelihood: 3, Impact: 3 -> Score: 9 (Critical)]
│   ├── Precondition A1 (AND): User possesses valid low-privilege account in Tenant B
│   └── Precondition A2 (AND): `ReportViewSet.get_queryset()` filters only by `pk` without `tenant_id`
├── Path B (OR): Exploit Async Export Task Parameter Tampering [Likelihood: 2, Impact: 3 -> Score: 6 (High)]
│   ├── Precondition B1 (AND): `/api/reports/export/` accepts `report_id` in POST body
│   └── Precondition B2 (AND): Celery task `generate_pdf_task(report_id)` fetches report without checking `requester_tenant_id`
└── Path C (OR): Predictable Object Storage Path Enumeration [Likelihood: 2, Impact: 3 -> Score: 6 (High)]
    ├── Precondition C1 (AND): S3 bucket policy allows public/authenticated read on `/exports/report_<id>.pdf`
    └── Precondition C2 (AND): Sequential integer IDs used instead of unguessable UUIDv4 + presigned URLs
```

### Risk Calibration Rules
- **Escalate Impact to High (3)** automatically if a vulnerability exposes cross-tenant data, authentication secrets, PII of `> 100` users, or enables arbitrary code execution / financial loss.
- **Escalate Likelihood to High (3)** automatically if the entry point is unauthenticated, reachable via public webhook/API, or requires only changing an ID parameter in a standard browser/proxy session.

---

## 6. Boundary Profiles for Non-Web Systems (CLI, Pipelines, LLM/RAG)

Sections 1–4 describe **Profile A: web service** (Flutter/Angular → edge → Django → data and Celery). Systems that run differently have different boundaries. Pick the profile that matches how the code actually runs, or combine profiles for mixed systems, and keep the `TB-` numbering local to the profile you use.

_The run-mode-first approach, explicit attacker non-capabilities and the confirm-assumptions step follow the method of OpenAI's `security-threat-model` skill (Apache-2.0); the wording and tables here are Agent-Skills-VN's own._

### Profile B: CLI tool or local batch pipeline

| Boundary ID | Boundary Transition | Untrusted Input Vector | Required Boundary Guard |
| :--- | :--- | :--- | :--- |
| **TB-B1** | Untrusted files → parser/converter | PDFs, HTML, Office files, archives, images from users, the web or shared folders | Size, page and time limits; format allowlist; parser in an isolated subprocess (`secure-coding-python`) |
| **TB-B2** | CLI arguments, config and environment → process | Paths, URLs, globs, config files written by others, `PYTHON*`/`HF_*` variables | Path containment (`is_relative_to`), URL allowlist and SSRF checks, schema-validated config |
| **TB-B3** | Process → local filesystem | Output paths, temp files, caches, indexes | Write only under an output root, `tempfile`, `0600` on sensitive outputs |
| **TB-B4** | Process → network services | Model downloads, remote APIs, local services (Ollama, Milvus) | Pinned model revisions, offline mode in production, loopback-only or authenticated services |
| **TB-B5** | Developer machine / CI → artifacts | Dependencies, lockfiles, notebooks, committed outputs | Locked installs, dependency audit, secret scanning, stripped notebook outputs (`devsecops-and-code-auditing`) |

Typical attacker capabilities: supplies a document or URL that gets ingested; edits a shared folder or config; publishes a malicious package or model. Typical non-capabilities: no shell on the machine, no network path to loopback services (unless containers publish ports).

### Profile C: LLM / RAG system

| Boundary ID | Boundary Transition | Untrusted Input Vector | Required Boundary Guard |
| :--- | :--- | :--- | :--- |
| **TB-C1** | Source documents → index | Injected instructions, poisoned or duplicated content, secrets inside documents | Provenance per chunk, approved sources only, secret scanning before indexing |
| **TB-C2** | User query → retriever | Query text, filter parameters, `top_k` | Access filter built server-side and passed into the vector query; capped `top_k` |
| **TB-C3** | Retrieved chunks → prompt | Instructions hidden in retrieved text | Delimited untrusted-data sections; no permissions granted by document text |
| **TB-C4** | Model output → tools, files, UI | Tool arguments, generated SQL/HTML/paths | Schema validation, allowlisted actions, least-privilege tools, human confirmation for destructive actions |
| **TB-C5** | Model hub / provider → runtime | Weights, tokenizer code, remote-code repos, hosted API responses | `safetensors`/weights-only loading, commit-pinned revisions, no unreviewed `trust_remote_code` |

Map each Profile C threat to the OWASP Top 10 for LLM Applications as well as STRIDE; controls are in `llm-rag-security`.

### Questions to confirm with the user before ranking

- Who can add documents or files, and from where (only you, colleagues, the public web)?
- Does anything listen on a network interface other than loopback? Is the tool ever run as a shared service?
- Is there more than one user or tenant whose data must stay separate?
- How sensitive is the data (public docs, internal, personal or regulated)?

If the user cannot answer, state the assumption you used and how it changes the ranking.
