---
name: security-threat-modeling
description: >-
  Builds repo-grounded STRIDE threat models: trust boundaries, data flows, likelihood/impact
  scoring and an actionable SECURITY_MODEL.md. Use when designing a new architecture,
  reviewing auth or payment flows, adding third-party integrations or webhooks, modeling a
  CLI, data pipeline or LLM/RAG system, or doing a pre-release security review. Do not use
  for code fixes (use web-appsec-django-angular, secure-coding-python or llm-rag-security)
  or SAST/CI setup (use devsecops-and-code-auditing).
---

# Security Threat Modeling (`security-threat-modeling`)

> [!IMPORTANT]
> **Critical Security Rules:**
> 1. **Ground Every Threat in Real Code Paths**: Never produce generic textbook threat lists. Every entry point, trust boundary, asset, and mitigation in a threat model MUST reference concrete files, routes, serializers, Celery tasks, or infrastructure configurations in the target repository.
> 2. **Never Trust Client-Side Enforcement**: Flutter mobile apps and Angular SPAs execute inside untrusted user environments (`TB-1`). All authorization, tenant isolation, rate limiting, and state transitions MUST be enforced at the Django API and PostgreSQL database layers.
> 3. **Treat Asynchronous Workers & Webhooks as Untrusted Boundaries**: Inbound third-party webhooks and Celery task payloads cross distinct trust boundaries. Verify cryptographic signatures (`HMAC-SHA256` + timestamp replay windows) and re-validate object ownership inside background tasks.
> 4. **Prioritize by Exploitability x Impact**: Focus engineering remediation on Critical and High risks with concrete attack paths before listing informational or theoretical findings.

## When to Use & Scope Boundaries

| Scenario | Use This Skill? | Defer To |
| :--- | :--- | :--- |
| Mapping trust boundaries, data flows, and crown-jewel assets across the stack | **Yes** | — |
| Performing STRIDE analysis and attack tree modeling on a new feature or RFC | **Yes** | — |
| Authoring or updating `SECURITY_MODEL.md` with risk scoring and mitigations | **Yes** | — |
| Fixing IDOR, SQLi, SSRF, CSP, or OAuth2/JWT code in Django or Angular | No | `web-appsec-django-angular` |
| Implementing `flutter_secure_storage`, TLS pinning, or Android/iOS manifest hardening | No | `mobile-security-flutter` |
| Auditing PR diffs, running Semgrep/Bandit/Gitleaks, or hardening GitHub Actions | No | `devsecops-and-code-auditing` |
| Fixing framework-neutral Python code (file parsing, archives, deserialization, subprocess, secrets) | No | `secure-coding-python` |
| Hardening LLM, RAG or agent features (prompt injection, output handling, retrieval access, model loading) | No | `llm-rag-security` |

---

## Core Workflow

### Phase 1: Architecture & Crown-Jewel Asset Discovery
1. **Identify How the System Runs and Pick a Boundary Profile**: Is it a web service, a CLI or local batch pipeline, a library, a background worker, an LLM/RAG system, or a mix? Pick the matching profile in [stride-and-trust-boundaries.md](references/stride-and-trust-boundaries.md) section 6. The Django/Celery table in Phase 2 is Profile A (web service); do not force it onto a CLI or pipeline. Keep runtime code separate from CI, build tooling, tests and examples.
2. **State the Attacker Model and Assumptions**: Write down who can reach each entry point and what they can do (capabilities), and what they cannot (non-capabilities, for example "no network access to the machine"). This prevents inflated severity. List the 1–3 assumptions that most affect ranking (exposure, multi-tenancy, data sensitivity), and ask the user to confirm them before finalizing.
3. **Inspect Repository Topology**: Locate entry points across the full stack before hypothesizing threats:
   - **Flutter Mobile (`lib/`, `android/`, `ios/`)**: Deep links (`AndroidManifest.xml`, `Info.plist`), Dio/Http clients, local storage (`SharedPreferences`, `FlutterSecureStorage`, SQLite/Drift).
   - **Angular Web (`src/app/`)**: Routes, `HttpInterceptor` implementations, token storage, OAuth callback handlers, `postMessage` listeners.
   - **Django Backend (`urls.py`, `views.py`, `api/`, `tasks.py`)**: DRF ViewSets, authentication classes, permission classes, webhook endpoints, file upload handlers, and Celery `@shared_task` definitions.
   - **Data & Infrastructure (`settings.py`, `docker-compose.yml`, Terraform/K8s)**: PostgreSQL databases, Redis cache/broker, S3/GCS buckets, and external API integrations.
4. **Run Rapid Surface Discovery**:
   ```bash
   # Map public/authenticated routes, permissions, and async tasks
   rg -n "path\(|re_path\(|register\(|permission_classes|AllowAny|csrf_exempt" --glob "*.py"
   rg -n "@shared_task|@app\.task|select_for_update|hmac\.compare_digest" --glob "*.py"
   ```
5. **Catalog Crown-Jewel Assets**: Classify sensitive data and operational capabilities (for pipelines and LLM systems also: source documents, indexes and embeddings, model weights, API keys for model providers, compute budget):

| Asset Tier | Examples in Stack | Primary Security Goal |
| :--- | :--- | :--- |
| **Tier 1: Critical Secrets & Identity** | Django `SECRET_KEY`, JWT signing keys, OAuth client secrets, payment/webhook HMAC secrets, Argon2id password hashes | Confidentiality & Integrity |
| **Tier 2: Regulated & Tenant Data** | PII, financial ledgers, healthcare records, multi-tenant business records, user session/refresh tokens | Confidentiality, Integrity & Tenant Isolation |
| **Tier 3: Operational Availability** | Login/OTP endpoints, Celery worker queues, PostgreSQL connection pools, expensive AI/PDF export endpoints | Availability & Abuse Resistance |

### Phase 2: Trust Boundary & Data Flow Mapping
1. **Define Explicit Trust Boundaries**: Trace how untrusted data traverses network and privilege zones. The table below is **Profile A (web service)**; for CLI/local pipelines (Profile B) and LLM/RAG systems (Profile C) use the tables in [stride-and-trust-boundaries.md](references/stride-and-trust-boundaries.md) section 6:

| Boundary ID | Boundary Transition | Untrusted Input Vector | Required Boundary Guard |
| :--- | :--- | :--- | :--- |
| **TB-1** | Untrusted Client -> Edge/CDN/WAF | Mobile/Browser HTTP requests, TLS handshake, query params | TLS 1.3, Cloud WAF, IP rate limits, strict CORS/CSP headers |
| **TB-2** | Edge Proxy -> Django API Tier | `X-Forwarded-For`, `Host`, cookies, JSON/multipart body, JWTs | `SECURE_PROXY_SSL_HEADER`, `ALLOWED_HOSTS`, DRF AuthN/AuthZ, schema validation |
| **TB-3** | External Webhook / Partner API <-> Django | Webhook payloads (Stripe/OAuth), outbound SSRF URLs | `hmac.compare_digest` + 300s timestamp window + DNS/IP SSRF validation |
| **TB-4** | Django Web Tier -> Data & Async Tier | ORM queries, Redis cache keys, Celery task arguments | Parameterized ORM, `select_for_update()`, task re-authorization |
| **TB-5** | Tenant A <-> Tenant B (Logical) | Object UUIDs/PKs, bulk update arrays, filter parameters | Mandatory `filter(tenant_id=request.user.tenant_id)` in `get_queryset()` |

2. **Diagram the Data Flows**: Construct a Mermaid data-flow diagram highlighting each trust boundary (`subgraph`) and annotating protocol, authentication mechanism, and payload classification on every edge.

### Phase 3: Systematic STRIDE & Attack Tree Analysis
1. **Apply STRIDE Per Trust Boundary Crossing**: Evaluate every entry point and data flow against all six STRIDE categories (see [stride-and-trust-boundaries.md](references/stride-and-trust-boundaries.md) for stack-specific checklists):
   - **S — Spoofing**: Missing webhook HMAC verification, forgeable `X-Forwarded-For` headers, weak JWT validation (`alg: none` or key confusion), unverified mobile custom URI schemes.
   - **T — Tampering**: Mass assignment in DRF serializers (`fields = "__all__"`), unsigned client state, race conditions (`select_for_update()` missing on balance/inventory mutations).
   - **R — Repudiation**: Missing immutable audit logs for admin actions, privilege escalations, financial transactions, or security-relevant authentication events.
   - **I — Information Disclosure**: IDOR/BOLA via unscoped `.objects.get(pk=...)`, verbose stack traces (`DEBUG=True`), sensitive fields in DRF serializers, tokens leaked in logs or URLs.
   - **D — Denial of Service**: Unthrottled authentication/OTP endpoints, unbounded pagination (`max_page_size` missing), ReDoS, XML/CSV bomb uploads, Celery queue exhaustion.
   - **E — Elevation of Privilege**: Missing object-level permission checks (`has_object_permission`), horizontal-to-vertical tenant crossover, privilege flags editable via user profile endpoints.
2. **Verify Async Task Re-Authorization (`TB-4` Pattern)**:
   ```python
   # ✅ SECURE: Pass both actor_id/tenant_id and resource_id into Celery and re-verify state inside the worker
   @shared_task(bind=True, max_retries=3)
   def export_tenant_ledger_task(self, *, tenant_id: int, actor_id: int, ledger_id: str) -> None:
       actor = User.objects.filter(id=actor_id, tenant_id=tenant_id, is_active=True).first()
       ledger = Ledger.objects.filter(id=ledger_id, tenant_id=tenant_id).first()
       if not actor or not ledger or not actor.has_perm("billing.export_ledger", ledger):
           SecurityAuditLog.objects.create(
               tenant_id=tenant_id,
               actor_id=actor_id,
               action="UNAUTHORIZED_ASYNC_EXPORT_BLOCKED",
               target_id=str(ledger_id),
           )
           return
       generate_encrypted_export(ledger=ledger, recipient=actor)
   ```
3. **Build Attack Trees for High-Value Targets**: Decompose critical attacker goals (e.g., *"Take over another tenant's account"* or *"Trigger unauthorized payout"*) into root goal -> OR/AND sub-goals -> concrete code-level preconditions.

### Phase 4: Risk Scoring (Likelihood x Impact) & Prioritization
1. **Score Every Identified Threat**: Combine Exploit Likelihood (`1` Low, `2` Medium, `3` High) with Technical/Business Impact (`1` Low, `2` Medium, `3` High):

| Likelihood \ Impact | Low (1) | Medium (2) | High (3) |
| :--- | :--- | :--- | :--- |
| **High (3)** *(Unauthenticated / trivial exploit)* | **Medium (3)** | **High (6)** | **Critical (9)** |
| **Medium (2)** *(Authenticated user / standard tooling)* | **Low (2)** | **Medium (4)** | **High (6)** |
| **Low (1)** *(Requires insider access / complex race)* | **Low (1)** | **Low (2)** | **Medium (3)** |

2. **Define Actionable Mitigations & Verification Tests**:
   - Pair every **Critical (9)** and **High (6)** threat with:
     - **Preventive Control**: Exact file/layer where the fix belongs (e.g., custom DRF `BasePermission`, `select_for_update()`, HMAC middleware).
     - **Detective Control**: Structured security logging, alerting metric, or anomaly monitor.
     - **Verification Test**: An automated `pytest`, Playwright, or Flutter integration test proving the attack path is blocked.

### Phase 5: Living Security Model Documentation
1. **Generate `SECURITY_MODEL.md`**: Populate the standardized template from [security-model-template.md](assets/security-model-template.md) and commit it alongside architectural documentation so future PR reviews (via `devsecops-and-code-auditing`) can validate changes against established trust boundaries.

---

## Reference Library (Progressive Disclosure)

| Resource | Path | Read When... |
| :--- | :--- | :--- |
| **STRIDE & Trust Boundaries Guide** | [references/stride-and-trust-boundaries.md](references/stride-and-trust-boundaries.md) | Mapping entry points across Flutter/Angular/Django/Celery, building attack trees, scoring likelihood x impact, or selecting stack-specific mitigations. |
| **Security Model Document Template** | [assets/security-model-template.md](assets/security-model-template.md) | Authoring or updating a repository's `SECURITY_MODEL.md` or RFC security review section with Mermaid DFDs and a STRIDE risk register. |

---

## Common Gotchas & Anti-Patterns

1. **Generic "Boilerplate" Threat Models**: Listing generic threats like *"SQL Injection in database"* without inspecting whether the repo uses raw SQL (`RawSQL`, `.extra()`, `cursor.execute()`) wastes engineering attention and obscures real business-logic flaws like IDOR or race conditions.
2. **Ignoring Internal Async Boundaries**: Assuming Celery tasks are inherently safe because they are triggered internally. Passing a raw `user_id` or `record_id` into a delayed task without re-verifying tenant state and permissions at execution time creates time-of-check to time-of-use (TOCTOU) vulnerabilities.
3. **Treating Obfuscation as a Trust Boundary**: Assuming Dart `--obfuscate` or Angular bundle minification protects embedded API keys, feature flags, or admin endpoints. Any secret or logic shipped to a mobile binary or browser bundle belongs to the untrusted zone (`TB-1`).
4. **Overlooking Multi-Tenant Horizontal Privilege Escalation**: Checking `IsAuthenticated` at the view level while failing to scope `get_queryset()` to `request.user.tenant_id` allows any authenticated user to read or mutate another tenant's records via UUID/ID guessing.
5. **Missing Replay Protection on Signed Webhooks**: Checking an HMAC signature without validating the timestamp header (e.g., rejecting events older than 5 minutes) or enforcing idempotency keys in Redis/PostgreSQL allows attackers who capture a payload to replay it indefinitely.

---

## Verification & Completion Checklist

- [ ] Every external and internal entry point (HTTP routes, WebSockets, mobile deep links, webhooks, scheduled/async Celery tasks) is inventoried with its authentication and authorization requirements.
- [ ] The system's run mode and boundary profile are stated, with attacker capabilities, non-capabilities and the key assumptions the user confirmed (or marked unconfirmed).
- [ ] Every trust boundary of the chosen profile is represented in a Mermaid data-flow diagram showing protocol, auth mechanism, and data sensitivity classification.
- [ ] All six STRIDE categories have been evaluated against each trust boundary crossing, referencing exact repository file paths and symbols.
- [ ] Every identified threat is scored using the `Likelihood x Impact` matrix (`1-9`) and sorted by priority.
- [ ] All Critical (`9`) and High (`6`) risks include a concrete code-level preventive control, a detective logging/monitoring control, and a repeatable regression test specification.
- [ ] Output conforms to [assets/security-model-template.md](assets/security-model-template.md) with zero placeholder text remaining.
