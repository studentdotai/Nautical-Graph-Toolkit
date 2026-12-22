---
name: web-appsec-django-angular
description: >-
  Hardens Django/DRF backends and Angular/Bootstrap frontends against OWASP Top 10 and ASVS
  issues: IDOR, injection, SSRF, mass assignment, XSS, CSP, and OAuth/JWT/session flaws. Use
  when implementing or auditing Django security settings, DRF permissions, auth flows,
  Angular sanitization or security headers. Do not use for threat modeling (use
  security-threat-modeling), Flutter hardening (use mobile-security-flutter) or CI auditing
  (use devsecops-and-code-auditing).
---

# Web Application Security: Django & Angular (`web-appsec-django-angular`)

> [!IMPORTANT]
> **Critical Security Rules:**
> 1. **Enforce Tenant & Object Ownership in `get_queryset()`**: Never rely solely on view-level `IsAuthenticated` or `Model.objects.get(pk=...)`. Every DRF ViewSet and Django view MUST scope queries to the authenticated principal's tenant/owner (`filter(tenant_id=request.user.tenant_id)`) AND evaluate `has_object_permission`.
> 2. **Never Use `fields = "__all__"` on Writable DRF Serializers**: Always declare explicit input fields or `read_only_fields` to block mass assignment of `is_staff`, `is_superuser`, `role`, `tenant_id`, or account balances.
> 3. **Ban Unsafe DOM & Template Sinks**: Never pass user-controlled data into Angular's `DomSanitizer.bypassSecurityTrustHtml()`, native `ElementRef.nativeElement.innerHTML`, Bootstrap 5 `{ html: true, sanitize: false }`, or Django's `mark_safe()` / `|safe`.
> 4. **Never Store Long-Lived Tokens in `localStorage`**: Prefer `HttpOnly; Secure; SameSite=Lax/Strict` session or refresh cookies paired with CSRF protection, or keep short-lived access tokens (`<= 5–10 min`) strictly in memory using OAuth2 Authorization Code + PKCE.

## When to Use & Scope Boundaries

| Scenario | Use This Skill? | Defer To |
| :--- | :--- | :--- |
| Hardening Django `settings.py`, DRF ViewSets/serializers, ORM queries, SSRF, or file uploads | **Yes** | — |
| Hardening Angular templates, `DomSanitizer`, Bootstrap 5 components, CSP nonces, or SRI | **Yes** | — |
| Implementing Argon2id, OAuth2/PKCE, JWT rotation, MFA/TOTP, or login rate limiting | **Yes** | — |
| Mapping system-wide STRIDE threat models and attack trees across services | No | `security-threat-modeling` |
| Securing Flutter mobile apps (`flutter_secure_storage`, TLS pinning, Android/iOS manifests) | No | `mobile-security-flutter` |
| Hardening non-Django Python (CLIs, pipelines, workers, document parsers, archives, `pickle`, `subprocess`) | No | `secure-coding-python` |
| Running Semgrep/Bandit/Gitleaks or hardening GitHub Actions workflows | No | `devsecops-and-code-auditing` |

---

## Core Workflow

### Phase 1: Django & DRF Backend Hardening (OWASP Top 10 / ASVS)
1. **Verify Production `settings.py` Posture**:
   - Enforce `DEBUG = False`, explicit `ALLOWED_HOSTS`, `CSRF_TRUSTED_ORIGINS`, `SECURE_SSL_REDIRECT = True`, `SECURE_HSTS_SECONDS >= 31536000` (`INCLUDE_SUBDOMAINS` + `PRELOAD`), `SESSION_COOKIE_HTTPONLY = True`, `SESSION_COOKIE_SECURE = True`, `CSRF_COOKIE_SECURE = True`, `SECURE_CONTENT_TYPE_NOSNIFF = True`, and `X_FRAME_OPTIONS = "DENY"`.
2. **Eliminate Broken Object Level Authorization (BOLA / IDOR)**:
   - Override `get_queryset(self)` on every DRF ViewSet to filter by `self.request.user.tenant_id` (or owner).
   - In custom `@action(detail=True)` methods, always call `self.get_object()` rather than querying `Model.objects.get(pk=pk)` directly:
   ```python
   # ✅ SECURE: Tenant-scoped queryset + explicit input/output serializer separation
   class OrderViewSet(TenantScopedViewSet):
       queryset = Order.objects.select_related("customer")
       permission_classes = [IsAuthenticated, IsTenantObjectOwnerOrAdmin]

       def get_serializer_class(self):
           if self.action in ("create", "update", "partial_update"):
               return OrderWriteSerializer
           return OrderReadSerializer

       @action(detail=True, methods=["post"])
       def cancel(self, request, pk=None):
           order = self.get_object()  # Enforces tenant queryset filter + has_object_permission()
           cancel_order_service(order=order, actor=request.user)
           return Response(OrderReadSerializer(order).data)
   ```
3. **Lock Down DRF Serializers & ORM Queries**:
   - Replace `fields = "__all__"` with explicit field tuples and separate **Write/Input Serializers** from **Read/Output Serializers**.
   - Ban string interpolation (`f"..."`, `%`, `.format()`) inside `.raw()`, `.extra()`, `RawSQL()`, and `cursor.execute()`. Always pass parameters via the `params` argument (`cursor.execute("SELECT ... WHERE id = %s", [user_id])`) and whitelist dynamic `order_by` column names.
4. **Block Outbound SSRF & Unsafe File Uploads**:
   - Resolve outbound webhook/import URLs via `socket.getaddrinfo`, block loopback/link-local/RFC1918/cloud metadata ranges (`169.254.169.254`, `127.0.0.0/8`, `10.0.0.0/8`, `172.16.0.0/12`, `192.168.0.0/16`, `::1`, `fc00::/7`), and disable automatic HTTP redirects (`follow_redirects=False`) before re-validating.
   - Validate uploaded files by magic bytes (`Pillow` / `python-magic`), generate random UUID filenames, store outside web root or in private object storage with `Content-Disposition: attachment`, and reject active content (`.svg`, `.html`, `.js`).

### Phase 2: Authentication, Session, JWT & OAuth2 Engineering
1. **Select the Right Session / Token Architecture**:

| Client Type | Recommended Auth Pattern | Token Storage | CSRF / Replay Defense |
| :--- | :--- | :--- | :--- |
| **Same-Site / BFF Angular SPA + Django** | Server-side Redis sessions or BFF cookie proxy | `HttpOnly; Secure; SameSite=Lax` cookie | Django CSRF token (`X-CSRFToken` via Angular `withXsrfConfiguration`) |
| **Cross-Origin SPA / API Consumer** | OAuth2 Auth Code + **PKCE (`S256`)** | Access token (`<= 10m`) in JS memory only; Refresh token in `HttpOnly; Secure; SameSite=Strict` path-scoped cookie | Refresh token rotation + reuse detection + CORS allowlist |
| **High-Assurance API / Service-to-Service** | Short-lived asymmetric JWT (`EdDSA`/`RS256`) + **DPoP** or mTLS | Ephemeral runtime memory | `jti` replay cache + sender-constrained key proof |

2. **Enforce Argon2id, MFA & Brute-Force Controls**:
   - Configure `Argon2PasswordHasher` as the primary entry in `PASSWORD_HASHERS`.
   - Enforce TOTP/WebAuthn MFA step-up verification before privileged actions (API key creation, payout routing, password/email change, role elevation).
   - Apply dual rate limiting (per-IP + per-normalized-account identifier) on login, password reset, and OTP verification endpoints, returning identical response times and generic error messages to prevent user enumeration.

### Phase 3: Angular & Bootstrap 5 Frontend Hardening
1. **Eliminate DOM XSS Sinks**:
   - Rely on Angular's built-in context-aware template interpolation (`{{ value }}` and `[property]="value"`).
   - Never call `DomSanitizer.bypassSecurityTrustHtml`, `bypassSecurityTrustScript`, or `bypassSecurityTrustUrl` on untrusted data. If rich HTML rendering is strictly required, sanitize first with **DOMPurify** (`DOMPurify.sanitize(dirty, { ALLOWED_TAGS: [...] })`):
   ```typescript
   // ✅ SECURE: Sanitize rich HTML with DOMPurify and enforce HTTPS URL schemes
   readonly safeCommentHtml = computed(() =>
     DOMPurify.sanitize(this.rawComment(), {
       ALLOWED_TAGS: ['b', 'i', 'em', 'strong', 'p', 'ul', 'ol', 'li', 'code'],
       ALLOWED_ATTR: []
     })
   );
   ```
2. **Harden Bootstrap 5 Interactive Components**:
   - Keep `sanitize: true` (default) on all Bootstrap 5 `Tooltip`, `Popover`, and `Toast` instances. Prefer `html: false` whenever rendering user-supplied strings.
3. **Enforce Nonce-Based CSP, SRI & XS-Leaks Protection**:
   - Deploy a strict nonce-based Content Security Policy (`script-src 'nonce-<random>' 'strict-dynamic'; object-src 'none'; base-uri 'none'; frame-ancestors 'none'`). Pass the per-request nonce into Angular (`<app-root ngCspNonce="{{ CSP_NONCE }}">`).
   - Enable `"subresourceIntegrity": true` and `"sourceMap": false` in `angular.json` production builds.
   - Set `Cross-Origin-Opener-Policy: same-origin`, `Cross-Origin-Resource-Policy: same-origin`, and `Referrer-Policy: strict-origin-when-cross-origin` to block XS-Leaks and token leakage.

### Phase 4: Security Regression Testing & Verification
1. **Write Negative Security Tests**:
   ```python
   # ✅ Verify cross-tenant BOLA denial and mass-assignment rejection in pytest
   @pytest.mark.django_db
   def test_cross_tenant_order_access_is_denied(api_client, tenant_a_user, tenant_b_order):
       api_client.force_authenticate(user=tenant_a_user)
       resp = api_client.get(f"/api/v1/orders/{tenant_b_order.id}/")
       assert resp.status_code == 404  # Scoped out of get_queryset()

   @pytest.mark.django_db
   def test_mass_assignment_of_role_and_tenant_is_ignored(api_client, tenant_a_user):
       api_client.force_authenticate(user=tenant_a_user)
       resp = api_client.patch(
           "/api/v1/users/me/",
           {"display_name": "Updated", "role": "SUPERADMIN", "is_staff": True},
           format="json",
       )
       assert resp.status_code == 200
       tenant_a_user.refresh_from_db()
       assert tenant_a_user.role != "SUPERADMIN"
       assert tenant_a_user.is_staff is False
   ```

---

## Reference Library (Progressive Disclosure)

| Resource | Path | Read When... |
| :--- | :--- | :--- |
| **Django & DRF OWASP Hardening** | [references/django-owasp-hardening.md](references/django-owasp-hardening.md) | Configuring `settings.py` security flags, fixing BOLA/IDOR in ViewSets, preventing SQLi/SSRF/mass assignment, or securing file uploads. |
| **Angular & Bootstrap 5 Frontend Security** | [references/angular-bootstrap-frontend-security.md](references/angular-bootstrap-frontend-security.md) | Auditing Angular templates, `DomSanitizer`, `HttpInterceptor` XSRF/auth handling, Bootstrap 5 tooltips/popovers, strict CSP with `ngCspNonce`, or SRI. |
| **Auth, Session, JWT & OAuth2 Security** | [references/auth-session-jwt-oauth-security.md](references/auth-session-jwt-oauth-security.md) | Implementing Argon2id, OAuth2 PKCE/DPoP, JWT verification (`alg` pinning, rotation), cookie security, MFA step-up, or brute-force rate limiting. |

---

## Common Gotchas & Anti-Patterns

1. **Custom DRF `@action` Bypassing Object Permissions**: Defining `@action(detail=True)` and fetching `MyModel.objects.get(pk=pk)` directly skips both `get_queryset()` tenant scoping and `check_object_permissions()`. Always call `obj = self.get_object()`.
2. **CORS Wildcard or Origin Reflection with Credentials**: Setting `CORS_ALLOW_ALL_ORIGINS = True` alongside `CORS_ALLOW_CREDENTIALS = True` (or permissive regex patterns matching attacker subdomains) allows cross-origin credentialed data theft.
3. **JWT Algorithm Confusion & Unbounded Claims**: Accepting `alg: none` or failing to pass an explicit `algorithms=["RS256"]` list to `jwt.decode()`, or omitting `iss`, `aud`, and `exp` validation.
4. **Trusting `Content-Type` Header on File Uploads**: Attackers trivially send `Content-Type: image/png` with an HTML/SVG/script payload. Always inspect file headers/magic bytes and serve user uploads from an isolated domain (`*-usercontent.example.com`) with `Content-Disposition: attachment`.
5. **Bootstrap 5 `html: true` + User Input**: Enabling `html: true` on Bootstrap tooltips/popovers and disabling `sanitize: false` to allow custom styling introduces immediate DOM XSS when displaying usernames or comments.

---

## Verification & Completion Checklist

- [ ] `python manage.py check --deploy` passes with zero unaddressed security warnings.
- [ ] Every DRF ViewSet scopes `get_queryset()` by tenant/owner and uses explicit `fields` + `read_only_fields` on serializers.
- [ ] Zero raw SQL string formatting (`f"..."` in `.raw()`, `.extra()`, `RawSQL`, or `cursor.execute()`) exists in the codebase.
- [ ] Outbound HTTP fetchers validate resolved IP addresses against private/metadata ranges before connecting.
- [ ] Angular codebase contains zero unreviewed `bypassSecurityTrust*` calls, zero `localStorage` access token persistence, and enables `withXsrfConfiguration` + `ngCspNonce`.
- [ ] Automated `pytest` security tests verify BOLA/IDOR denial, mass-assignment rejection, and auth rate limiting.
