# Django & DRF OWASP Top 10 & ASVS Hardening Reference

## Table of Contents
1. [Production `settings.py` Security Baseline](#1-production-settingspy-security-baseline)
2. [Preventing BOLA / IDOR via Tenant-Scoped QuerySets](#2-preventing-bola--idor-via-tenant-scoped-querysets)
3. [Preventing Mass Assignment & Secret Leakage in DRF Serializers](#3-preventing-mass-assignment--secret-leakage-in-drf-serializers)
4. [ORM SQL Injection Pitfalls & Safe Parameterization](#4-orm-sql-injection-pitfalls--safe-parameterization)
5. [Outbound SSRF Prevention](#5-outbound-ssrf-prevention)
6. [Safe File Upload Validation & Storage](#6-safe-file-upload-validation--storage)

---

## 1. Production `settings.py` Security Baseline

Never deploy a Django service without enforcing these production flags in `config/settings/production.py`:

```python
import os

DEBUG = False
SECRET_KEY = os.environ["DJANGO_SECRET_KEY"]  # >= 50 high-entropy bytes; never fallback to a default in prod
ALLOWED_HOSTS = [h.strip() for h in os.environ["DJANGO_ALLOWED_HOSTS"].split(",") if h.strip()]
CSRF_TRUSTED_ORIGINS = [o.strip() for o in os.environ["DJANGO_CSRF_TRUSTED_ORIGINS"].split(",") if o.strip()]

# TLS & Transport Security
SECURE_PROXY_SSL_HEADER = ("HTTP_X_FORWARDED_PROTO", "https")
USE_X_FORWARDED_HOST = True
SECURE_SSL_REDIRECT = True
SECURE_HSTS_SECONDS = 63072000  # 2 years
SECURE_HSTS_INCLUDE_SUBDOMAINS = True
SECURE_HSTS_PRELOAD = True

# Cookie & Browser Hardening
SESSION_COOKIE_SECURE = True
SESSION_COOKIE_HTTPONLY = True
SESSION_COOKIE_SAMESITE = "Lax"  # Use "Strict" for high-sensitivity admin apps
SESSION_COOKIE_AGE = 28800  # 8 hours absolute session lifetime
CSRF_COOKIE_SECURE = True
CSRF_COOKIE_HTTPONLY = False  # False only if Angular reads XSRF-TOKEN cookie; otherwise True with template token
CSRF_COOKIE_SAMESITE = "Lax"

SECURE_CONTENT_TYPE_NOSNIFF = True
SECURE_REFERRER_POLICY = "strict-origin-when-cross-origin"
X_FRAME_OPTIONS = "DENY"
DATA_UPLOAD_MAX_MEMORY_SIZE = 5 * 1024 * 1024  # 5 MB cap on request body
```

---

## 2. Preventing BOLA / IDOR via Tenant-Scoped QuerySets

Broken Object Level Authorization (OWASP API1) is the #1 vulnerability in DRF APIs.

```python
# ❌ VULNERABLE: Global queryset + direct .objects.get() in custom action allows cross-tenant IDOR
class InvoiceViewSetVulnerable(viewsets.ModelViewSet):
    queryset = Invoice.objects.all()
    serializer_class = InvoiceSerializer
    permission_classes = [IsAuthenticated]

    @action(detail=True, methods=["post"])
    def approve(self, request, pk=None):
        invoice = Invoice.objects.get(pk=pk)  # Bypasses tenant scope & object permissions!
        invoice.status = "APPROVED"
        invoice.save()
        return Response({"status": "approved"})
```

```python
# ✅ SECURE: Mandatory tenant-scoped base ViewSet + object-level permission check via self.get_object()
from rest_framework import permissions, viewsets
from rest_framework.decorators import action
from rest_framework.response import Response

class IsTenantObjectOwnerOrAdmin(permissions.BasePermission):
    def has_permission(self, request, view) -> bool:
        return bool(request.user and request.user.is_authenticated and getattr(request.user, "tenant_id", None))

    def has_object_permission(self, request, view, obj) -> bool:
        if obj.tenant_id != request.user.tenant_id:
            return False
        if request.method in permissions.SAFE_METHODS:
            return True
        return obj.created_by_id == request.user.id or request.user.role == "TENANT_ADMIN"

class TenantScopedViewSet(viewsets.ModelViewSet):
    permission_classes = [IsTenantObjectOwnerOrAdmin]

    def get_queryset(self):
        user = self.request.user
        if not user.is_authenticated or not getattr(user, "tenant_id", None):
            return self.queryset.none()
        return super().get_queryset().filter(tenant_id=user.tenant_id)

    def perform_create(self, serializer):
        serializer.save(tenant_id=self.request.user.tenant_id, created_by=self.request.user)

class InvoiceViewSetSecure(TenantScopedViewSet):
    queryset = Invoice.objects.select_related("created_by")
    serializer_class = InvoiceReadSerializer

    @action(detail=True, methods=["post"])
    def approve(self, request, pk=None):
        invoice = self.get_object()  # Enforces get_queryset() tenant filter AND has_object_permission()
        approve_invoice_service(invoice=invoice, actor=request.user)
        return Response({"status": "approved"})
```

---

## 3. Preventing Mass Assignment & Secret Leakage in DRF Serializers

```python
# ❌ VULNERABLE: Exposes internal fields (password_hash, stripe_secret) and allows mass assignment of role/tenant_id
class UserProfileSerializerVulnerable(serializers.ModelSerializer):
    class Meta:
        model = User
        fields = "__all__"
```

```python
# ✅ SECURE: Explicit allowlist of fields, strict read_only_fields, and write_only secret handling
class UserProfileUpdateSerializer(serializers.ModelSerializer):
    class Meta:
        model = User
        fields = ("id", "email", "display_name", "timezone", "role", "tenant_id")
        read_only_fields = ("id", "email", "role", "tenant_id")

# Sensitive data scrubbing in Django LOGGING
LOGGING = {
    "version": 1,
    "disable_existing_loggers": False,
    "filters": {
        "require_debug_false": {"()": "django.utils.log.RequireDebugFalse"},
    },
    "handlers": {
        "console": {"class": "logging.StreamHandler"},
    },
    "root": {"handlers": ["console"], "level": "INFO"},
}
# Always decorate sensitive views/functions with @sensitive_variables("password", "token", "secret")
# and @sensitive_post_parameters("password", "current_password", "new_password", "otp_code")
```

---

## 4. ORM SQL Injection Pitfalls & Safe Parameterization

Django's ORM is safe by default **except** when developers use `.raw()`, `.extra()`, `RawSQL()`, `cursor.execute()`, or dynamic column/JSON key interpolation:

```python
# ❌ VULNERABLE: String interpolation in RawSQL and dynamic order_by
sort_col = request.query_params.get("sort", "created_at")
users = User.objects.annotate(
    score=RawSQL(f"SELECT score FROM metrics WHERE tag = '{request.query_params.get('tag')}'", [])
).order_by(sort_col)
```

```python
# ✅ SECURE: Parameterized RawSQL + strict column allowlist for sorting
ALLOWED_SORT_FIELDS = {"created_at": "created_at", "-created_at": "-created_at", "email": "email"}
sort_col = ALLOWED_SORT_FIELDS.get(request.query_params.get("sort", ""), "-created_at")
tag_param = request.query_params.get("tag", "")

users = User.objects.annotate(
    score=RawSQL("SELECT score FROM metrics WHERE tag = %s", [tag_param])
).order_by(sort_col)
```

---

## 5. Outbound SSRF Prevention

When fetching user-supplied URLs (webhook testing, avatar imports, link previews), validate the scheme, port, and DNS-resolved IP addresses against private, loopback, link-local, and cloud metadata (`169.254.169.254`) networks:

```python
import ipaddress
import socket
from urllib.parse import urlparse
import httpx
from django.core.exceptions import SuspiciousOperation

ALLOWED_PORTS = {80, 443}

def validate_public_url(url: str) -> str:
    parsed = urlparse(url)
    if parsed.scheme not in ("http", "https") or not parsed.hostname:
        raise SuspiciousOperation("Only HTTP/HTTPS URLs with a valid hostname are allowed.")
    port = parsed.port or (443 if parsed.scheme == "https" else 80)
    if port not in ALLOWED_PORTS:
        raise SuspiciousOperation("Disallowed destination port.")

    try:
        addr_info = socket.getaddrinfo(parsed.hostname, port, proto=socket.IPPROTO_TCP)
    except socket.gaierror as exc:
        raise SuspiciousOperation("Hostname resolution failed.") from exc

    for _, _, _, _, sockaddr in addr_info:
        ip = ipaddress.ip_address(sockaddr[0])
        if (
            ip.is_private
            or ip.is_loopback
            or ip.is_link_local
            or ip.is_multicast
            or ip.is_reserved
            or ip.is_unspecified
        ):
            raise SuspiciousOperation(f"Outbound connection to non-public IP {ip} is forbidden.")
    return url

def safe_fetch(url: str) -> bytes:
    validate_public_url(url)
    with httpx.Client(follow_redirects=False, timeout=5.0) as client:
        response = client.get(url)
        response.raise_for_status()
        return response.content[: 2 * 1024 * 1024]  # Cap response at 2 MB
```

---

## 6. Safe File Upload Validation & Storage

```python
import uuid
from pathlib import Path
from PIL import Image, UnidentifiedImageError
from rest_framework import serializers

ALLOWED_IMAGE_FORMATS = {"JPEG": ".jpg", "PNG": ".png", "WEBP": ".webp"}
MAX_UPLOAD_BYTES = 5 * 1024 * 1024

def validate_and_rename_image(uploaded_file) -> str:
    if uploaded_file.size > MAX_UPLOAD_BYTES:
        raise serializers.ValidationError("File exceeds 5 MB limit.")
    try:
        img = Image.open(uploaded_file)
        img.verify()  # Verifies structural integrity and magic bytes
        fmt = img.format
    except (UnidentifiedImageError, OSError) as exc:
        raise serializers.ValidationError("Invalid or corrupted image file.") from exc
    finally:
        uploaded_file.seek(0)

    if fmt not in ALLOWED_IMAGE_FORMATS:
        raise serializers.ValidationError("Only JPEG, PNG, and WEBP images are permitted (SVG is forbidden).")

    # Never use uploaded_file.name directly (prevents path traversal & extension spoofing)
    return f"uploads/{uuid.uuid4().hex}{ALLOWED_IMAGE_FORMATS[fmt]}"
```
