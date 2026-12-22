# Authentication, Session, JWT & OAuth2 Security Reference

## Table of Contents
1. [Argon2id Password Hashing & Validation in Django](#1-argon2id-password-hashing--validation-in-django)
2. [Session Security vs. Short-Lived JWTs with Refresh Rotation](#2-session-security-vs-short-lived-jwts-with-refresh-rotation)
3. [OAuth2 / OIDC with PKCE (`S256`) & State Binding](#3-oauth2--oidc-with-pkce-s256--state-binding)
4. [Strict JWT Verification (`alg` Pinning & Claim Validation)](#4-strict-jwt-verification-alg-pinning--claim-validation)
5. [MFA / TOTP Step-Up & Brute-Force Rate Limiting](#5-mfa--totp-step-up--brute-force-rate-limiting)

---

## 1. Argon2id Password Hashing & Validation in Django

Configure **Argon2id** (`django[argon2]`) as the primary hasher following OWASP Password Storage Cheat Sheet parameters:

```python
# config/settings/base.py
PASSWORD_HASHERS = [
    "django.contrib.auth.hashers.Argon2PasswordHasher",
    "django.contrib.auth.hashers.PBKDF2PasswordHasher",
]

AUTH_PASSWORD_VALIDATORS = [
    {"NAME": "django.contrib.auth.password_validation.UserAttributeSimilarityValidator"},
    {
        "NAME": "django.contrib.auth.password_validation.MinimumLengthValidator",
        "OPTIONS": {"min_length": 12},
    },
    {"NAME": "django.contrib.auth.password_validation.CommonPasswordValidator"},
    {"NAME": "django.contrib.auth.password_validation.NumericPasswordValidator"},
]
```

Always call `django.contrib.auth.login(request, user)` after authentication so Django rotates the session key (`request.session.cycle_key()`) and prevents **Session Fixation**. When a user changes their password, call `update_session_auth_hash(request, user)` for the current session and revoke all other active sessions/refresh tokens.

---

## 2. Session Security vs. Short-Lived JWTs with Refresh Rotation

### 2.1 Cookie-Backed Refresh Token + In-Memory Access Token Pattern
If JWTs are required across services, never store tokens in `localStorage`. Instead:
- Issue a short-lived **Access Token** (`exp <= 5–10 minutes`) returned in the JSON body and kept strictly in Angular memory (a reactive signal/service property).
- Issue the **Refresh Token** in an `HttpOnly; Secure; SameSite=Strict; Path=/api/v1/auth/token/refresh/` cookie.
- Rotate the refresh token on every use and track token families (`family_id`, `jti`) in Redis/PostgreSQL. If a previously rotated refresh token is presented again, **immediately revoke the entire token family** (compromise detection).

```python
# apps/authn/cookies.py
from django.conf import settings
from rest_framework.response import Response

def set_refresh_token_cookie(response: Response, refresh_token: str) -> None:
    response.set_cookie(
        key=" __Host-refresh_token" if not settings.DEBUG else "refresh_token",
        value=refresh_token,
        max_age=7 * 24 * 3600,
        secure=not settings.DEBUG,
        httponly=True,
        samesite="Strict",
        path="/api/v1/auth/token/refresh/",
    )
```

---

## 3. OAuth2 / OIDC with PKCE (`S256`) & State Binding

Public clients (Angular SPAs and Flutter apps) and confidential backends MUST enforce **PKCE (`code_challenge_method=S256`)** and a cryptographically random `state` parameter bound to the user's pre-auth session cookie:

```python
import base64
import hashlib
import secrets
from django.core.exceptions import PermissionDenied

def generate_pkce_pair() -> tuple[str, str]:
    code_verifier = secrets.token_urlsafe(64)
    digest = hashlib.sha256(code_verifier.encode("ascii")).digest()
    code_challenge = base64.urlsafe_b64encode(digest).rstrip(b"=").decode("ascii")
    return code_verifier, code_challenge

def verify_oauth_callback_state(request, received_state: str, redirect_uri: str) -> None:
    expected_state = request.session.pop("oauth_state", None)
    if not expected_state or not secrets.compare_digest(expected_state, received_state):
        raise PermissionDenied("Invalid OAuth state parameter (CSRF detected).")

    # Strict exact-match redirect_uri validation to prevent open redirects / code interception
    if redirect_uri not in settings.ALLOWED_OAUTH_REDIRECT_URIS:
        raise PermissionDenied("Untrusted OAuth redirect_uri.")
```

---

## 4. Strict JWT Verification (`alg` Pinning & Claim Validation)

```python
# ❌ VULNERABLE: Trusts token header algorithm or disables signature/audience checks
payload = jwt.decode(token, options={"verify_signature": False})
```

```python
# ✅ SECURE: Pin asymmetric algorithm (RS256/EdDSA), require exp/iat/nbf/iss/aud/sub/jti, and check revocation list
import jwt
from django.conf import settings
from django.core.cache import cache
from rest_framework.exceptions import AuthenticationFailed

ALLOWED_JWT_ALGORITHMS = ["RS256"]

def decode_and_verify_access_token(token: str) -> dict:
    try:
        header = jwt.get_unverified_header(token)
        if header.get("alg") not in ALLOWED_JWT_ALGORITHMS:
            raise AuthenticationFailed("Disallowed JWT signing algorithm.")

        payload = jwt.decode(
            token,
            key=settings.JWT_PUBLIC_VERIFYING_KEY,
            algorithms=ALLOWED_JWT_ALGORITHMS,
            issuer=settings.JWT_ISSUER,
            audience=settings.JWT_AUDIENCE,
            leeway=10,
            options={
                "require": ["exp", "iat", "iss", "aud", "sub", "jti", "tenant_id"],
                "verify_signature": True,
                "verify_exp": True,
                "verify_iss": True,
                "verify_aud": True,
            },
        )
    except jwt.PyJWTError as exc:
        raise AuthenticationFailed("Invalid or expired authentication token.") from exc

    if cache.get(f"revoked_jti:{payload['jti']}"):
        raise AuthenticationFailed("Token has been revoked.")

    return payload
```

---

## 5. MFA / TOTP Step-Up & Brute-Force Rate Limiting

### 5.1 Dual-Key Login & OTP Rate Limiting (IP + Account)
Attackers rotate source IPs during credential stuffing or brute-force 6-digit TOTP codes. Always rate-limit on **both** the client IP and a normalized hash of the target account identifier, and Prevent timing-based user enumeration when an account does not exist:

```python
import hashlib
from django.contrib.auth import authenticate
from django.contrib.auth.hashers import make_password
from django.core.cache import cache
from rest_framework.exceptions import PermissionDenied, Throttled

DUMMY_PASSWORD_HASH = make_password("dummy-constant-time-mitigation-secret")

def authenticate_with_rate_limit(*, request, email: str, password: str):
    normalized_email = email.strip().lower()
    email_hash = hashlib.sha256(normalized_email.encode("utf-8")).hexdigest()
    client_ip = request.META.get("REMOTE_ADDR", "unknown")

    ip_key = f"auth_fail:ip:{client_ip}"
    acct_key = f"auth_fail:acct:{email_hash}"

    if cache.get(ip_key, 0) >= 20 or cache.get(acct_key, 0) >= 5:
        raise Throttled(detail="Too many authentication attempts. Please try again later.")

    user = authenticate(request=request, username=normalized_email, password=password)
    if user is None:
        # Mitigate timing enumeration when user does not exist
        cache.set(ip_key, cache.get(ip_key, 0) + 1, timeout=900)
        cache.set(acct_key, cache.get(acct_key, 0) + 1, timeout=900)
        raise PermissionDenied("Invalid credentials.")

    cache.delete(acct_key)
    return user
```

### 5.2 TOTP Replay Prevention
When verifying a 6-digit TOTP code (`pyotp`), store the last accepted time-step counter (`last_verified_otp_counter`) on the user's MFA device record or in Redis with a 90-second TTL so the same OTP code cannot be replayed twice within its 30-second validity window.
