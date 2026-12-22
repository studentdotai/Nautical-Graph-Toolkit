# Angular 17+ & Bootstrap 5 Frontend Security Reference

## Table of Contents
1. [Angular DOM Sanitization & Avoiding `bypassSecurityTrust*`](#1-angular-dom-sanitization--avoiding-bypasssecuritytrust)
2. [Bootstrap 5 Tooltip, Popover & Modal Sanitization Rules](#2-bootstrap-5-tooltip-popover--modal-sanitization-rules)
3. [Strict Content Security Policy (CSP) with Nonces (`ngCspNonce`)](#3-strict-content-security-policy-csp-with-nonces-ngcspnonce)
4. [HttpClient XSRF Protection & Safe Interceptor Design](#4-httpclient-xsrf-protection--safe-interceptor-design)
5. [Subresource Integrity (SRI) & Anti-XS-Leaks Headers](#5-subresource-integrity-sri--anti-xs-leaks-headers)

---

## 1. Angular DOM Sanitization & Avoiding `bypassSecurityTrust*`

Angular automatically encodes template interpolations (`{{ untrusted }}`) and sanitizes property bindings (`[innerHTML]="untrusted"`). DOM XSS occurs when developers explicitly disable Angular's sanitizer or manipulate the DOM directly.

```typescript
// ❌ VULNERABLE: Bypasses Angular DomSanitizer and injects raw HTML/scripts directly into DOM
import { Component, ElementRef, inject, Input, OnChanges } from '@angular/core';
import { DomSanitizer, SafeHtml } from '@angular/platform-browser';

@Component({
  selector: 'app-comment-preview-vulnerable',
  standalone: true,
  template: `<div [innerHTML]="trustedHtml"></div>`
})
export class CommentPreviewVulnerableComponent implements OnChanges {
  @Input({ required: true }) rawComment = '';
  private sanitizer = inject(DomSanitizer);
  private el = inject(ElementRef);
  trustedHtml!: SafeHtml;

  ngOnChanges(): void {
    // 1. Direct bypass leads to XSS if rawComment contains <img src=x onerror=alert(1)>
    this.trustedHtml = this.sanitizer.bypassSecurityTrustHtml(this.rawComment);
    // 2. Direct nativeElement manipulation also bypasses Angular sanitization
    this.el.nativeElement.innerHTML = this.rawComment;
  }
}
```

```typescript
// ✅ SECURE: Let Angular sanitize [innerHTML] natively or pre-sanitize with DOMPurify + URL scheme validation
import { Component, computed, input } from '@angular/core';
import DOMPurify from 'dompurify';

@Component({
  selector: 'app-comment-preview-secure',
  standalone: true,
  template: `
    <!-- Angular's built-in HTML context sanitizer strips <script>, on* handlers, and javascript: URLs -->
    <div class="comment-body" [innerHTML]="cleanHtml()"></div>
    @if (safeProfileUrl(); as url) {
      <a [href]="url" rel="noopener noreferrer" target="_blank">Author Website</a>
    }
  `
})
export class CommentPreviewSecureComponent {
  readonly rawComment = input.required<string>();
  readonly authorWebsite = input<string>('');

  readonly cleanHtml = computed(() =>
    DOMPurify.sanitize(this.rawComment(), {
      ALLOWED_TAGS: ['b', 'i', 'em', 'strong', 'p', 'ul', 'ol', 'li', 'code', 'pre'],
      ALLOWED_ATTR: []
    })
  );

  readonly safeProfileUrl = computed(() => {
    const raw = this.authorWebsite().trim();
    if (!raw) return null;
    try {
      const parsed = new URL(raw);
      return parsed.protocol === 'https:' ? parsed.toString() : null;
    } catch {
      return null;
    }
  });
}
```

---

## 2. Bootstrap 5 Tooltip, Popover & Modal Sanitization Rules

Bootstrap 5 includes an internal allowlist sanitizer for `Tooltip`, `Popover`, and `Toast`. Never set `sanitize: false` when rendering dynamic data.

```typescript
// ❌ VULNERABLE: Disabling Bootstrap's built-in sanitizer with html: true enables DOM XSS
import { Popover } from 'bootstrap';

export function initPopoverVulnerable(el: HTMLElement, userBio: string): Popover {
  return new Popover(el, {
    html: true,
    sanitize: false, // DANGEROUS: Executes arbitrary <svg onload=...> inside userBio
    content: userBio
  });
}
```

```typescript
// ✅ SECURE: Prefer plain text (html: false) or enforce sanitize: true with a strict allowList
import { Popover } from 'bootstrap';

export function initPopoverSecure(el: HTMLElement, userBio: string): Popover {
  return new Popover(el, {
    html: false, // Safest default: renders content via textContent
    sanitize: true,
    content: userBio
  });
}
```

---

## 3. Strict Content Security Policy (CSP) with Nonces (`ngCspNonce`)

A strict nonce-based CSP neutralizes reflected and stored XSS even if a sanitization bug slips through.

### 3.1 Django / Reverse Proxy CSP Header Generation
Generate a fresh 128-bit cryptographic nonce per HTTP response and attach the following header:

```http
Content-Security-Policy: default-src 'none'; script-src 'nonce-rAnd0mBase64Nonce==' 'strict-dynamic'; style-src 'self' 'nonce-rAnd0mBase64Nonce=='; img-src 'self' data: https:; font-src 'self'; connect-src 'self' https://api.example.com; frame-ancestors 'none'; base-uri 'none'; form-action 'self'; object-src 'none'; upgrade-insecure-requests;
```

### 3.2 Wiring `ngCspNonce` in Angular `index.html`
Inject the server-generated nonce into the root element so Angular automatically attaches `nonce="..."` to all dynamically injected `<style>` and `<script>` elements:

```html
<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <title>Secure Portal</title>
  <base href="/">
</head>
<body>
  <!-- Server template / reverse proxy substitutes {{ CSP_NONCE }} per request -->
  <app-root ngCspNonce="{{ CSP_NONCE }}"></app-root>
</body>
</html>
```

---

## 4. HttpClient XSRF Protection & Safe Interceptor Design

1. **Configure Built-In XSRF Support**: Ensure Angular reads Django's `csrftoken` cookie and sends `X-CSRFToken` only on mutating requests to relative/same-origin API paths.
2. **Prevent Token Leakage to Third-Party Origins**: Any custom `HttpInterceptorFn` attaching an `Authorization` header MUST verify the target URL origin against an explicit allowlist before attaching credentials.

```typescript
// src/app/app.config.ts
import { ApplicationConfig } from '@angular/core';
import {
  HttpInterceptorFn,
  provideHttpClient,
  withInterceptors,
  withXsrfConfiguration
} from '@angular/common/http';
import { environment } from '../environments/environment';

export const strictOriginAuthInterceptor: HttpInterceptorFn = (req, next) => {
  // Never attach tokens or withCredentials to third-party origins!
  const isTrustedApi =
    req.url.startsWith('/api/') || req.url.startsWith(environment.trustedApiOrigin);

  if (!isTrustedApi) {
    return next(req);
  }

  const secureReq = req.clone({
    withCredentials: true,
    setHeaders: {
      'X-Requested-With': 'XMLHttpRequest'
    }
  });
  return next(secureReq);
};

export const appConfig: ApplicationConfig = {
  providers: [
    provideHttpClient(
      withXsrfConfiguration({
        cookieName: 'csrftoken',
        headerName: 'X-CSRFToken'
      }),
      withInterceptors([strictOriginAuthInterceptor])
    )
  ]
};
```

---

## 5. Subresource Integrity (SRI) & Anti-XS-Leaks Headers

1. **Enable Subresource Integrity in `angular.json`**:
   Ensure every production build computes SHA-384 hashes for generated bundles:
   ```json
   "configurations": {
     "production": {
       "subresourceIntegrity": true,
       "optimization": true,
       "sourceMap": false
     }
   }
   ```
2. **Enforce Cross-Origin Isolation & Anti-Framing Headers**:
   - `X-Frame-Options: DENY` + CSP `frame-ancestors 'none'` (blocks Clickjacking).
   - `Cross-Origin-Opener-Policy: same-origin` (isolates browsing context group from cross-origin popups).
   - `Cross-Origin-Resource-Policy: same-origin` (prevents cross-origin `no-cors` script/image reads).
   - `Permissions-Policy: camera=(), microphone=(), geolocation=(), payment=()` (disables unused browser hardware APIs).
