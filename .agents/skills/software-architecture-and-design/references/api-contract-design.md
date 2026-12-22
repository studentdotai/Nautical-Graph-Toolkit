# Contract-First API Design (OpenAPI 3.1, Pagination, Idempotency & RFC 9457)

## Table of Contents
1. [Contract-First Workflow Across Backend, Web & Mobile](#1-contract-first-workflow-across-backend-web--mobile)
2. [Resource Naming & HTTP Semantics](#2-resource-naming--http-semantics)
3. [Standardized Error Handling: RFC 9457 Problem Details](#3-standardized-error-handling-rfc-9457-problem-details)
4. [Pagination Architecture: Cursor vs. Offset](#4-pagination-architecture-cursor-vs-offset)
5. [Idempotency & Concurrency Control (`Idempotency-Key` & `ETag`)](#5-idempotency--concurrency-control-idempotency-key--etag)
6. [Complete OpenAPI 3.1 Production Snippet](#6-complete-openapi-31-production-snippet)
7. [Schema Evolution & Backwards-Compatibility Rules](#7-schema-evolution--backwards-compatibility-rules)

---

## 1. Contract-First Workflow Across Backend, Web & Mobile

Never allow frontend (Angular) or mobile (Flutter) engineers to guess payload shapes from reading Django `views.py` or inspecting ad-hoc `curl` responses.

```text
[1. Author/Update OpenAPI 3.1 Spec] (or annotated drf-spectacular / django-ninja schema)
        │
        ├──> [2a. Validate Spec] (Spectral linter: RFC 9457 errors, pagination, naming)
        ├──> [2b. Implement Backend] (Django service + serializer validated against schema in pytest)
        ├──> [2c. Generate/Verify TypeScript Client] (Angular typed DTOs & Zod/TypeBox validators)
        └──> [2d. Generate/Verify Dart Client] (Flutter freezed/json_serializable DTOs)
```

---

## 2. Resource Naming & HTTP Semantics

| Design Aspect | Mandatory Standard | Anti-Pattern to Reject |
| :--- | :--- | :--- |
| **URI Nouns** | Plural kebab-case collections: `/api/v1/billing-cycles/{cycle_id}/invoices` | `/api/v1/getInvoice`, `/api/v1/billing_Cycle` |
| **State Transitions** | Either `PATCH /api/v1/invoices/{id}` or explicit sub-resource verb noun: `POST /api/v1/invoices/{id}/cancellation` | `GET /api/v1/invoices/{id}/cancel` (mutating via GET!) |
| **Timestamps** | ISO-8601 UTC strings with `Z` suffix: `"2026-11-02T14:30:00Z"` | Unix epoch integers mixed with local time strings |
| **Monetary Amounts** | Explicit minor units (`amount_cents: 12500`) or string-encoded decimal + ISO-4217 currency (`{"amount": "125.00", "currency": "USD"}`) | IEEE-754 floats (`125.0` -> precision loss!) |
| **Identifiers** | UUIDv7 (time-ordered) or prefixed opaque IDs (`inv_0192ed...`) | Sequential auto-increment integers exposed in public URLs (IDOR vector) |

---

## 3. Standardized Error Handling: RFC 9457 Problem Details

All error responses (`4xx` and `5xx`) MUST use `Content-Type: application/problem+json` conforming to **RFC 9457** (superseding RFC 7807). This allows a single HTTP interceptor in Angular (`HttpInterceptorFn`) and Flutter (`Dio` `Interceptor`) to parse every backend failure uniformly.

### Canonical RFC 9457 Error Payload
```json
{
  "type": "https://api.example.com/problems/validation-failed",
  "title": "Request Validation Failed",
  "status": 422,
  "detail": "One or more fields in the invoice settlement request failed domain validation.",
  "instance": "/api/v1/invoices/0192ed4a-8b12-7000-8000-1a2b3c4d5e6f/settlement",
  "code": "INVOICE_SETTLEMENT_INVALID",
  "correlation_id": "req_9f8e7d6c5b4a",
  "errors": [
    {
      "pointer": "#/amount/value",
      "code": "AMOUNT_EXCEEDS_BALANCE",
      "detail": "Settlement amount 500.00 USD exceeds remaining open balance of 350.00 USD."
    }
  ]
}
```

### Status Code Mapping Matrix
| HTTP Status | Problem `code` Category | When to Return |
| :--- | :--- | :--- |
| `400 Bad Request` | `MALFORMED_PAYLOAD` | Unparseable JSON, invalid query parameter syntax, missing required header |
| `401 Unauthorized` | `AUTHENTICATION_REQUIRED` | Missing, expired, or cryptographically invalid JWT / session token |
| `403 Forbidden` | `INSUFFICIENT_PERMISSIONS` | Authenticated actor lacks RBAC/ABAC permission or tenant access |
| `404 Not Found` | `RESOURCE_NOT_FOUND` | Target entity does not exist or is hidden by tenant isolation policy |
| `409 Conflict` | `STATE_CONFLICT` / `IDEMPOTENCY_CONFLICT` | ETag version mismatch, duplicate unique key, or concurrent mutation |
| `422 Unprocessable Content` | `DOMAIN_VALIDATION_FAILED` | Syntactically valid JSON that violates business invariants or field rules |
| `429 Too Many Requests` | `RATE_LIMIT_EXCEEDED` | Throttled; always include `Retry-After` HTTP header |
| `503 Service Unavailable` | `UPSTREAM_DEPENDENCY_UNAVAILABLE` | Transient database/upstream timeout; safe for idempotent retry |

---

## 4. Pagination Architecture: Cursor vs. Offset

Never return bare JSON arrays from collection endpoints. Choose the pagination strategy based on access patterns:

| Criterion | Cursor-Based Pagination (Default for Feeds & High-Write Tables) | Offset/Limit Pagination (Admin Tables with Page Jump) |
| :--- | :--- | :--- |
| **Query Parameters** | `?cursor=eyJjcmVhdGVkX2F0...&limit=25` | `?offset=50&limit=25` |
| **Database Performance** | $O(1)$ index seek via `WHERE (created_at, id) < (:ts, :id) ORDER BY created_at DESC, id DESC LIMIT 26` | Degrades to $O(N)$ full scan at large offsets (`OFFSET 100000`) |
| **Real-Time Insert Stability** | Immune to skipped or duplicate rows when new items arrive | Shifts page boundaries when rows are inserted/deleted |
| **Envelope Shape** | `{"data": [...], "pagination": {"next_cursor": "...", "prev_cursor": null, "has_more": true}}` | `{"data": [...], "pagination": {"total_count": 420, "offset": 50, "limit": 25}}` |

---

## 5. Idempotency & Concurrency Control (`Idempotency-Key` & `ETag`)

### 1. Safe Retries with `Idempotency-Key`
Mobile (Flutter) and web (Angular) clients frequently experience dropped connections after the server has already processed a `POST` request.
- Clients generate a UUIDv4/v7 `Idempotency-Key` header per distinct user intent.
- Backend stores `(organization_id, idempotency_key, request_hash)` with a 24-hour TTL:
  - **First request**: Locks key, executes transaction, caches status + response body, returns `201 Created`.
  - **Duplicate request while in-flight**: Returns `409 Conflict` (`IDEMPOTENCY_REQUEST_IN_FLIGHT`).
  - **Duplicate request with identical payload after completion**: Replays cached `201 Created` response with header `Idempotent-Replayed: true`.
  - **Duplicate key with mutated payload**: Returns `422 Unprocessable Content` (`IDEMPOTENCY_KEY_REUSED_WITH_DIFFERENT_PAYLOAD`).

### 2. Optimistic Concurrency with `ETag` and `If-Match`
Prevent the **Lost Update Problem** when two users edit the same resource:
- `GET /api/v1/orders/{id}` returns header `ETag: "v4"` (derived from integer `version` or `updated_at` hash).
- `PATCH /api/v1/orders/{id}` requires header `If-Match: "v4"`.
- If the database row's current version is no longer `4`, return `412 Precondition Failed` (or `409 Conflict`) so the client can prompt for conflict resolution.

---

## 6. Complete OpenAPI 3.1 Production Snippet

```yaml
openapi: 3.1.0
info:
  title: Billing Domain API
  version: 1.0.0
paths:
  /api/v1/invoices/{invoice_id}/settlement:
    post:
      operationId: settleInvoice
      summary: Record payment settlement against an open invoice
      parameters:
        - name: invoice_id
          in: path
          required: true
          schema:
            type: string
            format: uuid
        - name: Idempotency-Key
          in: header
          required: true
          schema:
            type: string
            minLength: 16
            maxLength: 128
      requestBody:
        required: true
        content:
          application/json:
            schema:
              $ref: '#/components/schemas/InvoiceSettlementRequest'
      responses:
        '200':
          description: Invoice settled successfully
          content:
            application/json:
              schema:
                $ref: '#/components/schemas/InvoiceResponse'
        '409':
          $ref: '#/components/responses/ProblemDetailsError'
        '422':
          $ref: '#/components/responses/ProblemDetailsError'
components:
  schemas:
    InvoiceSettlementRequest:
      type: object
      required: [amount_cents, currency, payment_reference]
      additionalProperties: false
      properties:
        amount_cents:
          type: integer
          minimum: 1
        currency:
          type: string
          pattern: '^[A-Z]{3}$'
        payment_reference:
          type: string
          minLength: 1
          maxLength: 120
```

---

## 7. Schema Evolution & Backwards-Compatibility Rules

Mobile clients (Flutter iOS/Android) cannot be force-upgraded instantaneously. Enforce **Additive-Only Evolution** within a major version (`/api/v1/`):

1. **Never remove or rename** an existing response field in `/api/v1/`. Mark it `deprecated: true` and keep populating it until telemetry confirms zero legacy client traffic.
2. **Never add a new required request property** to an existing endpoint; new request fields must be optional or default safely on the backend.
3. **Never narrow an existing request type** or add new enum values to a response without ensuring client enum decoders have an explicit `unknown` fallback branch (`@JsonEnum(alwaysCreate: true)` with `unknownEnumValue` in Dart).
