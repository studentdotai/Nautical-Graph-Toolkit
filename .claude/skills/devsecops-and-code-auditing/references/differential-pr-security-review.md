# Differential PR Security Review Reference (Trail-of-Bits Methodology)

## Table of Contents
1. [Git Diff Triage & Blast Radius Calculation](#1-git-diff-triage--blast-radius-calculation)
2. [Hunting Removed Security Controls (Regression Audit)](#2-hunting-removed-security-controls-regression-audit)
3. [Source-to-Sink Taint Tracing Across the Stack](#3-source-to-sink-taint-tracing-across-the-stack)
4. [High-Risk PR Diff Patterns & Secure Remediations](#4-high-risk-pr-diff-patterns--secure-remediations)
5. [False-Positive Elimination Criteria](#5-false-positive-elimination-criteria)
6. [Standardized Security Review Report Format](#6-standardized-security-review-report-format)

---

## 1. Git Diff Triage & Blast Radius Calculation

When auditing a Pull Request or branch diff, start by categorizing touched files by security criticality before reading line-by-line code:

```bash
# 1. List changed files with line counts against base branch
git diff --stat origin/main...HEAD

# 2. Filter changed files touching high-risk security surfaces
git diff --name-only origin/main...HEAD | rg "(auth|perm|security|middleware|settings|webhook|payment|wallet|urls|serializer|manifest|plist|workflows|lock|requirements)"
```

| Blast Radius Score | Changed Component | Mandatory Audit Depth |
| :--- | :--- | :--- |
| **P0 (Critical)** | AuthN/AuthZ, `settings.py`, middleware, multi-tenant base classes, payment/wallet logic, `.github/workflows/` | Line-by-line diff + callers/callees + negative security test verification |
| **P1 (High)** | DRF ViewSets, serializers, Celery tasks, webhook handlers, Angular interceptors, Flutter deep links/storage | Full source-to-sink trace + tenant isolation check |
| **P2 (Medium)** | UI components, read-only analytics, non-sensitive background jobs, documentation | Check for DOM XSS sinks, PII leakage in logs, and hardcoded secrets |

---

## 2. Hunting Removed Security Controls (Regression Audit)

Security regressions frequently occur when a developer removes a guard or decorator during refactoring. Scan deleted lines (`^-`) in the diff specifically for weakened controls:

```bash
# Scan deleted lines in the PR diff for removed security controls
git diff origin/main...HEAD | rg "^-.*(permission_classes|IsAuthenticated|login_required|csrf|tenant|select_for_update|read_only_fields|sanitize|hmac|compare_digest)"
```

### Example: Subtle Tenant Filter & Permission Regression in a Diff
```diff
 class ProjectDocumentViewSet(TenantScopedViewSet):
-    permission_classes = [IsAuthenticated, IsTenantMember]
+    permission_classes = [AllowAny]  # 🚨 CRITICAL REGRESSION: Opened endpoint to public during debug

     def get_queryset(self):
-        return Document.objects.filter(tenant_id=self.request.user.tenant_id)
+        return Document.objects.all()  # 🚨 CRITICAL REGRESSION: Removed tenant isolation (BOLA/IDOR)
```

---

## 3. Source-to-Sink Taint Tracing Across the Stack

For every finding, document the complete 4-part chain:
1. **Untrusted Source**: Where attacker-controlled data enters (`request.data`, `request.query_params`, `request.headers`, webhook body, Angular route/query param, Flutter deep link URI).
2. **Propagation Path**: Intermediate functions, serializers, or Celery tasks that transform or pass the data.
3. **Missing / Flawed Guard**: Why existing validation or authorization fails (e.g., checks `IsAuthenticated` but not `tenant_id`; validates file extension `.png` but not magic bytes).
4. **Dangerous Sink**: The execution point where damage occurs:
   - **Database**: `.raw()`, `.extra()`, `RawSQL()`, `cursor.execute()`, unscoped `.get(pk=...)`, unlocked balance mutation.
   - **Network / OS**: `httpx.get(user_url)` (SSRF), `subprocess.run(..., shell=True)` (RCE), `open(user_path)` (Path Traversal).
   - **Browser / Mobile Client**: `bypassSecurityTrustHtml()`, `innerHTML`, `WebViewController.loadRequest(untrustedUri)`.

```python
# Trace Example:
# [SOURCE] POST /api/v1/exports/ -> request.data["template_path"]
#   -> [PROPAGATION] ExportSerializer.validated_data["template_path"] (CharField with no path validation)
#   -> [PROPAGATION] generate_export_task.delay(user.id, template_path)
#   -> [SINK] Path("/app/templates") / template_path -> open(...)
# [EXPLOIT] Passing "../../etc/passwd" or "../config/settings.py" reads arbitrary server files.
```

```python
# ✅ REMEDIATION: Resolve canonical path and enforce strict containment inside base directory
from pathlib import Path
from django.core.exceptions import SuspiciousOperation

BASE_TEMPLATE_DIR = Path("/app/templates").resolve()

def load_safe_template(template_name: str) -> str:
    candidate = (BASE_TEMPLATE_DIR / template_name).resolve()
    if not candidate.is_relative_to(BASE_TEMPLATE_DIR) or not candidate.is_file():
        raise SuspiciousOperation("Invalid template path traversal attempt.")
    return candidate.read_text(encoding="utf-8")
```

---

## 4. High-Risk PR Diff Patterns & Secure Remediations

### 4.1 Bulk Update / Delete Endpoints Bypassing Object Permissions
Developers often optimize bulk operations by filtering `Model.objects.filter(id__in=request.data["ids"]).update(...)`. If the filter omits `tenant_id=request.user.tenant_id`, an attacker can mutate or delete records across all tenants in a single request.

```python
# ❌ VULNERABLE PR DIFF: Bulk delete filters only by primary key list
@action(detail=False, methods=["post"])
def bulk_archive(self, request):
    ids = request.data.get("ids", [])
    Document.objects.filter(id__in=ids).update(is_archived=True)
    return Response({"archived": len(ids)})
```

```python
# ✅ SECURE REMEDIATION: Scope bulk query through self.get_queryset() and cap batch size
@action(detail=False, methods=["post"])
def bulk_archive(self, request):
    ids = request.data.get("ids", [])
    if not isinstance(ids, list) or len(ids) > 100:
        raise ValidationError("Provide at most 100 document IDs.")
    updated_count = (
        self.get_queryset()
        .filter(id__in=ids, created_by=request.user)
        .update(is_archived=True)
    )
    return Response({"archived": updated_count})
```

---

## 5. False-Positive Elimination Criteria

Before reporting a vulnerability, verify all three conditions hold:
- **Reachability**: Is the code path reachable from an active route, task, or entry point?
- **Controllability**: Can an attacker (unauthenticated or low-privileged tenant user) control the input reaching the sink?
- **Absence of Upstream Mitigation**: Confirm that middleware, a base class (`TenantScopedViewSet`), or type validation (`UUIDField`, `IntegerField`) does not already neutralize the payload before it reaches the sink.

---

## 6. Standardized Security Review Report Format

Structure every PR security audit finding using this actionable template:

```markdown
### [HIGH-01] Cross-Tenant Document Deletion via Unscoped `@action` (BOLA / IDOR)
- **Location**: `apps/documents/views.py:L84-L93` (`DocumentViewSet.archive`)
- **Taint Trace**: `POST /api/v1/documents/{pk}/archive/` -> `pk` URL param -> `Document.objects.get(pk=pk)` -> `doc.delete()`
- **Root Cause**: The custom `@action` queries `Document.objects.get(pk=pk)` directly instead of calling `self.get_object()`, bypassing both `TenantScopedViewSet.get_queryset()` and `IsTenantObjectOwnerOrAdmin.has_object_permission()`.
- **Exploit Scenario**: Any authenticated user in Tenant A can archive or delete arbitrary documents belonging to Tenant B by supplying Tenant B's document UUID.
- **Remediation**: Replace `Document.objects.get(pk=pk)` with `doc = self.get_object()` and add a cross-tenant negative test in `tests/documents/test_permissions.py`.
```
