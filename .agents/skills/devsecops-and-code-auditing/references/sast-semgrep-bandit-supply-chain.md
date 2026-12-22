# SAST (Semgrep, Bandit, Gitleaks) & Supply-Chain Auditing Reference

## Table of Contents
1. [Custom Semgrep Rules for Django, Angular & Flutter](#1-custom-semgrep-rules-for-django-angular--flutter)
2. [Python Security Scanning with Bandit & Gitleaks Secret Detection](#2-python-security-scanning-with-bandit--gitleaks-secret-detection)
3. [Multi-Ecosystem Dependency & Lockfile Auditing](#3-multi-ecosystem-dependency--lockfile-auditing)
4. [Preventing Dependency Confusion, Typosquatting & Malicious Lifecycle Scripts](#4-preventing-dependency-confusion-typosquatting--malicious-lifecycle-scripts)

---

## 1. Custom Semgrep Rules for Django, Angular & Flutter

Create `.semgrep/repo-security-rules.yaml` to enforce stack-specific invariants in local pre-commit hooks and CI:

```yaml
rules:
  - id: django-drf-direct-objects-get-in-viewset
    languages: [python]
    severity: ERROR
    message: >-
      Direct `$MODEL.objects.get(...)` inside a DRF ViewSet bypasses tenant-scoped
      `get_queryset()` and `has_object_permission()`. Use `self.get_object()` or
      `self.get_queryset().filter(...)` instead.
    patterns:
      - pattern-inside: |
          class $VIEWSET(..., viewsets.$BASE, ...):
              ...
      - pattern: $MODEL.objects.get(...)

  - id: django-drf-serializer-fields-all
    languages: [python]
    severity: ERROR
    message: >-
      Avoid `fields = "__all__"` in DRF ModelSerializer to prevent mass assignment
      and accidental secret exposure. Declare explicit field tuples.
    patterns:
      - pattern-inside: |
          class $SERIALIZER(serializers.ModelSerializer):
              ...
      - pattern: fields = "__all__"

  - id: angular-bypass-security-trust-html
    languages: [typescript]
    severity: ERROR
    message: >-
      `bypassSecurityTrustHtml` disables Angular DOM sanitization and risks XSS.
      Use standard template bindings or sanitize with DOMPurify first.
    pattern: $SANITIZER.bypassSecurityTrustHtml(...)

  - id: flutter-bad-certificate-callback-override
    languages: [dart]
    severity: ERROR
    message: >-
      Never override `badCertificateCallback` to unconditionally return `true`.
      Enforce TLS validation and certificate pinning.
    pattern: $CLIENT.badCertificateCallback = ($CERT, $HOST, $PORT) => true;
```

Run Semgrep locally or in CI:
```bash
semgrep scan --config .semgrep/repo-security-rules.yaml --error
```

---

## 2. Python Security Scanning with Bandit & Gitleaks Secret Detection

### 2.1 Bandit Configuration (`pyproject.toml`)
Configure Bandit to scan application code for medium/high severity issues while excluding test data dirs:

```toml
[tool.bandit]
exclude_dirs = ["tests", "migrations", ".venv", "node_modules"]
skips = []
```

```bash
# Run Bandit targeting medium+ severity (-ll) and medium+ confidence (-ii)
bandit -c pyproject.toml -r apps/ config/ -ll -ii
```

### 2.2 Secret Scanning with Gitleaks (`.gitleaks.toml`)
Scan both uncommitted working tree changes and full git commit history for leaked credentials:

```bash
# Scan git history and staged changes
gitleaks detect --source . --verbose --redact
gitleaks protect --staged --verbose
```

If a secret is ever committed to git:
1. **Revoke and rotate the credential immediately** in the upstream provider (removing the line in a new commit does NOT erase it from git history or GitHub cached PR refs).
2. Audit access logs for unauthorized usage during the exposure window.

---

## 3. Multi-Ecosystem Dependency & Lockfile Auditing

Run deterministic vulnerability scanners against locked dependency graphs in every CI pipeline:

| Ecosystem | Lockfile | Audit Command |Deterministic Install Command |
| :--- | :--- | :--- | :--- |
| **Python** | `uv.lock` / hashed `requirements.txt` | `uv export --format requirements-txt --no-emit-project --frozen > req.lock.txt` then `pip-audit --require-hashes --disable-pip --strict -r req.lock.txt` | `uv sync --locked` or `pip install --require-hashes -r requirements.txt` |
| **Node.js (Angular)** | `package-lock.json` | `npm audit --omit=dev --audit-level=high` | `npm ci --ignore-scripts` |
| **Dart / Flutter** | `pubspec.lock` | `flutter pub outdated` & `osv-scanner --lockfile=pubspec.lock` | `flutter pub get --enforce-lockfile` |

---

## 4. Preventing Dependency Confusion, Typosquatting & Malicious Lifecycle Scripts

### 4.1 Blocking Malicious `npm` Postinstall Scripts
Supply-chain attacks frequently execute credential-stealing payloads inside `preinstall`/`postinstall` scripts during `npm install`. Enforce `ignore-scripts=true` in `.npmrc` and explicitly run only trusted build steps:

```ini
# .npmrc
ignore-scripts=true
save-exact=true
audit=true
```

### 4.2 Preventing Python Dependency Confusion
```bash
# ❌ VULNERABLE: Checks public PyPI AND internal index, installing whichever has a higher version number
pip install --extra-index-url https://pypi.internal.example.com/simple/ my-internal-pkg

# ✅ SECURE: Point exclusively to your internal proxy/mirror that namespaces internal packages
pip install --index-url https://pypi.internal.example.com/simple/ --require-hashes -r requirements.txt
```

### 4.3 Auditing Lockfile Integrity in Pull Requests
When reviewing PRs that modify `package-lock.json`, `requirements.txt`, or `pubspec.lock`:
- Reject any package pointing to an unverified `http://` tarball, arbitrary third-party Git repository without a pinned 40-char commit SHA, or unexpected registry hostname.
- Verify that every new direct dependency is actively maintained, matches the official repository URL, and does not duplicate capabilities already available in the standard library.
