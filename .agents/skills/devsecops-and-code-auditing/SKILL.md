---
name: devsecops-and-code-auditing
description: >-
  Performs differential PR security reviews, source-to-sink taint analysis, SAST and secret
  scanning (Semgrep, Bandit, Gitleaks), dependency CVE audits and GitHub Actions hardening.
  Use when reviewing a diff for security regressions, writing Semgrep rules, auditing
  lockfiles or securing CI workflows. Do not use for STRIDE architecture modeling (use
  security-threat-modeling) or code hardening (use web-appsec-django-angular,
  mobile-security-flutter or secure-coding-python).
---

# DevSecOps, Differential Code Auditing & CI/CD Hardening (`devsecops-and-code-auditing`)

> [!IMPORTANT]
> **Critical Security Rules:**
> 1. **Audit Both Added AND Removed Lines in Diffs**: A deleted `@permission_classes`, removed `.filter(tenant_id=...)`, or relaxed `if` guard in a `git diff` is often a higher-severity regression than newly added code.
> 2. **Verify Reachability & Eliminate False Positives**: Never report raw SAST/grep output uncritically. Trace every finding from an untrusted **Source** (HTTP param, webhook body, deep link) through sanitizers/validators to a dangerous **Sink** (SQL, DOM, shell, filesystem, outbound HTTP) before raising an alert.
> 3. **Never Interpolate Untrusted GitHub Event Context in `run:` Blocks**: Expressions like `${{ github.event.pull_request.title }}`, `${{ github.head_ref }}`, or `${{ github.event.comment.body }}` inside a `run:` shell script enable arbitrary command execution. Always pass them via `env:` variables.
> 4. **Pin Third-Party CI Actions to Full 40-Character Commit SHAs**: Mutable tags (`@v4`, `@main`) can be hijacked upstream. Pin every external action (`uses: owner/repo@<40-char-sha> # vX.Y.Z`) and enforce `permissions: contents: read` at the workflow root.

## When to Use & Scope Boundaries

| Scenario | Use This Skill? | Defer To |
| :--- | :--- | :--- |
| Performing a differential security review of a Pull Request or `git diff` | **Yes** | — |
| Running or authoring custom rules for `semgrep`, `bandit`, or `gitleaks` | **Yes** | — |
| Auditing supply-chain dependencies (`pip-audit`, `npm audit`, `flutter pub outdated`) & lockfiles | **Yes** | — |
| Hardening `.github/workflows/*.yml` (SHA pinning, OIDC, `pull_request_target`, `permissions`) | **Yes** | — |
| Designing system-wide trust boundaries and `SECURITY_MODEL.md` | No | `security-threat-modeling` |
| Implementing Django/DRF or Angular security controls from scratch | No | `web-appsec-django-angular` |
| Fixing framework-neutral Python (parsers, archives, deserialization, subprocess, secrets) | No | `secure-coding-python` |
| Implementing Flutter secure storage, biometrics, or TLS pinning | No | `mobile-security-flutter` |

---

## Core Workflow

### Phase 1: Trail-of-Bits Differential PR Security Review
1. **Triage the Diff & Blast Radius**:
   - Inspect changed files (`git diff --stat <base>...HEAD`) and classify touched modules by risk tier:
     - **P0 Critical Blast Radius**: Authentication, permissions, tenant isolation, cryptography, payment/ledger mutations, webhooks, file uploads, `.github/workflows/`, and dependency lockfiles.
     - **P1 High Blast Radius**: DRF ViewSets/serializers, Celery tasks, Angular HTTP interceptors/DOM bindings, Flutter deep links and secure storage.
2. **Hunt for Removed Security Controls (Regression Check)**:
   - Scan removed lines (`^-` in `git diff`) for stripped decorators, weakened QuerySet filters, or broadened serializer fields:
   ```bash
   git diff origin/main...HEAD | rg "^-.*(permission_classes|IsAuthenticated|login_required|csrf|tenant|select_for_update|read_only_fields|sanitize|compare_digest)"
   ```
3. **Trace Source-to-Sink Taint Paths**:
   - For every newly introduced or modified input parameter, trace its data flow (`Source -> Propagation -> Missing Guard -> Sink`) and verify that parameterization, tenant scoping, or context-aware encoding occurs along every branch.
4. **Filter Out Unexploitable Noise**:
   - Discard findings in test fixtures (unless leaking real production credentials), dead code paths, or paths guarded by strict upstream type/allowlist validation.

### Phase 2: SAST & Secret Scanning (`semgrep`, `bandit`, `gitleaks`)
1. **Run Targeted Static Analysis & Secret Scanners**:

| Tool | Target Stack | Recommended Command | Primary Detection Focus |
| :--- | :--- | :--- | :--- |
| **Gitleaks** | Full git history & working tree | `gitleaks detect --source . --verbose --redact` | Leaked API keys, private keys, JWTs, webhook secrets |
| **Bandit** | Python / Django / Celery | `bandit -r apps/ config/ -ll -ii` | `subprocess`, `pickle`, `yaml.load`, `mark_safe`, `raw()`, weak crypto |
| **Semgrep** | Python, TypeScript, Dart, YAML | `semgrep scan --config .semgrep/ --error` | Repo-specific BOLA/IDOR, missing `select_for_update`, DOM XSS, CI flaws |

2. **Write Custom Repo-Specific Semgrep Rules**:
   - Codify architectural invariants (e.g., banning `Model.objects.get(...)` inside DRF `ViewSet` methods, banning `fields = "__all__"`, or banning `bypassSecurityTrustHtml` in Angular components) into `.semgrep/repo-security-rules.yaml` so regressions are blocked automatically in CI:
   ```yaml
   rules:
     - id: drf-no-direct-objects-get-in-viewset
       languages: [python]
       severity: ERROR
       message: "Use self.get_object() or self.get_queryset() to enforce tenant isolation."
       patterns:
         - pattern-inside: |
             class $VIEWSET(..., viewsets.$BASE, ...):
                 ...
         - pattern: $MODEL.objects.get(...)
   ```

### Phase 3: Multi-Ecosystem Supply-Chain & Lockfile Auditing
1. **Audit Dependencies Across Python, Node, and Flutter**:

| Ecosystem | Lockfile | Vulnerability Audit Command | Deterministic CI Install Command |
| :--- | :--- | :--- | :--- |
| **Python (`uv`)** | `uv.lock` | `uv export --format requirements-txt --no-emit-project --frozen > req.lock.txt` then `pip-audit --require-hashes --disable-pip --strict -r req.lock.txt` | `uv sync --locked` |
| **Python (pip)** | `requirements.txt` (hashed) | `pip-audit --require-hashes --disable-pip --strict -r requirements.txt` | `pip install --require-hashes -r requirements.txt` |
| **Node.js (Angular)** | `package-lock.json` | `npm audit --omit=dev --audit-level=high` | `npm ci --ignore-scripts` |
| **Dart / Flutter** | `pubspec.lock` | `flutter pub outdated` & `osv-scanner --lockfile=pubspec.lock` | `flutter pub get --enforce-lockfile` |

2. **Verify Package Authenticity (Anti-Typosquatting / Dependency Confusion)**:
   - Before adding any new package, verify exact package spelling, maintainer reputation, download velocity, and private registry namespace scoping (`--index-url` instead of `--extra-index-url` in pip).
3. **Triage, SBOMs, Provenance & Containers**: Triage advisories by reachability, generate an SBOM (`uv export --format cyclonedx1.5`, `syft`), attach build provenance, and harden Dockerfiles and container runtime settings using [supply-chain-provenance-and-containers.md](references/supply-chain-provenance-and-containers.md).

### Phase 4: GitHub Actions & CI/CD Pipeline Hardening
1. **Audit Every `.github/workflows/*.yml` File**:
   - Set top-level `permissions: contents: read` (or `permissions: {}`) and grant write scopes only at the specific job level.
   - Pin all third-party `uses:` actions to a full 40-char commit SHA with a version comment:
   ```yaml
   permissions:
     contents: read

   jobs:
     security-gate:
       runs-on: ubuntu-latest
       steps:
         - uses: actions/checkout@11bd71901bbe5b1630ceea73d27597364c9af683 # v4.2.2
           with:
             persist-credentials: false
         - name: Safe PR Metadata Check
           env:
             PR_TITLE: ${{ github.event.pull_request.title }}
           run: |
             printf 'Auditing PR: %s\n' "$PR_TITLE"
   ```
   - Audit `pull_request_target` workflows: **never** checkout and execute untrusted PR head code (`ref: ${{ github.event.pull_request.head.sha }}`) when secrets or write permissions are present.
   - Replace long-lived cloud credentials (`AWS_SECRET_ACCESS_KEY`, `GCP_SA_KEY`) with short-lived **OIDC workload identity federation** (`id-token: write`).
   - Audit workflows that run AI coding agents on PR content: no secrets or write tokens where fork files are read, a read-only tool allowlist, and CODEOWNERS on `CLAUDE.md`/`AGENTS.md`/`.cursorrules` (see section 6 of the GitHub Actions reference).

---

## Reference Library (Progressive Disclosure)

| Resource | Path | Read When... |
| :--- | :--- | :--- |
| **Differential PR Security Review Guide** | [references/differential-pr-security-review.md](references/differential-pr-security-review.md) | Reviewing a `git diff` or Pull Request for regressions, tracing source-to-sink taint paths, calculating blast radius, or formatting an audit report. |
| **SAST, Semgrep, Bandit & Supply-Chain Audit** | [references/sast-semgrep-bandit-supply-chain.md](references/sast-semgrep-bandit-supply-chain.md) | Running or authoring custom `semgrep`/`bandit`/`gitleaks` rules, or auditing Python, Angular (`npm`), and Flutter (`pub`) dependencies and lockfiles. |
| **GitHub Actions & CI/CD Hardening** | [references/github-actions-cicd-hardening.md](references/github-actions-cicd-hardening.md) | Auditing or writing `.github/workflows/*.yml` files, fixing script injection, pinning action SHAs, configuring OIDC cloud deployments, or securing AI coding agents that run in CI. |
| **Supply Chain, Provenance & Containers** | [references/supply-chain-provenance-and-containers.md](references/supply-chain-provenance-and-containers.md) | Auditing `uv.lock`, triaging advisories, reviewing new dependencies, generating SBOMs or build provenance, or hardening Dockerfiles, Compose files and image scanning. |

---

## Common Gotchas & Anti-Patterns

1. **Using `pip --extra-index-url` for Private Packages**: `pip` checks both PyPI and the extra index and installs whichever has the higher version number, enabling **Dependency Confusion** attacks. Use `--index-url` pointing to an internal artifact proxy or scope packages explicitly.
2. **`pull_request_target` + Untrusted Checkout**: Triggering a workflow on `pull_request_target` and running `actions/checkout` with `ref: ${{ github.event.pull_request.head.sha }}` followed by `npm test` or `pytest` executes attacker fork code with full access to repository secrets and `GITHUB_TOKEN`.
3. **Suppressing SAST Warnings Without Justification**: Adding `# nosec`, `// eslint-disable`, or `# nosemgrep` without an inline explanation and compensating control hides real vulnerabilities during future audits.
4. **Ignoring Transitive Lockfile Diffs in PRs**: Approving a 5,000-line `package-lock.json` or `pubspec.lock` update without checking for newly introduced postinstall scripts, unexpected registry URLs, or downgraded integrity hashes.
5. **Reporting Unreachable Theoretical SAST Hits**: Flagging a regex or helper function that only receives compile-time constants erodes developer trust. Always prove an attacker-controlled path from entry point to sink.

---

## Verification & Completion Checklist

- [ ] `git diff` has been inspected for both newly introduced vulnerabilities and removed security controls (auth decorators, tenant filters, rate limits, CSRF checks).
- [ ] Every reported finding includes file path, line numbers, root cause, concrete exploit scenario (source -> sink trace), severity rating, and copy-ready remediation diff.
- [ ] `gitleaks`, `bandit`/`semgrep`, and dependency auditors (`pip-audit`, `npm audit`, `flutter pub outdated`) complete with zero unmitigated High/Critical findings.
- [ ] All `.github/workflows/*.yml` files declare minimal `permissions:`, pin third-party actions to 40-char commit SHAs, and pass untrusted `${{ github.* }}` values exclusively through `env:`.
