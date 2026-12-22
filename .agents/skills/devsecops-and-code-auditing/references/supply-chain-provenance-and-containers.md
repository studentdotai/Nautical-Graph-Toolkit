<!-- Added by Agent-Skills-VN, 2026-11-28. Section 2's triage tree adapts addyosmani agent-skills `security-and-hardening` "Dependency Audit Triage" (MIT, Copyright (c) 2025 Addy Osmani). Sections 5 and 6 adapt Sentry security-review `infrastructure/docker.md` (Apache-2.0, Copyright 2025 Functional Software, Inc. dba Sentry). See ../NOTICE.md. Sections 1, 3, 4 and 7 are Agent-Skills-VN's own work. -->

# Supply Chain, Provenance & Container Hardening

## Table of Contents

1. [Python with `uv`: Locked Installs and Audits](#1-python-with-uv-locked-installs-and-audits)
2. [Triage: What to Fix First](#2-triage-what-to-fix-first)
3. [New-Dependency Review (What Audits Miss)](#3-new-dependency-review-what-audits-miss)
4. [SBOMs, Provenance and Signing](#4-sboms-provenance-and-signing)
5. [Dockerfile Hardening](#5-dockerfile-hardening)
6. [Container Runtime Hardening](#6-container-runtime-hardening)
7. [Image and Dockerfile Scanning in CI](#7-image-and-dockerfile-scanning-in-ci)

---

## 1. Python with `uv`: Locked Installs and Audits

Commands checked against uv 0.9 and the current pip-audit documentation.

```bash
# CI install: fail if uv.lock is out of date with pyproject.toml
uv sync --locked

# Audit exactly what the lockfile pins, including hashes, without letting pip resolve anything
uv export --format requirements-txt --no-emit-project --frozen > requirements.lock.txt
pip-audit --require-hashes --disable-pip --strict -r requirements.lock.txt
```

- `--locked` fails when the lockfile would change; `--frozen` uses the lockfile without checking it. Use `--locked` in CI so drift is caught.
- `pip-audit --require-hashes --disable-pip` audits the pinned, hashed set as-is. Without it, pip-audit resolves dependencies itself and may audit something different from what you ship.
- Add `--no-dev` to the export to audit only runtime dependencies, but keep a separate full audit: build and test tools run in CI with access to secrets.
- To reduce exposure to freshly published malicious releases, uv supports `exclude-newer` (in `[tool.uv]`) to ignore releases newer than a chosen date while resolving.
- Private packages: configure a single index that proxies PyPI, or pin each private package to its index (`[tool.uv.sources]` with an explicit index). Never rely on an "extra" index that is checked alongside PyPI.

---

## 2. Triage: What to Fix First

An audit reports known advisories. It does not prove the vulnerable code runs, and it does not prove a package is trustworthy.

```text
Advisory reported
├── Critical / High
│   ├── Reachable in runtime, build, test or deploy paths? ─ yes → fix now (upgrade, patch or replace)
│   │                                                        └ no (confirmed unused) → fix soon, not a blocker
│   └── No fix available → workaround, replace the dependency, or ignore with a reason and review date
├── Moderate → reachable in production: next release; dev-only: backlog
└── Low → regular dependency updates
```

- Never apply forced fixes automatically (`npm audit fix --force`, bulk `--fix`). They can cross declared version ranges. Upgrade one package at a time, read the changelog, run the tests.
- Every ignored advisory (`pip-audit --ignore-vuln ID`) needs a comment with the reason and a review date.

---

## 3. New-Dependency Review (What Audits Miss)

Before adding a package, or approving a lockfile diff that adds one, check:

- [ ] **Name**: exact spelling against the official project page (typosquats such as `reqeusts`).
- [ ] **Maintenance**: recent releases, open issues answered, not archived.
- [ ] **Ownership**: maintainers did not recently change; a single new publisher on a popular package is a warning sign.
- [ ] **Release age**: very new versions of established packages are the usual window for compromised releases.
- [ ] **Install-time code**: `setup.py` with network calls, npm `preinstall`/`postinstall` scripts, build backends fetching URLs.
- [ ] **Transitive impact**: how many new packages the lockfile diff pulls in, and from which indexes.
- [ ] **Provenance**: whether the release has a provenance attestation (section 4) or registry signature (`npm audit signatures`). Absence is a reason to look closer, not proof of compromise.

---

## 4. SBOMs, Provenance and Signing

**SBOM** (what is inside the artifact):

```bash
uv export --format cyclonedx1.5 --frozen > sbom.cdx.json      # from uv.lock
syft dir:. -o cyclonedx-json > sbom.cdx.json                   # any project directory
syft <image>@sha256:<digest> -o cyclonedx-json > image.cdx.json  # a built container image
```

Publish the SBOM with each release, and re-scan old SBOMs when new advisories appear (`grype sbom:sbom.cdx.json`).

**Provenance** (where and how it was built):

- GitHub: generate build provenance with `actions/attest-build-provenance` (needs `id-token: write` and `attestations: write` on that job only). Consumers verify with `gh attestation verify <file> --repo <owner>/<repo>`.
- PyPI: publish with Trusted Publishing (OIDC, no API token in secrets) via `pypa/gh-action-pypi-publish`. Recent releases of that action also upload PEP 740 attestations; check its README for the version you pin.
- Containers: sign images and attach attestations with Sigstore `cosign`, and verify signatures at deploy time.

SLSA levels give a shared vocabulary for these guarantees: a scripted build with provenance, then a hosted, tamper-resistant build platform. Aim for provenance from a hosted CI runner, not from developer laptops.

---

## 5. Dockerfile Hardening

```dockerfile
# Pin the base image by digest (find it with: docker buildx imagetools inspect python:3.12-slim)
FROM python:3.12-slim@sha256:<digest> AS build
WORKDIR /build
# requirements.lock.txt is exported with: uv export --format requirements-txt --no-emit-project --frozen
COPY requirements.lock.txt .
RUN --mount=type=secret,id=pip_index_token \
    PIP_INDEX_URL="https://__token__:$(cat /run/secrets/pip_index_token)@pypi.internal/simple" \
    pip install --no-cache-dir --require-hashes -r requirements.lock.txt --target /deps

FROM python:3.12-slim@sha256:<digest>
RUN useradd --system --uid 10001 --no-create-home app
WORKDIR /app
COPY --from=build /deps /app/deps
COPY --chown=10001:10001 src/ /app/src/
ENV PYTHONPATH=/app/deps:/app/src \
    PYTHONDONTWRITEBYTECODE=1
USER 10001
# the package lives at src/app/
ENTRYPOINT ["python", "-m", "app"]
```
```

| Rule | Why |
|---|---|
| Pin base images by digest, not `latest` or a moving tag | A tag can point to a different image tomorrow |
| Run as a non-root numeric `USER` | Limits damage from a container escape or app compromise |
| Pass build secrets with `RUN --mount=type=secret` | `ARG` and `ENV` values stay readable in image history |
| Never `COPY` `.env`, keys or credentials; maintain `.dockerignore` (`.env*`, `*.pem`, `*.key`, `.git/`) | A broad `COPY . .` copies them into a layer |
| Multi-stage builds; no compilers, package managers or shells in the final stage when avoidable (slim or distroless) | Fewer tools for an attacker, fewer CVEs |
| `COPY`, not `ADD`, for local files; never `ADD <url>` | `ADD` fetches URLs and auto-extracts archives |
| `apt-get install --no-install-recommends` and remove `/var/lib/apt/lists/*` | Smaller image, smaller attack surface |
| `EXPOSE` only the ports the app serves | Documents and limits the intended surface |

---

## 6. Container Runtime Hardening

```yaml
# docker-compose.yml
services:
  app:                                # reachable from the host, talks to the backend
    image: registry.example.com/app@sha256:<digest>
    user: "10001:10001"
    read_only: true
    tmpfs: [/tmp]
    cap_drop: [ALL]
    security_opt: ["no-new-privileges:true"]
    pids_limit: 200
    mem_limit: 2g
    cpus: 2
    ports: ["127.0.0.1:8080:8080"]   # loopback unless the service must be public
    networks: [frontend, backend]
  vector-db:                          # backend only: no published ports, no internet
    image: registry.example.com/vector-db@sha256:<digest>
    networks: [backend]
networks:
  frontend: {}                        # normal bridge: needed for the published port to work
  backend:
    internal: true                    # no gateway: neither internet nor host can reach it
```

A port published by a service attached only to an `internal: true` network is not reachable, because internal networks have no route to the host. Put the service you publish on a normal network as well, and keep databases and model servers on the internal network only.

```

Flag these at review:

- `--privileged`, `--cap-add=ALL` or `SYS_ADMIN`, `--network=host`, `--pid=host`.
- Mounting `/var/run/docker.sock` (equivalent to root on the host), `/`, `/etc` or home directories.
- Ports published without a host IP (`"8080:8080"` listens on all interfaces). Unauthenticated services such as Ollama and Milvus are the common case.
- Secrets in `environment:`; use Compose/Kubernetes secrets mounted as files.
- No memory, CPU or PID limits on services that process untrusted input.

---

## 7. Image and Dockerfile Scanning in CI

```bash
hadolint Dockerfile                                                     # Dockerfile lint (root user, latest tags, ADD, apt hygiene)
trivy image --severity HIGH,CRITICAL --exit-code 1 <image>@sha256:<digest>   # OS and language CVEs in the image
trivy fs --scanners vuln,secret,misconfig .                             # repo: lockfiles, secrets, IaC misconfig
grype <image>@sha256:<digest>                                           # second CVE opinion
```

- Scan the exact digest you deploy, not a tag.
- Fail the build on High/Critical findings with a fix available; track the rest with review dates (section 2).
- Pin scanner versions (and their GitHub Actions) like any other dependency: scanners run with access to your CI secrets.
