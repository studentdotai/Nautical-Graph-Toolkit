# NOTICE: devsecops-and-code-auditing

This skill is Agent-Skills-VN work. Since 2026-11-28 two reference files contain sections adapted from third-party sources; each adapted section carries a header comment naming its source.

## Sentry (Apache-2.0)

- **Source**: [getsentry/skills](https://github.com/getsentry/skills): `skills/gha-security-review/references/ai-prompt-injection-via-ci.md` and `skills/security-review/infrastructure/docker.md`. Local copy dated 2026-11-02.
- **Copyright**: Copyright 2025 Functional Software, Inc. dba Sentry.
- **Licence**: Apache License 2.0; full text in [LICENSE](LICENSE).
- **Used in**:
  - `references/github-actions-cicd-hardening.md`, section 6 (AI coding agents in CI).
  - `references/supply-chain-provenance-and-containers.md`, sections 5 and 6 (Dockerfile and runtime hardening).
- **Changes made**:
  1. Pinned every example action to a commit SHA, in line with this skill's rules (the original used `@v4`/`@v1` tags).
  2. Removed the attacker payload examples (poisoned instruction files and an exfiltrating `Makefile`); kept the description of the vector.
  3. Generalised action-specific input names, and added the rule that the workflow must stay safe even if the agent follows injected text.
  4. Rewrote the Docker material for Python images (digest-pinned `python:*-slim`, `RUN --mount=type=secret`, numeric non-root user), merged it into tables, and added loopback-only port publishing.

## addyosmani agent-skills (MIT)

- **Source**: `agent-skills-addyosmani`, `skills/security-and-hardening/references/hardening-patterns.md` ("Dependency Audit Triage") and `skills/security-and-hardening/SKILL.md` ("Dependencies and supply chain"). Local copy dated 2026-11-02.
- **Used in**: `references/supply-chain-provenance-and-containers.md`, section 2 (triage tree and no-forced-fix rule), condensed.

```text
MIT License

Copyright (c) 2025 Addy Osmani

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```

## Original work

All other content, including sections 1, 3, 4 and 7 of `references/supply-chain-provenance-and-containers.md`, is Agent-Skills-VN's own work. Trail of Bits `supply-chain-risk-auditor` (CC BY-SA 4.0) was used only as a review checklist; no text was copied.
