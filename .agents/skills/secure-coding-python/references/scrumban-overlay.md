# Scrumban Stack Overlay: Generic Python & CLI Services (`secure-coding-python`)

> Modular overlay consumed by `agile-scrum-kanban` workflows (`product-discovery-and-prd`, `scrum-sprint-lifecycle`, `kanban-and-scrumban-flow`) and fresh auditors for framework-neutral Python libraries, data pipelines, and CLI tools.

## 1. PRD & Story Touchpoint Questions

- What public Python APIs, CLI subcommands/flags, exit codes, or file/JSON schemas are added or changed?
- Which untrusted inputs (files, archives, URLs, environment variables, subprocess arguments) cross trust boundaries?
- What runtime/OS compatibility guarantees apply (Python version floor, Windows + POSIX path handling, offline execution)?
- What resource ceilings (memory, timeouts, file/archive size limits) prevent runaway execution?

## 2. DoR / DoD & Fresh-Auditor Checklist

- [ ] **Safe Execution & Parsing**: Zero `shell=True` with untrusted interpolation; explicit `timeout=` on subprocess calls; no unsafe `pickle`/`yaml.load` on untrusted data; safe XML (`defusedxml`) and archive extraction (`filter="data"`, size/member caps).
- [ ] **Path & Cross-Platform Safety**: Uses `pathlib.Path`, validates user-influenced paths with `resolve()` + `is_relative_to()`, and avoids POSIX-only primitives (`fcntl`, hardcoded `/` assumptions) when Windows compatibility is required.
- [ ] **Fail-Closed Secrets & Errors**: Missing secrets or invalid configs fail closed with clear messages; no secrets logged; no bare `except:` swallowing failures.
- [ ] **Automated Regression Tests**: Unit tests cover Q1 happy path, Q2 boundary/malformed inputs, Q3 security/path-traversal negatives, and Q4 resource/failure handling.

## 3. Default Verification Commands

| Check | Default Command |
| :--- | :--- |
| **Lint & Format** | `ruff check . && ruff format --check .` |
| **Static Types** | `mypy .` (or `pyright`) |
| **Tests** | `pytest -q` |

## 4. Card Template Hints (`scrumban-docs/specs/templates/`)

- In `design.md`, document exact CLI arguments, exit codes, and JSON/file schemas before implementing.
- In `proposal.md`, add `security` to `surfaces` whenever parsing external files, spawning subprocesses, or handling network/credentials.
