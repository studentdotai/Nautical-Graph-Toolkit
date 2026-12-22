# Project Architectural & Operational Memory (`MEMORY.md`)

> Canonical source of truth indexed by **MemSearch** alongside `/dev/rules/` and `/scrumban-docs/specs/`. Edit this file directly to record durable architectural invariants, verified debugging runbooks, and cross-cutting decisions.

## 1. Architecture & Stack Invariants
- **Last Initialized**: 2026-12-17
- **Project**: Nautical Graph Toolkit (v0.1.0) — A comprehensive maritime analysis toolkit for converting NOAA S-57 Electronic Navigational Charts (ENC) into analysis-ready geospatial formats, generating intelligent maritime routing networks, and performing advanced vessel route optimization. Convert ENC data • Build maritime routing networks • Optimize vessel passages
- **Runtime & Stack**: Python 3.10+
- **Critical Pinned Dependencies**: annotated-types==0.7.0, anyio==4.12.0, argon2-cffi==25.1.0, argon2-cffi-bindings==25.1.0, arrow==1.4.0, asttokens==3.0.0
- **Knowledge & Spec Locations**:
  - Deep Architecture & Stack Reference: `/dev/rules/CLAUDE.md`
  - Agent Operational & Karpathy Rules: `/dev/rules/AGENTS.md`
  - AST Structural Map: `/.memsearch/memory/REPO_MAP.md`
  - Living Capability Specs & Lessons Learned: `/scrumban-docs/specs/capabilities/`

## 2. Verified Debugging & Build Runbooks
- **Unit Test Command**: `pytest`
- **Integration Test Command**: `pytest -m integration -p no:randomly tests/core_integ`
- **Linter Command**: `ruff check`
