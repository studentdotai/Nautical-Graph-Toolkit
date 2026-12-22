# Agent Memory Architecture Decision Matrix & Hybrid Patterns

## Table of Contents
1. [Head-to-Head Comparison: MemSearch vs. Honcho](#1-head-to-head-comparison-memsearch-vs-honcho)
2. [Diagnostic Decision Matrix by Agent Harness & Constraints](#2-diagnostic-decision-matrix-by-agent-harness--constraints)
3. [MemSearch Backend & Embedding Sizing Matrix](#3-memsearch-backend--embedding-sizing-matrix)
4. [Dual-Layer Hybrid Memory Architecture (MemSearch + Honcho)](#4-dual-layer-hybrid-memory-architecture-memsearch--honcho)
5. [Operational Maintenance, Compaction & Migration Runbook](#5-operational-maintenance-compaction--migration-runbook)

---

## 1. Head-to-Head Comparison: MemSearch vs. Honcho

| Dimension | **MemSearch (Zilliz)** | **Honcho (Plastic Labs)** |
| :--- | :--- | :--- |
| **Primary Harness Target** | **Coding & Engineering Agents** (Claude Code, Google Antigravity, OpenAI Codex, Cursor, OpenCode) | **Conversational Assistant & Companion Harnesses** (Personal assistants, tutors, executive copilots) |
| **Cognitive Paradigm** | **Episodic & Technical Artifact RAG**: Exact code identifiers, ADRs, stack traces, diffs, session logs | **Theory of Mind (ToM) & User Modeling**: Evolving user beliefs, skill level, tone preferences, goals |
| **Canonical Source of Truth** | **Plain Markdown Files (`.md`)**: Git-tracked, human-editable, zero vendor lock-in | **PostgreSQL (`pgvector`) Graph**: Structured `Workspaces`, `Peers`, `Sessions`, `Conclusions` |
| **Retrieval Engine** | **Hybrid Dense + BM25 Sparse + RRF ($k=60$)** with optional cross-encoder reranking | **Cached Context Snapshots (`session.context`)** + **Dialectic LLM Synthesis (`peer.chat`)** |
| **Context Window Protection** | **3-Layer Progressive Disclosure** (`L1 Search` $\rightarrow$ `L2 Expand` $\rightarrow$ `L3 Transcript`) in forked subagent | **Token-Budgeted Representations & Peer Cards** injected into system prompt |
| **Contradiction Handling** | Manual edits to `MEMORY.md` or periodic `memsearch compact` | **Automated Deriver + Background Dreams** flag `contradiction` nodes and reconcile state |
| **Minimum Infrastructure** | **Zero-Daemon (`Milvus Lite`)**: Embedded `.db` file + CPU ONNX (`~558 MB`) | **Managed Cloud (`api.honcho.dev`)** or 5-container Docker Compose stack |
| **Air-Gapped / Offline Support** | **100% Offline Capable** (Milvus Lite + ONNX CPU or local Ollama `embeddinggemma-2:740m-q8_0`) | Requires local Docker stack connected to an LLM endpoint for the Deriver worker |
| **Hot-Path Read Latency** | **< 10 ms** (local Milvus Lite / Server hybrid search) | **< 50 ms** (`session.context()`) / **2–4 s** (`peer.chat()` dialectic reasoning) |

---

## 2. Diagnostic Decision Matrix by Agent Harness & Constraints

Use this table to route a user's requirements to the exact memory stack:

| User Scenario / Harness Type | Recommended Primary Stack | Storage Backend | Embedding / Reasoning Engine | Why This Wins |
| :--- | :--- | :--- | :--- | :--- |
| **Single-dev coding agent** (Claude Code / Antigravity) on macOS, Linux, or WSL2 without GPU | **MemSearch** | **Milvus Lite** (`~/.memsearch/milvus.db`) | **ONNX CPU** (`gpahal/bge-m3-onnx-int8`) | Zero Docker containers, zero API keys, git-friendly Markdown source of truth, exact symbol BM25 + semantic search. |
| **Single-dev coding workstation with local GPU / Apple Silicon** | **MemSearch** | **Milvus Lite** (or local Milvus Server) | **Ollama** (`embeddinggemma-2:740m-q8_0`) | Leverages local VRAM/Metal for higher semantic fidelity (`q8_0` 740M Gemma-2) with zero cloud API cost. |
| **Multi-agent coding harness, native Windows (non-WSL), or shared team repo** | **MemSearch** | **Milvus Server** (`http://localhost:19530` Docker) or **Zilliz Cloud** | **Ollama** (`embeddinggemma-2:740m-q8_0`) or **ONNX** / Cloud API | Avoids single-file lock contention across parallel subagents and works natively on Windows via TCP port `19530`. |
| **Personal assistant, tutor, or companion bot** (fast cloud setup) | **Honcho** | **Honcho Cloud** (`https://api.honcho.dev`) | Managed Deriver + Dreams | Builds an evolving Theory of Mind of the user without running Postgres, Redis, or worker containers. |
| **Privacy-strict / self-hosted conversational assistant harness** | **Honcho** | **Self-Hosted Docker** (`pgvector` + `redis` + `api` + `deriver`) | Self-hosted or private LLM API key | Keeps all user representations, peer cards, and conclusion graphs inside private infrastructure. |
| **Full-featured Personal Developer Copilot** (both repo coding + long-term personal assistant) | **Dual-Layer Hybrid** (`MemSearch` + `Honcho`) | `Milvus Lite/Server` + `Honcho Cloud/Docker` | `Ollama` (`embeddinggemma-2:740m-q8_0`) + Honcho Deriver | Separates **who the user is** (Honcho ToM) from **what the codebase did** (MemSearch Markdown/BM25). |

---

## 3. MemSearch Backend & Embedding Sizing Matrix

### Choosing Between Milvus Lite and Milvus Server
1. **Use Milvus Lite (`~/.memsearch/milvus.db`) when**:
   - Total indexed chunks $< 100,000$ (roughly 1,000–5,000 Markdown files).
   - Only one process writes to the index at a time (`memsearch watch` or single agent session).
   - Running on Linux, macOS, or Windows WSL2.
2. **Upgrade to Milvus Server (`http://localhost:19530`) or Zilliz Cloud when**:
   - Parallel subagents or multiple IDE windows concurrently index and query the same vector store.
   - Running natively on Windows PowerShell/CMD outside WSL2.
   - Sharing a centralized architectural memory index across a team or CI/CD pipeline.

### Choosing Between ONNX CPU and Ollama (`embeddinggemma-2:740m-q8_0`)
1. **Use ONNX (`provider = "onnx"`) when**:
   - You want a self-contained Python tool (`uv tool install "memsearch[onnx]"`) with zero external services.
   - Running on CPU-only laptops or CI runners.
2. **Use Ollama (`provider = "ollama"`, `model = "embeddinggemma-2:740m-q8_0"`) when**:
   - Ollama is already running locally (`http://localhost:11434`) on a GPU or Apple Silicon Mac.
   - You want higher-precision `q8_0` quantized embeddings from the `740M` parameter Gemma-2 embedding architecture.

---

## 4. Dual-Layer Hybrid Memory Architecture (Loosely Coupled & Offline-First with Spec-Driven Scrumban)

When combining **MemSearch** and **Honcho** alongside a **Spec-Driven Scrumban** workflow (`agile-scrum-kanban`), **do not tightly couple the two memory systems on the coding hot path**. Enforce strict loose coupling and full offline autonomy:

1. **Plane 1: Spec-Driven + MemSearch (100% Self-Contained Local / Offline Memory)**:
   - Coding and auditing agents inside `1. Development Loop` operate 100% locally off **MemSearch** (`MEMORY.md`, `.memsearch/PROJECT.md`, `.memsearch/USER.md`, `.memsearch/memory/REPO_MAP.md`, `.memsearch/memory/YYYY-MM-DD.md`) and the living specification ledger (`scrumban-docs/specs/capabilities/<domain>/spec.md` + `learn/*.md`).
   - Keep MemSearch's `.memsearch/PROJECT.md` and `.memsearch/USER.md` maintenance enabled so offline or air-gapped coding sessions have complete project and developer-profile context with zero dependency on external services.
   - Exclude `scrumban-docs/specs/changes/**` (unmerged in-flight sandboxes) and `scrumban-docs/specs/archive/**` (superseded historical deltas) in `.memsearch.toml` so `memsearch search` returns only verified production truth from `scrumban-docs/specs/capabilities/**`.
2. **Plane 2: Scrumban + Honcho (Out-of-Band Strategic, Backlog & Theory-of-Mind Layer)**:
   - Honcho is **never** called inside inner coding/testing loops.
   - Instead, Honcho ingests distilled Scrumban backlog, progress, and human review signals strictly out-of-band via **(1) Lifecycle / Git Hooks** (`Stop` or `post-archive`), **(2) Scheduled Cron Jobs**, or **(3) Explicit User Requests** (`"Sync backlog to Honcho"`).
   - If the workstation is offline when a hook or cron fires, the sync script (`sync_scrumban_honcho.py`) fails open (`exit 0`) and records its watermark in `.memsearch/.honcho-sync-state.json`, catching up automatically on the next online trigger.

```text
┌────────────────────────────────────────────────────────────────────────────────────┐
│                    LOOSELY COUPLED DUAL-MEMORY ORCHESTRATION                       │
├─────────────────────────────────────────┬──────────────────────────────────────────┤
│ PLANE 1: MEMSEARCH (Always-On Local)    │ PLANE 2: HONCHO (Hooks / Cron / Request) │
│ • MEMORY.md, PROJECT.md & USER.md       │ • Peer Cards & Evolving Representations  │
│ • REPO_MAP.md & daily session logs      │ • PO backlog priority shifts & JTBD      │
│ • scrumban-docs/specs/capabilities/<cap>/spec.md │ • Human Reviewer 🔴 Rework triggers      │
│ • scrumban-docs/specs/capabilities/<cap>/learn/  │ • Archived story outcomes & Cycle Time   │
│ • Queried in <10ms during coding (L1/L2)│ • Fed out-of-band via Hooks/Cron/Manual  │
└─────────────────────────────────────────┴──────────────────────────────────────────┘
```

### Exact Extraction Contract: What Honcho Is Fed from `changes/` and `archive/`

Never dump raw OpenAPI schemas, SQL DDL, or 50-line Gherkin scenarios into Honcho. When a **Hook**, **Cron job**, or **User Request** syncs Scrumban state to Honcho, extract only high-signal intent, flow bottlenecks, and human review lessons:

| Source Artifact | **Extracted & Fed to Honcho** *(Strategic, Progress & ToM Signals)* | **Excluded from Honcho** *(Kept Local in MemSearch)* |
| :--- | :--- | :--- |
| **`scrumban-docs/specs/changes/<id>/proposal.md`** *(Active WIP)* | • Story ID, Parent PRD & **Class of Service** (`Expedite`, `Fixed Date`, `Standard`, `Intangible`)<br>• Target Persona & JTBD (*Who* & *Why*)<br>• 1-line `## What Changes` summary + explicit `Out of Scope` items | File path trees and directory touchpoint lists. |
| **`scrumban-docs/specs/changes/<id>/tasks.md`** *(Progress & Friction)* | • Aggregated subtask ratio (`3/5 done`), active Kanban column, and **Work Item Age vs. SLE**<br>• **`🔴 Rework` or Blocker Notes** (why a Human Reviewer rejected a PR or what dependency blocked flow) | Granular subtask hour estimates and raw CLI test commands. |
| **`scrumban-docs/specs/changes/<id>/design.md`** & **`specs/<cap>/spec.md`** | **Nothing** *(unless a human architect explicitly logs a strategic override)*. | JSON payloads, HTTP status tables, and 4-Quadrant Gherkin scenarios. |
| **`scrumban-docs/specs/archive/YYYY-MM-DD-<id>/proposal.md`** *(Done Milestone)* | • **Completion Milestone**: Story ID reached `Production Done` on `YYYY-MM-DD`<br>• **Actual Cycle Time** vs. target SLE & delivered capability summary (resolves earlier "in-progress" conclusions via Dreams) | Archived `tasks.md` checklists and `design.md` contracts. |
| **`scrumban-docs/specs/archive/YYYY-MM-DD-<id>/specs/<cap>/learn/<issue>.md`** | • **Discovery Stage** (`1. Dev Audit` \| `2. Human Review Rework` \| `3. Staging Verification`)<br>• **1-Sentence Behavioral/Estimation Takeaway** from `Symptom` + `Root Cause` | `## 3. Verified Solution` code snippets and stack traces (merged into `capabilities/<cap>/learn/` for MemSearch). |

### Loosely Coupled Orchestration Rules
1. **Local Coding Sessions (Online or Offline)**:
   - Read `.memsearch/PROJECT.md`, `.memsearch/USER.md`, and `MEMORY.md` at session start.
   - Query `memsearch search "<capability or symbol>"` (L1) $\rightarrow$ `memsearch expand <chunk_hash>` (L2) for `capabilities/<domain>/spec.md`, `learn/*.md`, and `REPO_MAP.md`.
2. **Out-of-Band Honcho Ingestion (Hooks, Cron, or User Request Only)**:
   - **On Hook (`Stop` / `post-archive`) or Cron**: Run `sync_scrumban_honcho.py` to push distilled `changes/` (WIP/Rework) and `archive/` (Completed Milestones + 1-line `learn/` takeaways) to Honcho.
   - **Optional Inbound Cache Refresh (Cron)**: Periodically export Honcho's latest synthesized `Peer Card` / `Representation` into a delimited snapshot block inside `.memsearch/USER.md` so future offline coding sessions carry the latest human reviewer and PO preferences.

---

## 5. Operational Maintenance, Compaction & Migration Runbook

- **Switching Embedding Models (`onnx` $\leftrightarrow$ `ollama`)**:
  - Vector dimensions and cosine spaces are incompatible across models. After changing `embedding.provider` or `embedding.model` (**globally**, via `memsearch config set`: the project `.memsearch.toml` ignores them), rebuild this project's collection from the Markdown source of truth. Never `rm ~/.memsearch/milvus.db`: that single file holds the collections of **every** project on the machine.
    ```bash
    COLL=ms_<name>_<hash>          # configure_memory.py --diagnose prints it
    memsearch reset -c "$COLL" --yes
    memsearch index ./MEMORY.md ./.memsearch/memory ./docs -c "$COLL"
    ```
- **Compacting Daily MemSearch Logs**:
  - Run `memsearch compact` weekly to summarize verbose daily `.memsearch/memory/YYYY-MM-DD.md` entries and promote durable invariants into `MEMORY.md`.
- **Auditing Honcho Conclusions**:
  - If an assistant exhibits stale assumptions about a user, inspect active conclusions via `honcho.peer(user_id).conclusions.list()` (or MCP `list_conclusions`) and delete erroneous nodes rather than wiping the entire session history.
