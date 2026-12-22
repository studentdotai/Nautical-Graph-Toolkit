---
name: memory-systems-advisor
description: >-
  Sets up persistent agent memory: MemSearch (Markdown-first hybrid RAG on Milvus with ONNX
  or Ollama embeddings) for coding agents and Honcho peer modeling for assistant harnesses.
  Use when choosing, configuring or tuning agent memory, vector indexes or embedding
  providers. Do not use for workspace onboarding (use onboarding), authoring skills (use
  skill-architect) or application database design (use software-architecture-and-design).
---

# Agent Memory Systems Advisor

> [!IMPORTANT]
> **Critical Memory Architecture Overrides**
> 1. **Match the Cognitive Paradigm to the Harness**: Use **MemSearch** ([`zilliztech/memsearch`](https://github.com/zilliztech/memsearch)) for **Coding & Repo Agents** (Claude Code, Google Antigravity, OpenAI Codex, Cursor) where exact symbol BM25 + semantic recall and Git-tracked Markdown (`MEMORY.md`, `scrumban-docs/specs/capabilities/`) are required. Use **Honcho** ([`plastic-labs/honcho`](https://github.com/plastic-labs/honcho)) for **Assistant & Companion Harnesses** where evolving Theory-of-Mind (ToM) user representations, backlog priority shifts, and contradiction resolution are required.
> 2. **Keep Dual-Layer Systems Loosely Coupled & Offline-First**: Never tightly couple MemSearch and Honcho on the coding hot path. **MemSearch** must remain 100% self-contained for offline sessions (`MEMORY.md`, `.memsearch/PROJECT.md`, `.memsearch/USER.md`, `REPO_MAP.md`, and `scrumban-docs/specs/capabilities/`), while **Honcho** receives distilled Scrumban backlog, progress (`changes/`), and completion (`archive/`) summaries strictly out-of-band via **Hooks**, **Cron**, or **Explicit User Request**.
> 3. **Never Treat the Vector Store as Primary Storage or Index Stale Spec Deltas**: In MemSearch, plain Markdown is the canonical source of truth and Milvus is a rebuildable shadow index. Always exclude `scrumban-docs/specs/changes/**` and `scrumban-docs/specs/archive/**` in `.memsearch.toml` so `memsearch search` returns only verified production capabilities (`scrumban-docs/specs/capabilities/**`) and `learn/*.md` guardrails.
> 4. **Enforce 3-Layer Progressive Recall (`L1 -> L2 -> L3`) in Forked Subagents**: Never dump raw session transcripts into the main agent's context window. Query `memsearch search` (L1 snippets), expand only relevant hits via `memsearch expand <chunk_hash>` (L2), and inspect raw JSONL turns via `memsearch transcript` (L3) inside a forked subagent (`context: fork` or `invoke_subagent`).
> 5. **Rebuild the Index When Switching Embedding Models (`onnx` $\leftrightarrow$ `ollama`)**: Switching between the default CPU model (`gpahal/bge-m3-onnx-int8`) and local GPU/Metal Ollama (`embeddinggemma-2:740m-q8_0`) changes vector dimensionality and cosine space. Always re-index from Markdown after changing `embedding.provider` or `embedding.model`.
> 6. **Disable Self-Observation on Stateless Assistant Bots (`observe_me=False`)**: In Honcho, set `observe_me=True` for human users/reviewers and project tracker peers so the Deriver extracts conclusions, but set `observe_me=False, observe_others=True` on stateless AI assistants to prevent burning LLM tokens modeling a static system prompt.

---

## When to Use & Scope Boundaries

Activate this skill whenever a user asks which memory system to use for an AI agent, wants to set up **MemSearch** (Milvus Lite or Milvus Server, ONNX or Ollama `embeddinggemma-2:740m-q8_0`) or **Honcho** (Cloud or Self-Hosted Docker), or needs a hybrid memory architecture combining technical repo memory with persistent user modeling.

| Task or Need | Action / Delegate To |
| :--- | :--- |
| Selecting, configuring, or troubleshooting **MemSearch** (Milvus Lite/Server, ONNX/Ollama embeddings) or **Honcho** (Theory-of-Mind user modeling, MCP, Docker stack) | **Stay in `memory-systems-advisor`** |
| Onboarding a repository, baking `CLAUDE.md`/`AGENTS.md`/`dev/rules/`, scaffolding `scrumban-docs/specs/`, and installing skills into `.agents/skills` & `.claude/skills` | Delegate to `onboarding` |
| Designing, scaffolding, auditing, or packaging cross-vendor `SKILL.md` skills | Delegate to `skill-architect` |
| Designing application-level PostgreSQL/Django models, QuerySets, or migrations | Delegate to `django-backend-architect` |
| Authoring application software Architecture Decision Records (ADRs) or OpenAPI contracts | Delegate to `software-architecture-and-design` |

---

## Core Workflow

> **Script paths:** commands use the installed copy at `.agents/skills/memory-systems-advisor/scripts/` (`.claude/skills/` holds an identical copy). Inside the Agent-Skills-VN library checkout, use `skills/agent-engineering/memory-systems-advisor/scripts/` instead.

### Phase 1: Diagnose Host Environment & Select Memory Architecture
1. **Run Automated Host Diagnostics First**:
   Execute the bundled zero-dependency Python diagnostic tool to detect the OS (`Linux`/`macOS`/`WSL2` vs. native `Windows`), installed binaries (`uv`, `ollama`, `docker`, `memsearch`), and active local ports (`11434`, `19530`, `8000`):
   ```bash
   python .agents/skills/memory-systems-advisor/scripts/configure_memory.py --diagnose
   ```
2. **Route via the Architecture Decision Table**:

| Agent Harness & Environment Profile | Do (Recommended Stack) | Never Do (Anti-Pattern) | Verification Check |
| :--- | :--- | :--- | :--- |
| **Coding Agent** (Claude Code / Antigravity / Codex) on Linux, macOS, or WSL2 (CPU-only) | **MemSearch + Milvus Lite** (`~/.memsearch/milvus.db`) + **ONNX CPU** (`bge-m3-onnx-int8`) | Deploy heavy multi-container vector DBs for a single local developer without GPU | `memsearch search "test" --top-k 1` returns in `<10ms` |
| **Coding Agent** on workstation with local GPU or Apple Silicon & Ollama | **MemSearch + Milvus Lite/Server** + **Ollama** (`embeddinggemma-2:740m-q8_0`) | Pay cloud embedding API costs when local `q8_0` Gemma-2 embeddings run on GPU/Metal | `curl http://localhost:11434/api/tags` lists `embeddinggemma-2:740m-q8_0` |
| **Coding Agent** on **native Windows** (outside WSL2), multi-agent parallel swarm, or shared team index | **MemSearch + Milvus Server** (`http://localhost:19530` Docker) or **Zilliz Cloud** | Use `milvus-lite` across concurrent writer processes or native Windows non-POSIX locks | `curl -f http://localhost:9091/healthz` returns HTTP 200 |
| **Conversational Assistant Harness** (companion, tutor, personal copilot) needing fast setup | **Honcho Cloud** (`https://api.honcho.dev` + MCP `@honcho-ai/mcp-server`) | Use flat chunk RAG that retrieves stale, contradicted user statements from months ago | `session.context(peer_target=user.id)` returns user representation in `<50ms` |
| **Privacy-Strict Conversational Assistant Harness** (self-hosted infrastructure) | **Honcho Self-Hosted Docker** (`pgvector:pg15` + `redis:8.2` + `honcho-api` + `honcho-deriver`) | Run `honcho-api` without the `honcho-deriver` worker (conclusions will never derive) | `curl -f http://localhost:8000/openapi.json` & Deriver container healthy |
| **Full Personal Engineering Copilot** (both code repo intelligence + persistent user persona) | **Dual-Layer Hybrid**: **MemSearch** (technical ADRs/diffs) + **Honcho** (user ToM/preferences) | Store raw git diffs inside Honcho or expect MemSearch to infer psychological user state | Both `.memsearch.toml` and `mcp_honcho_config.json` active |

---

### Phase 2: Configure MemSearch for Coding Agents (Milvus Lite / Server & ONNX / Ollama)
Read [references/memsearch-coding-agents-setup.md](references/memsearch-coding-agents-setup.md) for full CLI, lifecycle hook, and SDK details.

> **Global vs. project scope (the #1 setup failure)**: memsearch reads `~/.memsearch/config.toml` (global) and then `./.memsearch.toml` (project), but the project file is **restricted to an allowlist**. Keys outside it are **silently ignored**, and an unset provider falls back to `openai` / `text-embedding-3-small`.
>
> | Setting | Where it takes effect | How to set it |
> |---|---|---|
> | `embedding.provider`, `embedding.model` | **Global only** | `memsearch config set embedding.provider ollama` |
> | `milvus.uri`, `milvus.token` | **Global only** | `memsearch config set milvus.uri ...` |
> | `plugins.claude-code.project_review\|user_profile` (`enabled`, `min_interval_hours`, `output_file`) | **Global only** (off by default; affects all projects) | `memsearch config set plugins.claude-code.project_review.enabled true` |
> | `embedding.batch_size`, `chunking.*`, `indexing.*`, `watch.debounce_ms` | Project (`.memsearch.toml`) | Written by `configure_memory.py` |
> | `milvus.collection` | Project, **but do not set it** (see *Collection naming*) | Leave unset |
>
> **Global install requirements** (a project-scoped skill cannot satisfy these for you):
> - `uv tool install "memsearch[ollama]"` (or `[onnx]`) so `memsearch` is on `PATH` (`~/.local/bin`). The Claude Code plugin's `uvx` fallback only installs `memsearch[onnx]`, so Ollama users **must** install globally. Installing a different extra **replaces** the previous one (installing `[ollama]` over `[onnx]` removes `onnxruntime`).
> - Global state lives in `~/.memsearch/` (`config.toml`, shared `milvus.db`), is per user, and is shared by **every** project on the machine.
> - **The provider is shared by every project.** `--apply-global` refuses to change an already-set global provider (it prints `[BLOCKED]`) because each existing `ms_*` collection holds vectors from the old model; pass `--allow-provider-switch` only after planning to `memsearch reset -c <collection> --yes` and re-index each project. It always sets `embedding.model` (empty = provider default) so a stale model never lingers.
> - Verify what memsearch actually resolves (run from the project dir): `memsearch config get embedding`, or `configure_memory.py --verify --embedding ollama --output-dir .`.

1. **Scaffold Workspace Configuration** (writes only the project-scope file; prints the global commands, or runs them with `--apply-global`):
   ```bash
   # Option A: Milvus Lite + Ollama embeddinggemma-2:740m-q8_0
   python .agents/skills/memory-systems-advisor/scripts/configure_memory.py \
     --stack memsearch-lite --embedding ollama --output-dir . [--apply-global] [--global-maintenance] --verify

   # Option B: Milvus Server (Docker port 19530) + ONNX CPU or Ollama
   python .agents/skills/memory-systems-advisor/scripts/configure_memory.py \
     --stack memsearch-server --embedding ollama --output-dir .
   ```
2. **Configure Embedding Backend (Default ONNX vs. Ollama `embeddinggemma-2:740m-q8_0`)**: *(these are the commands `--apply-global` runs; they write outside the repo)*
   - **Standard ONNX CPU (Zero-Daemon Default)**:
     ```bash
     uv tool install "memsearch[onnx]"
     memsearch config set embedding.provider "onnx"
     memsearch config set embedding.model ""      # clear any stale model (e.g. an Ollama one): the key is GLOBAL
     ```
   - **Complementary Ollama Local GPU/Metal (`embeddinggemma-2:740m-q8_0`)**:
     ```bash
     ollama pull embeddinggemma-2:740m-q8_0
     memsearch config set embedding.provider "ollama"
     memsearch config set embedding.model "embeddinggemma-2:740m-q8_0"
     memsearch config set embedding.batch_size 16
     ```
3. **Configure Vector Backend (Milvus Lite vs. Milvus Server)**:
   - **Milvus Lite (Single-User Linux/macOS/WSL2)**: `memsearch config set milvus.uri "~/.memsearch/milvus.db"`
   - **Milvus Server (Multi-Agent / Team / Native Windows)**:
     ```bash
     docker compose -f docker-compose.memory.yml --profile milvus up -d
     memsearch config set milvus.uri "http://localhost:19530"
     ```
4. **Eliminate Cold-Start Discovery with AST RepoMap (`REPO_MAP.md`)**:
   Before indexing a repository for the first time, generate an Aider-style AST structural skeleton into `.memsearch/memory/REPO_MAP.md` using `grep_ast.TreeContext` so classes, methods, and decorators are immediately retrievable per file heading:
   ```bash
   pip install grep-ast tree-sitter-language-pack
   python .agents/skills/memory-systems-advisor/scripts/generate_repomap.py
   ```
5. **Index & Enable Live Watcher**:
   ```bash
   memsearch index ./MEMORY.md ./.memsearch/memory ./docs
   memsearch watch ./MEMORY.md ./.memsearch/memory ./docs
   ```
6. **Enable Advanced Memory Maintenance (`PROJECT.md` & `USER.md`)**:
   Configure background synthesis of active project state and developer preferences (see [references/memsearch-coding-agents-setup.md](references/memsearch-coding-agents-setup.md)):
   ```toml
   [plugins.claude-code.project_review]
   enabled = true
   interval_hours = 12
   output_path = ".memsearch/PROJECT.md"

   [plugins.claude-code.user_profile]
   enabled = true
   interval_hours = 24
   output_path = ".memsearch/USER.md"
   ```
   Or enable via natural language in session: *"Enable MemSearch's PROJECT.md and USER.md maintenance"*. Execution state is tracked in `.memsearch/.maintenance-state.json`.

---

### Collection Naming & Honcho Linkage (prevents cross-project contamination)

All projects share one Milvus Lite file (`~/.memsearch/milvus.db`) and are isolated by **collection**. The Claude Code plugin names it `ms_<sanitized_basename>_<sha256(absolute git-root path)[:8]>` (e.g. `ms_localrag_658c56c9`) and passes it to every call as `--default-collection`. Rules:

1. **Never set `milvus.collection` in `.memsearch.toml`** (or globally). An explicit value beats `--default-collection`, so every project would pool into one collection (this is what the old `collection = "memsearch_chunks"` template did).
2. **Pass the collection on every manual run**, otherwise the CLI uses the shared default and your index is invisible to plugin recall: `memsearch index <paths> -c <collection>`, `memsearch search "<q>" -c <collection>`, `memsearch reset -c <collection> --yes`. Get the name with `configure_memory.py --diagnose` (prints `Project collection`) or `derive_collection_name()`.
3. **Honcho project key = this collection name.** Use it as the Honcho **session ID** for that project (workspace stays per user). That keeps the two memory planes keyed identically and keeps Honcho sessions from mixing projects. The default session in `kanban-and-scrumban-flow/scripts/sync_scrumban_honcho.py` (`scrumban-iteration-log`) is **not** project-scoped: pass `--session-id <collection>`.
4. **Caveat:** the hash covers the absolute path, so a clone in another directory, a worktree, or another machine gets a *different* collection (and Honcho session). The Markdown files are the shared truth; the vector index is a rebuildable per-machine cache. Never commit `milvus.db`.

### Phase 3: Configure Honcho for Conversational Assistant Harnesses
Read [references/honcho-assistant-harnesses-setup.md](references/honcho-assistant-harnesses-setup.md) for Theory-of-Mind entity hierarchies, Dream consolidation, and SDK patterns.

1. **Scaffold Honcho Configuration (Cloud or Self-Hosted Docker)**:
   ```bash
   # Cloud API + MCP config
   python .agents/skills/memory-systems-advisor/scripts/configure_memory.py \
     --stack honcho-cloud --honcho-workspace personal-assistant --output-dir .

   # Self-Hosted Docker Stack (pgvector + redis + api + deriver + mcp)
   python .agents/skills/memory-systems-advisor/scripts/configure_memory.py \
     --stack honcho-selfhosted --honcho-workspace personal-assistant --output-dir .
   OPENAI_API_KEY=sk-... docker compose -f docker-compose.memory.yml --profile honcho up -d
   ```
2. **Implement the Non-Blocking `Recall -> Respond -> Record` Loop**:
   - **Recall (`<50ms` Hot Path)**: Call `session.context(tokens=2048, peer_target=user.id, summary=True)` before every LLM turn to inject recent history, session summaries, and the user's synthesized `Representation`.
   - **Dialectic Escalation (On-Demand `2-4s`)**: Call `user.chat("What are the user's preferred explanation styles?", reasoning_level="low")` only when complex Theory-of-Mind inference is needed.
   - **Record (Async Background Derivation)**: Call `session.add_messages([user.message(prompt), assistant.message(reply)])` after responding so the Deriver extracts explicit/deductive/inductive conclusions out-of-band.

---

### Phase 4: Loosely Coupled Dual-Layer Hybrid Setup & Output Contract
When configuring a dual-layer system (`--stack hybrid`), read [references/memory-architecture-decision-matrix.md](references/memory-architecture-decision-matrix.md) and enforce **Loose Coupling**:
1. **Plane 1 — Always-On Local / Offline Plane (`MemSearch` + `scrumban-docs/specs/capabilities/`)**:
   - Keep `.memsearch/PROJECT.md` and `.memsearch/USER.md` enabled alongside `MEMORY.md`, `REPO_MAP.md`, and `scrumban-docs/specs/capabilities/<domain>/` (`spec.md` + `learn/*.md`) so offline sessions have 100% self-contained context.
   - Exclude `scrumban-docs/specs/changes/**` and `scrumban-docs/specs/archive/**` in `.memsearch.toml`.
2. **Plane 2 — Out-of-Band Strategic & ToM Plane (`Honcho` via Hooks, Cron, or User Request)**:
   - Never couple Honcho into inner coding/testing loops. Feed distilled Scrumban signals from `changes/` (intent, Class of Service, stage/age, `🔴 Rework` review notes) and `archive/` (completed outcomes, Cycle Time, 1-line `learn/` takeaways) strictly via lifecycle/git hooks, scheduled cron jobs, or explicit user commands.
3. **Deliver an Architecture & Setup Summary** containing:
   - **Selected Topology Table**: Harness type, primary store, vector/graph backend, embedding/deriver model, and offline behavior.
   - **Generated Config Artifacts**: Paths to `.memsearch.toml`, `MEMORY.md`, `.memsearch/PROJECT.md`, `.memsearch/USER.md`, `docker-compose.memory.yml`, and/or `mcp_honcho_config.json`.
   - **Verification Commands**: Exact smoke-test commands verifying indexing, retrieval, or out-of-band peer sync.

---

## Reference Library (Progressive Disclosure)

Load the specific guide, template, or script below based on the user's target harness and infrastructure:

| Reference / Asset / Script | Read or Run When... |
| :--- | :--- |
| [references/memsearch-coding-agents-setup.md](references/memsearch-coding-agents-setup.md) | Configuring **MemSearch** for Claude Code, Antigravity, or Codex; setting up **Milvus Lite** vs. **Milvus Server**; or tuning **ONNX** vs. **Ollama (`embeddinggemma-2:740m-q8_0`)** embeddings. |
| [references/honcho-assistant-harnesses-setup.md](references/honcho-assistant-harnesses-setup.md) | Configuring **Honcho** for conversational assistant harnesses, setting `observe_me` / `observe_others` peer flags, deploying the self-hosted Docker stack, or wiring the `Recall -> Respond -> Record` SDK loop. |
| [references/memory-architecture-decision-matrix.md](references/memory-architecture-decision-matrix.md) | Comparing MemSearch vs. Honcho trade-offs, sizing hardware/VRAM budgets, or architecting a **Dual-Layer Hybrid** memory harness. |
| [assets/memsearch-config-template.toml](assets/memsearch-config-template.toml) | Needing a clean `.memsearch.toml` / `~/.memsearch/config.toml` template with Milvus Lite/Server and ONNX/Ollama options. |
| [assets/docker-compose-memory-stacks.yml](assets/docker-compose-memory-stacks.yml) | Deploying **Milvus Standalone Server** (`--profile milvus`) or **Self-Hosted Honcho** (`--profile honcho`) via Docker Compose. |
| [scripts/configure_memory.py](scripts/configure_memory.py) | Running automated host diagnostics (`--diagnose`) or scaffolding `.memsearch.toml`, `MEMORY.md`, `.memsearch/PROJECT.md`, `.memsearch/USER.md`, `docker-compose.memory.yml`, and `mcp_honcho_config.json`. |
| [scripts/generate_repomap.py](scripts/generate_repomap.py) | Generating an Aider-style AST structural map (`.memsearch/memory/REPO_MAP.md`) via `grep_ast.TreeContext` and `tree-sitter-language-pack` to prevent cold-start repository discovery. |

---

## Common Gotchas & Anti-Patterns

1. **Switching Embedding Models Without Rebuilding the Milvus Collection**: Changing `embedding.provider` from `"onnx"` (`bge-m3-onnx-int8`) to `"ollama"` (`embeddinggemma-2:740m-q8_0`) alters vector dimensions and embedding space. Always drop **only this project's collection** (`memsearch reset -c <collection> --yes`; never delete `~/.memsearch/milvus.db`, which is shared by every project) and re-run `memsearch index <paths> -c <collection>` from your Markdown files.
2. **Running Milvus Lite Under Concurrent Multi-Agent Writers or Native Windows**: `milvus-lite` uses single-file locks designed for single-process POSIX environments. When running parallel subagents or native Windows outside WSL2, run Milvus Standalone Server (`http://localhost:19530`) via Docker Compose.
3. **Injecting Raw L3 Transcripts into the Primary Coding Context**: Loading full `.jsonl` transcripts directly into the main agent prompt burns 10,000+ tokens on tool noise. Always start with L1 (`memsearch search`), expand only relevant chunks via L2 (`memsearch expand`), and isolate multi-hop recall inside a forked subagent.
4. **Calling `peer.chat()` on Every Assistant Turn in Honcho**: `peer.chat()` runs an active dialectic LLM reasoning chain (2–4s latency). Use `session.context(peer_target=user.id, summary=True)` (<50ms) for standard turn-by-turn context, and reserve `peer.chat()` for targeted Theory-of-Mind queries.
5. **Leaving `observe_me=True` on Stateless Assistant Peers**: If the AI assistant peer has `observe_me=True`, Honcho's Deriver wastes background LLM tokens psychoanalyzing the assistant's own system prompt responses. Set `observe_me=False, observe_others=True` on deterministic assistant peers.
6. **Deploying `honcho-api` Without the `honcho-deriver` Worker**: In self-hosted Docker deployments, `honcho-api` only stores raw messages in PostgreSQL. If `honcho-deriver` is not running or lacks `OPENAI_API_KEY`, zero conclusions, peer cards, or representations will ever be synthesized.
7. **Setting `embedding.provider` / `milvus.uri` in the Project `.memsearch.toml`**: Those keys are not in the project allowlist and are silently dropped, so memsearch quietly resolves `openai`. Set them globally with `memsearch config set` and confirm with `memsearch config get embedding`.
8. **Pinning `milvus.collection = "memsearch_chunks"`**: Overrides the plugin's per-project `--default-collection`, pooling all projects into one collection and defeating recall isolation and Honcho linkage. Leave it unset.
9. **Running `memsearch index` / `search` / `reset` Without `-c <collection>`**: Writes to the shared default collection, which plugin recall never reads. Always pass the project collection.
10. **Using the Wrong Maintenance Key Names**: The plugin sections use `min_interval_hours` and `output_file` (not `interval_hours` / `output_path` / `instructions`) and are honored **only globally**. With the wrong names or in the project file they are ignored and `PROJECT.md` / `USER.md` are never refreshed.

---

## Verification & Completion Checklist

Before declaring an agent memory setup complete, verify all of the following:

- [ ] **Environment Diagnosed**: Ran `python .agents/skills/memory-systems-advisor/scripts/configure_memory.py --diagnose` to verify OS compatibility, CLI binaries, and local ports (`11434`, `19530`, `8000`).
- [ ] **Harness-to-Memory Paradigm Matched**: Selected **MemSearch** for coding/repo agents, **Honcho** for conversational assistant harnesses, or **Dual-Layer Hybrid** when both capabilities are required.
- [ ] **Cold-Start AST RepoMap Generated** *(if MemSearch)*: Installed `grep-ast tree-sitter-language-pack` and ran `python .agents/skills/memory-systems-advisor/scripts/generate_repomap.py` to populate `.memsearch/memory/REPO_MAP.md` before initial indexing.
- [ ] **MemSearch Source of Truth & Embeddings Verified** *(if applicable)*: `MEMORY.md`, `.memsearch/PROJECT.md`, `.memsearch/USER.md`, and `.memsearch.toml` exist; chosen embedding provider (`onnx` or `ollama` with `embeddinggemma-2:740m-q8_0`) is reachable; `memsearch index` and `memsearch search` succeed without errors.
- [ ] **Global Install & Resolution Verified** *(if MemSearch)*: `memsearch` is on `PATH` with the right extra, and `memsearch config get embedding` (run in the project dir) shows the chosen provider/model, not `openai`. `configure_memory.py --verify` passes: the project collection resolves to `ms_<name>_<hash>`, not a pinned shared name.
- [ ] **Honcho Peer Observation & Deriver Verified** *(if applicable)*: Human peers use `observe_me=True`, stateless assistant peers use `observe_me=False, observe_others=True`, and `session.context()` returns a valid payload.
