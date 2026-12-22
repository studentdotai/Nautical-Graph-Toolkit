# Multi-Harness Discovery (`Claude Code`, `Antigravity`, `JetBrains Air`) & MemSearch Setup

## Table of Contents
1. [Unified Discovery Matrix Across the 3 Primary Harnesses](#1-unified-discovery-matrix-across-the-3-primary-harnesses)
2. [How Dual-Root `CLAUDE.md` and `AGENTS.md` Work Together Without Duplication](#2-how-dual-root-claudemd-and-agentsmd-work-together-without-duplication)
3. [Skill Installation & Synchronization (`.agents/skills/` & `.claude/skills/`)](#3-skill-installation--synchronization-agentsskills--claudeskills)
4. [MemSearch Hybrid RAG Configuration for `dev/rules/` and `scrumban-docs/specs/`](#4-memsearch-hybrid-rag-configuration-for-devrules-and-docsspecs)
5. [Git Ignore Hygiene: Shared Standards vs. Local State](#5-git-ignore-hygiene-shared-standards-vs-local-state)

---

## 1. Unified Discovery Matrix Across the 3 Primary Harnesses

Rather than cluttering a repository with dozens of vendor-specific dotfolders, `onboarding` targets the three primary harnesses (**Anthropic Claude Code**, **Google Antigravity**, and **JetBrains Air / Junie**) — plus **OpenAI Codex** as a free bonus — using two root markdown files and two skill directories:

| Agent Harness | Root Instruction File Auto-Loaded | Workspace Skill Discovery Path | Secondary / Deep Rule Paths |
| :--- | :--- | :--- | :--- |
| **Anthropic Claude Code** | `CLAUDE.md` | `.claude/skills/<skill-name>/SKILL.md` | `/dev/rules/*.md` (referenced from `CLAUDE.md`) |
| **Google Antigravity** | `AGENTS.md` (and `GEMINI.md` if present) | `.agents/skills/<skill-name>/SKILL.md` | `/dev/rules/*.md` (referenced from `AGENTS.md`) |
| **JetBrains Air & Junie** | `AGENTS.md` | `.agents/skills/<skill-name>/SKILL.md` | `/dev/rules/*.md` & `scrumban-docs/specs/project-context.md` |
| **OpenAI Codex** *(Bonus)* | `AGENTS.md` | `.agents/skills/<skill-name>/SKILL.md` (`agents/openai.yaml`) | `/dev/rules/*.md` |

---

## 2. How Dual-Root `CLAUDE.md` and `AGENTS.md` Work Together Without Duplication

Both `CLAUDE.md` and `AGENTS.md` at the repository root are kept intentionally compact (**45–80 lines each**) so they consume minimal tokens on every conversation turn while giving every harness identical guardrails:

1. **Root `CLAUDE.md` (Claude Code Entrypoint)**:
   - Provides **Quick Reference** links to `/dev/rules/CLAUDE.md` (Architecture & Domain Knowledge), `/dev/rules/AGENTS.md` (Behavioral & Operational Rules), `/dev/rules/CODE_STANDARDS.md`, `/dev/rules/WORKFLOW.md`, `/scrumban-docs/specs/project-context.md` (Scrumban & Living Specs), `/MEMORY.md`, and `/.memsearch/memory/REPO_MAP.md`.
   - Lists **Essential Context** (Project name, version, stack, critical pinned dependencies, license).
   - Summarizes **Karpathy's 4 Coding Laws** and the **Scrumban + MemSearch Execution Loop**.
   - Lists **Quick Commands** (install, fast unit tests, integration tests, lint/format, and MemSearch indexing).
2. **Root `AGENTS.md` (Antigravity & JetBrains Air Entrypoint)**:
   - Enforces **Karpathy's 4 Coding Laws** (*Think Before Coding*, *Simplicity First*, *Surgical Changes*, *Goal-Driven Execution*) and **Core Operational Principles** (absolute paths, real-time library docs, MemSearch `L1 -> L2 -> L3` recall).
   - Routes architecture questions to `/dev/rules/CLAUDE.md` and `/.memsearch/memory/REPO_MAP.md`.
   - Routes planning, story slicing, and task execution to `/scrumban-docs/specs/` (`project-context.md`, `capabilities/`, `changes/<story-id>/tasks.md`, `archive/`) and `.memsearch/PROJECT.md` using the installed `agile-scrum-kanban` skills.

---

## 3. Skill Installation & Synchronization (`.agents/skills/` & `.claude/skills/`)

During onboarding, `onboard_project.py` installs the user-selected skill categories from `Agent-Skills-VN` into **both** `.agents/skills/` and `.claude/skills/`:

```bash
# Install selected categories into both .agents/skills and .claude/skills
python <agent-skills-vn>/skills/agent-engineering/onboarding/scripts/onboard_project.py \
  --target-root /path/to/repo \
  --categories agent-engineering,agile-scrum-kanban,software-engineering,cybersecurity \
  --skill-install-mode copy
```

### Copy vs. Symlink Mode
- **`copy` (Default, Cross-Platform & Git-Friendly)**: Copies each selected `<skill-name>/` directory into `.agents/skills/<skill-name>` and `.claude/skills/<skill-name>`. Works identically on Windows (without requiring Administrator Developer Mode privileges), macOS, and Linux.
- **`symlink` (Local Multi-Repo Workstation Mode)**: Creates directory symlinks pointing back to the central `Agent-Skills-VN/skills/<category>/<skill-name>` repository (with automatic fallback to `copy` if the OS rejects symlinks). Use when developing locally across multiple repos and wanting live skill updates.

---

## 4. Loosely Coupled Dual-Memory Configuration (`MemSearch` Local + Out-of-Band `Honcho`)

`onboarding` configures **MemSearch** as a 100% self-contained local/offline RAG engine for baked project rules, the AST structural map, and verified production capabilities (`scrumban-docs/specs/capabilities/`), while keeping **Honcho** strictly decoupled for out-of-band strategic/backlog sync via Hooks, Cron, or User Request:

### 4.1 MemSearch Configuration: Project File vs. Global Config (Plane 1: Always-On Local / Offline)
memsearch resolves `defaults -> ~/.memsearch/config.toml (GLOBAL) -> ./.memsearch.toml (PROJECT) -> CLI flags`, and the **project file is restricted to an allowlist** (`embedding.batch_size`, `chunking.*`, `indexing.*`, `watch.debounce_ms`, `milvus.collection`). Anything else there is silently ignored.

**Project file** (generated at the repo root, portable, committed): `[embedding] batch_size`, `[chunking]`, `[indexing]` and `[watch]`.
- **Strict Spec Indexing Scope**: `indexing.exclude` automatically excludes `"scrumban-docs/specs/changes/**"` (unmerged in-flight sandboxes) and `"scrumban-docs/specs/archive/**"` (superseded historical deltas) so `memsearch search` only retrieves verified production truth in `scrumban-docs/specs/capabilities/**` (`spec.md` + `learn/*.md`).
- **No `milvus.collection`**: an explicit value overrides the plugin's per-project `ms_<name>_<hash>` and pools every project into one collection.

**Global config** (`~/.memsearch/config.toml`, per user, shared by ALL projects; set with `memsearch config set`, or by `onboard_project.py --apply-global`):
- **Install**: `uv tool install "memsearch[ollama]"` (or `[onnx]`), `~/.local/bin` on `PATH`. Installing another extra *replaces* the previous one. The plugin's `uvx` fallback only ships `[onnx]`.
- **Vector Backend** (`milvus.uri`):
  - **Linux / macOS / WSL2 Single-Developer**: Milvus Lite (`~/.memsearch/milvus.db`, the default; one file, one collection per project).
  - **Native Windows / Multi-Agent Parallel Worktrees / Team Index**: Milvus Standalone Server (`http://localhost:19530` via Docker Compose). Because `milvus.uri` is **not** project-allowlisted, it must be set globally: `memsearch config set milvus.uri http://localhost:19530`.
- **Embedding Provider** (`embedding.provider|model|batch_size`):
  - **Local GPU / Apple Silicon with Ollama**: `ollama` / `embeddinggemma-2:740m-q8_0` / `16`.
  - **CPU-Only Zero-Daemon Default**: `onnx` (`gpahal/bge-m3-onnx-int8`) / `32`.
- **Offline Autonomy Maintenance** (`PROJECT.md` & `USER.md`): off by default, global only, correct keys are `min_interval_hours` and `output_file`:
  `memsearch config set plugins.claude-code.project_review.enabled true` (+ `.min_interval_hours 12`), and the same for `user_profile` (24).

**Collection naming & Honcho key**: `ms_<sanitized_basename>_<sha256(abs git-root path)[:8]>`, derived by the plugin (`derive-collection.sh`) and by `configure_memory.py --collection`. Use it for `-c` on every manual `index|search|reset|watch`, and as the Honcho **session ID** for the project (also stored as `collection` in the git-ignored `.memsearch/.honcho-sync-state.json`; never in tracked `PROJECT.md`). It is path-specific: a different clone, worktree or machine gets a different collection, so Markdown (not the index) is what you share.

**Verify**: `memsearch config get embedding` (from the repo) must show the chosen provider (not `openai`); `onboard_project.py --verify --embedding <provider>` check 9 asserts provider, model and per-project collection.

### 4.2 Unified Local Indexing & Out-of-Band Honcho Sync Commands
```bash
# 1. Regenerate AST structural map into .memsearch/memory/REPO_MAP.md
python .agents/skills/memory-systems-advisor/scripts/generate_repomap.py \
  --root . --output .memsearch/memory/REPO_MAP.md

# 2. Index canonical memory, AST map, baked rules, and verified Scrumban capabilities
COLL="$(python .agents/skills/memory-systems-advisor/scripts/configure_memory.py --collection)" && memsearch index ./MEMORY.md ./.memsearch/memory ./dev/rules ./dev/rules-local ./scrumban-docs/specs/capabilities -c "$COLL"

# 3. Optional: Run live file watcher during active coding sessions (100% offline)
COLL="$(python .agents/skills/memory-systems-advisor/scripts/configure_memory.py --collection)" && memsearch watch ./MEMORY.md ./.memsearch/memory ./dev/rules ./dev/rules-local ./scrumban-docs/specs/capabilities -c "$COLL"

# 4. Out-of-Band Honcho Sync (Invoke ONLY via Hooks, Cron, or Explicit User Request; fail-open offline)
COLL="$(python .agents/skills/memory-systems-advisor/scripts/configure_memory.py --collection)" && python .agents/skills/kanban-and-scrumban-flow/scripts/sync_scrumban_honcho.py --trigger manual --session-id "$COLL"
```

---

## 5. Git Ignore Hygiene: Shared Standards vs. Local State

`onboard_project.py` appends an idempotent `# Agent Onboarding & Memory State` block to the target repository's `.gitignore` that enforces strict separation between team-shared knowledge and machine-local state:

| Path | Git Status | Rationale |
| :--- | :--- | :--- |
| `CLAUDE.md`, `AGENTS.md`, `MEMORY.md` | **Tracked** | Shared project entrypoints and canonical architectural memory for all developers and CI agents. |
| `dev/rules/*.md` | **Tracked** | Baked project architecture, Karpathy guardrails, code standards, and workflow rules. |
| `scrumban-docs/specs/project-context.md`, `capabilities/`, `changes/`, `archive/` | **Tracked** | Spec-Driven Scrumban living specifications, active story tasks, and lessons learned (`learn/*.md`). |
| `.memsearch/PROJECT.md`, `.memsearch/memory/REPO_MAP.md` | **Tracked** | Shared milestone state and AST structural map. |
| `.memsearch/USER.md`, `.memsearch/.maintenance-state.json`, `.memsearch/.honcho-sync-state.json`, `mcp_honcho_config.json`, `.claude/dev.local.md` | **Ignored** | Personal developer profile, local Honcho outbox watermark, MCP credentials, and local session state. |
| `*.db`, `.memsearch/milvus.db*`, `volumes/` | **Ignored** | Derived Milvus vector index binaries (always rebuildable via `memsearch index`). |
| `onboarding_backup_*/` | **Ignored** | Timestamped local backup folders created during `--mode backup`. |
