---
name: onboarding
description: >-
  Onboards a repository for Claude Code, Antigravity and JetBrains Air: bakes project
  knowledge into CLAUDE.md, AGENTS.md and dev/rules/, builds REPO_MAP.md, scaffolds the
  scrumban-docs/specs/ Scrumban ledger and installs or syncs Agent-Skills-VN skills. Use when
  onboarding a repo, refreshing baked knowledge or updating installed skills. Do not use for
  memory tuning alone (use memory-systems-advisor), authoring skills (use skill-architect)
  or running the board (use kanban-and-scrumban-flow).
---

# Project Onboarding, Knowledge Baking & Multi-Harness Setup Controller

> [!IMPORTANT]
> **Critical Onboarding & Knowledge-Baking Overrides**
> 1. **Bake Real Repository Facts, Never Leave Placeholder Templates**: Never finish onboarding with generic `[TODO: fill in]` or `{{PROJECT_NAME}}` strings in `CLAUDE.md`, `AGENTS.md`, or `dev/rules/*.md`. Always synthesize actual architecture layers, pinned dependencies, and CLI commands from `README.md`, manifest files (`pyproject.toml`, `package.json`, `pubspec.yaml`, `environment.yml`), and `.memsearch/memory/REPO_MAP.md`.
> 2. **Streamlined Workspace Topology (Zero `dev/todo` or `dev/tasks` Clutter)**: Do not create legacy `dev/todo/`, `dev/tasks/`, or `dev/progress/` directories. Planning, task execution, and progress tracking are governed by the **`agile-scrum-kanban`** skill suite via `scrumban-docs/specs/` (`project-context.md`, `capabilities/`, `changes/`, `archive/`) combined with **MemSearch** (`.memsearch/PROJECT.md`, `MEMORY.md`, `.memsearch/memory/`).
> 3. **Dual-Root Entrypoints for 3-Harness Coverage**: Always generate a concise root `CLAUDE.md` (<80 lines, for Anthropic Claude Code) and a concise root `AGENTS.md` (<80 lines, for Google Antigravity and JetBrains Air / Junie) that route to deep baked knowledge in `dev/rules/` and `scrumban-docs/specs/`.Install selected skills into both `.agents/skills/` (Antigravity & JetBrains Air) and `.claude/skills/` (Claude Code).
> 4. **Enforce Karpathy's 4 Coding Laws in Every `AGENTS.md`**: Every onboarded repository must embed the 4 behavioral guardrails—**Think Before Coding**, **Simplicity First**, **Surgical Changes**, and **Goal-Driven Execution**—alongside absolute path rules and unit-vs-integration test separation.
> 5. **Respect Lifecycle Modes (`fresh` | `preserve` | `backup` | `refresh-knowledge`)**: Never overwrite existing `MEMORY.md`, `scrumban-docs/specs/capabilities/`, or custom `dev/rules/` edits without detecting setup state first and running `preserve`, `backup`, or `refresh-knowledge` mode as appropriate.

---

## When to Use & Scope Boundaries

Activate this skill whenever a user wants to onboard a new or existing repository, initialize folders for skills and memory, bake project knowledge into `CLAUDE.md` / `AGENTS.md` / `dev/rules/`, or refresh the repository's structural AST map and rules after major architectural changes.

| Task or Need | Action / Delegate To |
| :--- | :--- |
| Onboarding a repository, scaffolding `CLAUDE.md`, `AGENTS.md`, `dev/rules/`, `scrumban-docs/specs/`, `.memsearch/`, and installing skills into `.agents/skills` & `.claude/skills` | **Stay in `onboarding`** |
| Refreshing `.memsearch/memory/REPO_MAP.md` and updating baked architecture docs in `dev/rules/CLAUDE.md` (`refresh-knowledge` mode) | **Stay in `onboarding`** |
| Deep tuning of Milvus Server Docker stacks, Ollama `embeddinggemma-2:740m-q8_0` batch parameters, or Plastic Labs Honcho Theory-of-Mind peer graphs | Delegate to `memory-systems-advisor` |
| Designing, scaffolding, auditing, or packaging a new reusable `SKILL.md` skill | Delegate to `skill-architect` |
| Framing customer JTBDs and authoring Lean PRDs after workspace onboarding | Delegate to `product-discovery-and-prd` |
| Slicing PRDs into 2D Story Maps, INVEST stories, and 4-Quadrant Gherkin ACs | Delegate to `backlog-and-user-stories` |
| Managing active Kanban WIP limits, scaffolding `scrumban-docs/specs/changes/<story-id>/`, or merging spec deltas into `capabilities/` | Delegate to `kanban-and-scrumban-flow` |

---

## Target Workspace Architecture

Running `onboarding` produces this streamlined, multi-harness directory layout:

```text
<target-project-root>/
├── CLAUDE.md                         # Concise Claude Code router (<80 lines -> dev/rules/ & scrumban-docs/specs/)
├── AGENTS.md                         # Concise Antigravity & JetBrains Air router (<80 lines + Karpathy 4 Laws)
├── MEMORY.md                         # Canonical architectural & runbook memory (indexed by MemSearch)
├── .memsearch.toml                   # MemSearch config indexing MEMORY.md, .memsearch/memory, dev/rules, scrumban-docs/specs
├── .memsearch/
│   ├── PROJECT.md                    # Active Sprint/Iteration Goal, milestones & open architectural risks (offline-ready)
│   ├── USER.md                       # Developer working style & coding preferences profile (offline-ready)
│   ├── .honcho-sync-state.json       # Local outbox watermark for out-of-band Honcho sync (gitignored)
│   └── memory/
│       ├── REPO_MAP.md               # Aider-style AST structural skeleton generated via generate_repomap.py
│       └── YYYY-MM-DD.md             # Session memory logs
├── dev/
│   ├── rules/                        # Deep Baked Project Knowledge (git-tracked)
│   │   ├── CLAUDE.md                 # Architecture layers (from README + REPO_MAP.md), pinned deps, data & test layout
│   │   ├── AGENTS.md                 # Karpathy 4 Laws + Scrumban/MemSearch loop + absolute path & skill rules
│   │   ├── CODE_STANDARDS.md         # Stack-tailored imports, naming, typing, docstrings, error handling, security
│   │   ├── WORKFLOW.md               # Environment setup, Scrumban + Dual-Memory cycle, test tiers, git flow
│   │   └── .agent-skills-vn-rules.json  # Hashes of the generated files (refresh unedited, keep refined)
│   └── rules-local/                  # The project's own rules: never edited by onboarding, indexed in root files, win on conflict
├── docs/
│   └── specs/                        # Agile-Scrum-Kanban Living Spec & Task Execution Ledger
│       ├── project-context.md        # Stack conventions + Team Kanban/Scrumban Flow Charter (WIP caps, CLI commands)
│       ├── capabilities/             # INDEXED BY MEMSEARCH: Production truth (<domain>/spec.md + learn/<issue>.md)
│       ├── changes/                  # EXCLUDED FROM MEMSEARCH: Active WIP sandboxes (<story-id>/{proposal,design,tasks}.md)
│       └── archive/                  # EXCLUDED FROM MEMSEARCH: Completed deltas (queued for out-of-band Honcho sync)
├── .agents/
│   └── skills/                       # Installed skills discovered natively by Google Antigravity & JetBrains Air
└── .claude/
    └── skills/                       # Installed/symlinked skills discovered natively by Anthropic Claude Code
```

---

## Core Workflow

> **Script paths:** `<agent-skills-vn>` is the library checkout. Before skills are installed (Phases 1–3), run `onboard_project.py` from there: `<agent-skills-vn>/skills/agent-engineering/onboarding/scripts/onboard_project.py`. After Phase 3, use the installed copies at `.agents/skills/<skill>/scripts/...` (`.claude/skills/` holds an identical copy).

### Phase 1: Inspect Repository, Detect Setup State & Diagnose Host
1. **Run the Deterministic Onboarding Detector**:
   Execute `onboard_project.py --detect` to inspect existing onboarding signals (`FRESH` vs. `EXISTING`), parse `README.md` and project manifests (`pyproject.toml`, `environment.yml`, `requirements.in`, `package.json`, `pubspec.yaml`, `Cargo.toml`, `go.mod`), detect source languages, and check MemSearch host capabilities:
   ```bash
   python <agent-skills-vn>/skills/agent-engineering/onboarding/scripts/onboard_project.py --target-root . --detect
   ```
2. **Select the Lifecycle Mode (`--mode`)**:

| Detected State & User Intent | Selected Mode | What `onboard_project.py` & the Agent Do | Never Do (Anti-Pattern) | Verification Check |
| :--- | :--- | :--- | :--- | :--- |
| **New or Unconfigured Repo** (`0–1` onboarding signals) | **`fresh`** | Scaffolds all directories, generates AST `REPO_MAP.md`, seeds `CLAUDE.md`, `AGENTS.md`, `dev/rules/*.md`, `scrumban-docs/specs/`, and `.memsearch/`, installs chosen skills, updates `.gitignore`. | Leave generic template placeholders when `README.md` or code already exists in the repo. | `onboard_project.py --verify` passes 9/9 checks (`100%`). |
| **Already Onboarded Repo** (User wants to add skills or verify setup safely) | **`preserve`** *(Recommended default for `EXISTING`)* | Preserves existing `MEMORY.md`, `.memsearch/`, `scrumban-docs/specs/`, and customized `dev/rules/*.md`; only creates missing files, syncs newly chosen skills, and verifies `.gitignore`. | Overwrite hand-curated `dev/rules/CLAUDE.md` or `MEMORY.md` without user consent. | Existing `MEMORY.md` & `dev/rules/*.md` checksums unchanged; new skills present. |
| **Resetting or Migrating Legacy Setup** (User wants a clean slate with safety net) | **`backup`** | Archives existing `CLAUDE.md`, `AGENTS.md`, `MEMORY.md`, `dev/rules/`, `scrumban-docs/specs/`, and `.memsearch/` into `onboarding_backup_YYYYMMDD_HHMMSS/` (with `BACKUP_INFO.txt`) before running `fresh`. | Delete existing rules or memory files without verifying the backup directory first. | `onboarding_backup_*/BACKUP_INFO.txt` exists and is non-empty. |
| **Codebase Evolved** (User wants updated AST map & architecture docs) | **`refresh-knowledge`** | Regenerates `.memsearch/memory/REPO_MAP.md` and refreshes extracted metadata so the agent can update `dev/rules/CLAUDE.md` and `.memsearch/PROJECT.md` while keeping `MEMORY.md` and `scrumban-docs/specs/` intact. | Wipe out `scrumban-docs/specs/capabilities/` or `MEMORY.md` when refreshing code structure. | `.memsearch/memory/REPO_MAP.md` reflects latest classes/functions. |

---

### Phase 2: Interactive Skill Category Selection
Always ask the user which `Agent-Skills-VN` categories to install into `.agents/skills/` and `.claude/skills/` (using the harness's question tool, `AskUserQuestion` in Claude Code, in interactive sessions, or `--interactive` in the CLI), pre-recommending categories matched in Phase 1:

| Category | Included Skills | Recommendation Rule |
| :--- | :--- | :--- |
| **`agent-engineering`** | `onboarding`, `memory-systems-advisor`, `skill-architect`, `skill-scanner` | **Always Recommended (Core)**: Workspace maintenance, MemSearch RAG, skill creation, and security scans of third-party skills. |
| **`agile-scrum-kanban`** | `product-discovery-and-prd`, `backlog-and-user-stories`, `scrum-sprint-lifecycle`, `kanban-and-scrumban-flow` | **Always Recommended (Core)**: Drives planning and task execution via `scrumban-docs/specs/` + MemSearch (replaces `todo/` & `tasks/`). |
| **`software-engineering`** | `software-architecture-and-design`, `tdd-and-test-engineering`, `systematic-debugging-and-rca`, `code-review-and-delivery`, `notebook-convert` | **Always Recommended (Core)**: Deep modules, ADRs, strict TDD, root-cause debugging, PR review, and Jupyter workflows. |
| **`cybersecurity`** | `security-threat-modeling`, `web-appsec-django-angular`, `mobile-security-flutter`, `devsecops-and-code-auditing`, `secure-coding-python`, `llm-rag-security` | **Always Recommended (Core)**: STRIDE threat modeling, differential SAST auditing, stack AppSec, framework-neutral Python hardening, and LLM/RAG security. |
| **`web-development`** | `django-backend-architect`, `django-rest-and-async-tasks`, `bootstrap-5-design-system`, `angular-modern-architect`, `fullstack-django-angular-integration` | **Auto-Recommended** when Python/Django, Angular, TypeScript, or Bootstrap files are detected. |
| **`mobile-flutter`** | `flutter-architecture-and-state`, `flutter-adaptive-ui-and-polish`, `flutter-testing-and-release` | **Auto-Recommended** when `pubspec.yaml` or `.dart` files are detected. |
| **`ui-ux-design`** | `ui-ux-design-system` | **Auto-Recommended** whenever `web-development` or `mobile-flutter` is: cross-stack design tokens, `DESIGN.md`, accessibility and visual audits. |
| **`marketing-and-promotion`** | `commercial-launch-and-gtm`, `technical-seo-and-ai-geo`, `aso-and-mobile-app-promotion`, `copywriting-cro-and-campaigns` | **Optional / On-Demand**: Recommended for commercial SaaS/app launch, SEO/GEO, ASO, and landing pages. |

---

### Phase 3: Execute Scaffolding, AST RepoMap & Skill Installation
Run `onboard_project.py` with the selected mode, categories, and memory embedding provider (`onnx` CPU default or `ollama` for local GPU/Metal `embeddinggemma-2:740m-q8_0`):

```bash
# Execute onboarding (scaffolds folders, generates REPO_MAP.md, seeds rules/memory, installs skills)
python <agent-skills-vn>/skills/agent-engineering/onboarding/scripts/onboard_project.py \
  --target-root /path/to/target-repo \
  --mode fresh \
  --categories agent-engineering,agile-scrum-kanban,software-engineering,cybersecurity \
  --embedding ollama \
  --apply-global \
  --honcho none
```

> **MemSearch is configured GLOBALLY, not in the repo.** The project `.memsearch.toml` only honors `embedding.batch_size`, `chunking.*`, `indexing.*`, `watch.debounce_ms` and `milvus.collection`; `embedding.provider|model`, `milvus.uri|token` and `[plugins.*]` are **silently ignored** there (an unset provider falls back to `openai`). Onboarding therefore needs, on the developer's machine:
> - `memsearch` installed globally with the matching extra: `uv tool install "memsearch[ollama]"` (or `[onnx]`), with `~/.local/bin` on `PATH`. The Claude Code plugin's `uvx` fallback only ships `[onnx]`.
> - provider/model set in `~/.memsearch/config.toml` (`memsearch config set embedding.provider ollama`, ...). This is per user and shared by **every** project.
> - Without `--apply-global`, onboarding prints these commands as `[MANUAL]` steps and verification check 9 **fails** until they are run. `--apply-global` runs them (writes outside the repo), then smoke-tests index + search. `--global-maintenance` additionally enables the PROJECT.md/USER.md plugins for all projects.
>
> **Collection naming (prevents cross-project contamination):** all projects share `~/.memsearch/milvus.db` and are isolated by collection `ms_<basename>_<sha256(abs git-root path)[:8]>` (the Claude Code plugin sets it per project). **Never set `milvus.collection` in `.memsearch.toml`**: it overrides the per-project name and pools projects. Pass `-c <collection>` on manual `memsearch index|search|reset` (`configure_memory.py --collection` prints it). The same string is the **Honcho session ID** for the project and is recorded in the git-ignored `.memsearch/.honcho-sync-state.json` as `collection`. The hash is path-specific: another clone/worktree/machine gets a different collection. Full rules: [`memory-systems-advisor`](../memory-systems-advisor/SKILL.md) *Collection Naming & Honcho Linkage*.

What this step executes deterministically:
1. **Generates `.memsearch/memory/REPO_MAP.md`**: Runs [`generate_repomap.py`](../memory-systems-advisor/scripts/generate_repomap.py) across all tracked source files (`.py`, `.ts`, `.tsx`, `.js`, `.dart`, `.go`, `.rs`) so classes, functions, and decorators are chunked per file heading.
2. **Scaffolds `scrumban-docs/specs/` & Loosely Coupled `.memsearch/`**: Creates `scrumban-docs/specs/{project-context.md,capabilities,changes,archive}`, `.memsearch.toml` (project-scope keys only: chunking and indexing of `MEMORY.md`, `.memsearch/memory`, `dev/rules`, and `scrumban-docs/specs/capabilities` while excluding `changes/**` and `archive/**`; no provider and no pinned collection), `MEMORY.md`, `.memsearch/PROJECT.md`, `.memsearch/USER.md`, and `.memsearch/.honcho-sync-state.json` (plus `mcp_honcho_config.json` if `--honcho cloud|selfhosted` is passed).
3. **Generates Initial `CLAUDE.md`, `AGENTS.md` & `dev/rules/*.md`**: Pre-populates project identity, detected stack, pinned dependencies, AST module directory summary, Karpathy's 4 laws, and the Scrumban (`scrumban_spec.py`) + Dual-Memory (`memsearch` + out-of-band `sync_scrumban_honcho.py`) workflow.
4. **Installs Skills**: Copies or symlinks the chosen skill categories into both `.agents/skills/` and `.claude/skills/`.
5. **Updates `.gitignore`**: Ignores local backups (`onboarding_backup_*/`), `.memsearch/USER.md`, `.memsearch/.maintenance-state.json`, `.memsearch/.honcho-sync-state.json`, `mcp_honcho_config.json`, `.claude/dev.local.md`, and local Milvus `.db` files while keeping `CLAUDE.md`, `AGENTS.md`, `MEMORY.md`, `dev/rules/`, and `scrumban-docs/specs/` git-tracked.

---

### Phase 4: Refine Baked Project Knowledge (Agent Synthesis Pass)
After `onboard_project.py` generates the initial files from extracted metadata, read [references/project-knowledge-synthesis.md](references/project-knowledge-synthesis.md) and [references/karpathy-and-scrumban-rules.md](references/karpathy-and-scrumban-rules.md) to enrich the baked files:
1. **Inspect `README.md` + `.memsearch/memory/REPO_MAP.md`**: Identify the repository's core architectural layers (e.g., Core vs. Utils vs. Data/API layers), key classes, domain terminology, and exact test/build commands.
2. **Refine `dev/rules/CLAUDE.md`**: Ensure every architectural layer lists its real classes/modules from `REPO_MAP.md`, critical pinned dependencies (e.g., exact library versions), database/storage backends, and unit vs. integration test directories.
3. **Refine `dev/rules/CODE_STANDARDS.md` & `dev/rules/WORKFLOW.md`**: Tailor import ordering, naming conventions, error handling patterns, and daily verification commands to the project's actual toolchain (`pytest`, `ruff`, `uv`, `mamba`, `ng test`, `flutter test`).
4. **Refine Root `CLAUDE.md` & `AGENTS.md`**: Keep both files concise (<80 lines) with accurate Quick Reference links, Essential Context, Karpathy's 4 Coding Laws, and Quick Commands.
5. **Index Canonical Truth into Local MemSearch**: If `memsearch` CLI is installed, run:
   ```bash
   COLL="$(python .agents/skills/memory-systems-advisor/scripts/configure_memory.py --collection)" && memsearch index ./MEMORY.md ./.memsearch/memory ./dev/rules ./dev/rules-local ./scrumban-docs/specs/capabilities -c "$COLL"
   ```

---

### Phase 5: Run Deterministic Verification & Deliver Readiness Summary
Run the built-in 9-point verifier (check 9 asks memsearch itself which provider and collection it resolves) and present the **Onboarding Readiness Report**:
```bash
python <agent-skills-vn>/skills/agent-engineering/onboarding/scripts/onboard_project.py \
  --target-root /path/to/target-repo --verify
```

#### Output Contract (Onboarding Readiness Report)
Always conclude an onboarding run by reporting:
1. **Setup Mode & Score**: Selected mode (`fresh`, `preserve`, `backup`, or `refresh-knowledge`) and verification score (`9/9 checks passed — 100%`).
2. **Baked Knowledge Summary**: Extracted project identity, stack, pinned dependencies, and number of source files mapped into `.memsearch/memory/REPO_MAP.md`.
3. **Scaffolded & Updated Paths**: Clickable links to `CLAUDE.md`, `AGENTS.md`, `MEMORY.md`, `dev/rules/CLAUDE.md`, `dev/rules/AGENTS.md`, `dev/rules/CODE_STANDARDS.md`, `dev/rules/WORKFLOW.md`, and `scrumban-docs/specs/project-context.md`.
4. **Installed Skills & Next Steps**: Categories installed in `.agents/skills/` and `.claude/skills/`, plus the exact command to start the first feature using `product-discovery-and-prd` or `kanban-and-scrumban-flow`.

---

### Project-Local Rules (`dev/rules-local/`)
Ownership is decided by folder. `dev/rules/` holds the generated rules plus Phase 4 refinements derived from the codebase. `dev/rules-local/` holds the project's own conventions that cannot be derived from code: naming, notebooks, documentation maps, domain rules. Onboarding never edits `dev/rules-local/`, and its rules win on conflict.
- **Index**: every run rewrites only the block between `<!-- agent-skills-vn:local-rules:start ... -->` and `<!-- agent-skills-vn:local-rules:end -->` in the root `CLAUDE.md` and `AGENTS.md`, listing each local rule (even in `preserve` mode). Codex and Antigravity have no imports, so this index is how they find the rules.
- **Optional header** per local file:
  ```yaml
  ---
  title: Notebook standards
  read_when: creating or editing notebooks
  paths: ["**/*.ipynb", "notebooks/**"]   # Claude Code: symlinked into .claude/rules/rules-local/, loaded only for matching files
  overrides: CODE_STANDARDS.md            # the generated file it refines; that file gets a pointer back
  ---
  ```
  Only files with `paths:` are linked into `.claude/rules/`; an unscoped rule there would load in every session.
- **Generated files are hash-tracked** in `dev/rules/.agent-skills-vn-rules.json`: unedited ones are refreshed on every run, refined ones are kept unless `--force`.
- **Hand-written files already in `dev/rules/`**: a file with a generated name (`CLAUDE.md`, `AGENTS.md`, `CODE_STANDARDS.md`, `WORKFLOW.md`) is reported as `[RULES-CONFLICT]` and kept, and onboarding exits 1. Any other file is `[RULES-UNMANAGED]`. Ask the human, then `--rename-local` moves them to `dev/rules-local/`.
- **Index size**: the index adds one line per local rule to both root files. When either reaches 80 lines, onboarding prints `[RULES-WARN]`; verification fails at 100. Pass the warning on to the human and suggest merging related local rules (several small files on one topic become one file) rather than dropping them from the index. Nested folders don't help: every `.md` under `dev/rules-local/` is listed.
- **`scrumban-docs/` vs the project's `docs/`**: the Scrumban & agile ledger (`specs/`, `prd/`, `backlog/`, `sprints/`) lives in `scrumban-docs/`; the project's own `docs/` (including `docs/adr/`, notebooks, benchmarks) is never touched. A project onboarded earlier with a Scrumban ledger in `docs/specs/` prints `[LEGACY]` and keeps it (generated files point there). Ask the human, then `--migrate-legacy-docs` moves `docs/{specs,prd,backlog,sprints}` into `scrumban-docs/` with `git mv`; a `docs/specs/` without Scrumban markers (`scrumban.json`, `project-context.md`, `changes/`, `capabilities/`) is theirs and stays. Migrate on the base branch with no cards in flight: the move changes the code fingerprint, so existing gate receipts and approvals go stale.
- **`[RULES-REFS]`** lists files that still point at `dev/rules/<name>` for a rule that lives in `dev/rules-local/`. Those paths now reach the generated file, or nothing. Show the list to the human; onboarding does not rewrite them.

### Updating Installed Skills (Sync From the Source Repo)
The git-controlled Agent-Skills-VN repo is the source of truth. Installed copies in `.claude/skills/` and `.agents/skills/` are never edited by hand. Sync them after pulling a new library revision or after editing a skill in the library during a session:
```bash
# The source repo path is recorded in .claude/skills/.agent-skills-vn.json ("source_repo")
python <agent-skills-vn>/scripts/install_skills.py --sync --project-root . --dry-run   # preview
python <agent-skills-vn>/scripts/install_skills.py --sync --project-root .             # apply
python <agent-skills-vn>/scripts/install_skills.py --sync --project-root . --check     # exit 1 if out of date
```
- Sync updates changed skills, installs new ones and prunes skills deleted from the repo. It only touches skills listed in `<target>/.agent-skills-vn.json`; an unmanaged folder that matches the source is adopted, and any other folder is left alone.
- It reports `LOCAL-EDITS` or `CONFLICT` and skips the skill if an installed copy was changed. Port the change into the library, commit, then sync. Use `--force` only to discard the local copy.
- `CONFLICT` also means the project has its own skill with the same folder name (onboarding reports it as `[SKILLS-CONFLICT]` and never overwrites it). Ask the human before running `--rename-local`, which keeps theirs as `<name>-local` and lists the files that still name it; show them that list. `--undo-rename <name>-local` reverses it.
- If the agent's skill list does not pick up the changes, restart the session.

---

## Reference Library (Progressive Disclosure)

Load the specific reference manual, template, or script below based on your current onboarding phase:

| Reference / Asset / Script | Read or Run When... |
| :--- | :--- |
| [references/project-knowledge-synthesis.md](references/project-knowledge-synthesis.md) | Synthesizing `README.md`, manifest files (`pyproject.toml`, `package.json`, `pubspec.yaml`, `environment.yml`), and `.memsearch/memory/REPO_MAP.md` into deep project documentation in `dev/rules/CLAUDE.md` and `MEMORY.md`. |
| [references/karpathy-and-scrumban-rules.md](references/karpathy-and-scrumban-rules.md) | Baking Karpathy's 4 coding principles, absolute path rules, and the `agile-scrum-kanban` + `MemSearch` planning/task execution workflow into `AGENTS.md`, `dev/rules/AGENTS.md`, and `dev/rules/WORKFLOW.md`. |
| [references/multi-harness-and-memory-setup.md](references/multi-harness-and-memory-setup.md) | Configuring discovery paths across Claude Code, Google Antigravity, and JetBrains Air / Junie, setting `.gitignore` rules, or indexing `MEMORY.md`, `dev/rules/`, and `scrumban-docs/specs/` into MemSearch. |
| [assets/root-entrypoints-template.md](assets/root-entrypoints-template.md) | Needing the canonical blueprint for root `CLAUDE.md`, root `AGENTS.md`, and `scrumban-docs/specs/project-context.md`. |
| [assets/dev-rules-templates.md](assets/dev-rules-templates.md) | Needing the structural templates for `dev/rules/CLAUDE.md`, `dev/rules/AGENTS.md`, `dev/rules/CODE_STANDARDS.md`, and `dev/rules/WORKFLOW.md`. |
| [scripts/onboard_project.py](scripts/onboard_project.py) | Running repository detection (`--detect`), executing `fresh`/`preserve`/`backup`/`refresh-knowledge` onboarding, generating `REPO_MAP.md`, installing skills, or running the 9-point verification check (`--verify`). |

---

## Common Gotchas & Anti-Patterns

1. **Creating Legacy `dev/todo/`, `dev/tasks/`, or `dev/progress/` Folders**: Scattering work across ad-hoc todo markdown files duplicates and conflicts with our Spec-Driven Scrumban system. Always use `scrumban-docs/specs/` (`capabilities/`, `changes/<story-id>/tasks.md`, `archive/`) paired with `.memsearch/PROJECT.md` and `agile-scrum-kanban` skills.
2. **Leaving Unfilled Template Placeholders in `CLAUDE.md` or `dev/rules/`**: Generating boilerplate files with `[Insert Architecture Here]` forces every future agent session to waste thousands of tokens re-discovering the repo. Always extract real modules from `.memsearch/memory/REPO_MAP.md` and `README.md`.
3. **Bloating Root `CLAUDE.md` or `AGENTS.md` Over 100 Lines**: Root instruction files are injected into every turn across Claude Code, Antigravity, and JetBrains Air. Keep root `CLAUDE.md` and `AGENTS.md` under 80 lines as high-signal routers, and place deep architectural documentation in `dev/rules/*.md`.
4. **Installing Skills into Only One Harness Folder**: Installing skills only into `.claude/skills/` leaves Google Antigravity and JetBrains Air blind, and vice versa. Always populate both `.agents/skills/` and `.claude/skills/`.
5. **Forgetting to Index `dev/rules/` and `scrumban-docs/specs/` in MemSearch**: If MemSearch only indexes `MEMORY.md`, semantic queries (`memsearch search`) will miss baked domain rules in `dev/rules/CLAUDE.md` and living capability guardrails in `scrumban-docs/specs/capabilities/<domain>/learn/*.md`.

---

## Verification & Completion Checklist

Before declaring repository onboarding complete, verify all of the following:

- [ ] **Repository & Host Detected**: Ran `python <agent-skills-vn>/skills/agent-engineering/onboarding/scripts/onboard_project.py --target-root <repo> --detect` to classify state (`FRESH` vs. `EXISTING`) and inspect manifests.
- [ ] **Skill Categories Interactively Confirmed & Installed**: Selected skill categories are installed in both `.agents/skills/` (Antigravity & JetBrains Air) and `.claude/skills/` (Claude Code).
- [ ] **AST RepoMap Generated**: `.memsearch/memory/REPO_MAP.md` exists and contains structural AST summaries of the repository's source files.
- [ ] **Root Entrypoints & `dev/rules/` Baked**: Root `CLAUDE.md` and `AGENTS.md` (<80 lines each) and `dev/rules/{CLAUDE,AGENTS,CODE_STANDARDS,WORKFLOW}.md` contain concrete project architecture, pinned dependencies, Karpathy's 4 laws, and zero unfilled placeholders.
- [ ] **Scrumban Spec Ledger & MemSearch Initialized**: `scrumban-docs/specs/{project-context.md,capabilities,changes,archive}` and `.memsearch.toml`, `MEMORY.md`, `.memsearch/PROJECT.md`, and `.memsearch/USER.md` are created and configured.
- [ ] **Automated 9-Point Verification Passes (`100%`)**: `python <agent-skills-vn>/skills/agent-engineering/onboarding/scripts/onboard_project.py --target-root <repo> --verify` exits with code `0` and `9/9` checks passing (`--embedding <provider>` pins the expected provider; without it check 9 only rejects the silent `openai` fallback).
