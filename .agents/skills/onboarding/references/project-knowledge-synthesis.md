# Project Knowledge Synthesis Pipeline (`README.md` + Manifests + AST `REPO_MAP.md`)

## Table of Contents
1. [Why Bake Project Knowledge Instead of Relying on Cold-Start Discovery](#1-why-bake-project-knowledge-instead-of-relying-on-cold-start-discovery)
2. [Three-Source Extraction Architecture](#2-three-source-extraction-architecture)
3. [Step 1: Extracting Identity, Stack & Commands from Manifests & `README.md`](#3-step-1-extracting-identity-stack--commands-from-manifests--readmemd)
4. [Step 2: Synthesizing Architecture Layers from `.memsearch/memory/REPO_MAP.md`](#4-step-2-synthesizing-architecture-layers-from-memsearchmemoryrepo_mapmd)
5. [Step 3: Baking `dev/rules/CLAUDE.md` (Deep Project Knowledge)](#5-step-3-baking-devrulesclaudemd-deep-project-knowledge)
6. [Step 4: Refreshing Knowledge When the Codebase Evolves (`refresh-knowledge`)](#6-step-4-refreshing-knowledge-when-the-codebase-evolves-refresh-knowledge)

---

## 1. Why Bake Project Knowledge Instead of Relying on Cold-Start Discovery

When an AI coding agent (Claude Code, Google Antigravity, or JetBrains Air) starts a session in an unconfigured repository, it spends 10–25 tool calls running `ls`, `find`, `grep`, and reading `README.md` and `pyproject.toml` just to figure out what the project does, which dependency versions are pinned, and how tests are structured. Worse, if critical constraints (such as `GDAL==3.10.3` or Conda `sqlite` RTREE requirements in Nautical Graph Toolkit) are buried in build scripts, the agent hallucinates incompatible APIs.

Baking project knowledge solves this permanently by separating:
- **Fast Startup Routers (`CLAUDE.md` & `AGENTS.md` at repo root, `< 80 lines`)**: Loaded automatically on every turn; gives the agent immediate project identity, stack constraints, Karpathy behavioral laws, quick commands, and pointers to deep docs.
- **Deep Technical Reference (`dev/rules/CLAUDE.md`, `CODE_STANDARDS.md`, `WORKFLOW.md`)**: Loaded on demand and indexed into **MemSearch** alongside `.memsearch/memory/REPO_MAP.md`.

---

## 2. Three-Source Extraction Architecture

Never invent or leave generic placeholders when onboarding an existing repository. Synthesize `CLAUDE.md` and `dev/rules/CLAUDE.md` from three deterministic sources:

| Source | Files Inspected | Extracted Knowledge | Target Destination |
| :--- | :--- | :--- | :--- |
| **1. Project Narrative & Docs** | `README.md`, `CONTRIBUTING.md`, `docs/**/*.md` | Product purpose, domain terminology, benchmark tables, quickstart commands, environment setup | Root `CLAUDE.md`, `dev/rules/CLAUDE.md`, `.memsearch/PROJECT.md` |
| **2. Build & Dependency Manifests** | `pyproject.toml`, `environment.yml`, `requirements.in`/`txt`, `package.json`, `pubspec.yaml`, `Cargo.toml`, `go.mod`, `docker-compose.yml` | Language version constraints, pinned libraries (`==`), database/cache services, test & lint runners | `dev/rules/CLAUDE.md` (*Key Dependencies*), `dev/rules/CODE_STANDARDS.md`, `dev/rules/WORKFLOW.md` |
| **3. AST Structural Skeleton** | `.memsearch/memory/REPO_MAP.md` (generated via `generate_repomap.py`) | Actual package/directory hierarchy, core classes, public methods, decorators, and test suites (`unit` vs. `integration`) | `dev/rules/CLAUDE.md` (*Core Architecture* & *Testing Structure*) |

---

## 3. Step 1: Extracting Identity, Stack & Commands from Manifests & `README.md`

When `onboard_project.py` scans a repository, it extracts structured metadata that the agent refines into human- and agent-readable sections:

### 3.1 Dependency & Constraint Classification
Always separate **Critical Pinned Dependencies** (exact `==` pins, native C/C++/Rust extensions, or Conda system packages) from **Core Library Dependencies**:

```markdown
## Key Dependencies & Versions

### Critical Pinned Constraints
- **Python 3.11+** (required runtime)
- **GDAL==3.10.3** (EXACT version pinned — breaking API changes in other versions)
- **sqlite** (Conda package providing R-Tree spatial indexing for GeoPackage)

### Core Stack Libraries
- **Backend / Core**: Django 5.1+, GeoPandas 1.1+, SQLAlchemy 2.0+, Pydantic 2.11+
- **Frontend / Mobile**: Angular 19+ (Signals), Bootstrap 5.3+, Flutter 3.27+ (Riverpod)
- **Testing & Quality**: pytest, pytest-cov, ruff, Playwright
```

### 3.2 Extracting Verified Commands
Scan `README.md` fenced code blocks (` ```bash `, ` ```sh `) and manifest script sections (`[project.scripts]`, `package.json -> scripts`, `Makefile`) to populate exact commands for:
1. **Environment Setup / Dependency Install** (e.g., `uv pip install -r requirements.txt`, `mamba env update -f environment.yml`, `npm ci`, `flutter pub get`).
2. **Fast Unit Tests** (e.g., `pytest tests/core/`, `npm test`, `flutter test`).
3. **Slow / Integration Tests** (e.g., `pytest -v tests/core_integ/`, `npx playwright test`).
4. **Linting & Formatting** (e.g., `ruff check`, `ruff format`, `ng lint`, `dart analyze`).

---

## 4. Step 2: Synthesizing Architecture Layers from `.memsearch/memory/REPO_MAP.md`

After `onboard_project.py` runs `generate_repomap.py` to produce `.memsearch/memory/REPO_MAP.md`, inspect the headings (`## path/to/file.py`) and AST class/function signatures to group the codebase into logical architectural layers:

### Layer Synthesis Protocol
1. **Group by Top-Level Source Package**: Identify the primary source roots (`src/<pkg>/`, `apps/`, `lib/`, `web/src/app/`).
2. **Summarize the Top 3–8 Core Classes or Modules per Layer**: For each subpackage (e.g., `core/`, `utils/`, `api/`, `services/`, `data/`), list the principal classes/functions and their 1-line responsibility.
3. **Map Data & Configuration Locations**: Identify where reference data (`data/`, `fixtures/`), configuration files (`*.yml`, `.env.example`), and interactive notebooks (`docs/notebooks/`) live.
4. **Map Testing Tiers**: Distinguish fast unit test directories (mocked external I/O) from integration/E2E test directories (requiring live DBs, Docker containers, or real dataset fixtures).

---

## 5. Step 3: Baking `dev/rules/CLAUDE.md` (Deep Project Knowledge)

`dev/rules/CLAUDE.md` is the comprehensive **WHAT** manual of the repository (modeled on the Nautical Graph Toolkit architecture guide). It must include these 9 canonical sections:

1. **File Purpose & Navigation**: Explains that `dev/rules/CLAUDE.md` holds project-specific technical knowledge (*WHAT*), while `dev/rules/AGENTS.md` governs operational behavior (*HOW/WHEN*) and `scrumban-docs/specs/` holds living capability specs and active Kanban story tasks.
2. **Project Identity**: Organization/author, product name, version, purpose summary, license, and runtime requirements.
3. **Documentation & API Accuracy**: Rules for verifying external/pinned libraries (e.g., Context7 MCP or official SDK docs) rather than guessing outdated pre-training APIs.
4. **Core Architecture**: Layer-by-layer breakdown of packages, key classes, and responsibilities synthesized from `.memsearch/memory/REPO_MAP.md` and `README.md`.
5. **Key Dependencies & Versions**: Critical pinned dependencies (`==`) and grouped ecosystem libraries.
6. **Domain Knowledge & Terminology**: Domain-specific concepts, units, coordinate systems, tenant isolation rules, or file formats.
7. **Database / Storage / Backend Patterns**: Supported backends (e.g., PostgreSQL/PostGIS, SQLite/GeoPackage, Redis), connection environment variables, and performance tradeoffs.
8. **Data Locations & Testing Structure**: Paths to reference data, test fixtures, fast unit tests vs. integration tests, and verified code examples.
9. **Cross-References**: Direct links to `/dev/rules/AGENTS.md`, `/dev/rules/CODE_STANDARDS.md`, `/dev/rules/WORKFLOW.md`, `/scrumban-docs/specs/project-context.md`, `/MEMORY.md`, and `/.memsearch/memory/REPO_MAP.md`.

---

## 6. Step 4: Refreshing Knowledge When the Codebase Evolves (`refresh-knowledge`)

When a repository adds new modules, migrates dependencies, or completes a major milestone, run `refresh-knowledge` mode:

```bash
python .agents/skills/onboarding/scripts/onboard_project.py \
  --target-root . --mode refresh-knowledge
```

### What `refresh-knowledge` Does Safely
1. **Regenerates `.memsearch/memory/REPO_MAP.md`**: Re-runs `generate_repomap.py` across all tracked source files so newly added classes, methods, and endpoints appear in the AST map.
2. **Emits Updated Metadata Snapshot**: Writes `.memsearch/extracted_repo_facts.json` summarizing current manifest dependencies, directory structure, and `README.md` headings.
3. **Preserves Hand-Curated Files**: Never overwrites `MEMORY.md`, `scrumban-docs/specs/capabilities/`, or custom rules in `dev/rules/`. Instead, the agent inspects the diff between the new `REPO_MAP.md` / manifest snapshot and surgically updates the architecture and dependency sections of `dev/rules/CLAUDE.md` and `.memsearch/PROJECT.md`.
4. **Re-Indexes MemSearch**: Runs `memsearch index ./MEMORY.md ./.memsearch/memory ./dev/rules ./dev/rules-local ./scrumban-docs/specs/capabilities -c <collection>` (collection = `configure_memory.py --collection`) so hybrid RAG reflects the updated codebase and production capabilities immediately.
