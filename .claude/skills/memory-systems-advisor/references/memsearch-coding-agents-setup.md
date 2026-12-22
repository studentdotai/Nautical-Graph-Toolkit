# MemSearch Setup & Operations Guide for Coding Agents

## Table of Contents
1. [Architecture: Markdown as Canonical Source of Truth](#1-architecture-markdown-as-canonical-source-of-truth)
2. [3-Layer Progressive Disclosure & Forked Recall](#2-3-layer-progressive-disclosure--forked-recall)
3. [Ingest, Chunking & Hybrid RRF Search Pipeline](#3-ingest-chunking--hybrid-rrf-search-pipeline)
4. [Deployment Option A: Milvus Lite (Embedded Local File)](#4-deployment-option-a-milvus-lite-embedded-local-file)
5. [Deployment Option B: Milvus Server & Zilliz Cloud](#5-deployment-option-b-milvus-server--zilliz-cloud)
6. [Embedding Providers: ONNX CPU vs. Ollama (`embeddinggemma-2:740m-q8_0`)](#6-embedding-providers-onnx-cpu-vs-ollama-embeddinggemma-2740m-q8_0)
7. [Coding Harness Integrations (Claude Code, Antigravity, Codex)](#7-coding-harness-integrations-claude-code-antigravity-codex)
8. [Advanced Memory Maintenance: Semantic `PROJECT.md` & `USER.md`](#8-advanced-memory-maintenance-semantic-projectmd--usermd)
9. [Zero Cold-Start AST RepoMap Generation (`REPO_MAP.md`)](#9-zero-cold-start-ast-repomap-generation-repo_mapmd)

---

## 1. Architecture: Markdown as Canonical Source of Truth

**MemSearch** ([`zilliztech/memsearch`](https://github.com/zilliztech/memsearch)) is a local-first semantic and lexical memory system engineered specifically for software engineering agents (Claude Code, Google Antigravity, OpenAI Codex, Cursor, OpenCode, and OpenClaw).

- **Vector Store as Derived Shadow Index**: Unlike opaque vector databases that lock memory inside binary blobs, MemSearch treats plain Markdown (`.md`) files as the single source of truth. If the Milvus database is deleted or corrupted, running `memsearch index` deterministically reconstructs the entire index from disk.
- **Standard Workspace Memory Layout (With Spec-Driven Scrumban Integration)**:
  ```text
  project-root/
  ├── MEMORY.md                              # Curated architectural decisions, conventions & invariants
  ├── .memsearch.toml                        # Project-scoped MemSearch configuration override
  ├── scrumban-docs/specs/
  │   ├── project-context.md                 # Global stack & security conventions
  │   ├── capabilities/<domain>/             # INDEXED BY MEMSEARCH: Production truth (spec.md) & guardrails (learn/*.md)
  │   ├── changes/<story-id>/                # EXCLUDED FROM MEMSEARCH: In-flight Kanban WIP sandboxes (read directly)
  │   └── archive/YYYY-MM-DD-<story-id>/     # EXCLUDED FROM MEMSEARCH: Historical completed deltas (avoid stale RAG hits)
  └── .memsearch/
      ├── PROJECT.md                         # Local/offline semantic project state (maintained by project_review)
      ├── USER.md                            # Local/offline developer preferences & style (maintained by user_profile)
      └── memory/
          ├── REPO_MAP.md                    # Pre-computed Aider-style AST structural skeleton (cold-start cure)
          ├── 2026-11-04.md                  # Append-only daily session summaries & debugging logs
          └── 2026-11-05.md                  # Includes HTML anchor comments to raw JSONL transcripts
  ```
- **Transcript Anchor Comments**: Daily log entries embed lightweight provenance anchors (`<!-- session:abc123 turn:14 transcript:~/.claude/projects/.../abc123.jsonl -->`) linking high-level summaries back to exact tool calls and diffs.

---

## 2. 3-Layer Progressive Disclosure & Forked Recall

Dumping raw conversation logs into a coding agent's primary context window degrades reasoning and exhausts token budgets. MemSearch enforces **3-Layer Progressive Disclosure**:

| Recall Layer | CLI / SDK Operation | Payload Returned | Token Cost | When to Invoke |
| :--- | :--- | :--- | :--- | :--- |
| **L1: Search** | `memsearch search "<query>" --top-k 5` | Compact chunk snippets ($\le 1500$ chars), file path, heading breadcrumb, RRF score, and `chunk_hash` | ~300–800 tokens | Initial lookup for past bugs, ADRs, config flags, or conventions |
| **L2: Expand** | `memsearch expand <chunk_hash>` | Full enclosing Markdown section, parent heading hierarchy, and surrounding context paragraphs | ~800–2,500 tokens | When L1 snippet hits the target topic but lacks complete code or anchor metadata |
| **L3: Transcript** | `memsearch transcript <jsonl_path> --turn <id>` | Verbatim interaction turns (exact shell commands, stack traces, file diffs) from the session log | ~1,500–4,000 tokens | When L2 contains a `<!-- transcript:... -->` anchor and exact historical diffs are required |

- **Forked Subagent Execution**: In Claude Code and Antigravity, always execute multi-hop L1 $\rightarrow$ L2 $\rightarrow$ L3 searches inside a **subagent** (`context: fork` or `invoke_subagent`) and return only the distilled answer to the main coding agent.

---

## 3. Ingest, Chunking & Hybrid RRF Search Pipeline

1. **Heading-Aware Chunking**:
   - Splits Markdown documents along `#` through `######` boundaries so every chunk retains its semantic section title.
   - Sections exceeding `max_chunk_size` (default: `1500` chars) fall back to paragraph-level splitting with `overlap_lines = 2`.
2. **SHA-256 Content-Addressable Deduplication**:
   - Each chunk ID is computed from `sha256(source : start_line : end_line : content_hash : embedding_model)`.
   - Unchanged chunks are skipped during `memsearch index` and `memsearch watch`, resulting in **zero redundant embedding cost**.
3. **Hybrid Retrieval (Dense + BM25 Sparse + RRF)**:
   - **Dense Vector Search**: Captures conceptual and architectural similarity.
   - **BM25 Sparse Full-Text Search**: Built natively in Milvus to match exact identifiers (`HttpInterceptorFn`, `EPERM`, `REDIS_TTL_SECONDS`, CVE numbers).
   - **Reciprocal Rank Fusion (RRF, $k=60$)**: Combines dense and sparse rankings without brittle score normalization.
   - **Optional Cross-Encoder Reranking**: Evaluates $3 \times \text{top\_k}$ candidates when `reranker.model` is configured.

---

## 4. Deployment Option A: Milvus Lite (Embedded Local File)

**Milvus Lite** runs in-process inside Python and stores all vectors, BM25 sparse indices, and metadata in a single local file (`~/.memsearch/milvus.db`). It requires **zero Docker containers** and **zero background daemons**.

### Installation (global; required for Ollama)
```bash
# Recommended: isolated CLI installation via uv (puts `memsearch` on PATH at ~/.local/bin)
uv tool install "memsearch[onnx]"      # local ONNX CPU embeddings
uv tool install "memsearch[ollama]"    # Ollama embeddings (REPLACES the [onnx] extra)

# Or inside a project virtual environment
pip install "memsearch[onnx]"
```
> The Claude Code plugin falls back to `uvx --from "memsearch[onnx]"` when `memsearch` is not on `PATH`. That build has **no Ollama support**, so Ollama users must install globally. State is per user: `~/.memsearch/config.toml` (provider, Milvus URI) and one shared `~/.memsearch/milvus.db` for all projects.

### Project vs. global config
The project `.memsearch.toml` only honors `embedding.batch_size`, `chunking.*`, `indexing.*`, `watch.debounce_ms` and `milvus.collection`. **Everything else is silently ignored** there (including `embedding.provider|model`, `milvus.uri|token`, `[reranker]`, `[plugins.*]`). Set those with `memsearch config set` (global) and confirm with `memsearch config get embedding`. Do **not** set `milvus.collection`: it overrides the plugin's per-project `ms_<name>_<hash>`.

### CLI Initialization & Indexing
```bash
# Configure local Milvus Lite path (default)
memsearch config set milvus.uri "~/.memsearch/milvus.db"

# Index project memory and documentation folders into THIS project's collection
# (get the name from `configure_memory.py --diagnose`; omit -c and you pollute the shared default collection)
COLL=ms_<name>_<hash>
memsearch index ./MEMORY.md ./.memsearch/memory ./docs -c "$COLL"

# Run a hybrid search query
memsearch search "zero-downtime PostgreSQL migration lock timeout" --top-k 5 -c "$COLL"

# Start background file watcher (auto-indexes on save with 1500ms debounce)
memsearch watch ./MEMORY.md ./.memsearch/memory ./docs -c "$COLL"
```

### Collection naming & Honcho linkage
One shared Milvus Lite file, one collection per project: `ms_<sanitized_basename>_<sha256(abs git-root path)[:8]>` (Claude Code plugin, `scripts/derive-collection.sh`). Use that same string as the **Honcho session ID** for the project. The hash is path-specific, so another clone, worktree or machine gets a different collection; Markdown is the shared truth and the index is rebuildable.

### Python Async SDK Usage (Milvus Lite)
```python
import asyncio
from memsearch import MemSearch

async def query_local_memory() -> None:
    mem = MemSearch(
        paths=["./MEMORY.md", "./.memsearch/memory", "./docs"],
        milvus_uri="~/.memsearch/milvus.db",
        embedding_provider="onnx",  # Uses local gpahal/bge-m3-onnx-int8
    )
    try:
        await mem.index()
        hits = await mem.search("CSRF token refresh interceptor", top_k=3)
        for hit in hits:
            print(f"[{hit['score']:.4f}] {hit['source']} ({hit['heading']}) -> hash={hit['chunk_hash']}")
            print(hit["content"])
    finally:
        mem.close()

if __name__ == "__main__":
    asyncio.run(query_local_memory())
```

> [!WARNING]
> **Windows & WSL2 Note for Milvus Lite**: `milvus-lite` relies on POSIX-compatible file locking. On Windows, run Milvus Lite inside **WSL2** or connect native Windows Python agents to a local **Milvus Standalone Docker container** (`http://localhost:19530`).

---

## 5. Deployment Option B: Milvus Server & Zilliz Cloud

Use **Milvus Server** (Docker Compose) or **Zilliz Cloud** when:
- Multiple concurrent agent processes or subagents read/write memory simultaneously (avoiding single-file lock contention).
- A team shares a centralized repository knowledge base across workstations or CI runners.
- Running natively on Windows outside WSL2.

### Starting Milvus Standalone via Docker Compose
Use the bundled template in [`assets/docker-compose-memory-stacks.yml`](../assets/docker-compose-memory-stacks.yml) (or generate `docker-compose.milvus.yml` via `scripts/configure_memory.py`):

```bash
# Start etcd, MinIO, and Milvus v2.5.0 Standalone on port 19530
docker compose -f docker-compose.milvus.yml up -d

# Verify health endpoint
curl -f http://localhost:9091/healthz
```

### Pointing MemSearch to Milvus Server or Zilliz Cloud
```bash
# Option 1: Local or LAN Milvus Standalone Server
memsearch config set milvus.uri "http://localhost:19530"
memsearch config set milvus.token ""

# Option 2: Managed Zilliz Cloud Cluster
memsearch config set milvus.uri "https://in03-xxxxxxxx.api.gcp-us-west1.zillizcloud.com"
memsearch config set milvus.token "db_admin:your_zilliz_api_key"
```

---

## 6. Embedding Providers: ONNX CPU vs. Ollama (`embeddinggemma-2:740m-q8_0`)

MemSearch supports pluggable embedding backends. Choose based on available hardware and privacy requirements:

| Provider Option | Config (`provider` / `model`) | Hardware Target | Footprint & Speed | Best For |
| :--- | :--- | :--- | :--- | :--- |
| **Default ONNX (CPU)** | `provider = "onnx"`<br>`model = ""` (`gpahal/bge-m3-onnx-int8`) | Any CPU (zero daemon) | ~558 MB disk, Int8 quantized | Air-gapped laptops, CI pipelines, zero-setup default |
| **Ollama Local GPU/Metal** | `provider = "ollama"`<br>`model = "embeddinggemma-2:740m-q8_0"` | NVIDIA CUDA, AMD ROCm, Apple Metal | ~800 MB VRAM (`740M` params, `q8_0` quant) | Workstations with local GPU/Unified Memory seeking higher semantic precision |
| **Cloud API** | `provider = "openai"` / `"google"` / `"voyage"` | Remote HTTPS API | Zero local RAM; requires API key | Thin clients without local GPU or disk budget |

### Configuring Ollama with `embeddinggemma-2:740m-q8_0`

1. **Pull and Verify the Model in Ollama**:
   ```bash
   ollama pull embeddinggemma-2:740m-q8_0

   # Smoke-test the local Ollama embeddings endpoint
   curl -s http://localhost:11434/api/embeddings -d '{
     "model": "embeddinggemma-2:740m-q8_0",
     "prompt": "Django QuerySet select_related optimization"
   }'
   ```
2. **Update MemSearch Configuration (global; the project `.memsearch.toml` ignores these keys)**:
   ```bash
   uv tool install "memsearch[ollama]"
   memsearch config set embedding.provider "ollama"
   memsearch config set embedding.model "embeddinggemma-2:740m-q8_0"
   memsearch config set embedding.batch_size 16
   ```
3. **Rebuild the Index after Changing Embedding Models**:
   > [!IMPORTANT]
   > Switching embedding models changes vector dimensionality and distribution. Drop **this project's** collection (`memsearch reset -c <collection> --yes`) and re-run `memsearch index <paths> -c <collection>` when migrating between `bge-m3-onnx-int8` and `embeddinggemma-2:740m-q8_0`. Never delete the shared `~/.memsearch/milvus.db`.
4. **Verify memsearch actually resolves it** (run from the project directory):
   ```bash
   memsearch config get embedding   # must show provider 'ollama', not 'openai'
   ```

---

## 7. Coding Harness Integrations (Claude Code, Antigravity, Codex)

### Claude Code Plugin & Lifecycle Hooks
Install the official plugin to automate session journaling and recall:
```bash
/plugin marketplace add zilliztech/memsearch
/plugin install memsearch
```
- **`SessionStart` Hook**: Verifies Milvus connectivity and embedding provider availability.
- **`UserPromptSubmit` Hook**: Injects lightweight L1 recall hints when user prompts reference prior architectural decisions.
- **`Stop` Hook**: Summarizes the completed session transcript into `.memsearch/memory/YYYY-MM-DD.md` and triggers incremental indexing.
- **`/memory-recall` Skill**: Runs L1 $\rightarrow$ L2 $\rightarrow$ L3 progressive retrieval in a forked subagent.

### Google Antigravity & OpenAI Codex Integration
For Antigravity and Codex workspaces:
1. Generate `.memsearch.toml` and `MEMORY.md` in the repository root using `scripts/configure_memory.py`.
2. Run `memsearch watch ./MEMORY.md ./.memsearch/memory ./docs` as a background daemon task or pre-commit hook.
3. Instruct subagents to query `memsearch search "<topic>" --top-k 5` before modifying core architecture modules, and append post-task root-cause findings to `.memsearch/memory/YYYY-MM-DD.md`.

---

## 8. Advanced Memory Maintenance: Semantic `PROJECT.md` & `USER.md`

Beyond episodic daily logs (`.memsearch/memory/YYYY-MM-DD.md`), MemSearch features an **Advanced Memory Maintenance** pipeline that continuously synthesizes high-level **Semantic Memory** into two structured files:

| Memory File | Configuration Key | Purpose & Contents | Update Trigger |
| :--- | :--- | :--- | :--- |
| **`PROJECT.md`** | `plugins.<agent>.project_review` | Project state snapshot: active feature branches, completed milestones, architecture decisions (ADRs), ongoing risks, and immediate next steps. | Background post-session run when daily logs change and review interval has elapsed. |
| **`USER.md`** | `plugins.<agent>.user_profile` | User model snapshot: developer working habits, preferred frameworks/patterns, testing styles, communication verbosity, and tool preferences. | Background post-session run when user behavioral shifts or new preferences are observed. |

> [!NOTE]
> Advanced Memory Maintenance is **disabled by default** to minimize background LLM token consumption. It should be explicitly enabled when an agent needs persistent project alignment and cross-session developer personalization.

### Configuration (GLOBAL `~/.memsearch/config.toml` only)

The `[plugins.*]` sections are **not** in the project-file allowlist: placed in `.memsearch.toml` they are silently ignored and maintenance stays disabled. Enable them globally (this affects **every** project on the machine). The key names are `min_interval_hours` and `output_file`; there is no inline `instructions` key (custom prompts are files referenced from `[prompts]`).

```bash
memsearch config set plugins.claude-code.project_review.enabled true
memsearch config set plugins.claude-code.project_review.min_interval_hours 12
memsearch config set plugins.claude-code.user_profile.enabled true
memsearch config set plugins.claude-code.user_profile.min_interval_hours 24
# `configure_memory.py --apply-global --global-maintenance` runs the same commands.
```

Resulting `~/.memsearch/config.toml` (defaults: `provider = "native"`, `output_file = ".memsearch/PROJECT.md"` / `".memsearch/USER.md"`, `input_dir = ".memsearch/memory"`):

```toml
[plugins.claude-code.project_review]
enabled = true
min_interval_hours = 12             # Minimum hours between maintenance passes

[plugins.claude-code.user_profile]
enabled = true
min_interval_hours = 24
```

Verify: `memsearch config list --resolved` must show `enabled = true` under both sections.

### Operational Lifecycle & State Tracking (`.maintenance-state.json`)

1. **Change-Aware Execution Gate**:
   - Maintenance runs asynchronously after session completion.
   - It executes **only** if the underlying daily journal files have changed *and* the configured `min_interval_hours` threshold has elapsed since the last run.
2. **State & Error Persistence**:
   - Execution timestamps, processed content hashes, and status are tracked in `.memsearch/.maintenance-state.json`:
     ```json
     {
       "project_review": {
         "last_run": "2026-11-05T12:00:00Z",
         "last_status": "success",
         "processed_hash": "a1b2c3d4..."
       },
       "user_profile": {
         "last_run": "2026-11-05T12:00:00Z",
         "last_status": "success"
       }
     }
     ```
   - If an API or network error occurs, MemSearch logs `last_error` inside `.maintenance-state.json` without advancing the processed hash, ensuring a clean, safe retry on the next session.
3. **Natural Language Agent Activation**:
   - In Claude Code or Antigravity, users can enable maintenance via natural language:
     > *"Enable MemSearch's PROJECT.md and USER.md maintenance"*
   - The agent invokes MemSearch's internal `memory-config` skill to update the config blocks automatically.
4. **Procedural Memory Tier (`.memsearch/skill-candidates/`)**:
   - In addition to `PROJECT.md` and `USER.md`, MemSearch's maintenance engine identifies workflows repeated across 3+ daily logs and distills them into draft agent skills stored in `.memsearch/skill-candidates/` for developer review.

---

## 9. Zero Cold-Start AST RepoMap Generation (`REPO_MAP.md`)

### Why Coding Agents Suffer Cold-Start Blindness
When MemSearch is newly initialized in an existing codebase, `.memsearch/memory/` contains zero session logs. An agent attempting its first task must burn dozens of `grep` and `read_file` tool calls simply to discover where classes, services, decorators, and endpoints live.

### The Aider-Style `grep-ast` + MemSearch Pipeline
By pre-generating an AST structural skeleton into `.memsearch/memory/REPO_MAP.md` using `grep_ast.TreeContext` and `tree-sitter-language-pack`, every source file is rendered under its own Markdown `## \`path/to/file.py\`` heading. Because MemSearch's chunker splits on Markdown headings, each file's class/method hierarchy becomes an independently indexed hybrid **Dense + BM25 Sparse** chunk in Milvus.

1. **Install AST Parsing Dependencies**:
   ```bash
   pip install grep-ast tree-sitter-language-pack
   ```
2. **Generate `.memsearch/memory/REPO_MAP.md`**:
   Run the bundled [`scripts/generate_repomap.py`](../scripts/generate_repomap.py) script (or execute via `uv run`):
   ```bash
   # Generate AST RepoMap for Python files (default)
   python .agents/skills/memory-systems-advisor/scripts/generate_repomap.py

   # Or across a full-stack Python + TypeScript + Dart repository
   python .agents/skills/memory-systems-advisor/scripts/generate_repomap.py \
     --root . --extensions .py,.ts,.dart \
     --output .memsearch/memory/REPO_MAP.md
   ```
3. **Standalone Reference Implementation (`generate_repomap.py`)**:
   ```python
   #!/usr/bin/env python3
   """Generates an Aider-style AST RepoMap using grep_ast.TreeContext for MemSearch indexing."""
   import subprocess
   from pathlib import Path
   from grep_ast import TreeContext

   OUTPUT_MD = Path(".memsearch/memory/REPO_MAP.md")

   def get_tracked_files():
       res = subprocess.run(["git", "ls-files", "*.py"], capture_output=True, text=True, check=True)
       return [Path(f) for f in res.stdout.splitlines() if Path(f).exists()]

   def build_ast_repomap():
       lines_out = ["# Repository AST Structural Map\n"]

       for fpath in get_tracked_files():
           code = fpath.read_text(encoding="utf-8", errors="ignore")
           if not code.strip():
               continue

           # Find lines with definitions/attributes of interest (or use tree-sitter tags)
           lines_of_interest = [
               i for i, line in enumerate(code.splitlines())
               if any(line.lstrip().startswith(k) for k in ("class ", "def ", "async def ", "@"))
           ]
           if not lines_of_interest:
               continue

           tc = TreeContext(
               str(fpath),
               code,
               color=False,
               line_number=False,
               child_context=False,
               last_line=False,
               margin=0,
               mark_lois=False,
               loi_pad=0,
           )
           tc.add_lines_of_interest(lines_of_interest)
           tc.add_context()
           rendered_tree = tc.format()

           lines_out.append(f"## `{fpath}`\n```python\n{rendered_tree}```\n")

       OUTPUT_MD.parent.mkdir(parents=True, exist_ok=True)
       OUTPUT_MD.write_text("\n".join(lines_out), encoding="utf-8")

   if __name__ == "__main__":
       build_ast_repomap()
   ```
4. **Index into MemSearch**:
   ```bash
   memsearch index ./MEMORY.md ./.memsearch/memory ./docs
   ```
   Now, even on Session #1, a query like `memsearch search "User authentication service class methods"` immediately returns the exact file path and AST class/method signatures in `<10ms`.


