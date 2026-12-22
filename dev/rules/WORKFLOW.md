# Development Workflow (`dev/rules/WORKFLOW.md`)

> **Project-local rules take precedence over this file:** `/dev/rules-local/WORKFLOW.md`

Environment setup, daily Scrumban + MemSearch execution cycle, testing tiers, and git workflow for **Nautical Graph Toolkit**.

## 1. Environment Setup

```bash
pip install uv
```

## 2. Daily Scrumban + Loosely Coupled Dual-Memory Workflow

### Step 1: Session Start (`Recall` — 100% Local / Offline)
```bash
# Check active Iteration Goal, milestones, and developer preferences
cat .memsearch/PROJECT.md

# Check active Kanban story sandboxes, WIP caps, and Work Item Age
python .agents/skills/kanban-and-scrumban-flow/scripts/scrumban_spec.py status

# Search local hybrid RAG memory for relevant domain guardrails
COLL="$(python .agents/skills/memory-systems-advisor/scripts/configure_memory.py --collection)" && memsearch search "<feature or module>" -c "$COLL"
```

### Step 2: Planning & Story Sandbox Creation (`Propose`)
- For new features or initiatives, frame the JTBD and Lean PRD using `product-discovery-and-prd`.
- Slice into vertical INVEST stories with 4-Quadrant Gherkin ACs using `backlog-and-user-stories`.
- When pulling a story into `Ready`, scaffold `scrumban-docs/specs/changes/<story-id>/`:
```bash
python .agents/skills/kanban-and-scrumban-flow/scripts/scrumban_spec.py propose <story-id> --capability <domain>
```

### Step 3: Iterative Development & TDD (`Apply & Verify`)
- Work sequentially through the `<= 1-day` checklist items in `scrumban-docs/specs/changes/<story-id>/tasks.md`.
- Follow Karpathy's 4 laws (Think Before Coding, Simplicity First, Surgical Changes, Goal-Driven Execution).
- Run fast unit tests, linters, and spec gate checks continuously:
```bash
pytest
ruff check
python .agents/skills/kanban-and-scrumban-flow/scripts/scrumban_spec.py verify-gate <story-id>
```

### Step 4: Completion, Spec Merge & Out-of-Band Sync (`Archive & Learn`)
1. Run the full test suite:
   ```bash
   pytest -v
   ```
2. If any tricky bug or rework occurred, record an Issue-Solution note in `scrumban-docs/specs/capabilities/<domain>/learn/<issue>.md` and add a 1-line guardrail link to `spec.md`.
3. Deterministically merge `ADDED / MODIFIED / REMOVED` requirements into `scrumban-docs/specs/capabilities/<domain>/spec.md`, move the change folder to `scrumban-docs/specs/archive/`, and queue `.memsearch/.honcho-sync-state.json`:
   ```bash
   python .agents/skills/kanban-and-scrumban-flow/scripts/scrumban_spec.py archive <story-id>
   ```
4. Refresh the AST RepoMap and local MemSearch index (excluding `changes/` and `archive/`):
   ```bash
   python .agents/skills/onboarding/scripts/onboard_project.py --target-root . --mode refresh-knowledge
   COLL="$(python .agents/skills/memory-systems-advisor/scripts/configure_memory.py --collection)" && memsearch index ./MEMORY.md ./.memsearch/memory ./dev/rules ./dev/rules-local ./scrumban-docs/specs/capabilities -c "$COLL"
   ```
5. Out-of-Band Honcho Sync (invoked via Hooks, Cron, or explicit User Request; fail-open offline):
   ```bash
   COLL="$(python .agents/skills/memory-systems-advisor/scripts/configure_memory.py --collection)" && python .agents/skills/kanban-and-scrumban-flow/scripts/sync_scrumban_honcho.py --trigger manual --session-id "$COLL"
   ```
