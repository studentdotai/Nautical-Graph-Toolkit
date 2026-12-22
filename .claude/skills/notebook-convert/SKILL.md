---
name: notebook-convert
description: >-
  Converts Jupyter notebooks between .ipynb, percent-format .py and Markdown, strips
  outputs, and runs safe dev/ sandbox copies with normalized diffs and backed-up merges back
  to source. Use when converting notebooks, testing cell edits without polluting git
  history, diffing a sandbox against its source or merging validated changes. Do not use for
  architecture ADRs (use software-architecture-and-design) or authoring skills (use
  skill-architect).
---

# Jupyter Notebook Sandbox, Conversion & Sync

> [!IMPORTANT]
> **Critical Notebook Workflow Overrides**
> 1. **Never Edit Canonical Source Notebooks Directly During Experimentation**: Always copy or convert source `.ipynb` files into the git-ignored `dev/` sandbox first (`scripts/nb_convert.py`), validate changes there, inspect the diff with `--sync`, and merge back only after verification.
> 2. **Never Block Headless Agent Terminals on Interactive `input()` Prompts**: Always preview operations with `--check` first, and pass `--yes` (`-y`) when executing confirmed `--sync --merge` or `--cleanup` commands from an agent session.
> 3. **Strip Outputs When Converting for Code Review or LLM Context**: Always pass `--strip-outputs` when exporting notebooks to `.md` (or cleaning `.ipynb` copies) so multi-megabyte base64 plots and stale execution counts do not pollute context windows or diffs.
> 4. **Enforce Explicit Merge Direction & Pre-Merge Backups**: Never rely on ambiguous timestamp auto-detection in automated scripts; specify `--merge-direction dev-to-source` or `source-to-dev` explicitly and keep `--backup` enabled.

---

## When to Use & Scope Boundaries

Activate this skill whenever working with Jupyter notebooks (`.ipynb`), converting notebooks to `.py` scripts or `.md` documentation, comparing modified notebooks against canonical versions, or cleaning up temporary notebook sandboxes.

| Task or Need | Action / Delegate To |
| :--- | :--- |
| Copying `.ipynb` files to a `dev/` sandbox, converting `.ipynb` $\rightarrow$ `.py`/`.md`, stripping outputs, diffing (`--sync`), merging (`--merge`), or cleaning up (`--cleanup`) | **Stay in `notebook-convert`** |
| Designing system-wide Python/Django module boundaries, ADRs, or OpenAPI contracts | Delegate to `software-architecture-and-design` |
| Writing `pytest` unit/integration test suites for Python packages | Delegate to `tdd-and-test-engineering` |
| Root-cause debugging of Python runtime tracebacks or data corruption | Delegate to `systematic-debugging-and-rca` |
| Creating, auditing, or packaging Agent Skills (`SKILL.md`) | Delegate to `skill-architect` |

---

## Core Workflow

### Phase 1: Discover Canonical Notebooks & Verify `.gitignore` Hygiene
1. **List Available Notebooks**:
   Run `scripts/nb_convert.py --list` (and pass `--source-dir <path>` if notebooks live outside `docs/notebooks/` or `notebooks/`):
   ```bash
   python .agents/skills/notebook-convert/scripts/nb_convert.py --list
   ```
2. **Verify Sandbox `.gitignore` Coverage**:
   Confirm the target sandbox folder (default `docs/notebooks/dev/`) is listed in `.gitignore` so temporary `.ipynb`, `.py`, `.md`, and `.backups/` files are never committed to git.

---

### Phase 2: Select Target Format & Convert into Sandbox (`dev/`)
Match your operational goal to the conversion decision matrix below:

| Operational Goal (When A) | CLI Command / Flags (Do B) | Anti-Pattern (Never C) | Verification (Verify D) |
| :--- | :--- | :--- | :--- |
| Edit & execute cells in Jupyter with round-trip merge back to source | `--notebook-name "<pattern>"` (copies `.ipynb` to `dev/`) | Editing canonical source `.ipynb` in-place | `dev/<stem>.ipynb` created & logged in `NB_CHANGELOG.md` |
| Reset stale cell outputs & execution counts in `.ipynb` working copy | `--notebook-name "<pattern>" --strip-outputs` | Committing giant base64 output diffs | Code cells in `dev/<stem>.ipynb` have `"outputs": []` |
| Refactor Python code, run linters (`ruff`/`mypy`), or inspect code cells | `--notebook-name "<pattern>" --to-python` | Parsing raw `.ipynb` JSON strings manually | `dev/<stem>.py` generated with `# %%` cell markers |
| Summarize notebook in LLM context or generate documentation | `--notebook-name "<pattern>" --to-markdown --strip-outputs` | Reading raw `.ipynb` with embedded binary plots into context | `dev/<stem>.md` generated with clean ` ```python ` blocks |

```bash
# 1. Dry-run preview (non-blocking)
python .agents/skills/notebook-convert/scripts/nb_convert.py --check --notebook-name "postgis"

# 2. Convert matching notebooks to .ipynb, .py, or stripped .md in dev/
python .agents/skills/notebook-convert/scripts/nb_convert.py --notebook-name "postgis"
python .agents/skills/notebook-convert/scripts/nb_convert.py --notebook-name "postgis" --to-python
python .agents/skills/notebook-convert/scripts/nb_convert.py --all --to-markdown --strip-outputs
```

---

### Phase 3: Diff & Synchronize Changes (`--sync` & `--merge`)
After editing files in `dev/`, run conversion-normalized comparison (`--sync`) to inspect unified diffs before merging:

1. **Inspect Normalized Diffs**:
   ```bash
   python .agents/skills/notebook-convert/scripts/nb_convert.py --sync --notebook-name "postgis" --max-diff-lines 40
   ```
2. **Merge Validated Changes or Refresh Sandbox**:
   - **Promote validated `.ipynb` sandbox edits to canonical source** (automatically snapshots source to `dev/.backups/`):
     ```bash
     # Preview merge first
     python .agents/skills/notebook-convert/scripts/nb_convert.py \
       --sync --notebook-name "postgis" --merge --merge-direction dev-to-source --check

     # Execute merge non-interactively with backup
     python .agents/skills/notebook-convert/scripts/nb_convert.py \
       --sync --notebook-name "postgis" --merge --merge-direction dev-to-source --backup --yes
     ```
   - **Refresh `dev/` from updated canonical source** (discards sandbox edits and reconverts `.py`/`.md`):
     ```bash
     python .agents/skills/notebook-convert/scripts/nb_convert.py \
       --sync --notebook-name "postgis" --merge --merge-direction source-to-dev --yes
     ```
   - **Porting `.py` or `.md` Sandbox Edits**: Because `.py` and `.md` files lack `.ipynb` cell metadata/UUIDs, use the `--sync` unified diff to review exact code/prose modifications, apply them to the source `.ipynb`, and refresh `dev/`.

---

### Phase 4: Clean Up Sandbox Directory (`--cleanup`)
Once validated changes are merged back to canonical source notebooks, remove the temporary `dev/` directory:

```bash
# Preview files that will be deleted
python .agents/skills/notebook-convert/scripts/nb_convert.py --cleanup --check

# Remove dev/ sandbox non-interactively
python .agents/skills/notebook-convert/scripts/nb_convert.py --cleanup --yes
```

---

## Reference Library (Progressive Disclosure)

Load the specific reference guide or script below based on your current notebook workflow stage:

| Reference / Script | Read or Run When... |
| :--- | :--- |
| [references/conversion-and-format-workflows.md](references/conversion-and-format-workflows.md) | Selecting between `.ipynb`, `.py`, and `.md` formats, stripping outputs, configuring custom `--source-dir`/`--dev-dir` paths, or troubleshooting `nbconvert` vs. pure-Python JSON conversion. |
| [references/sync-diff-and-merge-safety.md](references/sync-diff-and-merge-safety.md) | Running conversion-normalized `--sync` diffs, resolving timestamp ties, restoring from `dev/.backups/`, or handling `.py`/`.md` manual merge workflows. |
| [scripts/nb_convert.py](scripts/nb_convert.py) | Executing cross-platform CLI operations (`--list`, `--check`, `--all`, `--notebook-name`, `--to-python`, `--to-markdown`, `--strip-outputs`, `--sync`, `--merge`, `--cleanup`). |
| [README.md](README.md) | Explaining the skill to a person: example output, status markers, and the `vn` plugin slash commands `/vn:nb-list`, `/vn:nb-check`, `/vn:nb-convert`, `/vn:nb-sync` and `/vn:nb-cleanup`, which wrap this script. |

---

## Common Gotchas & Anti-Patterns

1. **Running Interactive Commands Without `--yes` or `--check` in Agent Subshells**: Invoking `--cleanup` or `--sync --merge` without `--yes` in a headless agent terminal will either block on stdin or fail the non-TTY safety gate. Always run with `--check` first and pass `--yes` once confirmed.
2. **Expecting Automatic `dev-to-source` Overwrite From `.py` or `.md` Files**: Overwriting a `.ipynb` directly from a flat `.py` or `.md` file destroys cell metadata and kernel specs. Use `.ipynb` sandbox copies when you need automated `dev-to-source` merges, or use `--sync` diffs to port `.py`/`.md` changes cleanly.
3. **Feeding Unstripped `.ipynb` Files Directly Into LLM Context**: A single executed notebook with matplotlib/geospatial plots can exceed 100,000 tokens of base64 JSON strings. Convert with `--to-markdown --strip-outputs` first so the agent reads compact code and prose.
4. **Relying on `--merge-direction auto` After File Copy Operations**: File system copies or git checkouts can set identical `mtime` values on `source` and `dev`. Always pass `--merge-direction dev-to-source` or `source-to-dev` explicitly in automated workflows.
5. **Forgetting to Ignore the Sandbox Folder in Git**: Before running conversions in a new repository, verify `docs/notebooks/dev/` (or your custom `--dev-dir`) is present in `.gitignore`.
6. **Hardcoding `jupyter nbconvert` CLI Calls Without a Fallback**: Not every Python environment has the `jupyter` CLI binary installed. Always invoke `scripts/nb_convert.py`, which automatically falls back to its built-in pure-Python JSON v4 converter.

---

## Verification & Completion Checklist

Before declaring a notebook conversion, sync, or merge task complete, verify all of the following:

- [ ] **Sandbox Isolation Preserved**: Canonical source `.ipynb` files were not modified directly during untested experimentation, and `dev/` is ignored by git.
- [ ] **Dry-Run & Diff Reviewed**: `--check` and/or `--sync` output was inspected before executing any `--merge` or `--cleanup` operation.
- [ ] **Backup Snapshot Created on Merge**: Any `dev-to-source` merge created a backup in `dev/.backups/` (or git working tree was verified clean beforehand).
- [ ] **Audit Trail Updated or Sandbox Cleaned**: Operations were logged in `dev/NB_CHANGELOG.md`, and temporary `dev/` files were cleaned up with `--cleanup --yes` when the workflow finished.
