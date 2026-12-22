# Conversion & Format Workflows (`notebook-convert`)

## Table of Contents
- [1. Sandbox Isolation Architecture (`source/` vs. `dev/`)](#1-sandbox-isolation-architecture-source-vs-dev)
- [2. Format Selection Decision Matrix (`.ipynb`, `.py`, `.md`)](#2-format-selection-decision-matrix-ipynb-py-md)
- [3. Dual-Engine Conversion Pipeline (`nbconvert` + Pure-Python JSON v4)](#3-dual-engine-conversion-pipeline-nbconvert--pure-python-json-v4)
- [4. Stripping Cell Outputs & Execution Counts (`--strip-outputs`)](#4-stripping-cell-outputs--execution-counts---strip-outputs)
- [5. CLI Invocation Recipes & Custom Directory Overrides](#5-cli-invocation-recipes--custom-directory-overrides)
- [6. Troubleshooting Conversion Failures](#6-troubleshooting-conversion-failures)

---

## 1. Sandbox Isolation Architecture (`source/` vs. `dev/`)

Editing canonical git-tracked Jupyter notebooks (`.ipynb`) in-place creates noisy JSON diffs, accidental cell output commits, and broken execution states. `notebook-convert` enforces a two-tier directory isolation pattern:

```text
<project-root>/
└── docs/notebooks/                          # Canonical source (git-tracked)
    ├── graph_PostGIS_v2.ipynb
    ├── graph_weighted_directed_PostGIS_v2.ipynb
    └── dev/                                 # Ephemeral sandbox (MUST be in .gitignore)
        ├── README.md                        # Auto-generated sandbox rules
        ├── NB_CHANGELOG.md                  # Timestamped audit log of conversions & merges
        ├── .backups/                        # Pre-merge timestamped snapshots (*.bak.*.ipynb)
        └── *.ipynb | *.py | *.md            # Working sandbox files
```

### Auto-Detection & Directory Overrides
`scripts/nb_convert.py` resolves notebook directories deterministically across Windows, macOS, and Linux:
1. Checks explicit `--source-dir <path>` and `--dev-dir <path>` CLI flags first.
2. Checks `<project-root>/docs/notebooks/` (default convention).
3. Falls back to `<project-root>/notebooks/` if `docs/notebooks/` does not exist.

---

## 2. Format Selection Decision Matrix (`.ipynb`, `.py`, `.md`)

Choose the target conversion format based on how you or the user will edit, inspect, or review the notebook:

| Task / Goal (When A) | Target Format & Flag (Do B) | Anti-Pattern (Never C) | Verification Check (Verify D) |
| :--- | :--- | :--- | :--- |
| Interactive cell execution in JupyterLab / VS Code with full round-trip merge back to source | **`.ipynb` Copy** (default, no format flag) | Editing canonical `docs/notebooks/*.ipynb` directly before validating | `dev/<stem>.ipynb` exists and `--sync --merge` supports direct `dev-to-source` copy |
| Refactoring Python logic, running `ruff`/`mypy`, or AI agent code editing without JSON escaping | **`.py` Percent Script** (`--to-python`) | Manually editing raw `"source": ["line1\n"]` JSON arrays in a text editor | `dev/<stem>.py` contains `# %%` cell markers and passes `python -m py_compile` |
| LLM context ingestion, documentation review, or prose/markdown auditing | **`.md` Markdown** (`--to-markdown --strip-outputs`) | Feeding a 5 MB `.ipynb` containing base64 PNG plots directly into LLM context | `dev/<stem>.md` contains clean ` ```python ` blocks with zero base64 bloat |
| Preparing clean `.ipynb` working copies without stale outputs or execution numbers | **`.ipynb` Stripped** (`--strip-outputs`) | Committing `execution_count: 147` and megabytes of stale traceback outputs | Code cells in `dev/<stem>.ipynb` have `"outputs": []` and `"execution_count": null` |

---

## 3. Dual-Engine Conversion Pipeline (`nbconvert` + Pure-Python JSON v4)

To guarantee reliability across minimal CI containers, virtual environments, and developer workstations on Windows, macOS, and Linux, `scripts/nb_convert.py` implements a **3-tier conversion fallback chain**:

1. **Tier 1 (`jupyter nbconvert` CLI)**:
   - Invoked with a 30-second timeout when `jupyter nbconvert --version` succeeds on `PATH`.
   - Extracts embedded binary output plots into `dev/<stem>_files/` during full Markdown exports.
2. **Tier 2 (`nbformat` + `nbconvert` Python API)**:
   - Used when the `jupyter` CLI binary is not on `PATH` but `nbformat` and `nbconvert` packages are importable in the active Python interpreter.
3. **Tier 3 (Zero-Dependency Pure-Python JSON v4 Engine)**:
   - Built directly into `scripts/nb_convert.py` using Python's standard library `json` module.
   - Converts `.ipynb` JSON v4 cells to `# %%` / `# %% [markdown]` Python scripts or fenced Markdown documents even when **no Jupyter packages are installed**.

---

## 4. Stripping Cell Outputs & Execution Counts (`--strip-outputs`)

Notebook outputs frequently contain environment-specific paths, memory addresses (`<object at 0x7f...>`), or multi-megabyte base64-encoded images (`image/png`).

- **With `--to-markdown --strip-outputs`**: Exports only Markdown prose cells and ` ```python ` input cells, omitting all `stream`, `display_data`, `execute_result`, and `error` output blocks.
- **With default `.ipynb` copy (`--strip-outputs`)**: Copies the `.ipynb` into `dev/` and resets every code cell's `"outputs": []` and `"execution_count": null` in-place while preserving notebook and cell metadata.

---

## 5. CLI Invocation Recipes & Custom Directory Overrides

All commands are non-interactive and safe for AI agents and CI pipelines:

```bash
# 1. List all canonical notebooks (human-readable or JSON)
python .agents/skills/notebook-convert/scripts/nb_convert.py --list
python .agents/skills/notebook-convert/scripts/nb_convert.py --list --json

# 2. Dry-run preview of matching notebooks (never hangs on stdin)
python .agents/skills/notebook-convert/scripts/nb_convert.py --check --notebook-name "postgis" --to-python

# 3. Convert matching notebooks to .py scripts in dev/
python .agents/skills/notebook-convert/scripts/nb_convert.py --notebook-name "postgis" --to-python

# 4. Convert all notebooks to stripped Markdown for LLM review
python .agents/skills/notebook-convert/scripts/nb_convert.py --all --to-markdown --strip-outputs

# 5. Use custom source and sandbox directories in any repository
python .agents/skills/notebook-convert/scripts/nb_convert.py \
  --source-dir research/experiments \
  --dev-dir research/experiments/sandbox \
  --all --strip-outputs
```

---

## 6. Troubleshooting Conversion Failures

| Symptom / Error | Root Cause | Resolution |
| :--- | :--- | :--- |
| `[WARN] No notebooks found in ...` | Working directory does not match project root or notebooks live in a custom folder | Pass `--source-dir <path/to/notebooks>` or `--project-root <path>` explicitly |
| `json.decoder.JSONDecodeError` during conversion | Source `.ipynb` is corrupted or contains git merge conflict markers (`<<<<<<<`) | Inspect the raw `.ipynb` file for conflict markers and repair valid JSON before converting |
| `UnicodeEncodeError` on Windows console | Legacy Windows terminal codepage (`cp1252`) | Handled automatically by `scripts/nb_convert.py` via `sys.stdout.reconfigure(encoding="utf-8", errors="replace")` |
