#!/usr/bin/env python3
"""Cross-platform Project Onboarding, Knowledge Baking & Multi-Harness Setup Controller (`onboard_project.py`).

Initializes and maintains agentic project workspaces for Anthropic Claude Code,
Google Antigravity, and JetBrains Air / Junie by:
  1. Detecting existing setup state (`FRESH` vs. `EXISTING`) and extracting project
     identity, stack, pinned dependencies, and commands from `README.md` & manifests.
  2. Generating an Aider-style AST structural map (`.memsearch/memory/REPO_MAP.md`)
     via `generate_repomap.py` and summarizing package/module layers.
  3. Baking concrete project knowledge and Karpathy's 4 coding laws into root
     `CLAUDE.md`, `AGENTS.md`, and `dev/rules/{CLAUDE,AGENTS,CODE_STANDARDS,WORKFLOW}.md`.
  4. Scaffolding the `agile-scrum-kanban` Living Specification & Task Execution Ledger
     in `scrumban-docs/specs/{project-context.md,capabilities,changes,archive}` paired with
     MemSearch (`MEMORY.md`, `.memsearch.toml`, `.memsearch/{PROJECT,USER}.md`).
  5. Interactively (or via CLI flags) installing selected `Agent-Skills-VN` skill
     categories into both `.agents/skills/` and `.claude/skills/`.
  6. Supporting 4 lifecycle modes (`fresh`, `preserve`, `backup`, `refresh-knowledge`)
     and a 9-point readiness verifier (`--verify`).

Runs identically on Windows, macOS, and Linux using Python 3.10+ stdlib only.
"""

from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import importlib.util
import shlex
import json
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any

ALL_CATEGORIES = [
    "agent-engineering",
    "agile-scrum-kanban",
    "software-engineering",
    "cybersecurity",
    "web-development",
    "mobile-flutter",
    "ui-ux-design",
    "marketing-and-promotion",
]

CORE_RECOMMENDED_CATEGORIES = [
    "agent-engineering",
    "agile-scrum-kanban",
    "software-engineering",
    "cybersecurity",
]

SOURCE_EXTENSIONS = [".py", ".ts", ".tsx", ".js", ".jsx", ".dart", ".go", ".rs"]

IGNORE_SCAN_DIRS = {
    ".git",
    ".hg",
    ".svn",
    ".venv",
    "venv",
    "node_modules",
    "dist",
    "build",
    "__pycache__",
    ".pytest_cache",
    ".mypy_cache",
    ".tox",
    ".agents",
    ".claude",
    ".memsearch",
    "external",
}


def load_sibling_module(module_name: str, file_path: Path) -> Any:
    """Dynamically load a sibling Python script module by path."""
    if not file_path.is_file():
        return None
    spec = importlib.util.spec_from_file_location(module_name, str(file_path))
    if spec is None or spec.loader is None:
        return None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = mod
    spec.loader.exec_module(mod)
    return mod


def resolve_memory_script(script_name: str, skills_repo_root: Path) -> Path:
    """Resolve a script inside memory-systems-advisor whether running from source repo or installed .agents/skills/."""
    sibling_candidate = Path(__file__).resolve().parents[2] / "memory-systems-advisor" / "scripts" / script_name
    if sibling_candidate.is_file():
        return sibling_candidate
    return skills_repo_root / "skills" / "agent-engineering" / "memory-systems-advisor" / "scripts" / script_name


def scan_repo_extensions_and_dirs(root: Path) -> dict[str, Any]:
    """Detect source file extensions, top-level source dirs, and test dirs using pruned os.walk."""
    ext_counts: dict[str, int] = {}
    top_source_dirs: set[str] = set()
    test_dirs: set[str] = set()

    for dirpath, dirnames, filenames in os.walk(root):
        dirnames[:] = [
            d
            for d in dirnames
            if d not in IGNORE_SCAN_DIRS and not d.startswith("onboarding_backup_")
        ]
        rel_dir = Path(dirpath).relative_to(root)
        rel_dir_parts = rel_dir.parts

        for fname in filenames:
            suf = Path(fname).suffix.lower()
            if suf in SOURCE_EXTENSIONS:
                ext_counts[suf] = ext_counts.get(suf, 0) + 1
                if rel_dir_parts:
                    top_dir = rel_dir_parts[0]
                    if top_dir in {"tests", "test", "e2e", "integration_test"}:
                        if len(rel_dir_parts) > 1:
                            test_dirs.add(f"{top_dir}/{rel_dir_parts[1]}")
                        else:
                            test_dirs.add(top_dir)
                    elif top_dir not in {"docs", "dev", "scripts", SCRUMBAN_DOCS_ROOT}:
                        top_source_dirs.add(top_dir)

    detected_exts = [ext for ext in SOURCE_EXTENSIONS if ext_counts.get(ext, 0) > 0]
    if not detected_exts:
        detected_exts = [".py"]

    return {
        "extension_counts": ext_counts,
        "detected_extensions": detected_exts,
        "top_source_dirs": sorted(top_source_dirs) or ["src"],
        "test_dirs": sorted(test_dirs) or ["tests"],
    }


def parse_readme_facts(root: Path) -> dict[str, Any]:
    """Extract project title, summary, headings, and common CLI commands from README.md."""
    readme_path = root / "README.md"
    facts: dict[str, Any] = {
        "title": root.name,
        "summary": f"Repository workspace for {root.name}.",
        "headings": [],
        "commands": {
            "install": "",
            "unit_test": "",
            "integ_test": "",
            "lint": "",
        },
    }
    if not readme_path.is_file():
        return facts

    text = readme_path.read_text(encoding="utf-8", errors="ignore")
    lines = text.splitlines()

    # Extract H1 title and first descriptive paragraph
    in_code_block = False
    found_title = False
    summary_lines: list[str] = []

    for line in lines:
        stripped = line.strip()
        if stripped.startswith("```"):
            in_code_block = not in_code_block
            continue
        if in_code_block:
            continue
        if stripped.startswith("# ") and not found_title:
            raw_title = stripped[2:].strip()
            # Clean badges or trailing dashes
            facts["title"] = re.sub(r"\s+[—–-]\s+.*$", "", raw_title).strip() or root.name
            found_title = True
            continue
        if stripped.startswith("## "):
            facts["headings"].append(stripped[3:].strip())
        elif found_title and not summary_lines and stripped and not stripped.startswith(("#", "!", "[!", "<", "|", "-")):
            summary_lines.append(stripped)
        elif summary_lines and len(summary_lines) < 2 and stripped and not stripped.startswith(("#", "!", "-", "|")):
            summary_lines.append(stripped)

    if summary_lines:
        facts["summary"] = " ".join(summary_lines)

    # Extract bash/sh fenced code block lines to identify install/test/lint commands
    code_blocks = re.findall(r"```(?:bash|sh|shell|zsh|powershell)?\r?\n(.*?)```", text, flags=re.DOTALL)
    for block in code_blocks:
        for raw_cmd in block.splitlines():
            cmd = raw_cmd.strip()
            if not cmd or cmd.startswith("#"):
                continue
            # Strip inline comment
            clean_cmd = re.sub(r"\s+#.*$", "", cmd).strip()
            low = clean_cmd.lower()
            if not facts["commands"]["install"] and any(
                k in low for k in ("pip install", "uv pip install", "mamba env update", "conda env", "npm install", "npm ci", "flutter pub get", "cargo build")
            ):
                facts["commands"]["install"] = clean_cmd
            elif not facts["commands"]["integ_test"] and any(
                k in low for k in ("tests/core_integ", "integration", "playwright test", "e2e")
            ) and any(t in low for t in ("pytest", "npm", "npx", "flutter")):
                facts["commands"]["integ_test"] = clean_cmd
            elif not facts["commands"]["unit_test"] and any(
                low.startswith(k) for k in ("pytest", "python -m pytest", "npm test", "ng test", "flutter test", "cargo test", "go test", "python scripts/validate_skills.py")
            ):
                facts["commands"]["unit_test"] = clean_cmd
            elif not facts["commands"]["lint"] and any(
                low.startswith(k) for k in ("ruff check", "flake8", "black", "ng lint", "npm run lint", "flutter analyze", "dart analyze", "cargo clippy")
            ):
                facts["commands"]["lint"] = clean_cmd

    return facts


def parse_manifest_facts(root: Path) -> dict[str, Any]:
    """Extract stack, version, license, pinned dependencies, and core libraries from project manifests."""
    manifest_info: dict[str, Any] = {
        "name": "",
        "version": "0.1.0",
        "license": "Proprietary / See LICENSE",
        "runtime": "",
        "pinned_deps": [],
        "core_deps": [],
        "detected_frameworks": [],
    }

    # Check LICENSE file
    for lic_name in ("LICENSE", "LICENSE.txt", "LICENSE.md"):
        lic_file = root / lic_name
        if lic_file.is_file():
            head = lic_file.read_text(encoding="utf-8", errors="ignore")[:600]
            if "Affero General Public License" in head or "AGPL" in head:
                manifest_info["license"] = "AGPL-3.0"
            elif "MIT License" in head:
                manifest_info["license"] = "MIT"
            elif "Apache License" in head:
                manifest_info["license"] = "Apache-2.0"
            elif "GNU General Public License" in head:
                manifest_info["license"] = "GPL-3.0"
            break

    # 1. pyproject.toml / pyproject.toml.bak
    for pyproj_name in ("pyproject.toml", "pyproject.toml.bak"):
        pyproj = root / pyproj_name
        if pyproj.is_file():
            txt = pyproj.read_text(encoding="utf-8", errors="ignore")
            m_name = re.search(r'^\s*name\s*=\s*["\']([^"\']+)["\']', txt, flags=re.MULTILINE)
            if m_name and not manifest_info["name"]:
                manifest_info["name"] = m_name.group(1)
            m_ver = re.search(r'^\s*version\s*=\s*["\']([^"\']+)["\']', txt, flags=re.MULTILINE)
            if m_ver:
                manifest_info["version"] = m_ver.group(1)
            m_py = re.search(r'requires-python\s*=\s*["\']([^"\']+)["\']', txt)
            if m_py:
                manifest_info["runtime"] = f"Python {m_py.group(1)}"
            m_lic = re.search(r'license\s*=\s*(?:\{\s*text\s*=\s*)?["\']([^"\']+)["\']', txt)
            if m_lic:
                manifest_info["license"] = m_lic.group(1)
            for dep_m in re.findall(r'["\']([A-Za-z0-9_.-]+(?:\[[^\]]+\])?\s*(?:==|>=|~=|<)[^"\']+)["\']', txt):
                if "==" in dep_m:
                    manifest_info["pinned_deps"].append(dep_m)
                else:
                    manifest_info["core_deps"].append(dep_m)

    # 2. environment.yml / requirements.in / requirements.txt
    for req_name in ("environment.yml", "requirements.in", "requirements.txt"):
        req_file = root / req_name
        if req_file.is_file():
            for raw in req_file.read_text(encoding="utf-8", errors="ignore").splitlines():
                line = raw.strip().lstrip("- ").strip()
                if not line or line.startswith("#"):
                    continue
                if "==" in line and not line.startswith("http"):
                    if line not in manifest_info["pinned_deps"]:
                        manifest_info["pinned_deps"].append(line)
                elif any(op in line for op in (">=", "~=")) and len(manifest_info["core_deps"]) < 20:
                    if line not in manifest_info["core_deps"]:
                        manifest_info["core_deps"].append(line)

    # 3. package.json
    pkg_json = root / "package.json"
    if pkg_json.is_file():
        try:
            data = json.loads(pkg_json.read_text(encoding="utf-8", errors="ignore"))
            if not manifest_info["name"] and data.get("name"):
                manifest_info["name"] = str(data["name"])
            if data.get("version"):
                manifest_info["version"] = str(data["version"])
            if data.get("license"):
                manifest_info["license"] = str(data["license"])
            deps = {**data.get("dependencies", {}), **data.get("devDependencies", {})}
            for k, v in list(deps.items())[:15]:
                manifest_info["core_deps"].append(f"{k} ({v})")
            if "@angular/core" in deps:
                manifest_info["detected_frameworks"].append("Angular")
            if "bootstrap" in deps:
                manifest_info["detected_frameworks"].append("Bootstrap")
        except ValueError:
            pass

    # 4. pubspec.yaml
    pubspec = root / "pubspec.yaml"
    if pubspec.is_file():
        txt = pubspec.read_text(encoding="utf-8", errors="ignore")
        if "flutter:" in txt:
            manifest_info["detected_frameworks"].append("Flutter")
        if not manifest_info["runtime"]:
            manifest_info["runtime"] = "Flutter / Dart 3.x"

    # Infer frameworks from deps/files
    all_deps_lower = " ".join(manifest_info["pinned_deps"] + manifest_info["core_deps"]).lower()
    if "django" in all_deps_lower or (root / "manage.py").is_file():
        manifest_info["detected_frameworks"].append("Django")
    if "gdal" in all_deps_lower or "geopandas" in all_deps_lower:
        manifest_info["detected_frameworks"].append("Geospatial Python (GDAL/GeoPandas)")
    if not manifest_info["runtime"]:
        manifest_info["runtime"] = "Python 3.10+"

    return manifest_info


def summarize_repomap_layers(repomap_path: Path) -> list[dict[str, Any]]:
    r"""Parse `.memsearch/memory/REPO_MAP.md` headings (`## \`path\``) into grouped directory summaries."""
    if not repomap_path.is_file():
        return []
    text = repomap_path.read_text(encoding="utf-8", errors="ignore")
    sections = re.split(r"^##\s+`([^`]+)`\s*$", text, flags=re.MULTILINE)
    # sections[0] is header, then pairs of (rel_path, code_block)
    dir_groups: dict[str, list[str]] = {}
    for i in range(1, len(sections) - 1, 2):
        rel_path = sections[i].strip()
        block = sections[i + 1]
        parts = Path(rel_path).parts
        group_key = "/".join(parts[:2]) if len(parts) > 2 else (parts[0] if len(parts) > 1 else "root")
        symbols: list[str] = []
        for line in block.splitlines():
            s = line.strip()
            m_cls = re.match(r"^(?:export\s+)?(?:abstract\s+)?class\s+([A-Za-z0-9_]+)", s)
            m_fn = re.match(r"^(?:export\s+)?(?:async\s+)?(?:def|function)\s+([A-Za-z0-9_]+)", s)
            if m_cls:
                symbols.append(f"class {m_cls.group(1)}")
            elif m_fn and not m_fn.group(1).startswith("_"):
                symbols.append(f"{m_fn.group(1)}()")
        file_label = f"`{Path(rel_path).name}`"
        if symbols:
            file_label += f" ({', '.join(symbols[:4])})"
        dir_groups.setdefault(group_key, []).append(file_label)

    summary_list: list[dict[str, Any]] = []
    for grp, items in sorted(dir_groups.items()):
        summary_list.append(
            {
                "directory": grp,
                "file_count": len(items),
                "sample_modules": items[:6],
            }
        )
    return summary_list


def detect_project_state(target_root: Path, skills_repo_root: Path) -> dict[str, Any]:
    """Run full repository inspection, onboarding signal detection, and host memory diagnostics."""
    signals = {
        "root_claude_md": (target_root / "CLAUDE.md").is_file(),
        "root_agents_md": (target_root / "AGENTS.md").is_file(),
        "dev_rules_claude_md": (target_root / "dev" / "rules" / "CLAUDE.md").is_file(),
        "docs_specs_context": (target_root / resolve_specs_rel(target_root) / "project-context.md").is_file(),
        "memory_md": (target_root / "MEMORY.md").is_file(),
        "repomap_md": (target_root / ".memsearch" / "memory" / "REPO_MAP.md").is_file(),
        "installed_skills": (target_root / ".agents" / "skills").is_dir() or (target_root / ".claude" / "skills").is_dir(),
    }
    signal_count = sum(1 for v in signals.values() if v)
    setup_state = "EXISTING" if signal_count >= 2 else "FRESH"

    scan = scan_repo_extensions_and_dirs(target_root)
    readme = parse_readme_facts(target_root)
    manifest = parse_manifest_facts(target_root)

    # Recommend skill categories
    rec_categories = list(CORE_RECOMMENDED_CATEGORIES)
    exts = set(scan["detected_extensions"])
    fw_str = " ".join(manifest["detected_frameworks"]).lower()
    has_web = any(e in exts for e in (".ts", ".tsx", ".js", ".jsx")) or "django" in fw_str or "angular" in fw_str
    has_flutter = ".dart" in exts or "flutter" in fw_str
    if has_web and "web-development" not in rec_categories:
        rec_categories.append("web-development")
    if has_flutter and "mobile-flutter" not in rec_categories:
        rec_categories.append("mobile-flutter")
    # The design system skill is cross-stack: any project with a web or Flutter UI gets it.
    if (has_web or has_flutter) and "ui-ux-design" not in rec_categories:
        rec_categories.append("ui-ux-design")

    # Host memory diagnostics from sibling configure_memory.py
    cfg_mem_script = resolve_memory_script("configure_memory.py", skills_repo_root)
    cfg_mod = load_sibling_module("configure_memory", cfg_mem_script)
    host_diag = cfg_mod.detect_environment() if cfg_mod and hasattr(cfg_mod, "detect_environment") else {}

    project_title = manifest["name"] or readme["title"] or target_root.name
    return {
        "target_root": target_root.as_posix(),
        "setup_state": setup_state,
        "signal_count": signal_count,
        "signals": signals,
        "project": {
            "name": project_title,
            "version": manifest["version"],
            "license": manifest["license"],
            "runtime": manifest["runtime"],
            "summary": readme["summary"],
            "frameworks": manifest["detected_frameworks"],
            "pinned_dependencies": manifest["pinned_deps"][:10],
            "core_dependencies": manifest["core_deps"][:15],
            "commands": {
                "install": readme["commands"]["install"] or "pip install -e .",
                "unit_test": readme["commands"]["unit_test"] or "pytest",
                "integ_test": readme["commands"]["integ_test"] or "pytest -v",
                "lint": readme["commands"]["lint"] or "ruff check",
            },
            "scan": scan,
        },
        "recommended_skill_categories": rec_categories,
        "available_skill_categories": ALL_CATEGORIES,
        "host_memory_diagnostics": host_diag,
        "specs_rel": resolve_specs_rel(target_root),
        "legacy_agile_dirs": legacy_agile_dirs(target_root),
    }


def prompt_skill_categories_interactive(recommended: list[str]) -> list[str]:
    """Prompt the user interactively in the terminal to choose skill categories."""
    print("\n=== Select Agent-Skills-VN Categories to Install ===")
    for idx, cat in enumerate(ALL_CATEGORIES, start=1):
        badge = " [RECOMMENDED]" if cat in recommended else ""
        print(f"  {idx}. {cat}{badge}")
    print("\nPress ENTER to install recommended categories, type 'all' for all 7, or enter comma-separated numbers/names:")
    try:
        raw = input("Selection [default: recommended]: ").strip()
    except EOFError:
        return recommended

    if not raw:
        return recommended
    if raw.lower() == "all":
        return list(ALL_CATEGORIES)

    chosen: list[str] = []
    for token in raw.split(","):
        t = token.strip()
        if t.isdigit():
            i = int(t) - 1
            if 0 <= i < len(ALL_CATEGORIES):
                chosen.append(ALL_CATEGORIES[i])
        elif t in ALL_CATEGORIES:
            chosen.append(t)
    return chosen or recommended


def render_root_claude_md(det: dict[str, Any]) -> str:
    p = det["project"]
    cmds = p["commands"]
    pinned = ", ".join(p["pinned_dependencies"][:5]) if p["pinned_dependencies"] else "Standard manifest constraints (see `/dev/rules/CLAUDE.md`)"
    fw = ", ".join(p["frameworks"]) if p["frameworks"] else p["runtime"]
    return f"""# CLAUDE.md

This file provides guidance to Claude Code when working with code in this repository.

**Complete baked project documentation lives in `/dev/rules/` and living specifications in `/scrumban-docs/specs/`.**

## Quick Reference

- **Project Knowledge (`WHAT`)**: `/dev/rules/CLAUDE.md` — Architecture layers, dependencies, configuration
- **Agent Guidelines (`HOW/WHEN`)**: `/dev/rules/AGENTS.md` — Karpathy 4 coding laws, MemSearch recall, skill routing
- **Code Standards**: `/dev/rules/CODE_STANDARDS.md` — Conventions, typing, imports, error handling, security
- **Workflows**: `/dev/rules/WORKFLOW.md` — Commands, Scrumban + MemSearch execution cycle, testing tiers
- **Living Specs & Active Story Tasks**: `/scrumban-docs/specs/project-context.md`, `/scrumban-docs/specs/capabilities/`, `/scrumban-docs/specs/changes/`
- **PRDs, Backlog & Sprints**: `/scrumban-docs/prd/`, `/scrumban-docs/backlog/`, `/scrumban-docs/sprints/` (the project's own `/docs/` and `/docs/adr/` stay separate)
- **Memory & AST RepoMap**: `/MEMORY.md`, `/.memsearch/PROJECT.md`, `/.memsearch/memory/REPO_MAP.md`
- **Installed Skills**: `.claude/skills/` and `.agents/skills/`

## Essential Context

- **Project**: {p['name']} v{p['version']} — {p['summary']}
- **Stack**: {p['runtime']} ({fw})
- **Pinned Constraints**: {pinned}
- **License**: {p['license']}

## Behavioral Guardrails (Karpathy 4 Laws)

1. **Think Before Coding**: State assumptions explicitly. Surface tradeoffs. If uncertain, ask—never pick silently.
2. **Simplicity First**: Minimum code that solves the problem. Zero speculative abstractions or unrequested flexibility.
3. **Surgical Changes**: Touch only what you must. Clean up only your own orphans. Every diff line must trace to the request.
4. **Goal-Driven Execution**: Define verifiable success criteria (`Step -> verify: check`) and loop until verified.

## Quick Commands

```bash
{cmds['install']}
{cmds['unit_test']}
{cmds['integ_test']}
{cmds['lint']}
python .agents/skills/kanban-and-scrumban-flow/scripts/scrumban_spec.py status
COLL="$(python .agents/skills/memory-systems-advisor/scripts/configure_memory.py --collection)" && memsearch index ./MEMORY.md ./.memsearch/memory ./dev/rules ./dev/rules-local ./scrumban-docs/specs/capabilities -c "$COLL"
```
"""


def render_root_agents_md(det: dict[str, Any]) -> str:
    p = det["project"]
    return f"""# AGENTS.md

Standing operational instructions and behavioral guardrails for AI coding agents (Google Antigravity, JetBrains Air / Junie, Claude Code, OpenAI Codex) working in **{p['name']}**.

## 1. Navigation & Knowledge Hierarchy

- **Project Architecture & Stack (`WHAT`)**: Read `/dev/rules/CLAUDE.md` and `/.memsearch/memory/REPO_MAP.md`
- **Detailed Operational Rules (`HOW/WHEN`)**: Read `/dev/rules/AGENTS.md`
- **Coding & Security Conventions**: Read `/dev/rules/CODE_STANDARDS.md`
- **Build, Test & Scrumban Workflows**: Read `/dev/rules/WORKFLOW.md`
- **Living Specs & Active Story Tasks (`Scrumban`)**: Read `/scrumban-docs/specs/project-context.md`, `/.memsearch/PROJECT.md`, and `/scrumban-docs/specs/changes/`
- **Canonical Memory**: Read `/MEMORY.md` and query via `memsearch search "<query>" -c <collection>` (`configure_memory.py --collection` prints it)

## 2. Behavioral Guidelines (Karpathy 4 Laws)

1. **Think Before Coding**: Do not assume or hide confusion. State assumptions explicitly, present multiple interpretations when ambiguity exists, and push back if a simpler approach exists.
2. **Simplicity First**: Write the minimum code required to solve the stated problem. No speculative abstractions for single-use code, no unrequested configurability, and no impossible-scenario error handling.
3. **Surgical Changes**: Touch only the files and lines required by the task. Match existing style, do not refactor unrelated adjacent code, and clean up only imports/helpers orphaned by your own edits.
4. **Goal-Driven Execution**: Convert every task into verifiable goals (`Write reproducing test -> implement fix -> verify suite green`).

## 3. Task Execution Loop (`agile-scrum-kanban` + Loosely Coupled Dual Memory)

- **Do NOT create ad-hoc `todo/` or `tasks/` folders.** All planning and task execution flow through `/scrumban-docs/specs/` and `.memsearch/`:
  1. **Recall (Local / Offline)**: Check `/.memsearch/PROJECT.md` and `/.memsearch/USER.md`, inspect `/scrumban-docs/specs/capabilities/<domain>/spec.md` (`## Technical Guardrails & Lessons Learned`), and run `python .agents/skills/kanban-and-scrumban-flow/scripts/scrumban_spec.py status`.
  2. **Propose / Plan**: Use `product-discovery-and-prd`, `backlog-and-user-stories`, and `scrumban_spec.py propose <story-id> --capability <domain>` to scaffold `/scrumban-docs/specs/changes/<story-id>/`.
  3. **Execute**: Implement sequential `<= 1-day` tasks in `changes/<story-id>/tasks.md` using strict TDD (`tdd-and-test-engineering`) and verify exit gates via `scrumban_spec.py verify-gate <story-id>`.
  4. **Archive & Learn**: Run `scrumban_spec.py archive <story-id>` to merge `ADDED/MODIFIED/REMOVED` deltas + `learn/*.md` into `/scrumban-docs/specs/capabilities/<domain>/` and queue `.memsearch/.honcho-sync-state.json` for out-of-band Honcho sync (`sync_scrumban_honcho.py` via Hooks/Cron/User Request).
"""


def render_dev_rules_claude_md(det: dict[str, Any], layers: list[dict[str, Any]]) -> str:
    p = det["project"]
    cmds = p["commands"]
    scan = p["scan"]

    layer_lines: list[str] = []
    if layers:
        for lyr in layers[:12]:
            mods = ", ".join(lyr["sample_modules"])
            layer_lines.append(f"- **`{lyr['directory']}/`** ({lyr['file_count']} mapped file(s)): {mods}")
    else:
        for sdir in scan["top_source_dirs"]:
            layer_lines.append(f"- **`{sdir}/`**: Primary source module directory.")
    arch_block = "\n".join(layer_lines)

    pinned_block = (
        "\n".join(f"- `{dep}` (pinned constraint)" for dep in p["pinned_dependencies"])
        if p["pinned_dependencies"]
        else "- No strict `==` pins detected in root manifests; follow lockfile versions."
    )
    core_block = (
        "\n".join(f"- `{dep}`" for dep in p["core_dependencies"][:12])
        if p["core_dependencies"]
        else f"- Standard library and runtime packages for {p['runtime']}."
    )
    src_dirs = ", ".join(f"`{d}/`" for d in scan["top_source_dirs"])
    tst_dirs = ", ".join(f"`{d}/`" for d in scan["test_dirs"])

    return f"""# Project Technical Guide (`dev/rules/CLAUDE.md`)

Comprehensive project-specific technical knowledge for AI coding agents working in **{p['name']}**.

## File Purpose & Navigation

This file provides **project-specific technical knowledge (`WHAT`)** about **{p['name']}**:
- **For behavioral guidelines and operational procedures (`HOW/WHEN`)**: See `/dev/rules/AGENTS.md`
- **For coding conventions and security standards**: See `/dev/rules/CODE_STANDARDS.md`
- **For build, test, and Scrumban task workflows**: See `/dev/rules/WORKFLOW.md`
- **For AST file-by-file symbol skeletons**: See `/.memsearch/memory/REPO_MAP.md`

## Project Identity

- **Product Name**: {p['name']}
- **Version**: {p['version']}
- **Purpose**: {p['summary']}
- **License**: {p['license']}
- **Runtime**: {p['runtime']}

## Core Architecture (`REPO_MAP.md` Summary)

The repository is organized into the following structural layers (see `/.memsearch/memory/REPO_MAP.md` for complete AST class and function signatures):

{arch_block}

## Key Dependencies & Versions

### Critical Pinned Constraints

{pinned_block}

### Core Stack Dependencies

{core_block}

## Data Locations & Repository Layout

- **Source Directories**: {src_dirs}
- **Living Specifications & Active Story Sandboxes**: `scrumban-docs/specs/capabilities/`, `scrumban-docs/specs/changes/`, `scrumban-docs/specs/archive/`
- **PRDs, Story Maps & Backlogs, Sprint Records**: `scrumban-docs/prd/`, `scrumban-docs/backlog/`, `scrumban-docs/sprints/<sprint-id>/`
- **AST Structural Map**: `.memsearch/memory/REPO_MAP.md`
- **Canonical Memory & Project State**: `MEMORY.md`, `.memsearch/PROJECT.md`, `.memsearch/USER.md`
- **Test Directories**: {tst_dirs}

## Testing Structure

- **Fast Unit Tests**: `{cmds['unit_test']}` (fast execution, isolated unit verification)
- **Integration / Full Verification Suite**: `{cmds['integ_test']}` (end-to-end validation)

## Cross-References

- **Agent Operational Rules**: `/dev/rules/AGENTS.md`
- **Code Standards**: `/dev/rules/CODE_STANDARDS.md`
- **Development Workflow**: `/dev/rules/WORKFLOW.md`
- **Spec-Driven Scrumban Context**: `/scrumban-docs/specs/project-context.md`
- **Durable Memory**: `/MEMORY.md` and `/.memsearch/PROJECT.md`
"""


def render_dev_rules_agents_md(det: dict[str, Any], installed_categories: list[str]) -> str:
    p = det["project"]
    cmds = p["commands"]
    cats_str = ", ".join(f"`{c}`" for c in installed_categories) if installed_categories else "`agent-engineering`, `agile-scrum-kanban`, `software-engineering`, `cybersecurity`"
    return f"""# Agent Operational Rules (`dev/rules/AGENTS.md`)

Guidelines for AI coding agent behavior, Karpathy guardrails, and Scrumban + MemSearch execution in **{p['name']}**.

## 1. Karpathy Behavioral Guidelines (Mandatory)

### 1.1 Think Before Coding
- **Don't assume. Don't hide confusion. Surface tradeoffs.**
- State assumptions explicitly before implementing. If uncertain, ask.
- If multiple interpretations exist, present them—never pick silently.
- If a simpler approach exists, say so and push back when warranted.

### 1.2 Simplicity First
- **Minimum code that solves the problem. Nothing speculative.**
- No features beyond what was asked.
- No abstractions for single-use code.
- No unrequested "flexibility" or "configurability".
- Ask yourself: *"Would a senior engineer say this is overcomplicated?"* If yes, simplify.

### 1.3 Surgical Changes
- **Touch only what you must. Clean up only your own mess.**
- Don't "improve" adjacent code, comments, or formatting.
- Match existing repository style even if you would design it differently.
- Remove imports/variables/functions that YOUR changes made unused, but do not delete pre-existing code unless asked.
- **Test**: Every changed line in `git diff` must trace directly to the user's request.

### 1.4 Goal-Driven Execution
- **Define success criteria. Loop until verified.**
- Transform tasks into verifiable goals (`Write reproducing test -> make it pass -> verify no regressions`).
- For multi-step tasks, state a brief `Step -> verify: check` plan.

## 2. Core Operational Principles

1. **Absolute Paths Only**: Agent tool sessions may reset working directories between calls. Always resolve paths from `Path(__file__).resolve()` in Python and pass explicit paths in tool calls.
2. **Verify Pinned Library APIs**: Consult Context7 MCP or installed domain skills before writing code against pinned dependencies (see `/dev/rules/CLAUDE.md`).
3. **3-Layer Progressive Recall (`L1 -> L2 -> L3`)**: Query `memsearch search` (L1) and `memsearch expand` (L2) before inspecting raw session transcripts (L3 inside forked subagents only).
4. **Code Citations**: Reference code locations using `file_path:line_number`.

## 3. Task Execution Lifecycle (`agile-scrum-kanban` + `MemSearch`)

We do **not** use legacy `dev/todo/` or `dev/tasks/` folders. All planning and execution flow through `/scrumban-docs/specs/` and `.memsearch/`:

1. **Before Implementation (`Recall`)**:
   - Read `/.memsearch/PROJECT.md` for the active Iteration/Sprint Goal and milestones.
   - Check `/scrumban-docs/specs/capabilities/<domain>/spec.md` (especially `## Technical Guardrails & Lessons Learned`).
   - Check `/scrumban-docs/specs/changes/<story-id>/tasks.md` for active story subtasks.
2. **During Implementation (`Apply & Verify`)**:
   - Follow installed skills in `.agents/skills/` and `.claude/skills/` (installed categories: {cats_str}).
   - Update tests alongside code (`tdd-and-test-engineering`) and run `{cmds['unit_test']}` frequently.
3. **After Completion (`Archive & Learn`)**:
   - Verify all tests (`{cmds['integ_test']}`) and linters (`{cmds['lint']}`) pass.
   - Merge `ADDED/MODIFIED/REMOVED` spec deltas from `/scrumban-docs/specs/changes/<story-id>/specs/` into `/scrumban-docs/specs/capabilities/<domain>/spec.md`.
   - Record any new technical guardrails or bug lessons in `/scrumban-docs/specs/capabilities/<domain>/learn/<issue>.md` and `/MEMORY.md`.
   - Move `/scrumban-docs/specs/changes/<story-id>/` to `/scrumban-docs/specs/archive/YYYY-MM-DD-<story-id>/`.
"""


def render_dev_rules_code_standards_md(det: dict[str, Any]) -> str:
    p = det["project"]
    cmds = p["commands"]
    return f"""# Code Standards (`dev/rules/CODE_STANDARDS.md`)

Coding conventions, typing, error handling, and security standards for **{p['name']}**.

## 1. Import Organization

Group imports at the top of each file in standard order with a blank line between groups:
1. Standard library imports (`pathlib`, `typing`, `os`, `sys`, etc.)
2. Third-party library imports
3. Local project imports

Avoid placing imports inside functions unless required to resolve circular dependencies.

## 2. Naming & Typing Conventions

- **Modules & Files**: `snake_case.py` (Python/Rust/Dart) or `kebab-case.ts` (TypeScript/Angular).
- **Classes & Types**: `PascalCase`.
- **Functions & Methods**: `snake_case` (Python/Dart/Rust) or `camelCase` (TypeScript/JS).
- **Constants**: `UPPER_SNAKE_CASE`.
- **Type Hints**: Use explicit type annotations on all function signatures and return values.

## 3. Documentation & Comments

- **Explain WHY, Not WHAT**: Code should be self-explanatory; comments explain architectural rationale, invariants, and tradeoffs.
- **Docstrings**: Document public classes, methods, and functions with arguments, return types, and raised exceptions.

## 4. Error Handling & Logging

- Raise specific, actionable exceptions (`ValueError`, `FileNotFoundError`, `ConnectionError`, or domain-specific exceptions) rather than generic `Exception`.
- Use structured module-level loggers (`logging.getLogger(__name__)`) in library modules.

## 5. Testing & Linting Standards

```bash
# Fast Unit Tests
{cmds['unit_test']}

# Full / Integration Tests
{cmds['integ_test']}

# Linting & Formatting
{cmds['lint']}
```

## 6. Security Standards

- **Never commit credentials or secrets**: Use `.env` files (gitignored) and environment variables.
- **Parameterize all queries**: Never interpolate raw user strings into SQL or shell commands.
- **Enforce authorization & tenant boundaries**: Validate permissions and tenant scope on every data access path.
"""


def render_dev_rules_workflow_md(det: dict[str, Any]) -> str:
    p = det["project"]
    cmds = p["commands"]
    return f"""# Development Workflow (`dev/rules/WORKFLOW.md`)

Environment setup, daily Scrumban + MemSearch execution cycle, testing tiers, and git workflow for **{p['name']}**.

## 1. Environment Setup

```bash
{cmds['install']}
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
{cmds['unit_test']}
{cmds['lint']}
python .agents/skills/kanban-and-scrumban-flow/scripts/scrumban_spec.py verify-gate <story-id>
```

### Step 4: Completion, Spec Merge & Out-of-Band Sync (`Archive & Learn`)
1. Run the full test suite:
   ```bash
   {cmds['integ_test']}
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
"""


def detect_active_stack_overlays(det: dict[str, Any]) -> list[tuple[str, str]]:
    """Return modular Scrumban stack overlays matching the detected repository stack."""
    p = det["project"]
    fw_lower = " ".join(p.get("frameworks", [])).lower()
    exts = set(p.get("scan", {}).get("detected_extensions", []))
    overlays: list[tuple[str, str]] = []
    if "django" in fw_lower:
        overlays.append(("Django Backend", ".agents/skills/django-backend-architect/references/scrumban-overlay.md"))
    if "angular" in fw_lower:
        overlays.append(("Modern Angular Web", ".agents/skills/angular-modern-architect/references/scrumban-overlay.md"))
    if "flutter" in fw_lower or ".dart" in exts:
        overlays.append(("Flutter Mobile", ".agents/skills/flutter-architecture-and-state/references/scrumban-overlay.md"))
    if ".py" in exts and "django" not in fw_lower:
        overlays.append(("Python & CLI", ".agents/skills/secure-coding-python/references/scrumban-overlay.md"))
    return overlays


def render_specs_project_context_md(det: dict[str, Any]) -> str:
    p = det["project"]
    fw = ", ".join(p["frameworks"]) if p["frameworks"] else p["runtime"]
    overlays = detect_active_stack_overlays(det)
    if overlays:
        overlay_lines = "\n".join(f"- **{label}**: `{path}`" for label, path in overlays)
    else:
        overlay_lines = "- *(None auto-detected; add stack overlay paths or project-local `scrumban-docs/specs/stack-overlays/<stack>.md` as needed)*"
    return f"""# Project Specification Context & Scrumban Flow Charter (`project-context.md`)

## 1. Project & Stack Summary
- **Project**: {p['name']} (v{p['version']})
- **Primary Stack**: {p['runtime']} ({fw})
- **Architecture Reference**: See `/dev/rules/CLAUDE.md` and `/.memsearch/memory/REPO_MAP.md`
- **Code & Security Standards**: See `/dev/rules/CODE_STANDARDS.md`

### Active Stack Overlays (Modular DoR/DoD & Auditor Rules)
Load **only** the overlays below during PRD authoring, card scaffolding, and fresh-auditor reviews (add project-local overrides under `scrumban-docs/specs/stack-overlays/`):
{overlay_lines}

## 2. Spec-Driven Kanban Delta Architecture & Loosely Coupled Memory
This repository uses the **`agile-scrum-kanban`** Living Specification Ledger paired with **MemSearch** (100% local/offline RAG) and **Honcho** (out-of-band strategic/ToM sync via Hooks, Cron, or User Request):
- **`scrumban-docs/specs/capabilities/<domain>/spec.md`** *(Indexed by MemSearch)*: Permanent production truth, 4-Quadrant Gherkin scenarios, and the `## Technical Guardrails & Lessons Learned` index table (linking to detailed notes in `learn/<issue>.md`).
- **`scrumban-docs/specs/changes/<story-id>/`** *(Excluded from MemSearch; read directly)*: Active Kanban card WIP sandbox (`proposal.md` with YAML state frontmatter, `design.md`, `tasks.md` with `<= 1-day` checkboxes, and `ADDED/MODIFIED/REMOVED` delta `specs/`).
- **`scrumban-docs/specs/archive/YYYY-MM-DD-<story-id>/`** *(Excluded from MemSearch; queued for Honcho)*: Immutable historical archive of completed story sandboxes.

## 3. Team Kanban / Scrumban WIP Policy & CLI Commands
- **Active Iteration Goal**: Tracked in `/.memsearch/PROJECT.md`.
- **Board WIP Limits**:
  - `Ready Queue (Spec Sandbox Scaffolded)`: **Max 8 cards** (Replenishment trigger when `<= 3 cards`)
  - `1. Development Loop (Coding <-> Agent OWASP/Spec Audit + Done)`: **Max 5 cards**
  - `2. Human Code Review (Doing + Done | 🔴 Rework In-Place)`: **Max 3 cards**
  - `3. Verification / QA (Doing + Done)`: **Max 3 cards**
  - `Expedite Lane`: **Max 1 card across entire board**
- **Deterministic Spec & Memory CLI**:
  - `python .agents/skills/kanban-and-scrumban-flow/scripts/scrumban_spec.py status | propose | verify-gate | archive`
  - `python .agents/skills/kanban-and-scrumban-flow/scripts/sync_scrumban_honcho.py --trigger manual | cron | hook-archive`
"""


def render_scrumban_config_json(det: dict[str, Any]) -> str:
    cmds = det["project"]["commands"]
    lint_cmd = (cmds.get("lint") or "").strip()
    test_cmd = (cmds.get("unit_test") or "pytest").strip()
    checks_cmd = f"{lint_cmd} && {test_cmd}" if lint_cmd and lint_cmd != test_cmd else test_cmd
    cfg = {
        "checks_cmd": checks_cmd,
        "checks_timeout_sec": 300,
        "hook_checks_cmd": "",
        "hook_timeout_sec": 60,
        "require_checks_cmd": True,
        "max_rounds": 3,
        "require_clean_tree": False,
        "require_auditor_verdicts": True,
        "require_human_approval": True,
        "allow_agent_approval": True,
        "agent_approval_max_complexity": "medium",
        "human_only_surfaces": ["security", "billing", "accounting", "data_migration"],
        "protected_paths": [
            "scrumban-docs/specs/scrumban.json",
            "scrumban-docs/specs/templates/**",
            ".github/workflows/**",
            ".gitlab-ci.yml",
        ],
        "wip_caps": {"ready": 8, "dev": 1, "review": 2, "qa": 1},
        "routing": {
            "low": {"code-spec": "sonnet"},
            "medium": {"code-spec": "opus"},
            "high": {"code-spec": "opus", "security": "opus", "architecture": "opus"},
        },
        "surface_auditors": {
            "ui": {"ui-ux": "sonnet"},
            "security": {"security": "opus"},
            "billing": {"security": "opus", "architecture": "opus"},
            "accounting": {"security": "opus", "architecture": "opus"},
            "data_migration": {"architecture": "opus"},
            "infra": {"architecture": "opus"},
        },
    }
    return json.dumps(cfg, indent=2) + "\n"


STOP_HOOK_CMD = "python .claude/skills/kanban-and-scrumban-flow/scripts/scrumban_spec.py verify-gate --hook"
STOP_HOOK_ENTRY: dict[str, Any] = {"hooks": [{"type": "command", "command": STOP_HOOK_CMD}]}


def load_claude_settings(target_root: Path) -> dict[str, Any]:
    """Read .claude/settings.json for the Stop hook merge; raise ValueError rather than guess at a broken file."""
    settings_path = target_root / ".claude" / "settings.json"
    if not settings_path.exists():
        return {}
    try:
        data = json.loads(settings_path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise ValueError(f"{settings_path.as_posix()} cannot be read as strict JSON ({exc})") from exc
    if not isinstance(data, dict):
        raise ValueError(f"{settings_path.as_posix()} must contain a JSON object")
    if not isinstance(data.get("hooks", {}), dict):
        raise ValueError(f"{settings_path.as_posix()}: \"hooks\" must be an object")
    if not isinstance(data.get("hooks", {}).get("Stop", []), list):
        raise ValueError(f"{settings_path.as_posix()}: \"hooks.Stop\" must be a list")
    return data


def configure_claude_stop_hook(target_root: Path, dry_run: bool) -> str:
    """Opt-in: wire `scrumban_spec.py verify-gate --hook` into .claude/settings.json without clobbering existing keys.

    Raises ValueError if the existing file is not valid JSON of the expected shape (never overwrites it).
    """
    settings_path = target_root / ".claude" / "settings.json"
    data = load_claude_settings(target_root)
    stop_entries = data.setdefault("hooks", {}).setdefault("Stop", [])
    already = any(
        isinstance(e, dict)
        and isinstance(e.get("hooks"), list)
        and any(isinstance(h, dict) and h.get("command") == STOP_HOOK_CMD for h in e["hooks"])
        for e in stop_entries
    )
    if already:
        return f"[OK] {settings_path.as_posix()} (Scrumban Stop hook already present)"
    if dry_run:
        return f"[DRY-RUN] Would add Scrumban Stop hook to {settings_path.as_posix()}"
    stop_entries.append(STOP_HOOK_ENTRY)
    settings_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = settings_path.with_name(settings_path.name + ".tmp")
    tmp.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
    os.replace(tmp, settings_path)
    return f"[HOOK] Added Scrumban Stop hook to {settings_path.as_posix()}"


def render_seeded_memory_md(det: dict[str, Any]) -> str:
    today = dt.date.today().isoformat()
    p = det["project"]
    pinned = ", ".join(p["pinned_dependencies"][:6]) if p["pinned_dependencies"] else "None pinned with `==`"
    return f"""# Project Architectural & Operational Memory (`MEMORY.md`)

> Canonical source of truth indexed by **MemSearch** alongside `/dev/rules/` and `/scrumban-docs/specs/`. Edit this file directly to record durable architectural invariants, verified debugging runbooks, and cross-cutting decisions.

## 1. Architecture & Stack Invariants
- **Last Initialized**: {today}
- **Project**: {p['name']} (v{p['version']}) — {p['summary']}
- **Runtime & Stack**: {p['runtime']}
- **Critical Pinned Dependencies**: {pinned}
- **Knowledge & Spec Locations**:
  - Deep Architecture & Stack Reference: `/dev/rules/CLAUDE.md`
  - Agent Operational & Karpathy Rules: `/dev/rules/AGENTS.md`
  - AST Structural Map: `/.memsearch/memory/REPO_MAP.md`
  - Living Capability Specs & Lessons Learned: `/scrumban-docs/specs/capabilities/`

## 2. Verified Debugging & Build Runbooks
- **Unit Test Command**: `{p['commands']['unit_test']}`
- **Full / Integration Test Command**: `{p['commands']['integ_test']}`
- **Linter Command**: `{p['commands']['lint']}`
"""


def render_seeded_project_md(det: dict[str, Any]) -> str:
    today = dt.date.today().isoformat()
    p = det["project"]
    return f"""# Project Semantic Memory & Current State (`PROJECT.md`)

> Maintained automatically by **MemSearch Advanced Memory Maintenance** (`project_review`) and updated during **Scrumban** iteration transitions.

- **Last Updated**: {today}
- **Project**: {p['name']} (v{p['version']})

## 1. Current Iteration Goal & Active Milestones
- **Iteration Goal**: Workspace onboarded with baked project knowledge (`/dev/rules/`), AST RepoMap (`/.memsearch/memory/REPO_MAP.md`), Spec-Driven Scrumban ledger (`/scrumban-docs/specs/`), and multi-harness skills (`.agents/skills/` & `.claude/skills/`).
- **Active Story Sandboxes**: Inspect `/scrumban-docs/specs/changes/` for in-progress Kanban cards.

## 2. Key Architecture Invariants & Decisions
- Summary: {p['summary']}
- See `/dev/rules/CLAUDE.md` and `/MEMORY.md` for full module boundaries and dependency constraints.

## 3. Pending Technical Debt & Known Risks
- Track capability-specific pitfalls in `/scrumban-docs/specs/capabilities/<domain>/learn/*.md`.

## 4. Immediate Next Steps
- Use `product-discovery-and-prd` or `backlog-and-user-stories` to define the next feature slice, or scaffold a story sandbox in `/scrumban-docs/specs/changes/<story-id>/` via `kanban-and-scrumban-flow`.
"""


def write_file_respecting_mode(path: Path, content: str, overwrite: bool, dry_run: bool) -> str:
    if path.exists() and not overwrite:
        return f"[PRESERVE] {path.as_posix()}"
    if dry_run:
        return f"[DRY-RUN] Would write {path.as_posix()} ({len(content)} bytes)"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(content, encoding="utf-8")
    return f"[WRITE] {path.as_posix()}"


# --- scrumban-docs/ (the Scrumban & agile ledger) vs the project's own docs/ ---
# Mirrors kanban-and-scrumban-flow/scripts/scrumban_paths.py: this skill can be installed without that one.
# Projects onboarded before the move keep a legacy docs/specs/ until --migrate-legacy-docs moves it.

SCRUMBAN_DOCS_ROOT = "scrumban-docs"
SPECS_REL = f"{SCRUMBAN_DOCS_ROOT}/specs"
LEGACY_SPECS_REL = "docs/specs"
# What --migrate-legacy-docs moves from docs/ into scrumban-docs/ (docs/adr, notebooks, benchmarks stay put).
LEGACY_AGILE_DIRS = ("specs", "prd", "backlog", "sprints")
SCRUMBAN_MARKERS = ("scrumban.json", ".scrumban-cards.json", "project-context.md", "changes", "capabilities")


def is_scrumban_specs(path: Path) -> bool:
    return path.is_dir() and any((path / m).exists() for m in SCRUMBAN_MARKERS)


def resolve_specs_rel(target_root: Path) -> str:
    """`scrumban-docs/specs`, or legacy `docs/specs` when only that one holds a Scrumban ledger."""
    if not is_scrumban_specs(target_root / SPECS_REL) and is_scrumban_specs(target_root / LEGACY_SPECS_REL):
        return LEGACY_SPECS_REL
    return SPECS_REL


def legacy_agile_dirs(target_root: Path) -> list[str]:
    """docs/<name> folders --migrate-legacy-docs would move (docs/specs only when it is a Scrumban ledger)."""
    found = []
    for name in LEGACY_AGILE_DIRS:
        src = target_root / "docs" / name
        if name == "specs" and not is_scrumban_specs(src):
            continue
        dst = target_root / SCRUMBAN_DOCS_ROOT / name
        if src.is_dir() and not (dst.exists() and any(dst.iterdir())):
            found.append(f"docs/{name}")
    return found


def localize_specs(text: str, specs_rel: str) -> str:
    """Point generated text at the project's actual specs root (legacy projects keep docs/specs)."""
    return text if specs_rel == SPECS_REL else text.replace(SPECS_REL, specs_rel)


def migrate_legacy_docs(target_root: Path, dry_run: bool) -> list[str]:
    """Move docs/{specs,prd,backlog,sprints} into scrumban-docs/ (git mv when tracked, so history follows)."""
    actions: list[str] = []
    moved_names: list[str] = []
    in_git = (target_root / ".git").exists()
    for rel in legacy_agile_dirs(target_root):
        src = target_root / rel
        dst = target_root / SCRUMBAN_DOCS_ROOT / Path(rel).name
        if dry_run:
            actions.append(f"[DRY-RUN] Would move {rel}/ -> {SCRUMBAN_DOCS_ROOT}/{dst.name}/")
            continue
        dst.parent.mkdir(parents=True, exist_ok=True)
        if dst.is_dir():
            dst.rmdir()  # empty (legacy_agile_dirs skips a non-empty one); else the move would nest src inside it
        moved = False
        if in_git:
            tracked = subprocess.run(["git", "ls-files", "--", rel], cwd=target_root, capture_output=True, text=True)
            if tracked.returncode == 0 and tracked.stdout.strip():
                res = subprocess.run(["git", "mv", rel, dst.relative_to(target_root).as_posix()],
                                     cwd=target_root, capture_output=True, text=True)
                moved = res.returncode == 0
        if not moved:
            shutil.move(str(src), str(dst))
        actions.append(f"[MIGRATE] {rel}/ -> {SCRUMBAN_DOCS_ROOT}/{dst.name}/")
        moved_names.append(dst.name)
    if moved_names:
        actions.extend(retarget_moved_ledger_paths(target_root, moved_names))
    return actions


def retarget_moved_ledger_paths(target_root: Path, moved_names: list[str]) -> list[str]:
    """Point the moved ledger's own files at scrumban-docs/: else protected_paths in scrumban.json guard nothing."""
    moved_re = re.compile(r"(?<![\w-])docs/(" + "|".join(map(re.escape, moved_names)) + r")(?![\w-])")
    specs = target_root / SPECS_REL
    actions: list[str] = []
    cfg_path = specs / "scrumban.json"
    if cfg_path.is_file():
        try:
            cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
        except ValueError:
            cfg = None
            actions.append(f"[MIGRATE-WARN] {SPECS_REL}/scrumban.json is not valid JSON; update its protected_paths by hand")
        paths = cfg.get("protected_paths") if isinstance(cfg, dict) else None
        if isinstance(paths, list) and any(isinstance(x, str) and moved_re.search(x) for x in paths):
            cfg["protected_paths"] = [moved_re.sub(rf"{SCRUMBAN_DOCS_ROOT}/\1", x) if isinstance(x, str) else x for x in paths]
            cfg_path.write_text(json.dumps(cfg, indent=2) + "\n", encoding="utf-8")
            actions.append(f"[MIGRATE] {SPECS_REL}/scrumban.json: protected_paths now point into {SCRUMBAN_DOCS_ROOT}/")
    ctx = specs / "project-context.md"
    text = ctx.read_text(encoding="utf-8", errors="replace") if ctx.is_file() else ""
    if moved_re.search(text):
        ctx.write_text(moved_re.sub(rf"{SCRUMBAN_DOCS_ROOT}/\1", text), encoding="utf-8")
        actions.append(f"[MIGRATE] {SPECS_REL}/project-context.md: paths now point into {SCRUMBAN_DOCS_ROOT}/")
    return actions


# --- dev/rules (generated by onboarding) vs dev/rules-local (owned by the project) ---
# Ownership is decided by folder, as with skills and their -local copies: onboarding
# writes only dev/rules/ and never edits dev/rules-local/. Local rules are indexed
# into a managed block of the root CLAUDE.md / AGENTS.md and win on conflict.

RULES_DIR = Path("dev") / "rules"
RULES_LOCAL_DIR = Path("dev") / "rules-local"
RULES_MANIFEST = ".agent-skills-vn-rules.json"
GENERATED_RULE_TITLES = {
    "CLAUDE.md": "# Project Technical Guide (`dev/rules/CLAUDE.md`)",
    "AGENTS.md": "# Agent Operational Rules (`dev/rules/AGENTS.md`)",
    "CODE_STANDARDS.md": "# Code Standards (`dev/rules/CODE_STANDARDS.md`)",
    "WORKFLOW.md": "# Development Workflow (`dev/rules/WORKFLOW.md`)",
}
LOCAL_BLOCK_START = "<!-- agent-skills-vn:local-rules:start (managed by onboarding; edit dev/rules-local/ instead) -->"
LOCAL_BLOCK_END = "<!-- agent-skills-vn:local-rules:end -->"
CLAUDE_LOCAL_RULE_LINKS = Path(".claude") / "rules" / "rules-local"
# Root CLAUDE.md / AGENTS.md size: SKILL.md target, and the limit verify_onboarding enforces.
ROOT_FILE_SOFT_LIMIT = 80
ROOT_FILE_HARD_LIMIT = 100
# Text only our generated root entrypoints contain (render_root_claude_md / render_root_agents_md).
ROOT_CLAUDE_SIGNATURE = "**Complete baked project documentation lives in `/dev/rules/`"
ROOT_AGENTS_SIGNATURE = "Standing operational instructions and behavioral guardrails for AI coding agents"


def _sha256(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _parse_rule_frontmatter(text: str) -> dict[str, Any]:
    """Read the small YAML subset local rules use: `key: value`, `key: [a, b]` and `- item` lists."""
    if not text.startswith("---"):
        return {}
    end = text.find("\n---", 3)
    if end == -1:
        return {}
    meta: dict[str, Any] = {}
    key = None
    for raw in text[3:end].splitlines():
        line = raw.rstrip()
        if not line.strip() or line.lstrip().startswith("#"):
            continue
        item = re.match(r"^\s+-\s*(.+)$", line)
        if item and key and isinstance(meta.get(key), list):
            meta[key].append(item.group(1).strip().strip("'\""))
            continue
        kv = re.match(r"^([A-Za-z_][\w-]*):\s*(.*)$", line)
        if not kv:
            continue
        key, val = kv.group(1), kv.group(2).strip()
        if val.startswith("[") and val.endswith("]"):
            meta[key] = [v.strip().strip("'\"") for v in val[1:-1].split(",") if v.strip()]
        elif val == "":
            meta[key] = []
        else:
            meta[key] = val.strip("'\"")
    return meta


def discover_local_rules(target_root: Path) -> list[dict[str, Any]]:
    """Every Markdown file under dev/rules-local/, with its optional frontmatter header."""
    local_dir = target_root / RULES_LOCAL_DIR
    rules: list[dict[str, Any]] = []
    if not local_dir.is_dir():
        return rules
    for f in sorted(local_dir.rglob("*.md")):
        text = f.read_text(encoding="utf-8", errors="replace")
        meta = _parse_rule_frontmatter(text)
        title = meta.get("title") if isinstance(meta.get("title"), str) else None
        if not title:
            in_fence = False
            for line in text.splitlines():
                if line.startswith("```"):
                    in_fence = not in_fence
                elif not in_fence and line.startswith("# "):
                    title = line[2:].strip()
                    break
        paths = meta.get("paths")
        rules.append(
            {
                "file": f,
                "rel": f.relative_to(target_root).as_posix(),
                "title": title or f.stem,
                "read_when": meta.get("read_when") if isinstance(meta.get("read_when"), str) else "",
                "paths": [paths] if isinstance(paths, str) else list(paths or []),
                "overrides": meta.get("overrides") if isinstance(meta.get("overrides"), str) else "",
            }
        )
    return rules


def render_local_rules_block(rules: list[dict[str, Any]]) -> str:
    lines = [
        LOCAL_BLOCK_START,
        "## Project-Local Rules (`/dev/rules-local/`)",
        "",
        "Owned by this project; onboarding never edits them. Where they conflict with `/dev/rules/`, they win.",
    ]
    for r in rules:
        extra = []
        if r["overrides"]:
            extra.append(f"refines the generic {r['overrides']}")
        if r["paths"]:
            extra.append("Claude Code auto-loads it for " + ", ".join(f"`{p}`" for p in r["paths"]))
        line = f"- `/{r['rel']}`: {r['title']}"
        if r["read_when"]:
            line += f". Read when {r['read_when']}"
        if extra:
            line += f" ({'; '.join(extra)})"
        lines.append(line)
    if not rules:
        lines.append(
            "- None yet. Add `.md` files there; an optional frontmatter header sets "
            "`title`, `read_when`, `paths` (globs) and `overrides` (a `/dev/rules/` file it refines)."
        )
    lines.append(LOCAL_BLOCK_END)
    return "\n".join(lines) + "\n"


def upsert_managed_block(path: Path, block: str, dry_run: bool) -> str:
    """Replace the managed local-rules block in path, or append it. Touches nothing else in the file."""
    if not path.is_file():
        return f"[SKIP] {path.as_posix()} (missing; no local-rules index written)"
    text = path.read_text(encoding="utf-8")
    start, end = text.find(LOCAL_BLOCK_START), text.find(LOCAL_BLOCK_END)
    if start != -1 and end > start:
        new = text[:start] + block.rstrip("\n") + text[end + len(LOCAL_BLOCK_END):]
    else:
        new = text.rstrip("\n") + "\n\n" + block
    if new == text:
        return f"[OK] {path.as_posix()} (local-rules index current)"
    if dry_run:
        return f"[DRY-RUN] Would update the local-rules index in {path.as_posix()}"
    path.write_text(new, encoding="utf-8")
    return f"[UPDATE] {path.as_posix()} (local-rules index)"


def _with_local_note(name: str, content: str, rules: list[dict[str, Any]]) -> str:
    """Point a generated rule file at the local files that refine it (kept under the title line)."""
    refs = [r["rel"] for r in rules if r["overrides"] == name or Path(r["rel"]).name == name]
    if not refs:
        return content
    first, _, rest = content.partition("\n")
    note = "> **Project-local rules take precedence over this file:** " + ", ".join(f"`/{r}`" for r in refs)
    return f"{first}\n\n{note}\n{rest}"


def _free_local_path(local_dir: Path, name: str, taken: set[Path]) -> Path:
    candidate, i = local_dir / name, 2
    while candidate.exists() or candidate in taken:
        candidate, i = local_dir / f"{Path(name).stem}-{i}{Path(name).suffix}", i + 1
    return candidate


def bake_dev_rules(
    target_root: Path,
    renderers: dict[str, Any],
    overwrite: bool,
    replace_hand_written: bool,
    rename_local: bool,
    dry_run: bool,
) -> tuple[list[str], bool, list[dict[str, Any]]]:
    """Write the generated dev/rules files without ever clobbering the project's own rules.

    renderers maps each generated file name to a zero-argument callable returning its
    content. Returns (actions, blocked, local_rules).
    - A hand-written file in dev/rules/ is CONFLICT if it has a generated name (kept,
      ours not written), else UNMANAGED. --rename-local moves it to dev/rules-local/.
    - A generated file is tracked by hash in dev/rules/.agent-skills-vn-rules.json:
      unedited ones are refreshed in every mode; ones refined since (Phase 4 agent
      synthesis, or by hand) are kept unless overwrite is set.
    """
    rules_dir = target_root / RULES_DIR
    local_dir = target_root / RULES_LOCAL_DIR
    manifest_path = rules_dir / RULES_MANIFEST
    manifest = json.loads(manifest_path.read_text(encoding="utf-8")) if manifest_path.is_file() else {}
    tracked: dict[str, str] = manifest.setdefault("files", {})
    actions: list[str] = []
    blocked = False
    conflicted: set[str] = set()
    moved: set[str] = set()
    taken: set[Path] = set()

    for f in sorted(rules_dir.glob("*.md")) if rules_dir.is_dir() else []:
        name = f.name
        title = GENERATED_RULE_TITLES.get(name)
        if name in tracked or (title and f.read_text(encoding="utf-8", errors="replace").startswith(title)):
            continue
        rel = f.relative_to(target_root).as_posix()
        if rename_local:
            dst = _free_local_path(local_dir, name, taken)
            taken.add(dst)
            moved.add(name)
            if not dry_run:
                dst.parent.mkdir(parents=True, exist_ok=True)
                f.rename(dst)
            actions.append(f"[RULES-RENAME] {rel} -> {dst.relative_to(target_root).as_posix()}")
        elif name in renderers and replace_hand_written:
            actions.append(f"[RULES-REPLACE] {rel} is hand-written; replacing it (--force / backup mode)")
        elif name in renderers:
            blocked = True
            conflicted.add(name)
            actions.append(
                f"[RULES-CONFLICT] {rel} is the project's own file; kept, and the generated one was not written. "
                "Rerun with --rename-local to move it to dev/rules-local/ (or --force to replace it)"
            )
        else:
            actions.append(f"[RULES-UNMANAGED] {rel} was not generated by onboarding; move it to dev/rules-local/ (--rename-local does) so the index lists it")

    local_rules = discover_local_rules(target_root)

    for name, render in renderers.items():
        if name in conflicted:
            continue
        path = rules_dir / name
        content = _with_local_note(name, render(), local_rules)
        new_hash = _sha256(content)
        exists = path.is_file() and name not in moved
        cur_hash = _sha256(path.read_text(encoding="utf-8")) if exists else None
        recorded = tracked.get(name)
        if exists and cur_hash == new_hash:
            tracked[name] = new_hash
            actions.append(f"[OK] {path.as_posix()}")
            continue
        if exists and recorded is None and not overwrite:
            actions.append(f"[PRESERVE] {path.as_posix()} (written by an older onboarding, not tracked yet; --force regenerates it)")
            continue
        if exists and recorded is not None and cur_hash != recorded and not overwrite:
            actions.append(f"[PRESERVE] {path.as_posix()} (refined since it was generated; kept, --force regenerates it)")
            continue
        verb = "REFRESH" if exists and cur_hash == recorded else "WRITE"
        if dry_run:
            actions.append(f"[DRY-RUN] Would {verb.lower()} {path.as_posix()}")
            continue
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(content, encoding="utf-8")
        tracked[name] = new_hash
        actions.append(f"[{verb}] {path.as_posix()}")

    if not dry_run:
        rules_dir.mkdir(parents=True, exist_ok=True)
        manifest_path.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return actions, blocked, local_rules


def sync_claude_local_rule_links(target_root: Path, local_rules: list[dict[str, Any]], dry_run: bool) -> list[str]:
    """Symlink path-scoped local rules into .claude/rules/rules-local/ so Claude Code loads them on demand.

    Only rules that declare `paths:` are linked: an unscoped rule there would load in
    every session. Only symlinks pointing into dev/rules-local/ are ever removed.
    """
    link_dir = target_root / CLAUDE_LOCAL_RULE_LINKS
    local_root = (target_root / RULES_LOCAL_DIR).resolve()
    wanted = {
        link_dir / r["file"].relative_to(target_root / RULES_LOCAL_DIR): r["file"].resolve()
        for r in local_rules
        if r["paths"]
    }
    actions: list[str] = []
    if link_dir.is_dir():
        for link in sorted(link_dir.rglob("*")):
            if link.is_symlink() and link not in wanted:
                try:
                    points_local = Path(os.path.realpath(link)).is_relative_to(local_root)
                except OSError:
                    points_local = False
                if points_local or not link.exists():
                    if not dry_run:
                        link.unlink()
                    actions.append(f"[RULES-UNLINK] {link.relative_to(target_root).as_posix()}")
    for link, target in sorted(wanted.items()):
        if link.is_symlink() and link.resolve() == target:
            continue
        if link.exists() or link.is_symlink():
            actions.append(f"[RULES-SKIP] {link.relative_to(target_root).as_posix()} exists and is not ours")
            continue
        if not dry_run:
            link.parent.mkdir(parents=True, exist_ok=True)
            try:
                os.symlink(os.path.relpath(target, link.parent), link)
            except OSError as exc:
                actions.append(f"[RULES-SKIP] could not symlink {link.relative_to(target_root).as_posix()}: {exc}")
                continue
        actions.append(f"[RULES-LINK] {link.relative_to(target_root).as_posix()} -> {target.relative_to(target_root.resolve()).as_posix()}")
    return actions


def ensure_gitkeep(dir_path: Path, dry_run: bool) -> str:
    gk = dir_path / ".gitkeep"
    if dir_path.is_dir() and any(dir_path.iterdir()):
        return f"[OK] {dir_path.as_posix()}/"
    if dry_run:
        return f"[DRY-RUN] Would create {gk.as_posix()}"
    dir_path.mkdir(parents=True, exist_ok=True)
    gk.write_text("", encoding="utf-8")
    return f"[MKDIR] {dir_path.as_posix()}/"


def create_backup(target_root: Path, dry_run: bool) -> Path:
    stamp = dt.datetime.now().strftime("%Y%m%d_%H%M%S")
    backup_dir = target_root / f"onboarding_backup_{stamp}"
    items_to_backup = [
        "CLAUDE.md",
        "AGENTS.md",
        "MEMORY.md",
        ".memsearch.toml",
        "dev/rules",
        "dev/rules-local",
        SPECS_REL,
        LEGACY_SPECS_REL,
        ".memsearch",
    ]
    if dry_run:
        return backup_dir

    backup_dir.mkdir(parents=True, exist_ok=True)
    copied: list[str] = []
    for rel in items_to_backup:
        src = target_root / rel
        if not src.exists():
            continue
        dst = backup_dir / rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        if src.is_dir():
            shutil.copytree(src, dst, dirs_exist_ok=True)
        else:
            shutil.copy2(src, dst)
        copied.append(rel)

    info_text = (
        "Onboarding Workspace Backup\n"
        "===========================\n"
        f"Timestamp: {stamp}\n"
        f"Target Root: {target_root.as_posix()}\n"
        f"Backed Up Items ({len(copied)}):\n"
        + "\n".join(f"  - {c}" for c in copied)
        + "\n\nRestore Instructions:\n"
        f"  Copy contents from {backup_dir.name}/ back into the repository root.\n"
    )
    (backup_dir / "BACKUP_INFO.txt").write_text(info_text, encoding="utf-8")
    return backup_dir


def update_gitignore(target_root: Path, dry_run: bool) -> str:
    gitignore = target_root / ".gitignore"
    marker = "# Agent Onboarding & Memory State"
    block = """
# ============================================
# Agent Onboarding & Memory State
# ============================================
# Personal developer profile, local Honcho outbox watermark & MCP credentials
.memsearch/USER.md
.memsearch/.maintenance-state.json
.memsearch/.honcho-sync-state.json
mcp_honcho_config.json
.claude/dev.local.md

# Local derived vector DB files (rebuildable via `memsearch index`)
*.db
.memsearch/milvus.db*
volumes/

# Timestamped onboarding backups
onboarding_backup_*/

# Keep shared project rules, living specs, and canonical memory tracked
!CLAUDE.md
!AGENTS.md
!MEMORY.md
!dev/rules/
!dev/rules-local/
!scrumban-docs/
"""
    existing = gitignore.read_text(encoding="utf-8", errors="ignore") if gitignore.is_file() else ""
    if marker in existing:
        return f"[OK] {gitignore.as_posix()} (already configured)"
    if dry_run:
        return f"[DRY-RUN] Would append onboarding rules to {gitignore.as_posix()}"
    with gitignore.open("a", encoding="utf-8") as fh:
        if existing and not existing.endswith("\n"):
            fh.write("\n")
        fh.write(block)
    return f"[UPDATE] {gitignore.as_posix()}"


def verify_onboarding(
    target_root: Path,
    embedding: str | None = None,
    embedding_model: str = "",
    skills_repo_root: Path | None = None,
) -> tuple[int, int, list[dict[str, Any]]]:
    """Run the 9-point onboarding readiness check."""
    checks: list[dict[str, Any]] = []

    # 1. Root CLAUDE.md and AGENTS.md exist and are concise (<100 lines) with no placeholders
    c_md = target_root / "CLAUDE.md"
    a_md = target_root / "AGENTS.md"
    c1_ok = False
    c1_detail = "Missing CLAUDE.md or AGENTS.md"
    if c_md.is_file() and a_md.is_file():
        c_txt = c_md.read_text(encoding="utf-8", errors="ignore")
        a_txt = a_md.read_text(encoding="utf-8", errors="ignore")
        c_lines = len(c_txt.splitlines())
        a_lines = len(a_txt.splitlines())
        has_placeholder = "{{" in c_txt or "{{" in a_txt
        c1_ok = (c_lines < ROOT_FILE_HARD_LIMIT) and (a_lines < ROOT_FILE_HARD_LIMIT) and not has_placeholder
        c1_detail = f"CLAUDE.md ({c_lines} lines), AGENTS.md ({a_lines} lines), placeholders={has_placeholder}"
    checks.append({"id": 1, "name": "Root CLAUDE.md & AGENTS.md entrypoints", "passed": c1_ok, "detail": c1_detail})

    # 2. dev/rules/*.md exist
    rule_files = ["CLAUDE.md", "AGENTS.md", "CODE_STANDARDS.md", "WORKFLOW.md"]
    missing_rules = [f for f in rule_files if not (target_root / "dev" / "rules" / f).is_file()]
    checks.append(
        {
            "id": 2,
            "name": "Baked rules in dev/rules/{CLAUDE,AGENTS,CODE_STANDARDS,WORKFLOW}.md",
            "passed": len(missing_rules) == 0,
            "detail": "All 4 files present" if not missing_rules else f"Missing: {', '.join(missing_rules)}",
        }
    )

    # 3. scrumban-docs/specs/ Living Spec & Scrumban ledger exists (and no legacy dev/todo or dev/tasks)
    specs_root = target_root / resolve_specs_rel(target_root)
    has_specs = (
        (specs_root / "project-context.md").is_file()
        and (specs_root / "capabilities").is_dir()
        and (specs_root / "changes").is_dir()
        and (specs_root / "archive").is_dir()
    )
    has_legacy = (target_root / "dev" / "todo").is_dir() or (target_root / "dev" / "tasks").is_dir()
    checks.append(
        {
            "id": 3,
            "name": f"Scrumban Spec Ledger in {resolve_specs_rel(target_root)}/ (zero legacy dev/todo clutter)",
            "passed": has_specs and not has_legacy,
            "detail": f"{resolve_specs_rel(target_root)} ready={has_specs}, legacy_todo_present={has_legacy}",
        }
    )

    # 4. .memsearch/memory/REPO_MAP.md exists
    repomap = target_root / ".memsearch" / "memory" / "REPO_MAP.md"
    rm_ok = repomap.is_file() and repomap.stat().st_size > 20
    checks.append(
        {
            "id": 4,
            "name": "AST Structural Map (.memsearch/memory/REPO_MAP.md)",
            "passed": rm_ok,
            "detail": f"Size: {repomap.stat().st_size} bytes" if repomap.is_file() else "Missing REPO_MAP.md",
        }
    )

    # 5. MemSearch canonical files exist
    mem_files = ["MEMORY.md", ".memsearch.toml", ".memsearch/PROJECT.md", ".memsearch/USER.md"]
    missing_mem = [f for f in mem_files if not (target_root / f).is_file()]
    checks.append(
        {
            "id": 5,
            "name": "MemSearch configuration & canonical Markdown stores",
            "passed": len(missing_mem) == 0,
            "detail": "MEMORY.md, .memsearch.toml, PROJECT.md, USER.md present"
            if not missing_mem
            else f"Missing: {', '.join(missing_mem)}",
        }
    )

    # 6. .agents/skills/ populated (Antigravity & JetBrains Air)
    ag_skills = list((target_root / ".agents" / "skills").glob("*/SKILL.md")) if (target_root / ".agents" / "skills").is_dir() else []
    checks.append(
        {
            "id": 6,
            "name": "Antigravity & JetBrains Air skills (.agents/skills/)",
            "passed": len(ag_skills) > 0,
            "detail": f"{len(ag_skills)} skill(s) installed",
        }
    )

    # 7. .claude/skills/ populated (Claude Code)
    cl_skills = list((target_root / ".claude" / "skills").glob("*/SKILL.md")) if (target_root / ".claude" / "skills").is_dir() else []
    checks.append(
        {
            "id": 7,
            "name": "Anthropic Claude Code skills (.claude/skills/)",
            "passed": len(cl_skills) > 0,
            "detail": f"{len(cl_skills)} skill(s) installed",
        }
    )

    # 8. .gitignore configured
    gi = target_root / ".gitignore"
    gi_ok = gi.is_file() and "# Agent Onboarding & Memory State" in gi.read_text(encoding="utf-8", errors="ignore")
    checks.append(
        {
            "id": 8,
            "name": ".gitignore configured for shared rules vs. local state",
            "passed": gi_ok,
            "detail": "Onboarding block present" if gi_ok else "Missing onboarding block in .gitignore",
        }
    )

    # 9. memsearch RESOLVES the intended provider + a per-project collection (not just "files exist")
    root = skills_repo_root or Path(__file__).resolve().parents[4]
    try:
        cfg_mod = load_sibling_module("configure_memory", resolve_memory_script("configure_memory.py", root))
    except (OSError, ImportError, AttributeError, FileNotFoundError):
        cfg_mod = None
    if cfg_mod is None or not hasattr(cfg_mod, "verify_memsearch"):
        checks.append({"id": 9, "name": "memsearch resolves provider & per-project collection", "passed": False,
                       "detail": "memory-systems-advisor/scripts/configure_memory.py not found or outdated"})
    else:
        model = embedding_model or ("embeddinggemma-2:740m-q8_0" if embedding == "ollama" else "")
        sub = cfg_mod.verify_memsearch(target_root, embedding, model)
        checks.append({
            "id": 9,
            "name": "memsearch resolves provider & per-project collection",
            "passed": all(c["passed"] for c in sub),
            "detail": "; ".join(f"{'PASS' if c['passed'] else 'FAIL'} {c['detail']}" for c in sub)
                      + ("" if all(c["passed"] for c in sub) else
                         " | fix: uv tool install 'memsearch[<provider>]' && memsearch config set embedding.provider <provider> "
                         "(or re-run onboarding with --apply-global)"),
        })

    passed = sum(1 for c in checks if c["passed"])
    return passed, len(checks), checks


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Project Onboarding, Knowledge Baking & Multi-Harness Setup Controller."
    )
    parser.add_argument(
        "--target-root",
        default=".",
        help="Target repository root directory to onboard or inspect (default: current directory)",
    )
    parser.add_argument(
        "--skills-repo-root",
        default="",
        help="Path to Agent-Skills-VN repository root (auto-detected from script location by default)",
    )
    parser.add_argument(
        "--detect",
        action="store_true",
        help="Inspect target repository, onboarding state, manifest metadata, and recommended skill categories",
    )
    parser.add_argument(
        "--verify",
        action="store_true",
        help="Run the 9-point onboarding readiness verification suite and exit",
    )
    parser.add_argument(
        "--mode",
        choices=["fresh", "preserve", "backup", "refresh-knowledge"],
        default="",
        help="Onboarding lifecycle mode (auto-selects 'fresh' for new repos or 'preserve' for existing repos if omitted)",
    )
    parser.add_argument(
        "--interactive",
        action="store_true",
        help="Prompt interactively in the terminal to choose skill categories",
    )
    parser.add_argument(
        "--categories",
        default="",
        help="Comma-separated Agent-Skills-VN categories to install (defaults to recommended stack categories)",
    )
    parser.add_argument(
        "--all-skills",
        action="store_true",
        help="Install all 7 Agent-Skills-VN skill categories into .agents/skills and .claude/skills",
    )
    parser.add_argument(
        "--skill-install-mode",
        choices=["copy", "symlink"],
        default="copy",
        help="How to install skills into .agents/skills and .claude/skills (default: copy)",
    )
    parser.add_argument(
        "--embedding",
        choices=["onnx", "ollama"],
        default=None,
        help="MemSearch embedding provider (default: onnx when onboarding; use ollama for embeddinggemma-2:740m-q8_0). "
             "NOTE: this is a GLOBAL memsearch setting (the project .memsearch.toml ignores it): see --apply-global. "
             "With --verify and no value, only the silent 'openai' fallback is flagged.",
    )
    parser.add_argument(
        "--embedding-model",
        default="",
        help="Explicit embedding model (defaults to embeddinggemma-2:740m-q8_0 when --embedding=ollama)",
    )
    parser.add_argument(
        "--apply-global",
        action="store_true",
        help="Install memsearch[<embedding>] with uv and run `memsearch config set` for the provider/model, then run an "
             "index+search smoke test in the per-project collection. Writes OUTSIDE the repo (~/.local/bin, "
             "~/.memsearch/config.toml). Off by default: the exact commands are printed instead.",
    )
    parser.add_argument(
        "--allow-provider-switch",
        action="store_true",
        help="With --apply-global: allow changing an already-set GLOBAL embedding provider (shared by ALL projects; "
             "their existing collections must then be re-indexed)",
    )
    parser.add_argument(
        "--global-maintenance",
        action="store_true",
        help="With --apply-global: also enable the PROJECT.md/USER.md maintenance plugins GLOBALLY (affects every project)",
    )
    parser.add_argument(
        "--honcho",
        choices=["none", "cloud", "selfhosted"],
        default="none",
        help="Optional out-of-band Honcho configuration mode (default: none for 100%% offline-first; cloud or selfhosted scaffolds mcp_honcho_config.json)",
    )
    parser.add_argument(
        "--honcho-workspace",
        default="personal-agent-workspace",
        help="Honcho workspace ID when --honcho is cloud or selfhosted (default: personal-agent-workspace)",
    )
    parser.add_argument(
        "--enable-stop-hook",
        action="store_true",
        help="Opt-in: add `scrumban_spec.py verify-gate --hook` to .claude/settings.json",
    )
    parser.add_argument(
        "--rename-local",
        action="store_true",
        help="Keep the project's own same-named skills as <name>-local and move its hand-written dev/rules/ files to dev/rules-local/, then install ours",
    )
    parser.add_argument(
        "--migrate-legacy-docs",
        action="store_true",
        help="Move a Scrumban ledger in docs/specs/ (and docs/prd, docs/backlog, docs/sprints) into scrumban-docs/; "
             "without it a legacy project keeps docs/specs/ and generated files point there",
    )
    parser.add_argument("--force", action="store_true", help="Force overwrite existing files (and same-named skills) even in preserve mode")
    parser.add_argument("--dry-run", action="store_true", help="Print planned actions without modifying disk")
    parser.add_argument("--json", action="store_true", help="Emit detection or verification report as JSON")
    args = parser.parse_args()

    target_root = Path(args.target_root).resolve()
    skills_repo_root = (
        Path(args.skills_repo_root).resolve()
        if args.skills_repo_root
        else Path(__file__).resolve().parents[4]
    )

    if not target_root.is_dir():
        print(f"[ERROR] Target root directory does not exist: {target_root}", file=sys.stderr)
        return 1

    det = detect_project_state(target_root, skills_repo_root)

    if args.detect:
        if args.json:
            print(json.dumps(det, indent=2))
        else:
            p = det["project"]
            print(f"=== Project Onboarding Detection: {p['name']} (v{p['version']}) ===")
            print(f"Target Root        : {det['target_root']}")
            print(f"Setup State        : {det['setup_state']} ({det['signal_count']}/7 onboarding signals present)")
            print(f"Runtime & Stack    : {p['runtime']} | Frameworks: {', '.join(p['frameworks']) or 'general'}")
            print(f"License            : {p['license']}")
            print(f"Source Extensions  : {', '.join(p['scan']['detected_extensions'])}")
            print(f"Pinned Constraints : {', '.join(p['pinned_dependencies'][:5]) or 'none'}")
            print(f"Recommended Skills : {', '.join(det['recommended_skill_categories'])}")
        return 0

    if args.verify and not args.mode:
        passed, total, checks = verify_onboarding(target_root, args.embedding, args.embedding_model, skills_repo_root)
        score = round((passed / max(total, 1)) * 100)
        if args.json:
            print(json.dumps({"passed": passed, "total": total, "score": score, "checks": checks}, indent=2))
        else:
            print(f"=== Onboarding Readiness Verification ({passed}/{total} — {score}%) ===")
            for c in checks:
                tag = "PASS" if c["passed"] else "FAIL"
                print(f"  [{tag}] Check {c['id']}/{total}: {c['name']} ({c['detail']})")
        return 0 if passed == total else 1

    # Determine lifecycle mode
    mode = args.mode
    if not mode:
        mode = "fresh" if det["setup_state"] == "FRESH" else "preserve"

    # Determine skill categories to install
    if args.all_skills:
        selected_categories = list(ALL_CATEGORIES)
    elif args.categories:
        selected_categories = [c.strip() for c in args.categories.split(",") if c.strip() in ALL_CATEGORIES]
    elif args.interactive:
        selected_categories = prompt_skill_categories_interactive(det["recommended_skill_categories"])
    else:
        selected_categories = list(det["recommended_skill_categories"])

    # Validate .claude/settings.json before writing anything, so a broken file aborts cleanly
    if args.enable_stop_hook:
        try:
            load_claude_settings(target_root)
        except ValueError as exc:
            print(f"[ERROR] {exc}", file=sys.stderr)
            print(
                "Onboarding aborted; nothing was written. Fix the file (strict JSON: no comments or trailing "
                "commas) and re-run, or drop --enable-stop-hook and add this entry under \"hooks\".\"Stop\" "
                f"yourself:\n{json.dumps(STOP_HOOK_ENTRY, indent=2)}",
                file=sys.stderr,
            )
            return 2

    actions: list[str] = []

    # Load sibling helper modules
    repomap_script = resolve_memory_script("generate_repomap.py", skills_repo_root)
    cfg_mem_script = resolve_memory_script("configure_memory.py", skills_repo_root)
    install_script = skills_repo_root / "scripts" / "install_skills.py"

    repomap_mod = load_sibling_module("generate_repomap", repomap_script)
    cfg_mem_mod = load_sibling_module("configure_memory", cfg_mem_script)
    install_mod = load_sibling_module("install_skills", install_script)

    if args.rename_local and args.skill_install_mode == "symlink":
        print("[ERROR] --rename-local needs --skill-install-mode copy (symlinked installs are not tracked in the manifest).", file=sys.stderr)
        return 2

    # Mode: backup -> archive first, then treat as fresh overwrite
    if mode == "backup":
        bdir = create_backup(target_root, args.dry_run)
        actions.append(f"[BACKUP] Created archive at {bdir.as_posix()}")

    overwrite_rules = args.force or (mode in {"fresh", "backup"})

    # Scrumban & agile ledger lives in scrumban-docs/; a docs/specs/ ledger from before the move stays unless asked.
    migrated = list(det["legacy_agile_dirs"]) if args.migrate_legacy_docs else []
    if args.migrate_legacy_docs:
        actions.extend(migrate_legacy_docs(target_root, args.dry_run))
    elif det["legacy_agile_dirs"]:
        actions.append(
            f"[LEGACY] {', '.join(d + '/' for d in det['legacy_agile_dirs'])} predate scrumban-docs/; kept in place "
            "(generated files point at them). Re-run with --migrate-legacy-docs to move them"
        )
    specs_rel = SPECS_REL if args.migrate_legacy_docs else resolve_specs_rel(target_root)

    def loc(text: str) -> str:
        return localize_specs(text, specs_rel)

    # Step 1: Generate AST RepoMap (.memsearch/memory/REPO_MAP.md)
    repomap_out = target_root / ".memsearch" / "memory" / "REPO_MAP.md"
    if repomap_mod and hasattr(repomap_mod, "build_ast_repomap"):
        if args.dry_run:
            actions.append(f"[DRY-RUN] Would generate AST RepoMap -> {repomap_out.as_posix()}")
        elif overwrite_rules or mode == "refresh-knowledge" or not repomap_out.is_file():
            count, _ = repomap_mod.build_ast_repomap(
                root=target_root,
                output_md=repomap_out,
                extensions=det["project"]["scan"]["detected_extensions"],
                require_grep_ast=False,
            )
            actions.append(f"[REPOMAP] Mapped {count} file(s) -> {repomap_out.as_posix()}")
        else:
            actions.append(f"[PRESERVE] {repomap_out.as_posix()}")

    layers = summarize_repomap_layers(repomap_out)

    # Save extracted facts snapshot on refresh-knowledge (and fresh/backup)
    facts_json_path = target_root / ".memsearch" / "extracted_repo_facts.json"
    if mode == "refresh-knowledge":
        snapshot_payload = {
            "refreshed_at": dt.datetime.now().isoformat(),
            "project": det["project"],
            "ast_layers": layers,
        }
        actions.append(
            write_file_respecting_mode(
                facts_json_path,
                json.dumps(snapshot_payload, indent=2) + "\n",
                overwrite=True,
                dry_run=args.dry_run,
            )
        )
        print(f"=== Onboarding Mode: {mode} ===")
        for act in actions:
            print(f"  {act}")
        return 0

    # Step 2: Scaffold MemSearch (.memsearch.toml, MEMORY.md, PROJECT.md, USER.md, daily log)
    if cfg_mem_mod:
        diag = det.get("host_memory_diagnostics", {})
        milvus_uri = "http://localhost:19530" if diag.get("is_native_windows") else "~/.memsearch/milvus.db"
        embedding = args.embedding or "onnx"
        emb_model = args.embedding_model or ("embeddinggemma-2:740m-q8_0" if embedding == "ollama" else "")
        # The project .memsearch.toml only carries keys memsearch honors there (batch_size, chunking, indexing, watch).
        # Provider/model/Milvus URI are GLOBAL and are NOT written to it (they would be silently ignored).
        toml_text = cfg_mem_mod.render_memsearch_toml(embedding_provider=embedding)
        actions.append(write_file_respecting_mode(target_root / ".memsearch.toml", toml_text, overwrite_rules, args.dry_run))
        collection = cfg_mem_mod.derive_collection_name(target_root)
        batch = 16 if embedding == "ollama" else 32
        actions.append(f"[GLOBAL] memsearch needs a GLOBAL install + config (project file cannot carry the provider); collection={collection}")
        if args.apply_global:
            for line in cfg_mem_mod.apply_global_embedding(
                embedding, emb_model, batch, args.global_maintenance, args.dry_run, milvus_uri,
                args.allow_provider_switch,
            ):
                actions.append(f"[GLOBAL] {line}")
        else:
            _w = cfg_mem_mod.provider_switch_warning(embedding)
            if _w:
                actions.append(f"[WARNING] {_w}")
            for cmd in cfg_mem_mod.global_setup_commands(embedding, emb_model, batch, args.global_maintenance, milvus_uri):
                actions.append(f"[MANUAL] {shlex.join(cmd)}")
            actions.append("[MANUAL] (or re-run with --apply-global to execute the commands above)")
        actions.append(write_file_respecting_mode(target_root / ".memsearch" / "USER.md", cfg_mem_mod.render_user_md(), overwrite_rules, args.dry_run))

    actions.append(write_file_respecting_mode(target_root / "MEMORY.md", loc(render_seeded_memory_md(det)), overwrite_rules, args.dry_run))
    actions.append(write_file_respecting_mode(target_root / ".memsearch" / "PROJECT.md", loc(render_seeded_project_md(det)), overwrite_rules, args.dry_run))

    # Initialize local Honcho outbox watermark file for offline-safe Hook/Cron queuing
    honcho_state_path = target_root / ".memsearch" / ".honcho-sync-state.json"
    actions.append(
        write_file_respecting_mode(
            honcho_state_path,
            json.dumps({"synced_archives": [], "pending_archives": [], "last_synced_at": None,
                        "collection": cfg_mem_mod.derive_collection_name(target_root) if cfg_mem_mod else None}, indent=2) + "\n",
            overwrite=False,
            dry_run=args.dry_run,
        )
    )
    # Pre-existing state file (preserve mode): add the project key if absent. Honcho session ID == memsearch collection.
    if cfg_mem_mod and not args.dry_run and honcho_state_path.is_file():
        try:
            _st = json.loads(honcho_state_path.read_text(encoding="utf-8"))
            if isinstance(_st, dict) and not _st.get("collection"):
                _st["collection"] = cfg_mem_mod.derive_collection_name(target_root)
                honcho_state_path.write_text(json.dumps(_st, indent=2) + "\n", encoding="utf-8")
        except (OSError, ValueError):
            pass

    if args.honcho in {"cloud", "selfhosted"} and cfg_mem_mod and hasattr(cfg_mem_mod, "render_honcho_mcp_json"):
        api_url = "http://localhost:8000" if args.honcho == "selfhosted" else "https://api.honcho.dev"
        mcp_json = cfg_mem_mod.render_honcho_mcp_json(args.honcho_workspace, api_url)
        actions.append(write_file_respecting_mode(target_root / "mcp_honcho_config.json", mcp_json, overwrite_rules, args.dry_run))

    today_str = dt.date.today().isoformat()
    today_log = target_root / ".memsearch" / "memory" / f"{today_str}.md"
    actions.append(
        write_file_respecting_mode(
            today_log,
            f"# Session Memory Log ({today_str})\n\n- Onboarded workspace (`mode={mode}`) for {det['project']['name']}.\n",
            overwrite=False,
            dry_run=args.dry_run,
        )
    )

    # Step 3: Scaffold Spec-Driven Scrumban Ledger in scrumban-docs/specs/
    specs_root = target_root / specs_rel
    actions.append(
        write_file_respecting_mode(
            specs_root / "project-context.md",
            loc(render_specs_project_context_md(det)),
            overwrite_rules,
            args.dry_run,
        )
    )
    actions.append(
        write_file_respecting_mode(
            specs_root / "scrumban.json",
            loc(render_scrumban_config_json(det)),
            overwrite_rules,
            args.dry_run,
        )
    )
    if args.enable_stop_hook:
        actions.append(configure_claude_stop_hook(target_root, args.dry_run))
    for sub in ("capabilities", "changes", "archive"):
        actions.append(ensure_gitkeep(specs_root / sub, args.dry_run))

    # Step 4: Bake Root CLAUDE.md, Root AGENTS.md & dev/rules/{CLAUDE,AGENTS,CODE_STANDARDS,WORKFLOW}.md
    actions.append(write_file_respecting_mode(target_root / "CLAUDE.md", loc(render_root_claude_md(det)), overwrite_rules, args.dry_run))
    actions.append(write_file_respecting_mode(target_root / "AGENTS.md", loc(render_root_agents_md(det)), overwrite_rules, args.dry_run))

    # dev/rules/ is ours (hash-tracked); dev/rules-local/ is the project's (never edited, indexed, wins on conflict)
    rule_actions, rules_blocked, local_rules = bake_dev_rules(
        target_root,
        {
            "CLAUDE.md": lambda: loc(render_dev_rules_claude_md(det, layers)),
            "AGENTS.md": lambda: loc(render_dev_rules_agents_md(det, selected_categories)),
            "CODE_STANDARDS.md": lambda: loc(render_dev_rules_code_standards_md(det)),
            "WORKFLOW.md": lambda: loc(render_dev_rules_workflow_md(det)),
        },
        overwrite=overwrite_rules,
        replace_hand_written=args.force or mode == "backup",
        rename_local=args.rename_local,
        dry_run=args.dry_run,
    )
    actions.extend(rule_actions)
    actions.append(ensure_gitkeep(target_root / RULES_LOCAL_DIR, args.dry_run))
    block = render_local_rules_block(local_rules)
    for root_file in ("CLAUDE.md", "AGENTS.md"):
        actions.append(upsert_managed_block(target_root / root_file, block, args.dry_run))
        rf = target_root / root_file
        n_lines = len(rf.read_text(encoding="utf-8", errors="replace").splitlines()) if rf.is_file() else 0
        if n_lines >= ROOT_FILE_SOFT_LIMIT:
            actions.append(
                f"[RULES-WARN] {root_file} is {n_lines} lines ({len(local_rules)} local rule(s) in its index); "
                f"keep it under {ROOT_FILE_SOFT_LIMIT} (verification fails at {ROOT_FILE_HARD_LIMIT}). "
                "Tell the user: merge related files in dev/rules-local/, or trim the rest of the root file"
            )
    actions.extend(sync_claude_local_rule_links(target_root, local_rules, args.dry_run))
    if install_mod and hasattr(install_mod, "find_references") and local_rules:
        # References still aimed at dev/rules/<name> for a rule that lives in dev/rules-local/ now reach
        # the generated file (or nothing). List them; rewriting is the project's call.
        stale = sorted({f"dev/rules/{Path(r['rel']).name}" for r in local_rules})
        # Skip what onboarding itself writes (it means our dev/rules files) and the .claude/rules symlinks
        # (their targets in dev/rules-local/ are scanned directly).
        skip = [target_root / RULES_DIR, target_root / CLAUDE_LOCAL_RULE_LINKS, target_root / ".memsearch",
                target_root / ".claude" / "skills", target_root / ".agents" / "skills",
                *target_root.glob("onboarding_backup_*")]
        ours = {"MEMORY.md", f"{specs_rel}/project-context.md"}
        for root_file, signature in (("CLAUDE.md", ROOT_CLAUDE_SIGNATURE), ("AGENTS.md", ROOT_AGENTS_SIGNATURE)):
            f = target_root / root_file
            if f.is_file() and signature in f.read_text(encoding="utf-8", errors="replace"):
                ours.add(root_file)
        refs = install_mod.find_references(target_root, stale, skip=skip)
        for old in stale:
            refs[old] = [ref for ref in refs[old] if ref.rsplit(":", 1)[0] not in ours]
            if refs[old]:
                local_rel = next(r["rel"] for r in local_rules if Path(r["rel"]).name == Path(old).name)
                actions.append(
                    f"[RULES-REFS] {len(refs[old])} reference(s) to {old} may mean /{local_rel}: "
                    + ", ".join(refs[old][:10]) + (" ..." if len(refs[old]) > 10 else "")
                )

    # After --migrate-legacy-docs: fix the moved paths in root files onboarding wrote (preserve mode keeps them),
    # then list every other file that still names them; rewriting those is the project's call.
    if migrated and not args.dry_run:
        moved_re = re.compile(r"(?<![\w-])docs/(" + "|".join(Path(m).name for m in migrated) + r")(?![\w-])")
        for root_file, signature in (("CLAUDE.md", ROOT_CLAUDE_SIGNATURE), ("AGENTS.md", ROOT_AGENTS_SIGNATURE)):
            f = target_root / root_file
            text = f.read_text(encoding="utf-8", errors="replace") if f.is_file() else ""
            if signature in text and moved_re.search(text):
                f.write_text(moved_re.sub(rf"{SCRUMBAN_DOCS_ROOT}/\1", text), encoding="utf-8")
                actions.append(f"[MIGRATE] {root_file}: paths now point into {SCRUMBAN_DOCS_ROOT}/")
        # A .memsearch.toml from before the move excludes only docs/specs/{changes,archive}: retarget it.
        toml = target_root / ".memsearch.toml"
        toml_text = toml.read_text(encoding="utf-8", errors="replace") if toml.is_file() else ""
        if moved_re.search(toml_text) and f"{SPECS_REL}/" not in toml_text:
            toml.write_text(moved_re.sub(rf"{SCRUMBAN_DOCS_ROOT}/\1", toml_text), encoding="utf-8")
            actions.append(f"[MIGRATE] .memsearch.toml: excludes now point into {SCRUMBAN_DOCS_ROOT}/")
        if install_mod and hasattr(install_mod, "find_references"):
            skip = [target_root / SCRUMBAN_DOCS_ROOT, target_root / ".memsearch", target_root / ".claude" / "skills",
                    target_root / ".agents" / "skills", *target_root.glob("onboarding_backup_*")]
            for old, hits in install_mod.find_references(target_root, migrated, skip=skip).items():
                hits = [h for h in hits if not h.startswith(".memsearch.toml:")]  # handled above (legacy excludes kept)
                if hits:
                    actions.append(
                        f"[MIGRATE-REFS] {len(hits)} reference(s) to {old}/ may mean {SCRUMBAN_DOCS_ROOT}/{Path(old).name}/: "
                        + ", ".join(hits[:10]) + (" ..." if len(hits) > 10 else "")
                    )

    # Step 5: Install selected skill categories into both .agents/skills and .claude/skills.
    # Never overwrites a skill the project already has: same code path as install_skills.py --sync,
    # which records ours (and the project's own skills, separately) in <target>/.agent-skills-vn.json.
    skills_blocked = False
    if install_mod and hasattr(install_mod, "sync_target"):
        skills_src_root = skills_repo_root / "skills"
        sources = [s for cat in selected_categories for s in install_mod.discover_skills(skills_src_root, category=cat)]
        all_names = {d.name for _, d in install_mod.discover_skills(skills_src_root)}
        harness_dirs = [target_root / ".agents" / "skills", target_root / ".claude" / "skills"]
        rename_map = (
            install_mod.plan_local_renames(harness_dirs, sources, all_names, skills_repo_root) if args.rename_local else {}
        )
        for harness_dir in harness_dirs:
            rel = harness_dir.relative_to(target_root).as_posix()
            if args.skill_install_mode == "symlink":
                for _, sdir in sources:
                    dst = harness_dir / sdir.name
                    if dst.is_symlink() and dst.resolve() == sdir.resolve():
                        continue
                    status = install_mod.install_skill(sdir, dst, "symlink", args.force, args.dry_run)
                    if status.startswith("SKIP"):
                        skills_blocked = True
                        actions.append(f"[SKILLS-CONFLICT] {rel}/{sdir.name}: already exists; left untouched")
                continue
            results, _ = install_mod.sync_target(
                harness_dir, sources, all_names, skills_repo_root, args.force, args.dry_run, rename_map
            )
            for name, action, detail in results:
                if action in install_mod.BLOCKING_ACTIONS:
                    skills_blocked = True
                    actions.append(f"[SKILLS-{action}] {rel}/{name}: {detail}")
                elif action in ("RENAME", "NAME-CLASH"):
                    actions.append(f"[SKILLS-{action}] {rel}/{name}: {detail}")
        actions.append(
            f"[SKILLS] Synced {len(sources)} skill(s) across {len(selected_categories)} categories "
            f"({', '.join(selected_categories)}) -> .agents/skills/ & .claude/skills/"
        )
        if rename_map:
            refs = install_mod.find_references(
                target_root, sorted(rename_map), skip=[d / n for d in harness_dirs for n in all_names]
            )
            for old, new in sorted(rename_map.items()):
                actions.append(
                    f"[SKILLS-REFS] {old} -> {new}: {len(refs[old])} reference(s) still name '{old}' and now reach our skill: "
                    + ", ".join(refs[old][:10]) + (" ..." if len(refs[old]) > 10 else "")
                )
        if skills_blocked:
            actions.append(
                "[SKILLS] Your existing skills were left untouched. Keep yours as <name>-local and install ours with: "
                f"python {skills_repo_root.as_posix()}/scripts/install_skills.py --sync --project-root {target_root.as_posix()} "
                "--rename-local   (or rerun onboarding with --rename-local; --force replaces yours)"
            )

    # Step 6: Configure .gitignore
    actions.append(update_gitignore(target_root, args.dry_run))

    # Step 7: Register project in global MemSearch Scrumban registry (fail-open)
    if not args.dry_run and os.environ.get("SCRUMBAN_NO_GLOBAL_REGISTER", "").strip() not in {"1", "true", "yes"}:
        try:
            gdir_override = os.environ.get("SCRUMBAN_GLOBAL_DIR", "").strip()
            gdir = Path(gdir_override).expanduser().resolve() if gdir_override else (Path.home() / ".memsearch").resolve()
            gdir.mkdir(parents=True, exist_ok=True)
            reg_path = gdir / "scrumban-projects.json"
            reg_data: dict[str, Any] = {"projects": {}}
            if reg_path.is_file():
                loaded = json.loads(reg_path.read_text(encoding="utf-8"))
                if isinstance(loaded, dict) and isinstance(loaded.get("projects"), dict):
                    reg_data = loaded
            key = target_root.resolve().as_posix()
            reg_data["projects"][key] = {
                "name": det["project"]["name"],
                "repo_root": key,
                "specs_dir": specs_root.resolve().as_posix(),
                "has_memsearch": True,
                "last_seen": dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            }
            reg_path.write_text(json.dumps(reg_data, indent=2, sort_keys=True) + "\n", encoding="utf-8")
            actions.append(f"[REGISTRY] Registered project in {reg_path.as_posix()}")
        except (OSError, ValueError):
            pass

    print(f"=== Onboarding Execution Complete (mode={mode}) ===")
    for act in actions:
        print(f"  {act}")

    if not args.dry_run and args.apply_global and cfg_mem_mod:
        # Smoke test in the per-project collection (cwd=target_root: memsearch reads ./.memsearch.toml relative to it)
        coll = cfg_mem_mod.derive_collection_name(target_root)
        paths = [p for p in ("MEMORY.md", ".memsearch/memory", "dev/rules", "dev/rules-local", f"{specs_rel}/capabilities") if (target_root / p).exists()]
        rc_i, out_i = cfg_mem_mod._run_memsearch(["index", *paths, "-c", coll], cwd=target_root, timeout=1800)
        rc_s, out_s = cfg_mem_mod._run_memsearch(["search", det["project"]["name"], "-c", coll, "--top-k", "1"], cwd=target_root)
        ok = rc_i == 0 and rc_s == 0 and "Result" in out_s
        print(f"\n[SMOKE] memsearch index+search in collection {coll}: {'OK' if ok else 'FAILED'}")
        if not ok:
            print(f"  index rc={rc_i}: {out_i[-200:]}\n  search rc={rc_s}: {out_s[-200:]}")

    if not args.dry_run:
        passed, total, checks = verify_onboarding(target_root, args.embedding, args.embedding_model, skills_repo_root)
        score = round((passed / max(total, 1)) * 100)
        print(f"\n=== Verification Summary: {passed}/{total} Checks Passed ({score}%) ===")
        for c in checks:
            tag = "PASS" if c["passed"] else "FAIL"
            print(f"  [{tag}] {c['name']}: {c['detail']}")
        if skills_blocked:
            print("\n[SKILLS] Some skills were not installed because the project already has its own; see [SKILLS-CONFLICT] above.")
        if rules_blocked:
            print("\n[RULES] Some dev/rules files were not written because the project has its own; see [RULES-CONFLICT] above.")
        return 0 if passed == total and not skills_blocked and not rules_blocked else 1

    return 0


if __name__ == "__main__":
    sys.exit(main())
