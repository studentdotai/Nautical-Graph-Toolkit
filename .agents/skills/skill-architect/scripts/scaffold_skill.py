#!/usr/bin/env python3
"""Cross-platform Agent Skill Scaffolder (`scaffold_skill.py`).

Generates a compliant Agent Skill directory structure adhering to the Unified
Anthropic, OpenAI, and Google / Antigravity (`agentskills.io`) Three-Level
Progressive Disclosure standard.

Works identically on Windows, macOS, and Linux using Python 3.10+ stdlib only.

Usage examples:
  python skills/agent-engineering/skill-architect/scripts/scaffold_skill.py my-new-skill \
    --target-root skills/agent-engineering \
    --display-name "My New Skill" \
    --short-description "Concise 25-120 char UI summary for skill cards" \
    --description "Architects and validates X. Use when Y. Do not use for Z (use sibling-skill)." \
    --references core-patterns,verification-guide \
    --with-assets --with-scripts
"""

from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

NAME_RE = re.compile(r"^[a-z0-9]+(?:-[a-z0-9]+)*$")
MAX_NAME_LEN = 64
MAX_DESC_LEN = 1024


def normalize_slug(raw: str) -> str:
    """Normalize a string into lowercase hyphen-case."""
    slug = raw.strip().lower()
    slug = re.sub(r"[^a-z0-9]+", "-", slug)
    slug = re.sub(r"-+", "-", slug).strip("-")
    return slug


def default_title_from_slug(slug: str) -> str:
    """Convert a hyphen-case slug into a Title Case display name."""
    acronyms = {"api": "API", "ui": "UI", "ux": "UX", "seo": "SEO", "geo": "GEO", "aso": "ASO", "cro": "CRO", "tdd": "TDD", "rca": "RCA", "prd": "PRD", "gtm": "GTM", "ssr": "SSR", "orm": "ORM", "jwt": "JWT", "sql": "SQL"}
    words = []
    for part in slug.split("-"):
        words.append(acronyms.get(part, part.capitalize()))
    return " ".join(words)


def build_openai_yaml(skill_name: str, display_name: str, short_description: str, default_prompt: str | None = None) -> str:
    """Render compliant `agents/openai.yaml` content."""
    if not default_prompt:
        default_prompt = f"Use ${skill_name} to design, implement, or audit tasks in this domain."
    elif f"${skill_name}" not in default_prompt:
        default_prompt = f"Use ${skill_name} — {default_prompt}"

    safe_display = display_name.replace('"', '\\"')
    safe_short = short_description.replace('"', '\\"')
    safe_prompt = default_prompt.replace('"', '\\"')

    return (
        "interface:\n"
        f'  display_name: "{safe_display}"\n'
        f'  short_description: "{safe_short}"\n'
        f'  default_prompt: "{safe_prompt}"\n'
        "policy:\n"
        "  allow_implicit_invocation: true\n"
    )


def build_reference_markdown(ref_slug: str, skill_title: str) -> str:
    """Render a >100-line-ready reference template with a Table of Contents."""
    ref_title = default_title_from_slug(ref_slug)
    return f"""# {ref_title} ({skill_title})

## Table of Contents
- [1. Overview & Operational Scope](#1-overview--operational-scope)
- [2. Decision Matrix & Canonical Patterns](#2-decision-matrix--canonical-patterns)
- [3. Implementation Contracts & Code Examples](#3-implementation-contracts--code-examples)
- [4. Edge Cases, Anti-Patterns & Troubleshooting](#4-edge-cases-anti-patterns--troubleshooting)
- [5. Verification Checklist](#5-verification-checklist)

---

## 1. Overview & Operational Scope

Document the high-leverage domain rules, invariants, and architectural constraints that the unskilled baseline model would otherwise get wrong or omit.

---

## 2. Decision Matrix & Canonical Patterns

| Scenario / Symptom (When A) | Canonical Pattern (Do B) | Banned Anti-Pattern (Never C) | Verification (Verify D) |
| :--- | :--- | :--- | :--- |
| Primary domain scenario 1 | Apply explicit pattern B | Avoid legacy/unsafe pattern C | Run deterministic verification D |
| Primary domain scenario 2 | Apply explicit pattern F | Avoid fragile workaround G | Assert expected output state H |

---

## 3. Implementation Contracts & Code Examples

Provide copy-ready, verified production code patterns demonstrating the non-obvious decisions:

```python
# GOOD: Explicit, verified domain implementation pattern
```

---

## 4. Edge Cases, Anti-Patterns & Troubleshooting

1. **Edge Case 1**: Root cause and deterministic mitigation.
2. **Edge Case 2**: Root cause and deterministic mitigation.
3. **Edge Case 3**: Root cause and deterministic mitigation.

---

## 5. Verification Checklist

- [ ] Invariant 1 verified against target runtime.
- [ ] Edge cases covered by automated assertions.
"""


def build_skill_md(
    skill_name: str,
    display_name: str,
    description: str,
    ref_slugs: list[str],
    with_assets: bool,
    with_scripts: bool,
) -> str:
    """Render a compliant 7-section `SKILL.md` file."""
    ref_rows = []
    for rslug in ref_slugs:
        rtitle = default_title_from_slug(rslug)
        ref_rows.append(
            f"| [references/{rslug}.md](references/{rslug}.md) | Working on {rtitle.lower()} patterns, decision matrices, or edge-case troubleshooting. |"
        )
    if with_assets:
        ref_rows.append(
            "| [assets/starter-template.md](assets/starter-template.md) | Generating a standardized output artifact from the canonical template. |"
        )
    if with_scripts:
        ref_rows.append(
            f"| [scripts/helper_tool.py](scripts/helper_tool.py) | Running deterministic cross-platform checks or automation for `{skill_name}`. |"
        )
    ref_table_body = "\n".join(ref_rows) if ref_rows else "| *(Add reference links here)* | *(Specify when to load)* |"

    # Wrap description cleanly in YAML folded block
    return f"""---
name: {skill_name}
description: >-
  {description}
---

# {display_name}

> [!IMPORTANT]
> **Critical Domain Overrides**
> 1. **Enforce Canonical Boundaries**: Follow the explicit decision tables below rather than generic pre-training defaults.
> 2. **Write for Baseline Delta**: Apply deterministic patterns and concrete output contracts; never leave ambiguous placeholders in production artifacts.
> 3. **Verify Before Completion**: Execute the verification steps and report command outcomes truthfully before declaring the task complete.

---

## When to Use & Scope Boundaries

Activate this skill when working on tasks matching `{skill_name}` capabilities and triggers.

| Task or Need | Action / Delegate To |
| :--- | :--- |
| Core `{skill_name}` workflows, implementation patterns, and audits | **Stay in `{skill_name}`** |
| System-wide module boundaries, ADRs, or OpenAPI 3.1 contracts | Delegate to `software-architecture-and-design` |
| Authoring or refactoring Agent Skills (`SKILL.md`, `references/`, `scripts/`) | Delegate to `skill-architect` |

---

## Core Workflow

### Phase 1: Context Discovery & Classification
1. **Inspect Workspace Artifacts First**: Discover relevant project files, configurations, and conventions automatically before asking the user.
2. **Select the Execution Path**: Match the input scope to the decision table below.

| Scenario / Symptom (When A) | Canonical Action (Do B) | Banned Anti-Pattern (Never C) | Verification (Verify D) |
| :--- | :--- | :--- | :--- |
| Primary workflow scenario 1 | Execute pattern B | Never use legacy/unsafe pattern C | Verify with deterministic check D |
| Primary workflow scenario 2 | Execute pattern F | Never bypass boundary validation G | Confirm output matches contract H |

### Phase 2: Implementation & Output Scaling
1. **Apply Idiomatic Implementation Patterns**: Enforce strict typing, explicit error handling, and clean module boundaries.
2. **Scale Output to Request Size**:
   - **Focused / Single-File Request**: Deliver the direct implementation or targeted fix concisely.
   - **Broad / Multi-Module Request**: Execute the full phased workflow and produce the complete structured artifact.

### Phase 3: Deterministic Verification & No-Op Guardrails
1. **Preserve Already-Compliant Code**: If inspected code already satisfies all invariants, report compliance and leave it untouched.
2. **Run Verification Checks**: Execute the test suite or validation script and cite the exact output.

---

## Reference Library (Progressive Disclosure)

Load the specific reference guide, template, or script below only when needed for the active sub-task:

| Reference / Asset / Script | Read or Run When... |
| :--- | :--- |
{ref_table_body}

---

## Common Gotchas & Anti-Patterns

1. **Skipping Workspace Discovery**: Asking the user to supply file paths that can be discovered directly in the repository wastes turns and breaks flow.
2. **Using OS-Specific Paths or Shell Syntax**: Always use forward slashes (`/`) in relative links and cross-platform tooling so workflows succeed on Windows, macOS, and Linux.
3. **Over-Engineering Small Inputs**: Do not force a heavyweight multi-page report onto a trivial single-function question; scale output depth to the problem size.
4. **Silent Verification Claims**: Never claim tests or linters passed without executing the command and checking the exit status.
5. **Leaking Internal Implementation Details Across Boundaries**: Keep public interfaces narrow and hide internal state/persistence mechanics inside the owning module.

---

## Verification & Completion Checklist

Before declaring the task complete, verify all of the following:

- [ ] **Scope & Boundaries Respected**: Solution addresses the target requirement without introducing unrelated scope creep.
- [ ] **Invariants & Decision Rules Applied**: All critical overrides and decision table rules are satisfied.
- [ ] **Verification Executed**: Relevant tests, linters, or audit commands were run and reported truthfully.
"""


def scaffold_skill(
    skill_name: str,
    target_root: Path,
    display_name: str | None = None,
    short_description: str | None = None,
    description: str | None = None,
    references: list[str] | None = None,
    with_assets: bool = False,
    with_scripts: bool = False,
    force: bool = False,
) -> Path:
    """Create a complete, validation-ready skill directory."""
    slug = normalize_slug(skill_name)
    if not slug or not NAME_RE.match(slug):
        raise ValueError(f"Invalid skill name '{skill_name}'. Must match ^[a-z0-9]+(?:-[a-z0-9]+)*$")
    if len(slug) > MAX_NAME_LEN:
        raise ValueError(f"Skill name '{slug}' length ({len(slug)}) exceeds {MAX_NAME_LEN} chars.")

    skill_dir = target_root.resolve() / slug
    if skill_dir.exists() and not force:
        raise FileExistsError(f"Skill directory already exists: {skill_dir} (use --force to overwrite)")

    title = (display_name or default_title_from_slug(slug)).strip()
    short_desc = (
        short_description
        or f"Production patterns, workflows, and verification gates for {title}"
    ).strip()
    if len(short_desc) < 25:
        short_desc = f"{short_desc} — reusable agent workflows and guardrails"
    if len(short_desc) > 120:
        short_desc = short_desc[:117].rstrip() + "..."

    full_desc = (
        description
        or (
            f"Architects, implements, and verifies {title} workflows, patterns, and quality gates. "
            f"Use when designing, implementing, refactoring, or auditing {title.lower()} tasks and artifacts. "
            f"Do not use for unrelated domain tasks or authoring Agent Skills (use skill-architect)."
        )
    ).strip()

    if "use when" not in full_desc.lower():
        full_desc += f" Use when working on {title.lower()} tasks."
    if "do not use" not in full_desc.lower() and "don't use" not in full_desc.lower():
        full_desc += " Do not use for authoring Agent Skills (use skill-architect)."
    if len(full_desc) > MAX_DESC_LEN:
        raise ValueError(f"Description length ({len(full_desc)}) exceeds {MAX_DESC_LEN} chars.")

    ref_slugs = [normalize_slug(r) for r in (references or ["core-patterns-and-workflows"]) if normalize_slug(r)]

    # Create directories
    (skill_dir / "agents").mkdir(parents=True, exist_ok=True)
    (skill_dir / "references").mkdir(parents=True, exist_ok=True)

    # Write agents/openai.yaml
    openai_yaml_path = skill_dir / "agents" / "openai.yaml"
    openai_yaml_path.write_text(
        build_openai_yaml(slug, title, short_desc),
        encoding="utf-8",
    )

    # Write references/*.md
    for rslug in ref_slugs:
        ref_path = skill_dir / "references" / f"{rslug}.md"
        ref_path.write_text(build_reference_markdown(rslug, title), encoding="utf-8")

    # Optional assets/
    if with_assets:
        assets_dir = skill_dir / "assets"
        assets_dir.mkdir(parents=True, exist_ok=True)
        (assets_dir / "starter-template.md").write_text(
            f"# {title} — Output Artifact Template\n\n## 1. Context & Scope\n\n## 2. Decisions & Findings\n\n## 3. Verification Summary\n",
            encoding="utf-8",
        )

    # Optional scripts/
    if with_scripts:
        scripts_dir = skill_dir / "scripts"
        scripts_dir.mkdir(parents=True, exist_ok=True)
        (scripts_dir / "helper_tool.py").write_text(
            '#!/usr/bin/env python3\n'
            f'"""Cross-platform helper utility for {slug}."""\n\n'
            'from __future__ import annotations\n'
            'import argparse\n'
            'import sys\n\n'
            'def main() -> int:\n'
            f'    parser = argparse.ArgumentParser(description="Helper CLI for {slug}")\n'
            '    parser.parse_args()\n'
            f'    print("[OK] {slug} helper executed successfully.")\n'
            '    return 0\n\n'
            'if __name__ == "__main__":\n'
            '    sys.exit(main())\n',
            encoding="utf-8",
        )

    # Write SKILL.md
    skill_md_path = skill_dir / "SKILL.md"
    skill_md_path.write_text(
        build_skill_md(slug, title, full_desc, ref_slugs, with_assets, with_scripts),
        encoding="utf-8",
    )

    return skill_dir


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Scaffold a new cross-vendor Agent Skill (Anthropic, OpenAI Codex, Google Antigravity)."
    )
    parser.add_argument("skill_name", help="Skill slug in lowercase hyphen-case (e.g., my-new-skill)")
    parser.add_argument(
        "--target-root",
        default="skills/agent-engineering",
        help="Parent directory where the skill folder will be created (default: skills/agent-engineering)",
    )
    parser.add_argument("--display-name", help="Human-readable display title (default: derived from skill_name)")
    parser.add_argument("--short-description", help="25-120 char summary for agents/openai.yaml")
    parser.add_argument(
        "--description",
        help="Full YAML frontmatter description (must include 'Use when...' and 'Do not use...')",
    )
    parser.add_argument(
        "--references",
        default="core-patterns-and-workflows",
        help="Comma-separated list of reference slugs to generate in references/ (default: core-patterns-and-workflows)",
    )
    parser.add_argument("--with-assets", action="store_true", help="Create assets/starter-template.md")
    parser.add_argument("--with-scripts", action="store_true", help="Create scripts/helper_tool.py")
    parser.add_argument("--force", action="store_true", help="Overwrite target skill directory if it already exists")
    args = parser.parse_args()

    ref_list = [r.strip() for r in args.references.split(",") if r.strip()]
    try:
        created_dir = scaffold_skill(
            skill_name=args.skill_name,
            target_root=Path(args.target_root),
            display_name=args.display_name,
            short_description=args.short_description,
            description=args.description,
            references=ref_list,
            with_assets=args.with_assets,
            with_scripts=args.with_scripts,
            force=args.force,
        )
    except (ValueError, FileExistsError) as exc:
        print(f"[ERROR] {exc}", file=sys.stderr)
        return 1

    print(f"[OK] Scaffolded skill at: {created_dir.as_posix()}")
    for item in sorted(created_dir.rglob("*")):
        if item.is_file():
            print(f"  - {item.relative_to(created_dir).as_posix()}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
