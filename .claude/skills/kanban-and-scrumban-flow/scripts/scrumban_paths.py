"""Where the Scrumban/agile ledger lives in a project. Imported by the Scrumban scripts; not run directly.

Everything the workflow owns sits under `scrumban-docs/` so it never mixes with a project's own `docs/`:

    scrumban-docs/specs/     cards (changes/), capabilities/, archive/, metrics/, triage/, scrumban.json
    scrumban-docs/prd/       Lean PRDs
    scrumban-docs/backlog/   story maps and ranked backlogs
    scrumban-docs/sprints/   sprint plans, reviews and retros

Projects onboarded before the move keep working from `docs/specs/`, but only when that folder carries
Scrumban markers: a project's own `docs/specs/` (OpenAPI files, design specs) is never taken for ours.
"""

from __future__ import annotations

from pathlib import Path

DOCS_ROOT = "scrumban-docs"
SPECS_REL = f"{DOCS_ROOT}/specs"
LEGACY_DOCS_ROOT = "docs"
LEGACY_SPECS_REL = f"{LEGACY_DOCS_ROOT}/specs"
DOCS_ROOT_NAMES = frozenset({DOCS_ROOT, LEGACY_DOCS_ROOT})

# Files or folders only the Scrumban workflow creates inside its specs root.
SCRUMBAN_MARKERS = ("scrumban.json", ".scrumban-cards.json", "project-context.md", "changes", "capabilities")


def is_scrumban_specs(path: Path) -> bool:
    """True when `path` is a Scrumban specs root (has at least one marker), not just any `specs/` folder."""
    return path.is_dir() and any((path / m).exists() for m in SCRUMBAN_MARKERS)


def specs_rel_for(repo_root: Path) -> str:
    """Repo-relative specs root: `scrumban-docs/specs`, or legacy `docs/specs` when only that one is a ledger.

    An empty or marker-less `scrumban-docs/specs/` never hides a real legacy ledger.
    """
    if not is_scrumban_specs(repo_root / SPECS_REL) and is_scrumban_specs(repo_root / LEGACY_SPECS_REL):
        return LEGACY_SPECS_REL
    return SPECS_REL


def two_ledgers_warning(repo_root: Path) -> str:
    """Non-empty when both scrumban-docs/specs/ and a legacy docs/specs/ ledger exist (one hides the other)."""
    if is_scrumban_specs(repo_root / SPECS_REL) and is_scrumban_specs(repo_root / LEGACY_SPECS_REL):
        return (
            f"[WARN] Two Scrumban ledgers: {SPECS_REL}/ is used and {LEGACY_SPECS_REL}/ is ignored. "
            "Move the legacy one with onboard_project.py --migrate-legacy-docs, or merge it by hand."
        )
    return ""


def specs_dir_for(repo_root: Path) -> Path:
    return repo_root / specs_rel_for(repo_root)


def find_specs_dir(repo_root: Path) -> Path | None:
    """The project's Scrumban specs root if it has one (new or legacy layout), else None."""
    path = specs_dir_for(repo_root)
    return path if path.is_dir() else None


def repo_root_for(specs_root: Path) -> Path:
    """`<repo>/scrumban-docs/specs` or `<repo>/docs/specs` -> `<repo>`; a custom `<repo>/specs` -> `<repo>`."""
    return specs_root.parent.parent if specs_root.parent.name in DOCS_ROOT_NAMES else specs_root.parent


def default_specs_dir(cwd: Path | None = None) -> str:
    """Default for every `--specs-dir` flag: resolved against the working directory, like the old `docs/specs`."""
    return specs_rel_for((cwd or Path.cwd()).resolve())


def specs_rel_of(specs_root: Path) -> str:
    """Repo-relative posix path of an absolute specs root (falls back to the new default layout)."""
    try:
        return specs_root.resolve().relative_to(repo_root_for(specs_root).resolve()).as_posix()
    except ValueError:
        return SPECS_REL
