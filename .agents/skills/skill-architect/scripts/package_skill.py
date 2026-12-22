#!/usr/bin/env python3
"""Cross-platform Agent Skill Packager & Evaluation Workspace Initializer (`package_skill.py`).

Provides two deterministic workflows:
1. `--init-eval <workspace-dir>`: Initializes a structured TDD evaluation
   workspace (`evals.json`, `grading_rubric.md`, and `iteration-1/eval-1/`
   `with_skill` vs. `without_skill` output directories) for parallel subagent
   pressure testing.
2. `--output-dir <dist-dir>`: Runs `audit_skill.py` preflight checks and bundles
   a validated skill folder into a clean, cross-platform `.skill` or `.zip`
   archive with normalized POSIX paths.

Works identically on Windows, macOS, and Linux using Python 3.10+ stdlib only.

Usage examples:
  # Initialize a TDD subagent evaluation workspace
  python skills/agent-engineering/skill-architect/scripts/package_skill.py \
    skills/agent-engineering/skill-architect --init-eval ./eval-workspace

  # Package a validated skill into a distributable .skill archive
  python skills/agent-engineering/skill-architect/scripts/package_skill.py \
    skills/agent-engineering/skill-architect --output-dir ./dist --format skill
"""

from __future__ import annotations

import argparse
import json
import sys
import zipfile
from pathlib import Path

# Allow importing audit_single_skill from sibling script
SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from audit_skill import audit_single_skill  # noqa: E402

EXCLUDED_DIRS = {"__pycache__", ".git", ".pytest_cache", ".mypy_cache", ".ruff_cache", "node_modules"}
EXCLUDED_FILES = {".DS_Store", "Thumbs.db", "desktop.ini"}
EXCLUDED_SUFFIXES = {".pyc", ".pyo", ".pyd"}


def init_eval_workspace(skill_dir: Path, workspace_dir: Path) -> Path:
    """Create a structured TDD subagent evaluation workspace (`with_skill` vs `without_skill`)."""
    skill_dir = skill_dir.resolve()
    skill_name = skill_dir.name
    workspace_dir = workspace_dir.resolve()

    eval_1_dir = workspace_dir / "iteration-1" / "eval-1-core-baseline-delta"
    (eval_1_dir / "without_skill" / "outputs").mkdir(parents=True, exist_ok=True)
    (eval_1_dir / "with_skill" / "outputs").mkdir(parents=True, exist_ok=True)

    evals_json_path = workspace_dir / "evals.json"
    if not evals_json_path.exists():
        evals_payload = {
            "skill_name": skill_name,
            "skill_path": skill_dir.as_posix(),
            "evals": [
                {
                    "id": 1,
                    "eval_name": "eval-1-core-baseline-delta",
                    "prompt": (
                        f"Realistic task prompt testing whether '{skill_name}' improves architectural "
                        "decisions, edge-case handling, and verification under time/sunk-cost pressure."
                    ),
                    "pressures": ["time_urgency", "sunk_cost", "pragmatic_shortcut"],
                    "expected_output": "Complete, verified artifact adhering to the skill's critical overrides and output contract.",
                    "assertions": [
                        {
                            "id": "assert-01-critical-overrides",
                            "text": "Output obeys all > [!IMPORTANT] domain overrides from SKILL.md",
                        },
                        {
                            "id": "assert-02-decision-table",
                            "text": "Agent selects the canonical pattern from the skill's decision table instead of hedging",
                        },
                        {
                            "id": "assert-03-verification",
                            "text": "Agent executes and cites the verification checklist before claiming completion",
                        },
                    ],
                }
            ],
        }
        evals_json_path.write_text(json.dumps(evals_payload, indent=2) + "\n", encoding="utf-8")

    eval_metadata_path = eval_1_dir / "eval_metadata.json"
    if not eval_metadata_path.exists():
        eval_metadata_path.write_text(
            json.dumps(
                {
                    "eval_id": 1,
                    "eval_name": "eval-1-core-baseline-delta",
                    "without_skill_outputs": "without_skill/outputs",
                    "with_skill_outputs": "with_skill/outputs",
                    "grading": [],
                },
                indent=2,
            )
            + "\n",
            encoding="utf-8",
        )

    rubric_path = workspace_dir / "grading_rubric.md"
    if not rubric_path.exists():
        rubric_path.write_text(
            f"""# TDD Subagent Evaluation Rubric: `{skill_name}`

## 1. Execution Protocol (`RED` vs. `GREEN`)

1. **Launch Baseline Run (`without_skill` — RED)**:
   - Spawn a subagent with the prompt in `evals.json` and **no skill loaded**.
   - Save its artifacts and transcript notes to `iteration-1/eval-1-core-baseline-delta/without_skill/outputs/`.
   - Record every shortcut, missing invariant, or rationalization verbatim.
2. **Launch Skilled Run (`with_skill` — GREEN)**:
   - Spawn a subagent with the identical prompt, instructing it to read `{skill_dir.as_posix()}/SKILL.md` first.
   - Save its artifacts to `iteration-1/eval-1-core-baseline-delta/with_skill/outputs/`.

## 2. Head-to-Head Comparison Table

| Assertion ID | Baseline (`without_skill`) | Treatment (`with_skill`) | Evidence / Delta Notes |
| :--- | :--- | :--- | :--- |
| `assert-01-critical-overrides` | PASS / FAIL | PASS / FAIL | |
| `assert-02-decision-table` | PASS / FAIL | PASS / FAIL | |
| `assert-03-verification` | PASS / FAIL | PASS / FAIL | |
""",
            encoding="utf-8",
        )

    return workspace_dir


def should_exclude(path: Path) -> bool:
    for part in path.parts:
        if part in EXCLUDED_DIRS:
            return True
    if path.name in EXCLUDED_FILES or path.suffix.lower() in EXCLUDED_SUFFIXES:
        return True
    return False


def package_skill_archive(
    skill_dir: Path,
    output_dir: Path,
    archive_format: str = "skill",
    skip_audit: bool = False,
) -> Path:
    """Validate and bundle a skill directory into a `.skill` or `.zip` archive."""
    skill_dir = skill_dir.resolve()
    if not (skill_dir / "SKILL.md").is_file():
        raise FileNotFoundError(f"Missing SKILL.md in {skill_dir}")

    if not skip_audit:
        report = audit_single_skill(skill_dir)
        if not report.passed:
            err_list = "\n  - ".join(report.errors)
            raise ValueError(f"Skill '{skill_dir.name}' failed preflight audit:\n  - {err_list}")

    output_dir = output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    ext = "skill" if archive_format == "skill" else "zip"
    archive_path = output_dir / f"{skill_dir.name}.{ext}"

    with zipfile.ZipFile(archive_path, mode="w", compression=zipfile.ZIP_DEFLATED) as zf:
        for file_path in sorted(skill_dir.rglob("*")):
            if not file_path.is_file():
                continue
            rel = file_path.relative_to(skill_dir)
            if should_exclude(rel):
                continue
            arcname = f"{skill_dir.name}/{rel.as_posix()}"
            zf.write(file_path, arcname=arcname)

    return archive_path


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Initialize TDD evaluation workspaces or package validated Agent Skills into .skill/.zip archives."
    )
    parser.add_argument("skill_dir", help="Path to the skill directory containing SKILL.md")
    parser.add_argument(
        "--init-eval",
        metavar="WORKSPACE_DIR",
        help="Initialize a structured TDD subagent evaluation workspace at WORKSPACE_DIR",
    )
    parser.add_argument(
        "--output-dir",
        metavar="DIST_DIR",
        help="Package the validated skill into an archive inside DIST_DIR",
    )
    parser.add_argument(
        "--format",
        choices=["skill", "zip"],
        default="skill",
        help="Archive extension when using --output-dir (default: skill)",
    )
    parser.add_argument(
        "--skip-audit",
        action="store_true",
        help="Skip preflight audit_skill.py check before packaging",
    )
    args = parser.parse_args()

    if not args.init_eval and not args.output_dir:
        parser.error("Specify at least one action: --init-eval WORKSPACE_DIR and/or --output-dir DIST_DIR")

    skill_path = Path(args.skill_dir).resolve()
    try:
        if args.init_eval:
            ws = init_eval_workspace(skill_path, Path(args.init_eval))
            print(f"[OK] Initialized evaluation workspace at: {ws.as_posix()}")
            for item in sorted(ws.rglob("*")):
                if item.is_file():
                    print(f"  - {item.relative_to(ws).as_posix()}")

        if args.output_dir:
            archive = package_skill_archive(
                skill_dir=skill_path,
                output_dir=Path(args.output_dir),
                archive_format=args.format,
                skip_audit=args.skip_audit,
            )
            print(f"[OK] Packaged skill archive: {archive.as_posix()} ({archive.stat().st_size} bytes)")
    except (FileNotFoundError, ValueError) as exc:
        print(f"[ERROR] {exc}", file=sys.stderr)
        return 1

    return 0


if __name__ == "__main__":
    sys.exit(main())
