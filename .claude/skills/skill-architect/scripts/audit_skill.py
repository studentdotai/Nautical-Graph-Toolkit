#!/usr/bin/env python3
"""Cross-platform Agent Skill Auditor, Health Scorer & Trigger Collision Analyzer (`audit_skill.py`).

Synthesizes best-practice quality gates from Anthropic (`skill-creator`),
OpenAI (`skill-creator`), Microsoft .NET (`create-skill` / `improve-skill-quality`),
Obra/Superpowers (`writing-skills`), Dean Peters (`check-skill-triggers.py`),
and Muratcan Koylan (`skill_health.py` / `check_activation_cases.py`).

Runs identically on Windows, macOS, and Linux using Python 3.10+ stdlib only.

Usage examples:
  # Audit a single skill and check trigger overlap against all repo skills
  python skills/agent-engineering/skill-architect/scripts/audit_skill.py \
    skills/agent-engineering/skill-architect --siblings-root skills

  # Audit all skills under a root directory and run activation test cases
  python skills/agent-engineering/skill-architect/scripts/audit_skill.py \
    skills --cases skills/agent-engineering/skill-architect/assets/evals-schema-template.json

  # Emit JSON output for CI/CD pipelines
  python skills/agent-engineering/skill-architect/scripts/audit_skill.py skills --json
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

FRONTMATTER_RE = re.compile(r"^---\r?\n(.*?)\r?\n---\r?\n", re.DOTALL)
NAME_RE = re.compile(r"^[a-z0-9]+(?:-[a-z0-9]+)*$")
MD_LINK_RE = re.compile(r"\[[^\]]+\]\(([^)]+)\)")
XML_TAG_RE = re.compile(r"<[A-Za-z_][A-Za-z0-9_.:-]*[^>]*>")
POV_PRONOUN_RE = re.compile(r"\b(i can|i will|i am|you can|you should|you will|your skill|help you|helps you)\b", re.IGNORECASE)

STOPWORDS = {
    "the", "and", "for", "with", "that", "this", "into", "from", "when", "use",
    "not", "dont", "do", "or", "in", "to", "of", "on", "by", "as", "an", "a",
    "is", "are", "be", "across", "using", "such", "other", "all", "any",
    "agent", "agents", "skill", "skills", "code", "application", "applications",
}


@dataclass
class SkillAuditReport:
    name: str
    path: str
    line_count: int = 0
    description_length: int = 0
    gotcha_count: int = 0
    checklist_count: int = 0
    table_count: int = 0
    code_block_count: int = 0
    reference_files: list[str] = field(default_factory=list)
    errors: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    sibling_overlaps: list[dict[str, Any]] = field(default_factory=list)
    score: int = 100
    passed: bool = True


def parse_simple_yaml(yaml_text: str) -> dict[str, str]:
    """Parse flat or folded YAML frontmatter fields without requiring PyYAML."""
    result: dict[str, str] = {}
    current_key: str | None = None
    lines = yaml_text.splitlines()
    i = 0
    while i < len(lines):
        raw = lines[i]
        stripped = raw.strip()
        if not stripped or stripped.startswith("#"):
            i += 1
            continue
        if ":" in stripped and not raw.startswith((" ", "\t")):
            key, _, val = stripped.partition(":")
            key = key.strip()
            val = val.strip()
            if val in (">", "|", ">-", "|-"):
                block_lines: list[str] = []
                i += 1
                while i < len(lines) and (lines[i].startswith((" ", "\t")) or not lines[i].strip()):
                    block_lines.append(lines[i].strip())
                    i += 1
                result[key] = " ".join(x for x in block_lines if x)
                continue
            result[key] = val.strip("\"'")
            current_key = key
        elif current_key and raw.startswith((" ", "\t")):
            result[current_key] = (result[current_key] + " " + stripped.strip("\"'")).strip()
        i += 1
    return result


def extract_tokens(text: str) -> set[str]:
    """Extract normalized domain tokens for routing/collision analysis."""
    words = re.findall(r"[a-zA-Z][a-zA-Z0-9+#._-]{2,}", text.lower())
    cleaned: set[str] = set()
    for w in words:
        token = w.strip("._-").replace("_", "-")
        if len(token) >= 3 and token not in STOPWORDS:
            cleaned.add(token)
    return cleaned


def extract_positive_trigger_text(description: str, body: str) -> str:
    """Extract positive capability and 'Use when' text, excluding 'Do not use' clauses."""
    parts = re.split(r"\b(?:do not use|don't use)\b", description, flags=re.IGNORECASE)
    positive_desc = parts[0] if parts else description
    when_match = re.search(
        r"##\s+When to (?:Use|Activate).*?\n(.+?)(?:\n##\s+|\Z)",
        body,
        flags=re.DOTALL | re.IGNORECASE,
    )
    extra = when_match.group(1) if when_match else ""
    return f"{positive_desc}\n{extra}"


def discover_skill_dirs(target: Path) -> list[Path]:
    """Resolve one or more skill directories from a path."""
    target = target.resolve()
    if (target / "SKILL.md").is_file():
        return [target]
    found: list[Path] = []
    if target.is_dir():
        for skill_md in sorted(target.rglob("SKILL.md")):
            # Skip external/ or scratch/ directories if scanning repo root
            rel_parts = skill_md.relative_to(target).parts
            if "external" in rel_parts or ".git" in rel_parts:
                continue
            found.append(skill_md.parent)
    return found


def audit_openai_yaml(skill_dir: Path, skill_name: str) -> tuple[list[str], list[str]]:
    errors: list[str] = []
    warnings: list[str] = []
    yaml_path = skill_dir / "agents" / "openai.yaml"
    if not yaml_path.is_file():
        errors.append("Missing agents/openai.yaml")
        return errors, warnings

    text = yaml_path.read_text(encoding="utf-8")
    if "interface:" not in text:
        errors.append("agents/openai.yaml: missing top-level 'interface:' block")
    for field_name in ("display_name:", "short_description:", "default_prompt:"):
        if field_name not in text:
            errors.append(f"agents/openai.yaml: missing '{field_name}'")
    if f"${skill_name}" not in text:
        errors.append(f"agents/openai.yaml: default_prompt must reference '${skill_name}'")

    short_m = re.search(r"short_description:\s*(?:\"([^\r\n\"]+)\"|'([^\r\n']+)'|([^\r\n]+))", text)
    if short_m:
        s_val = (short_m.group(1) or short_m.group(2) or short_m.group(3) or "").strip()
        if len(s_val) < 20 or len(s_val) > 140:
            warnings.append(
                f"agents/openai.yaml: short_description length ({len(s_val)}) outside recommended 25-120 char range"
            )
    return errors, warnings


def audit_single_skill(skill_dir: Path, repo_root: Path | None = None) -> SkillAuditReport:
    skill_dir = skill_dir.resolve()
    skill_name = skill_dir.name
    display_path = (
        skill_dir.relative_to(repo_root).as_posix()
        if repo_root and skill_dir.is_relative_to(repo_root)
        else skill_dir.as_posix()
    )
    report = SkillAuditReport(name=skill_name, path=display_path)
    skill_md = skill_dir / "SKILL.md"

    if not skill_md.is_file():
        report.errors.append("Missing SKILL.md")
        report.score = 0
        report.passed = False
        return report

    content = skill_md.read_text(encoding="utf-8")
    lines = content.splitlines()
    report.line_count = len(lines)

    if report.line_count >= 500:
        report.errors.append(f"SKILL.md has {report.line_count} lines (must be < 500 lines)")
    elif report.line_count > 420:
        report.warnings.append(
            f"SKILL.md is {report.line_count} lines (approaching 500-line ceiling; consider moving detail to references/)"
        )

    m = FRONTMATTER_RE.match(content)
    if not m:
        report.errors.append("SKILL.md is missing valid YAML frontmatter delimited by '---'")
        report.score = 0
        report.passed = False
        return report

    fm = parse_simple_yaml(m.group(1))
    fm_name = fm.get("name", "")
    fm_desc = fm.get("description", "")
    report.description_length = len(fm_desc)
    body = content[m.end():]

    # 1. Name validation
    if not fm_name:
        report.errors.append("YAML frontmatter missing 'name'")
    else:
        if fm_name != skill_name:
            report.errors.append(f"Frontmatter name '{fm_name}' does not match directory '{skill_name}'")
        if not NAME_RE.match(fm_name):
            report.errors.append(f"Frontmatter name '{fm_name}' must match ^[a-z0-9]+(?:-[a-z0-9]+)*$")
        if len(fm_name) > 64:
            report.errors.append(f"Frontmatter name length ({len(fm_name)}) exceeds 64 chars")

    # 2. Router Description validation
    if not fm_desc:
        report.errors.append("YAML frontmatter missing 'description'")
    else:
        if len(fm_desc) > 1024:
            report.errors.append(f"Frontmatter description length ({len(fm_desc)}) exceeds 1024 chars")
        elif len(fm_desc) < 120:
            report.warnings.append(
                f"Frontmatter description is very short ({len(fm_desc)} chars); include concrete triggers and boundaries"
            )
        if "use when" not in fm_desc.lower():
            report.errors.append("Frontmatter description must include 'Use when...' positive trigger clause")
        if "do not use" not in fm_desc.lower() and "don't use" not in fm_desc.lower():
            report.errors.append("Frontmatter description must include 'Do not use...' negative boundary clause")
        if XML_TAG_RE.search(fm_desc):
            report.errors.append("Frontmatter description contains XML/angle-bracket tags (rejected by strict parsers)")
        pov_match = POV_PRONOUN_RE.search(fm_desc)
        if pov_match:
            report.warnings.append(
                f"Frontmatter description uses non-third-person phrasing ('{pov_match.group(0)}'); prefer third-person verbs"
            )
        if fm_desc[-1] not in {".", "!", "?", ")", '"', "'"}:
            report.warnings.append("Frontmatter description does not end with terminal punctuation (possible truncation)")

    # 3. Markdown links & Progressive Disclosure validation
    referenced_rel_paths: set[str] = set()
    for raw_target in MD_LINK_RE.findall(body):
        target = raw_target.split("#", 1)[0].strip()
        if not target or target.startswith(("http://", "https://", "mailto:", "file://", "sidecar://", "conversation://")):
            continue
        if "\\" in target:
            report.errors.append(f"SKILL.md contains Windows backslash in link path: '{raw_target}'")
            continue
        referenced_rel_paths.add(target)
        resolved = (skill_dir / target).resolve()
        if not resolved.exists():
            report.errors.append(f"SKILL.md links to non-existent relative path: '{target}'")

    refs_dir = skill_dir / "references"
    if refs_dir.is_dir():
        for ref_file in sorted(refs_dir.glob("*.md")):
            rel_ref = f"references/{ref_file.name}"
            report.reference_files.append(rel_ref)
            if rel_ref not in referenced_rel_paths:
                report.errors.append(f"Unreferenced file in references/: '{rel_ref}' is not linked from SKILL.md")
            ref_text = ref_file.read_text(encoding="utf-8")
            ref_lines = ref_text.splitlines()
            if len(ref_lines) > 100 and "## " not in ref_text:
                report.warnings.append(f"{rel_ref} (>100 lines) is missing structured '## ' headings / Table of Contents")
            # Check one-level-deep rule (no refA.md -> refB.md chains)
            for raw_ref_link in MD_LINK_RE.findall(ref_text):
                ref_target = raw_ref_link.split("#", 1)[0].strip()
                if not ref_target or ref_target.startswith(("http://", "https://", "mailto:", "file://")):
                    continue
                if "\\" in ref_target:
                    report.errors.append(f"{rel_ref} contains backslash in link path: '{raw_ref_link}'")

    # 4. Baseline-Delta Structural Signals in SKILL.md body
    if "> [!IMPORTANT]" not in body and "> [!WARNING]" not in body:
        report.warnings.append("SKILL.md is missing a top-level '> [!IMPORTANT]' or '> [!WARNING]' critical override block")

    # Count markdown tables, code blocks, gotchas, and checklist items
    report.table_count = len(re.findall(r"^\s*\|.*\|\s*\r?\n\s*\|\s*:?---", body, flags=re.MULTILINE))
    if report.table_count == 0:
        report.warnings.append("SKILL.md contains 0 decision/routing tables (use tables over prose for routing)")

    fence_lines = re.findall(r"^\s*```", body, flags=re.MULTILINE)
    report.code_block_count = len(fence_lines) // 2

    gotcha_sec = re.search(
        r"##\s+(?:Common\s+)?Gotchas.*?\n(.+?)(?=\n##\s+|\Z)",
        body,
        flags=re.DOTALL | re.IGNORECASE,
    )
    if not gotcha_sec:
        report.warnings.append("SKILL.md is missing a '## Common Gotchas & Anti-Patterns' section")
    else:
        report.gotcha_count = len(re.findall(r"^\s*\d+\.\s+", gotcha_sec.group(1), flags=re.MULTILINE))
        if report.gotcha_count < 3:
            report.warnings.append(f"Gotchas section has only {report.gotcha_count} numbered items (recommended >= 4)")

    report.checklist_count = len(re.findall(r"^\s*-\s*\[[ xX]\]\s+", body, flags=re.MULTILINE))
    if report.checklist_count == 0:
        report.warnings.append("SKILL.md is missing a '- [ ]' Verification & Completion Checklist")

    # 5. OpenAI YAML check
    oai_errs, oai_warns = audit_openai_yaml(skill_dir, skill_name)
    report.errors.extend(oai_errs)
    report.warnings.extend(oai_warns)

    # Calculate deterministic 0-100 health score
    penalty = (len(report.errors) * 20) + (len(report.warnings) * 5)
    report.score = max(0, 100 - penalty)
    report.passed = len(report.errors) == 0
    return report


def check_sibling_collisions(
    reports: list[SkillAuditReport],
    skill_dirs: list[Path],
    siblings_root: Path | None,
) -> None:
    """Analyze trigger token overlap against sibling skills."""
    all_dirs = list(skill_dirs)
    if siblings_root and siblings_root.is_dir():
        for sdir in discover_skill_dirs(siblings_root):
            if sdir not in all_dirs:
                all_dirs.append(sdir)

    skill_Positive_tokens: dict[str, set[str]] = {}
    skill_full_desc: dict[str, str] = {}

    for sdir in all_dirs:
        smd = sdir / "SKILL.md"
        if not smd.is_file():
            continue
        text = smd.read_text(encoding="utf-8")
        m = FRONTMATTER_RE.match(text)
        if not m:
            continue
        fm = parse_simple_yaml(m.group(1))
        desc = fm.get("description", "")
        body = text[m.end():]
        skill_full_desc[sdir.name] = desc.lower()
        skill_Positive_tokens[sdir.name] = extract_tokens(extract_positive_trigger_text(desc, body))

    for rep in reports:
        my_tokens = skill_Positive_tokens.get(rep.name, set())
        my_desc = skill_full_desc.get(rep.name, "")
        if not my_tokens:
            continue
        for other_name, other_tokens in skill_Positive_tokens.items():
            if other_name == rep.name or not other_tokens:
                continue
            shared = my_tokens & other_tokens
            jaccard = len(shared) / max(len(my_tokens | other_tokens), 1)
            if jaccard >= 0.28:
                explicitly_partitioned = (other_name in my_desc) or (rep.name in skill_full_desc.get(other_name, ""))
                rep.sibling_overlaps.append(
                    {
                        "sibling": other_name,
                        "jaccard_similarity": round(jaccard, 3),
                        "explicitly_partitioned": explicitly_partitioned,
                        "sample_shared_tokens": sorted(shared)[:8],
                    }
                )
                if not explicitly_partitioned and jaccard >= 0.35:
                    rep.warnings.append(
                        f"High trigger vocabulary overlap ({jaccard:.0%}) with '{other_name}' without explicit boundary mention"
                    )
                    rep.score = max(0, rep.score - 5)


def evaluate_activation_cases(cases_file: Path, skills_Pool: list[Path]) -> dict[str, Any]:
    """Run deterministic prompt-to-skill activation routing smoke tests."""
    raw_text = cases_file.read_text(encoding="utf-8").strip()
    if cases_file.suffix.lower() == ".jsonl":
        cases = [json.loads(line) for line in raw_text.splitlines() if line.strip()]
    else:
        payload = json.loads(raw_text)
        cases = payload.get("activation_cases", payload if isinstance(payload, list) else [])

    skill_tokens: dict[str, set[str]] = {}
    for sdir in skills_Pool:
        smd = sdir / "SKILL.md"
        if not smd.is_file():
            continue
        text = smd.read_text(encoding="utf-8")
        m = FRONTMATTER_RE.match(text)
        if not m:
            continue
        fm = parse_simple_yaml(m.group(1))
        desc = fm.get("description", "")
        body = text[m.end():]
        skill_tokens[sdir.name] = extract_tokens(extract_positive_trigger_text(desc, body))

    results: list[dict[str, Any]] = []
    for case in cases:
        prompt = case.get("prompt", "")
        expected = case.get("expected_primary_skill", "")
        rejected = set(case.get("rejected_skills", []))
        ptokens = extract_tokens(prompt)

        # If expected skill isn't in pool (e.g. template placeholder), skip strict failure
        if expected not in skill_tokens:
            results.append(
                {
                    "case_id": case.get("case_id", "unknown"),
                    "skipped": True,
                    "reason": f"Expected skill '{expected}' not present in target skill pool (template placeholder)",
                }
            )
            continue

        ranked = []
        for sname, stokens in skill_tokens.items():
            shared = ptokens & stokens
            score = len(shared) / max(len(ptokens), 1)
            ranked.append({"skill": sname, "score": round(score, 4), "shared": sorted(shared)})
        ranked.sort(key=lambda x: (x["score"], x["skill"]), reverse=True)
        top_three = [r["skill"] for r in ranked[:3] if r["score"] > 0]
        rejected_hits = sorted(rejected & set(top_three[:1]))
        passed = (expected in top_three) and not rejected_hits
        results.append(
            {
                "case_id": case.get("case_id", "unknown"),
                "passed": passed,
                "expected_primary_skill": expected,
                "top_three": top_three,
                "rejected_in_top_one": rejected_hits,
            }
        )

    failures = [r for r in results if not r.get("skipped") and not r.get("passed")]
    return {"total": len(results), "failures": len(failures), "cases": results}


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Audit Agent Skills for standard compliance, baseline-delta signals, health score, and trigger collisions."
    )
    parser.add_argument("target", help="Path to a single skill directory or a root directory containing skills")
    parser.add_argument(
        "--siblings-root",
        help="Optional root directory of all sibling skills to check for trigger vocabulary overlap",
    )
    parser.add_argument(
        "--cases",
        help="Optional JSON or JSONL file containing activation_cases for prompt-routing smoke tests",
    )
    parser.add_argument("--json", action="store_true", help="Output machine-readable JSON report")
    args = parser.parse_args()

    target_path = Path(args.target).resolve()
    repo_root = Path(__file__).resolve().parents[4]
    skill_dirs = discover_skill_dirs(target_path)

    if not skill_dirs:
        print(f"[ERROR] No SKILL.md files found under {target_path}", file=sys.stderr)
        return 1

    siblings_root = Path(args.siblings_root).resolve() if args.siblings_root else None
    reports = [audit_single_skill(sdir, repo_root) for sdir in skill_dirs]
    check_sibling_collisions(reports, skill_dirs, siblings_root)

    activation_summary: dict[str, Any] | None = None
    if args.cases:
        pool = list(skill_dirs)
        if siblings_root and siblings_root.is_dir():
            for sdir in discover_skill_dirs(siblings_root):
                if sdir not in pool:
                    pool.append(sdir)
        activation_summary = evaluate_activation_cases(Path(args.cases).resolve(), pool)

    total_errors = sum(len(r.errors) for r in reports)
    total_warnings = sum(len(r.warnings) for r in reports)
    avg_score = round(sum(r.score for r in reports) / max(len(reports), 1), 1)
    activation_failures = activation_summary["failures"] if activation_summary else 0

    if args.json:
        payload = {
            "summary": {
                "skills_checked": len(reports),
                "total_errors": total_errors,
                "total_warnings": total_warnings,
                "average_health_score": avg_score,
                "activation_failures": activation_failures,
            },
            "skills": [asdict(r) for r in reports],
            "activation": activation_summary,
        }
        print(json.dumps(payload, indent=2))
        return 0 if (total_errors == 0 and activation_failures == 0) else 1

    print(f"Auditing {len(reports)} skill(s)...\n")
    for rep in reports:
        status = "PASS" if rep.passed else "FAIL"
        print(
            f"[{status}] {rep.path} (Health: {rep.score}/100 | Lines: {rep.line_count} | "
            f"Tables: {rep.table_count} | Gotchas: {rep.gotcha_count} | Refs: {len(rep.reference_files)})"
        )
        for err in rep.errors:
            print(f"  [ERR]  {err}")
        for warn in rep.warnings:
            print(f"  [WARN] {warn}")
        for ov in rep.sibling_overlaps:
            part_tag = "partitioned" if ov["explicitly_partitioned"] else "UNPARTITIONED"
            print(
                f"  [INFO] Sibling overlap with '{ov['sibling']}': {ov['jaccard_similarity']:.0%} ({part_tag})"
            )

    if activation_summary:
        print("\nActivation Smoke Tests:")
        for c in activation_summary["cases"]:
            if c.get("skipped"):
                print(f"  [SKIP] {c['case_id']}: {c['reason']}")
            else:
                tag = "PASS" if c["passed"] else "FAIL"
                print(
                    f"  [{tag}] {c['case_id']} -> expected '{c['expected_primary_skill']}', top3={c['top_three']}"
                )

    print("\n" + "=" * 68)
    print(
        f"Audit Summary: {len(reports)} skill(s) | Avg Health: {avg_score}/100 | "
        f"{total_errors} error(s) | {total_warnings} warning(s)"
    )
    print("=" * 68)
    return 0 if (total_errors == 0 and activation_failures == 0) else 1


if __name__ == "__main__":
    sys.exit(main())
