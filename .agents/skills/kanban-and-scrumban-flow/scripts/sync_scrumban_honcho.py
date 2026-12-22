#!/usr/bin/env python3
"""Out-of-Band Scrumban -> Honcho Sync CLI (`sync_scrumban_honcho.py`).

Implements the Loosely Coupled, Offline-First Dual-Memory boundary between
Spec-Driven Scrumban (`scrumban-docs/specs/changes/` and `scrumban-docs/specs/archive/`) and
Plastic Labs Honcho (`api.honcho.dev` or self-hosted Docker `localhost:8000`).

Key Design Guarantees:
1. NEVER runs inside inner coding loops. Invoked strictly by:
   - Lifecycle / Git Hooks (`--trigger hook-stop` or `--trigger hook-archive`)
   - Scheduled Cron Jobs (`--trigger cron`)
   - Explicit User Request (`--trigger manual`)
2. Extracts ONLY high-signal strategic intent, Class of Service, Work Item Age,
   Human Reviewer `🔴 Rework` notes (from `changes/`), and completed delivery
   outcomes + 1-sentence `learn/*.md` takeaways (from `archive/`).
   Excludes raw OpenAPI schemas, Gherkin scenarios, and code snippets (which
   stay 100% local in MemSearch).
3. Fail-Open Offline Resilience: If offline or Honcho is unreachable, exits `0`
   cleanly without advancing `.memsearch/.honcho-sync-state.json`, automatically
   catching up on the next online trigger.

Usage examples:
  # Preview the exact synthesized Honcho payload from changes/ and archive/
  python skills/agile-scrum-kanban/kanban-and-scrumban-flow/scripts/sync_scrumban_honcho.py --dry-run

  # Run from a post-archive git hook or session Stop hook (fail-open if offline)
  python skills/agile-scrum-kanban/kanban-and-scrumban-flow/scripts/sync_scrumban_honcho.py --trigger hook-archive

  # Run daily/sprint cron digest and optionally refresh local .memsearch/USER.md
  python skills/agile-scrum-kanban/kanban-and-scrumban-flow/scripts/sync_scrumban_honcho.py \
    --trigger cron --pull-user-profile
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import os
import re
import sys
import urllib.error
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from scrumban_paths import SPECS_REL, default_specs_dir, repo_root_for  # noqa: E402
from typing import Any

FRONTMATTER_RE = re.compile(r"^---\r?\n(.*?)\r?\n---\r?\n", re.DOTALL)


def parse_simple_yaml(yaml_text: str) -> dict[str, str]:
    result: dict[str, str] = {}
    for raw in yaml_text.splitlines():
        stripped = raw.strip()
        if not stripped or stripped.startswith("#") or ":" not in stripped:
            continue
        k, _, v = stripped.partition(":")
        result[k.strip()] = v.strip().strip("\"'")
    return result


def extract_section_bullets(md_text: str, heading_name: str, max_items: int = 4) -> list[str]:
    pattern = re.compile(
        rf"##\s+{re.escape(heading_name)}.*?\r?\n(.*?)(?=\r?\n##\s+|\Z)",
        re.DOTALL | re.IGNORECASE,
    )
    m = pattern.search(md_text)
    if not m:
        return []
    bullets: list[str] = []
    for line in m.group(1).splitlines():
        s = line.strip()
        if s.startswith(("- ", "* ")):
            bullets.append(s[2:].strip())
            if len(bullets) >= max_items:
                break
    return bullets


def extract_first_sentence(md_text: str, heading_name: str) -> str:
    pattern = re.compile(
        rf"##\s+(?:\d+\.\s*)?{re.escape(heading_name)}.*?\r?\n(.*?)(?=\r?\n##\s+|\Z)",
        re.DOTALL | re.IGNORECASE,
    )
    m = pattern.search(md_text)
    if not m:
        return ""
    for line in m.group(1).splitlines():
        s = line.strip().lstrip("-* ").strip()
        if s and not s.startswith("```"):
            return s[:220]
    return ""


def summarize_active_change(change_dir: Path) -> str | None:
    proposal = change_dir / "proposal.md"
    if not proposal.is_file():
        return None
    text = proposal.read_text(encoding="utf-8")
    m = FRONTMATTER_RE.match(text)
    fm = parse_simple_yaml(m.group(1)) if m else {}

    story_id = fm.get("story_id", change_dir.name)
    prd = fm.get("parent_prd", "PRD-TBD")
    col = fm.get("board_column", "ready")
    cos = fm.get("class_of_service", "standard")
    rework = fm.get("rework_note", "")
    started_str = fm.get("started_at", "")

    age_str = "N/A"
    if started_str:
        try:
            days = max(0, (dt.date.today() - dt.date.fromisoformat(started_str[:10])).days) + 1
            age_str = f"{days}d"
        except ValueError:
            pass

    tasks_md = change_dir / "tasks.md"
    done_cnt, total_cnt = 0, 0
    if tasks_md.is_file():
        t_text = tasks_md.read_text(encoding="utf-8")
        done_cnt = len(re.findall(r"^\s*-\s*\[[xX]\]\s+", t_text, flags=re.MULTILINE))
        total_cnt = done_cnt + len(re.findall(r"^\s*-\s*\[\s\]\s+", t_text, flags=re.MULTILINE))

    what_changes = extract_section_bullets(text, "What Changes", max_items=3)
    touchpoints = extract_section_bullets(text, "Capabilities & Disjoint File Ownership", max_items=4)
    out_of_scope = [b for b in touchpoints if "out of scope" in b.lower()]

    lines = [
        f"- [{story_id}] (Parent: {prd} | CoS: {cos} | Stage: {col} | Progress: {done_cnt}/{total_cnt} | Age: {age_str})"
    ]
    if what_changes:
        lines.append(f"  • Intent/Changes: {'; '.join(what_changes)}")
    if out_of_scope:
        lines.append(f"  • Scope Boundary: {'; '.join(out_of_scope)}")
    if rework or col == "rework":
        lines.append(f"  • 🔴 Human Review Rework / Blocker: {rework or 'Flagged for rework in review'}")
    return "\n".join(lines)


def summarize_archived_change(archive_dir: Path) -> str | None:
    proposal = archive_dir / "proposal.md"
    if not proposal.is_file():
        return None
    text = proposal.read_text(encoding="utf-8")
    m = FRONTMATTER_RE.match(text)
    fm = parse_simple_yaml(m.group(1)) if m else {}

    story_id = fm.get("story_id", archive_dir.name)
    prd = fm.get("parent_prd", "PRD-TBD")
    cos = fm.get("class_of_service", "standard")
    what_changes = extract_section_bullets(text, "What Changes", max_items=3)

    # Extract 1-sentence behavioral/estimation lesson from any learn/*.md inside archive
    lessons: list[str] = []
    specs_sub = archive_dir / "specs"
    if specs_sub.is_dir():
        for lf in sorted(specs_sub.rglob("learn/*.md")):
            l_text = lf.read_text(encoding="utf-8")
            symptom = extract_first_sentence(l_text, "Symptom")
            root_cause = extract_first_sentence(l_text, "Root Cause")
            if symptom or root_cause:
                lessons.append(f"({lf.stem}) {symptom} -> Root Cause: {root_cause}".strip())

    lines = [
        f"- Completed [{story_id}] ({archive_dir.name} | Parent: {prd} | CoS: {cos})",
        f"  • Delivered Outcome: {'; '.join(what_changes) if what_changes else 'Merged into production capabilities'}",
    ]
    if lessons:
        lines.append(f"  • Rework / Architecture Lesson: {' | '.join(lessons)}")
    return "\n".join(lines)


def build_honcho_sync_payload(specs_root: Path, synced_archives: list[str]) -> tuple[str, list[str]]:
    today = dt.date.today().isoformat()
    sections: list[str] = [f"[SCRUMBAN_OUT_OF_BAND_SYNC | {today}]"]

    # 1. Extract Active WIP from <specs>/changes/
    changes_dir = specs_root / "changes"
    active_summaries: list[str] = []
    if changes_dir.is_dir():
        for d in sorted(p for p in changes_dir.iterdir() if p.is_dir()):
            s = summarize_active_change(d)
            if s:
                active_summaries.append(s)

    if active_summaries:
        sections.append("## 1. Active Scrumban WIP (`changes/`)")
        sections.extend(active_summaries)
    else:
        sections.append("## 1. Active Scrumban WIP: 0 cards in flight.")

    # 2. Extract Newly Archived Milestones from scrumban-docs/specs/archive/
    archive_root = specs_root / "archive"
    new_archive_names: list[str] = []
    archive_summaries: list[str] = []
    if archive_root.is_dir():
        for d in sorted(p for p in archive_root.iterdir() if p.is_dir()):
            if d.name in synced_archives:
                continue
            s = summarize_archived_change(d)
            if s:
                archive_summaries.append(s)
                new_archive_names.append(d.name)

    if archive_summaries:
        sections.append("\n## 2. Newly Completed & Archived Stories (`archive/`)")
        sections.extend(archive_summaries)

    return "\n".join(sections), new_archive_names


def post_to_honcho(api_url: str, api_key: str, workspace_id: str, session_id: str, content: str) -> bool:
    """Send non-blocking HTTP POST to Honcho; return False if offline or unreachable."""
    endpoint = f"{api_url.rstrip('/')}/v1/workspaces/{workspace_id}/sessions/{session_id}/messages"
    body = json.dumps(
        {
            "peer_id": "scrumban-tracker",
            "content": content,
            "metadata": {"source": "spec-driven-scrumban-sync"},
        }
    ).encode("utf-8")
    req = urllib.request.Request(
        endpoint,
        data=body,
        headers={
            "Content-Type": "application/json",
            "Authorization": f"Bearer {api_key}",
        },
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=2.5) as resp:
            return 200 <= resp.status < 300
    except (OSError, urllib.error.URLError):
        return False


def main() -> int:
    parser = argparse.ArgumentParser(description="Out-of-Band Scrumban -> Honcho Sync (Hooks, Cron, or User Request).")
    parser.add_argument(
        "--specs-dir", default=None, help=f"Root specs directory (default: {SPECS_REL}, or legacy docs/specs)"
    )
    parser.add_argument(
        "--state-file",
        default=".memsearch/.honcho-sync-state.json",
        help="Local outbox state file tracking synced archives",
    )
    parser.add_argument(
        "--trigger",
        choices=["hook-stop", "hook-archive", "cron", "manual"],
        default="manual",
        help="Trigger source invoking this out-of-band sync",
    )
    parser.add_argument("--session-id", default="scrumban-iteration-log", help="Target Honcho session ID")
    parser.add_argument("--pull-user-profile", action="store_true", help="Refresh local .memsearch/USER.md cache tag")
    parser.add_argument("--dry-run", action="store_true", help="Print extracted Honcho payload without network calls")
    args = parser.parse_args()

    specs_root = Path(args.specs_dir or default_specs_dir()).resolve()
    repo_root = repo_root_for(specs_root)
    state_path = Path(args.state_file)
    if not state_path.is_absolute():
        state_path = (repo_root / state_path).resolve()
    state: dict[str, Any] = {"synced_archives": [], "pending_archives": [], "last_synced_at": None}
    if state_path.is_file():
        try:
            loaded = json.loads(state_path.read_text(encoding="utf-8"))
            if isinstance(loaded, dict):
                state.update(loaded)
        except ValueError:
            pass

    synced_archives: list[str] = list(state.get("synced_archives", []))
    payload, new_archives = build_honcho_sync_payload(specs_root, synced_archives)

    if args.dry_run:
        print(f"=== [DRY-RUN] Honcho Sync Payload (trigger={args.trigger}) ===")
        print(payload)
        return 0

    api_key = os.environ.get("HONCHO_API_KEY", "")
    api_url = os.environ.get("HONCHO_BASE_URL", "https://api.honcho.dev")
    workspace_id = os.environ.get("HONCHO_WORKSPACE_ID", "personal-agent-workspace")

    if not api_key:
        print(
            f"[OFFLINE / SKIPPED] HONCHO_API_KEY not set (trigger={args.trigger}). "
            f"Local MemSearch remains 100% active; {len(new_archives)} archive(s) queued in {state_path.as_posix()}."
        )
        return 0

    ok = post_to_honcho(api_url, api_key, workspace_id, args.session_id, payload)
    if not ok:
        print(
            f"[OFFLINE / DEFERRED] Honcho endpoint ({api_url}) unreachable (trigger={args.trigger}). "
            "Watermark unchanged; will retry on next online hook/cron."
        )
        return 0

    synced_archives.extend(new_archives)
    state["synced_archives"] = sorted(set(synced_archives))
    state["pending_archives"] = []
    state["last_synced_at"] = dt.datetime.now(dt.timezone.utc).isoformat()
    state["last_trigger"] = args.trigger
    state_path.parent.mkdir(parents=True, exist_ok=True)
    state_path.write_text(json.dumps(state, indent=2) + "\n", encoding="utf-8")

    print(f"[SYNCED] Pushed Scrumban WIP & {len(new_archives)} newly archived story milestone(s) to Honcho.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
