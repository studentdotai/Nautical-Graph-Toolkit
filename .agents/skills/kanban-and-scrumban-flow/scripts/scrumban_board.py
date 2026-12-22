#!/usr/bin/env python3
"""Zero-dependency Local Multi-Project Scrumban Visual Board (`scrumban_board.py`).

Aggregates active Scrumban cards, sprint `dev` branch status, MemSearch health,
Agent vs. Human flow timing, and Estimate vs. Actual calibration across all
projects registered in the global MemSearch directory (`~/.memsearch/scrumban-projects.json`).

Listens strictly on loopback (`127.0.0.1`) and requires Python 3.10+ stdlib only.

Usage examples:
  # Serve live multi-project board at http://127.0.0.1:8765/
  python skills/agile-scrum-kanban/kanban-and-scrumban-flow/scripts/scrumban_board.py

  # Scan a workspace parent directory first, then serve
  python skills/agile-scrum-kanban/kanban-and-scrumban-flow/scripts/scrumban_board.py --scan-dir G:/Projects --port 8765

  # Output aggregated portfolio snapshot JSON without starting a server (CI / scripting)
  python skills/agile-scrum-kanban/kanban-and-scrumban-flow/scripts/scrumban_board.py --snapshot -
"""

from __future__ import annotations

import argparse
import http.server
import json
import sys
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, urlparse

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

import scrumban_spec as spec  # noqa: E402

BOARD_HTML_PATH = SCRIPT_DIR.parent / "assets" / "board.html"


def is_allowed_host(host_header: str, port: int) -> bool:
    """Reject DNS-rebinding Host headers; permit only loopback hosts."""
    h = (host_header or "").strip().lower()
    allowed = {
        "127.0.0.1",
        "localhost",
        f"127.0.0.1:{port}",
        f"localhost:{port}",
        "[::1]",
        f"[::1]:{port}",
    }
    return h in allowed


def scan_and_register_dir(scan_dir: str | None) -> int:
    """Scan a workspace parent directory once and register Scrumban/MemSearch projects."""
    if not scan_dir:
        return 0
    root = Path(scan_dir).resolve()
    if not root.is_dir():
        return 0
    count = 0
    for child in sorted(p for p in root.iterdir() if p.is_dir() and not p.name.startswith(".")):
        found_specs = spec.find_specs_dir(child)
        if found_specs is not None or (child / ".memsearch.toml").is_file():
            spec.register_project_globally(child, found_specs or spec.specs_dir_for(child))
            count += 1
    return count


def collect_project_entries(extra_projects: list[str] | None = None, scan_dir: str | None = None) -> list[dict[str, Any]]:
    if scan_dir:
        scan_and_register_dir(scan_dir)

    reg = spec.load_global_registry()
    entries: dict[str, dict[str, Any]] = dict(reg.get("projects", {}))

    for p_str in extra_projects or []:
        p = Path(p_str).resolve()
        key = p.as_posix()
        if key not in entries:
            entries[key] = {
                "name": p.name,
                "repo_root": key,
                "specs_dir": spec.specs_dir_for(p).as_posix(),
                "has_memsearch": (p / ".memsearch.toml").is_file() or (p / ".memsearch").is_dir(),
                "last_seen": spec.utc_now_iso(),
            }

    return [entries[k] for k in sorted(entries)]


def build_portfolio_snapshot(
    extra_projects: list[str] | None = None,
    scan_dir: str | None = None,
) -> dict[str, Any]:
    entries = collect_project_entries(extra_projects=extra_projects, scan_dir=scan_dir)
    projects_out: list[dict[str, Any]] = []
    all_delivery_records: list[dict[str, Any]] = []

    for meta in entries:
        repo_root = Path(meta["repo_root"])
        stored_specs = Path(meta["specs_dir"]) if meta.get("specs_dir") else None
        # A stored path goes stale when a project moves scrumban-docs/specs -> scrumban-docs/specs; re-resolve then.
        specs_root = stored_specs if stored_specs and stored_specs.is_dir() else spec.specs_dir_for(repo_root)
        exists = repo_root.is_dir()
        has_memsearch = exists and ((repo_root / ".memsearch.toml").is_file() or (repo_root / ".memsearch").is_dir())

        cards: list[dict[str, Any]] = []
        sprint_state: dict[str, Any] | None = None
        proj_records: list[dict[str, Any]] = []

        if exists and specs_root.is_dir():
            sprint_state = spec.load_sprint_state(specs_root)
            changes_dir = specs_root / "changes"
            for card in spec.load_effective_cards(specs_root):
                card["project"] = meta.get("name") or repo_root.name
                card["repo_root"] = repo_root.as_posix()
                card["has_review_brief"] = (changes_dir / card["folder"] / "review-brief.md").is_file()
                cards.append(card)
            proj_records = spec.load_delivery_records(specs_root, use_global=False)
            all_delivery_records.extend(proj_records)

        active_count = sum(1 for c in cards if c["board_column"] not in ("backlog", "ready"))
        waiting_human_count = sum(1 for c in cards if c["board_column"] in ("dev_done", "human_review", "rework"))
        aging_count = sum(1 for c in cards if c["age_pct_sle"] >= 70.0)

        projects_out.append(
            {
                "name": meta.get("name") or repo_root.name,
                "repo_root": repo_root.as_posix(),
                "specs_dir": specs_root.as_posix(),
                "exists": exists,
                "has_memsearch": has_memsearch,
                "last_seen": meta.get("last_seen"),
                "sprint": sprint_state,
                "active_count": active_count,
                "total_cards": len(cards),
                "waiting_human_count": waiting_human_count,
                "aging_count": aging_count,
                "cards": cards,
                "calibration": spec.compute_calibration_summary(proj_records),
                "recent_shipped": proj_records[-10:],
            }
        )

    # Merge & deduplicate local delivery records with global ledger (preserves retired/offline projects)
    global_records = spec.load_delivery_records(Path("."), use_global=True)
    dedup: dict[tuple[str, str, str], dict[str, Any]] = {}
    for rec in global_records:
        key = (
            str(rec.get("repo_root", "")),
            str(rec.get("story_id", "")),
            str(rec.get("archived_at", "")),
        )
        dedup[key] = rec
    for rec in all_delivery_records:
        key = (
            str(rec.get("repo_root", "")),
            str(rec.get("story_id", "")),
            str(rec.get("archived_at", "")),
        )
        dedup[key] = rec
    merged_records = list(dedup.values())
    merged_records.sort(key=lambda r: str(r.get("archived_at", "")))

    return {
        "generated_at": spec.utc_now_iso(),
        "global_dir": spec.global_memsearch_dir().as_posix(),
        "project_count": len(projects_out),
        "projects": projects_out,
        "global_calibration": spec.compute_calibration_summary(merged_records),
    }


def read_card_detail(
    repo_root_str: str,
    story_id: str,
    allowed_repos: set[str],
) -> dict[str, Any] | None:
    if repo_root_str not in allowed_repos:
        return None
    repo_root = Path(repo_root_str).resolve()
    specs_root = spec.specs_dir_for(repo_root).resolve()
    changes_root = (specs_root / "changes").resolve()

    candidate = (changes_root / story_id).resolve()
    if not candidate.is_relative_to(changes_root) or not candidate.is_dir():
        archive_root = (specs_root / "archive").resolve()
        if not archive_root.is_dir():
            return None
        matches = sorted(archive_root.glob(f"*-{story_id}"), reverse=True)
        if not matches:
            return None
        candidate = matches[0].resolve()
        if not candidate.is_relative_to(archive_root) or not candidate.is_dir():
            return None

    files: dict[str, str] = {}
    for fname in ("proposal.md", "design.md", "tasks.md", "review-brief.md"):
        fp = candidate / fname
        if fp.is_file():
            files[fname] = fp.read_text(encoding="utf-8", errors="ignore")

    rounds_detail: list[dict[str, Any]] = []
    rounds_dir = candidate / "rounds"
    if rounds_dir.is_dir():
        for rd in sorted((p for p in rounds_dir.iterdir() if p.is_dir() and p.name.startswith("round-")), key=lambda p: p.name):
            audits: dict[str, str] = {}
            gate_md = rd / "gate.md"
            if gate_md.is_file():
                audits["gate"] = gate_md.read_text(encoding="utf-8", errors="ignore")
            ver_md = rd / "gate-verification.md"
            if ver_md.is_file():
                audits["gate-verification"] = ver_md.read_text(encoding="utf-8", errors="ignore")
            for af in sorted(rd.glob("audit-*.md")):
                audits[af.stem.removeprefix("audit-")] = af.read_text(encoding="utf-8", errors="ignore")
            rounds_detail.append({"round": rd.name, "audits": audits})

    timeline_events: list[dict[str, Any]] = []
    tl_path = candidate / spec.TIMELINE_FILE
    if tl_path.is_file():
        for line in tl_path.read_text(encoding="utf-8", errors="ignore").splitlines():
            if line.strip():
                try:
                    timeline_events.append(json.loads(line))
                except ValueError:
                    pass

    return {
        "card": spec.inspect_change_dir(candidate),
        "files": files,
        "rounds": rounds_detail,
        "timeline": timeline_events,
    }


def make_handler(extra_projects: list[str], port: int = 8765) -> type[http.server.BaseHTTPRequestHandler]:
    class BoardHandler(http.server.BaseHTTPRequestHandler):
        def log_message(self, fmt: str, *args: Any) -> None:  # noqa: D401
            pass

        def _send_bytes(self, body: bytes, content_type: str, status: int = 200) -> None:
            self.send_response(status)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self) -> None:
            if not is_allowed_host(self.headers.get("Host", ""), port):
                self._send_bytes(b"Forbidden host", "text/plain; charset=utf-8", status=403)
                return

            parsed = urlparse(self.path)
            if parsed.path in ("/", "/index.html", "/board.html"):
                if not BOARD_HTML_PATH.is_file():
                    self._send_bytes(b"board.html missing", "text/plain; charset=utf-8", status=500)
                    return
                self._send_bytes(BOARD_HTML_PATH.read_bytes(), "text/html; charset=utf-8")
                return

            if parsed.path == "/api/portfolio":
                snap = build_portfolio_snapshot(extra_projects=extra_projects, scan_dir=None)
                self._send_bytes(json.dumps(snap).encode("utf-8"), "application/json; charset=utf-8")
                return

            if parsed.path == "/api/card":
                qs = parse_qs(parsed.query)
                repo = (qs.get("repo") or [""])[0]
                story = (qs.get("story") or [""])[0]
                entries = collect_project_entries(extra_projects=extra_projects, scan_dir=None)
                allowed = {Path(e["repo_root"]).as_posix() for e in entries}
                detail = read_card_detail(repo, story, allowed)
                if detail is None:
                    self._send_bytes(b'{"error":"card not found"}', "application/json; charset=utf-8", status=404)
                    return
                self._send_bytes(json.dumps(detail).encode("utf-8"), "application/json; charset=utf-8")
                return

            self._send_bytes(b"Not found", "text/plain; charset=utf-8", status=404)

    return BoardHandler


def main() -> int:
    parser = argparse.ArgumentParser(description="Local Multi-Project Scrumban Visual Board & Calibration Dashboard.")
    parser.add_argument("--port", type=int, default=8765, help="Loopback HTTP port (default: 8765)")
    parser.add_argument("--project", action="append", default=[], help="Additional project root path to include (repeatable)")
    parser.add_argument("--scan-dir", default=None, help="Parent directory to scan & register Scrumban/MemSearch projects once at startup")
    parser.add_argument("--snapshot", default=None, help="Write portfolio snapshot JSON to path (or '-' for stdout) and exit")
    args = parser.parse_args()

    if args.scan_dir:
        scan_and_register_dir(args.scan_dir)

    if args.snapshot:
        snap = build_portfolio_snapshot(extra_projects=args.project, scan_dir=None)
        payload = json.dumps(snap, indent=2) + "\n"
        if args.snapshot == "-":
            print(payload, end="")
        else:
            out = Path(args.snapshot).resolve()
            out.parent.mkdir(parents=True, exist_ok=True)
            out.write_text(payload, encoding="utf-8")
            print(f"[SNAPSHOT] Wrote portfolio state to {out.as_posix()}")
        return 0

    handler = make_handler(extra_projects=args.project, port=args.port)
    server = http.server.ThreadingHTTPServer(("127.0.0.1", args.port), handler)
    url = f"http://127.0.0.1:{args.port}/"
    print(f"Scrumban Multi-Project Visual Board running at {url}")
    print(f"Global registry: {(spec.global_memsearch_dir() / spec.GLOBAL_REGISTRY_FILE).as_posix()}")
    print("Press Ctrl+C to stop.")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nStopped.")
    finally:
        server.server_close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
