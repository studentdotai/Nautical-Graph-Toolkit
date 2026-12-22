#!/usr/bin/env python3
"""Deterministic Spec-Driven Scrumban CLI (`scrumban_spec.py`).

Manages the local Spec-Driven Kanban Delta lifecycle (`scrumban-docs/specs/changes/` ->
`scrumban-docs/specs/capabilities/` -> `scrumban-docs/specs/archive/`), enforces Work-In-Progress
(WIP) limits and parallel worktree requirement disjointness, verifies 4-Quadrant
Gherkin exit gates, and runs Throughput Monte Carlo delivery forecasts.

100% local and offline-capable (Python 3.10+ stdlib only). Automatically prepares
clean Markdown in `scrumban-docs/specs/capabilities/` for local MemSearch indexing and
queues completed archive milestones in `.memsearch/.honcho-sync-state.json` for
out-of-band Honcho hooks/cron.

Usage examples:
  # View live Kanban board state, WIP caps, Work Item Age, and collision checks
  python skills/agile-scrum-kanban/kanban-and-scrumban-flow/scripts/scrumban_spec.py status

  # Scaffold a new per-card spec sandbox at Ready entry (/scrumban:propose)
  python skills/agile-scrum-kanban/kanban-and-scrumban-flow/scripts/scrumban_spec.py propose \
    STORY-104 --capability orders-reconciliation --title "Async Multi-Currency CSV Export"

  # Transition a card across Kanban columns with WIP & collision enforcement (/scrumban:dev, /scrumban:move)
  python skills/agile-scrum-kanban/kanban-and-scrumban-flow/scripts/scrumban_spec.py move \
    STORY-104 dev_doing

  # Flag in-place rework during Human Review (/scrumban:rework)
  python skills/agile-scrum-kanban/kanban-and-scrumban-flow/scripts/scrumban_spec.py move \
    STORY-104 rework --rework-note "Export status endpoint skips the authorization check"

  # Verify 4-Quadrant Gherkin, SHALL/MUST, no scaffold placeholders, tasks.md, and run tests (/scrumban:audit)
  python skills/agile-scrum-kanban/kanban-and-scrumban-flow/scripts/scrumban_spec.py verify-gate STORY-104 \
    --test-cmd "uv run pytest -q"

  # Merge ADDED/MODIFIED/REMOVED deltas + learn/*.md into capabilities/ and archive (/scrumban:ship, /scrumban:archive)
  python skills/agile-scrum-kanban/kanban-and-scrumban-flow/scripts/scrumban_spec.py archive STORY-104

  # Run Throughput Monte Carlo forecast
  python skills/agile-scrum-kanban/kanban-and-scrumban-flow/scripts/scrumban_spec.py forecast \
    --history 7,9,6,8,10,5,8,9 --remaining 32
"""

from __future__ import annotations

import argparse
import contextlib
import datetime as dt
import fnmatch
import hashlib
import json
import os
import random
import re
import shutil
import string
import subprocess
import sys
import time
from pathlib import Path, PurePosixPath
from statistics import median
from typing import Any, Callable, Iterator

from scrumban_fingerprint import compute_code_fingerprint
from scrumban_paths import (
    LEGACY_SPECS_REL,
    SPECS_REL,
    default_specs_dir,
    find_specs_dir,
    repo_root_for,
    specs_dir_for,
    specs_rel_of,
    two_ledgers_warning,
)
from scrumban_git import (
    git_branch_exists,
    git_commits_behind,
    git_current_branch,
    git_detect_production_branch,
    git_is_dirty,
    is_git_repo,
    run_git,
    strip_dot_slash,
)

try:
    import fcntl
except ImportError:  # Windows: no advisory lock, ledger writes stay best-effort
    fcntl = None  # type: ignore[assignment]

FRONTMATTER_RE = re.compile(r"^---\r?\n(.*?)\r?\n---\r?\n", re.DOTALL)
REQ_BLOCK_RE = re.compile(r"(###\s+Requirement:\s*([^\r\n]+)\r?\n.*?)(?=\r?\n###\s+Requirement:|\r?\n##\s+|\Z)", re.DOTALL)
SECTION_RE = re.compile(r"##\s+(ADDED|MODIFIED|REMOVED)\s+Requirements\s*\r?\n(.*?)(?=\r?\n##\s+|\Z)", re.DOTALL)

VALID_COLUMNS = ("backlog", "ready", "dev_doing", "dev_audit", "dev_done", "human_review", "rework", "verification")
VALID_TRANSITIONS: dict[str, set[str]] = {
    "backlog": {"ready"},  # promote into the sprint (Human Gate 2 replenishment)
    "ready": {"dev_doing", "backlog"},  # backlog = defer to a later sprint
    "dev_doing": {"dev_audit", "ready"},
    "dev_audit": {"dev_done", "dev_doing"},
    "dev_done": {"human_review", "dev_audit"},  # dev_audit = re-gate a card whose code changed after dev_done
    "human_review": {"rework", "verification"},
    "rework": {"human_review"},
    "verification": {"rework"},
}
VALID_COMPLEXITIES = ("low", "medium", "high")
COMPLEXITY_RANK = {"low": 0, "medium": 1, "high": 2}
VALID_SURFACES = ("backend", "api", "ui", "security", "billing", "accounting", "data_migration", "infra")
DEFAULT_HUMAN_ONLY_SURFACES = ["security", "billing", "accounting", "data_migration"]
SLE_DAYS_BY_COS = {
    "expedite": 1.0,
    "fixed_date": 4.5,
    "standard": 4.5,
    "intangible": 6.0,
}

DEFAULT_PROTECTED_PATHS = [
    f"{SPECS_REL}/scrumban.json",
    f"{SPECS_REL}/templates/**",
    f"{LEGACY_SPECS_REL}/scrumban.json",
    f"{LEGACY_SPECS_REL}/templates/**",
    ".github/workflows/**",
    ".gitlab-ci.yml",
]
DEFAULT_WIP_CAPS = {"ready": 8, "dev": 1, "review": 2, "qa": 1}
DEFAULT_MAX_ROUNDS = 3
DEFAULT_CHECKS_TIMEOUT_SEC = 300
DEFAULT_HOOK_TIMEOUT_SEC = 60
CARDS_LEDGER_FILE = ".scrumban-cards.json"

SPRINT_STATE_FILE = ".sprint-state.json"
PROJECT_CONFIG_FILE = "scrumban.json"
TIMELINE_FILE = "timeline.jsonl"
DELIVERY_LOG_REL = Path("metrics") / "delivery-log.jsonl"
# One JSON file per archived card (never a shared file, so parallel story/hotfix branches cannot conflict);
# consumed at sprint closure to write CHANGELOG.md and release notes.
INTERIM_CHANGELOG_DIR_REL = Path("changelog") / "interim"
RELEASED_CHANGELOG_DIR_REL = Path("changelog") / "released"  # interim records are moved here, per release
RELEASE_NOTES_DIR_REL = Path("changelog") / "release-notes"
GLOBAL_REGISTRY_FILE = "scrumban-projects.json"
GLOBAL_METRICS_FILE = "scrumban-metrics.jsonl"
AGENT_ACTIVE_COLUMNS = {"dev_doing", "dev_audit", "rework", "verification"}
HUMAN_WAIT_COLUMNS = {"dev_done", "human_review"}
DEFAULT_INTEGRATION_BRANCH = "dev"
DEFAULT_BRANCH_PREFIX = "story"
HOTFIX_BRANCH_PREFIX = "hotfix"
PROTECTED_BASE_NAMES = {"main", "master"}

DEFAULT_ROUTING: dict[str, dict[str, str]] = {
    "low": {"code-spec": "sonnet"},
    "medium": {"code-spec": "opus"},
    "high": {"code-spec": "opus", "security": "opus", "architecture": "opus"},
}
DEFAULT_SURFACE_AUDITORS: dict[str, dict[str, str]] = {
    "ui": {"ui-ux": "sonnet"},
    "security": {"security": "opus"},
    "billing": {"security": "opus", "architecture": "opus"},
    "accounting": {"security": "opus", "architecture": "opus"},
    "data_migration": {"architecture": "opus"},
    "infra": {"architecture": "opus"},
}


def _safe_int(val: Any, default: int, minimum: int = 1) -> int:
    if isinstance(val, bool) or val is None:
        return default
    try:
        parsed = int(val)
        return max(minimum, parsed)
    except (TypeError, ValueError):
        return default


def load_project_config(specs_root: Path) -> dict[str, Any]:
    """Load optional repo-local scrumban-docs/specs/scrumban.json overrides from the working tree."""
    cfg_path = specs_root / PROJECT_CONFIG_FILE
    if not cfg_path.is_file():
        return {}
    try:
        data = json.loads(cfg_path.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else {}
    except ValueError:
        return {}


def load_trusted_config(specs_root: Path, base_branch: str = "") -> tuple[dict[str, Any], str]:
    """Load canonical scrumban.json anchored to `base_branch` when in git.

    When inside a git repo and `base_branch` exists:
      - Always reads `base_branch:scrumban-docs/specs/scrumban.json` if present.
      - If absent on `base_branch`, falls back to working tree ONLY when currently
        checked out on `base_branch` (never trusts a scrumban.json newly added on a story branch).
    """
    repo_root = repo_root_for(specs_root)
    raw: dict[str, Any] = {}
    source = "defaults"
    in_git = is_git_repo(repo_root)

    try:
        rel_cfg = (specs_root / PROJECT_CONFIG_FILE).resolve().relative_to(repo_root.resolve()).as_posix()
    except ValueError:
        rel_cfg = f"{SPECS_REL}/{PROJECT_CONFIG_FILE}"

    base_exists = bool(base_branch and in_git and git_branch_exists(repo_root, base_branch))
    if base_exists:
        res = run_git(repo_root, "show", f"{base_branch}:{rel_cfg}", timeout=10)
        if res.returncode == 0 and res.stdout.strip():
            try:
                loaded = json.loads(res.stdout)
                if isinstance(loaded, dict):
                    raw = loaded
                    source = f"base_branch:{base_branch}"
            except ValueError:
                pass

    if not raw:
        allow_working_tree = (not in_git) or (not base_exists) or (git_current_branch(repo_root) == base_branch)
        if allow_working_tree:
            local_cfg = load_project_config(specs_root)
            if local_cfg:
                raw = local_cfg
                source = "working_tree"

    merged_wip = dict(DEFAULT_WIP_CAPS)
    if isinstance(raw.get("wip_caps"), dict):
        for k, v in raw["wip_caps"].items():
            if k in merged_wip and not isinstance(v, bool):
                try:
                    iv = int(v)
                    if iv > 0:
                        merged_wip[k] = iv
                except (TypeError, ValueError):
                    pass

    protected = list(DEFAULT_PROTECTED_PATHS)
    if isinstance(raw.get("protected_paths"), list):
        protected = [str(p) for p in raw["protected_paths"] if str(p).strip()]

    human_only = list(DEFAULT_HUMAN_ONLY_SURFACES)
    if isinstance(raw.get("human_only_surfaces"), list):
        human_only = [str(s).strip().lower() for s in raw["human_only_surfaces"] if str(s).strip()]

    max_agent_tier = str(raw.get("agent_approval_max_complexity", "medium") or "medium").strip().lower()
    if max_agent_tier not in COMPLEXITY_RANK:
        max_agent_tier = "medium"

    cfg: dict[str, Any] = {
        "checks_cmd": str(raw.get("checks_cmd", "") or "").strip(),
        "checks_timeout_sec": _safe_int(raw.get("checks_timeout_sec"), DEFAULT_CHECKS_TIMEOUT_SEC, minimum=5),
        "hook_checks_cmd": str(raw.get("hook_checks_cmd", "") or "").strip(),
        "hook_timeout_sec": _safe_int(raw.get("hook_timeout_sec"), DEFAULT_HOOK_TIMEOUT_SEC, minimum=5),
        "require_checks_cmd": bool(raw.get("require_checks_cmd", True)),
        "max_rounds": _safe_int(raw.get("max_rounds"), DEFAULT_MAX_ROUNDS, minimum=1),
        "require_clean_tree": bool(raw.get("require_clean_tree", False)),
        "require_auditor_verdicts": bool(raw.get("require_auditor_verdicts", True)),
        "require_human_approval": bool(raw.get("require_human_approval", True)),
        "allow_agent_approval": bool(raw.get("allow_agent_approval", True)),
        "agent_approval_max_complexity": max_agent_tier,
        "human_only_surfaces": human_only,
        "protected_paths": protected,
        "wip_caps": merged_wip,
        "audit_attestation": "none" if str(raw.get("audit_attestation", "hook")).strip().lower() == "none" else "hook",
        "routing": raw.get("routing") if isinstance(raw.get("routing"), dict) else {},
        "surface_auditors": raw.get("surface_auditors") if isinstance(raw.get("surface_auditors"), dict) else {},
    }
    return cfg, source


def cards_ledger_path(specs_root: Path) -> Path:
    """Store canonical card control metadata in git common dir so agents cannot spoof it via proposal.md."""
    repo_root = repo_root_for(specs_root)
    if is_git_repo(repo_root):
        res = run_git(repo_root, "rev-parse", "--git-common-dir", timeout=10)
        if res.returncode == 0 and res.stdout.strip():
            git_dir = Path(res.stdout.strip())
            if not git_dir.is_absolute():
                git_dir = (repo_root / git_dir).resolve()
            return git_dir / "scrumban-cards.json"
    return specs_root / CARDS_LEDGER_FILE


def load_cards_ledger(specs_root: Path) -> dict[str, dict[str, Any]]:
    path = cards_ledger_path(specs_root)
    if not path.is_file():
        return {}
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else {}
    except (OSError, ValueError):
        return {}


@contextlib.contextmanager
def _ledger_lock(path: Path) -> Iterator[None]:
    """Serialize ledger read-modify-write: parallel auditor hooks attest at the same time."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path.with_name(path.name + ".lock"), "a", encoding="utf-8") as lock_fh:
        if fcntl is not None:
            fcntl.flock(lock_fh.fileno(), fcntl.LOCK_EX)
        yield


def _write_ledger(path: Path, ledger: dict[str, Any]) -> None:
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(ledger, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    tmp.replace(path)


def save_card_control(specs_root: Path, story_id: str, entry: dict[str, Any]) -> None:
    path = cards_ledger_path(specs_root)
    with _ledger_lock(path):
        ledger = load_cards_ledger(specs_root)
        ledger[story_id] = entry
        _write_ledger(path, ledger)


def update_card_control(specs_root: Path, story_id: str, mutate: Callable[[dict[str, Any]], None]) -> bool:
    """Apply `mutate` to an existing ledger entry under the lock. Return False if the card has no entry."""
    path = cards_ledger_path(specs_root)
    with _ledger_lock(path):
        ledger = load_cards_ledger(specs_root)
        entry = ledger.get(story_id)
        if not isinstance(entry, dict):
            return False
        mutate(entry)
        _write_ledger(path, ledger)
    return True


def get_card_control(specs_root: Path, story_id: str) -> dict[str, Any] | None:
    ledger = load_cards_ledger(specs_root)
    val = ledger.get(story_id)
    return val if isinstance(val, dict) else None


def resolve_trusted_base_branch(
    specs_root: Path,
    repo_root: Path,
    story_id: str,
    cos: str,
    frontmatter_base: str = "",
) -> tuple[str, list[str]]:
    """Resolve authoritative base_branch from control ledger + sprint state, flagging spoofing."""
    expected_base, expected_branch = resolve_story_branches(specs_root, repo_root, story_id, cos)
    ctrl = get_card_control(specs_root, story_id)
    errors: list[str] = []

    if ctrl and ctrl.get("base_branch"):
        trusted_base = str(ctrl["base_branch"])
        if frontmatter_base and frontmatter_base != trusted_base:
            errors.append(
                f"[CONTROL TAMPERING] proposal.md base_branch='{frontmatter_base}' differs from canonical '{trusted_base}'."
            )
        return trusted_base, errors

    # No ledger entry yet (legacy card): validate frontmatter base_branch against allowed protected base branches
    if frontmatter_base:
        allowed_bases = protected_branches(specs_root, repo_root) | {expected_base}
        if frontmatter_base not in allowed_bases or frontmatter_base == expected_branch or frontmatter_base.startswith(
            (f"{DEFAULT_BRANCH_PREFIX}/", f"{HOTFIX_BRANCH_PREFIX}/")
        ):
            errors.append(
                f"[CONTROL TAMPERING] proposal.md base_branch='{frontmatter_base}' is not an allowed base branch "
                f"(expected '{expected_base}')."
            )
            return expected_base, errors
        return frontmatter_base, errors
    return expected_base, errors


def canonical_column(ctrl: dict[str, Any] | None, info: dict[str, Any]) -> str:
    """Board column from the control ledger; proposal.md's `board_column` is display-only.

    Ledger entries written before the column was anchored fall back to `in_ready`, then to the frontmatter.
    Cards without a ledger entry use the frontmatter (`cmd_move` refuses to advance them past ready).
    """
    if ctrl:
        col = str(ctrl.get("board_column") or "").lower()
        if col in VALID_COLUMNS:
            return col
        if ctrl.get("in_ready") is True:
            return "ready"
    return str(info.get("board_column", "ready")).lower()


def check_control_integrity(specs_root: Path, info: dict[str, Any]) -> tuple[dict[str, Any], list[str]]:
    """Return authoritative control fields merged over `info`, plus any frontmatter tampering errors."""
    story_id = info["story_id"]
    ctrl = get_card_control(specs_root, story_id)
    effective = dict(info)
    errors: list[str] = []
    effective["has_ledger"] = bool(ctrl)
    if not ctrl:
        return effective, errors

    canon_col = canonical_column(ctrl, info)
    fm_col = str(info.get("board_column", "")).lower()
    if fm_col and fm_col != canon_col:
        errors.append(
            f"[CONTROL TAMPERING] proposal.md 'board_column'='{fm_col}' differs from canonical '{canon_col}' "
            f"(restore `board_column: {canon_col}`; columns change only via `scrumban_spec.py move`)."
        )
    effective["board_column"] = canon_col

    checks = [
        ("base_branch", str(ctrl.get("base_branch", "")), str(info.get("base_branch", ""))),
        ("git_branch", str(ctrl.get("git_branch", "")), str(info.get("git_branch", ""))),
        ("class_of_service", str(ctrl.get("class_of_service", "")).lower(), str(info.get("class_of_service", "")).lower()),
        ("complexity", str(ctrl.get("complexity", "medium")).lower(), str(info.get("complexity", "medium")).lower()),
    ]
    hint = f" (run `scrumban_spec.py propose {story_id} --update-meta` to sync legitimate metadata updates)"
    for key, canon, fm_val in checks:
        if canon and fm_val and fm_val != canon:
            errors.append(
                f"[CONTROL TAMPERING] proposal.md '{key}'='{fm_val}' was altered from canonical '{canon}'{hint}."
            )
        if canon:
            effective[key] = canon

    canon_surfaces = sorted(s.lower() for s in (ctrl.get("surfaces") or []))
    fm_surfaces = sorted(s.lower() for s in (info.get("surfaces") or []))
    if canon_surfaces != fm_surfaces:
        errors.append(
            f"[CONTROL TAMPERING] proposal.md 'surfaces'={fm_surfaces} was altered from canonical {canon_surfaces}{hint}."
        )
    effective["surfaces"] = canon_surfaces

    canon_limit = _safe_int(ctrl.get("round_limit"), DEFAULT_MAX_ROUNDS, minimum=1)
    fm_limit = _safe_int(info.get("round_limit"), canon_limit, minimum=1)
    if fm_limit != canon_limit:
        errors.append(
            f"[CONTROL TAMPERING] proposal.md 'round_limit'={fm_limit} was altered from canonical {canon_limit}."
        )
    effective["round_limit"] = canon_limit

    canon_round = _safe_int(ctrl.get("audit_round"), 1, minimum=1)
    effective["audit_round"] = canon_round
    effective["human_approved"] = ctrl.get("human_approved")
    return effective, errors


def protected_path_matches(rel_posix: str, pattern: str) -> bool:
    norm_path = strip_dot_slash(rel_posix)
    norm_pat = strip_dot_slash(pattern)
    if fnmatch.fnmatch(norm_path, norm_pat):
        return True
    if norm_pat.endswith("/**"):
        prefix = norm_pat[:-3].rstrip("/")
        if norm_path == prefix or norm_path.startswith(prefix + "/"):
            return True
    try:
        return PurePosixPath(norm_path).match(norm_pat)
    except ValueError:
        return False


def find_protected_violations(repo_root: Path, base_branch: str, patterns: list[str]) -> list[str]:
    """Detect files matching `protected_paths` that were added, modified, deleted, or renamed vs. `base_branch`."""
    if not patterns or not is_git_repo(repo_root):
        return []
    hits: dict[str, str] = {}

    if base_branch and git_branch_exists(repo_root, base_branch):
        diff = run_git(repo_root, "diff", "--name-status", f"{base_branch}...HEAD", timeout=15)
        if diff.returncode == 0:
            for line in diff.stdout.splitlines():
                parts = line.split("\t")
                if len(parts) < 2:
                    continue
                status = parts[0].strip()
                paths_to_check = parts[1:3] if status.startswith(("R", "C")) and len(parts) >= 3 else [parts[1]]
                for raw_p in paths_to_check:
                    p = strip_dot_slash(raw_p.strip())
                    if any(protected_path_matches(p, pat) for pat in patterns):
                        hits[p] = status[0]

    st = run_git(repo_root, "status", "--porcelain", "-uall", timeout=15)
    if st.returncode == 0:
        for line in st.stdout.splitlines():
            if len(line) < 4:
                continue
            xy = line[:2]
            raw_path = line[3:].strip()
            candidates = [p.strip('"') for p in raw_path.split(" -> ")]
            for raw_p in candidates:
                p = strip_dot_slash(raw_p)
                if any(protected_path_matches(p, pat) for pat in patterns):
                    code = "A" if xy == "??" else next((c for c in xy if c not in (" ", "?")), "M")
                    hits[p] = code

    return [f"{code} {path}" for path, code in sorted(hits.items())]


def parse_header_fields(path: Path) -> dict[str, str]:
    """Parse KEY: value lines at the top of a receipt/report file up to the first blank line."""
    if not path.is_file():
        return {}
    fields: dict[str, str] = {}
    for line in path.read_text(encoding="utf-8", errors="ignore").splitlines():
        if not line.strip():
            break
        if ":" in line:
            k, _, v = line.partition(":")
            fields[k.strip().upper()] = v.strip()
    return fields


def write_gate_receipt(
    change_dir: Path,
    round_num: int,
    *,
    verdict: str,
    fp: dict[str, str],
    checks_source: str,
    checks_cmd: str,
    exit_code: int,
    elapsed_sec: int,
    protected_hits: list[str],
    errors: list[str],
    output_tail: str,
    tasks_done: int,
    tasks_total: int,
    filename: str = "gate.md",
) -> Path:
    rd = change_dir / "rounds" / f"round-{round_num}"
    rd.mkdir(parents=True, exist_ok=True)
    gate_path = rd / filename
    summary_bullets = [
        f"Gate {verdict} (round {round_num}, tasks {tasks_done}/{tasks_total})",
        f"Checks ({checks_source}): exit {exit_code} in {elapsed_sec}s" if checks_cmd else "Checks: no command executed",
        f"Protected paths: {', '.join(protected_hits) if protected_hits else 'none changed'}",
        f"Code fingerprint: {fp['fingerprint']} (commit {fp['commit'][:7]}, clean={fp['tree_clean']})",
    ]
    prot_body = "\n".join(f"- `{p}`" for p in protected_hits) if protected_hits else "None changed."
    err_body = "\n".join(f"- {e}" for e in errors) if errors else "None."
    content = (
        f"GATE: {verdict}\n"
        f"ROUND: {round_num}\n"
        f"COMMIT: {fp['commit']}\n"
        f"CODE_FINGERPRINT: {fp['fingerprint']}\n"
        f"TREE_CLEAN: {fp['tree_clean']}\n"
        f"CHECKS_SOURCE: {checks_source}\n"
        f"EXIT_CODE: {exit_code}\n\n"
        "## Summary\n"
        + "\n".join(f"- {b}" for b in summary_bullets)
        + "\n\n## Protected Paths\n"
        + prot_body
        + "\n\n## Errors\n"
        + err_body
        + "\n\n## Command Output (Tail)\n```text\n"
        + (output_tail or "(no output)")
        + "\n```\n"
    )
    gate_path.write_text(content, encoding="utf-8")
    return gate_path


def verify_gate_receipt_valid(
    specs_root: Path,
    change_dir: Path,
    round_num: int,
    cfg: dict[str, Any],
    prefer_verification_receipt: bool = False,
    cur_fp_info: dict[str, str] | None = None,
    story_id: str = "",
) -> list[str]:
    """Return blocking reasons if the gate receipt is missing, FAIL, or stale.

    The receipt is read from the `.git` control ledger, which only `verify-gate` writes; the
    rounds/round-N/gate*.md files are human-readable reports and are never trusted.
    """
    # An archived card's folder is <date>-<story-id>, so callers outside changes/ pass story_id.
    gates = (get_card_control(specs_root, story_id or change_dir.name) or {}).get("gates") or {}
    ver_rec = gates.get(f"{round_num}:verification")
    use_ver = prefer_verification_receipt and isinstance(ver_rec, dict)
    rec = ver_rec if use_ver else gates.get(f"{round_num}:gate")
    name = "gate-verification.md" if use_ver else "gate.md"
    if not isinstance(rec, dict):
        return [
            f"Missing gate receipt: rounds/round-{round_num}/{name} was not recorded by `verify-gate` "
            "(run `scrumban_spec.py verify-gate` first; hand-written receipt files do not count)."
        ]
    if rec.get("verdict") != "PASS":
        return [f"verify-gate recorded GATE: {rec.get('verdict', 'MISSING')} for rounds/round-{round_num}/{name}, not PASS."]
    cur_fp = cur_fp_info if cur_fp_info is not None else code_fingerprint(specs_root)
    if rec.get("fingerprint") != cur_fp["fingerprint"]:
        return [
            f"Stale gate receipt: code changed after round-{round_num}/{name} was written "
            f"(recorded={rec.get('fingerprint')}, current={cur_fp['fingerprint']}). Re-run `verify-gate`."
        ]
    if cfg.get("require_clean_tree") and cur_fp["tree_clean"] != "yes":
        return ["Working tree has uncommitted changes outside scrumban-docs/specs/changes/ (require_clean_tree=true)."]
    return []


def verify_human_approval_valid(
    specs_root: Path,
    story_id: str,
    cfg: dict[str, Any],
    cur_fp_info: dict[str, str] | None = None,
) -> list[str]:
    """Verify a human recorded `approve-review <story-id>` matching current CODE_FINGERPRINT."""
    if not cfg.get("require_human_approval", True):
        return []
    ctrl = get_card_control(specs_root, story_id)
    approved = ctrl.get("human_approved") if ctrl else None
    if not isinstance(approved, dict) or not approved.get("code_fingerprint"):
        return [
            f"Missing Human Gate 3 approval for {story_id}. "
            f"The human must run `scrumban_spec.py approve-review {story_id}` in their own terminal after reviewing (or the agent records a chat approval with --via-agent for eligible low/medium cards; or set require_human_approval=false in scrumban.json)."
        ]
    cur_fp = cur_fp_info if cur_fp_info is not None else code_fingerprint(specs_root)
    if approved.get("code_fingerprint") != cur_fp["fingerprint"]:
        return [
            f"Stale Human Gate 3 approval for {story_id}: code changed after approval "
            f"(approved={approved.get('code_fingerprint')}, current={cur_fp['fingerprint']}). Re-run `approve-review`."
        ]
    return []


def latest_audit_verdicts(
    specs_root: Path, change_dir: Path, round_num: int, attestation: str, cur_fp: str
) -> tuple[dict[str, tuple[str, str, int]], int]:
    """Latest (verdict, fingerprint, round) per lens over rounds 1..round_num, plus current-round PASS count.

    With attestation="hook", a report counts only if the auditor subagent's PostToolUse hook recorded it
    in the ledger and the file still has the recorded hash; otherwise its verdict is "UNATTESTED".
    """
    audits = (get_card_control(specs_root, change_dir.name) or {}).get("audits") or {}
    latest: dict[str, tuple[str, str, int]] = {}
    current_round_passes = 0
    for r_idx in range(1, round_num + 1):
        rd = change_dir / "rounds" / f"round-{r_idx}"
        if not rd.is_dir():
            continue
        for af in sorted(rd.glob("audit-*.md")):
            lens = af.stem.removeprefix("audit-")
            hdr = parse_header_fields(af)
            raw_v = hdr.get("VERDICT", "")
            verdict = raw_v if raw_v in ("PASS", "CHANGES") else "INVALID"
            fp_hdr = hdr.get("CODE_FINGERPRINT", "")
            if attestation == "hook":
                rec = audits.get(f"{r_idx}:{lens}")
                if not isinstance(rec, dict) or rec.get("sha256") != hashlib.sha256(af.read_bytes()).hexdigest():
                    verdict = "UNATTESTED"
            latest[lens] = (verdict, fp_hdr, r_idx)
            if r_idx == round_num and verdict == "PASS" and fp_hdr == cur_fp:
                current_round_passes += 1
    return latest, current_round_passes


def verify_auditor_verdicts_valid(
    specs_root: Path,
    change_dir: Path,
    info: dict[str, Any],
    round_num: int,
    trusted_cfg: dict[str, Any],
    require_current_round_audit: bool = False,
    cur_fp_info: dict[str, str] | None = None,
) -> list[str]:
    """Verify every routed fresh auditor has VERDICT: PASS matching current CODE_FINGERPRINT."""
    plan = resolve_auditor_route(specs_root, info["complexity"], info["surfaces"], trusted_cfg=trusted_cfg)
    required_lenses = [a["lens"] for a in plan["auditors"]]
    if not required_lenses:
        return [
            "Auditor routing resolved to 0 auditors; refusing transition while require_auditor_verdicts=true "
            "(fix routing in base_branch scrumban-docs/specs/scrumban.json)."
        ]

    cur_fp = (cur_fp_info if cur_fp_info is not None else code_fingerprint(specs_root))["fingerprint"]
    latest, current_round_passes = latest_audit_verdicts(
        specs_root, change_dir, round_num, trusted_cfg.get("audit_attestation", "hook"), cur_fp
    )

    blockers: list[str] = []
    for lens in required_lenses:
        rec = latest.get(lens)
        if not rec:
            blockers.append(
                f"Fresh auditor 'auditor-{lens}' verdict is MISSING "
                f"(expected VERDICT: PASS + CODE_FINGERPRINT: {cur_fp} in rounds/round-{round_num}/audit-{lens}.md)."
            )
            continue
        verdict, fp_hdr, r_idx = rec
        if verdict == "UNATTESTED":
            blockers.append(
                f"Fresh auditor 'auditor-{lens}' report (round {r_idx}) is not attested: it was written outside "
                f"the auditor subagent, or edited afterwards. Re-run auditor-{lens}."
            )
        elif verdict != "PASS":
            blockers.append(
                f"Fresh auditor 'auditor-{lens}' verdict is {verdict} (round {r_idx}); fix findings and re-audit."
            )
        elif not fp_hdr:
            blockers.append(
                f"Fresh auditor 'auditor-{lens}' (round {r_idx}) is missing `CODE_FINGERPRINT: {cur_fp}` header."
            )
        elif fp_hdr != cur_fp:
            blockers.append(
                f"Fresh auditor 'auditor-{lens}' verdict from round {r_idx} is stale "
                f"(audited={fp_hdr}, current={cur_fp}). Re-run auditor-{lens}."
            )
    if require_current_round_audit and current_round_passes == 0:
        blockers.append(
            f"Rework round {round_num} requires at least one fresh auditor re-check in rounds/round-{round_num}/audit-*.md with VERDICT: PASS and CODE_FINGERPRINT: {cur_fp}."
        )
    return blockers


def discover_active_overlays(specs_root: Path) -> list[str]:
    """Discover stack overlay paths declared in project-context.md or scrumban-docs/specs/stack-overlays/."""
    found: list[str] = []
    repo_root = repo_root_for(specs_root)
    ctx_path = specs_root / "project-context.md"
    if ctx_path.is_file():
        ctx_text = ctx_path.read_text(encoding="utf-8", errors="ignore")
        for m in re.findall(r"`([^`]*scrumban-overlay\.md)`", ctx_text):
            if m not in found:
                found.append(m)
        for m in re.findall(r"`((?:scrumban-docs|docs)/specs/stack-overlays/[^`]+\.md)`", ctx_text):
            if m not in found:
                found.append(m)
    local_dir = specs_root / "stack-overlays"
    if local_dir.is_dir():
        for f in sorted(local_dir.glob("*.md")):
            rel = f.relative_to(repo_root).as_posix()
            if rel not in found:
                found.append(rel)
    return found


def resolve_auditor_route(
    specs_root: Path,
    complexity: str,
    surfaces: list[str],
    trusted_cfg: dict[str, Any] | None = None,
    base_branch: str = "",
) -> dict[str, Any]:
    """Deterministically map card complexity + surfaces to fresh auditor agents & model tiers using trusted config."""
    cfg = trusted_cfg if trusted_cfg is not None else load_trusted_config(specs_root, base_branch)[0]
    routing_tbl: dict[str, dict[str, str]] = dict(DEFAULT_ROUTING)
    if isinstance(cfg.get("routing"), dict):
        routing_tbl.update(cfg["routing"])
    surface_tbl: dict[str, dict[str, str]] = dict(DEFAULT_SURFACE_AUDITORS)
    if isinstance(cfg.get("surface_auditors"), dict):
        surface_tbl.update(cfg["surface_auditors"])

    tier = complexity.lower() if complexity.lower() in routing_tbl else "medium"
    raw_tier = routing_tbl.get(tier)
    auditors: dict[str, str] = dict(raw_tier) if isinstance(raw_tier, dict) else {"code-spec": "opus"}
    for surf in surfaces:
        extra = surface_tbl.get(surf.lower())
        if isinstance(extra, dict):
            auditors.update(extra)

    agent_specs = [
        {"lens": lens, "agent": f"auditor-{lens}", "model": model}
        for lens, model in auditors.items()
    ]
    return {
        "complexity": tier,
        "surfaces": [s.lower() for s in surfaces],
        "auditors": agent_specs,
        "active_stack_overlays": discover_active_overlays(specs_root),
    }


def inspect_audit_rounds(change_dir: Path) -> list[dict[str, Any]]:
    """Read per-round fresh auditor verdicts under changes/<id>/rounds/round-N/audit-*.md."""
    rounds_dir = change_dir / "rounds"
    if not rounds_dir.is_dir():
        return []
    rounds: list[dict[str, Any]] = []
    for rd in sorted((p for p in rounds_dir.iterdir() if p.is_dir() and p.name.startswith("round-")), key=lambda p: p.name):
        verdicts: dict[str, str] = {}
        for af in sorted(rd.glob("audit-*.md")):
            lens = af.stem.removeprefix("audit-")
            first_line = af.read_text(encoding="utf-8", errors="ignore").splitlines()[0].strip() if af.stat().st_size > 0 else ""
            m = re.fullmatch(r"VERDICT:\s*(PASS|CHANGES)", first_line)
            verdicts[lens] = m.group(1) if m else "INVALID"
        rounds.append({"round": rd.name, "verdicts": verdicts})
    return rounds


def utc_now_iso() -> str:
    return dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def parse_iso_utc(raw: str) -> dt.datetime | None:
    if not raw:
        return None
    try:
        return dt.datetime.fromisoformat(raw.replace("Z", "+00:00"))
    except ValueError:
        return None


def global_memsearch_dir() -> Path:
    override = os.environ.get("SCRUMBAN_GLOBAL_DIR", "").strip()
    if override:
        return Path(override).expanduser().resolve()
    return (Path.home() / ".memsearch").resolve()


def load_global_registry() -> dict[str, Any]:
    reg_path = global_memsearch_dir() / GLOBAL_REGISTRY_FILE
    if not reg_path.is_file():
        return {"projects": {}}
    try:
        data = json.loads(reg_path.read_text(encoding="utf-8"))
        if isinstance(data, dict) and isinstance(data.get("projects"), dict):
            return data
    except (OSError, ValueError):
        pass
    return {"projects": {}}


def save_global_registry(data: dict[str, Any]) -> bool:
    try:
        gdir = global_memsearch_dir()
        gdir.mkdir(parents=True, exist_ok=True)
        reg_path = gdir / GLOBAL_REGISTRY_FILE
        tmp = reg_path.with_suffix(".tmp")
        tmp.write_text(json.dumps(data, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        tmp.replace(reg_path)
        return True
    except OSError:
        return False


def register_project_globally(repo_root: Path, specs_root: Path, force_write: bool = False) -> None:
    """Fail-open passive registration so the global multi-project board stays current (debounced to avoid churn)."""
    if os.environ.get("SCRUMBAN_NO_GLOBAL_REGISTER", "").strip() in {"1", "true", "yes"}:
        return
    try:
        reg = load_global_registry()
        key = repo_root.resolve().as_posix()
        new_entry = {
            "name": repo_root.resolve().name,
            "repo_root": key,
            "specs_dir": specs_root.resolve().as_posix(),
            "has_memsearch": (repo_root / ".memsearch.toml").is_file() or (repo_root / ".memsearch").is_dir(),
        }
        existing = reg["projects"].get(key)
        if not force_write and isinstance(existing, dict):
            same_meta = all(existing.get(k) == v for k, v in new_entry.items())
            prev_ts = parse_iso_utc(str(existing.get("last_seen", "")))
            if same_meta and prev_ts is not None:
                age_sec = (dt.datetime.now(dt.timezone.utc) - prev_ts).total_seconds()
                if age_sec < 600:
                    return
        new_entry["last_seen"] = utc_now_iso()
        reg["projects"][key] = new_entry
        save_global_registry(reg)
    except OSError:
        pass


def append_timeline_event(change_dir: Path, event: dict[str, Any]) -> None:
    tl_path = change_dir / TIMELINE_FILE
    payload = {"ts": utc_now_iso(), **event}
    with tl_path.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(payload) + "\n")


def compute_timeline_metrics(change_dir: Path, now_dt: dt.datetime | None = None) -> dict[str, Any]:
    """Compute Agent Active vs. Human Review/Wait minutes, Flow Efficiency, and rework count from timeline.jsonl."""
    tl_path = change_dir / TIMELINE_FILE
    events: list[dict[str, Any]] = []
    if tl_path.is_file():
        for line in tl_path.read_text(encoding="utf-8", errors="ignore").splitlines():
            s = line.strip()
            if not s:
                continue
            try:
                ev = json.loads(s)
                if isinstance(ev, dict):
                    events.append(ev)
            except ValueError:
                continue

    if not events:
        return {
            "agent_active_min": 0.0,
            "human_wait_min": 0.0,
            "ready_wait_min": 0.0,
            "cycle_time_min": 0.0,
            "flow_efficiency_pct": 0.0,
            "rework_count": 0,
            "paused": False,
            "event_count": 0,
        }

    end_dt = now_dt or dt.datetime.now(dt.timezone.utc)
    cur_col: str | None = None
    paused = False
    in_cycle = False
    agent_sec = 0.0
    human_sec = 0.0
    ready_sec = 0.0
    cycle_sec = 0.0
    rework_count = 0
    prev_ts: dt.datetime | None = None
    finished = False

    def credit(delta_sec: float) -> None:
        nonlocal agent_sec, human_sec, ready_sec, cycle_sec
        if delta_sec <= 0 or paused or cur_col is None:
            return
        if cur_col in AGENT_ACTIVE_COLUMNS:
            agent_sec += delta_sec
        elif cur_col in HUMAN_WAIT_COLUMNS:
            human_sec += delta_sec
        elif cur_col == "ready":
            ready_sec += delta_sec
        if in_cycle and cur_col != "ready":
            cycle_sec += delta_sec

    for ev in events:
        ts = parse_iso_utc(str(ev.get("ts", "")))
        if ts is None:
            continue
        if prev_ts is not None:
            credit((ts - prev_ts).total_seconds())
        etype = str(ev.get("event", ""))
        if etype in ("propose", "move"):
            new_col = str(ev.get("to", "ready")).lower()
            cur_col = new_col
            if new_col == "dev_doing":
                in_cycle = True
            if new_col == "rework":
                rework_count += 1
        elif etype == "pause":
            paused = True
        elif etype == "resume":
            paused = False
        elif etype == "archive":
            finished = True
            cur_col = None
        prev_ts = ts

    if not finished and prev_ts is not None:
        credit((end_dt - prev_ts).total_seconds())

    agent_min = round(agent_sec / 60.0, 2)
    human_min = round(human_sec / 60.0, 2)
    ready_min = round(ready_sec / 60.0, 2)
    cycle_min = round(cycle_sec / 60.0, 2)
    flow_eff = round((agent_min / cycle_min) * 100.0, 1) if cycle_min > 0 else 0.0
    return {
        "agent_active_min": agent_min,
        "human_wait_min": human_min,
        "ready_wait_min": ready_min,
        "cycle_time_min": cycle_min,
        "flow_efficiency_pct": flow_eff,
        "rework_count": rework_count,
        "paused": paused,
        "event_count": len(events),
    }


def append_jsonl(path: Path, record: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(record) + "\n")


def load_delivery_records(specs_root: Path, use_global: bool = False) -> list[dict[str, Any]]:
    path = (global_memsearch_dir() / GLOBAL_METRICS_FILE) if use_global else (specs_root / DELIVERY_LOG_REL)
    if not path.is_file():
        return []
    rows: list[dict[str, Any]] = []
    for line in path.read_text(encoding="utf-8", errors="ignore").splitlines():
        s = line.strip()
        if not s:
            continue
        try:
            obj = json.loads(s)
            if isinstance(obj, dict):
                rows.append(obj)
        except ValueError:
            continue
    return rows


def compute_calibration_summary(
    records: list[dict[str, Any]],
    complexity: str | None = None,
    capability: str | None = None,
) -> dict[str, Any]:
    filtered = records
    if complexity:
        filtered = [r for r in filtered if str(r.get("complexity", "")).lower() == complexity.lower()]
    if capability:
        filtered = [r for r in filtered if capability in (r.get("capabilities") or [r.get("capability")])]

    def summarize_bucket(bucket: list[dict[str, Any]]) -> dict[str, Any]:
        agent_actuals = [float(r["actual_agent_min"]) for r in bucket if r.get("actual_agent_min") is not None]
        human_actuals = [float(r["actual_human_min"]) for r in bucket if r.get("actual_human_min") is not None]
        agent_ratios = [float(r["agent_ratio"]) for r in bucket if r.get("agent_ratio") is not None]
        human_ratios = [float(r["human_ratio"]) for r in bucket if r.get("human_ratio") is not None]
        flow_effs = [float(r["flow_efficiency_pct"]) for r in bucket if r.get("flow_efficiency_pct") is not None]
        reworks = [int(r.get("rework_count", 0)) for r in bucket]
        return {
            "count": len(bucket),
            "median_actual_agent_min": round(median(agent_actuals), 1) if agent_actuals else None,
            "median_actual_human_min": round(median(human_actuals), 1) if human_actuals else None,
            "median_agent_ratio": round(median(agent_ratios), 2) if agent_ratios else None,
            "median_human_ratio": round(median(human_ratios), 2) if human_ratios else None,
            "median_flow_efficiency_pct": round(median(flow_effs), 1) if flow_effs else None,
            "rework_rate_pct": round((sum(1 for x in reworks if x > 0) / len(reworks)) * 100.0, 1) if reworks else 0.0,
        }

    by_tier: dict[str, dict[str, Any]] = {}
    for tier in VALID_COMPLEXITIES:
        sub = [r for r in filtered if str(r.get("complexity", "")).lower() == tier]
        if sub:
            by_tier[tier] = summarize_bucket(sub)

    return {
        "total_completed": len(filtered),
        "overall": summarize_bucket(filtered),
        "by_complexity": by_tier,
        "recent": filtered[-15:],
    }


def sprint_state_path(specs_root: Path) -> Path:
    """Store active sprint state in git's common dir when inside a git repo so it persists across branch switches."""
    repo_root = repo_root_for(specs_root)
    if is_git_repo(repo_root):
        res = run_git(repo_root, "rev-parse", "--git-common-dir", timeout=10)
        if res.returncode == 0 and res.stdout.strip():
            git_dir = Path(res.stdout.strip())
            if not git_dir.is_absolute():
                git_dir = (repo_root / git_dir).resolve()
            return git_dir / "scrumban-sprint.json"
    return specs_root / SPRINT_STATE_FILE


def load_sprint_state(specs_root: Path) -> dict[str, Any] | None:
    for path in (sprint_state_path(specs_root), specs_root / SPRINT_STATE_FILE):
        if path.is_file():
            try:
                data = json.loads(path.read_text(encoding="utf-8"))
                if isinstance(data, dict) and data.get("active"):
                    return data
            except ValueError:
                continue
    return None


def save_sprint_state(specs_root: Path, state: dict[str, Any] | None) -> None:
    path = sprint_state_path(specs_root)
    legacy = specs_root / SPRINT_STATE_FILE
    if state is None:
        for p in (path, legacy):
            if p.is_file():
                p.unlink()
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(state, indent=2) + "\n", encoding="utf-8")


def protected_branches(specs_root: Path, repo_root: Path) -> set[str]:
    names = set(PROTECTED_BASE_NAMES)
    state = load_sprint_state(specs_root)
    if state:
        if state.get("production_branch"):
            names.add(str(state["production_branch"]))
        if state.get("integration_branch"):
            names.add(str(state["integration_branch"]))
    else:
        if is_git_repo(repo_root) and git_branch_exists(repo_root, DEFAULT_INTEGRATION_BRANCH):
            names.add(DEFAULT_INTEGRATION_BRANCH)
    return names


def resolve_story_branches(specs_root: Path, repo_root: Path, story_id: str, cos: str) -> tuple[str, str]:
    """Return (base_branch, git_branch) honoring sprint integration mode and Expedite hotfix bypass."""
    state = load_sprint_state(specs_root)
    prod = state["production_branch"] if state and state.get("production_branch") else git_detect_production_branch(repo_root)
    slug = re.sub(r"[^a-zA-Z0-9._-]+", "-", story_id.strip()).strip("-") or "card"
    if cos.lower() == "expedite":
        return prod, f"{HOTFIX_BRANCH_PREFIX}/{slug}"
    if state and state.get("integration_branch"):
        return str(state["integration_branch"]), f"{DEFAULT_BRANCH_PREFIX}/{slug}"
    return prod, f"{DEFAULT_BRANCH_PREFIX}/{slug}"


def ensure_story_branch(repo_root: Path, specs_root: Path, base_branch: str, git_branch: str) -> tuple[bool, str]:
    """Ensure the repository is checked out on `git_branch`, creating it from `base_branch` when safe."""
    if not is_git_repo(repo_root):
        return True, "Not inside a git repository; skipped branch check."

    cur = git_current_branch(repo_root)
    prot = protected_branches(specs_root, repo_root)
    if cur == git_branch:
        return True, f"Already on story branch '{git_branch}'."

    if cur in prot:
        if git_is_dirty(repo_root):
            return False, (
                f"Protected branch '{cur}' has uncommitted changes. "
                f"Stash or clean '{cur}' before switching to '{git_branch}'."
            )
        if git_branch_exists(repo_root, git_branch):
            res = run_git(repo_root, "checkout", git_branch)
            if res.returncode != 0:
                return False, f"Failed to switch to '{git_branch}': {(res.stderr or res.stdout).strip()}"
            return True, f"Switched from '{cur}' to existing story branch '{git_branch}'."
        if not git_branch_exists(repo_root, base_branch):
            return False, f"Base branch '{base_branch}' does not exist locally."
        res = run_git(repo_root, "checkout", "-b", git_branch, base_branch)
        if res.returncode != 0:
            return False, f"Failed to create '{git_branch}' from '{base_branch}': {(res.stderr or res.stdout).strip()}"
        return True, f"Created and checked out '{git_branch}' from '{base_branch}'."

    return False, (
        f"Currently on unrelated branch '{cur}', expected '{git_branch}' (or clean '{base_branch}'). "
        "Finish or stash the other branch first so changes never bleed across stories."
    )


# Every templated span carries SCAFFOLD_MARKER. verify-gate and archive refuse a card while
# any marker remains, so an unedited scaffold can never pass. Projects can override any of
# these files in scrumban-docs/specs/templates/ (string.Template syntax: ${story_id}, ${cap}, ...).
SCAFFOLD_MARKER = "TODO(scaffold)"

DEFAULT_TEMPLATES: dict[str, str] = {
    "proposal.md": """# Proposal: [${story_id}] ${title}

## Summary
- TODO(scaffold): 3 to 5 concise bullets summarizing what this card delivers, why it matters, and key boundaries.

- **Parent PRD**: `${prd}` | **Class of Service**: `${cos}` | **Complexity**: `${complexity}`
- **Persona & JTBD**: TODO(scaffold): As a <persona>, when <trigger>, I want <capability> so I can <measurable outcome>.

## Why
TODO(scaffold): the problem, its current baseline, and why this slice is needed now.

## What Changes
- **ADDED**: TODO(scaffold): behavior this card adds
- **MODIFIED**: TODO(scaffold): behavior this card changes, or "none"

## Capabilities & Disjoint File Ownership
- **Capability Affected**: `${cap}` (`scrumban-docs/specs/capabilities/${cap}/spec.md`)
- **Files / Modules Owned**: TODO(scaffold): paths this card changes (must not overlap other active cards)
""",
    "design.md": """# Technical Design: [${story_id}]

## 1. Interface Contract (locked before parallel work starts)
TODO(scaffold): functions, CLI flags, APIs or file formats this card adds or changes, with inputs, outputs and errors.

## 2. Data, Security & Failure Notes
TODO(scaffold): data touched, trust boundaries or authorization rules, and how failures surface.

## 3. Verification Command
TODO(scaffold): the command that proves this card works (normally the test command in dev/rules/WORKFLOW.md). Pass it to `verify-gate --test-cmd`.
""",
    "tasks.md": """# Implementation Tasks: [${story_id}]

- [ ] 1.1 TODO(scaffold): lock the interface contract in design.md
- [ ] 1.2 TODO(scaffold): write failing tests for the Q1-Q4 scenarios in specs/${cap}/spec.md
- [ ] 1.3 TODO(scaffold): implement until the tests pass
- [ ] 1.4 Run `verify-gate ${story_id} --test-cmd "<verification command>"` and fix every failure
""",
    "spec.md": """# Delta Specification: ${cap} (${story_id})

## ADDED Requirements

### Requirement: ${title}
The system SHALL TODO(scaffold): one normative sentence describing the behavior.

#### Scenario: [Q1 Happy Path] TODO(scaffold): scenario name
- **GIVEN** TODO(scaffold): starting state
- **WHEN** TODO(scaffold): action
- **THEN** TODO(scaffold): observable result

#### Scenario: [Q2 Validation & Boundary] TODO(scaffold): scenario name
- **GIVEN** TODO(scaffold): starting state
- **WHEN** TODO(scaffold): empty, malformed or out-of-range input
- **THEN** TODO(scaffold): the specific error or rejection

#### Scenario: [Q3 Security & Authorization] TODO(scaffold): scenario name, or "N/A - <reason>" if there is no trust boundary
- **GIVEN** TODO(scaffold): an unauthorized caller or untrusted input
- **WHEN** TODO(scaffold): the caller attempts the action
- **THEN** TODO(scaffold): the action is refused without leaking data

#### Scenario: [Q4 Failure & Resilience] TODO(scaffold): scenario name
- **GIVEN** TODO(scaffold): a dependency or resource fails
- **WHEN** TODO(scaffold): the operation runs
- **THEN** TODO(scaffold): the failure is reported clearly and no partial state is left behind
""",
}


def parse_simple_yaml(yaml_text: str) -> dict[str, str]:
    result: dict[str, str] = {}
    for raw in yaml_text.splitlines():
        stripped = raw.strip()
        if not stripped or stripped.startswith("#") or ":" not in stripped:
            continue
        k, _, v = stripped.partition(":")
        result[k.strip()] = v.strip().strip("\"'")
    return result


def parse_task_counts(tasks_md: Path) -> tuple[int, int]:
    if not tasks_md.is_file():
        return 0, 0
    text = tasks_md.read_text(encoding="utf-8")
    done = len(re.findall(r"^\s*-\s*\[[xX]\]\s+", text, flags=re.MULTILINE))
    todo = len(re.findall(r"^\s*-\s*\[\s\]\s+", text, flags=re.MULTILINE))
    return done, done + todo


def extract_modified_requirements(spec_md: Path) -> list[str]:
    if not spec_md.is_file():
        return []
    text = spec_md.read_text(encoding="utf-8")
    reqs: list[str] = []
    for sec_match in SECTION_RE.finditer(text):
        mode = sec_match.group(1)
        if mode in ("MODIFIED", "REMOVED"):
            for req_m in REQ_BLOCK_RE.finditer(sec_match.group(2)):
                reqs.append(req_m.group(2).strip())
    return reqs


def parse_yaml_list(raw: str) -> list[str]:
    cleaned = raw.strip()
    if cleaned.startswith("[") and cleaned.endswith("]"):
        cleaned = cleaned[1:-1]
    return [item.strip().strip("\"'") for item in cleaned.split(",") if item.strip().strip("\"'")]


def parse_opt_float(raw: str) -> float | None:
    s = raw.strip()
    if not s or s.lower() in {"none", "null", "n/a", "-"}:
        return None
    try:
        return float(s)
    except ValueError:
        return None


def extract_summary_bullets(md_text: str, max_items: int = 5) -> list[str]:
    m = re.search(r"^##\s+Summary\s*\r?\n(.*?)(?=\r?\n##\s+|\Z)", md_text, flags=re.DOTALL | re.MULTILINE)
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


def inspect_change_dir(change_dir: Path) -> dict[str, Any]:
    proposal = change_dir / "proposal.md"
    fm: dict[str, str] = {}
    text = ""
    if proposal.is_file():
        text = proposal.read_text(encoding="utf-8")
        m = FRONTMATTER_RE.match(text)
        if m:
            fm = parse_simple_yaml(m.group(1))

    story_id = fm.get("story_id", change_dir.name)
    column = fm.get("board_column", "ready").lower()
    cos = fm.get("class_of_service", "standard").lower()
    complexity = fm.get("complexity", "medium").lower()
    if complexity not in VALID_COMPLEXITIES:
        complexity = "medium"
    surfaces = [s.lower() for s in parse_yaml_list(fm.get("surfaces", ""))]
    started_str = fm.get("started_at", "")
    rework_note = fm.get("rework_note", "")
    prd_id = fm.get("parent_prd", "PRD-TBD")
    base_branch = fm.get("base_branch", "")
    git_branch = fm.get("git_branch", "")
    est_agent_min = parse_opt_float(fm.get("est_agent_min", ""))
    est_human_min = parse_opt_float(fm.get("est_human_min", ""))
    try:
        audit_round = max(1, int(fm.get("audit_round", "1") or "1"))
    except ValueError:
        audit_round = 1
    try:
        round_limit = max(1, int(fm.get("round_limit", str(DEFAULT_MAX_ROUNDS)) or str(DEFAULT_MAX_ROUNDS)))
    except ValueError:
        round_limit = DEFAULT_MAX_ROUNDS

    title_m = re.search(r"^#\s+Proposal:\s*(?:\[[^\]]+\]\s*)?(.+)$", text, flags=re.MULTILINE)
    title = title_m.group(1).strip() if title_m else story_id
    summary_bullets = extract_summary_bullets(text)

    age_days = 0.0
    if started_str:
        try:
            started_dt = dt.date.fromisoformat(started_str[:10])
            age_days = max(0.0, float((dt.date.today() - started_dt).days) + 1.0)
        except ValueError:
            age_days = 0.0

    done_tasks, total_tasks = parse_task_counts(change_dir / "tasks.md")
    specs_root = change_dir / "specs"
    caps: list[str] = []
    mutated_reqs: list[str] = []
    if specs_root.is_dir():
        for cap_dir in sorted(p for p in specs_root.iterdir() if p.is_dir()):
            caps.append(cap_dir.name)
            for req_name in extract_modified_requirements(cap_dir / "spec.md"):
                mutated_reqs.append(f"{cap_dir.name}::{req_name}")

    sle = SLE_DAYS_BY_COS.get(cos, 4.5)
    return {
        "folder": change_dir.name,
        "story_id": story_id,
        "title": title,
        "summary": summary_bullets,
        "parent_prd": prd_id,
        "board_column": column,
        "class_of_service": cos,
        "complexity": complexity,
        "surfaces": surfaces,
        "base_branch": base_branch,
        "git_branch": git_branch,
        "est_agent_min": est_agent_min,
        "est_human_min": est_human_min,
        "started_at": started_str,
        "age_days": age_days,
        "sle_days": sle,
        "age_pct_sle": round((age_days / sle) * 100.0, 1) if sle > 0 else 0.0,
        "tasks_done": done_tasks,
        "tasks_total": total_tasks,
        "capabilities": caps,
        "mutated_requirements": mutated_reqs,
        "rework_note": rework_note,
        "audit_round": audit_round,
        "round_limit": round_limit,
        "audit_rounds": inspect_audit_rounds(change_dir),
        "timing": compute_timeline_metrics(change_dir),
    }


def load_effective_cards(specs_root: Path) -> list[dict[str, Any]]:
    """All active cards under changes/, with the board column taken from the control ledger."""
    changes_dir = specs_root / "changes"
    if not changes_dir.is_dir():
        return []
    ledger = load_cards_ledger(specs_root)
    cards: list[dict[str, Any]] = []
    for d in sorted(p for p in changes_dir.iterdir() if p.is_dir()):
        card = inspect_change_dir(d)
        ctrl = ledger.get(card["story_id"])
        card["board_column"] = canonical_column(ctrl if isinstance(ctrl, dict) else None, card)
        cards.append(card)
    return cards


def cmd_status(args: argparse.Namespace) -> int:
    specs_root = Path(args.specs_dir).resolve()
    if warning := two_ledgers_warning(repo_root_for(specs_root)):
        print(warning, file=sys.stderr)
    register_project_globally(repo_root_for(specs_root), specs_root)
    cfg, _ = load_trusted_config(specs_root)
    wip_ready = args.wip_ready if args.wip_ready is not None else cfg["wip_caps"]["ready"]
    wip_dev = args.wip_dev if args.wip_dev is not None else cfg["wip_caps"]["dev"]
    wip_review = args.wip_review if args.wip_review is not None else cfg["wip_caps"]["review"]
    wip_qa = args.wip_qa if args.wip_qa is not None else cfg["wip_caps"]["qa"]
    cards = load_effective_cards(specs_root)

    by_col: dict[str, list[dict[str, Any]]] = {c: [] for c in VALID_COLUMNS}
    for card in cards:
        col = card["board_column"] if card["board_column"] in by_col else "ready"
        by_col[col].append(card)

    dev_wip = len(by_col["dev_doing"]) + len(by_col["dev_audit"]) + len(by_col["dev_done"])
    rev_wip = len(by_col["human_review"]) + len(by_col["rework"])
    ver_wip = len(by_col["verification"])
    ready_wip = len(by_col["ready"])
    backlog_count = len(by_col["backlog"])
    active_wip = dev_wip + rev_wip + ver_wip

    # Check requirement collisions across active cards
    req_owners: dict[str, list[str]] = {}
    for card in cards:
        if card["board_column"] not in ("backlog", "ready"):
            for r in card["mutated_requirements"]:
                req_owners.setdefault(r, []).append(card["story_id"])
    collisions = {r: owners for r, owners in req_owners.items() if len(owners) > 1}

    sprint_state = load_sprint_state(specs_root)
    report = {
        "specs_root": specs_root.as_posix(),
        "sprint": sprint_state,
        "wip_summary": {
            "backlog": backlog_count,
            "ready": f"{ready_wip}/{wip_ready}",
            "development_loop": f"{dev_wip}/{wip_dev}",
            "human_review": f"{rev_wip}/{wip_review}",
            "verification": f"{ver_wip}/{wip_qa}",
            "total_active": f"{active_wip}/{wip_dev + wip_review + wip_qa}",
        },
        "replenishment_needed": ready_wip <= 3,
        "collisions": collisions,
        "cards": cards,
    }

    if args.json:
        print(json.dumps(report, indent=2))
        return 0

    print("=== Spec-Driven Scrumban Board Status ===")
    if sprint_state:
        print(
            f"Sprint   : {sprint_state.get('sprint_id')} | "
            f"integration={sprint_state.get('integration_branch')} -> prod={sprint_state.get('production_branch')} "
            f"(merge_mode={sprint_state.get('merge_mode', 'local')})"
        )
    print(
        f"WIP Caps : Backlog={backlog_count} (not in sprint) | Ready={ready_wip}/{wip_ready} | "
        f"1.Dev={dev_wip}/{wip_dev} | "
        f"2.Review={rev_wip}/{wip_review} | "
        f"3.Verify={ver_wip}/{wip_qa} | "
        f"Total Active={active_wip}"
    )
    if ready_wip <= 3:
        print("[TRIGGER] Ready queue <= 3 cards: Run 25-min Replenishment Huddle from Sprint Backlog!")
    if collisions:
        for req_key, owners in collisions.items():
            print(f"[COLLISION] Parallel cards {owners} mutate identical requirement '{req_key}'!")

    for card in cards:
        rework_flag = " [🔴 REWORK]" if card["board_column"] == "rework" or card["rework_note"] else ""
        age_warn = " [⚠️ >70% SLE]" if card["age_pct_sle"] >= 70.0 else ""
        branch_sfx = f" | branch={card['git_branch']}" if card.get("git_branch") else ""
        print(
            f"  - [{card['story_id']}] col={card['board_column']}{rework_flag} | "
            f"CoS={card['class_of_service']} | tier={card['complexity']} | "
            f"tasks={card['tasks_done']}/{card['tasks_total']} | "
            f"age={card['age_days']}d ({card['age_pct_sle']}% SLE){age_warn}{branch_sfx}"
        )
    return 0


def _card_has_left_ready(change_dir: Path, info: dict[str, Any], ctrl: dict[str, Any] | None) -> bool:
    """Return True if the card has ever moved out of `ready` (cannot be spoofed via proposal.md)."""
    if ctrl is not None and ctrl.get("in_ready") is False:
        return True
    if canonical_column(ctrl, info) not in ("backlog", "ready"):
        return True
    if (change_dir / "rounds").is_dir():
        return True
    tl_path = change_dir / TIMELINE_FILE
    if tl_path.is_file():
        for line in tl_path.read_text(encoding="utf-8", errors="ignore").splitlines():
            s = line.strip()
            if not s:
                continue
            try:
                ev = json.loads(s)
            except ValueError:
                continue
            if isinstance(ev, dict) and ev.get("event") == "move" and str(ev.get("to", "ready")).lower() not in ("backlog", "ready"):
                return True
    return False


def cmd_propose_update_meta(
    args: argparse.Namespace,
    specs_root: Path,
    repo_root: Path,
    change_dir: Path,
) -> int:
    """Non-destructively update card metadata in `proposal.md` + `.git/scrumban-cards.json`."""
    proposal_path = change_dir / "proposal.md"
    if not proposal_path.is_file():
        print(f"[ERROR] Active card proposal.md not found: {proposal_path.as_posix()}")
        return 1

    info = inspect_change_dir(change_dir)
    ctrl = get_card_control(specs_root, args.story_id)
    in_ready = not _card_has_left_ready(change_dir, info, ctrl)

    canon_cos = str((ctrl.get("class_of_service") if ctrl else "") or info["class_of_service"] or "standard").lower()
    canon_complexity = str((ctrl.get("complexity") if ctrl else "") or info["complexity"] or "medium").lower()
    canon_surfaces = sorted(
        s.lower() for s in ((ctrl.get("surfaces") if (ctrl and "surfaces" in ctrl) else info.get("surfaces")) or [])
    )

    new_cos = str(args.cos or info["class_of_service"] or canon_cos).lower()
    new_complexity = str(args.complexity or info["complexity"] or canon_complexity).lower()
    if new_complexity not in VALID_COMPLEXITIES:
        new_complexity = canon_complexity
    if args.surfaces is not None:
        new_surfaces = sorted({s.strip().lower() for s in args.surfaces.split(",") if s.strip()})
    else:
        new_surfaces = sorted({s.strip().lower() for s in info.get("surfaces", []) if s.strip()})

    expected_base, expected_branch = resolve_story_branches(specs_root, repo_root, args.story_id, new_cos)
    canon_base = str((ctrl.get("base_branch") if ctrl else "") or info.get("base_branch") or expected_base)
    canon_branch = str((ctrl.get("git_branch") if ctrl else "") or info.get("git_branch") or expected_branch)

    if args.base_branch:
        new_base = args.base_branch
    elif in_ready and new_cos != canon_cos:
        new_base = expected_base
    else:
        new_base = canon_base

    if args.branch:
        new_branch = args.branch
    elif in_ready and new_cos != canon_cos:
        new_branch = expected_branch
    else:
        new_branch = canon_branch

    if not args.force:
        blockers: list[str] = []
        allowed_bases = protected_branches(specs_root, repo_root) | {expected_base}
        if (
            new_base not in allowed_bases
            or new_base == new_branch
            or new_base.startswith((f"{DEFAULT_BRANCH_PREFIX}/", f"{HOTFIX_BRANCH_PREFIX}/"))
        ):
            blockers.append(f"Invalid base_branch '{new_base}' (expected one of {sorted(allowed_bases)}).")

        if not in_ready:
            if COMPLEXITY_RANK.get(new_complexity, 1) < COMPLEXITY_RANK.get(canon_complexity, 1):
                blockers.append(f"Cannot downgrade complexity '{canon_complexity}' -> '{new_complexity}' after leaving 'ready'.")
            removed_surfaces = sorted(set(canon_surfaces) - set(new_surfaces))
            if removed_surfaces:
                blockers.append(f"Cannot remove surface(s) {removed_surfaces} after leaving 'ready'.")
            if new_cos != canon_cos:
                blockers.append(f"Cannot change class_of_service '{canon_cos}' -> '{new_cos}' after leaving 'ready'.")
            if new_base != canon_base:
                blockers.append(f"Cannot change base_branch '{canon_base}' -> '{new_base}' after leaving 'ready'.")
            if new_branch != canon_branch:
                blockers.append(f"Cannot change git_branch '{canon_branch}' -> '{new_branch}' after leaving 'ready'.")

        if blockers:
            print(f"[META BLOCKED] Refusing metadata update for {args.story_id}:")
            for b in blockers:
                print(f"  - {b}")
            print("  Pass --force only on explicit human request.")
            return 1

    cfg, _ = load_trusted_config(specs_root, new_base)
    fm_updates: dict[str, str] = {
        "class_of_service": new_cos,
        "complexity": new_complexity,
        "surfaces": f"[{', '.join(new_surfaces)}]",
        "base_branch": new_base,
        "git_branch": new_branch,
    }
    if args.prd is not None:
        fm_updates["parent_prd"] = args.prd
    if args.est_agent_min is not None:
        fm_updates["est_agent_min"] = f"{args.est_agent_min:g}"
    if args.est_human_min is not None:
        fm_updates["est_human_min"] = f"{args.est_human_min:g}"
    update_proposal_frontmatter(proposal_path, fm_updates)

    routing_escalated = (
        new_complexity != canon_complexity or new_surfaces != canon_surfaces or new_cos != canon_cos
    )
    updated_ctrl = {
        "story_id": args.story_id,
        "base_branch": new_base,
        "git_branch": new_branch,
        "class_of_service": new_cos,
        "complexity": new_complexity,
        "surfaces": new_surfaces,
        "in_ready": in_ready,
        "board_column": canonical_column(ctrl, info),
        "audit_round": int(ctrl.get("audit_round", info.get("audit_round", 1))) if ctrl else int(info.get("audit_round", 1)),
        "round_limit": int(ctrl.get("round_limit", cfg["max_rounds"])) if ctrl else cfg["max_rounds"],
        "human_approved": None if routing_escalated else (ctrl.get("human_approved") if ctrl else None),
    }
    save_card_control(specs_root, args.story_id, updated_ctrl)
    append_timeline_event(
        change_dir,
        {"event": "update_meta", "complexity": new_complexity, "surfaces": new_surfaces, "cos": new_cos},
    )
    print(
        f"[UPDATED] Synced metadata for {args.story_id} "
        f"(complexity={new_complexity}, surfaces={new_surfaces}, cos={new_cos}, branch={new_branch} -> {new_base})"
    )
    return 0


def cmd_propose(args: argparse.Namespace) -> int:
    specs_root = Path(args.specs_dir).resolve()
    repo_root = repo_root_for(specs_root)
    change_dir = specs_root / "changes" / args.story_id
    if getattr(args, "update_meta", False):
        return cmd_propose_update_meta(args, specs_root, repo_root, change_dir)

    if not args.capability:
        print("[ERROR] --capability is required when scaffolding a new card (or pass --update-meta to update an existing card).")
        return 2
    if change_dir.exists() and not args.force:
        print(
            f"[ERROR] Change sandbox already exists: {change_dir.as_posix()} "
            "(use --update-meta to update metadata safely, or --force to overwrite files)"
        )
        return 1

    cos = (args.cos or "standard").lower()
    prd = args.prd or "PRD-2026-001"
    if getattr(args, "create_branch", False) and not getattr(args, "no_git", False) and is_git_repo(repo_root):
        resolved_base_pre, resolved_branch_pre = resolve_story_branches(specs_root, repo_root, args.story_id, cos)
        pre_base = args.base_branch or resolved_base_pre
        pre_branch = args.branch or resolved_branch_pre
        ok, msg = ensure_story_branch(repo_root, specs_root, pre_base, pre_branch)
        if not ok:
            print(f"[BRANCH BLOCKED] {msg}")
            return 1
        print(f"[BRANCH] {msg}")

    today = dt.date.today().isoformat()
    cap = args.capability
    cap_spec_dir = change_dir / "specs" / cap
    cap_spec_dir.mkdir(parents=True, exist_ok=True)

    resolved_base, resolved_branch = resolve_story_branches(specs_root, repo_root, args.story_id, cos)
    base_branch = args.base_branch or resolved_base
    git_branch = args.branch or resolved_branch
    complexity = (getattr(args, "complexity", None) or "medium").lower()
    raw_surfaces = getattr(args, "surfaces", None) or ""
    surfaces = [s.strip().lower() for s in raw_surfaces.split(",") if s.strip()]
    est_agent = getattr(args, "est_agent_min", None)
    est_human = getattr(args, "est_human_min", None)

    tpl_vars = {
        "story_id": args.story_id,
        "title": args.title,
        "title_lower": args.title.lower(),
        "cap": cap,
        "prd": prd,
        "cos": cos,
        "complexity": complexity,
        "today": today,
    }
    templates_dir = specs_root / "templates"

    def render(name: str) -> str:
        """Use scrumban-docs/specs/templates/<name> when present (stack add-on hook), else the generic default."""
        override = templates_dir / name
        text = override.read_text(encoding="utf-8") if override.is_file() else DEFAULT_TEMPLATES[name]
        return string.Template(text).safe_substitute(tpl_vars)

    cfg, _ = load_trusted_config(specs_root, base_branch)
    # Mid-sprint proposals wait in the backlog until a human promotes them (`move <id> ready`).
    sprint_state = load_sprint_state(specs_root)
    initial_col = "backlog" if sprint_state and sprint_state.get("active", True) else "ready"
    surfaces_yaml = ", ".join(surfaces)
    est_agent_val = f"{est_agent:g}" if est_agent is not None else ""
    est_human_val = f"{est_human:g}" if est_human is not None else ""
    proposal_md = f"""---
story_id: {args.story_id}
parent_prd: {prd}
board_column: {initial_col}
class_of_service: {cos}
complexity: {complexity}
surfaces: [{surfaces_yaml}]
capabilities: [{cap}]
base_branch: {base_branch}
git_branch: {git_branch}
audit_round: 1
round_limit: {cfg['max_rounds']}
est_agent_min: {est_agent_val}
est_human_min: {est_human_val}
started_at: {today}
rework_note: ""
---

""" + render("proposal.md")
    design_md = render("design.md")
    tasks_md = render("tasks.md")
    delta_spec_md = render("spec.md")

    (change_dir / "proposal.md").write_text(proposal_md, encoding="utf-8")
    (change_dir / "design.md").write_text(design_md, encoding="utf-8")
    (change_dir / "tasks.md").write_text(tasks_md, encoding="utf-8")
    (cap_spec_dir / "spec.md").write_text(delta_spec_md, encoding="utf-8")
    (cap_spec_dir / "learn").mkdir(parents=True, exist_ok=True)
    save_card_control(
        specs_root,
        args.story_id,
        {
            "story_id": args.story_id,
            "base_branch": base_branch,
            "git_branch": git_branch,
            "class_of_service": cos,
            "complexity": complexity,
            "surfaces": sorted(surfaces),
            "in_ready": True,
            "board_column": initial_col,
            "audit_round": 1,
            "round_limit": cfg["max_rounds"],
            "human_approved": None,
        },
    )
    append_timeline_event(change_dir, {"event": "propose", "to": initial_col})
    register_project_globally(repo_root, specs_root)

    print(
        f"[PROPOSED] Scaffolded spec sandbox at {change_dir.as_posix()} "
        f"(column={initial_col}, branch={git_branch}, base={base_branch}, complexity={complexity})"
    )
    if initial_col == "backlog":
        print(
            f"  Sprint '{sprint_state.get('sprint_id')}' is active, so {args.story_id} waits in the backlog. "
            f"Promote it into this sprint (Human Gate 2) with `scrumban_spec.py move {args.story_id} ready`, "
            "or leave it for the next sprint."
        )
    return 0


def update_proposal_frontmatter(proposal_path: Path, updates: dict[str, str]) -> None:
    text = proposal_path.read_text(encoding="utf-8")
    m = FRONTMATTER_RE.match(text)
    if not m:
        lines = ["---"] + [f"{k}: {v}" for k, v in updates.items()] + ["---", ""]
        proposal_path.write_text("\n".join(lines) + text, encoding="utf-8")
        return

    fm_lines = m.group(1).splitlines()
    remaining = dict(updates)
    new_fm_lines: list[str] = []
    for raw in fm_lines:
        stripped = raw.strip()
        if stripped and not stripped.startswith("#") and ":" in stripped:
            k, _, _ = stripped.partition(":")
            key = k.strip()
            if key in remaining:
                val = remaining.pop(key)
                if key == "rework_note":
                    escaped = val.replace('"', '\\"')
                    new_fm_lines.append(f'{key}: "{escaped}"')
                else:
                    new_fm_lines.append(f"{key}: {val}")
                continue
        new_fm_lines.append(raw)

    for key, val in remaining.items():
        if key == "rework_note":
            escaped = val.replace('"', '\\"')
            new_fm_lines.append(f'{key}: "{escaped}"')
        else:
            new_fm_lines.append(f"{key}: {val}")

    new_fm = "---\n" + "\n".join(new_fm_lines) + "\n---\n"
    proposal_path.write_text(new_fm + text[m.end() :], encoding="utf-8")


def cmd_move(args: argparse.Namespace) -> int:
    specs_root = Path(args.specs_dir).resolve()
    changes_dir = specs_root / "changes"
    change_dir = changes_dir / args.story_id
    proposal_path = change_dir / "proposal.md"
    if not proposal_path.is_file():
        print(f"[ERROR] Active card proposal.md not found: {proposal_path.as_posix()}")
        return 1

    target_col = args.column.lower()
    if target_col not in VALID_COLUMNS:
        print(f"[ERROR] Invalid column '{target_col}'. Choose from: {', '.join(VALID_COLUMNS)}")
        return 1

    cards = load_effective_cards(specs_root)

    # Read the moved card raw so check_control_integrity can compare its frontmatter with the ledger.
    current_card = inspect_change_dir(change_dir)

    other_cards = [c for c in cards if c["folder"] != change_dir.name]
    dev_cols = ("dev_doing", "dev_audit", "dev_done")
    rev_cols = ("human_review", "rework")
    repo_root = repo_root_for(specs_root)
    current_card, ctrl_errors = check_control_integrity(specs_root, current_card)
    prev_col = current_card["board_column"]  # from the ledger, never from proposal.md
    card_base, base_errors = resolve_trusted_base_branch(
        specs_root, repo_root, args.story_id, current_card["class_of_service"], current_card.get("base_branch", "")
    )
    ctrl_errors.extend(base_errors)
    card_branch = current_card.get("git_branch") or resolve_story_branches(
        specs_root, repo_root, args.story_id, current_card["class_of_service"]
    )[1]
    cfg, _ = load_trusted_config(specs_root, card_base)
    wip_ready = args.wip_ready if args.wip_ready is not None else cfg["wip_caps"]["ready"]
    wip_dev = args.wip_dev if args.wip_dev is not None else cfg["wip_caps"]["dev"]
    wip_review = args.wip_review if args.wip_review is not None else cfg["wip_caps"]["review"]
    wip_qa = args.wip_qa if args.wip_qa is not None else cfg["wip_caps"]["qa"]

    cur_round = int(current_card.get("audit_round", 1))
    round_limit = int(current_card.get("round_limit", cfg["max_rounds"]))
    next_round = cur_round
    next_round_limit = round_limit

    # Enforce strict FSM transitions, control integrity, WIP caps, collisions, gate receipts, auditor verdicts & human gate
    if not args.force:
        if ctrl_errors:
            print(f"[GATE BLOCKED] Control metadata integrity check failed for {args.story_id}:")
            for ce in ctrl_errors:
                print(f"  - {ce}")
            return 1

        if not current_card.get("has_ledger") and prev_col not in ("backlog", "ready"):
            print(
                f"[CONTROL BLOCKED] {args.story_id} has no ledger entry but proposal.md says '{prev_col}'; "
                f"a human must run `scrumban_spec.py move {args.story_id} <column> --force` once to adopt this card."
            )
            return 1

        if prev_col != target_col:
            allowed_targets = VALID_TRANSITIONS.get(prev_col, set())
            if target_col not in allowed_targets:
                print(
                    f"[FSM BLOCKED] Illegal transition for {args.story_id}: '{prev_col}' -> '{target_col}'. "
                    f"Allowed next stage(s) from '{prev_col}': {', '.join(sorted(allowed_targets)) or 'none'}. "
                    "Use --force only on explicit human request."
                )
                return 1

        if target_col == "ready":
            ready_count = sum(1 for c in other_cards if c["board_column"] == "ready")
            if ready_count >= wip_ready:
                print(f"[WIP BLOCKED] 'ready' column is at WIP cap ({ready_count}/{wip_ready}).")
                return 1
        elif target_col in dev_cols:
            dev_count = sum(1 for c in other_cards if c["board_column"] in dev_cols)
            if dev_count >= wip_dev:
                print(
                    f"[WIP BLOCKED] '1. Development Loop' is at WIP cap ({dev_count}/{wip_dev}). "
                    "Stop Starting, Start Finishing!"
                )
                return 1
            for c in other_cards:
                if c["board_column"] not in ("backlog", "ready"):
                    overlap = set(current_card["mutated_requirements"]) & set(c["mutated_requirements"])
                    if overlap:
                        print(
                            f"[COLLISION BLOCKED] Cannot pull {args.story_id} into {target_col}: "
                            f"active card {c['story_id']} mutates identical requirement(s): {sorted(overlap)}"
                        )
                        return 1
        elif target_col in rev_cols:
            rev_count = sum(1 for c in other_cards if c["board_column"] in rev_cols)
            if rev_count >= wip_review:
                print(
                    f"[WIP BLOCKED] '2. Human Code Review' is at WIP cap ({rev_count}/{wip_review}). "
                    "Freeze new pulls until an open review is resolved!"
                )
                return 1
        elif target_col == "verification":
            ver_count = sum(1 for c in other_cards if c["board_column"] == "verification")
            if ver_count >= wip_qa:
                print(f"[WIP BLOCKED] '3. Verification' is at WIP cap ({ver_count}/{wip_qa}).")
                return 1

        if target_col in ("dev_audit", "dev_done", "human_review", "verification"):
            done_t, total_t = current_card["tasks_done"], current_card["tasks_total"]
            if total_t == 0 or done_t < total_t:
                print(
                    f"[GATE BLOCKED] Cannot transition {args.story_id} to '{target_col}': "
                    f"tasks.md has unchecked items ({done_t}/{total_t} completed). Use --force to override."
                )
                return 1

        # Deterministic retry cap when looping back from dev_audit -> dev_doing
        if prev_col == "dev_audit" and target_col == "dev_doing":
            next_round = cur_round + 1
            if next_round > round_limit:
                print(
                    f"[ROUND LIMIT REACHED] Card {args.story_id} exhausted {cur_round}/{round_limit} audit rounds. "
                    "STOP and escalate to the human instead of looping further (or pass --force on human approval)."
                )
                return 1

        # Fresh round budget when human sends a card into rework
        if prev_col in ("human_review", "verification") and target_col == "rework":
            next_round = cur_round + 1
            next_round_limit = next_round + cfg["max_rounds"] - 1

        # Require code-bound GATE: PASS receipt + fresh auditor verdicts before leaving dev_audit or rework
        if (
            (prev_col == "dev_audit" and target_col == "dev_done")
            or (prev_col == "dev_done" and target_col == "human_review")
            or (prev_col == "rework" and target_col == "human_review")
        ):
            shared_fp = code_fingerprint(specs_root)
            blockers = verify_gate_receipt_valid(specs_root, change_dir, cur_round, cfg, cur_fp_info=shared_fp)
            if cfg.get("require_auditor_verdicts", True):
                blockers.extend(
                    verify_auditor_verdicts_valid(
                        specs_root,
                        change_dir,
                        current_card,
                        cur_round,
                        trusted_cfg=cfg,
                        require_current_round_audit=(prev_col == "rework"),
                        cur_fp_info=shared_fp,
                    )
                )
            if blockers:
                print(f"[GATE BLOCKED] Cannot transition {args.story_id} ({prev_col} -> {target_col}):")
                for b in blockers:
                    print(f"  - {b}")
                return 1
            if cfg.get("require_auditor_verdicts", True) and cfg.get("audit_attestation") == "none":
                print("[WARN] Auditor verdicts are unattested (audit_attestation=none); note UNATTESTED AUDITS in review-brief.md.")

        # Require explicit Human Gate 3 approval before human_review -> verification
        if prev_col == "human_review" and target_col == "verification":
            approval_blockers = verify_human_approval_valid(specs_root, args.story_id, cfg)
            if approval_blockers:
                print(f"[HUMAN GATE BLOCKED] Cannot transition {args.story_id} (human_review -> verification):")
                for b in approval_blockers:
                    print(f"  - {b}")
                return 1

    # Hardened branch-per-story & protected main/dev guards (skipped outside git or with --no-git / --force)
    use_git = not getattr(args, "no_git", False) and not args.force and is_git_repo(repo_root)

    if use_git and target_col == "dev_doing":
        cur = git_current_branch(repo_root)
        prot = protected_branches(specs_root, repo_root)
        if getattr(args, "ensure_branch", False):
            ok, msg = ensure_story_branch(repo_root, specs_root, card_base, card_branch)
            if not ok:
                print(f"[BRANCH BLOCKED] {msg}")
                return 1
            print(f"[BRANCH] {msg}")
        elif cur in prot:
            print(
                f"[BRANCH BLOCKED] Refusing to start '{args.story_id}' on protected branch '{cur}'. "
                f"Never code directly on {', '.join(sorted(prot))}. "
                f"Run `scrumban_spec.py branch-start {args.story_id}` or pass `--ensure-branch`."
            )
            return 1
        elif cur != card_branch:
            print(
                f"[BRANCH BLOCKED] Currently on '{cur}', expected story branch '{card_branch}'. "
                f"Switch/create '{card_branch}' before entering dev_doing (or pass `--force`)."
            )
            return 1
    elif use_git and target_col in ("human_review", "verification"):
        cur = git_current_branch(repo_root)
        prot = protected_branches(specs_root, repo_root)
        if cur in prot:
            print(
                f"[BRANCH BLOCKED] Card '{args.story_id}' cannot advance to '{target_col}' while checked out "
                f"on protected branch '{cur}' (expected '{card_branch}')."
            )
            return 1
        if cur and cur != card_branch:
            print(
                f"[BRANCH BLOCKED] Currently on '{cur}', expected story branch '{card_branch}' for '{args.story_id}'."
            )
            return 1
        behind = git_commits_behind(repo_root, card_base)
        if behind > 0:
            print(
                f"[WARN] Branch '{card_branch}' is {behind} commit(s) behind '{card_base}'. "
                f"Sync with '{card_base}' and re-run verify-gate before merging."
            )

    updates: dict[str, str] = {"board_column": target_col}
    if next_round != cur_round:
        updates["audit_round"] = str(next_round)
    if next_round_limit != round_limit:
        updates["round_limit"] = str(next_round_limit)
    if target_col == "rework":
        updates["rework_note"] = args.rework_note or "Changes requested during Human Review / Verification"
    elif args.rework_note is not None:
        updates["rework_note"] = args.rework_note
    elif target_col in ("human_review", "verification") and prev_col == "rework":
        updates["rework_note"] = ""

    update_proposal_frontmatter(proposal_path, updates)
    # Persist updated round & clear stale human approval when moving back into rework or dev_doing
    ctrl = get_card_control(specs_root, args.story_id) or {
        "story_id": args.story_id,
        "base_branch": card_base,
        "git_branch": card_branch,
        "class_of_service": current_card["class_of_service"],
        "complexity": current_card["complexity"],
        "surfaces": sorted(current_card.get("surfaces", [])),
        "in_ready": prev_col in ("backlog", "ready") and target_col in ("backlog", "ready"),
    }
    if target_col not in ("backlog", "ready"):
        ctrl["in_ready"] = False
    ctrl["board_column"] = target_col
    ctrl["audit_round"] = next_round
    ctrl["round_limit"] = next_round_limit
    if target_col in ("dev_doing", "rework"):
        ctrl["human_approved"] = None
    save_card_control(specs_root, args.story_id, ctrl)
    append_timeline_event(change_dir, {"event": "move", "from": prev_col, "to": target_col, "round": next_round})
    register_project_globally(repo_root, specs_root)
    note_sfx = f' (rework_note="{updates.get("rework_note", "")}")' if updates.get("rework_note") else ""
    rnd_sfx = f" [round {next_round}/{next_round_limit}]" if next_round != cur_round else ""
    if prev_col == "backlog" and target_col == "ready":
        rnd_sfx += " (promoted into sprint)"
    elif target_col == "backlog":
        rnd_sfx += " (deferred to backlog)"
    print(f"[MOVED] {args.story_id}: {prev_col} -> {target_col}{rnd_sfx}{note_sfx}")
    return 0


def scaffold_leftovers(change_dir: Path) -> list[str]:
    """List card files that still contain unedited scaffold placeholders."""
    found: list[str] = []
    for f in sorted(change_dir.rglob("*.md")):
        n = f.read_text(encoding="utf-8").count(SCAFFOLD_MARKER)
        if n:
            found.append(f"{f.relative_to(change_dir).as_posix()} still has {n} '{SCAFFOLD_MARKER}' placeholder(s)")
    return found


def spec_content_errors(change_dir: Path) -> list[str]:
    errors: list[str] = []
    specs_sub = change_dir / "specs"
    spec_files = list(specs_sub.rglob("spec.md")) if specs_sub.is_dir() else []
    if not spec_files:
        errors.append("No specs/<capability>/spec.md delta file found")
    for sf in spec_files:
        text = sf.read_text(encoding="utf-8")
        if not re.search(r"\b(SHALL|MUST|SHOULD|SHALL NOT)\b", text):
            errors.append(f"{sf.name}: Missing normative requirement keywords (SHALL / MUST)")
        for q_tag in ("Q1", "Q2", "Q3", "Q4"):
            if q_tag not in text:
                errors.append(f"{sf.name}: Missing mandatory Gherkin quadrant '{q_tag}'")
    errors.extend(scaffold_leftovers(change_dir))
    return errors


def code_fingerprint(specs_root: Path) -> dict[str, str]:
    """Code fingerprint of the repo that owns `specs_root`, leaving out that specs root's card metadata."""
    return compute_code_fingerprint(repo_root_for(specs_root), specs_rel_of(specs_root))


def cmd_verify_gate_hook(specs_root: Path) -> int:
    """Claude Code Stop/SubagentStop hook mode (`verify-gate --hook`).

    Reads JSON hook event from stdin. Exits 0 silently if already nudged (`stop_hook_active`),
    if no card is actively in `dev_doing`/`rework`, or if canonical checks pass.
    Exits 2 with concise stderr feedback when canonical checks or protected_paths fail.
    """
    try:
        raw_stdin = sys.stdin.read()
        event = json.loads(raw_stdin) if raw_stdin.strip() else {}
    except ValueError:
        event = {}

    if isinstance(event, dict) and event.get("stop_hook_active"):
        return 0  # At most one automatic nudge per stop; explicit dev_audit gate decides.

    changes_dir = specs_root / "changes"
    if not changes_dir.is_dir():
        return 0

    active_cards = load_effective_cards(specs_root)
    coding_cards = [c for c in active_cards if c["board_column"] in ("dev_doing", "rework")]
    if not coding_cards:
        return 0

    repo_root = repo_root_for(specs_root)
    cur_branch = git_current_branch(repo_root) if is_git_repo(repo_root) else ""
    matched = [c for c in coding_cards if cur_branch and c.get("git_branch") == cur_branch]
    card = matched[0] if matched else coding_cards[0]
    card, _ = check_control_integrity(specs_root, card)
    card_base, _ = resolve_trusted_base_branch(
        specs_root, repo_root, card["story_id"], card["class_of_service"], card.get("base_branch", "")
    )
    cfg, cfg_source = load_trusted_config(specs_root, card_base)
    checks_cmd = cfg.get("hook_checks_cmd") or cfg.get("checks_cmd", "")
    hook_timeout = cfg.get("hook_timeout_sec", DEFAULT_HOOK_TIMEOUT_SEC)
    protected_hits = find_protected_violations(repo_root, card_base, cfg.get("protected_paths", []))

    issues: list[str] = []
    if protected_hits:
        issues.append(f"Protected path(s) added/modified/deleted: {', '.join(protected_hits)}")

    if checks_cmd:
        try:
            proc = subprocess.run(
                checks_cmd,
                shell=True,
                cwd=repo_root,
                capture_output=True,
                text=True,
                timeout=hook_timeout,
            )
            if proc.returncode != 0:
                tail = "\n".join((proc.stdout + proc.stderr).strip().splitlines()[-40:])
                issues.append(f"Hook checks ({cfg_source}) failed (exit {proc.returncode}):\n{tail}")
        except subprocess.TimeoutExpired:
            issues.append(f"Hook checks timed out after {hook_timeout}s.")

    if issues:
        print(
            f"[SCRUMBAN STOP HOOK] Active card {card['story_id']} ({card['board_column']}) fails verification.\n"
            "Fix these before stopping (the dev_audit gate will reject this build):\n\n"
            + "\n\n".join(issues),
            file=sys.stderr,
        )
        return 2
    return 0


def cmd_verify_gate(args: argparse.Namespace) -> int:
    specs_root = Path(args.specs_dir).resolve()
    if getattr(args, "hook", False):
        return cmd_verify_gate_hook(specs_root)

    if not args.story_id:
        print("[ERROR] Provide a story_id (or pass --hook for Stop hook mode).")
        return 1

    change_dir = specs_root / "changes" / args.story_id
    if not change_dir.is_dir():
        print(f"[ERROR] Change folder not found: {change_dir.as_posix()}")
        return 1

    repo_root = repo_root_for(specs_root)
    info = inspect_change_dir(change_dir)
    info, ctrl_errors = check_control_integrity(specs_root, info)
    round_num = int(info.get("audit_round", 1))
    card_base, base_errors = resolve_trusted_base_branch(
        specs_root, repo_root, args.story_id, info["class_of_service"], info.get("base_branch", "")
    )
    cfg, cfg_source = load_trusted_config(specs_root, card_base)

    errors: list[str] = []
    warnings: list[str] = []
    if not getattr(args, "force", False):
        errors.extend(ctrl_errors)
        errors.extend(base_errors)

    done_tasks, total_tasks = parse_task_counts(change_dir / "tasks.md")
    if total_tasks == 0:
        errors.append("tasks.md contains 0 task checkboxes")
    elif not args.allow_incomplete_tasks and done_tasks < total_tasks:
        errors.append(f"tasks.md has {total_tasks - done_tasks} unchecked item(s) ({done_tasks}/{total_tasks} done)")

    errors.extend(spec_content_errors(change_dir))

    specs_sub = change_dir / "specs"
    for sf in (specs_sub.rglob("spec.md") if specs_sub.is_dir() else []):
        cap_name = sf.parent.name
        target_cap_spec = specs_root / "capabilities" / cap_name / "spec.md"
        if target_cap_spec.is_file():
            cap_lines = len(target_cap_spec.read_text(encoding="utf-8").splitlines())
            if cap_lines > 400:
                warnings.append(
                    f"capabilities/{cap_name}/spec.md is {cap_lines} lines (>400 line threshold); "
                    "consider sharding into sub-capabilities."
                )

    protected_hits: list[str] = []
    checks_cmd = ""
    checks_source = cfg_source
    cmd_exit_code = 0
    elapsed_sec = 0
    output_tail = ""

    if not args.allow_incomplete_tasks:
        # 1. Tamper-proof protected_paths audit
        if not getattr(args, "no_git", False):
            protected_hits = find_protected_violations(repo_root, card_base, cfg.get("protected_paths", []))
            if protected_hits:
                errors.append(
                    f"[PROTECTED PATH VIOLATION] Modified or deleted protected file(s): {', '.join(protected_hits)}"
                )

        # 2. Canonical checks_cmd resolution (base_branch scrumban.json takes precedence over CLI --test-cmd)
        configured_cmd = cfg.get("checks_cmd", "")
        cli_cmd = (args.test_cmd or "").strip()
        if configured_cmd:
            if cli_cmd and cli_cmd != configured_cmd:
                if getattr(args, "force", False):
                    checks_cmd = cli_cmd
                    checks_source = "cli_override(--force)"
                    warnings.append("Overriding canonical checks_cmd with --test-cmd due to --force.")
                else:
                    warnings.append(
                        f"Ignoring CLI --test-cmd; running canonical checks_cmd from {cfg_source} "
                        "(pass --force only on explicit human request)."
                    )
                    checks_cmd = configured_cmd
            else:
                checks_cmd = configured_cmd
        elif cli_cmd:
            checks_cmd = cli_cmd
            checks_source = "cli"
        elif cfg.get("require_checks_cmd", True):
            errors.append(
                "No canonical `checks_cmd` configured in scrumban-docs/specs/scrumban.json and no `--test-cmd` provided. "
                "Configure `checks_cmd` in scrumban-docs/specs/scrumban.json (or pass `--test-cmd`)."
            )
        else:
            warnings.append("No checks_cmd or --test-cmd given (require_checks_cmd=false).")

        # 3. Execute verification command
        if checks_cmd:
            print(f"[RUN ({checks_source})] {checks_cmd}")
            t0 = time.monotonic()
            try:
                proc = subprocess.run(
                    checks_cmd,
                    shell=True,
                    cwd=repo_root,
                    capture_output=True,
                    text=True,
                    timeout=cfg.get("checks_timeout_sec", DEFAULT_CHECKS_TIMEOUT_SEC),
                )
                elapsed_sec = int(time.monotonic() - t0)
                cmd_exit_code = proc.returncode
                combined = (proc.stdout + proc.stderr).strip()
                output_tail = "\n".join(combined.splitlines()[-60:]) if combined else ""
                if proc.returncode != 0:
                    err_tail = "\n".join(combined.splitlines()[-20:])
                    errors.append(f"checks_cmd exited with code {proc.returncode}:\n{err_tail}")
            except subprocess.TimeoutExpired:
                elapsed_sec = int(time.monotonic() - t0)
                cmd_exit_code = 124
                errors.append(f"checks_cmd timed out after {cfg.get('checks_timeout_sec')}s.")

    status = "PASS" if not errors else "FAIL"
    receipt_path: Path | None = None
    fp_str = ""
    if not args.allow_incomplete_tasks:
        fp = code_fingerprint(specs_root)
        fp_str = fp["fingerprint"]
        receipt_name = "gate-verification.md" if info["board_column"] == "verification" else "gate.md"
        receipt_path = write_gate_receipt(
            change_dir,
            round_num,
            verdict=status,
            fp=fp,
            checks_source=checks_source,
            checks_cmd=checks_cmd,
            exit_code=cmd_exit_code,
            elapsed_sec=elapsed_sec,
            protected_hits=protected_hits,
            errors=errors,
            output_tail=output_tail,
            tasks_done=done_tasks,
            tasks_total=total_tasks,
            filename=receipt_name,
        )
        gate_key = f"{round_num}:{'verification' if receipt_name == 'gate-verification.md' else 'gate'}"
        gate_rec = {
            "verdict": status,
            "fingerprint": fp["fingerprint"],
            "tree_clean": fp["tree_clean"],
            "checks_source": checks_source,
            "exit_code": cmd_exit_code,
            "at": utc_now_iso(),
        }
        if not update_card_control(
            specs_root, args.story_id, lambda entry: entry.setdefault("gates", {}).__setitem__(gate_key, gate_rec)
        ):
            warnings.append("Card has no ledger entry, so this receipt cannot unlock transitions (adopt it with `move --force`).")

    receipt_sfx = f" | receipt={receipt_path.relative_to(change_dir).as_posix()} | fp={fp_str}" if receipt_path else ""
    print(f"[{status}] Gate verification for {args.story_id} (round {round_num}, tasks: {done_tasks}/{total_tasks}{receipt_sfx})")
    for w in warnings:
        print(f"  [WARN] {w}")
    for e in errors:
        print(f"  [ERR]  {e}")
    return 0 if not errors else 1


def check_agent_approval_eligibility(info: dict[str, Any], cfg: dict[str, Any]) -> list[str]:
    """Return reasons why `--via-agent` (agent-run approval after explicit user chat consent) is disallowed."""
    blockers: list[str] = []
    if not cfg.get("allow_agent_approval", True):
        blockers.append("allow_agent_approval=false in scrumban-docs/specs/scrumban.json (human must run `approve-review` directly).")

    max_tier = str(cfg.get("agent_approval_max_complexity", "medium")).lower()
    if max_tier not in COMPLEXITY_RANK:
        max_tier = "medium"
    card_tier = str(info.get("complexity", "medium")).lower()
    if COMPLEXITY_RANK.get(card_tier, 1) > COMPLEXITY_RANK[max_tier]:
        blockers.append(
            f"card complexity is '{card_tier}' (agent-run approval with user consent is limited to <= '{max_tier}')."
        )

    restricted = {
        str(s).strip().lower()
        for s in (cfg.get("human_only_surfaces") or DEFAULT_HUMAN_ONLY_SURFACES)
        if str(s).strip()
    }
    hit_surfaces = sorted({str(s).strip().lower() for s in (info.get("surfaces") or []) if str(s).strip().lower() in restricted})
    if hit_surfaces:
        blockers.append(
            f"card touches restricted high-stakes surface(s) {hit_surfaces} (requires direct human `approve-review`)."
        )

    hit_caps: list[str] = []
    for cap in info.get("capabilities") or []:
        raw_cap = str(cap).strip().lower()
        norm_cap = raw_cap.replace("-", "_")
        tokens = {t for t in re.split(r"[-_./\s]+", raw_cap) if t}
        compound_hit = any(r in norm_cap for r in restricted if "_" in r)
        if norm_cap in restricted or bool(tokens & restricted) or compound_hit:
            hit_caps.append(str(cap))
    if hit_caps:
        blockers.append(
            f"card targets restricted domain capability {sorted(hit_caps)} (requires direct human `approve-review`)."
        )
    return blockers


def confirm_on_terminal(story_id: str, summary_lines: list[str]) -> str | None:
    """Ask the human at the controlling terminal to type the story id. Return an error message, or None.

    Reads /dev/tty (like sudo/ssh), so the answer cannot be piped in; agent shells have no terminal.
    Threat model: agent drift and shortcutting. A deliberate pty wrapper (e.g. `script -c`) can still
    supply a terminal; that is outside what this gate defends against.
    """
    try:
        tty_in = open("/dev/tty", encoding="utf-8")  # noqa: SIM115 - closed below
    except OSError:
        return (
            "[HUMAN-ONLY GATE] Direct approval needs an interactive terminal. Run this command yourself in a "
            "terminal (not from the agent, and not via Claude Code's \"!\" prefix). An agent may only record a "
            "chat approval with --via-agent, for low/medium cards without sensitive surfaces."
        )
    with tty_in, open("/dev/tty", "w", encoding="utf-8") as tty_out:
        tty_out.write("\n".join(summary_lines) + f"\nType {story_id} to approve: ")
        tty_out.flush()
        answer = tty_in.readline().strip()
    if answer != story_id:
        return f"[APPROVE ABORTED] Typed '{answer}', expected '{story_id}'. Nothing was recorded."
    return None


def approval_summary(
    specs_root: Path, change_dir: Path, info: dict[str, Any], cfg: dict[str, Any], round_num: int, fp: str
) -> list[str]:
    """Short card summary shown on the terminal before a direct Human Gate 3 approval."""
    gate = ((get_card_control(specs_root, change_dir.name) or {}).get("gates") or {}).get(f"{round_num}:gate") or {}
    lines = [
        f"=== Human Gate 3: {info['story_id']} ===",
        f"complexity={info.get('complexity')} | surfaces={', '.join(info.get('surfaces') or []) or 'none'} | "
        f"round={round_num} | fingerprint={fp}",
        f"gate (verify-gate, round {round_num}): {gate.get('verdict', 'MISSING')} (fp {gate.get('fingerprint', '-')})",
    ]
    plan = resolve_auditor_route(specs_root, info["complexity"], info.get("surfaces") or [], trusted_cfg=cfg)
    latest, _ = latest_audit_verdicts(specs_root, change_dir, round_num, cfg.get("audit_attestation", "hook"), fp)
    for aud in plan["auditors"]:
        verdict, fp_hdr, r_idx = latest.get(aud["lens"], ("MISSING", "-", round_num))
        lines.append(f"auditor-{aud['lens']}: {verdict} (round {r_idx}, fp {fp_hdr or '-'})")
    return lines


def cmd_approve_review(args: argparse.Namespace) -> int:
    """Record explicit Human Gate 3 approval tied to the current CODE_FINGERPRINT."""
    specs_root = Path(args.specs_dir).resolve()
    repo_root = repo_root_for(specs_root)
    change_dir = specs_root / "changes" / args.story_id
    if not (change_dir / "proposal.md").is_file():
        print(f"[ERROR] Active card proposal.md not found: {(change_dir / 'proposal.md').as_posix()}")
        return 1

    info = inspect_change_dir(change_dir)
    info, ctrl_errors = check_control_integrity(specs_root, info)
    card_base, base_errors = resolve_trusted_base_branch(
        specs_root, repo_root, args.story_id, info["class_of_service"], info.get("base_branch", "")
    )
    cfg, _ = load_trusted_config(specs_root, card_base)
    round_num = int(info.get("audit_round", 1))
    via_agent = bool(getattr(args, "via_agent", False))

    # --force never skips the risk filter: it only overrides the column and gate-receipt blockers below.
    if via_agent:
        agent_blockers = check_agent_approval_eligibility(info, cfg)
        if agent_blockers:
            print(
                f"[HUMAN-ONLY GATE BLOCKED] Agent-delegated approval (--via-agent) is not permitted for {args.story_id}:"
            )
            for b in agent_blockers:
                print(f"  - {b}")
            print(
                f"  Ask the human to run `python .claude/skills/kanban-and-scrumban-flow/scripts/scrumban_spec.py approve-review {args.story_id}` "
                "directly in their terminal after reviewing."
            )
            return 1

    fp = code_fingerprint(specs_root)
    if not args.force:
        blockers: list[str] = list(ctrl_errors) + list(base_errors)
        if info["board_column"] != "human_review":
            blockers.append(f"card is in '{info['board_column']}', not 'human_review'")
        blockers.extend(verify_gate_receipt_valid(specs_root, change_dir, round_num, cfg, cur_fp_info=fp))
        if blockers:
            print(f"[APPROVE BLOCKED] Cannot approve {args.story_id}:")
            for b in blockers:
                print(f"  - {b}")
            return 1

    if not via_agent:
        tty_error = confirm_on_terminal(
            args.story_id, approval_summary(specs_root, change_dir, info, cfg, round_num, fp["fingerprint"])
        )
        if tty_error:
            print(tty_error)
            return 1
    mode = "via-agent" if via_agent else "terminal"

    approver = (args.approver or "").strip()
    if not approver and is_git_repo(repo_root):
        res = run_git(repo_root, "config", "user.name", timeout=5)
        approver = res.stdout.strip() if res.returncode == 0 else ""
    approver = approver or "human"

    ctrl = get_card_control(specs_root, args.story_id) or {
        "story_id": args.story_id,
        "base_branch": card_base,
        "git_branch": info.get("git_branch", ""),
        "class_of_service": info["class_of_service"],
        "complexity": info["complexity"],
        "surfaces": sorted(info.get("surfaces", [])),
        "audit_round": round_num,
        "round_limit": int(info.get("round_limit", cfg["max_rounds"])),
        "board_column": info["board_column"],
    }
    ctrl["in_ready"] = False
    ctrl["human_approved"] = {
        "approver": approver,
        "approved_at": utc_now_iso(),
        "code_fingerprint": fp["fingerprint"],
        "round": round_num,
        "mode": mode,
        "via_agent": via_agent,
    }
    save_card_control(specs_root, args.story_id, ctrl)
    append_timeline_event(
        change_dir,
        {
            "event": "approve_review",
            "approver": approver,
            "fingerprint": fp["fingerprint"],
            "round": round_num,
            "mode": mode,
            "via_agent": via_agent,
        },
    )
    mode_lbl = "via-agent (user-confirmed in chat)" if via_agent else "terminal (human-typed)"
    print(
        f"[APPROVED] Human Gate 3 recorded for {args.story_id} by {approver} "
        f"(mode={mode_lbl}, fp={fp['fingerprint']}, round={round_num})"
    )
    return 0


def merge_delta_into_capability(delta_spec_path: Path, cap_spec_path: Path) -> dict[str, int]:
    delta_text = delta_spec_path.read_text(encoding="utf-8")
    cap_name = cap_spec_path.parent.name
    if cap_spec_path.is_file():
        cap_text = cap_spec_path.read_text(encoding="utf-8")
    else:
        cap_spec_path.parent.mkdir(parents=True, exist_ok=True)
        cap_text = (
            f"# Capability Specification: {cap_name}\n\n"
            "## Active Requirements\n\n"
            "## Technical Guardrails & Lessons Learned (Progressive Disclosure)\n\n"
            "| Guardrail Rule (1-Line Summary) | Read Detailed `learn/` File When... | Reference File |\n"
            "| :--- | :--- | :--- |\n"
        )

    counts = {"added": 0, "modified": 0, "removed": 0}
    guardrail_split = "## Technical Guardrails & Lessons Learned"

    for sec_match in SECTION_RE.finditer(delta_text):
        mode = sec_match.group(1)
        sec_body = sec_match.group(2)
        for req_m in REQ_BLOCK_RE.finditer(sec_body):
            full_block = req_m.group(1).strip() + "\n\n"
            new_block = full_block.strip()  # inserted literally via a callable, never parsed as a re template
            req_title = req_m.group(2).strip()
            pattern = re.compile(
                rf"###\s+Requirement:\s*{re.escape(req_title)}\r?\n.*?(?=\r?\n###\s+Requirement:|\r?\n##\s+|\Z)",
                re.DOTALL,
            )
            if mode == "ADDED":
                if pattern.search(cap_text):
                    cap_text = pattern.sub(lambda _m, block=new_block: block, cap_text, count=1)
                elif guardrail_split in cap_text:
                    idx = cap_text.index(guardrail_split)
                    cap_text = cap_text[:idx].rstrip() + "\n\n" + full_block + cap_text[idx:]
                else:
                    cap_text = cap_text.rstrip() + "\n\n" + full_block
                counts["added"] += 1
            elif mode == "MODIFIED":
                if pattern.search(cap_text):
                    cap_text = pattern.sub(lambda _m, block=new_block: block, cap_text, count=1)
                else:
                    cap_text = cap_text.rstrip() + "\n\n" + full_block
                counts["modified"] += 1
            elif mode == "REMOVED":
                cap_text = pattern.sub("", cap_text)
                counts["removed"] += 1

    cap_spec_path.write_text(cap_text.strip() + "\n", encoding="utf-8")
    return counts


def collect_delta_changes(change_dir: Path) -> dict[str, dict[str, list[str]]]:
    """Requirement titles per capability and ADDED/MODIFIED/REMOVED mode, read from a card's delta specs."""
    out: dict[str, dict[str, list[str]]] = {}
    specs_sub = change_dir / "specs"
    if not specs_sub.is_dir():
        return out
    for cap_dir in sorted(p for p in specs_sub.iterdir() if p.is_dir()):
        delta = cap_dir / "spec.md"
        if not delta.is_file():
            continue
        text = delta.read_text(encoding="utf-8", errors="ignore")
        modes: dict[str, list[str]] = {}
        for sec in SECTION_RE.finditer(text):
            titles = [m.group(2).strip() for m in REQ_BLOCK_RE.finditer(sec.group(2))]
            if titles:
                modes[sec.group(1).lower()] = titles
        if modes:
            out[cap_dir.name] = modes
    return out


def proposal_why_and_changes(change_dir: Path) -> tuple[str, list[str]]:
    """First paragraph of `## Why` and the bullets of `## What Changes` from proposal.md (best effort)."""
    prop = change_dir / "proposal.md"
    if not prop.is_file():
        return "", []
    text = prop.read_text(encoding="utf-8", errors="ignore")

    def section(name: str) -> str:
        m = re.search(rf"^##\s+{name}\s*\r?\n(.*?)(?=^##\s|\Z)", text, flags=re.DOTALL | re.MULTILINE)
        return m.group(1).strip() if m else ""

    why = section("Why")
    why = re.split(r"\r?\n\s*\r?\n", why)[0].strip() if why else ""
    bullets = [b.strip() for b in re.findall(r"^\s*[-*]\s+(.+)$", section("What Changes"), flags=re.MULTILINE)]
    return why, [b for b in bullets if "TODO(scaffold)" not in b]


def append_interim_changelog(
    specs_root: Path,
    change_dir: Path,
    info: dict[str, Any],
    archive_name: str,
    copied_lessons: list[str],
    delta_changes: dict[str, dict[str, list[str]]],
) -> bool:
    """Write the interim changelog record for an archived card. Returns False if it already exists."""
    path = specs_root / INTERIM_CHANGELOG_DIR_REL / f"{info['story_id']}.json"
    if path.exists():
        return False
    sprint = load_sprint_state(specs_root) or {}
    why, what_changes = proposal_why_and_changes(change_dir)
    record = {
        "story_id": info["story_id"],
        "title": info.get("title", info["story_id"]),
        "sprint_id": sprint.get("sprint_id"),
        "parent_prd": info.get("parent_prd"),
        "class_of_service": info["class_of_service"],
        "complexity": info.get("complexity", "medium"),
        "surfaces": info.get("surfaces", []),
        "capabilities": info["capabilities"],
        "why": why,
        "what_changes": what_changes,
        "requirements": delta_changes,
        "lessons": copied_lessons,
        "git_branch": info.get("git_branch", ""),
        "archive_folder": archive_name,
        "archived_at": utc_now_iso(),
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(record, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return True


def cmd_archive(args: argparse.Namespace) -> int:
    specs_root = Path(args.specs_dir).resolve()
    change_dir = specs_root / "changes" / args.story_id
    if not change_dir.is_dir():
        print(f"[ERROR] Active change folder not found: {change_dir.as_posix()}")
        return 1

    info = inspect_change_dir(change_dir)
    info, ctrl_errors = check_control_integrity(specs_root, info)
    today = dt.date.today().isoformat()
    archive_dir = specs_root / "archive" / f"{today}-{args.story_id}"

    # All preconditions run before anything in capabilities/ is touched.
    if archive_dir.exists():
        print(f"[ERROR] Archive folder already exists: {archive_dir.as_posix()}. Refusing to overwrite it.")
        return 1
    blockers: list[str] = []
    if info["board_column"] != "verification":
        blockers.append(f"card is in '{info['board_column']}', not 'verification'")
    if info["tasks_total"] == 0 or info["tasks_done"] < info["tasks_total"]:
        blockers.append(f"tasks.md is incomplete ({info['tasks_done']}/{info['tasks_total']} done)")
    blockers.extend(spec_content_errors(change_dir))
    repo_root_check = repo_root_for(specs_root)
    card_base_check, base_errors = resolve_trusted_base_branch(
        specs_root, repo_root_check, args.story_id, info["class_of_service"], info.get("base_branch", "")
    )
    cfg_check, _ = load_trusted_config(specs_root, card_base_check)
    shared_fp_arc = code_fingerprint(specs_root)
    blockers.extend(ctrl_errors)
    blockers.extend(base_errors)
    blockers.extend(
        verify_gate_receipt_valid(
            specs_root,
            change_dir,
            int(info.get("audit_round", 1)),
            cfg_check,
            prefer_verification_receipt=True,
            cur_fp_info=shared_fp_arc,
        )
    )
    blockers.extend(verify_human_approval_valid(specs_root, args.story_id, cfg_check, cur_fp_info=shared_fp_arc))
    if blockers and not args.force:
        print(f"[GATE BLOCKED] Cannot archive {args.story_id}:")
        for b in blockers:
            print(f"  - {b}")
        print("  Fix these (or pass --force to archive anyway).")
        return 1

    specs_sub = change_dir / "specs"
    merged_summary: dict[str, dict[str, int]] = {}
    copied_lessons: list[str] = []

    if specs_sub.is_dir():
        for cap_dir in sorted(p for p in specs_sub.iterdir() if p.is_dir()):
            cap_name = cap_dir.name
            delta_spec = cap_dir / "spec.md"
            target_cap_dir = specs_root / "capabilities" / cap_name
            if delta_spec.is_file():
                merged_summary[cap_name] = merge_delta_into_capability(delta_spec, target_cap_dir / "spec.md")

            learn_src = cap_dir / "learn"
            if learn_src.is_dir():
                learn_dst = target_cap_dir / "learn"
                learn_dst.mkdir(parents=True, exist_ok=True)
                target_spec_md = target_cap_dir / "spec.md"
                cap_spec_txt = target_spec_md.read_text(encoding="utf-8") if target_spec_md.is_file() else ""
                for lf in sorted(learn_src.glob("*.md")):
                    shutil.copy2(lf, learn_dst / lf.name)
                    copied_lessons.append(f"{cap_name}/learn/{lf.name}")
                    rel_learn_link = f"learn/{lf.name}"
                    if target_spec_md.is_file() and rel_learn_link not in cap_spec_txt:
                        lf_text = lf.read_text(encoding="utf-8", errors="ignore")
                        title_m = re.search(r"^#\s+(?:Lesson Learned:\s*)?(.+)$", lf_text, flags=re.MULTILINE)
                        rule_title = title_m.group(1).strip() if title_m else lf.stem.replace("-", " ").title()
                        row = f"| **{rule_title}** | Touching `{cap_name}` paths related to `{lf.stem}`. | [`{rel_learn_link}`]({rel_learn_link}) |\n"
                        cap_spec_txt = cap_spec_txt.rstrip() + "\n" + row
                        target_spec_md.write_text(cap_spec_txt, encoding="utf-8")

    delta_changes = collect_delta_changes(change_dir)
    interim_added = append_interim_changelog(
        specs_root, change_dir, info, archive_dir.name, copied_lessons, delta_changes
    )

    append_timeline_event(change_dir, {"event": "archive", "from": info["board_column"], "to": "done"})
    final_timing = compute_timeline_metrics(change_dir)

    archive_dir.parent.mkdir(parents=True, exist_ok=True)
    shutil.move(str(change_dir), str(archive_dir))

    # Record calibration & flow metrics locally and in global MemSearch ledger
    repo_root = repo_root_for(specs_root)
    est_a = info.get("est_agent_min")
    est_h = info.get("est_human_min")
    act_a = final_timing["agent_active_min"]
    act_h = final_timing["human_wait_min"]
    cal_record = {
        "project": repo_root.name,
        "repo_root": repo_root.as_posix(),
        "story_id": info["story_id"],
        "title": info.get("title", info["story_id"]),
        "capabilities": info["capabilities"],
        "class_of_service": info["class_of_service"],
        "complexity": info.get("complexity", "medium"),
        "surfaces": info.get("surfaces", []),
        "est_agent_min": est_a,
        "actual_agent_min": act_a,
        "agent_ratio": round(act_a / est_a, 2) if (est_a and est_a > 0) else None,
        "est_human_min": est_h,
        "actual_human_min": act_h,
        "human_ratio": round(act_h / est_h, 2) if (est_h and est_h > 0) else None,
        "cycle_time_min": final_timing["cycle_time_min"],
        "flow_efficiency_pct": final_timing["flow_efficiency_pct"],
        "audit_rounds": len(info.get("audit_rounds", [])),
        "rework_count": final_timing["rework_count"],
        "archived_at": utc_now_iso(),
    }
    append_jsonl(specs_root / DELIVERY_LOG_REL, cal_record)
    try:
        if os.environ.get("SCRUMBAN_NO_GLOBAL_REGISTER", "").strip() not in {"1", "true", "yes"}:
            append_jsonl(global_memsearch_dir() / GLOBAL_METRICS_FILE, cal_record)
    except OSError:
        pass
    register_project_globally(repo_root, specs_root)

    # Append out-of-band sync marker for Honcho hooks/cron without coupling to network
    outbox_path = repo_root / ".memsearch" / ".honcho-sync-state.json"
    outbox_data: dict[str, Any] = {"pending_archives": [], "last_synced_at": None}
    if outbox_path.is_file():
        try:
            outbox_data = json.loads(outbox_path.read_text(encoding="utf-8"))
        except ValueError:
            pass
    pending = outbox_data.get("pending_archives", [])
    pending.append(
        {
            "archive_folder": archive_dir.name,
            "story_id": info["story_id"],
            "archived_at": today,
            "cycle_time_days": info["age_days"],
            "capabilities": info["capabilities"],
            "lessons_copied": copied_lessons,
        }
    )
    outbox_data["pending_archives"] = pending
    outbox_path.parent.mkdir(parents=True, exist_ok=True)
    outbox_path.write_text(json.dumps(outbox_data, indent=2) + "\n", encoding="utf-8")

    print(f"[ARCHIVED] Moved {args.story_id} -> {archive_dir.as_posix()}")
    print(f"  Merged capability deltas : {json.dumps(merged_summary)}")
    if copied_lessons:
        print(f"  Promoted learn/ files    : {', '.join(copied_lessons)}")
    if interim_added:
        print(f"  Interim changelog        : wrote {(specs_root / INTERIM_CHANGELOG_DIR_REL / (info['story_id'] + '.json')).as_posix()}")
    print("  Local MemSearch truth updated in scrumban-docs/specs/capabilities/; Honcho outbox queued.")
    return 0


def cmd_sprint_start(args: argparse.Namespace) -> int:
    specs_root = Path(args.specs_dir).resolve()
    repo_root = repo_root_for(specs_root)
    existing = load_sprint_state(specs_root)
    if existing and not args.force:
        print(
            f"[ERROR] Active sprint '{existing.get('sprint_id')}' already uses integration branch "
            f"'{existing.get('integration_branch')}'. Close it with `sprint-close` first (or pass --force)."
        )
        return 1

    prod_branch = args.production_branch or git_detect_production_branch(repo_root)
    integ_branch = args.branch
    if integ_branch == prod_branch:
        print(f"[ERROR] Integration branch '{integ_branch}' must differ from production branch '{prod_branch}'.")
        return 1

    if not args.no_git and is_git_repo(repo_root):
        if git_is_dirty(repo_root):
            print("[BRANCH BLOCKED] Working tree has uncommitted changes. Commit or stash before `sprint-start`.")
            return 1
        if not git_branch_exists(repo_root, prod_branch):
            print(f"[ERROR] Production branch '{prod_branch}' does not exist locally.")
            return 1
        if git_branch_exists(repo_root, integ_branch):
            res = run_git(repo_root, "checkout", integ_branch)
            if res.returncode != 0:
                print(f"[ERROR] Failed to checkout '{integ_branch}': {(res.stderr or res.stdout).strip()}")
                return 1
            print(f"[BRANCH] Checked out existing sprint integration branch '{integ_branch}'.")
        else:
            res = run_git(repo_root, "checkout", "-b", integ_branch, prod_branch)
            if res.returncode != 0:
                print(f"[ERROR] Failed to create '{integ_branch}' from '{prod_branch}': {(res.stderr or res.stdout).strip()}")
                return 1
            print(f"[BRANCH] Created ephemeral sprint integration branch '{integ_branch}' from '{prod_branch}'.")

    state = {
        "active": True,
        "sprint_id": args.sprint_id,
        "production_branch": prod_branch,
        "integration_branch": integ_branch,
        "merge_mode": args.merge_mode,
        "started_at": dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
    }
    save_sprint_state(specs_root, state)
    print(
        f"[SPRINT STARTED] {args.sprint_id}: {prod_branch} -> {integ_branch} "
        f"(protected from direct coding; stories branch from '{integ_branch}')"
    )
    return 0


def load_interim_changelog(specs_root: Path, sprint_id: str) -> list[dict[str, Any]]:
    """Interim records for this sprint, plus any archived outside a sprint (sprint_id null). Oldest first."""
    folder = specs_root / INTERIM_CHANGELOG_DIR_REL
    records: list[dict[str, Any]] = []
    if not folder.is_dir():
        return records
    for f in sorted(folder.glob("*.json")):
        try:
            rec = json.loads(f.read_text(encoding="utf-8"))
        except ValueError:
            print(f"[WARN] Skipping unreadable interim changelog record {f.name}")
            continue
        if rec.get("sprint_id") in (None, "", sprint_id):
            rec["_file"] = f.name
            records.append(rec)
    records.sort(key=lambda r: (r.get("archived_at") or "", r.get("story_id") or ""))
    return records


def render_changelog_section(records: list[dict[str, Any]], version: str, date: str) -> str:
    """Keep a Changelog section: ADDED->Added, MODIFIED->Changed, REMOVED->Removed, expedite cards->Fixed."""
    groups: dict[str, list[str]] = {"Added": [], "Changed": [], "Fixed": [], "Removed": []}
    for r in records:
        sid, title = r.get("story_id", "?"), r.get("title") or r.get("story_id", "?")
        caps = ", ".join(r.get("capabilities") or [])
        line = f"- {title} (`{sid}`" + (f"; {caps}" if caps else "") + ")"
        reqs = r.get("requirements") or {}
        modes = {m for cap in reqs.values() for m in cap}
        if r.get("class_of_service") == "expedite":
            groups["Fixed"].append(line)
            continue
        placed = False
        for mode, heading in (("added", "Added"), ("modified", "Changed"), ("removed", "Removed")):
            if mode in modes:
                groups[heading].append(line)
                placed = True
        if not placed:
            groups["Changed"].append(line)
    out = [f"## [{version}] - {date}", ""]
    for heading, lines in groups.items():
        if lines:
            out += [f"### {heading}", "", *lines, ""]
    return "\n".join(out).rstrip() + "\n"


def render_release_notes(records: list[dict[str, Any]], version: str, date: str, sprint_id: str) -> str:
    out = [f"# Release notes: {version}", "", f"Sprint `{sprint_id}` closed {date}. {len(records)} card(s) shipped.", ""]
    for r in records:
        out += [f"## {r.get('title') or r.get('story_id')} (`{r.get('story_id')}`)", ""]
        if r.get("why"):
            out += [r["why"], ""]
        if r.get("what_changes"):
            out += ["**What changed**", "", *[f"- {b}" for b in r["what_changes"]], ""]
        for cap, modes in sorted((r.get("requirements") or {}).items()):
            for mode, titles in modes.items():
                out += [f"- {mode.capitalize()} in `{cap}`: " + "; ".join(titles)]
        if r.get("requirements"):
            out.append("")
        if r.get("lessons"):
            out += ["**Lessons promoted**: " + ", ".join(f"`{x}`" for x in r["lessons"]), ""]
    return "\n".join(out).rstrip() + "\n"


def generate_sprint_changelog(
    specs_root: Path, repo_root: Path, sprint_id: str, version: str, force: bool
) -> tuple[int, list[Path]]:
    """Write CHANGELOG.md + release notes from interim records and move the records to released/<version>/.

    Returns (exit_code, touched_paths). exit_code 0 with no paths means nothing to do.
    """
    records = load_interim_changelog(specs_root, sprint_id)
    if not records:
        print("[CHANGELOG] No interim changelog records for this sprint; nothing to generate.")
        return 0, []
    safe_version = re.sub(r"[^A-Za-z0-9._-]", "-", version)
    changelog = repo_root / "CHANGELOG.md"
    existing = changelog.read_text(encoding="utf-8") if changelog.is_file() else ""
    if re.search(rf"^##\s+\[{re.escape(version)}\]", existing, flags=re.MULTILINE) and not force:
        print(f"[GATE BLOCKED] CHANGELOG.md already has a '## [{version}]' section. Pass a new --release-version (or --force).")
        return 1, []
    date = dt.date.today().isoformat()
    section = render_changelog_section(records, version, date)
    if existing:
        m = re.search(r"^##\s", existing, flags=re.MULTILINE)
        new_text = existing[: m.start()] + section + "\n" + existing[m.start():] if m else existing.rstrip() + "\n\n" + section
    else:
        new_text = "# Changelog\n\nAll notable changes to this project are documented here.\n\n" + section
    changelog.write_text(new_text, encoding="utf-8")
    notes = specs_root / RELEASE_NOTES_DIR_REL / f"{safe_version}.md"
    notes.parent.mkdir(parents=True, exist_ok=True)
    notes.write_text(render_release_notes(records, version, date, sprint_id), encoding="utf-8")
    released = specs_root / RELEASED_CHANGELOG_DIR_REL / safe_version
    released.mkdir(parents=True, exist_ok=True)
    for r in records:
        shutil.move(str(specs_root / INTERIM_CHANGELOG_DIR_REL / r["_file"]), str(released / r["_file"]))
    print(f"[CHANGELOG] {len(records)} card(s) -> {changelog.as_posix()} ## [{version}]; release notes {notes.as_posix()}")
    return 0, [changelog, specs_root / "changelog"]


def cmd_sprint_close(args: argparse.Namespace) -> int:
    specs_root = Path(args.specs_dir).resolve()
    repo_root = repo_root_for(specs_root)
    state = load_sprint_state(specs_root)
    if not state:
        print("[ERROR] No active sprint state found. Nothing to close.")
        return 1

    all_cards = load_effective_cards(specs_root)
    sprint_cards = [c for c in all_cards if c["board_column"] != "backlog"]
    carried_over = [c["story_id"] for c in all_cards if c["board_column"] == "backlog"]
    if sprint_cards and not args.force:
        listed = ", ".join(f"{c['story_id']} ({c['board_column']})" for c in sprint_cards)
        print(
            f"[GATE BLOCKED] Cannot close sprint '{state['sprint_id']}': sprint cards not finished: {listed}. "
            "Finish and archive them, or defer unstarted cards with `scrumban_spec.py move <id> backlog` "
            "(or pass --force)."
        )
        return 1

    prod_branch = state["production_branch"]
    integ_branch = state["integration_branch"]
    merge_mode = args.merge_mode or state.get("merge_mode", "local")
    release_version = args.release_version or str(state["sprint_id"])
    changelog_done = False

    if not args.no_git and is_git_repo(repo_root):
        if git_is_dirty(repo_root):
            print("[BRANCH BLOCKED] Working tree has uncommitted changes. Commit or stash before `sprint-close`.")
            return 1
        if not git_branch_exists(repo_root, integ_branch):
            print(
                f"[ERROR] Sprint integration branch '{integ_branch}' does not exist locally. "
                "Refusing to close sprint silently."
            )
            return 1
        res_co_integ = run_git(repo_root, "checkout", integ_branch)
        if res_co_integ.returncode != 0:
            print(f"[ERROR] Failed to checkout '{integ_branch}': {(res_co_integ.stderr or res_co_integ.stdout).strip()}")
            return 1

        cfg, cfg_src = load_trusted_config(specs_root, integ_branch)
        configured_cmd = str(cfg.get("checks_cmd") or "").strip()
        cli_cmd = str(args.test_cmd or "").strip()
        if configured_cmd and not (cli_cmd and args.force):
            effective_cmd = configured_cmd
            checks_src = cfg_src
        elif cli_cmd:
            effective_cmd = cli_cmd
            checks_src = "cli:--test-cmd"
        else:
            effective_cmd = ""
            checks_src = "none"

        if effective_cmd:
            timeout_sec = int(cfg.get("checks_timeout_sec", 300))
            print(f"[RUN] ({checks_src} on {integ_branch}) {effective_cmd}")
            try:
                proc = subprocess.run(
                    effective_cmd,
                    shell=True,
                    cwd=repo_root,
                    capture_output=True,
                    text=True,
                    timeout=timeout_sec,
                )
            except subprocess.TimeoutExpired:
                print(f"[GATE BLOCKED] Sprint DoD checks timed out after {timeout_sec}s on '{integ_branch}'.")
                return 1
            if proc.returncode != 0:
                tail = "\n".join((proc.stdout + proc.stderr).strip().splitlines()[-20:])
                print(f"[GATE BLOCKED] Sprint DoD checks failed on '{integ_branch}' (exit {proc.returncode}):\n{tail}")
                return 1
        elif cfg.get("require_checks_cmd") and not args.force:
            print(
                "[GATE BLOCKED] Sprint DoD requires canonical `checks_cmd` in scrumban-docs/specs/scrumban.json "
                "or explicit `--test-cmd` (pass --force to bypass)."
            )
            return 1

        if not args.no_changelog:
            rc, touched = generate_sprint_changelog(specs_root, repo_root, state["sprint_id"], release_version, args.force)
            if rc != 0:
                return rc
            if touched:
                run_git(repo_root, "add", "--", *[t.as_posix() for t in touched])
                res_cc = run_git(repo_root, "commit", "-m", f"chore(release): changelog for sprint {state['sprint_id']}")
                if res_cc.returncode != 0:
                    print(f"[ERROR] Changelog commit failed: {(res_cc.stderr or res_cc.stdout).strip()}")
                    return 1
                changelog_done = True

        if merge_mode == "local":
            res_co = run_git(repo_root, "checkout", prod_branch)
            if res_co.returncode != 0:
                print(f"[ERROR] Failed to checkout '{prod_branch}': {(res_co.stderr or res_co.stdout).strip()}")
                return 1
            merge_cmd = ["merge", "--no-ff", integ_branch, "-m", f"Merge sprint {state['sprint_id']} ({integ_branch}) into {prod_branch}"]
            if args.squash:
                merge_cmd = ["merge", "--squash", integ_branch]
            res_m = run_git(repo_root, *merge_cmd)
            if res_m.returncode != 0:
                run_git(repo_root, "merge", "--abort")
                print(f"[MERGE BLOCKED] Merging '{integ_branch}' into '{prod_branch}' failed:\n{(res_m.stderr or res_m.stdout).strip()}")
                return 1
            if args.squash:
                res_c = run_git(repo_root, "commit", "-m", f"Sprint {state['sprint_id']}: merge {integ_branch} into {prod_branch}")
                if res_c.returncode != 0:
                    print(f"[ERROR] Squash commit failed: {(res_c.stderr or res_c.stdout).strip()}")
                    return 1
            if not args.keep_branch:
                del_flag = "-D" if args.squash else "-d"
                res_d = run_git(repo_root, "branch", del_flag, integ_branch)
                if res_d.returncode != 0:
                    print(f"[WARN] Merged, but could not delete '{integ_branch}': {(res_d.stderr or res_d.stdout).strip()}")
                else:
                    print(f"[BRANCH] Deleted ephemeral sprint branch '{integ_branch}'.")
        else:
            is_anc = run_git(repo_root, "merge-base", "--is-ancestor", integ_branch, prod_branch).returncode == 0
            if not is_anc and not getattr(args, "confirm_merged", False) and not args.force:
                print(
                    f"[GATE BLOCKED] PR mode: '{integ_branch}' is not merged into '{prod_branch}' yet. "
                    f"Merge the PR and pull '{prod_branch}' (or pass --confirm-merged after verifying squash/rebase PR merge) "
                    "before clearing sprint state."
                )
                return 1
            print(
                f"[PR MODE] Confirmed '{integ_branch}' -> '{prod_branch}' merge; clearing sprint state. "
                f"Delete '{integ_branch}' locally/remotely if still present."
            )

    if not changelog_done and not args.no_changelog and (args.no_git or not is_git_repo(repo_root)):
        rc, _ = generate_sprint_changelog(specs_root, repo_root, state["sprint_id"], release_version, args.force)
        if rc != 0:
            return rc

    save_sprint_state(specs_root, None)
    print(f"[SPRINT CLOSED] {state['sprint_id']} merged {integ_branch} -> {prod_branch} and cleared sprint state.")
    if carried_over:
        print(f"  Backlog cards carried over to the next sprint: {', '.join(carried_over)}")
    return 0


def cmd_branch_start(args: argparse.Namespace) -> int:
    specs_root = Path(args.specs_dir).resolve()
    repo_root = repo_root_for(specs_root)
    change_dir = specs_root / "changes" / args.story_id
    if not (change_dir / "proposal.md").is_file():
        print(f"[ERROR] Active card proposal.md not found: {(change_dir / 'proposal.md').as_posix()}")
        return 1
    info = inspect_change_dir(change_dir)
    info, ctrl_errors = check_control_integrity(specs_root, info)
    base_branch, base_errors = resolve_trusted_base_branch(
        specs_root, repo_root, args.story_id, info["class_of_service"], info.get("base_branch", "")
    )
    if ctrl_errors or base_errors:
        print(f"[CONTROL TAMPERING] Refusing branch-start for {args.story_id}:")
        for err in ctrl_errors + base_errors:
            print(f"  - {err}")
        return 1
    git_branch = info.get("git_branch") or resolve_story_branches(specs_root, repo_root, args.story_id, info["class_of_service"])[1]
    if args.no_git:
        print(f"[BRANCH] (--no-git) Resolved {args.story_id}: {base_branch} -> {git_branch}")
        return 0
    ok, msg = ensure_story_branch(repo_root, specs_root, base_branch, git_branch)
    if not ok:
        print(f"[BRANCH BLOCKED] {msg}")
        return 1
    print(f"[BRANCH] {msg}")
    return 0


def cmd_ship_branch(args: argparse.Namespace) -> int:
    specs_root = Path(args.specs_dir).resolve()
    repo_root = repo_root_for(specs_root)
    ctrl = get_card_control(specs_root, args.story_id)
    if (
        not args.force
        and not args.no_git
        and is_git_repo(repo_root)
        and ctrl
        and ctrl.get("git_branch")
    ):
        expected_branch = str(ctrl["git_branch"])
        cur_branch = git_current_branch(repo_root)
        if cur_branch != expected_branch:
            print(
                f"[BRANCH BLOCKED] Currently on '{cur_branch}', expected '{expected_branch}' for '{args.story_id}'. "
                f"Checkout '{expected_branch}' before `ship-branch` so receipt and approval checks verify the branch being merged (or pass --force)."
            )
            return 1

    change_dir = specs_root / "changes" / args.story_id
    card_dir: Path | None = None
    info: dict[str, Any] | None = None
    is_archived = False

    if (change_dir / "proposal.md").is_file():
        if not args.force:
            print(
                f"[GATE BLOCKED] Card '{args.story_id}' is still active in scrumban-docs/specs/changes/{args.story_id}. "
                f"Archive it first with `scrumban_spec.py archive {args.story_id}` before `ship-branch` (or pass --force)."
            )
            return 1
        card_dir = change_dir
        info = inspect_change_dir(change_dir)
    else:
        archive_root = specs_root / "archive"
        if archive_root.is_dir():
            matches = sorted(archive_root.glob(f"*-{args.story_id}"), reverse=True)
            if matches and (matches[0] / "proposal.md").is_file():
                card_dir = matches[0]
                info = inspect_change_dir(matches[0])
                is_archived = True
    if not info or not card_dir:
        print(f"[ERROR] Could not locate card '{args.story_id}' in changes/ or archive/.")
        return 1

    info, ctrl_errors = check_control_integrity(specs_root, info)
    base_branch, base_errors = resolve_trusted_base_branch(
        specs_root, repo_root, args.story_id, info["class_of_service"], info.get("base_branch", "")
    )
    cfg, _ = load_trusted_config(specs_root, base_branch)
    git_branch = (
        (ctrl.get("git_branch") if ctrl else "")
        or info.get("git_branch")
        or resolve_story_branches(specs_root, repo_root, args.story_id, info["class_of_service"])[1]
    )
    if not args.force:
        if not args.no_git and is_git_repo(repo_root):
            cur_branch = git_current_branch(repo_root)
            if cur_branch != git_branch:
                print(
                    f"[BRANCH BLOCKED] Currently on '{cur_branch}', expected '{git_branch}' for '{args.story_id}'. "
                    f"Checkout '{git_branch}' before `ship-branch` so receipt and approval checks verify the branch being merged (or pass --force)."
                )
                return 1
        shared_fp_ship = code_fingerprint(specs_root)
        blockers: list[str] = list(ctrl_errors) + list(base_errors)
        if not is_archived:
            blockers.append(f"Card '{args.story_id}' must be archived before `ship-branch`.")
        blockers.extend(
            verify_gate_receipt_valid(
                specs_root,
                card_dir,
                int(info.get("audit_round", 1)),
                cfg,
                prefer_verification_receipt=True,
                cur_fp_info=shared_fp_ship,
                story_id=args.story_id,
            )
        )
        blockers.extend(verify_human_approval_valid(specs_root, args.story_id, cfg, cur_fp_info=shared_fp_ship))
        if blockers:
            print(f"[GATE BLOCKED] Cannot ship branch for {args.story_id}:")
            for b in blockers:
                print(f"  - {b}")
            print("  Fix these (or pass --force to ship anyway).")
            return 1
    if args.no_git or not is_git_repo(repo_root):
        print(f"[SHIP-BRANCH] Skipped git merge/cleanup for {args.story_id} ({git_branch} -> {base_branch}).")
        return 0

    if git_is_dirty(repo_root):
        print("[BRANCH BLOCKED] Working tree has uncommitted changes. Commit all card & archive updates before `ship-branch`.")
        return 1

    state = load_sprint_state(specs_root)
    merge_mode = args.merge_mode or (state.get("merge_mode", "local") if state else "local")

    if merge_mode == "local":
        if not git_branch_exists(repo_root, git_branch):
            print(f"[ERROR] Story branch '{git_branch}' does not exist locally.")
            return 1
        res_co = run_git(repo_root, "checkout", base_branch)
        if res_co.returncode != 0:
            print(f"[ERROR] Failed to checkout '{base_branch}': {(res_co.stderr or res_co.stdout).strip()}")
            return 1
        if args.squash:
            res_m = run_git(repo_root, "merge", "--squash", git_branch)
            if res_m.returncode != 0:
                run_git(repo_root, "merge", "--abort")
                print(f"[MERGE BLOCKED] Squash merge of '{git_branch}' into '{base_branch}' failed:\n{(res_m.stderr or res_m.stdout).strip()}")
                return 1
            res_c = run_git(repo_root, "commit", "-m", f"{args.story_id}: {info['title']}")
            if res_c.returncode != 0:
                print(f"[ERROR] Squash commit failed: {(res_c.stderr or res_c.stdout).strip()}")
                return 1
        else:
            res_m = run_git(repo_root, "merge", "--no-ff", git_branch, "-m", f"Merge {git_branch} into {base_branch} ({args.story_id})")
            if res_m.returncode != 0:
                run_git(repo_root, "merge", "--abort")
                print(f"[MERGE BLOCKED] Merge of '{git_branch}' into '{base_branch}' failed:\n{(res_m.stderr or res_m.stdout).strip()}")
                return 1
        if not args.keep_branch:
            del_flag = "-D" if args.squash else "-d"
            res_d = run_git(repo_root, "branch", del_flag, git_branch)
            if res_d.returncode != 0:
                print(f"[WARN] Merged into '{base_branch}', but failed to delete '{git_branch}': {(res_d.stderr or res_d.stdout).strip()}")
            else:
                print(f"[BRANCH] Merged '{git_branch}' -> '{base_branch}' and deleted '{git_branch}'.")
        if args.delete_remote:
            run_git(repo_root, "push", "origin", "--delete", git_branch)

        # Mid-sprint Expedite hotfix: sync production branch back into active sprint integration branch
        if info["class_of_service"] == "expedite" and state and state.get("integration_branch"):
            integ = state["integration_branch"]
            if integ != base_branch and git_branch_exists(repo_root, integ):
                res_ic = run_git(repo_root, "checkout", integ)
                if res_ic.returncode == 0:
                    res_sync = run_git(repo_root, "merge", "--no-ff", base_branch, "-m", f"Sync Expedite hotfix {args.story_id} from {base_branch} into {integ}")
                    if res_sync.returncode != 0:
                        run_git(repo_root, "merge", "--abort")
                        print(f"[WARN] Hotfix merged into '{base_branch}', but auto-sync into '{integ}' conflicted. Resolve on '{integ}' immediately.")
                    else:
                        print(f"[SYNC] Synced Expedite hotfix '{args.story_id}' from '{base_branch}' back into active sprint '{integ}'.")
    else:
        print(f"[PR MODE] Ensure PR '{git_branch}' -> '{base_branch}' is merged, then delete '{git_branch}'.")
    return 0


def compute_pending_auditors(
    specs_root: Path,
    change_dir: Path,
    auditors: list[dict[str, str]],
    round_num: int,
    cur_fp: str,
    attestation: str = "hook",
    require_current_round_audit: bool = False,
) -> list[dict[str, str]]:
    """Return routed `auditors` that lack an (attested) `VERDICT: PASS` matching `cur_fp`."""
    latest, current_round_passes = latest_audit_verdicts(specs_root, change_dir, round_num, attestation, cur_fp)

    pending: list[dict[str, str]] = []
    for spec in auditors:
        rec = latest.get(spec["lens"])
        if not rec or rec[0] != "PASS" or rec[1] != cur_fp:
            pending.append(spec)

    if require_current_round_audit and not pending and current_round_passes == 0 and auditors:
        pending.append(auditors[0])
    return pending


ROUND_FILE_RE = re.compile(
    r"^(?P<specs>.+/(?:scrumban-docs|docs)/specs)/changes/(?P<story>[^/]+)/rounds/round-(?P<round>\d+)/(?P<name>[^/]+\.md)$"
)
LEDGER_TRIPWIRES = ("audit-hook", "scrumban-cards.json")


def _auditor_lens(agent_type: str) -> str:
    """'scrumban:auditor-security' or 'auditor-security' -> 'security'; anything else -> ''."""
    name = agent_type.rsplit(":", 1)[-1]
    return name.removeprefix("auditor-") if name.startswith("auditor-") else ""


def cmd_audit_hook(args: argparse.Namespace) -> int:
    """Claude Code PreToolUse/PostToolUse hook (shipped in plugins/scrumban/hooks/hooks.json).

    PreToolUse: only verify-gate writes gate receipts, and only the routed auditor subagent writes its own
    audit-<lens>.md; the agent's Bash may not drive this hook or touch the ledger (exit 2 blocks the call).
    PostToolUse: after auditor-<lens> writes audit-<lens>.md, record its verdict and file hash in the ledger.
    Fails open (exit 0) on anything that is not a scrumban round file or not parseable.
    """
    try:
        event = json.loads(sys.stdin.read() or "{}")
    except ValueError:
        return 0
    if not isinstance(event, dict):
        return 0
    hook = event.get("hook_event_name")
    tool = event.get("tool_name")
    tool_input = event.get("tool_input") if isinstance(event.get("tool_input"), dict) else {}
    agent_lens = _auditor_lens(str(event.get("agent_type") or ""))

    if hook == "PreToolUse" and tool == "Bash":
        command = str(tool_input.get("command") or "")
        hit = next((w for w in LEDGER_TRIPWIRES if w in command), "")
        if hit:
            print(
                f"[SCRUMBAN] Blocked: Bash commands may not reference '{hit}'. Gate receipts and auditor "
                "attestations are recorded only by verify-gate and the scrumban plugin hooks.",
                file=sys.stderr,
            )
            return 2
        return 0
    if tool not in ("Write", "Edit", "MultiEdit"):
        return 0
    raw_path = str(tool_input.get("file_path") or "")
    if not raw_path:
        return 0
    path = Path(raw_path)
    if not path.is_absolute():
        path = Path(str(event.get("cwd") or os.getcwd())) / path
    match = ROUND_FILE_RE.match(Path(os.path.normpath(path)).as_posix())
    if hook == "PreToolUse" and agent_lens and not (match and match["name"] == f"audit-{agent_lens}.md"):
        print(
            f"[SCRUMBAN] Blocked: auditor-{agent_lens} is read-only; it may write only its own "
            f"rounds/round-<N>/audit-{agent_lens}.md report.",
            file=sys.stderr,
        )
        return 2
    if not match:
        return 0
    name = match["name"]
    file_lens = name[len("audit-") : -len(".md")] if name.startswith("audit-") else ""

    if hook == "PreToolUse":
        if name.startswith("gate"):
            print(f"[SCRUMBAN] Blocked: {name} is written only by `scrumban_spec.py verify-gate`.", file=sys.stderr)
            return 2
        if file_lens and agent_lens != file_lens:
            print(
                f"[SCRUMBAN] Blocked: {name} is written only by the auditor-{file_lens} subagent "
                "(dispatch it; never write or edit audit reports yourself).",
                file=sys.stderr,
            )
            return 2
        return 0

    if hook == "PostToolUse" and file_lens and agent_lens == file_lens:
        report = Path(os.path.normpath(path))
        if not report.is_file():
            return 0
        hdr = parse_header_fields(report)
        record = {
            "verdict": hdr.get("VERDICT", ""),
            "fingerprint": hdr.get("CODE_FINGERPRINT", ""),
            "sha256": hashlib.sha256(report.read_bytes()).hexdigest(),
            "agent_type": str(event.get("agent_type") or ""),
            "agent_id": str(event.get("agent_id") or ""),
            "at": utc_now_iso(),
        }
        key = f"{match['round']}:{file_lens}"
        update_card_control(
            Path(match["specs"]), match["story"], lambda entry: entry.setdefault("audits", {}).__setitem__(key, record)
        )
    return 0


def cmd_route(args: argparse.Namespace) -> int:
    specs_root = Path(args.specs_dir).resolve()
    repo_root = repo_root_for(specs_root)
    change_dir = specs_root / "changes" / args.story_id
    if not (change_dir / "proposal.md").is_file():
        print(f"[ERROR] Active card proposal.md not found: {(change_dir / 'proposal.md').as_posix()}")
        return 1
    info = inspect_change_dir(change_dir)
    info, ctrl_errors = check_control_integrity(specs_root, info)
    card_base, base_errors = resolve_trusted_base_branch(
        specs_root, repo_root, args.story_id, info["class_of_service"], info.get("base_branch", "")
    )
    if ctrl_errors or base_errors:
        print(f"[CONTROL TAMPERING] Refusing route for {args.story_id}:")
        for err in ctrl_errors + base_errors:
            print(f"  - {err}")
        return 1
    cfg, cfg_src = load_trusted_config(specs_root, card_base)
    plan = resolve_auditor_route(specs_root, info["complexity"], info["surfaces"], trusted_cfg=cfg)
    next_round = int(info.get("audit_round", 1))
    fp_info = code_fingerprint(specs_root)
    pending = compute_pending_auditors(
        specs_root,
        change_dir,
        plan["auditors"],
        next_round,
        fp_info["fingerprint"],
        attestation=cfg["audit_attestation"],
        require_current_round_audit=(info["board_column"] == "rework"),
    )
    agent_blockers = check_agent_approval_eligibility(info, cfg)
    out = {
        "story_id": info["story_id"],
        "base_branch": card_base,
        "git_branch": info.get("git_branch", ""),
        "next_round": next_round,
        "round_limit": int(info.get("round_limit", cfg.get("max_rounds", DEFAULT_MAX_ROUNDS))),
        "code_fingerprint": fp_info["fingerprint"],
        "config_source": cfg_src,
        "audit_attestation": cfg["audit_attestation"],
        **plan,
        "pending_auditors": pending,
        "agent_approval_allowed": len(agent_blockers) == 0,
        "agent_approval_blockers": agent_blockers,
    }
    if args.json:
        print(json.dumps(out, indent=2))
        return 0
    auditor_str = ", ".join(f"{a['agent']} ({a['model']})" for a in out["auditors"]) or "(none)"
    pending_str = ", ".join(f"{a['agent']} ({a['model']})" for a in pending) or "(all up-to-date on current fingerprint)"
    print(f"[ROUTE] {info['story_id']} | tier={out['complexity']} | surfaces={out['surfaces'] or ['none']} | round={next_round}")
    print(f"  Auditors : {auditor_str}")
    print(f"  Pending  : {pending_str}")
    print(f"  Code FP  : {fp_info['fingerprint']} (config={cfg_src})")
    if out["active_stack_overlays"]:
        print(f"  Overlays : {', '.join(out['active_stack_overlays'])}")
    return 0


def cmd_pause_resume(args: argparse.Namespace, action: str) -> int:
    specs_root = Path(args.specs_dir).resolve()
    change_dir = specs_root / "changes" / args.story_id
    if not (change_dir / "proposal.md").is_file():
        print(f"[ERROR] Active card proposal.md not found: {(change_dir / 'proposal.md').as_posix()}")
        return 1
    info = inspect_change_dir(change_dir)
    info["board_column"] = canonical_column(get_card_control(specs_root, args.story_id), info)
    append_timeline_event(change_dir, {"event": action, "column": info["board_column"]})
    print(f"[{action.upper()}] {args.story_id} (column={info['board_column']})")
    return 0


def cmd_calibrate(args: argparse.Namespace) -> int:
    specs_root = Path(args.specs_dir).resolve()
    records = load_delivery_records(specs_root, use_global=args.global_scope)
    summary = compute_calibration_summary(records, complexity=args.complexity, capability=args.capability)
    if args.json:
        print(json.dumps(summary, indent=2))
        return 0
    scope_lbl = "GLOBAL" if args.global_scope else specs_root.as_posix()
    print(f"=== Scrumban Estimate Calibration ({scope_lbl}) ===")
    if summary["total_completed"] == 0:
        print("No archived delivery records yet. Estimates will calibrate automatically once stories archive.")
        return 0
    ov = summary["overall"]
    print(
        f"Completed: {summary['total_completed']} | "
        f"Agent median: {ov['median_actual_agent_min']}m (ratio={ov['median_agent_ratio']}x) | "
        f"Human median: {ov['median_actual_human_min']}m (ratio={ov['median_human_ratio']}x) | "
        f"Flow Eff: {ov['median_flow_efficiency_pct']}% | Rework Rate: {ov['rework_rate_pct']}%"
    )
    for tier, stats in summary["by_complexity"].items():
        print(
            f"  - tier={tier:6s} (n={stats['count']}): "
            f"agent={stats['median_actual_agent_min']}m (ratio={stats['median_agent_ratio']}x) | "
            f"human={stats['median_actual_human_min']}m (ratio={stats['median_human_ratio']}x) | "
            f"rework={stats['rework_rate_pct']}%"
        )
    return 0


def cmd_registry(args: argparse.Namespace) -> int:
    reg = load_global_registry()
    if args.action == "list":
        if args.json:
            print(json.dumps(reg, indent=2))
            return 0
        projs = reg.get("projects", {})
        print(f"=== Global MemSearch Scrumban Registry ({len(projs)} projects) ===")
        for key, meta in sorted(projs.items()):
            ms = "MemSearch" if meta.get("has_memsearch") else "No-MemSearch"
            print(f"  - {meta.get('name')} | {key} | {ms} | last_seen={meta.get('last_seen')}")
        return 0
    if args.action == "add":
        target = Path(args.path or ".").resolve()
        specs_dir = find_specs_dir(target) or (target / SPECS_REL)
        register_project_globally(target, specs_dir)
        print(f"[REGISTERED] {target.as_posix()}")
        return 0
    if args.action == "remove":
        if not args.path:
            print("[ERROR] Provide a project path to remove.")
            return 1
        target = Path(args.path).resolve().as_posix()
        removed = reg["projects"].pop(target, None)
        if removed is None:
            print(f"[WARN] Project not in registry: {target}")
            return 1
        save_global_registry(reg)
        print(f"[REMOVED] {target}")
        return 0
    if args.action == "scan":
        root = Path(args.path or ".").resolve()
        if not root.is_dir():
            print(f"[ERROR] Scan directory not found: {root.as_posix()}")
            return 1
        added = 0
        for child in sorted(p for p in root.iterdir() if p.is_dir() and not p.name.startswith(".")):
            found_specs = find_specs_dir(child)
            if found_specs is not None or (child / ".memsearch.toml").is_file():
                register_project_globally(child, found_specs or (child / SPECS_REL))
                added += 1
                print(f"  [FOUND] {child.as_posix()}")
        print(f"[SCAN COMPLETE] Registered {added} project(s) under {root.as_posix()}")
        return 0
    return 1


def weekly_throughput_from_log(specs_root: Path) -> list[int]:
    records = load_delivery_records(specs_root, use_global=False)
    by_week: dict[tuple[int, int], int] = {}
    for rec in records:
        ts = parse_iso_utc(str(rec.get("archived_at", "")))
        if ts:
            iso = ts.isocalendar()
            key = (iso[0], iso[1])
            by_week[key] = by_week.get(key, 0) + 1
    return [by_week[k] for k in sorted(by_week)]


def cmd_forecast(args: argparse.Namespace) -> int:
    history: list[int] = []
    if getattr(args, "from_log", False):
        history = weekly_throughput_from_log(Path(args.specs_dir).resolve())
        if not history:
            print("[ERROR] No archived stories in scrumban-docs/specs/metrics/delivery-log.jsonl yet; pass --history instead.")
            return 1
    elif args.history:
        history = [int(x.strip()) for x in args.history.split(",") if x.strip()]
    if not history:
        print("[ERROR] Provide non-empty --history (e.g., 7,9,6,8,10) or pass --from-log")
        return 1

    rng = random.Random(args.seed)
    target_items = round(args.remaining * args.scope_growth)
    weeks_needed: list[float] = []

    for _ in range(args.trials):
        completed = 0
        weeks = 0.0
        while completed < target_items:
            sample = rng.choice(history)
            if sample <= 0:
                weeks += 1.0
                continue
            if completed + sample >= target_items:
                weeks += (target_items - completed) / sample
                completed = target_items
            else:
                completed += sample
                weeks += 1.0
        weeks_needed.append(weeks)

    weeks_needed.sort()
    result = {
        "remaining_stories": args.remaining,
        "scope_growth_factor": args.scope_growth,
        "target_adjusted_stories": target_items,
        "p50_weeks": round(median(weeks_needed), 2),
        "p85_weeks_standard_sle": round(weeks_needed[int(0.85 * args.trials)], 2),
        "p95_weeks_fixed_date": round(weeks_needed[int(0.95 * args.trials)], 2),
    }
    print(json.dumps(result, indent=2))
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description="Spec-Driven Scrumban Local Lifecycle & Flow CLI.")
    parser.add_argument(
        "--specs-dir",
        default=None,
        help=f"Root specs directory (default: {SPECS_REL}, or legacy {LEGACY_SPECS_REL} in older projects)",
    )
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_status = sub.add_parser("status", help="Inspect active Kanban WIP, Work Item Age, and requirement collisions")
    p_status.add_argument("--wip-ready", type=int, default=None)
    p_status.add_argument("--wip-dev", type=int, default=None)
    p_status.add_argument("--wip-review", type=int, default=None)
    p_status.add_argument("--wip-qa", type=int, default=None)
    p_status.add_argument("--json", action="store_true")

    p_prop = sub.add_parser("propose", help="Scaffold scrumban-docs/specs/changes/<story-id>/ sandbox at Ready entry (or --update-meta)")
    p_prop.add_argument("story_id", help="Story identifier (e.g. STORY-104)")
    p_prop.add_argument("--capability", default="", help="Target capability slug (required when scaffolding; optional with --update-meta)")
    p_prop.add_argument("--title", default="Deliver Vertical Feature Slice", help="Short story title")
    p_prop.add_argument("--prd", default=None, help="Parent PRD ID (default: PRD-2026-001)")
    p_prop.add_argument("--cos", choices=["expedite", "fixed_date", "standard", "intangible"], default=None)
    p_prop.add_argument("--complexity", choices=list(VALID_COMPLEXITIES), default=None, help="Risk/complexity tier (default: medium)")
    p_prop.add_argument("--surfaces", default=None, help="Comma-separated touched surfaces (e.g. backend,ui,security)")
    p_prop.add_argument("--est-agent-min", type=float, default=None, help="Initial agent active time estimate (minutes)")
    p_prop.add_argument("--est-human-min", type=float, default=None, help="Initial human review time estimate (minutes)")
    p_prop.add_argument("--base-branch", default="", help="Override target base branch (default: dev if sprint active, else main)")
    p_prop.add_argument("--branch", default="", help="Override story git branch name (default: story/<id> or hotfix/<id>)")
    p_prop.add_argument("--create-branch", action="store_true", help="Create/checkout story branch BEFORE scaffolding scrumban-docs/specs/changes/<id>")
    p_prop.add_argument("--update-meta", action="store_true", help="Sync metadata in proposal.md + control ledger without overwriting card files")
    p_prop.add_argument("--no-git", action="store_true", help="Skip git branch creation even with --create-branch")
    p_prop.add_argument("--force", action="store_true")

    p_move = sub.add_parser(
        "move",
        help="Transition a card across Kanban columns with WIP limit, collision, branch, and exit-gate checks",
    )
    p_move.add_argument("story_id", help="Story identifier in scrumban-docs/specs/changes/")
    p_move.add_argument(
        "column",
        choices=list(VALID_COLUMNS),
        help="Target Kanban column (ready | dev_doing | dev_audit | dev_done | human_review | rework | verification)",
    )
    p_move.add_argument("--rework-note", default=None, help="Rework reason when moving to rework (🔴 Rework in-place)")
    p_move.add_argument("--wip-ready", type=int, default=None)
    p_move.add_argument("--wip-dev", type=int, default=None)
    p_move.add_argument("--wip-review", type=int, default=None)
    p_move.add_argument("--wip-qa", type=int, default=None)
    p_move.add_argument("--ensure-branch", action="store_true", help="Auto-create/checkout story branch when entering dev_doing")
    p_move.add_argument("--no-git", action="store_true", help="Skip git branch protection checks")
    p_move.add_argument("--force", action="store_true", help="Bypass FSM, WIP cap, branch, gate receipt, and task checks")

    p_sstart = sub.add_parser("sprint-start", help="Activate an ephemeral sprint integration branch (default: dev from main)")
    p_sstart.add_argument("sprint_id", help="Sprint identifier (e.g. SPRINT-12)")
    p_sstart.add_argument("--branch", default=DEFAULT_INTEGRATION_BRANCH, help="Ephemeral integration branch name (default: dev)")
    p_sstart.add_argument("--production-branch", default="", help="Production base branch (auto-detected main/master)")
    p_sstart.add_argument("--merge-mode", choices=["local", "pr"], default="local")
    p_sstart.add_argument("--no-git", action="store_true")
    p_sstart.add_argument("--force", action="store_true")

    p_sclose = sub.add_parser("sprint-close", help="Verify Sprint DoD, merge ephemeral dev -> main, and delete dev")
    p_sclose.add_argument("--merge-mode", choices=["local", "pr"], default=None)
    p_sclose.add_argument("--test-cmd", default="", help="Fallback Sprint DoD command when scrumban.json has no checks_cmd")
    p_sclose.add_argument("--squash", action="store_true", help="Squash-merge dev into main")
    p_sclose.add_argument("--keep-branch", action="store_true", help="Keep integration branch after merge")
    p_sclose.add_argument("--confirm-merged", action="store_true", help="PR mode: confirm squash/rebase PR was merged before clearing sprint state")
    p_sclose.add_argument("--release-version", default="", help="Version heading for CHANGELOG.md / release notes (default: the sprint id)")
    p_sclose.add_argument("--no-changelog", action="store_true", help="Skip generating CHANGELOG.md and release notes from interim records")
    p_sclose.add_argument("--no-git", action="store_true")
    p_sclose.add_argument("--force", action="store_true", help="Close sprint even if active cards remain or checks/PR are overridden")

    p_bstart = sub.add_parser("branch-start", help="Create or switch to the card's dedicated story/hotfix branch")
    p_bstart.add_argument("story_id", help="Story identifier in scrumban-docs/specs/changes/")
    p_bstart.add_argument("--no-git", action="store_true")

    p_bship = sub.add_parser("ship-branch", help="Merge an archived, verified story branch into dev (or main) and delete it")
    p_bship.add_argument("story_id", help="Story identifier in scrumban-docs/specs/archive/ (or changes/ with --force)")
    p_bship.add_argument("--merge-mode", choices=["local", "pr"], default=None)
    p_bship.add_argument("--squash", action="store_true", help="Squash-merge story branch")
    p_bship.add_argument("--keep-branch", action="store_true", help="Do not delete story branch after merge")
    p_bship.add_argument("--delete-remote", action="store_true", help="Also delete origin/<story-branch>")
    p_bship.add_argument("--no-git", action="store_true")
    p_bship.add_argument("--force", action="store_true", help="Bypass archived/receipt/human-approval checks before merging")

    p_appr = sub.add_parser(
        "approve-review",
        help="Record Human Gate 3 approval bound to current CODE_FINGERPRINT (required before human_review -> verification)",
    )
    p_appr.add_argument("story_id", help="Story identifier in scrumban-docs/specs/changes/")
    p_appr.add_argument("--approver", default="", help="Reviewer name/handle (defaults to git user.name or OS user)")
    p_appr.add_argument(
        "--via-agent",
        action="store_true",
        help="Run by agent after explicit user approval in chat (allowed ONLY for low/medium complexity without security, billing, accounting, or data_migration)",
    )
    p_appr.add_argument("--force", action="store_true", help="Allow approval outside human_review column")

    p_ver = sub.add_parser(
        "verify-gate",
        help="Verify 4-Quadrant Gherkin, tasks, protected_paths, canonical checks_cmd, and stamp rounds/round-N/gate.md",
    )
    p_ver.add_argument("story_id", nargs="?", default="", help="Story identifier in scrumban-docs/specs/changes/ (omitted with --hook)")
    p_ver.add_argument("--allow-incomplete-tasks", action="store_true", help="Check spec syntax only (Ready gate; writes no gate.md)")
    p_ver.add_argument(
        "--test-cmd",
        help="Fallback shell command when scrumban-docs/specs/scrumban.json has no checks_cmd (ignored if checks_cmd is set unless --force)",
    )
    p_ver.add_argument("--hook", action="store_true", help="Claude Code Stop hook mode (reads JSON event on stdin; exits 2 on failure)")
    p_ver.add_argument("--no-git", action="store_true", help="Skip protected_paths git diff checks")
    p_ver.add_argument("--force", action="store_true", help="Allow --test-cmd to override canonical checks_cmd in scrumban.json")

    p_arc = sub.add_parser("archive", help="Merge delta into capabilities/, promote learn/, and move to archive/")
    p_arc.add_argument("story_id", help="Story identifier in scrumban-docs/specs/changes/")
    p_arc.add_argument(
        "--force",
        action="store_true",
        help="Archive even if the card is not in 'verification', has open tasks or unedited placeholders",
    )

    p_route = sub.add_parser("route", help="Deterministically select fresh-context auditors & model tiers from complexity + surfaces")
    p_route.add_argument("story_id", help="Story identifier in scrumban-docs/specs/changes/")
    p_route.add_argument("--json", action="store_true")

    sub.add_parser(
        "audit-hook",
        help="Claude Code PreToolUse/PostToolUse hook: guard round files and attest auditor reports (reads hook JSON on stdin)",
    )

    p_pause = sub.add_parser("pause", help="Pause active flow-time clock for a card (prevents overnight idle distortion)")
    p_pause.add_argument("story_id", help="Story identifier in scrumban-docs/specs/changes/")

    p_resume = sub.add_parser("resume", help="Resume flow-time clock for a paused card")
    p_resume.add_argument("story_id", help="Story identifier in scrumban-docs/specs/changes/")

    p_cal = sub.add_parser("calibrate", help="Compare initial Agent/Human estimates vs. actual delivery times")
    p_cal.add_argument("--complexity", choices=list(VALID_COMPLEXITIES), default=None)
    p_cal.add_argument("--capability", default=None)
    p_cal.add_argument("--global", dest="global_scope", action="store_true", help="Aggregate across all registered projects")
    p_cal.add_argument("--json", action="store_true")

    p_reg = sub.add_parser("registry", help="Manage global MemSearch multi-project Scrumban registry")
    p_reg.add_argument("action", choices=["list", "add", "remove", "scan"])
    p_reg.add_argument("path", nargs="?", default=None, help="Project path (for add/remove) or workspace parent (for scan)")
    p_reg.add_argument("--json", action="store_true")

    p_fc = sub.add_parser("forecast", help="Run Throughput Monte Carlo simulation")
    p_fc.add_argument("--history", default="", help="Comma-separated weekly throughput counts (e.g. 7,9,6,8,10)")
    p_fc.add_argument("--from-log", action="store_true", help="Derive weekly throughput automatically from delivery-log.jsonl")
    p_fc.add_argument("--remaining", type=int, required=True, help="Remaining story count")
    p_fc.add_argument("--scope-growth", type=float, default=1.15, help="Scope growth multiplier (default: 1.15)")
    p_fc.add_argument("--trials", type=int, default=10000)
    p_fc.add_argument("--seed", type=int, default=42)

    args = parser.parse_args()
    if args.specs_dir is None:
        args.specs_dir = default_specs_dir()
    if args.cmd == "status":
        return cmd_status(args)
    if args.cmd == "propose":
        return cmd_propose(args)
    if args.cmd == "move":
        return cmd_move(args)
    if args.cmd == "verify-gate":
        return cmd_verify_gate(args)
    if args.cmd == "archive":
        return cmd_archive(args)
    if args.cmd == "sprint-start":
        return cmd_sprint_start(args)
    if args.cmd == "sprint-close":
        return cmd_sprint_close(args)
    if args.cmd == "branch-start":
        return cmd_branch_start(args)
    if args.cmd == "ship-branch":
        return cmd_ship_branch(args)
    if args.cmd == "approve-review":
        return cmd_approve_review(args)
    if args.cmd == "route":
        return cmd_route(args)
    if args.cmd == "audit-hook":
        return cmd_audit_hook(args)
    if args.cmd == "pause":
        return cmd_pause_resume(args, "pause")
    if args.cmd == "resume":
        return cmd_pause_resume(args, "resume")
    if args.cmd == "calibrate":
        return cmd_calibrate(args)
    if args.cmd == "registry":
        return cmd_registry(args)
    if args.cmd == "forecast":
        return cmd_forecast(args)
    return 0


if __name__ == "__main__":
    sys.exit(main())
