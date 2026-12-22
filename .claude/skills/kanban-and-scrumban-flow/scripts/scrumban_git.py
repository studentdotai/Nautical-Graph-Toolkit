"""Low-level git helpers for the Scrumban CLI. Imported by `scrumban_spec.py`; not run directly."""

from __future__ import annotations

import subprocess
from pathlib import Path


def strip_dot_slash(path_str: str) -> str:
    """Normalize separators and strip only leading './' prefixes (never dotfile dots like '.gitlab-ci.yml')."""
    norm = path_str.replace("\\", "/")
    while norm.startswith("./"):
        norm = norm[2:]
    return norm


def run_git(repo_root: Path, *git_args: str, timeout: int = 30) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        ["git", *git_args],
        cwd=repo_root,
        capture_output=True,
        text=True,
        timeout=timeout,
    )


def is_git_repo(repo_root: Path) -> bool:
    try:
        res = run_git(repo_root, "rev-parse", "--is-inside-work-tree", timeout=10)
        return res.returncode == 0 and res.stdout.strip().lower() == "true"
    except (OSError, subprocess.SubprocessError):
        return False


def git_current_branch(repo_root: Path) -> str:
    res = run_git(repo_root, "rev-parse", "--abbrev-ref", "HEAD", timeout=10)
    return res.stdout.strip() if res.returncode == 0 else ""


def git_is_dirty(repo_root: Path) -> bool:
    res = run_git(repo_root, "status", "--porcelain", timeout=10)
    return res.returncode == 0 and bool(res.stdout.strip())


def git_branch_exists(repo_root: Path, branch: str) -> bool:
    res = run_git(repo_root, "show-ref", "--verify", "--quiet", f"refs/heads/{branch}", timeout=10)
    return res.returncode == 0


def git_detect_production_branch(repo_root: Path) -> str:
    if is_git_repo(repo_root):
        for candidate in ("main", "master"):
            if git_branch_exists(repo_root, candidate):
                return candidate
        cur = git_current_branch(repo_root)
        if cur and cur != "HEAD":
            return cur
    return "main"


def git_commits_behind(repo_root: Path, base_branch: str) -> int:
    if not is_git_repo(repo_root) or not git_branch_exists(repo_root, base_branch):
        return 0
    res = run_git(repo_root, "rev-list", "--count", f"HEAD..{base_branch}")
    if res.returncode == 0 and res.stdout.strip().isdigit():
        return int(res.stdout.strip())
    return 0
