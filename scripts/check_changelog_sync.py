#!/usr/bin/env python3
"""Check that documentation/project/changelog.md mirrors root CHANGELOG.md.

Rule: dev/rules-local/WORKFLOW.md, "Changelog Duplication Rule".
Root CHANGELOG.md is the source of truth; the mirror may differ only in
relative link targets (they must resolve inside documentation/project/).

Usage:
    python scripts/check_changelog_sync.py            # compare working tree
    python scripts/check_changelog_sync.py --staged   # compare the git index (pre-commit)
    python scripts/check_changelog_sync.py --fix      # copy root -> mirror
Exit code 0 = in sync (or root not created yet), 1 = out of sync.
"""
from __future__ import annotations

import argparse
import difflib
import re
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SOURCE = "CHANGELOG.md"
MIRROR = "documentation/project/changelog.md"
LINK = re.compile(r"\]\((?!https?://|mailto:|#|/)([^)\s]+)([^)]*)\)")


def normalize(text: str) -> list[str]:
    """Blank out relative link targets, the only allowed difference."""
    return [LINK.sub("](REL)", line.rstrip()) for line in text.replace("\r\n", "\n").rstrip("\n").split("\n")]


def read(rel: str, staged: bool) -> str | None:
    if staged:
        res = subprocess.run(["git", "show", f":{rel}"], cwd=ROOT, capture_output=True, text=True)
        return res.stdout if res.returncode == 0 else None
    path = ROOT / rel
    return path.read_text(encoding="utf-8") if path.is_file() else None


def touched(staged: bool) -> bool:
    if not staged:
        return True
    res = subprocess.run(["git", "diff", "--cached", "--name-only"], cwd=ROOT, capture_output=True, text=True)
    return bool({SOURCE, MIRROR} & set(res.stdout.split()))


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--staged", action="store_true", help="compare staged content; skip if neither file is staged")
    ap.add_argument("--fix", action="store_true", help=f"copy {SOURCE} to {MIRROR}")
    args = ap.parse_args()

    if args.fix:
        if not (ROOT / SOURCE).is_file():
            print(f"{SOURCE} does not exist; nothing to copy.", file=sys.stderr)
            return 1
        shutil.copyfile(ROOT / SOURCE, ROOT / MIRROR)
        print(f"Copied {SOURCE} -> {MIRROR}")
        return 0

    if not touched(args.staged):
        return 0
    src, mir = read(SOURCE, args.staged), read(MIRROR, args.staged)
    if src is None:
        print(f"[changelog-sync] {SOURCE} not created yet; skipping (see bootstrap step in WORKFLOW.md).")
        return 0
    if mir is None:
        print(f"[changelog-sync] FAIL: {MIRROR} is missing. Run: python scripts/check_changelog_sync.py --fix", file=sys.stderr)
        return 1
    a, b = normalize(src), normalize(mir)
    if a == b:
        return 0
    print(f"[changelog-sync] FAIL: {MIRROR} does not mirror {SOURCE}.", file=sys.stderr)
    for line in list(difflib.unified_diff(a, b, SOURCE, MIRROR, lineterm="", n=1))[:40]:
        print(line, file=sys.stderr)
    print("Fix: python scripts/check_changelog_sync.py --fix  (then re-stage the mirror)", file=sys.stderr)
    return 1


if __name__ == "__main__":
    sys.exit(main())
