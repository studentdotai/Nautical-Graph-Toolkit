"""Commit-independent code fingerprint that gate receipts, audits, and approvals bind to.

Imported by `scrumban_spec.py`; not run directly. Changing the algorithm invalidates every in-flight receipt.
"""

from __future__ import annotations

import hashlib
import os
import subprocess
from pathlib import Path

from scrumban_git import is_git_repo, run_git, strip_dot_slash
from scrumban_paths import specs_rel_for

NON_GIT_IGNORE_DIRS = {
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
    ".memsearch",
}


def compute_code_fingerprint(repo_root: Path, specs_rel: str | None = None) -> dict[str, str]:
    """Hash repository content tree outside spec workflow/archive metadata (commit-independent, works with 0 commits).

    Reads clean tracked blob OIDs directly from `.git/index` (`git ls-files -s -v -z`), discovers dirty/untracked
    entries via `git status --porcelain=v2 --branch -z -uall`, and invokes `git hash-object` ONLY on modified,
    untracked, or `assume-unchanged` / `skip-worktree` paths. `specs_rel` is the repo-relative specs root
    (`scrumban-docs/specs`, or `docs/specs` in a legacy project) whose card/archive metadata is left out;
    omitted, it is resolved from the project layout.
    """
    h = hashlib.sha256()
    specs_rel = (specs_rel or specs_rel_for(repo_root)).strip("/")
    changes_prefix = f"{specs_rel}/changes/"
    exclude_prefixes = (
        changes_prefix,
        f"{specs_rel}/archive/",
        f"{specs_rel}/capabilities/",
        f"{specs_rel}/metrics/",
        f"{specs_rel}/changelog/",
        ".memsearch/",
        ".git/",
    )
    if not is_git_repo(repo_root):
        h.update(b"content-tree\0")
        files: list[str] = []
        for dirpath, dirnames, filenames in os.walk(repo_root):
            rel_dir = Path(dirpath).relative_to(repo_root).as_posix()
            dirnames[:] = sorted(
                d
                for d in dirnames
                if d not in NON_GIT_IGNORE_DIRS
                and not (rel_dir == specs_rel and d in {"changes", "archive", "capabilities", "metrics", "changelog"})
                and not (rel_dir == "." and d == ".git")
            )
            for fn in sorted(filenames):
                full = Path(dirpath) / fn
                rel = full.relative_to(repo_root).as_posix()
                if rel.startswith(exclude_prefixes):
                    continue
                files.append(rel)
        for rel in sorted(files):
            fp = repo_root / rel
            if fp.is_file():
                h.update(rel.encode("utf-8") + b"\0")
                h.update(hashlib.sha256(fp.read_bytes()).digest() + b"\0")
        return {"commit": "non-git", "fingerprint": h.hexdigest()[:16], "tree_clean": "yes"}

    ls_proc = subprocess.run(
        [
            "git",
            "ls-files",
            "-s",
            "-v",
            "-z",
            "--",
            ".",
            f":(exclude){specs_rel}/changes/**",
            f":(exclude){specs_rel}/archive/**",
            f":(exclude){specs_rel}/capabilities/**",
            f":(exclude){specs_rel}/metrics/**",
            f":(exclude){specs_rel}/changelog/**",
        ],
        cwd=repo_root,
        capture_output=True,
        timeout=20,
    )
    blob_map: dict[str, str] = {}
    submodule_paths: set[str] = set()
    suspect_paths: set[str] = set()
    for raw in (ls_proc.stdout.split(b"\0") if ls_proc.returncode == 0 else []):
        if not raw:
            continue
        entry = raw.decode("utf-8", errors="surrogateescape")
        meta, sep, raw_path = entry.partition("\t")
        if not sep:
            continue
        rel = strip_dot_slash(raw_path)
        if not rel or rel.startswith(exclude_prefixes):
            continue
        parts = meta.split()
        if len(parts) < 4:
            continue
        tag, mode, oid = parts[0], parts[1], parts[2]
        blob_map[rel] = oid
        if mode == "160000":
            submodule_paths.add(rel)
        # Re-hash on-disk content if --assume-unchanged ('h'), --skip-worktree ('S'/'s'), or unmerged ('M')
        if tag != "H":
            suspect_paths.add(rel)

    st_proc = subprocess.run(
        ["git", "status", "--porcelain=v2", "--branch", "-z", "-uall"],
        cwd=repo_root,
        capture_output=True,
        timeout=20,
    )
    commit = "UNBORN"
    has_dirty_outside_changes = False
    worktree_dirty: set[str] = set()
    deleted_paths: set[str] = set()
    tokens = st_proc.stdout.split(b"\0") if st_proc.returncode == 0 else []
    idx = 0
    while idx < len(tokens):
        raw_tok = tokens[idx]
        idx += 1
        if not raw_tok:
            continue
        rec = raw_tok.decode("utf-8", errors="surrogateescape")
        if rec.startswith("# "):
            if rec.startswith("# branch.oid "):
                oid_val = rec[len("# branch.oid ") :].strip()
                commit = "UNBORN" if (not oid_val or oid_val == "(initial)") else oid_val
            continue
        kind = rec[0]
        if kind == "?":
            rel = strip_dot_slash(rec[2:])
            if rel and not rel.startswith(changes_prefix):
                has_dirty_outside_changes = True
            if rel and not rel.startswith(exclude_prefixes):
                worktree_dirty.add(rel)
        elif kind in ("1", "2"):
            max_sp = 8 if kind == "1" else 9
            fields = rec.split(" ", max_sp)
            if len(fields) <= max_sp:
                continue
            xy, sub, h_idx, rel = fields[1], fields[2], fields[7], strip_dot_slash(fields[max_sp])
            orig_rel = ""
            if kind == "2" and idx < len(tokens):
                orig_rel = strip_dot_slash(tokens[idx].decode("utf-8", errors="surrogateescape"))
                idx += 1
            if (rel and not rel.startswith(changes_prefix)) or (
                orig_rel and not orig_rel.startswith(changes_prefix)
            ):
                has_dirty_outside_changes = True
            if orig_rel and not orig_rel.startswith(exclude_prefixes) and not os.path.lexists(repo_root / orig_rel):
                deleted_paths.add(orig_rel)
            if rel and not rel.startswith(exclude_prefixes):
                if xy[1] == "D" or (xy[0] == "D" and xy[1] == "."):
                    deleted_paths.add(rel)
                elif sub.startswith("S"):
                    blob_map[rel] = f"{h_idx}:{sub}"
                elif xy[1] != ".":
                    worktree_dirty.add(rel)
        elif kind == "u":
            fields = rec.split(" ", 10)
            if len(fields) <= 10:
                continue
            rel = strip_dot_slash(fields[10])
            if rel and not rel.startswith(changes_prefix):
                has_dirty_outside_changes = True
            if rel and not rel.startswith(exclude_prefixes):
                if os.path.lexists(repo_root / rel):
                    worktree_dirty.add(rel)
                else:
                    deleted_paths.add(rel)

    for rel in deleted_paths:
        if not os.path.lexists(repo_root / rel):
            blob_map.pop(rel, None)

    prior_suspect_oids = {rel: blob_map.get(rel) for rel in suspect_paths}
    batch_paths: list[str] = []
    special_paths: list[str] = []
    for rel in sorted(suspect_paths | worktree_dirty):
        if rel.startswith(exclude_prefixes) or rel in submodule_paths:
            continue
        fp = repo_root / rel
        if fp.is_symlink():
            target = os.readlink(fp)
            blob_map[rel] = hashlib.sha256(f"symlink:{target}".encode("utf-8", errors="surrogateescape")).hexdigest()[:40]
        elif fp.is_file():
            if any(ch in rel for ch in ("\n", "\r", '"')):
                special_paths.append(rel)
            else:
                batch_paths.append(rel)
        elif not os.path.lexists(fp):
            blob_map.pop(rel, None)

    if batch_paths:
        ho_proc = subprocess.run(
            ["git", "hash-object", "--stdin-paths"],
            cwd=repo_root,
            input=("\n".join(batch_paths) + "\n").encode("utf-8", errors="surrogateescape"),
            capture_output=True,
            timeout=20,
        )
        oids = ho_proc.stdout.decode("ascii", errors="ignore").splitlines() if ho_proc.returncode == 0 else []
        if len(oids) == len(batch_paths):
            for rel, oid in zip(batch_paths, oids, strict=True):
                blob_map[rel] = oid.strip()
        else:
            for rel in batch_paths:
                data = (repo_root / rel).read_bytes()
                blob_map[rel] = hashlib.sha1(f"blob {len(data)}\0".encode("ascii") + data).hexdigest()

    for rel in special_paths:
        ho_one = run_git(repo_root, "hash-object", "--", rel, timeout=10)
        if ho_one.returncode == 0 and ho_one.stdout.strip():
            blob_map[rel] = ho_one.stdout.strip()
        else:
            data = (repo_root / rel).read_bytes()
            blob_map[rel] = hashlib.sha1(f"blob {len(data)}\0".encode("ascii") + data).hexdigest()

    for rel, old_oid in prior_suspect_oids.items():
        if blob_map.get(rel) != old_oid and not rel.startswith(changes_prefix):
            has_dirty_outside_changes = True

    h.update(b"content-tree\0")
    for rel in sorted(blob_map):
        if rel.startswith(exclude_prefixes):
            continue
        h.update(rel.encode("utf-8", errors="surrogateescape") + b"\0")
        h.update(blob_map[rel].encode("ascii", errors="ignore") + b"\0")

    tree_clean = "no" if has_dirty_outside_changes else "yes"
    return {"commit": commit, "fingerprint": h.hexdigest()[:16], "tree_clean": tree_clean}
