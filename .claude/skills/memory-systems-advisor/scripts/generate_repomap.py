#!/usr/bin/env python3
r"""Generates an Aider-style AST RepoMap using `grep_ast.TreeContext` for MemSearch indexing.

Eliminates cold-start repository discovery for coding agents (Claude Code,
Google Antigravity, OpenAI Codex) by rendering structural AST skeletons (classes,
functions, methods, decorators, interfaces) into `.memsearch/memory/REPO_MAP.md`.
Because MemSearch chunks Markdown by headings (`## path/to/file.py`), each
file's AST summary becomes an independently retrievable Dense + BM25 chunk.

Prerequisites:
  pip install grep-ast tree-sitter-language-pack
  # Or run via uv without modifying global Python:
  uv run --with grep-ast --with tree-sitter-language-pack \
    python .agents/skills/memory-systems-advisor/scripts/generate_repomap.py

Usage examples:
  # Generate .memsearch/memory/REPO_MAP.md for the current repository
  python .agents/skills/memory-systems-advisor/scripts/generate_repomap.py

  # Include Python, TypeScript, and Dart files in a target project
  python .agents/skills/memory-systems-advisor/scripts/generate_repomap.py \
    --root /path/to/repo --extensions .py,.ts,.dart \
    --output /path/to/repo/.memsearch/memory/REPO_MAP.md
"""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

try:
    from grep_ast import TreeContext  # type: ignore[import-not-found]
    HAS_GREP_AST = True
except ImportError:
    TreeContext = None
    HAS_GREP_AST = False

DEFAULT_OUTPUT_MD = Path(".memsearch/memory/REPO_MAP.md")

DEFAULT_IGNORE_DIRS = {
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
    ".tox",
    ".agents",
    ".claude",
    ".memsearch",
    "external",
}

DEFINITION_PREFIXES = (
    "class ",
    "def ",
    "async def ",
    "@",
    "interface ",
    "type ",
    "enum ",
    "export class ",
    "export abstract class ",
    "export interface ",
    "export type ",
    "export function ",
    "export async function ",
    "export const ",
    "abstract class ",
    "mixin ",
    "extension ",
)

EXT_TO_FENCE = {
    ".py": "python",
    ".ts": "typescript",
    ".tsx": "tsx",
    ".js": "javascript",
    ".jsx": "jsx",
    ".dart": "dart",
    ".go": "go",
    ".rs": "rust",
}


def get_tracked_files(root: Path, extensions: list[str]) -> list[Path]:
    """Return git-tracked files matching extensions, with pruned os.walk fallback if not a git repo."""
    norm_exts = [ext.lower() if ext.startswith(".") else f".{ext.lower()}" for ext in extensions]
    patterns = [f"*{ext}" for ext in norm_exts]

    try:
        res = subprocess.run(
            ["git", "ls-files", *patterns],
            cwd=str(root),
            capture_output=True,
            text=True,
            check=True,
        )
        files: list[Path] = []
        for rel_str in res.stdout.splitlines():
            rel_p = Path(rel_str)
            if set(rel_p.parts) & DEFAULT_IGNORE_DIRS:
                continue
            if any(part.startswith("onboarding_backup_") for part in rel_p.parts):
                continue
            full_p = root / rel_p
            if full_p.is_file() and full_p.suffix.lower() in norm_exts:
                files.append(full_p)
        if files:
            return sorted(files)
    except (subprocess.SubprocessError, FileNotFoundError):
        pass

    # Fallback: walk filesystem pruning ignored directories in-place
    import os

    discovered: list[Path] = []
    for dirpath, dirnames, filenames in os.walk(root):
        dirnames[:] = [
            d
            for d in dirnames
            if d not in DEFAULT_IGNORE_DIRS and not d.startswith("onboarding_backup_")
        ]
        for fname in filenames:
            fpath = Path(dirpath) / fname
            if fpath.suffix.lower() in norm_exts and fpath.is_file():
                discovered.append(fpath)
    return sorted(discovered)


def find_lines_of_interest(code: str) -> list[int]:
    """Identify line indices containing class, function, decorator, or type declarations."""
    return [
        i
        for i, line in enumerate(code.splitlines())
        if any(line.lstrip().startswith(k) for k in DEFINITION_PREFIXES)
    ]


def render_file_skeleton(rel_path_str: str, code: str, lines_of_interest: list[int]) -> str:
    """Render structural AST context via grep_ast.TreeContext (or line-extraction fallback)."""
    if HAS_GREP_AST and TreeContext is not None:
        tc = TreeContext(
            rel_path_str,
            code,
            color=False,
            line_number=False,
            child_context=False,
            last_line=False,
            margin=0,
            mark_lois=False,
            loi_pad=0,
        )
        tc.add_lines_of_interest(lines_of_interest)
        tc.add_context()
        return tc.format()

    # Fallback if grep-ast is not installed
    raw_lines = code.splitlines()
    selected = [raw_lines[i] for i in lines_of_interest if 0 <= i < len(raw_lines)]
    return "\n".join(selected) + "\n"


def build_ast_repomap(
    root: Path,
    output_md: Path,
    extensions: list[str],
    require_grep_ast: bool = False,
) -> tuple[int, Path]:
    """Build the Markdown AST RepoMap for MemSearch indexing."""
    if require_grep_ast and not HAS_GREP_AST:
        raise RuntimeError(
            "Missing required dependency 'grep-ast'. Install via:\n"
            "  pip install grep-ast tree-sitter-language-pack"
        )

    lines_out = ["# Repository AST Structural Map\n"]
    tracked_files = get_tracked_files(root, extensions)
    indexed_count = 0

    for fpath in tracked_files:
        code = fpath.read_text(encoding="utf-8", errors="ignore")
        if not code.strip():
            continue

        lines_of_interest = find_lines_of_interest(code)
        if not lines_of_interest:
            continue

        rel_path = fpath.relative_to(root).as_posix()
        rendered_tree = render_file_skeleton(rel_path, code, lines_of_interest)
        if not rendered_tree.strip():
            continue

        fence_lang = EXT_TO_FENCE.get(fpath.suffix.lower(), "python")
        if not rendered_tree.endswith("\n"):
            rendered_tree += "\n"
        lines_out.append(f"## `{rel_path}`\n```{fence_lang}\n{rendered_tree}```\n")
        indexed_count += 1

    output_md.parent.mkdir(parents=True, exist_ok=True)
    output_md.write_text("\n".join(lines_out), encoding="utf-8")
    return indexed_count, output_md


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Generate an Aider-style AST RepoMap (.memsearch/memory/REPO_MAP.md) for MemSearch indexing."
    )
    parser.add_argument(
        "--root",
        default=".",
        help="Repository root directory to scan (default: current directory)",
    )
    parser.add_argument(
        "--output",
        default=str(DEFAULT_OUTPUT_MD),
        help=f"Output Markdown file path (default: {DEFAULT_OUTPUT_MD.as_posix()})",
    )
    parser.add_argument(
        "--extensions",
        default=".py",
        help="Comma-separated file extensions to map (default: .py; e.g., .py,.ts,.dart)",
    )
    parser.add_argument(
        "--require-grep-ast",
        action="store_true",
        help="Fail with exit code 1 if grep-ast / tree-sitter-language-pack is not installed",
    )
    args = parser.parse_args()

    root = Path(args.root).resolve()
    output_md = Path(args.output)
    if not output_md.is_absolute():
        output_md = (root / output_md).resolve()

    exts = [e.strip() for e in args.extensions.split(",") if e.strip()]

    if not HAS_GREP_AST and not args.require_grep_ast:
        print(
            "[WARN] 'grep-ast' not detected; using signature-line fallback. "
            "For full TreeContext AST parsing, run: pip install grep-ast tree-sitter-language-pack",
            file=sys.stderr,
        )

    try:
        count, out_path = build_ast_repomap(
            root=root,
            output_md=output_md,
            extensions=exts,
            require_grep_ast=args.require_grep_ast,
        )
    except RuntimeError as exc:
        print(f"[ERROR] {exc}", file=sys.stderr)
        return 1

    engine = "grep_ast.TreeContext" if HAS_GREP_AST else "signature-fallback"
    print(f"[OK] Generated AST RepoMap ({count} files mapped via {engine}) -> {out_path.as_posix()}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
