#!/usr/bin/env python3
"""Cross-Platform Jupyter Notebook Sandbox, Conversion, Diff & Sync CLI (`nb_convert.py`).

Manages safe Jupyter notebook (`.ipynb`) development and testing workflows by isolating
working copies in a sandbox `dev/` directory, converting between `.ipynb`, `.py`
(percent-format script), and `.md` (Markdown), stripping cell outputs, computing
conversion-normalized unified diffs, and synchronizing validated changes back to
canonical source notebooks.

Key Capabilities & Improvements:
- Cross-platform Python 3.10+ standard library core (Windows, macOS, Linux) with
  explicit UTF-8 file and console handling.
- Zero-dependency pure-Python JSON `.ipynb` conversion engine for `.py`, `.md`, and
  `.ipynb` output stripping, plus automatic delegation to `jupyter nbconvert` when installed.
- Non-blocking CLI flags (`--notebook-name` works cleanly with `--convert`, `--check`,
  `--sync`, and `--list` without `argparse` mutual-exclusion crashes or `input()` hangs).
- Automatic backup snapshots in `dev/.backups/` before `dev-to-source` merges.

Usage examples:
  python scripts/nb_convert.py --list
  python scripts/nb_convert.py --check --notebook-name "postgis"
  python scripts/nb_convert.py --all
  python scripts/nb_convert.py --notebook-name "graph" --to-python
  python scripts/nb_convert.py --all --to-markdown --strip-outputs
  python scripts/nb_convert.py --sync --notebook-name "graph"
  python scripts/nb_convert.py --sync --notebook-name "graph" --merge --merge-direction dev-to-source --yes
  python scripts/nb_convert.py --cleanup --yes
"""

from __future__ import annotations

import argparse
import difflib
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
from dataclasses import dataclass
from datetime import datetime
from enum import Enum
from pathlib import Path
from typing import Any

# Ensure UTF-8 console output on Windows terminals
if hasattr(sys.stdout, "reconfigure"):
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
        sys.stderr.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass


class FileFormat(Enum):
    """Supported file formats in the dev sandbox directory."""

    IPYNB = ".ipynb"
    PYTHON = ".py"
    MARKDOWN = ".md"


class MergeDirection(Enum):
    """Merge direction for sync operations."""

    DEV_TO_SOURCE = "dev-to-source"
    SOURCE_TO_DEV = "source-to-dev"
    AUTO = "auto"


@dataclass
class SyncPair:
    """Represents a pair of canonical source `.ipynb` and sandbox `dev/` file."""

    notebook_stem: str
    source_ipynb: Path
    dev_file: Path
    format: FileFormat

    @property
    def source_exists(self) -> bool:
        return self.source_ipynb.is_file()

    @property
    def dev_exists(self) -> bool:
        return self.dev_file.is_file()


def _cell_source_to_str(source: list[str] | str) -> str:
    if isinstance(source, list):
        return "".join(source)
    return str(source)


def convert_ipynb_json_to_python(notebook_path: Path) -> str:
    """Zero-dependency converter from `.ipynb` JSON v4 to `# %%` Python script."""
    data = json.loads(notebook_path.read_text(encoding="utf-8"))
    cells = data.get("cells", [])
    blocks: list[str] = [
        f"# Converted from {notebook_path.name}",
        "# Format: Jupyter percent script (# %%)",
        "",
    ]
    for idx, cell in enumerate(cells, 1):
        ctype = cell.get("cell_type", "code")
        src = _cell_source_to_str(cell.get("source", "")).rstrip("\r\n")
        if ctype == "markdown":
            blocks.append(f"# %% [markdown] (Cell {idx})")
            if src:
                for line in src.splitlines():
                    blocks.append(f"# {line}" if line.strip() else "#")
            blocks.append("")
        elif ctype == "code":
            blocks.append(f"# %% (Cell {idx})")
            if src:
                blocks.append(src)
            blocks.append("")
        else:
            blocks.append(f"# %% [{ctype}] (Cell {idx})")
            if src:
                for line in src.splitlines():
                    blocks.append(f"# {line}")
            blocks.append("")
    return "\n".join(blocks).rstrip() + "\n"


def convert_ipynb_json_to_markdown(notebook_path: Path, strip_outputs: bool = False) -> str:
    """Zero-dependency converter from `.ipynb` JSON v4 to Markdown."""
    data = json.loads(notebook_path.read_text(encoding="utf-8"))
    cells = data.get("cells", [])
    blocks: list[str] = []
    for cell in cells:
        ctype = cell.get("cell_type", "code")
        src = _cell_source_to_str(cell.get("source", "")).rstrip("\r\n")
        if ctype == "markdown":
            if src:
                blocks.append(src)
                blocks.append("")
        elif ctype == "code":
            if src:
                blocks.append("```python")
                blocks.append(src)
                blocks.append("```")
                blocks.append("")
            if not strip_outputs:
                for out in cell.get("outputs", []):
                    otype = out.get("output_type", "")
                    if otype == "stream":
                        text = _cell_source_to_str(out.get("text", "")).rstrip("\r\n")
                        if text:
                            blocks.append("```text")
                            blocks.append(text)
                            blocks.append("```")
                            blocks.append("")
                    elif otype in ("execute_result", "display_data"):
                        data_bundle = out.get("data", {})
                        plain = _cell_source_to_str(data_bundle.get("text/plain", "")).rstrip("\r\n")
                        if plain:
                            blocks.append("```text")
                            blocks.append(plain)
                            blocks.append("```")
                            blocks.append("")
                    elif otype == "error":
                        ename = out.get("ename", "Error")
                        evalue = out.get("evalue", "")
                        blocks.append("```text")
                        blocks.append(f"{ename}: {evalue}")
                        blocks.append("```")
                        blocks.append("")
    return "\n".join(blocks).rstrip() + "\n"


def strip_ipynb_outputs_in_place(notebook_path: Path) -> None:
    """Strip cell outputs and reset execution counts in a `.ipynb` file while preserving JSON indent."""
    raw_text = notebook_path.read_text(encoding="utf-8")
    indent_match = re.search(r"^\{\r?\n( +)\"", raw_text)
    indent_size = len(indent_match.group(1)) if indent_match else 1
    data = json.loads(raw_text)
    for cell in data.get("cells", []):
        if cell.get("cell_type") == "code":
            cell["outputs"] = []
            cell["execution_count"] = None
    notebook_path.write_text(
        json.dumps(data, indent=indent_size, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )


class NotebookConverter:
    """Manages notebook conversion, diffing, and synchronization between source and dev directories."""

    CONVERSION_TIMEOUT = 30
    MAX_DIFF_PREVIEW_LINES = 50

    def __init__(
        self,
        project_root: Path | None = None,
        source_dir: Path | None = None,
        dev_dir: Path | None = None,
    ) -> None:
        if project_root is None:
            # Default to current working directory if it contains notebooks, otherwise resolve from script
            cwd = Path.cwd().resolve()
            if (cwd / "docs" / "notebooks").is_dir() or (cwd / "notebooks").is_dir():
                self.project_root = cwd
            else:
                # Script is typically in .agents/skills/notebook-convert/scripts/nb_convert.py (4 levels deep)
                # or .claude/skills/notebook-convert/nb_convert.py (3 levels deep)
                candidate = Path(__file__).resolve()
                if candidate.parent.name == "scripts":
                    self.project_root = candidate.parents[4] if len(candidate.parents) > 4 else cwd
                else:
                    self.project_root = candidate.parents[3] if len(candidate.parents) > 3 else cwd
        else:
            self.project_root = Path(project_root).resolve()

        if source_dir is not None:
            self.source_dir = Path(source_dir).resolve()
        elif (self.project_root / "docs" / "notebooks").is_dir():
            self.source_dir = self.project_root / "docs" / "notebooks"
        elif (self.project_root / "notebooks").is_dir():
            self.source_dir = self.project_root / "notebooks"
        else:
            self.source_dir = self.project_root / "docs" / "notebooks"

        self.dev_dir = Path(dev_dir).resolve() if dev_dir is not None else (self.source_dir / "dev")
        self.backup_dir = self.dev_dir / ".backups"
        self.changelog_path = self.dev_dir / "NB_CHANGELOG.md"
        self.readme_path = self.dev_dir / "README.md"
        self.nbconvert_available = self._check_nbconvert_available()

    def _check_nbconvert_available(self) -> bool:
        try:
            result = subprocess.run(
                ["jupyter", "nbconvert", "--version"],
                capture_output=True,
                text=True,
                check=False,
                timeout=5,
            )
            return result.returncode == 0
        except (FileNotFoundError, subprocess.TimeoutExpired, OSError):
            return False

    def ensure_dev_dir(self) -> None:
        """Create dev directory if it does not exist, initializing README and NB_CHANGELOG."""
        if not self.dev_dir.exists():
            self.dev_dir.mkdir(parents=True, exist_ok=True)
            self._create_readme()
            self._create_changelog()
            print(f"[OK] Created dev directory: {self.dev_dir.as_posix()}")

    def _create_readme(self) -> None:
        readme_content = f"""# Development Notebooks Sandbox

This directory contains working copies of notebooks from `{self.source_dir.as_posix()}` for safe local testing and experimentation.

## Important Rules

- **Do NOT commit files from this directory** — ensure `{self.dev_dir.relative_to(self.project_root).as_posix() if self.dev_dir.is_relative_to(self.project_root) else self.dev_dir.name}/` is listed in `.gitignore`.
- Test cell modifications and output changes here first, then inspect diffs with `--sync` and merge back with `--sync --merge`.
- Clean up temporary artifacts when finished using `--cleanup --yes`.

## Standard Workflow

1. Preview candidates: `python scripts/nb_convert.py --check --notebook-name <pattern>`
2. Create working copies: `python scripts/nb_convert.py --notebook-name <pattern>` (or `--to-python` / `--to-markdown`)
3. Edit and test inside `dev/`
4. Compare changes against canonical source: `python scripts/nb_convert.py --sync --notebook-name <pattern>`
5. Merge validated `.ipynb` changes to source: `python scripts/nb_convert.py --sync --merge --merge-direction dev-to-source --backup`
6. Clean up sandbox: `python scripts/nb_convert.py --cleanup --yes`
"""
        self.readme_path.write_text(readme_content, encoding="utf-8")

    def _create_changelog(self) -> None:
        timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        changelog_content = (
            "# Notebook Conversion Changelog\n\n"
            "Tracks sandbox conversion, sync, and merge operations.\n\n"
            "---\n\n"
            f"## {timestamp} - Initial Setup\n\n"
            "- Created dev sandbox directory structure\n"
            "- Initialized README.md and NB_CHANGELOG.md\n"
        )
        self.changelog_path.write_text(changelog_content, encoding="utf-8")

    def _append_changelog(self, operation: str, files: list[str]) -> None:
        if not self.changelog_path.exists():
            self.ensure_dev_dir()
        timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        entry = f"\n## {timestamp} - {operation}\n\n" + "\n".join(f"- {fname}" for fname in files) + "\n"
        with open(self.changelog_path, "a", encoding="utf-8") as handle:
            handle.write(entry)

    def list_notebooks(self) -> list[Path]:
        """List all canonical `.ipynb` notebooks in `source_dir` (excluding checkpoints)."""
        if not self.source_dir.is_dir():
            return []
        notebooks = sorted(self.source_dir.glob("*.ipynb"))
        return [nb for nb in notebooks if ".ipynb_checkpoints" not in nb.as_posix()]

    def find_notebooks(self, pattern: str | None = None) -> list[Path]:
        """Find notebooks matching a case-insensitive substring pattern."""
        all_notebooks = self.list_notebooks()
        if not pattern:
            return all_notebooks
        pattern_lower = pattern.lower()
        return [nb for nb in all_notebooks if pattern_lower in nb.name.lower()]

    def _convert_to_python(self, notebook_path: Path, output_path: Path) -> bool:
        """Convert `.ipynb` to `.py` using `jupyter nbconvert` or built-in JSON fallback."""
        if self.nbconvert_available:
            try:
                output_without_ext = str(output_path.with_suffix(""))
                result = subprocess.run(
                    [
                        "jupyter",
                        "nbconvert",
                        "--to",
                        "python",
                        "--output",
                        output_without_ext,
                        str(notebook_path.resolve()),
                    ],
                    capture_output=True,
                    text=True,
                    check=False,
                    timeout=self.CONVERSION_TIMEOUT,
                )
                if result.returncode == 0 and output_path.is_file():
                    return True
            except Exception:
                pass

        # Fallback 1: nbconvert Python API if installed
        try:
            import nbformat  # type: ignore
            from nbconvert import PythonExporter  # type: ignore

            with open(notebook_path, "r", encoding="utf-8") as handle:
                nb_node = nbformat.read(handle, as_version=4)
            exporter = PythonExporter()
            python_code, _ = exporter.from_notebook_node(nb_node)
            output_path.write_text(python_code, encoding="utf-8")
            return True
        except Exception:
            pass

        # Fallback 2: Zero-dependency pure-Python JSON v4 converter
        try:
            python_code = convert_ipynb_json_to_python(notebook_path)
            output_path.write_text(python_code, encoding="utf-8")
            return True
        except Exception as exc:
            print(f"  [ERR] Failed to convert {notebook_path.name} to Python: {exc}", file=sys.stderr)
            return False

    def _convert_to_markdown(
        self,
        notebook_path: Path,
        output_path: Path,
        strip_outputs: bool = False,
    ) -> bool:
        """Convert `.ipynb` to `.md` using `jupyter nbconvert` or built-in JSON fallback."""
        if self.nbconvert_available:
            try:
                output_without_ext = str(output_path.with_suffix(""))
                cmd = [
                    "jupyter",
                    "nbconvert",
                    "--to",
                    "markdown",
                    "--output",
                    output_without_ext,
                ]
                if strip_outputs:
                    cmd.extend(
                        [
                            "--no-prompt",
                            "--TemplateExporter.exclude_output=True",
                            "--TemplateExporter.exclude_output_prompt=True",
                        ]
                    )
                cmd.append(str(notebook_path.resolve()))
                result = subprocess.run(
                    cmd,
                    capture_output=True,
                    text=True,
                    check=False,
                    timeout=self.CONVERSION_TIMEOUT,
                )
                if result.returncode == 0 and output_path.is_file():
                    return True
            except Exception:
                pass

        # Fallback 1: nbconvert Python API if installed
        try:
            import nbformat  # type: ignore
            from nbconvert import MarkdownExporter  # type: ignore
            from traitlets.config import Config  # type: ignore

            with open(notebook_path, "r", encoding="utf-8") as handle:
                nb_node = nbformat.read(handle, as_version=4)
            if strip_outputs:
                cfg = Config()
                cfg.TemplateExporter.exclude_output = True
                cfg.TemplateExporter.exclude_output_prompt = True
                cfg.TemplateExporter.exclude_input_prompt = True
                exporter = MarkdownExporter(config=cfg)
            else:
                exporter = MarkdownExporter()
            md_content, resources = exporter.from_notebook_node(nb_node)
            output_path.write_text(md_content, encoding="utf-8")
            if "outputs" in resources and not strip_outputs:
                images_dir = output_path.parent / f"{output_path.stem}_files"
                images_dir.mkdir(exist_ok=True)
                for filename, data in resources["outputs"].items():
                    (images_dir / filename).write_bytes(data)
            return True
        except Exception:
            pass

        # Fallback 2: Zero-dependency pure-Python JSON v4 converter
        try:
            md_content = convert_ipynb_json_to_markdown(notebook_path, strip_outputs=strip_outputs)
            output_path.write_text(md_content, encoding="utf-8")
            return True
        except Exception as exc:
            print(f"  [ERR] Failed to convert {notebook_path.name} to Markdown: {exc}", file=sys.stderr)
            return False

    def convert_notebooks(
        self,
        notebooks: list[Path],
        dry_run: bool = False,
        to_python: bool = False,
        to_markdown: bool = False,
        strip_outputs: bool = False,
    ) -> dict[str, bool]:
        """Convert or copy selected notebooks into `dev_dir`."""
        if not notebooks:
            print("[WARN] No matching notebooks to convert.")
            return {}

        if not dry_run:
            self.ensure_dev_dir()

        results: dict[str, bool] = {}
        converted_files: list[str] = []

        for notebook in notebooks:
            if to_python:
                dest_path = (self.dev_dir / notebook.stem).with_suffix(".py")
            elif to_markdown:
                dest_path = (self.dev_dir / notebook.stem).with_suffix(".md")
            else:
                dest_path = self.dev_dir / notebook.name

            mode_suffix = " (strip-outputs)" if strip_outputs else ""
            if dry_run:
                status = "EXISTS" if dest_path.exists() else "NEW"
                print(f"  [{status}] {notebook.name} -> dev/{dest_path.name}{mode_suffix}")
                results[dest_path.name] = True
                continue

            try:
                if to_python:
                    ok = self._convert_to_python(notebook, dest_path)
                elif to_markdown:
                    ok = self._convert_to_markdown(notebook, dest_path, strip_outputs=strip_outputs)
                else:
                    shutil.copy2(notebook, dest_path)
                    if strip_outputs:
                        strip_ipynb_outputs_in_place(dest_path)
                    ok = True

                if ok:
                    print(f"[OK] Converted: {notebook.name} -> dev/{dest_path.name}{mode_suffix}")
                    results[dest_path.name] = True
                    converted_files.append(dest_path.name)
                else:
                    print(f"[FAIL] Could not convert {notebook.name}")
                    results[dest_path.name] = False
            except Exception as exc:
                print(f"[FAIL] Error converting {notebook.name}: {exc}")
                results[dest_path.name] = False

        if not dry_run and converted_files:
            if to_python:
                op_label = "Converted to Python (.py)"
            elif to_markdown:
                op_label = "Converted to Markdown (.md, stripped)" if strip_outputs else "Converted to Markdown (.md)"
            else:
                op_label = "Copied to dev (.ipynb, stripped)" if strip_outputs else "Copied to dev (.ipynb)"
            self._append_changelog(op_label, converted_files)

        return results

    def detect_dev_file_formats(self, notebook_stem: str) -> list[tuple[Path, FileFormat]]:
        """Detect all matching dev files for a given notebook stem."""
        found: list[tuple[Path, FileFormat]] = []
        for fmt in FileFormat:
            candidate = self.dev_dir / f"{notebook_stem}{fmt.value}"
            if candidate.is_file():
                found.append((candidate, fmt))
        return found

    def find_sync_pairs(self, pattern: str | None = None) -> list[SyncPair]:
        """Find all `(source_ipynb, dev_file)` pairs matching `pattern`."""
        source_notebooks = self.find_notebooks(pattern)
        dev_stems: set[str] = set()
        if self.dev_dir.is_dir():
            for ext in (".ipynb", ".py", ".md"):
                for fpath in self.dev_dir.glob(f"*{ext}"):
                    if fpath.stem not in ("README", "NB_CHANGELOG"):
                        dev_stems.add(fpath.stem)

        all_stems = {nb.stem for nb in source_notebooks} | dev_stems
        if pattern:
            p_low = pattern.lower()
            all_stems = {s for s in all_stems if p_low in s.lower()}

        pairs: list[SyncPair] = []
        for stem in sorted(all_stems):
            source_ipynb = self.source_dir / f"{stem}.ipynb"
            for dev_file, fmt in self.detect_dev_file_formats(stem):
                pairs.append(
                    SyncPair(
                        notebook_stem=stem,
                        source_ipynb=source_ipynb,
                        dev_file=dev_file,
                        format=fmt,
                    )
                )
        return pairs

    def _convert_to_temp(
        self,
        notebook_path: Path,
        target_format: FileFormat,
        strip_outputs: bool = True,
    ) -> Path | None:
        temp_fd, raw_temp = tempfile.mkstemp(suffix=target_format.value)
        os.close(temp_fd)
        temp_path = Path(raw_temp)
        try:
            if target_format == FileFormat.IPYNB:
                shutil.copy2(notebook_path, temp_path)
                return temp_path
            if target_format == FileFormat.PYTHON:
                return temp_path if self._convert_to_python(notebook_path, temp_path) else None
            if target_format == FileFormat.MARKDOWN:
                return (
                    temp_path
                    if self._convert_to_markdown(notebook_path, temp_path, strip_outputs=strip_outputs)
                    else None
                )
            return None
        except Exception:
            if temp_path.exists():
                temp_path.unlink()
            return None

    def compare_files(self, file1: Path, file2: Path, from_label: str, to_label: str) -> tuple[bool, list[str]]:
        lines1 = file1.read_text(encoding="utf-8").splitlines()
        lines2 = file2.read_text(encoding="utf-8").splitlines()
        if lines1 == lines2:
            return True, []
        diff = list(
            difflib.unified_diff(
                lines1,
                lines2,
                fromfile=from_label,
                tofile=to_label,
                lineterm="",
            )
        )
        return False, diff

    def sync_notebooks(
        self,
        sync_pair: SyncPair,
        show_diff: bool = True,
        max_diff_lines: int = 50,
    ) -> dict[str, Any]:
        """Compare source `.ipynb` against `dev_file` in normalized format."""
        header = f"{sync_pair.notebook_stem}{sync_pair.format.value}"
        print(f"\n[SYNC] {header}")
        print("=" * 60)

        if not sync_pair.source_exists:
            print("  [WARN] Source notebook not found (orphaned dev file)")
            return {"stem": sync_pair.notebook_stem, "format": sync_pair.format.value, "status": "orphaned_dev"}
        if not sync_pair.dev_exists:
            print("  [WARN] Dev file not found")
            return {"stem": sync_pair.notebook_stem, "format": sync_pair.format.value, "status": "missing_dev"}

        temp_source = self._convert_to_temp(sync_pair.source_ipynb, sync_pair.format, strip_outputs=True)
        if not temp_source:
            print("  [FAIL] Failed to convert source notebook for comparison")
            return {"stem": sync_pair.notebook_stem, "format": sync_pair.format.value, "status": "error"}

        try:
            identical, diff_lines = self.compare_files(
                temp_source,
                sync_pair.dev_file,
                fromfile_label := f"source/{sync_pair.source_ipynb.name}",
                tofile_label := f"dev/{sync_pair.dev_file.name}",
            )
            if identical:
                print("  [IDENTICAL] No differences detected")
                return {
                    "stem": sync_pair.notebook_stem,
                    "format": sync_pair.format.value,
                    "status": "identical",
                    "diff_lines": 0,
                }

            print(f"  [DIFF] Files differ ({len(diff_lines)} diff lines)")
            if show_diff and diff_lines:
                print("  " + "-" * 58)
                for line in diff_lines[:max_diff_lines]:
                    print(f"  {line}")
                if len(diff_lines) > max_diff_lines:
                    print(f"  ... ({len(diff_lines) - max_diff_lines} more lines)")

            return {
                "stem": sync_pair.notebook_stem,
                "format": sync_pair.format.value,
                "status": "differ",
                "diff_lines": len(diff_lines),
            }
        finally:
            if temp_source.exists():
                temp_source.unlink()

    def determine_merge_direction(self, sync_pair: SyncPair) -> MergeDirection | None:
        if not sync_pair.source_exists or not sync_pair.dev_exists:
            return None
        source_mtime = sync_pair.source_ipynb.stat().st_mtime
        dev_mtime = sync_pair.dev_file.stat().st_mtime
        if dev_mtime > source_mtime:
            return MergeDirection.DEV_TO_SOURCE
        if source_mtime > dev_mtime:
            return MergeDirection.SOURCE_TO_DEV
        return None

    def _create_source_backup(self, source_ipynb: Path) -> Path:
        self.backup_dir.mkdir(parents=True, exist_ok=True)
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        backup_path = self.backup_dir / f"{source_ipynb.stem}.bak.{stamp}.ipynb"
        shutil.copy2(source_ipynb, backup_path)
        return backup_path

    def merge_files(
        self,
        sync_pair: SyncPair,
        direction: MergeDirection,
        dry_run: bool = False,
        force: bool = False,
        create_backup: bool = True,
    ) -> bool:
        if direction == MergeDirection.AUTO:
            detected = self.determine_merge_direction(sync_pair)
            if detected is None:
                if not force:
                    print("  [WARN] Cannot auto-detect merge direction (identical timestamps).")
                    print("         Pass --merge-direction dev-to-source or source-to-dev explicitly.")
                    return False
                direction = MergeDirection.DEV_TO_SOURCE
            else:
                direction = detected

        if direction == MergeDirection.DEV_TO_SOURCE:
            if sync_pair.format != FileFormat.IPYNB:
                print(f"  [INFO] Manual cell merge required for converted {sync_pair.format.value} file:")
                print(f"         1. Review changes in dev/{sync_pair.dev_file.name}")
                print(f"         2. Apply cell updates to {sync_pair.source_ipynb.name}")
                return False
            if dry_run:
                print(f"  [DRY-RUN] Would merge dev/{sync_pair.dev_file.name} -> {sync_pair.source_ipynb.name}")
                return True
            if create_backup and sync_pair.source_exists:
                bpath = self._create_source_backup(sync_pair.source_ipynb)
                print(f"  [BACKUP] Saved source snapshot to {bpath.relative_to(self.dev_dir).as_posix()}")
            shutil.copy2(sync_pair.dev_file, sync_pair.source_ipynb)
            print(f"  [OK] Merged dev/{sync_pair.dev_file.name} -> {sync_pair.source_ipynb.name}")
            self._append_changelog("Merged dev to source", [sync_pair.source_ipynb.name])
            return True

        if direction == MergeDirection.SOURCE_TO_DEV:
            if dry_run:
                print(f"  [DRY-RUN] Would refresh dev/{sync_pair.dev_file.name} from {sync_pair.source_ipynb.name}")
                return True
            if sync_pair.format == FileFormat.IPYNB:
                shutil.copy2(sync_pair.source_ipynb, sync_pair.dev_file)
                ok = True
            elif sync_pair.format == FileFormat.PYTHON:
                ok = self._convert_to_python(sync_pair.source_ipynb, sync_pair.dev_file)
            else:
                ok = self._convert_to_markdown(sync_pair.source_ipynb, sync_pair.dev_file, strip_outputs=True)

            if ok:
                print(f"  [OK] Refreshed dev/{sync_pair.dev_file.name} from {sync_pair.source_ipynb.name}")
                self._append_changelog("Refreshed dev from source", [sync_pair.dev_file.name])
            return ok

        return False

    def cleanup_dev_dir(self, confirm: bool = False) -> bool:
        if not self.dev_dir.exists():
            print("[INFO] Dev directory does not exist; nothing to clean up.")
            return True

        all_files = [p for p in sorted(self.dev_dir.rglob("*")) if p.is_file()]
        print(f"\n[WARN] Cleanup will delete {len(all_files)} file(s) in {self.dev_dir.as_posix()}:")
        for fpath in all_files[:8]:
            print(f"  - {fpath.relative_to(self.dev_dir).as_posix()}")
        if len(all_files) > 8:
            print(f"  ... and {len(all_files) - 8} more")

        if not confirm:
            if not sys.stdin.isatty():
                print("[ERR] Refusing interactive prompt in non-TTY shell. Pass --yes to confirm cleanup.")
                return False
            response = input("\nProceed with cleanup? (yes/no): ").strip().lower()
            if response not in ("yes", "y"):
                print("[INFO] Cleanup cancelled.")
                return False

        shutil.rmtree(self.dev_dir)
        print(f"[OK] Removed dev directory: {self.dev_dir.as_posix()}")
        return True


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Jupyter Notebook Sandbox, Format Conversion (.ipynb/.py/.md), Diff & Sync CLI.",
    )

    # Action flags (not blocking --notebook-name filter!)
    parser.add_argument("--list", action="store_true", help="List available source notebooks")
    parser.add_argument("--all", action="store_true", help="Convert all source notebooks into dev/")
    parser.add_argument(
        "--notebook-name",
        type=str,
        metavar="PATTERN",
        help="Case-insensitive substring pattern to filter notebooks (works with convert, --check, --sync, --list)",
    )
    parser.add_argument(
        "--check",
        action="store_true",
        help="Dry-run preview mode (shows what would be converted or merged without modifying disk)",
    )
    parser.add_argument("--sync", action="store_true", help="Compare dev sandbox files against canonical source notebooks")
    parser.add_argument("--cleanup", action="store_true", help="Delete the dev sandbox directory and all temporary copies")

    # Format options
    fmt_group = parser.add_mutually_exclusive_group()
    fmt_group.add_argument("--to-python", action="store_true", help="Convert notebooks to .py percent-format scripts")
    fmt_group.add_argument("--to-markdown", action="store_true", help="Convert notebooks to .md Markdown documents")

    # Modifiers & directory overrides
    parser.add_argument(
        "--strip-outputs",
        action="store_true",
        help="Strip cell outputs and execution counts (supported for both .md and .ipynb copies)",
    )
    parser.add_argument("--project-root", type=Path, help="Project root directory")
    parser.add_argument("--source-dir", type=Path, help="Override canonical notebooks directory (default: docs/notebooks)")
    parser.add_argument("--dev-dir", type=Path, help="Override sandbox directory (default: <source-dir>/dev)")
    parser.add_argument("--yes", "-y", action="store_true", help="Skip interactive confirmation prompts")
    parser.add_argument("--json", action="store_true", help="Emit machine-readable JSON output for --list or --sync")

    # Sync & merge options
    parser.add_argument("--merge", action="store_true", help="Merge differences during --sync")
    parser.add_argument(
        "--merge-direction",
        choices=["dev-to-source", "source-to-dev", "auto"],
        default="auto",
        help="Merge direction when --merge is set (default: auto-detect from mtime)",
    )
    parser.add_argument("--force-merge", action="store_true", help="Force merge even when timestamps tie")
    parser.add_argument(
        "--backup",
        action="store_true",
        default=True,
        help="Create timestamped backup in dev/.backups/ before dev-to-source merge (default: True)",
    )
    parser.add_argument("--no-backup", action="store_false", dest="backup", help="Disable backup before merge")
    parser.add_argument("--show-diff", action="store_true", default=True, help="Display unified diff during --sync")
    parser.add_argument("--max-diff-lines", type=int, default=50, help="Maximum diff lines to display (default: 50)")

    args = parser.parse_args()

    # Validate that at least one action was requested
    if not any([args.list, args.all, args.notebook_name, args.check, args.sync, args.cleanup]):
        parser.error(
            "Specify an operation: --list, --all, --notebook-name PATTERN, --check, --sync, or --cleanup"
        )

    converter = NotebookConverter(
        project_root=args.project_root,
        source_dir=args.source_dir,
        dev_dir=args.dev_dir,
    )

    # 1. LIST
    if args.list:
        notebooks = converter.find_notebooks(args.notebook_name)
        if args.json:
            print(
                json.dumps(
                    {
                        "source_dir": converter.source_dir.as_posix(),
                        "dev_dir": converter.dev_dir.as_posix(),
                        "count": len(notebooks),
                        "notebooks": [nb.name for nb in notebooks],
                    },
                    indent=2,
                )
            )
            return 0
        print(f"\nAvailable notebooks in {converter.source_dir.as_posix()}:")
        for idx, nb in enumerate(notebooks, 1):
            print(f"  {idx}. {nb.name}")
        print(f"\nTotal: {len(notebooks)} notebook(s)")
        return 0

    # 2. CLEANUP
    if args.cleanup:
        if args.check:
            all_files = [p.name for p in sorted(converter.dev_dir.rglob("*")) if p.is_file()] if converter.dev_dir.exists() else []
            print(f"[DRY-RUN] Would remove {converter.dev_dir.as_posix()} ({len(all_files)} files)")
            return 0
        ok = converter.cleanup_dev_dir(confirm=args.yes)
        return 0 if ok else 1

    # 3. SYNC & MERGE
    if args.sync:
        pairs = converter.find_sync_pairs(args.notebook_name)
        if not pairs:
            if args.json:
                print(json.dumps({"pairs": [], "error": "No sync pairs found"}, indent=2))
            else:
                print("[WARN] No sync pairs found in dev directory.")
            return 1

        sync_reports: list[dict[str, Any]] = []
        for pair in pairs:
            rep = converter.sync_notebooks(
                pair,
                show_diff=args.show_diff and not args.json,
                max_diff_lines=args.max_diff_lines,
            )
            sync_reports.append(rep)

        if args.merge:
            direction = MergeDirection(args.merge_direction)
            print("\n" + "=" * 60)
            print(f"[MERGE] Direction mode: {direction.value}")
            print("=" * 60)
            for pair, rep in zip(pairs, sync_reports):
                status = rep.get("status")
                if status == "identical":
                    print(f"  [SKIP] {pair.notebook_stem}{pair.format.value} (already identical)")
                    continue
                if status != "differ":
                    print(f"  [SKIP] {pair.notebook_stem}{pair.format.value} (status={status})")
                    continue

                recommended = converter.determine_merge_direction(pair)
                effective_dir = direction if direction != MergeDirection.AUTO else recommended
                if effective_dir is None and not args.force_merge:
                    print(
                        f"  [WARN] Cannot auto-determine merge direction for {pair.notebook_stem}; "
                        "pass --merge-direction explicitly or --force-merge."
                    )
                    continue

                dir_label = effective_dir.value if effective_dir else MergeDirection.DEV_TO_SOURCE.value
                if not args.yes and not args.check:
                    if not sys.stdin.isatty():
                        print(f"  [ERR] Non-TTY shell: pass --yes to confirm merging {pair.notebook_stem} ({dir_label}).")
                        return 1
                    ans = input(f"  Merge {pair.notebook_stem} ({dir_label})? (y/n): ").strip().lower()
                    if ans not in ("y", "yes"):
                        print("  [SKIP] User skipped merge.")
                        continue

                converter.merge_files(
                    pair,
                    direction=direction,
                    dry_run=args.check,
                    force=args.force_merge,
                    create_backup=args.backup,
                )

        if args.json:
            print(json.dumps({"pairs": sync_reports}, indent=2))
        return 0

    # 4. CHECK (Dry-Run Conversion) or CONVERT (--all / --notebook-name)
    pattern = None if args.all else args.notebook_name
    notebooks = converter.find_notebooks(pattern)
    if not notebooks:
        print(f"[WARN] No notebooks found in {converter.source_dir.as_posix()} matching pattern={pattern!r}")
        return 1

    fmt_desc = "to Python (.py)" if args.to_python else ("to Markdown (.md)" if args.to_markdown else "as .ipynb")
    action_prefix = "[DRY-RUN] Would convert" if args.check else "Converting"
    print(f"\n{action_prefix} {len(notebooks)} notebook(s) {fmt_desc}:\n")

    results = converter.convert_notebooks(
        notebooks,
        dry_run=args.check,
        to_python=args.to_python,
        to_markdown=args.to_markdown,
        strip_outputs=args.strip_outputs,
    )

    success_count = sum(1 for ok in results.values() if ok)
    total_count = len(results)
    print(f"\nSummary: {success_count}/{total_count} notebook(s) processed successfully.")
    return 0 if success_count == total_count else 1


if __name__ == "__main__":
    sys.exit(main())
