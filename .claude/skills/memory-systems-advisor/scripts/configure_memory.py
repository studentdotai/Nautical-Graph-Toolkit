#!/usr/bin/env python3
"""Cross-platform Agent Memory Diagnostics & Configuration Generator (`configure_memory.py`).

Inspects local host capabilities (OS/WSL2, Ollama daemon & models, Milvus port
19530, Honcho port 8000, CLI binaries) and scaffolds production-ready memory
configurations for:
  - MemSearch (Milvus Lite or Milvus Server, ONNX CPU or Ollama `embeddinggemma-2:740m-q8_0`)
  - Honcho (Hosted Cloud `api.honcho.dev` or Self-Hosted Docker Compose stack)
  - Dual-Layer Hybrid (MemSearch technical RAG + Honcho Theory-of-Mind user modeling)

Runs identically on Windows, macOS, and Linux using Python 3.10+ stdlib only.

Usage examples:
  # Run environment diagnostics and get a tailored stack recommendation
  python .agents/skills/memory-systems-advisor/scripts/configure_memory.py --diagnose

  # Scaffold MemSearch with Milvus Lite and Ollama embeddinggemma-2:740m-q8_0
  python .agents/skills/memory-systems-advisor/scripts/configure_memory.py \
    --stack memsearch-lite --embedding ollama --output-dir .

  # Scaffold MemSearch with Milvus Server (Docker) and ONNX CPU embeddings
  python .agents/skills/memory-systems-advisor/scripts/configure_memory.py \
    --stack memsearch-server --embedding onnx --output-dir .

  # Scaffold Dual-Layer Hybrid (MemSearch + Honcho) configuration
  python .agents/skills/memory-systems-advisor/scripts/configure_memory.py \
    --stack hybrid --embedding ollama --output-dir .
"""

from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
import os
import platform
import re
import shlex
import shutil
import socket
import subprocess
import sys
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

DEFAULT_OLLAMA_MODEL = "embeddinggemma-2:740m-q8_0"


def is_port_open(host: str, port: int, timeout: float = 0.6) -> bool:
    """Return True if a TCP connection to host:port succeeds within timeout."""
    try:
        with socket.create_connection((host, port), timeout=timeout):
            return True
    except OSError:
        return False


def fetch_ollama_models(base_url: str = "http://127.0.0.1:11434") -> list[str]:
    """Query local Ollama /api/tags endpoint and return installed model names."""
    url = f"{base_url.rstrip('/')}/api/tags"
    try:
        req = urllib.request.Request(url, method="GET")
        with urllib.request.urlopen(req, timeout=1.2) as resp:
            data = json.loads(resp.read().decode("utf-8"))
            models = data.get("models", [])
            return [str(m.get("name", "")) for m in models if m.get("name")]
    except (OSError, urllib.error.URLError, ValueError):
        return []


def _git_toplevel(path: Path) -> str:
    """Return the git top-level directory containing `path`, or '' when not in a repo."""
    try:
        out = subprocess.run(
            ["git", "-C", str(path), "rev-parse", "--show-toplevel"],
            capture_output=True, text=True, timeout=5, check=False,
        )
    except (OSError, subprocess.SubprocessError):
        return ""
    return out.stdout.strip() if out.returncode == 0 else ""


def _plugin_derive_script() -> Path | None:
    """Locate the memsearch Claude Code plugin's derive-collection.sh (newest cached version)."""
    base = Path.home() / ".claude" / "plugins" / "cache" / "memsearch-plugins" / "memsearch"
    candidates = sorted(base.glob("*/scripts/derive-collection.sh")) if base.is_dir() else []
    return candidates[-1] if candidates else None


def derive_collection_name(project_dir: str | Path) -> str:
    """Return the per-project memsearch collection name: ``ms_<basename>_<sha256(path)[:8]>``.

    Mirrors the memsearch plugin's ``scripts/derive-collection.sh`` (the hooks pass this
    name via ``--default-collection``). The plugin hooks resolve the project to its git
    top-level first, so we do the same. The hash covers the absolute path, so the name is
    machine/path specific: a clone in another directory gets a different collection.
    Prefers the plugin script when installed; falls back to an equivalent port.
    """
    start = Path(project_dir).expanduser()
    root = _git_toplevel(start) or str(start)
    script = _plugin_derive_script()
    if script is not None and shutil.which("bash"):
        try:
            out = subprocess.run(
                ["bash", str(script), root], capture_output=True, text=True, timeout=10, check=False,
            )
            name = out.stdout.strip()
            if out.returncode == 0 and name.startswith("ms_"):
                return name
        except (OSError, subprocess.SubprocessError):
            pass
    resolved = os.path.realpath(root)
    if os.name == "nt":
        resolved = resolved.replace("\\", "/")
    base = os.path.basename(resolved.rstrip("/"))
    sanitized = re.sub(r"[^a-z0-9]", "_", base.lower())
    sanitized = re.sub(r"_+", "_", sanitized)
    sanitized = re.sub(r"^_", "", sanitized)
    sanitized = re.sub(r"_$", "", sanitized)
    sanitized = sanitized[:40]
    digest = hashlib.sha256(resolved.encode("utf-8")).hexdigest()[:8]
    return f"ms_{sanitized}_{digest}"


def _run_memsearch(args: list[str], cwd: Path | None = None, timeout: int = 120) -> tuple[int, str]:
    """Run the memsearch CLI (cwd matters: it reads ./.memsearch.toml). Returns (rc, output)."""
    exe = shutil.which("memsearch")
    if not exe:
        return 127, "memsearch not found on PATH"
    try:
        out = subprocess.run(
            [exe, *args], cwd=str(cwd) if cwd else None,
            capture_output=True, text=True, timeout=timeout, check=False,
        )
    except (OSError, subprocess.SubprocessError) as exc:
        return 1, str(exc)
    return out.returncode, (out.stdout + out.stderr).strip()


def global_setup_commands(
    embedding_provider: str,
    embedding_model: str,
    batch_size: int,
    with_maintenance: bool = False,
    milvus_uri: str = "",
) -> list[list[str]]:
    """Commands that make memsearch resolve the chosen embedding provider.

    memsearch ignores ``embedding.provider|model`` and ``milvus.uri|token`` in the project
    ``.memsearch.toml`` (only a short allowlist is honored there), so they must be set in the
    GLOBAL ``~/.memsearch/config.toml`` via ``memsearch config set``. The CLI must also be
    installed globally with the matching extra, because the plugin's ``uvx`` fallback only
    installs ``memsearch[onnx]``.
    """
    cmds: list[list[str]] = [
        ["uv", "tool", "install", f"memsearch[{embedding_provider}]"],
        ["memsearch", "config", "set", "embedding.provider", embedding_provider],
    ]
    # Always set the model, even to "" (provider default): the key is GLOBAL, so a stale model from a previous
    # provider (e.g. an Ollama model left under provider=onnx) would otherwise break every project.
    cmds.append(["memsearch", "config", "set", "embedding.model", embedding_model])
    cmds.append(["memsearch", "config", "set", "embedding.batch_size", str(batch_size)])
    if milvus_uri and milvus_uri != "~/.memsearch/milvus.db":
        cmds.append(["memsearch", "config", "set", "milvus.uri", milvus_uri])
    if with_maintenance:
        for task, hours in (("project_review", "12"), ("user_profile", "24")):
            base = f"plugins.claude-code.{task}"
            cmds.append(["memsearch", "config", "set", f"{base}.enabled", "true"])
            cmds.append(["memsearch", "config", "set", f"{base}.min_interval_hours", hours])
    return cmds


def current_global_embedding() -> dict[str, str]:
    """Return the provider/model currently set in the GLOBAL ~/.memsearch/config.toml ({} when unset/unavailable)."""
    rc, out = _run_memsearch(["config", "list", "--global", "-j"])
    if rc != 0:
        return {}
    try:
        emb = json.loads(out).get("embedding", {})
    except ValueError:
        return {}
    return {k: str(v) for k, v in emb.items() if k in {"provider", "model"} and v}


def provider_switch_warning(requested_provider: str) -> str:
    """Non-empty message when the global provider is already set to something else (affects ALL projects)."""
    cur = current_global_embedding().get("provider", "")
    if cur and cur != requested_provider:
        return (
            f"global embedding.provider is already '{cur}' and you asked for '{requested_provider}'. This setting is shared by EVERY "
            f"project: each existing ms_* collection was built with '{cur}' vectors and must be re-indexed "
            f"(memsearch reset -c <collection> --yes; memsearch index ... -c <collection>) after switching."
        )
    return ""


def apply_global_embedding(
    embedding_provider: str,
    embedding_model: str,
    batch_size: int,
    with_maintenance: bool = False,
    dry_run: bool = False,
    milvus_uri: str = "",
    allow_provider_switch: bool = False,
) -> list[str]:
    """Run (or, with dry_run, print) the global setup commands. Writes OUTSIDE the repo.

    Refuses to change an already-set GLOBAL provider unless `allow_provider_switch` (other projects depend on it).
    """
    report: list[str] = []
    warn = provider_switch_warning(embedding_provider)
    if warn:
        if not allow_provider_switch:
            return [f"[BLOCKED] {warn} Re-run with --allow-provider-switch to proceed."]
        report.append(f"[WARNING] {warn}")
    for cmd in global_setup_commands(
        embedding_provider, embedding_model, batch_size, with_maintenance, milvus_uri
    ):
        shown = shlex.join(cmd)
        if dry_run:
            report.append(f"[DRY-RUN] {shown}")
            continue
        if cmd[0] == "uv" and not shutil.which("uv"):
            report.append(f"[FAILED] {shown} (uv not found: install https://docs.astral.sh/uv/)")
            break
        if cmd[0] == "memsearch":
            rc, out = _run_memsearch(cmd[1:])
        else:
            try:
                p = subprocess.run(cmd, capture_output=True, text=True, timeout=600, check=False)
                rc, out = p.returncode, (p.stdout + p.stderr).strip()
            except (OSError, subprocess.SubprocessError) as exc:
                rc, out = 1, str(exc)
        report.append(f"[{'OK' if rc == 0 else 'FAILED'}] {shown}" + ("" if rc == 0 else f"\n    {out[-300:]}"))
        if rc != 0:
            break
    return report


def verify_memsearch(
    project_dir: Path,
    embedding_provider: str | None,
    embedding_model: str,
) -> list[dict[str, Any]]:
    """Check memsearch RESOLVES the expected provider/model/collection for `project_dir`.

    Runs from `project_dir` because memsearch reads ``./.memsearch.toml`` relative to the cwd.
    Never passes silently: a missing CLI yields a failed check, not a skipped one.
    """
    checks: list[dict[str, Any]] = []
    rc, out = _run_memsearch(["config", "get", "embedding"], cwd=project_dir)
    if rc != 0:
        return [{"name": "memsearch resolves embedding config", "passed": False, "detail": out[-200:]}]
    got_provider = re.search(r"'provider':\s*'([^']*)'", out)
    got_model = re.search(r"'model':\s*'([^']*)'", out)
    gp = got_provider.group(1) if got_provider else "?"
    gm = got_model.group(1) if got_model else "?"
    if embedding_provider is None:
        # Provider not specified: only catch the silent default (an unset provider resolves to openai).
        ok_p, ok_m = gp != "openai", True
        expect = "any provider except the silent 'openai' default (pass --embedding to pin one)"
    else:
        ok_p = gp == embedding_provider
        ok_m = (not embedding_model) or gm == embedding_model
        expect = f"provider={embedding_provider}" + (f" model={embedding_model!r}" if embedding_model else "")
    checks.append({
        "name": "memsearch resolves expected embedding provider/model",
        "passed": ok_p and ok_m,
        "detail": f"resolved provider={gp} model={gm!r}; expected {expect}"
                  + ("" if ok_p and ok_m else " -> run: memsearch config set embedding.provider/model (GLOBAL; the project .memsearch.toml ignores them)"),
    })
    expected = derive_collection_name(project_dir)
    rc, out = _run_memsearch(
        ["config", "get", "milvus.collection", "--default-collection", expected], cwd=project_dir
    )
    got = out.strip().splitlines()[-1].strip() if rc == 0 and out.strip() else out[-200:]
    checks.append({
        "name": "memsearch resolves per-project collection (no shared/pinned name)",
        "passed": rc == 0 and got == expected,
        "detail": f"resolved collection={got!r}; expected {expected!r}"
                  + ("" if got == expected else " -> remove `collection = ...` from .memsearch.toml"),
    })
    return checks


def detect_environment() -> dict[str, Any]:
    """Inspect OS, WSL status, CLI binaries, and local memory service ports."""
    sys_name = platform.system().lower()
    release = platform.release().lower()
    is_wsl = "microsoft" in release or "wsl" in release
    is_native_windows = sys_name == "windows" and not is_wsl

    ollama_up = is_port_open("127.0.0.1", 11434)
    ollama_models = fetch_ollama_models() if ollama_up else []
    has_gemma_embed = any(DEFAULT_OLLAMA_MODEL in m or "embeddinggemma" in m for m in ollama_models)

    milvus_server_up = is_port_open("127.0.0.1", 19530)
    honcho_local_up = is_port_open("127.0.0.1", 8000)

    binaries = {
        "uv": shutil.which("uv") is not None,
        "memsearch": shutil.which("memsearch") is not None,
        "ollama": shutil.which("ollama") is not None,
        "docker": shutil.which("docker") is not None,
    }

    # Formulate deterministic recommendations
    if is_native_windows:
        rec_coding_backend = (
            "memsearch-server (Native Windows detected: Milvus Server on Docker port 19530 "
            "or Zilliz Cloud is recommended over Milvus Lite POSIX file locks)"
        )
    else:
        rec_coding_backend = "memsearch-lite (~/.memsearch/milvus.db embedded zero-daemon index)"

    if ollama_up or binaries["ollama"]:
        rec_embedding = f"ollama ({DEFAULT_OLLAMA_MODEL} for local GPU/Metal q8_0 precision)"
    else:
        rec_embedding = "onnx (gpahal/bge-m3-onnx-int8 CPU-only zero-daemon default)"

    return {
        "os": sys_name,
        "is_wsl": is_wsl,
        "is_native_windows": is_native_windows,
        "binaries": binaries,
        "services": {
            "ollama_11434": ollama_up,
            "ollama_models": ollama_models,
            "has_embeddinggemma_2": has_gemma_embed,
            "milvus_server_19530": milvus_server_up,
            "honcho_api_8000": honcho_local_up,
        },
        "recommendations": {
            "coding_agent_stack": rec_coding_backend,
            "embedding_provider": rec_embedding,
            "assistant_harness_stack": "honcho-cloud (https://api.honcho.dev) or honcho-selfhosted (Docker pgvector + redis + deriver)",
        },
    }


def render_memsearch_toml(
    milvus_uri: str = "",
    milvus_token: str = "",
    embedding_provider: str = "onnx",
    embedding_model: str = "",
    with_maintenance: bool = True,
) -> str:
    """Render the PROJECT-level ``.memsearch.toml`` (portable, safe to commit).

    memsearch only honors a short allowlist of keys in the project file:
    ``embedding.batch_size``, ``chunking.*``, ``indexing.*``, ``watch.debounce_ms`` and
    ``milvus.collection``. Everything else is silently dropped, so this file deliberately
    contains NONE of: ``embedding.provider|model``, ``milvus.uri|token``, ``[reranker]`` or
    ``[plugins.*]`` (set those globally via ``memsearch config set``; see
    ``global_setup_commands``). ``milvus.collection`` is also omitted on purpose: an explicit
    value beats the plugin hooks' per-project ``--default-collection ms_<name>_<hash>`` and
    would pool every project into one collection.

    The leading arguments are accepted (and ignored) so older callers keep working.
    """
    batch_size = 16 if embedding_provider == "ollama" else 32
    return f"""# Generated by memory-systems-advisor (configure_memory.py)
# Canonical source of truth: MEMORY.md and .memsearch/memory/*.md
#
# PROJECT-level config. memsearch only honors these keys here; anything else is ignored.
# GLOBAL settings (embedding provider/model, Milvus uri/token, maintenance plugins) live in
# ~/.memsearch/config.toml and are set with `memsearch config set ...`.
# Do NOT set milvus.collection here: the plugin derives ms_<name>_<hash> per project.

[embedding]
batch_size = {batch_size}

[chunking]
max_chunk_size = 1500
overlap_lines = 2

[indexing]
ignore_files = [".gitignore", ".cursorignore"]
exclude = [
  "dist/**",
  "build/**",
  "node_modules/**",
  ".venv/**",
  "__pycache__/**",
  "scrumban-docs/specs/archive/**",
  "scrumban-docs/specs/changes/**",
  "docs/specs/archive/**",
  "docs/specs/changes/**",
]

[watch]
debounce_ms = 1500
"""


def render_project_md() -> str:
    today = dt.date.today().isoformat()
    return f"""# Project Semantic Memory & Current State (`PROJECT.md`)

> Maintained automatically by **MemSearch Advanced Memory Maintenance** (`project_review`). Edit directly or allow the post-session maintenance job to refresh milestones and risks.

- **Last Updated**: {today}

## 1. Active Feature Threads & Milestones
- Initialized project memory.

## 2. Key Architecture Invariants & Decisions
- See also `MEMORY.md` for durable team rules and ADRs.

## 3. Pending Technical Debt & Known Risks
- Monitor daily logs in `.memsearch/memory/` for recurring stack traces.

## 4. Immediate Next Steps
- Continue planned development tasks.
"""


def render_user_md() -> str:
    today = dt.date.today().isoformat()
    return f"""# User Working Style & Developer Profile (`USER.md`)

> Maintained automatically by **MemSearch Advanced Memory Maintenance** (`user_profile`). Captures developer-specific working habits, library choices, and communication styles.

- **Last Updated**: {today}

## 1. Stack & Tool Preferences
- Preferred languages and toolchains.

## 2. Code Review & Architecture Patterns
- Preferred coding conventions (e.g., deep modules, strict TDD, typed contracts).

## 3. Communication & Tone Style
- Preferred conciseness (e.g., concise code diffs, minimal boilerplate explanations).
"""


def render_memory_md() -> str:
    today = dt.date.today().isoformat()
    return f"""# Project Architectural & Operational Memory (`MEMORY.md`)

> Canonical source of truth indexed by **MemSearch**. Edit this file directly to update durable architectural invariants, conventions, and verified runbooks.

## 1. Architecture & Stack Invariants
- **Last Initialized**: {today}
- Document core module boundaries, database migration rules, and authentication contracts here.

## 2. Recurring Debugging & Build Runbooks
- Record non-obvious build flags, environment quirks, and root-cause fixes here.
"""


def render_honcho_mcp_json(workspace_id: str, api_url: str) -> str:
    payload = {
        "mcpServers": {
            "honcho": {
                "command": "npx",
                "args": ["-y", "@honcho-ai/mcp-server"],
                "env": {
                    "HONCHO_API_KEY": "hch-replace-with-your-key",
                    "HONCHO_WORKSPACE_ID": workspace_id,
                    "HONCHO_API_URL": api_url,
                },
            }
        }
    }
    return json.dumps(payload, indent=2) + "\n"


def write_artifact(path: Path, content: str, force: bool, dry_run: bool) -> str:
    if path.exists() and not force:
        return f"[SKIP] {path.as_posix()} (already exists; pass --force to overwrite)"
    if dry_run:
        return f"[DRY-RUN] Would write {path.as_posix()} ({len(content)} bytes)"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(content, encoding="utf-8")
    return f"[WRITE] {path.as_posix()}"


def run_verify(project_dir: Path, provider: str | None, model: str) -> int:
    """Print memsearch resolution checks for `project_dir`; return 0 when all pass."""
    checks = verify_memsearch(project_dir, provider, model)
    for c in checks:
        print(f"[{'PASS' if c['passed'] else 'FAIL'}] {c['name']}: {c['detail']}")
    return 0 if all(c["passed"] for c in checks) else 1


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Diagnose environment and scaffold MemSearch / Honcho agent memory configurations."
    )
    parser.add_argument(
        "--diagnose",
        action="store_true",
        help="Run host and port diagnostics for MemSearch (Milvus/Ollama) and Honcho",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        help="Emit diagnostic report as JSON",
    )
    parser.add_argument(
        "--stack",
        choices=["memsearch-lite", "memsearch-server", "honcho-cloud", "honcho-selfhosted", "hybrid"],
        help="Memory stack architecture to scaffold into --output-dir",
    )
    parser.add_argument(
        "--embedding",
        choices=["onnx", "ollama", "openai", "google", "voyage"],
        default=None,
        help="MemSearch embedding provider (default: onnx when scaffolding; use ollama for embeddinggemma-2:740m-q8_0). "
             "With --verify and no value, only the silent 'openai' fallback is flagged.",
    )
    parser.add_argument(
        "--embedding-model",
        default="",
        help=f"Explicit embedding model override (defaults to '{DEFAULT_OLLAMA_MODEL}' when --embedding=ollama)",
    )
    parser.add_argument(
        "--milvus-uri",
        default="",
        help="Override Milvus URI (defaults to ~/.memsearch/milvus.db for lite or http://localhost:19530 for server)",
    )
    parser.add_argument(
        "--honcho-workspace",
        default="personal-agent-workspace",
        help="Honcho workspace ID for generated MCP config (default: personal-agent-workspace)",
    )
    parser.add_argument(
        "--output-dir",
        default=".",
        help="Target workspace directory for generated configuration files (default: current directory)",
    )
    parser.add_argument(
        "--with-maintenance",
        action="store_true",
        default=True,
        help="Include MemSearch Advanced Memory Maintenance configuration for PROJECT.md and USER.md (default: True)",
    )
    parser.add_argument(
        "--no-maintenance",
        dest="with_maintenance",
        action="store_false",
        help="Disable MemSearch Advanced Memory Maintenance configuration",
    )
    parser.add_argument("--force", action="store_true", help="Overwrite existing config files")
    parser.add_argument("--dry-run", action="store_true", help="Print planned file writes without modifying disk")
    parser.add_argument(
        "--apply-global",
        action="store_true",
        help="ALSO install memsearch[<embedding>] with uv and run `memsearch config set` for the embedding "
             "provider/model. Writes OUTSIDE the repo (~/.local/bin, ~/.memsearch/config.toml). Off by default; "
             "without it the exact commands are printed.",
    )
    parser.add_argument(
        "--allow-provider-switch",
        action="store_true",
        help="With --apply-global: allow changing an already-set GLOBAL embedding provider (every project's existing "
             "collection must then be re-indexed)",
    )
    parser.add_argument(
        "--global-maintenance",
        action="store_true",
        help="With --apply-global: also enable the PROJECT.md / USER.md maintenance plugins GLOBALLY "
             "(plugins.claude-code.project_review|user_profile). Affects every project.",
    )
    parser.add_argument(
        "--collection",
        action="store_true",
        help="Print ONLY the per-project memsearch collection name for --output-dir and exit (for scripts/quick-commands)",
    )
    parser.add_argument(
        "--verify",
        action="store_true",
        help="Check memsearch RESOLVES the chosen provider/model and a per-project collection for --output-dir",
    )
    args = parser.parse_args()

    if args.collection:
        print(derive_collection_name(Path(args.output_dir).resolve()))
        return 0

    embedding_explicit = args.embedding
    args.embedding = args.embedding or "onnx"
    diag = detect_environment()

    if args.verify and not args.stack:
        emb_model = args.embedding_model or (DEFAULT_OLLAMA_MODEL if embedding_explicit == "ollama" else "")
        return run_verify(Path(args.output_dir).resolve(), embedding_explicit, emb_model)

    if args.diagnose or not args.stack:
        if args.json:
            print(json.dumps(diag, indent=2))
        else:
            print("=== Agent Memory Environment Diagnostics ===")
            print(f"OS Platform         : {diag['os']} (WSL2={diag['is_wsl']}, NativeWindows={diag['is_native_windows']})")
            print(f"CLI Binaries Found  : {', '.join(k for k, v in diag['binaries'].items() if v) or 'none'}")
            svc = diag["services"]
            print(f"Ollama (127.0.0.1:11434) : {'UP' if svc['ollama_11434'] else 'DOWN'}")
            if svc["ollama_11434"]:
                print(f"  Installed Models       : {', '.join(svc['ollama_models']) or 'none'}")
                print(f"  embeddinggemma-2 Ready : {'YES' if svc['has_embeddinggemma_2'] else f'NO (run: ollama pull {DEFAULT_OLLAMA_MODEL})'}")
            print(f"Milvus (127.0.0.1:19530) : {'UP' if svc['milvus_server_19530'] else 'DOWN'}")
            print(f"Honcho (127.0.0.1:8000)  : {'UP' if svc['honcho_api_8000'] else 'DOWN'}")
            gcfg = Path.home() / ".memsearch" / "config.toml"
            print(f"memsearch global config  : {gcfg.as_posix()} ({'present' if gcfg.is_file() else 'ABSENT: provider falls back to openai'})")
            if diag["binaries"]["memsearch"]:
                _rc, _out = _run_memsearch(["config", "get", "embedding"], cwd=Path(args.output_dir).resolve())
                print(f"memsearch resolved       : {_out.splitlines()[-1] if _out else 'n/a'}")
            print(f"Project collection       : {derive_collection_name(Path(args.output_dir).resolve())}")
            print("\n=== Recommended Architecture ===")
            print(f"Coding Agent Stack  : {diag['recommendations']['coding_agent_stack']}")
            print(f"Embedding Provider  : {diag['recommendations']['embedding_provider']}")
            print(f"Assistant Stack     : {diag['recommendations']['assistant_harness_stack']}")
        if not args.stack:
            return 0

    out_dir = Path(args.output_dir).resolve()
    skill_root = Path(__file__).resolve().parent.parent
    compose_asset = skill_root / "assets" / "docker-compose-memory-stacks.yml"
    actions: list[str] = []

    needs_memsearch = args.stack in {"memsearch-lite", "memsearch-server", "hybrid"}
    needs_honcho = args.stack in {"honcho-cloud", "honcho-selfhosted", "hybrid"}

    if needs_memsearch:
        default_uri = (
            "http://localhost:19530"
            if args.stack == "memsearch-server" or (args.stack == "hybrid" and diag["is_native_windows"])
            else "~/.memsearch/milvus.db"
        )
        milvus_uri = args.milvus_uri or default_uri
        emb_model = args.embedding_model or (DEFAULT_OLLAMA_MODEL if args.embedding == "ollama" else "")

        toml_text = render_memsearch_toml(
            milvus_uri=milvus_uri,
            milvus_token="",
            embedding_provider=args.embedding,
            embedding_model=emb_model,
            with_maintenance=args.with_maintenance,
        )
        actions.append(write_artifact(out_dir / ".memsearch.toml", toml_text, args.force, args.dry_run))
        actions.append(write_artifact(out_dir / "MEMORY.md", render_memory_md(), False, args.dry_run))

        today_log = out_dir / ".memsearch" / "memory" / f"{dt.date.today().isoformat()}.md"
        actions.append(
            write_artifact(
                today_log,
                f"# Session Memory Log ({dt.date.today().isoformat()})\n\n- Initialized MemSearch workspace.\n",
                False,
                args.dry_run,
            )
        )

        if args.with_maintenance:
            actions.append(write_artifact(out_dir / ".memsearch" / "PROJECT.md", render_project_md(), False, args.dry_run))
            actions.append(write_artifact(out_dir / ".memsearch" / "USER.md", render_user_md(), False, args.dry_run))

    if needs_honcho:
        api_url = "http://localhost:8000" if args.stack == "honcho-selfhosted" else "https://api.honcho.dev"
        mcp_text = render_honcho_mcp_json(args.honcho_workspace, api_url)
        actions.append(write_artifact(out_dir / "mcp_honcho_config.json", mcp_text, args.force, args.dry_run))

    if args.stack in {"memsearch-server", "honcho-selfhosted", "hybrid"} and compose_asset.is_file():
        actions.append(
            write_artifact(
                out_dir / "docker-compose.memory.yml",
                compose_asset.read_text(encoding="utf-8"),
                args.force,
                args.dry_run,
            )
        )

    print(f"\nScaffolded stack '{args.stack}' in {out_dir.as_posix()}:")
    for act in actions:
        print(f"  {act}")

    rc = 0
    if needs_memsearch:
        batch = 16 if args.embedding == "ollama" else 32
        print("\nGLOBAL memsearch setup (the project .memsearch.toml cannot carry the provider):")
        print("  Requires memsearch installed GLOBALLY with the matching extra; the plugin's uvx fallback only has [onnx].")
        if args.apply_global:
            for line in apply_global_embedding(
                args.embedding, emb_model, batch, args.global_maintenance, args.dry_run, milvus_uri,
                args.allow_provider_switch,
            ):
                print(f"  {line}")
        else:
            _w = provider_switch_warning(args.embedding)
            if _w:
                print(f"  [WARNING] {_w}")
            for cmd in global_setup_commands(args.embedding, emb_model, batch, args.global_maintenance, milvus_uri):
                print(f"  {shlex.join(cmd)}")
            print("  (re-run with --apply-global to execute these; add --global-maintenance to enable PROJECT.md/USER.md plugins)")
        print(f"\nPer-project collection (do NOT pin in .memsearch.toml): {derive_collection_name(out_dir)}")
        print("  Manual runs must pass it: memsearch index <paths> -c <collection>")
        if args.verify and not args.dry_run:
            rc = run_verify(out_dir, args.embedding, emb_model)
    return rc


if __name__ == "__main__":
    sys.exit(main())
