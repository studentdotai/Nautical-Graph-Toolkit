<!-- Adapted by Agent-Skills-VN, 2026-11-28. Sections 1, 3, 5, 6 and 7 adapt Sentry security-review `references/file-security.md` (Apache-2.0); the path-containment and ZIP-extraction code was rewritten to fix flaws in the original (see ../NOTICE.md). Sections 2 and 4 are Agent-Skills-VN's own work. -->

# Files, Archives, XML & Paths

## Table of Contents

1. [Path Containment](#1-path-containment)
2. [Tar Extraction (`tarfile` filters)](#2-tar-extraction-tarfile-filters)
3. [ZIP Extraction and Decompression Bombs](#3-zip-extraction-and-decompression-bombs)
4. [Symlinks, Special Files and TOCTOU](#4-symlinks-special-files-and-toctou)
5. [XML External Entities (XXE) and Billion Laughs](#5-xml-external-entities-xxe-and-billion-laughs)
6. [Temporary Files and Permissions](#6-temporary-files-and-permissions)
7. [Grep Patterns and Checklist](#7-grep-patterns-and-checklist)

---

## 1. Path Containment

```python
from pathlib import Path

def resolve_inside(root: Path, untrusted: str) -> Path:
    """Return root/untrusted resolved, or raise if it escapes root."""
    base = root.resolve(strict=True)
    target = (base / untrusted).resolve()
    if not target.is_relative_to(base):          # Python 3.9+
        raise ValueError(f"path escapes {base}: {untrusted!r}")
    return target
```

- Do **not** use `str(target).startswith(str(base))`. `/data/uploads2/x` passes for base `/data/uploads`.
- `os.path.join(base, "/etc/passwd")` and `base / "/etc/passwd"` both discard `base`. `resolve` plus `is_relative_to` catches this.
- Do not rely on blocklists of `..`, `%2e%2e` or `~`. Encodings vary; containment after resolution is the check that holds.
- Prefer indirect references: store files under generated names (`uuid4().hex`) and map IDs to paths in your own index.

---

## 2. Tar Extraction (`tarfile` filters)

`tarfile.extractall()` without a filter trusts member names, links and permissions. On Python 3.12–3.13 it only emits a `DeprecationWarning`; Python 3.14 changes the default to filtering. Always pass a filter:

```python
import tarfile

with tarfile.open(archive_path) as tar:
    tar.extractall(dest_dir, filter="data")   # rejects absolute paths, "..", links outside dest, devices; strips setuid
```

- `filter="data"` is available on Python 3.12+ and on security releases of 3.8–3.11 (check `hasattr(tarfile, "data_filter")`).
- The filter does not limit size. Combine it with the byte and member limits in section 3, applied to `tar.getmembers()` before extraction, and count bytes while writing.

---

## 3. ZIP Extraction and Decompression Bombs

`ZipInfo.file_size` comes from the archive's own headers, so an attacker controls it. Count real bytes as they are written:

```python
import zipfile
from pathlib import Path

MAX_MEMBERS = 1_000
MAX_TOTAL_BYTES = 200 * 1024 * 1024
MAX_MEMBER_BYTES = 50 * 1024 * 1024

def safe_unzip(zip_path: Path, dest: Path) -> list[Path]:
    dest = dest.resolve()
    written_total = 0
    out: list[Path] = []
    with zipfile.ZipFile(zip_path) as zf:
        members = zf.infolist()
        if len(members) > MAX_MEMBERS:
            raise ValueError("too many archive members")
        for info in members:
            target = (dest / info.filename).resolve()
            if not target.is_relative_to(dest):
                raise ValueError(f"path escapes archive root: {info.filename!r}")
            if info.is_dir():
                target.mkdir(parents=True, exist_ok=True)
                continue
            target.parent.mkdir(parents=True, exist_ok=True)
            written = 0
            with zf.open(info) as src, open(target, "xb") as dst:
                while chunk := src.read(64 * 1024):
                    written += len(chunk)
                    written_total += len(chunk)
                    if written > MAX_MEMBER_BYTES or written_total > MAX_TOTAL_BYTES:
                        raise ValueError("archive exceeds size limit")
                    dst.write(chunk)
            out.append(target)
    return out
```

- Mode `"xb"` refuses to overwrite an existing file. An archive can list the same name twice.
- Nested archives: cap the depth (for example 2) and apply the same limits at each level.
- On failure, delete the partial extraction directory (`shutil.rmtree`).
- Prefer not extracting at all: read members in memory with `zf.open()` and the same byte counting.

---

## 4. Symlinks, Special Files and TOCTOU

Before opening a user-named file:

```python
import os
import stat

st = os.lstat(path)                       # does not follow symlinks
if stat.S_ISLNK(st.st_mode):
    raise ValueError("symlinks not accepted")
if not stat.S_ISREG(st.st_mode):
    raise ValueError("not a regular file")   # rejects FIFOs, devices, sockets, directories
if st.st_size > MAX_BYTES:
    raise ValueError("file too large")
```

- A FIFO or `/dev/zero` passed as an "input file" hangs or exhausts a parser.
- Check-then-open has a race window. Where it matters, open with `os.open(path, os.O_RDONLY | os.O_NOFOLLOW)` and run `os.fstat` on the descriptor.

---

## 5. XML External Entities (XXE) and Billion Laughs

```python
# SAFE: defusedxml blocks external entities, DTD retrieval and entity expansion bombs
import defusedxml.ElementTree as ET
tree = ET.parse(untrusted_path)

# lxml: disable entity resolution, network access and DTD loading explicitly
from lxml import etree
parser = etree.XMLParser(resolve_entities=False, no_network=True, load_dtd=False, huge_tree=False)
tree = etree.parse(untrusted_path, parser)
```

- `xml.etree.ElementTree`, `xml.dom.minidom` and `xml.sax` from the standard library are not hardened against entity-expansion attacks. Use `defusedxml` for untrusted input.
- Office files (`.docx`, `.xlsx`, `.pptx`), SVG, EPUB and XBRL are XML inside ZIP. Both section 3 and this section apply.

---

## 6. Temporary Files and Permissions

```python
import tempfile

with tempfile.TemporaryDirectory(prefix="ingest-") as tmp:   # mode 0700, removed on exit
    work = Path(tmp) / "input.pdf"
```

- Never build fixed names such as `/tmp/app_temp.txt`. Others can predict or pre-create them.
- `tempfile.mkstemp()` / `NamedTemporaryFile()` create files with mode `0600`.
- Sensitive outputs such as indexes, caches and exports: `os.chmod(path, 0o600)`. Directories: `0o700` or `0o750`. Never `0o777`.

---

## 7. Grep Patterns and Checklist

```bash
rg -n "extractall\(|extract\(" --glob "*.py"                       # tar/zip extraction
rg -n "startswith\(str\(|startswith\(os\.path" --glob "*.py"       # weak containment checks
rg -n "xml\.etree|minidom|xml\.sax|lxml\.etree" --glob "*.py"      # XML parsers
rg -n "/tmp/|chmod\(.*0o?7[0-7]7" --glob "*.py"                     # fixed temp paths, world-writable modes
```

- [ ] Every user-influenced path is resolved and checked with `is_relative_to`.
- [ ] Every `tarfile.extractall` passes `filter="data"`.
- [ ] ZIP and tar extraction count real bytes and members against limits.
- [ ] Inputs are regular files, not symlinks, FIFOs or devices.
- [ ] Untrusted XML is parsed with `defusedxml` or a locked-down `lxml` parser.
- [ ] Temporary files come from `tempfile`; sensitive outputs are `0600`.
