<!-- Adapted by Agent-Skills-VN, 2026-11-28. Section 1 and the checklists in sections 3 and 4 adapt K-Dense `markitdown/references/security.md` (MIT, Copyright (c) 2025 K-Dense Inc.); see ../NOTICE.md. The Docling notes (section 2) were checked against the docling 2.64.1 source; the rest is Agent-Skills-VN's own work. -->

# Parser Isolation & Resource Limits

Document converters (Docling, MarkItDown, `pypdf`, `pdfminer.six`, `python-docx`, `BeautifulSoup`, Pillow) are not sandboxes. They run with your process's privileges and parse complex, attacker-controlled formats.

## Table of Contents

1. [Threat Model for Converters](#1-threat-model-for-converters)
2. [Docling: Security-Relevant Options](#2-docling-security-relevant-options)
3. [URL Inputs and SSRF](#3-url-inputs-and-ssrf)
4. [Size, Page, Time and Memory Limits](#4-size-page-time-and-memory-limits)
5. [Running the Parser in an Isolated Subprocess](#5-running-the-parser-in-an-isolated-subprocess)
6. [Plugins and Parser Supply Chain](#6-plugins-and-parser-supply-chain)

---

## 1. Threat Model for Converters

Treat these as untrusted unless their origin is established: paths, filenames and URIs from users or agents; uploaded PDFs, Office files, HTML, archives and images; HTTP responses and redirects; installed plugins.

| Impact | Typical cause |
|---|---|
| Local file read | User-supplied path or `file:` URI; HTML `<img src="file:///...">` with local fetch on |
| SSRF / cloud metadata access | User-supplied URL passed to the converter; remote image fetching in HTML |
| Memory or CPU exhaustion | Decompression bombs, huge page counts, giant images, pathological tables |
| Code execution | Parser CVEs in native libraries; plugins (arbitrary Python via entry points) |
| Data leaving the machine | Remote OCR, vision or description services enabled in the pipeline |

---

## 2. Docling: Security-Relevant Options

Verified against `docling` 2.64.1. Option names change between releases, so confirm them with `inspect.signature(...)` or the model fields of your installed version.

| Option | Where | Default | Guidance |
|---|---|---|---|
| `source` type | `DocumentConverter.convert(source, ...)` | Path, str **or URL** | A string URL is downloaded with `requests`, following redirects, with no timeout. Never pass a user-supplied string straight through; accept a validated `Path` or a `DocumentStream` you built from bytes you fetched yourself (section 3). |
| `max_file_size`, `max_num_pages`, `page_range` | `convert(...)` keyword args | Unlimited | Always set them for untrusted input. |
| `allowed_formats` | `DocumentConverter(allowed_formats=[...])` | All formats | List only the formats you ingest (for example `[InputFormat.PDF, InputFormat.HTML]`). |
| `document_timeout` | `PdfPipelineOptions` | `None` | Set a per-document limit in seconds. |
| `enable_remote_services` | `PdfPipelineOptions` | `False` | Keep `False`. When `True`, document content can be sent to remote APIs (for example picture description). |
| `allow_external_plugins` | `PdfPipelineOptions` | `False` | Keep `False` unless a reviewed, pinned plugin is required. |
| `fetch_images`, `enable_remote_fetch`, `enable_local_fetch` | `HTMLBackendOptions` | all `False` | Keep all three `False` for untrusted HTML. Remote fetch means SSRF; local fetch lets `<img src="file:///...">` read local files. |
| `artifacts_path` | `PdfPipelineOptions` | `None` (download models) | Pre-fetch models and point here for offline runs, so ingestion never downloads at runtime. |

```python
from docling.datamodel.base_models import InputFormat
from docling.datamodel.pipeline_options import PdfPipelineOptions
from docling.document_converter import DocumentConverter, PdfFormatOption

opts = PdfPipelineOptions(document_timeout=120)   # remote services and plugins stay at their False defaults
converter = DocumentConverter(
    allowed_formats=[InputFormat.PDF, InputFormat.HTML],
    format_options={InputFormat.PDF: PdfFormatOption(pipeline_options=opts)},
)
result = converter.convert(
    safe_path,                       # a Path checked with resolve_inside(), never a raw string from input
    max_file_size=50 * 1024 * 1024,
    max_num_pages=500,
)
```

---

## 3. URL Inputs and SSRF

Do not pass a user-controlled URL to any converter. Download it yourself with an application-controlled fetcher, then pass bytes:

- Allow only `https` (and `http` only if you must). Reject embedded credentials (`user:pass@host`).
- Resolve DNS and reject loopback, private, link-local (`169.254.0.0/16`, including cloud metadata), multicast, reserved and unspecified addresses, for both IPv4 and IPv6 (`ipaddress.ip_address(...).is_global`).
- Disable automatic redirects and re-validate every hop; cap the redirect count.
- Connect to the IP you validated (or route through a filtering proxy). Checking first and connecting later is open to DNS rebinding.
- Set connect and read timeouts. Enforce a streaming byte limit regardless of `Content-Length`.
- Allowlist response MIME types. Keep TLS verification on.
- Do not inherit proxy settings from the environment unless that is deliberate (`requests.Session(); s.trust_env = False`).

---

## 4. Size, Page, Time and Memory Limits

Apply limits outside the parser, because a parser bug can ignore its own options:

- [ ] Maximum input bytes, checked with `os.stat` before opening.
- [ ] Maximum pages, archive members, nesting depth and total decompressed bytes.
- [ ] Per-document wall-clock timeout.
- [ ] Memory ceiling for the worker process.
- [ ] Output size cap (generated Markdown, extracted images, data URIs).
- [ ] Pillow: keep `Image.MAX_IMAGE_PIXELS` at its default (about 89 megapixels), or lower it. Never set it to `None` for untrusted images.

---

## 5. Running the Parser in an Isolated Subprocess

For untrusted documents, run conversion in a child process that can be killed and has hard limits:

```python
import resource
import subprocess
import sys

def _limits() -> None:                    # runs in the child before exec (POSIX only)
    resource.setrlimit(resource.RLIMIT_AS, (4 * 1024**3, 4 * 1024**3))   # 4 GiB address space
    resource.setrlimit(resource.RLIMIT_CPU, (300, 300))                  # 5 min CPU
    resource.setrlimit(resource.RLIMIT_FSIZE, (512 * 1024**2,) * 2)      # 512 MiB per written file

proc = subprocess.run(
    [sys.executable, "-I", "-m", "myapp.convert_one", str(in_path), str(out_path)],
    preexec_fn=_limits, timeout=600, capture_output=True, check=False,
    env={"PATH": "/usr/bin:/bin", "HF_HUB_OFFLINE": "1"},   # no secrets, no network model downloads
)
```

- `RLIMIT_AS` can break libraries that reserve large virtual memory (some GPU/ML stacks). Measure, then set it. In containers, prefer cgroup limits (`docker run --memory --cpus --pids-limit`).
- `-I` (isolated mode) ignores `PYTHON*` variables and the user site directory, so a planted module in the working directory is not imported.
- For the strongest isolation, run the worker in a container with `--network none`, a read-only root filesystem and only the input and output directories mounted.

---

## 6. Plugins and Parser Supply Chain

- Plugins are arbitrary Python loaded through entry points, with the process's full access. Keep plugin loading off by default; pin and review any plugin you enable.
- Pin parser packages in the lockfile and rebuild when a parser advisory is published. PDF, image and Office parsers have regular CVEs.
- Test a corpus of representative and hostile documents (huge pages, zip bombs, malformed PDFs) after every parser upgrade.
