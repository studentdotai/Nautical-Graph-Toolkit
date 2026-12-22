---
name: secure-coding-python
description: >-
  Hardens framework-neutral Python: subprocess calls, unsafe deserialization, XML and
  archive parsing, path containment, temp files, ReDoS, parser limits and isolation for
  untrusted documents, SSRF in URL inputs, secrets and fail-open defaults. Use when writing
  or reviewing Python CLIs, pipelines, workers or libraries that touch untrusted files,
  paths, URLs or subprocesses. Do not use for Django/DRF code (use
  web-appsec-django-angular) or prompt and retrieval risks (use llm-rag-security).
---

# Secure Coding: Python (`secure-coding-python`)

> Sections of the references adapt Sentry and K-Dense material; see [NOTICE.md](NOTICE.md).

> [!IMPORTANT]
> **Critical Security Rules:**
> 1. **Never Deserialize Untrusted Bytes with a Native Serializer**: `pickle`, `dill`, `shelve`, `marshal`, `joblib.load` and `yaml.load` (without `SafeLoader`) execute code. Use `json` or `yaml.safe_load` plus a schema, and `safetensors` for model weights.
> 2. **Contain Every Path After Resolving It**: Resolve user-influenced paths and check `target.is_relative_to(root)`. Never use string `startswith`, and never trust archive member names: pass `filter="data"` to `tarfile.extractall` and count real bytes when unzipping.
> 3. **Converters Are Not Sandboxes**: Never hand a user-supplied string or URL straight to a document converter (Docling's `convert()` downloads URLs). Validate the input, set size, page and time limits, keep remote fetching and plugins off, and run hostile input in an isolated subprocess.
> 4. **Fail Closed**: A missing secret, a raised exception or a disabled flag must never skip a security check. No `verify=False`, no `except Exception: return True`, no empty-string secret defaults.

## When to Use & Scope Boundaries

| Scenario | Use This Skill? | Defer To |
| :--- | :--- | :--- |
| Python CLI, batch pipeline, worker or library that reads untrusted files, paths, URLs or archives | **Yes** | — |
| Hardening document ingestion (PDF, HTML, Office) with Docling, MarkItDown, `pypdf` or similar | **Yes** | — |
| Replacing `pickle`/`yaml.load`/`shell=True`, fixing path traversal, Zip Slip, XXE or ReDoS | **Yes** | — |
| Loading secrets, removing fail-open checks, binding local services to loopback | **Yes** | — |
| Django settings, DRF permissions, ORM injection, Angular sanitization | No | `web-appsec-django-angular` |
| SAST setup, dependency CVE audits, GitHub Actions hardening | No | `devsecops-and-code-auditing` |
| Prompt injection in retrieved text, model output handling, retrieval access filters, model weight loading | No | `llm-rag-security` |
| System-wide trust boundaries and `SECURITY_MODEL.md` | No | `security-threat-modeling` |

---

## Core Workflow

### Phase 1: Map Untrusted Inputs to Dangerous Sinks
1. **List the entry points**: CLI arguments, watched folders, uploaded files, URLs, queue messages, environment and config files written by others.
2. **Find the sinks** with the grep patterns in [dangerous-apis-and-deserialization.md](references/dangerous-apis-and-deserialization.md) and [files-archives-xml-and-paths.md](references/files-archives-xml-and-paths.md):
   ```bash
   rg -n "pickle|joblib\.load|yaml\.load\(|shell=True|os\.system|eval\(|exec\(" --glob "*.py"
   rg -n "extractall|ZipFile|tarfile|etree|minidom|requests\.get|urlopen|convert\(" --glob "*.py"
   ```
3. **Trace each hit from source to sink.** Report it only if attacker-influenced data reaches it with no guard on the way. Constants, test fixtures and paths that are validated upstream are not findings.

### Phase 2: Apply the Safe Pattern for Each Sink

| Sink | Vulnerable pattern | Hardened pattern |
| :--- | :--- | :--- |
| **Deserialization** | `pickle.loads(data)`, `yaml.load(s)` | `json.loads` + pydantic model; `yaml.safe_load` |
| **Shell** | `subprocess.run(f"tool {name}", shell=True)` | `subprocess.run(["tool", "--", name], timeout=60, check=True)` |
| **Paths** | `open(base + "/" + name)`, `str(p).startswith(base)` | `resolve_inside(root, name)` with `is_relative_to` |
| **Archives** | `tar.extractall(dest)`, `zf.extractall(dest)` | `extractall(dest, filter="data")`; streaming unzip with byte and member caps |
| **XML** | `xml.etree.ElementTree.parse(untrusted)` | `defusedxml.ElementTree.parse` |
| **Regex** | `re.compile(user_pattern)` | Substring search, `re2`, or length cap and timeout |
| **URLs** | `requests.get(user_url)`, `converter.convert(user_url)` | Scheme allowlist, IP checks on every redirect, timeouts, byte cap, then pass bytes |

### Phase 3: Bound and Isolate Document Parsing
1. **Narrow the input**: accept a validated `Path` or bytes, list `allowed_formats`, reject symlinks and non-regular files.
2. **Set limits**: `max_file_size`, `max_num_pages`, `document_timeout` (Docling), Pillow `MAX_IMAGE_PIXELS`, and decompressed-byte caps.
3. **Keep egress off**: `enable_remote_services=False`, `allow_external_plugins=False`, and HTML `fetch_images`, `enable_remote_fetch` and `enable_local_fetch` all `False`.
4. **Isolate hostile input**: a child process with `rlimit` or cgroup limits and a timeout, `python -I`, no secrets in `env`, ideally `--network none`. Full recipe: [parser-isolation-and-resource-limits.md](references/parser-isolation-and-resource-limits.md).

### Phase 4: Secrets, Defaults and Local Services
1. Load secrets with `pydantic-settings` `SecretStr`, failing at startup when they are missing. Redact them from logs.
2. Remove fail-open branches and debug defaults; see [secrets-config-and-fail-open.md](references/secrets-config-and-fail-open.md).
3. Confirm Ollama, Milvus, Jupyter and similar services listen on `127.0.0.1` or require authentication (`ss -ltnp`).

### Phase 5: Lock Fixes In with Negative Tests
Write a failing test per fix using the project's own test runner. Examples: a `../` path is rejected, a zip bomb stops at the cap, a pickle payload is never loaded, a URL resolving to `169.254.169.254` is refused, a missing secret stops startup.

---

## Reference Library (Progressive Disclosure)

| Resource | Path | Read When... |
| :--- | :--- | :--- |
| **Dangerous APIs & Deserialization** | [references/dangerous-apis-and-deserialization.md](references/dangerous-apis-and-deserialization.md) | Triaging `pickle`, `yaml`, `eval`, `subprocess`, ReDoS, weak randomness or hashing; deciding what to flag vs. what needs context. |
| **Files, Archives, XML & Paths** | [references/files-archives-xml-and-paths.md](references/files-archives-xml-and-paths.md) | Fixing path traversal, Zip Slip, tar extraction, decompression bombs, symlink and FIFO inputs, XXE, temp files or permissions. |
| **Parser Isolation & Resource Limits** | [references/parser-isolation-and-resource-limits.md](references/parser-isolation-and-resource-limits.md) | Hardening Docling or other converters, accepting URLs, setting size/page/time limits, or sandboxing a parser in a subprocess. |
| **Secrets, Config & Fail-Open Defaults** | [references/secrets-config-and-fail-open.md](references/secrets-config-and-fail-open.md) | Loading secrets, redacting logs, removing fail-open checks or debug defaults, binding local model and vector services. |
| **Scrumban Stack Overlay** | [references/scrumban-overlay.md](references/scrumban-overlay.md) | Applying framework-neutral Python/CLI PRD touchpoints, DoR/DoD gates, verification commands, and fresh-auditor checklists inside `agile-scrum-kanban` workflows. |

---

## Common Gotchas & Anti-Patterns

1. **`startswith` Containment Checks**: `str(target).startswith(str(base))` accepts `/data/uploads2/...` for base `/data/uploads`. Use `Path.is_relative_to` after `resolve()`.
2. **Trusting Archive Headers**: `ZipInfo.file_size` is written by whoever made the archive. Count bytes as you write them, or a 10 KB file can expand to gigabytes.
3. **Bare `tarfile.extractall()` on Python 3.12–3.13**: It extracts absolute paths, `..` members and outside-pointing links with only a `DeprecationWarning`. Pass `filter="data"`.
4. **Passing Strings to Converters**: Docling's `convert()` treats a string as a path or a URL and downloads URLs, following redirects with no timeout. Pass a validated `Path` or a `DocumentStream`.
5. **Blocklists Instead of Structure**: Rejecting `..`, `%2e%2e` or "bad" regex characters misses encodings. Resolve and contain paths; parse and validate data; avoid user-supplied regex entirely.
6. **Defaults That Disable Checks**: `os.getenv("SECRET", "")` with `if secret and ...` turns verification off whenever the variable is missing.

---

## Verification & Completion Checklist

- [ ] Zero `pickle`/`dill`/`shelve`/`marshal`/`joblib.load`/unsafe `yaml.load` calls on data that is not fully trusted.
- [ ] Zero `shell=True` or `os.system` calls with interpolated input; every `subprocess` call has a `timeout`.
- [ ] Every user-influenced path is resolved and checked with `is_relative_to`; every tar extraction passes `filter="data"`; ZIP extraction caps real bytes and members.
- [ ] Untrusted XML uses `defusedxml` or a locked-down `lxml` parser.
- [ ] Document conversion sets size, page and time limits, keeps remote fetch, remote services and plugins off, and never receives a raw user string or URL.
- [ ] Secrets load via `SecretStr`, fail closed when missing, and never reach logs; local services listen on loopback or require authentication.
- [ ] Each fix has a negative test that failed before the fix and passes after, run with the project's own test command.
