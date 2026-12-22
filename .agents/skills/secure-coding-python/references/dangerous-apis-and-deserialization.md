<!-- Adapted by Agent-Skills-VN, 2026-11-28. Sections 1, 2 and 6 adapt Sentry security-review `references/deserialization.md` and `languages/python.md` (Apache-2.0); see ../NOTICE.md for the changes. Sections 3–5 are Agent-Skills-VN's own work. -->

# Dangerous Python APIs & Deserialization

## Table of Contents

1. [Always Flag vs. Check Context](#1-always-flag-vs-check-context)
2. [Unsafe Deserialization and Safe Replacements](#2-unsafe-deserialization-and-safe-replacements)
3. [Subprocess and Shell Execution](#3-subprocess-and-shell-execution)
4. [Regular Expression Denial of Service (ReDoS)](#4-regular-expression-denial-of-service-redos)
5. [Randomness, Hashing and Comparisons](#5-randomness-hashing-and-comparisons)
6. [Grep Patterns](#6-grep-patterns)

---

## 1. Always Flag vs. Check Context

**Always flag** (Critical when any input is not a compile-time constant):

```python
pickle.load(f) / pickle.loads(b) / cPickle / dill.loads(b)
shelve.open(path)                      # pickle underneath
marshal.loads(b)
joblib.load(path)                      # pickle underneath
yaml.load(s)                           # without Loader=yaml.SafeLoader
yaml.load(s, Loader=yaml.FullLoader)   # still unsafe
yaml.unsafe_load(s)
eval(s) / exec(s) / compile(s, "<x>", "exec")
__import__(name) / importlib.import_module(name)   # name from input
os.system(cmd) / os.popen(cmd)
subprocess.*(cmd, shell=True)          # cmd built from input
```

**Check context** (flag only when the value is attacker-influenced; trace it first):

```python
requests.get(url) / httpx.get(url) / urllib.request.urlopen(url)   # SSRF
open(path) / Path(path).read_bytes() / shutil.copy(src, dst)       # traversal
os.path.join(base, user_part)          # absolute user_part replaces base
hashlib.md5(x) / hashlib.sha1(x)       # fine for cache keys, not for passwords or signatures
random.random() / random.choice()      # fine for sampling, not for tokens
re.compile(user_pattern)               # ReDoS, see section 4
```

**Do not flag**: `json.loads`, `yaml.safe_load`, `subprocess.run([...])` with a list of arguments and no shell, `hashlib.sha256(usedforsecurity=False)` for content hashes, `secrets.*`.

---

## 2. Unsafe Deserialization and Safe Replacements

Native serializers rebuild arbitrary objects, and building the object runs code. Never feed them bytes from a file, a network peer, a cache or a queue you do not fully control.

| Unsafe | Safe replacement |
|---|---|
| `pickle` / `dill` / `shelve` for data exchange | `json` + a schema (`pydantic` model or `jsonschema`) |
| `yaml.load` | `yaml.safe_load` |
| `joblib.load` / `pickle` for ML models | `safetensors`, ONNX, or the framework's weights-only loader (see `llm-rag-security`) |
| `marshal` | Never for external data |
| Pickled cache values (Redis, disk) | JSON values; or sign them with HMAC and verify before loading |

```python
# SAFE: parse, then validate into a typed model
import json
from pydantic import BaseModel, ConfigDict

class ChunkMeta(BaseModel):
    model_config = ConfigDict(extra="forbid")
    source_id: str
    page: int

meta = ChunkMeta.model_validate(json.loads(raw_bytes))
```

When a signed format is unavoidable, compare signatures with `hmac.compare_digest`, never `==`.

---

## 3. Subprocess and Shell Execution

```python
import subprocess

# VULNERABLE: the filename is interpreted by a shell
subprocess.run(f"pdftotext {filename} out.txt", shell=True)

# SAFE: argument list, no shell, "--" ends option parsing, bounded runtime
subprocess.run(
    ["pdftotext", "--", str(path), str(out_path)],
    check=True, timeout=60, capture_output=True,
)
```

- A filename starting with `-` is read as an option. Pass `--`, or prefix the path as `./name`.
- Always set `timeout=`. A hung child process holds a worker forever.
- Do not pass `env=os.environ` plus secrets to tools that do not need them. Build a minimal `env` dict.
- `shlex.quote` is a last resort for code that must use a shell. Prefer the argument list.

---

## 4. Regular Expression Denial of Service (ReDoS)

Python's `re` backtracks. Nested quantifiers such as `(a+)+`, `(\w+\s?)*` or `(.*a){n}` can take exponential time on crafted input.

- Never compile patterns that come from users. Use plain substring search (`in`, `str.find`) instead.
- Bound input length before matching (`text[:100_000]`).
- For patterns you must accept, use the `re2` (`google-re2`) package, which runs in linear time. Or run the match in a subprocess with a timeout.
- Python 3.11+ supports possessive quantifiers and atomic groups (`a++`, `(?>...)`), which remove backtracking from hot patterns.

---

## 5. Randomness, Hashing and Comparisons

| Need | Use | Not |
|---|---|---|
| Tokens, IDs, nonces | `secrets.token_urlsafe(32)`, `uuid.uuid4()` | `random.*` |
| Password storage | `argon2-cffi` (Argon2id), or `hashlib.scrypt` | `md5`, `sha1`, bare `sha256` |
| Integrity check of a known file | `hashlib.sha256` compared with `hmac.compare_digest` | `==` on secrets |
| Content hash / dedupe key | `hashlib.sha256(..., usedforsecurity=False)` | — |

---

## 6. Grep Patterns

```bash
rg -n "pickle\.loads?|cPickle|dill\.loads?|shelve\.open|marshal\.loads?|joblib\.load" --glob "*.py"
rg -n "yaml\.(load|unsafe_load)\(" --glob "*.py" | rg -v "SafeLoader|safe_load"
rg -n "\beval\(|\bexec\(|compile\(.*exec|__import__\(" --glob "*.py"
rg -n "shell\s*=\s*True|os\.system\(|os\.popen\(" --glob "*.py"
rg -n "re\.compile\(.*(request|input|arg|param|query)" --glob "*.py"
rg -n "random\.(random|randint|choice)" --glob "*.py"
```
