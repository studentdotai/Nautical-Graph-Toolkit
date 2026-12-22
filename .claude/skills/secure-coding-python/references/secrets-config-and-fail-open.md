<!-- Agent-Skills-VN original work, 2026-11-28. -->

# Secrets, Configuration & Fail-Open Defaults

## Table of Contents

1. [Loading Secrets](#1-loading-secrets)
2. [Keeping Secrets Out of Logs, Errors and Output](#2-keeping-secrets-out-of-logs-errors-and-output)
3. [Fail-Open Patterns](#3-fail-open-patterns)
4. [Debug Features and Insecure Defaults](#4-debug-features-and-insecure-defaults)
5. [Network Exposure of Local Services](#5-network-exposure-of-local-services)
6. [Checklist](#6-checklist)

---

## 1. Loading Secrets

```python
from pydantic import SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict

class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", env_prefix="APP_", extra="forbid")
    api_token: SecretStr                  # required: startup fails if missing
    index_dir: str = "./data/index"

settings = Settings()
client = make_client(token=settings.api_token.get_secret_value())   # unwrap only at the point of use
```

- `SecretStr` prints as `**********` in `repr`, logs and tracebacks.
- Secrets come from the environment, a secrets manager or the OS keyring (`keyring`). Never from source code, notebooks, CLI arguments (visible in `ps`) or committed config files.
- `.env` is git-ignored and has a committed `.env.example` with placeholder values only.

---

## 2. Keeping Secrets Out of Logs, Errors and Output

- Never log `os.environ`, full request headers, raw provider responses or full config objects.
- Redact at the logging layer with a `logging.Filter` that masks known secret patterns and `Authorization` headers.
- Exception messages often include URLs with signed query strings or credentials. Strip query strings before logging URLs.
- Notebook outputs and saved artifacts (`.ipynb`, pickled configs, exported indexes) are a common leak path. Clear outputs before committing.

---

## 3. Fail-Open Patterns

A control that turns itself off when something goes wrong is not a control.

```python
# FAIL-OPEN (WRONG): a missing secret silently disables verification
secret = os.getenv("WEBHOOK_SECRET", "")
if secret and not verify(sig, body, secret):
    reject()

# FAIL-OPEN (WRONG): any error grants access
try:
    allowed = acl.check(user, doc)
except Exception:
    allowed = True

# FAIL-CLOSED (RIGHT)
secret = os.environ["WEBHOOK_SECRET"]      # KeyError at startup if missing
try:
    allowed = acl.check(user, doc)
except Exception:
    log.exception("ACL check failed")
    allowed = False
```

Look for:
- `os.getenv("X", "<default secret>")` or an empty-string default for a key that gates a check.
- `except Exception: pass` (or `return True`) around authorization, signature or validation code.
- Feature flags such as `VERIFY_SSL=false` or `AUTH_DISABLED=1` that production can inherit.
- `verify=False` in `requests` or `httpx` calls.

---

## 4. Debug Features and Insecure Defaults

| Pattern | Risk | Fix |
|---|---|---|
| `DEBUG=True` / verbose tracebacks returned to callers | Leaks paths, config and secrets | Off by default; enable only via an explicit local setting |
| Default credentials (`admin/admin`, `root/Milvus`) | Anyone on the network can log in | Require credentials at first start; rotate defaults |
| Debug endpoints, `pdb`/`breakpoint()` left in code | Code execution or hangs | Remove; fail CI on `breakpoint(` |
| `0o777` permissions or world-readable data dirs | Other local users read or alter data | `0o700`/`0o600` |
| Telemetry or "phone home" on by default | Document metadata leaves the machine | Off by default for local or offline tools |

---

## 5. Network Exposure of Local Services

Local model and vector services are often unauthenticated. Bind them to loopback, or put an authenticating proxy in front:

| Service | Default | Hardening |
|---|---|---|
| Ollama | Listens on `127.0.0.1:11434`, no authentication | Keep `OLLAMA_HOST` on loopback. In Docker, publish as `-p 127.0.0.1:11434:11434`; plain `-p 11434:11434` exposes it on all interfaces. |
| Milvus standalone | Authorization off by default; default `root` user | Enable `common.security.authorizationEnabled`, change the root password, publish `19530` on `127.0.0.1` only. Milvus Lite (a local file) has no network listener. |
| Jupyter, Gradio, Streamlit dev servers | Often token-protected but bindable to `0.0.0.0` | Bind to `127.0.0.1`; never disable the token |

Defaults change between versions. Check the running service with `ss -ltnp` (Linux) or `lsof -iTCP -sTCP:LISTEN` (macOS).

---

## 6. Checklist

- [ ] Secrets load through typed settings (`SecretStr`), fail at startup when missing, and never appear in logs or repr.
- [ ] No security check is skipped when a secret, flag or dependency is missing or errors out.
- [ ] No `verify=False`, `DEBUG=True` or default credentials in code paths that production can reach.
- [ ] Local model and vector services listen on loopback or require authentication.
