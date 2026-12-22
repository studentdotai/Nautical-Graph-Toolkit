<!-- Agent-Skills-VN original work, 2026-11-28. Tool details checked against hypothesis 6.170, atheris 3.1.0 and mutmut 3.8.1. Trail of Bits property-based-testing, atheris and mutation-testing skills (CC BY-SA 4.0) were used only as review checklists; no text was copied. -->

# Fuzzing & Mutation Testing

Example-based tests check the cases you thought of. Use the tools below to find the inputs you did not think of (fuzzing, property-based testing) and the assertions you forgot to write (mutation testing).

## Table of Contents

1. [Choosing the Tool](#1-choosing-the-tool)
2. [Property-Based Tests for Parsers and Validators (Hypothesis)](#2-property-based-tests-for-parsers-and-validators-hypothesis)
3. [Coverage-Guided Fuzzing (Atheris)](#3-coverage-guided-fuzzing-atheris)
4. [Mutation Testing (mutmut)](#4-mutation-testing-mutmut)
5. [Running Them in CI](#5-running-them-in-ci)
6. [Triage: Wrong Property or Real Bug?](#6-triage-wrong-property-or-real-bug)

---

## 1. Choosing the Tool

| Question | Tool | Runs |
|---|---|---|
| Does this function keep its invariants for *any* valid input (round-trip, sum preserved, never escapes root)? | Hypothesis | Every test run (seconds) |
| Can hostile bytes crash, hang or exhaust memory in this parser or decoder? | Atheris (or Hypothesis `st.binary()` as a cheap first pass) | Scheduled campaigns (minutes to hours) |
| Would my tests notice if this code were subtly wrong? | mutmut | Before release, or on changed files |

Fuzz the code that reads untrusted data first: file and document parsers, chunkers, URL and path validators, config loaders, deserializers, anything behind `secure-coding-python` rules.

---

## 2. Property-Based Tests for Parsers and Validators (Hypothesis)

```python
import tempfile
from pathlib import Path

from hypothesis import given, settings, strategies as st

from myapp.paths import resolve_inside          # the function under test
from myapp.chunking import chunk_text

# A real directory, created once per test session. resolve_inside() resolves the root
# with strict=True, and Hypothesis rejects function-scoped fixtures such as tmp_path.
ROOT = Path(tempfile.mkdtemp(prefix="prop-root-"))

@given(st.text())
def test_resolve_inside_never_escapes_root(name: str):
    try:
        result = resolve_inside(ROOT, name)
    except ValueError:
        return                                   # rejecting is always allowed
    assert result.is_relative_to(ROOT.resolve())

# For a chunker without overlap or whitespace stripping. With overlap, assert coverage
# instead (every character of text appears in some chunk, in order).
@given(text=st.text(max_size=20_000), size=st.integers(min_value=50, max_value=2_000))
def test_chunking_loses_no_text_and_respects_size(text: str, size: int):
    chunks = chunk_text(text, max_chars=size)
    assert "".join(chunks) == text               # nothing dropped or duplicated
    assert all(len(c) <= size for c in chunks)

@settings(max_examples=500, deadline=1_000)      # milliseconds per example
@given(st.binary(max_size=64_000))
def test_metadata_parser_rejects_garbage_cleanly(data: bytes):
    try:
        parse_metadata(data)
    except InvalidMetadata:                      # the documented error is fine
        pass                                     # any other exception, or a hang past deadline, fails
```

Properties worth writing:

- **Never-escapes / never-exceeds**: output path stays under root; output size stays under the cap.
- **Round-trip**: `decode(encode(x)) == x`, `parse(render(doc)) == doc`.
- **Conservation**: no text, money or records created or lost (`"".join(chunks) == text`).
- **Only documented failures**: invalid input raises your error type, never `KeyError`, `IndexError` or `RecursionError`.
- **Idempotence**: `normalize(normalize(x)) == normalize(x)`.

Hypothesis saves failing examples in `.hypothesis/` and replays them on the next run. Commit a minimal regression test with `@example(...)` for each real bug it finds.

---

## 3. Coverage-Guided Fuzzing (Atheris)

Atheris is libFuzzer for Python: it mutates inputs to reach new code paths. Wheels exist for CPython 3.11–3.13 (`atheris` 3.x).

```python
# fuzz/fuzz_metadata.py
import sys
import atheris

with atheris.instrument_imports():               # instrument the code under test for coverage
    from myapp.metadata import parse_metadata, InvalidMetadata

def TestOneInput(data: bytes) -> None:
    try:
        parse_metadata(data)
    except InvalidMetadata:
        pass                                     # expected rejection; anything else is a finding

atheris.Setup(sys.argv, TestOneInput)
atheris.Fuzz()
```

```bash
mkdir -p fuzz/corpus && cp tests/fixtures/*.json fuzz/corpus/    # seed with real samples
python fuzz/fuzz_metadata.py fuzz/corpus -max_total_time=600 -rss_limit_mb=2048 -timeout=10
python fuzz/fuzz_metadata.py crash-<hash>                         # reproduce a finding
```

- Use `atheris.FuzzedDataProvider(data)` when the target needs structured arguments (`fdp.ConsumeUnicodeNoSurrogates(64)`, `fdp.ConsumeIntInRange(0, 10)`).
- `-timeout` turns hangs into findings and `-rss_limit_mb` does the same for memory blow-ups. Both matter for parsers of untrusted documents.
- Keep harnesses deterministic: no network, no wall clock, no global state carried between inputs.
- Every crash becomes a normal unit test with the crashing input as a fixture, then gets fixed.
- For C-extension-heavy parsers, Atheris can also run under AddressSanitizer. Use this when you suspect memory corruption in native code.

---

## 4. Mutation Testing (mutmut)

mutmut changes your code (flips `<` to `<=`, `and` to `or`, deletes a line, replaces a constant) and re-runs the tests. A mutant that **survives** marks behaviour no test checks.

```toml
# pyproject.toml
[tool.mutmut]
source_paths = ["src/myapp/security/", "src/myapp/ingestion/"]   # older 3.x releases: paths_to_mutate
pytest_add_cli_args_test_selection = ["tests/"]
```

```bash
uv run mutmut run            # results are kept in mutants/; delete it to start over
uv run mutmut results        # lists surviving mutants
uv run mutmut show <name>    # diff of one mutant
uv run mutmut browse         # interactive: pick a survivor, write a test, press r to retest
```

- Start with security-critical modules (path checks, size limits, access filters, signature checks). A surviving mutant there often means a missing negative test, for example nothing fails if `>` becomes `>=` in a size limit.
- **Equivalent mutants** (changes that do not alter behaviour) cannot be killed. Mark them in code with a `# pragma: no mutate` comment, with a reason.
- Do not chase 100% killed. Aim to kill every mutant in the guards that enforce security and money rules.

---

## 5. Running Them in CI

| Check | When | Budget |
|---|---|---|
| Hypothesis tests | Every PR, as normal tests | Default settings; a `ci` profile with more examples on `main` |
| Atheris campaigns | Nightly or weekly, plus on parser changes | 10–60 min per harness; keep and cache the corpus |
| mutmut | Weekly, or on PRs limited to changed security modules | Minutes to hours depending on suite speed |

```python
# conftest.py
from hypothesis import settings
settings.register_profile("ci", max_examples=1_000)
settings.register_profile("dev", max_examples=100)
settings.load_profile("dev")        # select in CI with: pytest --hypothesis-profile=ci
```

---

## 6. Triage: Wrong Property or Real Bug?

When Hypothesis shrinks a counterexample or Atheris reports a crash:

1. Reproduce it as a plain test with the exact input.
2. Ask whether the input is **valid** under the function's contract. If not, the generator or harness is too broad: narrow the strategy, or make the function reject it explicitly (rejecting cleanly is usually the right fix for untrusted input).
3. If the input is valid, ask whether the **property** is what you really meant. If the property is wrong, fix the test and note why.
4. Otherwise it is a bug: keep the test (red), fix the code at the boundary that admitted the input (see `systematic-debugging-and-rca`), and confirm the test goes green.
