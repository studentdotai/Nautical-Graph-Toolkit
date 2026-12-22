# Baseline-Delta Authoring & Degrees of Freedom

## Table of Contents
- [1. The Baseline-Delta Principle](#1-the-baseline-delta-principle)
- [2. Thirteen Empirical Rules That Beat the Unskilled Model](#2-thirteen-empirical-rules-that-beat-the-unskilled-model)
- [3. Calibrating Degrees of Freedom](#3-calibrating-degrees-of-freedom)
- [4. Designing High-Signal Decision Tables](#4-designing-high-signal-decision-tables)
- [5. Output Contracts, Scaling Rules & Stop-Conditions](#5-output-contracts-scaling-rules--stop-conditions)
- [6. Engineering Composable Cross-Platform Python Scripts](#6-engineering-composable-cross-platform-python-scripts)
- [7. Writing High-Signal Gotchas Sections](#7-writing-high-signal-gotchas-sections)

---

## 1. The Baseline-Delta Principle

Every Agent Skill is judged head-to-head against **the same foundation model running with no skill loaded**.
- Content the model already produces unaided has **zero value** (and negative net value once token cost and latency are counted).
- Content that makes the model slower, more verbose, or overly narrow on simple inputs **regresses** performance below baseline.

> **The Acid Test**: Read each paragraph of your draft `SKILL.md` and ask: *"Would Claude, Gemini, or GPT already do this without my skill?"* If yes, delete it. If most of your draft disappears, you wrote a textbook chapter rather than an Agent Skill.

---

## 2. Thirteen Empirical Rules That Beat the Unskilled Model

Synthesized from large-scale A/B benchmark campaigns across Anthropic, OpenAI, and Microsoft `.NET` skill evaluations:

| # | Principle | Instead of Writing... (Loses or Ties Baseline) | Write This... (Beats Baseline) |
| :--- | :--- | :--- | :--- |
| **1** | **Encode decisions, not API prose** | Restating standard library/framework signatures the model already knows | What the model must *choose* when it sees a specific symptom or requirement |
| **2** | **Use `"When A, do B, never C, verify D"` tables** | Bullet lists of 4 "plausible approaches to consider" | Deterministic routing table mapping condition $\rightarrow$ exact pattern $\rightarrow$ banned anti-pattern |
| **3** | **Mandate a concrete output contract** | *"Provide a thorough analysis of the security risks"* | Exact markdown headings, required table columns, verdict line, or target file path |
| **4** | **Scale output structure to input size** | Forcing a 12-section enterprise report onto a 10-line single-function question | *"Use the full report template for multi-module audits; answer directly in 1 table for single-file checks"* |
| **5** | **Define explicit stop-conditions** | Letting the agent refactor unrelated working code or optimize before measuring | Explicit conditions where the agent must stop, measure first, or report a no-op |
| **6** | **Never mark discoverable paths as required user inputs** | `Inputs: Project file path (Required: Yes)` — causes agent to stop and ask the user | Instruct the agent to discover files in the workspace automatically before asking |
| **7** | **Verify load-bearing API claims** | Hallucinating or assuming an API flag or method exists | Only include verified, compilable code snippets and current SDK patterns |
| **8** | **Include semantic guardrails in migrations** | Simple `OldAPI -> NewAPI` 1-to-1 text replacement tables | Call out subtle behavior shifts (e.g., UTC vs. local timezone, nullability, transaction scope) |
| **9** | **Require truthful verification reporting** | Allowing the agent to claim *"Done and verified"* after a skipped or failed command | Require the agent to distinguish dependency/build/test failures and cite exact command output |
| **10** | **Specify the No-Op condition** | Assuming every input file is broken and needs rewriting | State how to recognize already-compliant code and leave it untouched |
| **11** | **Keep the common path in `SKILL.md`, gate rare paths** | Packing 1,500 lines of edge cases into `SKILL.md` | Keep the 80% workflow in `SKILL.md` (< 300 lines); gate specialized deep dives behind `references/` |
| **12** | **Size orchestration to the request** | Spawning 4 subagents and writing 3 design docs for a 5-line bugfix | Provide a lightweight fast-path for focused requests alongside the full pipeline for broad initiatives |
| **13** | **Structure beats verbosity** | Explaining *why* consistency matters in 4 paragraphs | One crisp structural rule (*"Define theme tokens once in ThemeExtension; never scatter hex literals"*) |

---

## 3. Calibrating Degrees of Freedom

Match the specificity of your instructions to the fragility of the operation:

### High Freedom (Principles & Heuristics)
- **When to use**: Multiple architectures are valid depending on domain context (e.g., decomposing bounded contexts, framing discovery interviews).
- **Form**: Decision heuristics, evaluation trade-off matrices, and anti-smell tables.

### Medium Freedom (Templates & Idiomatic Code Contracts)
- **When to use**: A canonical pattern exists, but domain identifiers and business logic vary (e.g., Django `@transaction.atomic` service functions, Angular signal facades, ADR documents).
- **Form**: Copy-ready code skeletons (`GOOD` vs. `BAD`) and markdown templates in `assets/`.

### Low Freedom (Deterministic Scripts & Strict Sequences)
- **When to use**: Operations are fragile, mechanical, or error-prone (e.g., validating frontmatter schemas, packaging archives, running SAST checks).
- **Form**: Composable Python scripts in `scripts/*.py` invoked with exact CLI flags.

---

## 4. Designing High-Signal Decision Tables

Models frequently hedge by presenting multiple options when the team needs one opinionated standard. Replace hedging prose with a 4-column decision table:

```markdown
| Symptom / Requirement (When A) | Canonical Pattern (Do B) | Banned Anti-Pattern (Never C) | Verification Check (Verify D) |
| :--- | :--- | :--- | :--- |
| State-mutating POST/PATCH endpoint in Django | Require `Idempotency-Key` header + `@transaction.atomic` + `select_for_update()` | Unlocked `model.save()` inside a view/serializer | Concurrent duplicate POST test returns identical response without double write |
| High-write collection pagination | Cursor pagination (`cursor` + `limit`) over indexed timestamp/UUID | Unbounded array `[...]` or high-offset `LIMIT/OFFSET` | OpenAPI schema wraps response in `data` + `pagination.next_cursor` |
```

---

## 5. Output Contracts, Scaling Rules & Stop-Conditions

Every procedural skill should specify:
1. **Output Contract**: What artifact is created or modified, and what sections/fields are mandatory.
2. **Input-Size Scaling Rule**:
   - *Small / Focused Input* (1 function, 1 component, quick question): Deliver the direct code fix or focused table without ceremony.
   - *Large / System-Wide Input* (new feature module, full PR audit, architecture design): Execute the complete multi-phase workflow and generate the full template artifact.
3. **Stop-Conditions & No-Op Rules**:
   - State when the agent must **stop and report** rather than guessing (e.g., missing credentials, irreproducible bug without logs, or code that already satisfies all invariants).

---

## 6. Engineering Composable Cross-Platform Python Scripts

Anthropic's internal Claude Code analysis shows that **actionable Python scripts (`scripts/*.py`) are the highest-leverage resource a skill can bundle**. To ensure every script works for users on **Windows, macOS, and Linux**:

1. **Use `pathlib.Path` Everywhere**: Never concatenate paths with `"/"` or `"\\"` strings. Use `Path(__file__).resolve().parent` to locate sibling skill directories reliably regardless of the user's current working directory.
2. **Zero External Dependencies by Default**: Rely on Python 3.10+ standard library (`argparse`, `json`, `re`, `pathlib`, `shutil`, `zipfile`, ` subprocess`, `unittest`). If a third-party library is ever optional, wrap the import in `try...except ImportError` with a clean fallback or actionable message.
3. **Explicit UTF-8 Encoding**: On Windows, `Path.read_text()` and `open()` default to the locale codepage (`cp1252`), which crashes on Unicode arrows (`→`), checkmarks (`✅`), or em-dashes (`—`). Always pass `encoding="utf-8"`.
4. **Normalize Markdown & Archive Paths with `.as_posix()`**: When generating Markdown links or ZIP/skill archives on Windows, always convert `Path` objects via `.as_posix()` so backslashes never leak into generated files.
5. **Dual CLI + Importable Functions**: Structure scripts with clean, typed helper functions and an `if __name__ == "__main__": sys.exit(main())` entrypoint so agents can either invoke them via CLI or import their functions directly.

---

## 7. Writing High-Signal Gotchas Sections

The `## Common Gotchas & Anti-Patterns` section is often the highest-signal part of a skill. Each gotcha must document a **real failure mode** observed in model behavior:

- **Bad Gotcha (Platitude)**: *"1. Write Clean Code: Make sure your code is readable and well-tested."* (Zero information value).
- **Good Gotcha (Specific Mechanism + Fix)**: *"1. Leaking Persistence Types Across Service Boundaries: Returning raw Django `QuerySet` instances to views or callers allows templates/serializers to trigger hidden N+1 queries outside the service's transaction scope. Return evaluated domain DTOs or explicitly prefetched model lists."*
