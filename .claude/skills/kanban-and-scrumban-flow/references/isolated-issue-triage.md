# Isolated Read-Only Issue Triage & Draft Reproduction Tests (`/triage:issue`)

## Table of Contents
1. [Why External Issue Triage Is Firewalled from Scrumban](#1-why-external-issue-triage-is-firewalled-from-scrumban)
2. [Three-Phase Safe Investigation Pipeline](#2-three-phase-safe-investigation-pipeline)
3. [Prompt-Injection & Scope Enforcement Guarantees](#3-prompt-injection--scope-enforcement-guarantees)
4. [Human Decision Gate: Promote vs. Reply vs. Discard](#4-human-decision-gate-promote-vs-reply-vs-discard)

---

## 1. Why External Issue Triage Is Firewalled from Scrumban

External GitHub or GitLab issues are **untrusted inputs** and frequently incomplete, duplicate, or non-reproducible. Allowing an external issue to automatically spawn a Scrumban card (`scrumban-docs/specs/changes/`) or edit production code risks prompt injection, noisy WIP inflation, and wasted human review load.

Instead, `/triage:issue` runs in a **separate `triage` plugin namespace** with zero authority to invoke `scrumban_spec.py propose` or `move`. Its sole purpose is to give the human **verified diagnostic evidence and a confirmed failing reproduction test** before deciding whether to open a Scrumban story.

---

## 2. Three-Phase Safe Investigation Pipeline

1. **Fetch as Quoted Data (`scripts/triage_issue.py fetch`)**:
   - Pulls GitHub (`--github <num|url>` via `gh`), GitLab (`--gitlab <num|url>` via `glab`), or an offline pasted file (`--from-file <path>`) into `scrumban-docs/specs/triage/<triage-id>/issue.md`.
   - Block-quotes (`> `) every line of the issue body and comments under a `CAUTION: UNTRUSTED EXTERNAL DATA` header and labels commenters (`maintainer` vs. `author` vs. `external`).
2. **Phase A — Read-Only Diagnosis (`triage-diagnostician`)**:
   - Runs with **Read, Grep, Glob, Write** only (no shell, no code edits).
   - Inspects `issue.md`, `scrumban-docs/specs/capabilities/`, and `.memsearch/memory/REPO_MAP.md`, writing `scrumban-docs/specs/triage/<triage-id>/diagnosis.md` with classification (`LIKELY_BUG | FEATURE_REQUEST | DUPLICATE | NEEDS_INFO | INVALID`) and suspected `path:line` locations.
3. **Phase B — Isolated Draft Reproduction Test (`triage-repro-tester`, only for `LIKELY_BUG`)**:
   - Creates a clean temporary branch `triage/<triage-id>` via `triage_issue.py branch-create <triage-id>` (keeping `main` and `dev` 100% untouched).
   - Writes **only** one minimal draft failing test replicating the bug and executes only that test.
   - Runs `triage_issue.py verify-repro-scope <triage-id>` to mechanically assert **zero production source files were modified**. A move counts as delete-old plus add-new, so moving production code into `tests/` is a violation. The comparison base is the one `branch-create` recorded in `.git/config` (`branch.triage/<id>.scrumbanBase`); a different `--base-branch`, a `triage/*` base, or a base at `HEAD` is refused.

---

## 3. Prompt-Injection & Scope Enforcement Guarantees

| Risk | Enforcement Mechanism |
| :--- | :--- |
| Prompt injection inside external issue body/comments | All external text stored in `issue.md` as block-quoted data (`> `); diagnostician has no shell tool. |
| Accidental production code edits during triage | `triage_issue.py verify-repro-scope` fails non-zero if any file outside test paths or `scrumban-docs/specs/triage/` changed. |
| Polluting `main` or active sprint `dev` | Draft test lives strictly on temporary `triage/<triage-id>` branch, trivially removed by `triage_issue.py cleanup`. |
| Unwanted Scrumban card creation | Hard firewall: `/triage:issue` and its agents never invoke `scrumban_spec.py`. |

---

## 4. Human Decision Gate: Promote vs. Reply vs. Discard

After Phase B, `/triage:issue` writes `scrumban-docs/specs/triage/<triage-id>/triage-report.md` and **STOPS**. The human chooses one of three actions:
- **Promote to Scrumban**: Run `/scrumban:propose <story-id>` (optionally carrying the confirmed failing draft test onto `story/<story-id>` as the TDD Red starting point), then clean up `triage/<triage-id>`.
- **Ask for Info**: Reply on GitHub/GitLab with the targeted clarifying questions from `diagnosis.md`.
- **Discard**: Run `python .claude/skills/kanban-and-scrumban-flow/scripts/triage_issue.py cleanup <triage-id>` to delete the temporary branch cleanly.
