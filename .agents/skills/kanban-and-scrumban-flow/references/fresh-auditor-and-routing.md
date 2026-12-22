# Fresh-Context Tiered Auditors & Deterministic Routing

## Table of Contents
1. [Why Fresh-Context Auditing Eliminates Self-Grading](#1-why-fresh-context-auditing-eliminates-self-grading)
2. [Deterministic Complexity & Surface Routing Matrix](#2-deterministic-complexity--surface-routing-matrix)
3. [Multi-Harness Dispatch (Claude Code Subagents/Advisor vs. Antigravity & Air)](#3-multi-harness-dispatch-claude-code-subagentsadvisor-vs-antigravity--air)
4. [Per-Round Audit Artifacts & Continuity Protocol](#4-per-round-audit-artifacts--continuity-protocol)
5. [Human Gate 3 Review Brief (`review-brief.md`)](#5-human-gate-3-review-brief-review-briefmd)
6. [Canonical Repo Policy (`scrumban-docs/specs/scrumban.json`) & Optional `Stop` Hook](#6-canonical-repo-policy-docsspecsscrumbanjson--optional-stop-hook)

---

## 1. Why Fresh-Context Auditing Eliminates Self-Grading

Running implementation (`dev_doing`) and quality/security auditing (`dev_audit`) inside the same conversation context causes **confirmation bias** (the coding model rationalizes its own shortcuts) and accelerates context bloat.

In Spec-Driven Scrumban:
- **The Builder** implements `tasks.md` on `story/<story-id>` and runs local tests (`verify-gate --test-cmd`).
- **Fresh Auditors** start with **zero shared conversation history**, inspect only the diff + spec + active stack overlays, **read code and run tests but cannot edit them** (the scrumban plugin hook blocks auditor Write/Edit outside its own report; Bash is for reading and running tests only, by instruction), write one structured report under `scrumban-docs/specs/changes/<story-id>/rounds/round-<N>/audit-<lens>.md`, and return a **one-line verdict** (`VERDICT: PASS|CHANGES (<lens>)`).
- Because each auditor returns a single line, the parent session stays clean and focused even across multi-round fixes.

---

## 2. Deterministic Complexity & Surface Routing Matrix

During `/scrumban:propose`, every card declares `complexity` (`low | medium | high`) and `surfaces` (`backend`, `api`, `ui`, `security`, `billing`, `accounting`, `data_migration`, `infra`). Before entering `dev_audit`, run:

```bash
python .claude/skills/kanban-and-scrumban-flow/scripts/scrumban_spec.py route <story-id> --json
```

Default routing rules (overridable via `scrumban-docs/specs/scrumban.json`):

| Complexity / Surface | `auditor-code-spec` | `auditor-security` | `auditor-ui-ux` | `auditor-architecture` |
| :--- | :---: | :---: | :---: | :---: |
| **`low`** (localized change, no sensitive surfaces) | `sonnet` (standard tier) | — | — | — |
| **`medium`** (multi-file / shared domain logic) | `opus` / Advisor | — | — | — |
| **`high`** (core invariants, public APIs, high blast radius) | `opus` / Advisor | `opus` / Advisor | — | `opus` / Advisor |
| **`+ security` surface** (auth, RBAC, tenant, untrusted input) | — | **Required** (`opus` / Advisor) | — | — |
| **`+ billing` or `accounting` surface** (payments, ledgers, invoices, taxes) | — | **Required** (`opus` / Advisor) | — | **Required** (`opus` / Advisor) |
| **`+ ui` surface** (screens, routes, forms, UX states) | — | — | **Required** (`sonnet`) | — |
| **`+ data_migration` or `infra` surface** | — | — | — | **Required** (`opus` / Advisor) |

---

## 3. Multi-Harness Dispatch (Claude Code Subagents/Advisor vs. Antigravity & Air)

- **Claude Code (Primary)**:
  - Shipped agents live in `plugins/scrumban/agents/`: `auditor-code-spec`, `auditor-security`, `auditor-ui-ux`, `auditor-architecture`.
  - Dispatch every routed auditor in parallel in a single turn, passing the routed `model` tier (`sonnet` vs. `opus`) and exact paths (`story_id`, `base_branch`, `round`, active stack overlays).
  - When a stronger **Advisor** model is enabled in your Claude Code session, route `medium`/`high` `opus` lenses to the stronger/advisor model tier.
- **Google Antigravity / JetBrains Air / Codex**:
  - Invoke isolated read-only subagents (`invoke_subagent` with `research`/read-only role or dedicated auditor role) using the exact checklists and output format defined in `plugins/scrumban/agents/auditor-*.md`.
  - These harnesses have no hook that reports which subagent wrote a file, so set `"audit_attestation": "none"` in the base-branch `scrumban-docs/specs/scrumban.json` and note `UNATTESTED AUDITS` prominently in `review-brief.md`. Never fall back silently to self-grading in the builder's context unless the harness lacks subagent support; if so, also note `SELF-AUDIT FALLBACK`.

---

## 4. Per-Round Audit Artifacts & Continuity Protocol

Store every audit round immutably inside the card sandbox (automatically preserved when archived into `scrumban-docs/specs/archive/`):

```text
scrumban-docs/specs/changes/<story-id>/
├── proposal.md
├── design.md
├── tasks.md
├── review-brief.md                  # Generated when all routed auditors PASS (Human Gate 3)
└── rounds/
    ├── round-1/
    │   ├── gate.md                  # GATE: PASS | CODE_FINGERPRINT: aaaa1111
    │   ├── audit-code-spec.md       # VERDICT: CHANGES | CODE_FINGERPRINT: aaaa1111
    │   └── audit-security.md        # VERDICT: PASS    | CODE_FINGERPRINT: aaaa1111
    └── round-2/                     # Code fixed (fp -> bbbb2222): all routed auditors delta-check bbbb2222
        ├── gate.md                  # GATE: PASS | CODE_FINGERPRINT: bbbb2222
        ├── audit-code-spec.md       # Reads round-1/audit-code-spec.md -> VERDICT: PASS (fp: bbbb2222)
        └── audit-security.md        # Reads round-1/audit-security.md  -> VERDICT: PASS (fp: bbbb2222)
```

- **Ledger-Backed Receipts & Hook Attestation**: `gate.md` / `gate-verification.md` are reports for humans. The CLI trusts only the receipt `verify-gate` records in `.git/scrumban-cards.json`, so a hand-written gate file changes nothing. With `audit_attestation: "hook"` (the default), the scrumban plugin's hooks (`plugins/scrumban/hooks/hooks.json`) allow only `auditor-<lens>` to write `audit-<lens>.md`, block every agent write to `gate*.md`, and record each report's verdict and SHA-256 in the ledger after the auditor writes it. A verdict counts only while the file still matches that hash, so a report written by the builder (including via Bash) or edited afterwards is reported as *not attested*. **Limit:** an agent that deliberately fakes hook input outside its Bash tool, or edits `.git/scrumban-cards.json` directly, is out of scope (the same threat model as Human Gate 3).
- **Code-Bound Delta Re-Audit (`pending_auditors`)**: Every routed auditor's latest `VERDICT: PASS` must match the current `CODE_FINGERPRINT` (`scrumban_spec.py route <story-id> --json` lists the exact `pending_auditors` needed). Whenever code changes in Round 2+ (`CODE_FINGERPRINT` changes), re-dispatch **all** routed auditors in parallel—each reads its `round-<N-1>/audit-<lens>.md` report to fast-check the delta and catch regressions introduced by the fix. Skip previously passing auditors **only** when `CODE_FINGERPRINT` is unchanged (spec/card-only edits under `scrumban-docs/specs/changes/<story-id>/`).
- **Circuit Breaker**: Stop and escalate to the human after 3 failed audit rounds.

---

## 5. Human Gate 3 Review Brief (`review-brief.md`)

When all routed auditors return `VERDICT: PASS` and the card moves to `human_review`, write `scrumban-docs/specs/changes/<story-id>/review-brief.md` so the human reviewer can decide in minutes:

```markdown
# Human Review Brief: [<story-id>] <Title>

## Summary
- 3 to 5 concise bullets explaining what changed, why, and key risk boundaries.

## Verification & Auditor Verdicts (Round <N>)
| Check / Auditor | Tier / Model | Verdict | Report |
| :--- | :---: | :---: | :--- |
| `verify-gate --test-cmd` | deterministic | PASS | CLI output |
| `auditor-code-spec` | opus | PASS | `rounds/round-<N>/audit-code-spec.md` |
| `auditor-security` | opus | PASS | `rounds/round-<N>/audit-security.md` |

## Assumptions Made
- List any non-trivial product or implementation assumptions (or `None.`).

## For the Human (Focus Areas)
- Exact files (`path:line`) and decisions that merit human inspection before approving `/scrumban:ship`.
```

---

## 6. Canonical Repo Policy (`scrumban-docs/specs/scrumban.json`) & Optional `Stop` Hook

Projects configure verification commands, base-anchored deterministic `protected_paths`, single-task WIP caps, strict FSM options, Human Gate 3 enforcement, and auditor routing in one file at `scrumban-docs/specs/scrumban.json`. Inside a git repo, `verify-gate`, `route`, `move`, and `archive` load policy strictly from **`base_branch` (`dev` or `main`)** (never falling back to an untrusted story branch copy; defaults apply if `base_branch` has no `scrumban.json`), and card control fields (`board_column`, `base_branch`, `complexity`, `surfaces`, `round_limit`, `human_approved`) are anchored in `.git/scrumban-cards.json` so accidental or drifting agent edits to `proposal.md` or `scrumban.json` cannot weaken gates. *(Threat model: guards against LLM drift, shortcutting, and self-grading—not a hostile OS user with full local shell access to `.git/`.)*

```json
{
  "checks_cmd": "ruff check . && pytest -q",
  "checks_timeout_sec": 300,
  "hook_checks_cmd": "ruff check .",
  "hook_timeout_sec": 60,
  "require_checks_cmd": true,
  "max_rounds": 3,
  "audit_attestation": "hook",
  "require_clean_tree": false,
  "require_auditor_verdicts": true,
  "require_human_approval": true,
  "allow_agent_approval": true,
  "agent_approval_max_complexity": "medium",
  "human_only_surfaces": ["security", "billing", "accounting", "data_migration"],
  "protected_paths": [
    "scrumban-docs/specs/scrumban.json",
    "scrumban-docs/specs/templates/**",
    ".github/workflows/**",
    ".gitlab-ci.yml"
  ],
  "wip_caps": { "ready": 8, "dev": 1, "review": 2, "qa": 1 },
  "routing": {
    "low":    { "code-spec": "sonnet" },
    "medium": { "code-spec": "opus" },
    "high":   { "code-spec": "opus", "security": "opus", "architecture": "opus" }
  },
  "surface_auditors": {
    "ui":             { "ui-ux": "sonnet" },
    "security":       { "security": "opus" },
    "billing":        { "security": "opus", "architecture": "opus" },
    "accounting":     { "security": "opus", "architecture": "opus" },
    "data_migration": { "architecture": "opus" },
    "infra":          { "architecture": "opus" }
  }
}
```

- **Human Gate 3 (`require_human_approval: true` & `--via-agent` Risk Filter)**: Before `human_review -> verification`, `archive`, or `ship-branch`, `approve-review <story-id>` binds sign-off to the current `CODE_FINGERPRINT` in `.git/scrumban-cards.json` (any subsequent code edit invalidates the approval):
  - **Low/Medium Standard Cards**: Upon explicit user approval in chat, the agent may run `scrumban_spec.py approve-review <story-id> --via-agent` **only** when `complexity` is `low` or `medium` (`<= agent_approval_max_complexity`) and neither `surfaces` nor `capabilities` touch `human_only_surfaces` (`security`, `billing`, `accounting`, `data_migration`).
  - **High-Complexity or Sensitive-Domain Cards**: `approve-review --via-agent` is refused (`[HUMAN-ONLY GATE BLOCKED]`), even with `--force`. The human runs `scrumban_spec.py approve-review <story-id>` in their own terminal: it prints the card's complexity, surfaces, fingerprint, gate result and auditor verdicts, then asks them to type the story id, read from `/dev/tty` so it cannot be piped. Agent shells (including Claude Code's `!` prefix) have no terminal, so a direct approval from the agent fails with `[HUMAN-ONLY GATE]`. The approval records `mode: terminal` or `mode: via-agent`.
  - **Limit**: this stops drift and shortcutting, not a deliberate bypass. An agent that wraps the command in a pseudo-terminal (e.g. `script -c`) can still type the id. Treat any such attempt as a serious violation.
- **Global Registry Environment Variables**: Scrumban auto-registers projects in `~/.memsearch/scrumban-projects.json` (debounced to once per 10 minutes per repo). Set `SCRUMBAN_NO_GLOBAL_REGISTER=1` in CI/isolated sandboxes to disable global writes, or `SCRUMBAN_GLOBAL_DIR=<path>` to redirect the global registry and delivery ledger.

### Optional Claude Code `Stop` Hook (Opt-In per Project)

To nudge a coding agent automatically before it finishes a turn with broken checks or protected-path violations (at most once per stop, via `stop_hook_active`), add this hook to the project's `.claude/settings.json` (or pass `--enable-stop-hook` to `onboard_project.py`, which merges it into existing settings and aborts without writing anything if that file is not strict JSON). Configure `hook_checks_cmd` and `hook_timeout_sec` (default `60s`) when your full `checks_cmd` is too slow for turn-end nudges:

```json
{
  "hooks": {
    "Stop": [
      {
        "hooks": [
          {
            "type": "command",
            "command": "python .claude/skills/kanban-and-scrumban-flow/scripts/scrumban_spec.py verify-gate --hook"
          }
        ]
      }
    ]
  }
}
```
