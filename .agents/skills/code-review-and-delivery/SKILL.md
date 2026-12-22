---
name: code-review-and-delivery
description: >-
  Runs structured 5-axis code reviews (correctness, security, performance, tests,
  maintainability), git worktree isolation, atomic conventional commits and pre-merge
  verification gates using the project's own commands. Use when reviewing a PR or local
  diff, splitting stacked PRs or responding to review feedback. Do not use for initial
  architecture design (use software-architecture-and-design) or untraced runtime failures
  (use systematic-debugging-and-rca).
---

# Code Review and Delivery

> [!IMPORTANT]
> **Critical Review & Delivery Overrides**
> 1. **Evidence Before Claims (Verification Gate)**: Never claim "all tests pass", "no regressions", or "ready to merge" without actually executing the linter, type-checker, and test suite in the current terminal session and inspecting their exit codes (`0`).
> 2. **Prioritize P0/P1 Bugs Over Bikeshedding**: Focus review bandwidth on tenant data leaks (IDOR), missing database locks, N+1 query loops, broken API contracts, and untested edge cases. Never leave 15 formatting nitpicks while overlooking an unauthenticated endpoint.
> 3. **No Blind Compliance with Review Comments**: When receiving review feedback (from a human or automated bot), evaluate whether the suggestion preserves domain invariants and module depth. If a suggestion introduces a regression or violates architecture boundaries, push back politely with concrete technical evidence.
> 4. **Keep Commits Atomic & Revertible**: Every commit and pull request must represent a single cohesive logical change (< 400 lines of diff whenever possible) that builds cleanly and passes all tests independently.

---

## When to Use & Scope Boundaries

Activate this skill before committing code, when reviewing a colleague's or subagent's diff, when managing parallel agent workspaces via `git worktree`, or when preparing a pull request for merge.

| Task or Need | Action / Delegate To |
| :--- | :--- |
| Auditing diffs (5-axis review), managing git worktrees, crafting commits/PRs | **Stay in `code-review-and-delivery`** |
| Designing new system boundaries, ADRs, or OpenAPI contracts from scratch | Delegate to `software-architecture-and-design` |
| Writing comprehensive unit, integration, or Playwright E2E test suites | Delegate to `tdd-and-test-engineering` |
| Tracing the root cause of a failing test or production exception | Delegate to `systematic-debugging-and-rca` |
| Deep OWASP pentesting, threat modeling, or SAST/CI security auditing | Delegate to `security-threat-modeling`, `web-appsec-django-angular`, or `devsecops-and-code-auditing` |

---

## Core Workflow

### Phase 1: Isolate Workspace & Scope the Change (`git worktree` & Atomic Diffs)
1. **Use Git Worktrees for Parallel Tasks**: When running multiple tasks, hotfixes, or subagent branches concurrently, never stash-juggle in a single dirty working tree. Create an isolated worktree:
   ```bash
   git worktree add ../wt-feat-invoice-settlement -b feat/invoice-settlement origin/main
   ```
2. **Audit Diff Size & Cohesion**: Run `git status` and `git diff --stat`. If a diff mixes mechanical refactoring (renaming imports across 30 files) with behavioral business logic changes, split them into stacked commits/PRs (`refactor:` followed by `feat:`).

### Phase 2: Execute the 5-Axis Code Review Protocol
Inspect every modified file systematically across these 5 orthogonal axes in order:

| Review Axis | Key Questions to Verify Across Stack |
| :--- | :--- |
| **1. Correctness & Concurrency** | Are null/empty/boundary inputs handled? Are multi-step Django writes wrapped in `@transaction.atomic` with `select_for_update()`? Are Angular/Flutter async updates race-safe if responses arrive out of order? |
| **2. Security & Tenant AuthZ** | Is every Django queryset scoped to `request.user`'s `organization_id` (no IDOR)? Are secrets excluded from code/logs? Are Angular templates free of unvalidated `bypassSecurityTrustHtml`? |
| **3. Performance & N+1 Queries** | Does any loop execute SQL queries or HTTP requests (`for item in items: item.related.name`)? Are `select_related` / `prefetch_related` applied? Are new DB filter columns indexed? |
| **4. Test Adequacy** | Would a key behavioral test fail if the production logic in this diff were broken? Are error paths (`403`, `409`, `422`) tested alongside the happy path? |
| **5. Maintainability & Boundaries** | Does the change preserve Deep Modules (no shallow pass-through wrappers)? Does terminology match `GLOSSARY.md`? Is API backwards compatibility preserved for mobile clients? |

### Phase 3: Classify Findings by Actionable Severity (`P0`–`P3`)
Format every code review finding with an explicit severity badge, exact `file:line` reference, concrete failure scenario, and copy-ready remediation snippet:

| Severity | Label | Definition | Merge Policy |
| :--- | :--- | :--- | :--- |
| **P0** | `[P0 - Blocker]` | Security vulnerability (IDOR, injection), data loss/corruption, broken build, or crash on primary flow | **Blocks merge unconditionally** |
| **P1** | `[P1 - Critical]` | Missing transaction lock, N+1 query under load, unhandled edge case, missing behavioral test for new logic | **Blocks merge** until resolved |
| **P2** | `[P2 - Improvement]` | Shallow module boundary, minor duplication, suboptimal naming, or missing edge-case assertion | Fix in current PR or tracked follow-up |
| **P3** | `[P3 - Nit]` | Optional readability tweak, comment clarity, or non-blocking stylistic preference | Author's discretion; never block merge |

### Phase 4: Run Pre-Merge Verification Gates & Deliver
Before creating a commit or marking a review complete, run the project's own gates for every part of the code the diff touches:

1. Take the lint, format, type-check and test commands from `dev/rules/WORKFLOW.md`, or the Quick Commands in root `CLAUDE.md` / `AGENTS.md`.
2. If none are documented, use the scripts in the project manifest (`pyproject.toml`, `package.json`, `pubspec.yaml`, `Makefile`). If there are still none, ask the user rather than inventing a toolchain. For Python you may offer the baseline in section 3 of [references/stack-gates-and-patterns.md](references/stack-gates-and-patterns.md) (ruff with Bandit `S` rules, mypy, pytest, gitleaks pre-commit), and add it only after the user agrees.
3. Report each command and its exit code. A gate that was not run is reported as not run, never as passed.

Default commands for Python/Django, TypeScript/Angular and Dart/Flutter are in [references/stack-gates-and-patterns.md](references/stack-gates-and-patterns.md).

### Phase 5: Apply Stack-Specific Review Patterns
When the diff touches a stack with known high-signal failure patterns (unscoped queries and unlocked state changes in Django, subscription leaks and races in Angular, missing `mounted` guards and mutable state in Flutter), load [references/stack-gates-and-patterns.md](references/stack-gates-and-patterns.md) and check the diff against them.

---

## Reference Library (Progressive Disclosure)

Load the detailed reference guide below when performing an in-depth review or managing complex git workflows:

| Reference File | Read When... |
| :--- | :--- |
| [references/multi-axis-review-checklist.md](references/multi-axis-review-checklist.md) | Performing a thorough 5-axis code review across Django, Angular, and Flutter, classifying P0–P3 findings, or writing structured review reports. |
| [references/stack-gates-and-patterns.md](references/stack-gates-and-patterns.md) | Needing default lint/type/test gates for Python/Django, TypeScript/Angular or Dart/Flutter when the project documents none, or stack-specific review patterns. |
| [references/git-branching-and-pr-hygiene.md](references/git-branching-and-pr-hygiene.md) | Managing `git worktree` lifecycles, authoring Conventional Commits, splitting large diffs into stacked PRs, or handling review feedback rigorously. |

---

## Common Gotchas & Anti-Patterns

1. **Rubber-Stamp Reviews ("LGTM" Without Tracing State)**: Approving a 350-line diff in 10 seconds because CI passed. CI only proves existing tests pass—it does not prove that new tenant isolation checks exist or that new queries won't trigger a table scan at 10M rows.
2. **Unverified "Fixed!" Replies**: Marking a review comment resolved after making a "quick tweak" without re-running the test suite and linter. Even a 1-line rename can break an unimported symbol or snapshot.
3. **Mega-PRs Mixing Formatting, Refactoring & Features**: Submitting a 2,500-line PR that runs `prettier`/`ruff format` on untouched files while changing billing calculations. Reviewers suffer cognitive fatigue and miss P0 bugs.
4. **Blindly Applying Automated/Human Suggestions**: Copy-pasting a reviewer's suggested code snippet that looks cleaner syntactically but removes a critical `select_for_update()` lock or breaks mobile backwards compatibility.
5. **Force-Pushing Over Shared Branches Without `--force-with-lease`**: Running `git push --force` on a collaborative branch and silently obliterating commits pushed by a teammate minutes earlier. Always use `git push --force-with-lease`.

---

## Verification & Completion Checklist

- [ ] **5-Axis Audit Completed**: Every file in `git diff` has been checked for Correctness, Security/AuthZ, Performance/N+1, Test Adequacy, and Module Depth.
- [ ] **Zero Unresolved P0/P1 Findings**: All blocker and critical defects are fixed and covered by automated regression tests.
- [ ] **No Stray Files Added**: The diff adds no `.orig`, `.bak`, `.env` or debug scratch files. Pre-existing untracked files are not yours to delete.
- [ ] **All Project Gates Executed & Green**: The project's lint, type-check and test commands (from `dev/rules/WORKFLOW.md` or the manifest) exited with `0` in the current session.
- [ ] **Conventional Commit & PR Summary Ready**: Commit message and PR description clearly explain **why** the change was made and how to verify it.
