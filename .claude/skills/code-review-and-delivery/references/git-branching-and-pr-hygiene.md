# Git Branching, Worktrees, Atomic Commits & PR Hygiene

## Table of Contents
1. [Parallel Development with `git worktree`](#1-parallel-development-with-git-worktree)
2. [Atomic Commits & Conventional Commit Specification](#2-atomic-commits--conventional-commit-specification)
3. [Splitting Large Changes into Stacked PRs](#3-splitting-large-changes-into-stacked-prs)
4. [High-Signal Pull Request Description Blueprint](#4-high-signal-pull-request-description-blueprint)
5. [Protocol for Receiving & Responding to Code Review Feedback](#5-protocol-for-receiving--responding-to-code-review-feedback)
6. [Safe Rebasing, History Hygiene & Pre-Merge Checklist](#6-safe-rebasing-history-hygiene--pre-merge-checklist)

---

## 1. Parallel Development with `git worktree`

When an engineer or AI agent works on multiple features, reviews a PR while mid-feature, or runs a long test suite in the background, switching branches in-place (`git stash && git checkout ...`) risks corrupting build caches, `node_modules`, virtualenvs, or uncommitted migrations.

**Use `git worktree` to maintain isolated working directories backed by the same `.git` object store:**

```bash
# 1. Create a sibling worktree for a new feature branch off origin/main
git fetch origin
git worktree add ../wt-billing-idempotency -b feat/billing-idempotency origin/main

# 2. List all active worktrees and their checked-out commits
git worktree list

# 3. After the PR is merged, remove the worktree and prune metadata
git worktree remove ../wt-billing-idempotency
git worktree prune
```

### Worktree Best Practices
- Place worktrees in a sibling directory (`../wt-<slug>`) rather than nested inside the repository root so file watchers (`vite`, `ng serve`, `pytest`, `ruff`) never scan duplicate trees.
- Never check out the exact same branch name in two worktrees simultaneously.

---

## 2. Atomic Commits & Conventional Commit Specification

An **atomic commit** is the smallest self-contained unit of change that leaves the repository in a buildable, green-test state.

### Conventional Commit Format
```text
<type>(<scope>): <imperative summary in <= 72 chars>

<Body explaining WHY the change is necessary, key architectural trade-offs,
and any invariants enforced. Wrap lines at 72-80 chars.>

<Footer: Refs/Closes issue IDs, ADR links, or BREAKING CHANGE notes>
```

| Commit `type` | When to Use | Example |
| :--- | :--- | :--- |
| `feat` | Adds a new user- or API-visible capability | `feat(billing): enforce idempotency keys on invoice settlement` |
| `fix` | Fixes a runtime bug, race condition, or regression | `fix(auth): scope organization member lookup to active tenant` |
| `refactor` | Restructuring internals without changing observable behavior | `refactor(orders): extract deep FulfillmentService from checkout views` |
| `perf` | Improves query count, latency, memory, or bundle size | `perf(catalog): eliminate N+1 query in product list selector` |
| `test` | Adds or strengthens unit, integration, or E2E tests | `test(billing): add hypothesis property tests for penny allocation` |
| `docs` | Updates ADRs, `GLOSSARY.md`, OpenAPI docs, or runbooks | `docs(adr): record ADR-0004 adopting RFC 9457 problem details` |
| `chore` / `ci` | Build scripts, dependency bumps, linter configs | `ci(github): run import-linter boundary check on pull requests` |

### Staging Surgical Hunks (`git add -p`)
If your working tree contains both a bug fix and an unrelated cleanup, stage them into separate commits using patch mode (`git add -p`) and verify the exact staged diff with `git diff --cached` before running `git commit`.

---

## 3. Splitting Large Changes into Stacked PRs

Review defect detection drops by over 60% once a pull request exceeds **400–500 lines of changed code**. Break large features into a sequence of small, independently reviewable stacked PRs:

```text
PR #1 (180 lines): docs/schema — Add ADR-0008, OpenAPI 3.1 contract & DB migration
  └──> PR #2 (240 lines): feat(backend) — Implement Django service, selector & pytest suite
         └──> PR #3 (210 lines): feat(web) — Implement Angular Signal facade, UI & Playwright spec
```

### Rules for Stacked PRs
1. **Never Merge Broken Half-Features**: Every PR in the stack must pass CI 100% independently. Hide incomplete user-facing UI flows behind a feature flag or ship the dark backend service layer first before wiring the route.
2. **Separate Mechanical Changes from Logic**: Never mix a 40-file directory rename or code formatter upgrade in the same PR as a 20-line business rule change.

---

## 4. High-Signal Pull Request Description Blueprint

Every Pull Request description should give reviewers immediate context on **why**, **what**, and **how it was verified**:

```markdown
## Summary & Motivation
Explain the problem solved or capability added in 2–3 sentences. Link to the relevant issue or ADR (`Refs #142`, `ADR-0008`).

## Key Architectural Changes
- **`apps/billing/services.py`**: Added `settle_invoice()` with `select_for_update()` locking and transactional outbox event emission.
- **`apps/billing/api/views.py`**: Exposed `POST /api/v1/invoices/{id}/settlement` requiring `Idempotency-Key` header.

## Backwards Compatibility & Migration Risk
- **Database Migrations**: None | Safe additive nullable column (`0046_add_settlement_ref.py`).
- **API Contract**: Additive endpoint; zero breaking changes to existing `/api/v1/` consumers.

## Verification Evidence
- [x] `pytest apps/billing` — 38 passed in 1.42s (includes concurrent settlement & idempotency replay tests)
- [x] `ruff check apps/billing && mypy apps/billing` — 0 errors
```

---

## 5. Protocol for Receiving & Responding to Code Review Feedback

When addressing comments from human reviewers or automated review agents:

1. **Read & Verify Before Acting**:
   - Understand the underlying concern behind the comment.
   - Check the codebase to see if the reviewer's assumption holds true.
2. **When the Reviewer Is Right**:
   - Apply the fix across the flagged line **and check for sibling occurrences** in the same PR.
   - Add a unit/regression test if the comment caught a missed edge case.
   - Reply concisely with the commit SHA that resolved it (`Fixed in a1b2c3d — added organization_id filter and regression test`).
3. **When a Suggestion Would Break an Invariant (How to Push Back)**:
   - Never blindly apply a suggestion that introduces an N+1 query, removes a needed lock, or violates module boundaries just to silence a review thread.
   - Reply with objective evidence:
     > *"Keeping `.select_for_update()` here is intentional: without row locking, two concurrent settlement webhook retries can both read `status == 'ISSUED'` and double-credit the ledger (see `test_concurrent_settlement_idempotency` in `test_services.py:L88`)."*

---

## 6. Safe Rebasing, History Hygiene & Pre-Merge Checklist

- **Always Use `--force-with-lease`**: When updating a rebased feature branch, run `git push --force-with-lease` (never raw `--force`) so Git aborts if remote commits exist that you haven't fetched.
- **Squash Fixup Noise**: Before merging, clean up `"wip"`, `"fix typo"`, and `"address review"` commits via `git rebase -i origin/main` (or use Squash & Merge for single-unit PRs).
- **Pre-Merge Final Gate**:
  - [ ] Branch is up to date with `origin/main` with zero merge conflicts.
  - [ ] `git diff origin/main` contains zero debug logs, commented-out code, or unintended lockfile churn.
  - [ ] All CI checks and local verification commands exit `0`.
