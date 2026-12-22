# Stack Gates & Review Patterns (Python/Django, TypeScript/Angular, Dart/Flutter)

Stack add-on for `code-review-and-delivery`. Use these only when the project documents no commands of its own in `dev/rules/WORKFLOW.md`, or as review patterns when the diff touches one of these stacks.

## Contents
1. [Default Pre-Merge Gates by Stack](#1-default-pre-merge-gates-by-stack)
2. [High-Signal Review Patterns by Stack](#2-high-signal-review-patterns-by-stack)
3. [Baseline Gates to Offer When a Python Project Has None](#3-baseline-gates-to-offer-when-a-python-project-has-none)

## 1. Default Pre-Merge Gates by Stack

```bash
# 1. Python / Django Gate
ruff check . && ruff format --check . && mypy apps/ && pytest

# 2. TypeScript / Angular Gate
pnpm run lint && pnpm run typecheck && pnpm run test -- --watch=false

# 3. Dart / Flutter Gate
flutter analyze --fatal-infos && dart format --output=none --set-exit-if-changed . && flutter test
```

## 2. High-Signal Review Patterns by Stack

### 1. Python / Django (Tenant Scoping & Locking Verification)
Always reject unscoped queries and unlocked balance/state transitions during review:

```python
# REJECT IN REVIEW [P0 - Blocker]: Unscoped lookup + unlocked state mutation
def approve_payout(payout_id: UUID) -> Payout:
    payout = Payout.objects.get(id=payout_id)  # IDOR: missing organization_id filter!
    payout.status = Payout.Status.APPROVED
    payout.save()
    return payout

# APPROVE IN REVIEW: Tenant-scoped, row-locked, explicit update_fields
@transaction.atomic
def approve_payout(*, payout_id: UUID, organization_id: UUID, actor_id: UUID) -> Payout:
    payout = (
        Payout.objects.select_for_update()
        .filter(organization_id=organization_id)
        .get(id=payout_id)
    )
    payout.approve(actor_id=actor_id)
    payout.save(update_fields=["status", "approved_by_id", "approved_at", "updated_at"])
    return payout
```

### 2. TypeScript / Angular (Subscription Leaks & Race Safety)
Flag manual `.subscribe()` calls inside components that lack cleanup or cancellation:

```typescript
// REJECT IN REVIEW [P1 - Critical]: Uncleaned subscription & race condition on rapid filter change
ngOnInit(): void {
  this.route.queryParams.subscribe(params => {
    this.api.searchOrders(params['q']).subscribe(res => this.orders = res);
  });
}

// APPROVE IN REVIEW: Declarative RxJS switchMap + takeUntilDestroyed() or Signal toSignal()
readonly orders = toSignal(
  this.route.queryParams.pipe(
    map(params => params['q'] ?? ''),
    distinctUntilChanged(),
    switchMap(query => this.api.searchOrders(query)),
  ),
  { initialValue: [] },
);
```

### 3. Dart / Flutter (Mounted Guard & Immutable State)
Verify that async callbacks guard `context.mounted` and never mutate collection fields in-place:

```dart
// APPROVE IN REVIEW: Explicit context.mounted guard after async boundary
Future<void> onConfirmSettlementPressed(BuildContext context) async {
  final result = await ref.read(settlementControllerProvider.notifier).settle();
  if (!context.mounted) return;
  if (result.isFailure) {
    ScaffoldMessenger.of(context).showSnackBar(
      SnackBar(content: Text(result.failure.userMessage)),
    );
  }
}
```

## 3. Baseline Gates to Offer When a Python Project Has None

Only **offer** this baseline: show it, explain it, and add it after the user agrees. Never install tools or commit config silently. Checked against ruff 0.17, uv 0.9 and pre-commit.

```bash
uv add --dev ruff mypy pytest pre-commit
```

```toml
# pyproject.toml
[tool.ruff]
target-version = "py312"
line-length = 100

[tool.ruff.lint]
select = ["E", "F", "W", "I", "B", "UP", "S", "BLE", "PTH"]   # S = Bandit security rules, BLE = blind except
[tool.ruff.lint.per-file-ignores]
"tests/**" = ["S101"]                                          # assert is fine in tests

[tool.mypy]
python_version = "3.12"
strict = true
warn_unused_ignores = true

[tool.pytest.ini_options]
addopts = "-ra --strict-markers"
testpaths = ["tests"]
```

```yaml
# .pre-commit-config.yaml (then run: pre-commit autoupdate --freeze, to pin each hook to a commit SHA)
repos:
  - repo: https://github.com/astral-sh/ruff-pre-commit
    rev: <pinned>
    hooks:
      - id: ruff-check
        args: [--fix]
      - id: ruff-format
  - repo: https://github.com/gitleaks/gitleaks
    rev: <pinned>
    hooks:
      - id: gitleaks
```

Gate command once adopted:

```bash
uv run ruff check . && uv run ruff format --check . && uv run mypy src/ && uv run pytest
```

Adopting on an existing codebase:

- Expect a backlog. A first run usually reports dozens of style findings (49 on a small RAG repo when this was written). Fix `S`, `B` and `F` findings first; apply the safe automatic fixes (`ruff check --fix`) in their own commit, separate from behaviour changes.
- If the backlog is too large, adopt in steps: start CI with `--select S,F,B`, then widen.
- Start mypy with `strict = false` on legacy modules (`[[tool.mypy.overrides]]`) rather than sprinkling `# type: ignore`.
- Each `# noqa: S...` or `# nosec` needs a reason on the same line.
- Record the chosen commands in `dev/rules/WORKFLOW.md`, so later reviews run the project's own gates (Phase 4 of `SKILL.md`).
