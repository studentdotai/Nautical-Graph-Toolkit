# Code Standards (`dev/rules/CODE_STANDARDS.md`)

> **Project-local rules take precedence over this file:** `/dev/rules-local/CODE_STANDARDS.md`

Coding conventions, typing, error handling, and security standards for **Nautical Graph Toolkit**.

## 1. Import Organization

Group imports at the top of each file in standard order with a blank line between groups:
1. Standard library imports (`pathlib`, `typing`, `os`, `sys`, etc.)
2. Third-party library imports
3. Local project imports

Avoid placing imports inside functions unless required to resolve circular dependencies.

## 2. Naming & Typing Conventions

- **Modules & Files**: `snake_case.py` (Python/Rust/Dart) or `kebab-case.ts` (TypeScript/Angular).
- **Classes & Types**: `PascalCase`.
- **Functions & Methods**: `snake_case` (Python/Dart/Rust) or `camelCase` (TypeScript/JS).
- **Constants**: `UPPER_SNAKE_CASE`.
- **Type Hints**: Use explicit type annotations on all function signatures and return values.

## 3. Documentation & Comments

- **Explain WHY, Not WHAT**: Code should be self-explanatory; comments explain architectural rationale, invariants, and tradeoffs.
- **Docstrings**: Document public classes, methods, and functions with arguments, return types, and raised exceptions.

## 4. Error Handling & Logging

- Raise specific, actionable exceptions (`ValueError`, `FileNotFoundError`, `ConnectionError`, or domain-specific exceptions) rather than generic `Exception`.
- Use structured module-level loggers (`logging.getLogger(__name__)`) in library modules.

## 5. Testing & Linting Standards

```bash
# Fast Unit Tests
pytest

# Full / Integration Tests
pytest -v

# Linting & Formatting
ruff check
```

## 6. Security Standards

- **Never commit credentials or secrets**: Use `.env` files (gitignored) and environment variables.
- **Parameterize all queries**: Never interpolate raw user strings into SQL or shell commands.
- **Enforce authorization & tenant boundaries**: Validate permissions and tenant scope on every data access path.
