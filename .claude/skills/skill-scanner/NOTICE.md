# NOTICE: skill-scanner

This skill is adapted from **`skill-scanner`** by Sentry, published in
[getsentry/skills](https://github.com/getsentry/skills) under `skills/skill-scanner/`.

- **Licence**: Apache License 2.0. The full text is in [LICENSE](LICENSE).
- **Copyright**: Copyright 2025 Functional Software, Inc. dba Sentry (as stated in the upstream `LICENSE`).
- **Retrieved**: local copy dated 2026-11-02 (no upstream commit SHA was available).
- **Adapted for Agent-Skills-VN**: 2026-11-28.

## Files

| File | Status |
|------|--------|
| `references/prompt-injection-patterns.md` | Unmodified |
| `references/permission-analysis.md` | Unmodified |
| `scripts/scan_skill.py` | Unmodified |
| `SKILL.md` | Modified (see below) |
| `references/dangerous-code-patterns.md` | Added by Agent-Skills-VN. Upstream `SKILL.md` names this file, but it was missing from the copy we received. It is our own work, not Sentry's. |
| `agents/openai.yaml` | Added by Agent-Skills-VN (OpenAI Codex metadata required by this library) |
| `LICENSE` | Copied from the upstream repository root |
| `NOTICE.md` | Added by Agent-Skills-VN |

## Changes to `SKILL.md`

1. Frontmatter `description`: appended a negative boundary ("Do not use for authoring or improving skills (use skill-architect) or auditing application code (use devsecops-and-code-auditing).") required by `scripts/validate_skills.py`.
2. Added a "Modified by Agent-Skills-VN" comment after the frontmatter and an attribution line under the title.
3. Added a "Concrete paths" paragraph with the script path inside this repo and in installed copies.
4. In the "Reference Files" table, turned the backticked file names into markdown links (required by `scripts/validate_skills.py`).

No other upstream wording was changed, so future upstream versions can be diffed and merged.
