# Frontmatter & Routing Engineering

## Table of Contents
- [1. Why the Description Is the Sole Router](#1-why-the-description-is-the-sole-router)
- [2. The 3-Part Router Description Formula](#2-the-3-part-router-description-formula)
- [3. Partitioning Sibling Skills on the Real Discriminator](#3-partitioning-sibling-skills-on-the-real-discriminator)
- [4. Hard Constraints & Vendor Compatibility Rules](#4-frontmatter-hard-constraints--vendor-compatibility-rules)
- [5. Menu Budget & Context Economy](#5-menu-budget--context-economy)
- [6. OpenAI Codex UI Metadata (`agents/openai.yaml`)](#6-openai-codex-ui-metadata-agentsopenaiyaml)
- [7. Deterministic Activation Smoke Testing](#7-deterministic-activation-smoke-testing)

---

## 1. Why the Description Is the Sole Router

Across Google Antigravity, Anthropic Claude Code, and OpenAI Codex (`agentskills.io`), the agent runtime **does not load `SKILL.md` bodies at session startup**. Instead, it injects a compact catalog of `name` + `description` pairs into the system prompt.

- **A perfect `SKILL.md` body behind a vague `description` never executes.**
- **A `description` that summarizes the workflow causes the agent to skip reading `SKILL.md`.** If the description says *"Run step A, then step B, then verify C"*, the model often treats the description itself as sufficient instruction and never loads the full skill body.
- **Under-triggering is the default failure mode on complex tasks.** Unless the description includes concrete user terminology (error codes, file names, framework APIs, symptom phrases), the model will attempt to solve the task from pre-training weights without activating the skill.

---

## 2. The 3-Part Router Description Formula

Every `description` must be written in **third-person** and structured into three distinct clauses within a **200–650 character** sweet spot (hard ceiling: **1,024 characters**):

```yaml
---
name: <skill-name>
description: >-
  <1. Capabilities & Tech Stack: Third-person action verbs + frameworks + outputs>.
  Use when <2. Positive Triggers: User symptoms, file types, error codes, tasks>.
  Do not use for <3. Negative Boundaries: Adjacent intents + owning sibling skill>.
---
```

### Clause 1: Capabilities & Tech Stack
Lead with strong third-person verbs (*"Architects, implements, and optimizes..."*, *"Audits and hardens..."*, *"Orchestrates..."*). Name the exact versions and ecosystems (e.g., `Django 5.x`, `Angular v17-19+ Signals`, `Flutter 3.x Riverpod`, `OWASP MASVS v2`, `OpenAPI 3.1`).

### Clause 2: Positive Triggers (`Use when...`)
Include the exact nouns, file names, and symptoms a human types into chat:
- **File & Artifact Names**: `settings.py`, `AndroidManifest.xml`, `Info.plist`, `pubspec.yaml`, `llms.txt`, `SKILL.md`, `evals.json`.
- **Error Codes & Runtime Symptoms**: `RenderFlex overflowed`, `N+1 QuerySet`, `403 CSRF Failed`, `pumpAndSettle timed out`.
- **Natural Developer Requests**: *"splitting oversized stories"*, *"reviewing a PR diff"*, *"setting up dev/staging/prod flavors"*.

### Clause 3: Negative Boundaries (`Do not use for...`)
Explicitly name adjacent intents that belong to sibling skills and cite the sibling skill by name so the router knows where to delegate:
- *"Do not use for core Django model/ORM schema design (use django-backend-architect) or Angular frontend code (use angular-modern-architect)."*

---

## 3. Partitioning Sibling Skills on the Real Discriminator

When two skills operate in the same technology stack or domain, **never partition them by vague topic labels** (e.g., "backend" vs. "API", or "testing" vs. "quality"). Partition them on the **operational discriminator** and place matching exclusions on **both** skills.

| Sibling Pair | Weak Partition (Causes Collisions) | Strong Discriminator (Zero Collision) |
| :--- | :--- | :--- |
| `django-backend-architect` vs. `django-rest-and-async-tasks` | "Django backend" vs. "Django APIs" | **Domain/ORM & DB layer** (`models.py`, `services.py`, migrations, QuerySet N+1) vs. **Transport & Async Worker layer** (DRF/Ninja serializers, OpenAPI 3.1, Celery/Redis tasks, JWT/CORS) |
| `flutter-architecture-and-state` vs. `flutter-adaptive-ui-and-polish` | "Flutter code" vs. "Flutter UI" | **Domain/Data/State & Navigation** (`Riverpod`, `BLoC`, `GoRouter`, `Dio`/`Drift` offline sync) vs. **Visual Layout, Theming & A11y** (`Material 3`, `Sliver`, `RenderFlex` overflow, animations, `ARB` l10n) |
| `product-discovery-and-prd` vs. `backlog-and-user-stories` | "Product management" vs. "Agile stories" | **Upstream Problem Framing & PRD** (JTBD, Opportunity Solution Trees, Pre-Mortem, Lean PRD) vs. **Downstream Slicing & Prioritization** (2D Story Maps, INVEST vertical slices, Gherkin `Given/When/Then`, RICE/WSJF) |
| `software-architecture-and-design` vs. `skill-architect` | "Architecture" vs. "Skills" | **Application System Boundaries** (Deep modules, `GLOSSARY.md`, ADRs, OpenAPI contracts) vs. **Agent Skill Engineering** (`SKILL.md`, progressive disclosure, trigger routing, subagent evals) |

### Guard Against Self-Blocking Exclusions
Always test every `Do not use for...` clause against the real scenarios the skill exists to serve.
- **Bad Exclusion**: *"Do not use when the project already has tests"* on a TDD skill (blocks adding regression tests to an existing codebase!).
- **Good Exclusion**: *"Do not use for isolating an unknown production crash before a reproduction hypothesis exists (use systematic-debugging-and-rca)."*

---

## 4. Frontmatter Hard Constraints & Vendor Compatibility Rules

| Field / Rule | Specification | Failure Consequence |
| :--- | :--- | :--- |
| **`name` Format** | Lowercase letters, digits, and single hyphens (`^[a-z0-9-]+$`), 1–64 chars, no leading/trailing/consecutive hyphens | Rejected by Anthropic & OpenAI skill loaders |
| **`name` Folder Match** | `name` in YAML must exactly match parent directory name (`skills/<category>/<name>/SKILL.md`) | Fails discovery and `validate_skills.py` |
| **No XML / Generic Tags in `description`** | Never write `<T>`, `Vector<T>`, `<Import>`, or `<script>` inside `description`. Write `"generic type T"` or `"Import element"` in words | Claude marketplace sync and strict XML/tag sanitizers reject the frontmatter |
| **Point of View** | Strictly third-person (*"Architects..."*, *"Use when..."*). Never first-person (*"I can"*) or second-person (*"You can use this to"*) | Confuses system prompt role injection |
| **Ending Punctuation** | Must end with `.` (never cut off mid-sentence at character limit) | Indicates silent truncation |

---

## 5. Menu Budget & Context Economy

Because every installed skill's `description` is concatenated into the system prompt menu, bloated descriptions degrade attention across **all** skills:
- Keep each `description` between **200 and 650 characters** (35–95 words).
- Avoid repeating the same buzzwords across synonyms; pack distinct technical nouns (framework names, file extensions, protocol numbers like `RFC 9457`, `OWASP MASVS v2`).

---

## 6. OpenAI Codex UI Metadata (`agents/openai.yaml`)

To ensure seamless compatibility with OpenAI Codex skill cards and invocation chips alongside Google Antigravity and Anthropic Claude Code, every skill must include `agents/openai.yaml`:

```yaml
interface:
  display_name: "Skill Architect"
  short_description: "Design, scaffold, audit, test, and package cross-vendor Agent Skills"
  default_prompt: "Use $skill-architect to design, scaffold, refactor, audit, or pressure-test an Agent Skill."
policy:
  allow_implicit_invocation: true
```

### Mandatory `agents/openai.yaml` Rules
1. `interface.display_name`: Clean Title Case human name (max 50 chars).
2. `interface.short_description`: 25–120 characters summarizing the capability for UI chips.
3. `interface.default_prompt`: Must explicitly include `$<skill-name>` (matching the folder and `SKILL.md` `name`).
4. `policy.allow_implicit_invocation`: Set to `true` for standard domain/workflow skills so the agent can activate them automatically when triggers match.

---

## 7. Deterministic Activation Smoke Testing

Before deploying a new skill or editing a `description`, verify that realistic user prompts route to the intended skill and do **not** route to rejected sibling skills using `scripts/audit_skill.py`:

```bash
python skills/agent-engineering/skill-architect/scripts/audit_skill.py \
  skills/agent-engineering/skill-architect \
  --siblings-root skills \
  --cases skills/agent-engineering/skill-architect/assets/evals-schema-template.json
```

If two sibling skills show high token overlap in `audit_skill.py`, sharpen their `Use when...` nouns and add explicit bidirectional `Do not use for... (use <sibling>)` exclusions.
