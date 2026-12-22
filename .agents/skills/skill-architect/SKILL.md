---
name: skill-architect
description: >-
  Designs, scaffolds, audits, pressure-tests and packages cross-vendor Agent Skills (Claude
  Code, Antigravity, Codex) with progressive disclosure and router-grade frontmatter. Use
  when creating or refactoring a SKILL.md, fixing under-triggering or sibling collisions in
  descriptions, running subagent pressure tests or packaging .skill archives. Do not use for
  application architecture (use software-architecture-and-design) or application tests (use
  tdd-and-test-engineering).
---

# Skill Architect

> [!IMPORTANT]
> **Critical Skill Authoring Overrides**
> 1. **The Description is the Router**: The runtime only reads `name` and `description` at session startup. Write `description` strictly in **third-person**, lead with active verbs, include concrete user symptoms/file types/error codes, and enforce explicit bidirectional boundaries (`Use when...` and `Do not use for... (use <sibling>)`). Never include XML or generic angle-bracket tags (e.g., `<T>`, `<Import>`) in `description`.
> 2. **Write for Baseline Delta, Never Textbook Prose**: Every skill is evaluated head-to-head against the same model with no skill loaded. Delete any explanation or API signature the base model already produces unaided. Encode *decisions* using `"When A, do B, never C, verify D"` tables and explicit output contracts.
> 3. **Enforce Three-Level Progressive Disclosure**: Keep `SKILL.md` under **500 lines** (ideally 150–300 lines) as a procedural router. Push deep reference manuals (>100 lines with a `## Table of Contents`) into `references/*.md` linked directly from `SKILL.md` (1 level deep, Unix forward slashes `/` only).
> 4. **Cross-Platform Python First (`scripts/*.py`)**: All bundled automation and helper scripts must be written in zero-dependency Python 3.10+ (`pathlib`, `argparse`, `json`, `re`, `zipfile`) so they execute identically across Windows, macOS, and Linux without bash/PowerShell lock-in.
> 5. **Pressure-Test Discipline Skills via TDD (`RED -> GREEN -> REFACTOR`)**: If you have not watched a subagent fail or rationalize a shortcut *without* the skill (`RED`), you do not know if the skill enforces the right guardrails (`GREEN`).

---

## When to Use & Scope Boundaries

Activate this skill whenever creating a new Agent Skill, distilling a completed workflow into a reusable skill, auditing skill quality or trigger boundaries, or evaluating skill compliance with subagents.

| Task or Need | Action / Delegate To |
| :--- | :--- |
| Creating, refactoring, auditing, testing, or packaging an Agent Skill (`SKILL.md`, `references/`, `scripts/`, `agents/openai.yaml`) | **Stay in `skill-architect`** |
| Onboarding a project workspace (`CLAUDE.md`, `AGENTS.md`, `dev/rules/`, `scrumban-docs/specs/`, `.memsearch/`, and installing skills) | Delegate to `onboarding` |
| Selecting or configuring agent memory systems (`MemSearch`, `Milvus`, `Ollama` embeddings, `Honcho` user modeling) | Delegate to `memory-systems-advisor` |
| Designing application module boundaries, ADRs, domain glossaries, or OpenAPI 3.1 contracts | Delegate to `software-architecture-and-design` |
| Writing application unit, integration, or Playwright E2E tests (`pytest`, `Vitest`, `flutter test`) | Delegate to `tdd-and-test-engineering` |
| Executing root-cause analysis on application runtime bugs or stack traces | Delegate to `systematic-debugging-and-rca` |
| Reviewing application pull requests or managing git worktrees | Delegate to `code-review-and-delivery` |
| Auditing a third-party or downloaded skill for prompt injection, malicious scripts or excessive permissions | Delegate to `skill-scanner` |

---

## Core Workflow

### Phase 1: Capture Intent, Mine Context & Calibrate Degrees of Freedom
1. **Mine Conversation History First**: If the user says *"turn what we just did into a skill"*, extract the tools invoked, sequence of commands, edge-case corrections, and input/output formats from the transcript before asking questions.
2. **Choose Entry Mode**:
   - **Fast-Track Mode**: User supplied clear requirements, source notes, or an existing skill to refactor -> proceed directly to Phase 2. If that source is a third-party skill (for example from `external-skills-read-only/`), scan it with `skill-scanner` before reusing any of its text or scripts.
   - **Guided Interview Mode**: User supplied only a rough topic -> ask 2–3 targeted questions covering target triggers, boundary exclusions, and expected output artifacts.
3. **Classify Archetype & Calibrate Degrees of Freedom**:

| Skill Archetype | Primary Goal | Degree of Freedom | Required Structural Anchor |
| :--- | :--- | :--- | :--- |
| **1. Discipline / Guardrail** | Prevent shortcuts under pressure (e.g., TDD, security auditing, pre-merge verification) | **Low–Medium** (bright-line rules, no exceptions) | `> [!IMPORTANT]` iron laws + Rationalization Counter Table (`Excuse` vs. `Reality`) |
| **2. Procedural Workflow** | Multi-phase orchestration across tools or lifecycle stages (e.g., PRD, debugging, sprint planning) | **Medium** (phased sequence + decision gates) | Numbered phase workflow + `"When A, do B, never C, verify D"` decision tables |
| **3. Tool / Automation** | Deterministic file generation, validation, or API/CLI execution | **Low** (exact scripts, minimal parameter drift) | Composable Python 3.10+ scripts in `scripts/*.py` + exact CLI invocation examples |
| **4. Architecture / Standard** | Framework conventions, deep module design, or UI design system patterns | **Medium–High** (heuristics + idiomatic code contracts) | Good vs. Bad code comparisons + progressive disclosure into `references/*.md` |

---

### Phase 2: Engineer the Router Frontmatter & Partition Sibling Boundaries
The `description` field (max 1024 chars, recommended 250–650 chars) is the sole routing signal loaded into the system prompt at startup.

1. **Draft the 3-Part Third-Person Description**:
   - **Sentence 1 (Capabilities & Stack)**: Start with a strong third-person present-tense verb (*"Architects..."*, *"Audits..."*, *"Orchestrates..."*) naming the exact frameworks, specifications, and artifacts produced.
   - **Sentence 2 (`Use when...` Positive Triggers)**: Include phrases a developer or PM actually types—error codes, file extensions, CLI names, and symptom descriptions.
   - **Sentence 3 (`Do not use for...` Negative Boundaries)**: Partition against adjacent sibling skills using the **real discriminator** (and name the sibling skill in parentheses).
2. **Verify Frontmatter Hygiene**:
   - `name` matches parent directory name (`^[a-z0-9-]+$`, max 64 chars).
   - Zero XML/HTML/generic tags (`<T>`, `<script>`) in `description`.
   - Zero first-person or second-person pronouns (*"I can"*, *"You should"*).

```yaml
---
name: example-domain-architect
description: >-
  Architects and validates event-driven outbox pipelines, idempotent consumers,
  and dead-letter replay workflows in Python/Django and Celery. Use when
  designing transactional outbox tables, debugging duplicate webhook delivery,
  or implementing idempotency keys. Do not use for synchronous DRF serializer
  CRUD (use django-rest-and-async-tasks) or core ORM schema migrations (use
  django-backend-architect).
---
```

---

### Phase 3: Scaffold & Author for Baseline Delta
1. **Scaffold the Skill Structure**:
   Run the cross-platform Python scaffolder to generate `SKILL.md`, `agents/openai.yaml`, `references/`, and optional `assets/` or `scripts/`:
   ```bash
   python skills/agent-engineering/skill-architect/scripts/scaffold_skill.py <skill-name> \
     --target-root skills/<category> \
     --display-name "<Human Title>" \
     --short-description "<25-120 char UI summary>" \
     --description "<Full router description with Use when... and Do not use for...>" \
     --references <ref-slug-1>,<ref-slug-2>
   ```
2. **Author `SKILL.md` for Positive Baseline Delta**:
   Follow the 7-section canonical template in [assets/skill-md-template.md](assets/skill-md-template.md):

| Baseline Failure Mode | Authoring Countermeasure in `SKILL.md` |
| :--- | :--- |
| Model lists 4 plausible options instead of deciding | Replace prose paragraphs with a `"When A, do B, never C, verify D"` decision table |
| Model produces unstructured or inconsistent output | Define a concrete **Output Contract** (exact section headers, table columns, or file path) |
| Model over-engineers trivial inputs (e.g., 12-section report for 1 file) | Add **Output Scaling Rules** (full template for complex tasks; concise direct output for small inputs) |
| Model rewrites working code or acts before measuring | Add explicit **Stop-Conditions & No-Op Rules** (when to leave compliant code untouched) |
| Model halts and asks user for file paths already in the workspace | Never mark discoverable repo paths as required user inputs; instruct the agent to discover them |

3. **Build Level 3 Resources (`references/`, `assets/`, `scripts/`)**:
   - Any reference file exceeding 100 lines must start with `## Table of Contents` so a partial read (`head -100`) exposes the full file structure.
   - Link every file in `references/`, `assets/`, and `scripts/` directly in the `SKILL.md` routing table with an explicit **"Read / Run when..."** condition.
   - Write helper scripts in Python (`scripts/*.py`) using `pathlib.Path` and `argparse` so they run cleanly on Windows, macOS, and Linux.

---

### Phase 4: Run Deterministic Audit & Trigger Collision Checks
Execute both the deep skill auditor and the repository-wide validator before testing or shipping:

```bash
# 1. Deep audit of the skill (structure, baseline-delta signals, health score 0-100, and sibling trigger overlap)
python skills/agent-engineering/skill-architect/scripts/audit_skill.py \
  skills/<category>/<skill-name> \
  --siblings-root skills

# 2. Validate the entire repository skill catalog
python scripts/validate_skills.py

# 3. Install/sync the skill into the active workspace discovery directory
python scripts/install_skills.py --skill <skill-name> --target .agents/skills --force
```

---

### Phase 5: Execute TDD Subagent Evaluation & Package (`RED -> GREEN -> REFACTOR`)
For discipline-enforcing skills, complex workflows, or skills with verifiable output contracts:

1. **Initialize the Evaluation Workspace**:
   ```bash
   python skills/agent-engineering/skill-architect/scripts/package_skill.py \
     skills/<category>/<skill-name> \
     --init-eval <eval-workspace-dir>
   ```
2. **Run Parallel Subagent Comparisons (`RED` Baseline vs. `GREEN` With-Skill)**:
   - Launch two subagents in the same turn on realistic user prompts (combining 3+ pressures such as sunk cost, tight deadline, and pragmatic shortcuts for discipline skills):
     - **Baseline (`without_skill`)**: Subagent executes the prompt without reading the skill. Document verbatim rationalizations or structural omissions.
     - **Test (`with_skill`)**: Subagent reads `SKILL.md` and executes the identical prompt.
3. **Refactor & Bulletproof Loopholes**:
   - If the `with_skill` run rationalizes a bypass or misses an assertion, add the exact excuse to the skill's **Gotchas / Rationalization Counter Table** and re-verify.
4. **Package for Distribution (Optional)**:
   ```bash
   python skills/agent-engineering/skill-architect/scripts/package_skill.py \
     skills/<category>/<skill-name> \
     --output-dir dist --format skill
   ```

---

## Reference Library (Progressive Disclosure)

Load the specific reference guide, template, or script below based on your current authoring phase:

| Reference / Asset / Script | Read or Run When... |
| :--- | :--- |
| [references/frontmatter-and-routing-engineering.md](references/frontmatter-and-routing-engineering.md) | Crafting or optimizing `SKILL.md` YAML frontmatter, fixing under-triggering, partitioning sibling skills on true discriminators, or configuring `agents/openai.yaml`. |
| [references/baseline-delta-and-degrees-of-freedom.md](references/baseline-delta-and-degrees-of-freedom.md) | Writing or refactoring `SKILL.md` body content to beat the unskilled baseline model, designing decision tables, scaling output contracts, or writing cross-platform Python `scripts/`. |
| [references/tdd-subagent-evals-and-bulletproofing.md](references/tdd-subagent-evals-and-bulletproofing.md) | Designing `RED -> GREEN -> REFACTOR` subagent pressure tests, writing quantitative `evals.json` assertions, or bulletproofing discipline skills against model rationalization. |
| [assets/skill-md-template.md](assets/skill-md-template.md) | Creating a new `SKILL.md` manually and needing the canonical 7-section markdown blueprint. |
| [assets/evals-schema-template.json](assets/evals-schema-template.json) | Setting up structured test cases and assertions for baseline vs. with-skill subagent benchmarking. |
| [scripts/scaffold_skill.py](scripts/scaffold_skill.py) | Generating a new compliant skill directory (`SKILL.md`, `agents/openai.yaml`, `references/*.md`) from the CLI. |
| [scripts/audit_skill.py](scripts/audit_skill.py) | Auditing a skill or repository for standard compliance, health score (`0–100`), sibling trigger collisions, or activation test cases. |
| [scripts/package_skill.py](scripts/package_skill.py) | Initializing an evaluation workspace (`--init-eval`) or packaging a validated skill into a `.skill` / `.zip` archive (`--output-dir`). |

---

## Common Gotchas & Anti-Patterns

1. **Summarizing the Workflow Inside `description`**: If the frontmatter `description` summarizes the step-by-step how-to, agents will follow the 2-sentence summary instead of reading `SKILL.md`. Keep `description` strictly focused on **what capabilities the skill provides** and **when/when not to trigger it**.
2. **Textbook Restatements (Zero Baseline Delta)**: Filling `SKILL.md` with generic explanations (*"What is REST?"*, *"How Git branches work"*) wastes context tokens and scores zero improvement over the base model. Only document decisions, non-obvious failure modes, and domain-specific invariants.
3. **Exclusion Clauses That Lock Out Valid Use Cases**: Writing `"Do not use when project already uses Angular Signals"` on an Angular skill blocks post-migration refactoring requests. Always test `Do not use for...` clauses against the full lifecycle of user requests.
4. **Chained Reference Links (`SKILL.md -> refA.md -> refB.md`)**: Agents rarely follow multi-hop markdown links. Every file in `references/` must be linked directly in `SKILL.md`'s Reference Library table (One-Level-Deep Rule).
5. **OS-Specific Shell Scripts or Windows Backslash Paths**: Hardcoding `.sh` bash scripts, `.ps1` PowerShell scripts, or `references\guide.md` backslashes breaks cross-platform teams. Always use forward slashes (`/`) in Markdown links and Python (`pathlib.Path`) for executable scripts.
6. **Weak "Consider / Try To" Language in Discipline Skills**: Under time or sunk-cost pressure, models treat *"Consider writing a test first"* as optional. Use explicit, non-negotiable rules (`> [!IMPORTANT]`) paired with a rationalization counter table.

---

## Verification & Completion Checklist

Before declaring a new or updated skill complete, verify all of the following:

- [ ] **Router Frontmatter Validated**: `name` matches folder name (`^[a-z0-9-]+$`, $\le 64$ chars); `description` ($\le 1024$ chars) is third-person, free of XML tags, and contains explicit `Use when...` and `Do not use for...` boundaries.
- [ ] **Progressive Disclosure Budget Met**: `SKILL.md` is $< 500$ lines; all `references/*.md` files are linked directly from `SKILL.md` using forward slashes; references $> 100$ lines include a `## Table of Contents`.
- [ ] **OpenAI Codex Metadata Synced**: `agents/openai.yaml` exists with valid `display_name`, `short_description` (25–120 chars), and `default_prompt` containing `$<skill-name>`.
- [ ] **Deterministic Audits Pass (`0` Errors)**: Both `python skills/agent-engineering/skill-architect/scripts/audit_skill.py <skill-dir> --siblings-root skills` and `python scripts/validate_skills.py` pass with zero errors.
- [ ] **Workspace Installed & Synced**: Skill is installed into `.agents/skills/<skill-name>` via `python scripts/install_skills.py --skill <skill-name> --target .agents/skills --force`.
