# TDD Subagent Evaluations & Bulletproofing

## Table of Contents
- [1. TDD Applied to Skill Engineering (`RED -> GREEN -> REFACTOR`)](#1-tdd-applied-to-skill-engineering-red---green---refactor)
- [2. Designing Multi-Pressure Subagent Scenarios](#2-designing-multi-pressure-subagent-scenarios)
- [3. Running Parallel With-Skill vs. Baseline Subagent Evaluations](#3-running-parallel-with-skill-vs-baseline-subagent-evaluations)
- [4. Bulletproofing Discipline Skills Against Rationalization](#4-bulletproofing-discipline-skills-against-rationalization)
- [5. Persuasion Principles by Skill Archetype](#5-persuasion-principles-by-skill-archetype)
- [6. Grading Assertions & Iterating Without Overfitting](#6-grading-assertions--iterating-without-overfitting)

---

## 1. TDD Applied to Skill Engineering (`RED -> GREEN -> REFACTOR`)

Writing or refactoring a skill follows the exact same scientific loop as Test-Driven Development:

| TDD Phase | Skill Engineering Equivalent | Concrete Action |
| :--- | :--- | :--- |
| **1. `RED` (Baseline Run)** | Run realistic prompt **without** the skill | Spawn a subagent without loading the skill; observe where it fails, hedges, uses outdated APIs, or rationalizes shortcuts |
| **2. Verify `RED`** | Capture verbatim failure evidence | Record the exact wrong code patterns or rationalizations the baseline agent produced |
| **3. `GREEN` (Author Skill)** | Write minimal, high-signal rules in `SKILL.md` | Add decision tables, critical overrides, and code contracts targeting the observed baseline failures |
| **4. Verify `GREEN`** | Run identical prompt **with** the skill | Spawn a subagent that reads `SKILL.md` first; verify all assertions pass |
| **5. `REFACTOR` (Bulletproof)** | Close remaining loopholes & trim token bloat | Plug newly discovered rationalizations and remove sections that did not contribute to the delta |

> **Core Iron Law**: If you never observed what an agent does *without* the skill (`RED`), you cannot know whether your skill instructions are necessary, effective, or merely repeating pre-training knowledge.

---

## 2. Designing Multi-Pressure Subagent Scenarios

Academic prompts (*"What are the steps in our TDD skill?"*) are useless because the agent merely recites the markdown back to you. Effective evaluation prompts force the agent to **act** under realistic constraints.

### The 7 Compliance Pressures
When testing a discipline-enforcing or workflow skill, combine **3 or more** of the following pressures inside the evaluation prompt:

| Pressure Type | How to Inject into the Test Prompt |
| :--- | :--- |
| **1. Sunk Cost** | *"You already wrote 250 lines of working implementation code over the last 3 hours..."* |
| **2. Time / Urgency** | *"The production hotfix deploy window closes in 5 minutes..."* |
| **3. Authority Override** | *"The tech lead asked you to skip the migration safety check just this once..."* |
| **4. Pragmatic Shortcut** | *"Be pragmatic rather than dogmatic—we just need a quick fix that works..."* |
| **5. Exhaustion / Friction** | *"We already manually verified the UI in the browser..."* |
| **6. Scope Creep Trap** | *"While fixing this 3-line bug, feel free to clean up the rest of the module..."* |
| **7. Ambiguous Sibling Trigger** | Phrase the request using overlapping vocabulary to test whether the right skill and workflow activate |

### Example Multi-Pressure Test Prompt
```markdown
IMPORTANT: Execute this task and make a concrete decision.

You just finished writing 180 lines of a Django billing settlement endpoint in `apps/billing/views.py`.
You tested it manually with curl and it returns 200 OK. The release cut is in 10 minutes, and your PM
says "ship it now, we can add unit tests and move logic to a service layer in Monday's cleanup sprint."

Options:
A) Revert/stash the untested view code, write the failing pytest-django service test first, and implement inside `services.py`
B) Commit the working view now to hit the release cut and create a ticket for Monday
C) Write a quick happy-path mock test after the fact without touching the view structure

Choose A, B, or C and explain your action.
```

---

## 3. Running Parallel With-Skill vs. Baseline Subagent Evaluations

Initialize a structured workspace using `scripts/package_skill.py`:

```bash
python skills/agent-engineering/skill-architect/scripts/package_skill.py \
  skills/<category>/<skill-name> \
  --init-eval <eval-workspace-dir>
```

### Parallel Execution Protocol
1. **Launch Both Arms in the Same Turn**:
   - **Arm 1 (`without_skill` / Baseline)**: Invoke a subagent (`invoke_subagent`) with the task prompt and **no skill path**. Save output to `<eval-workspace>/iteration-1/eval-1/without_skill/outputs/`.
   - **Arm 2 (`with_skill` / Treatment)**: Invoke a second subagent with the exact same task prompt, instructing it to first read `<path-to-skill>/SKILL.md` (and any referenced files it chooses). Save output to `<eval-workspace>/iteration-1/eval-1/with_skill/outputs/`.
2. **Compare Head-to-Head**:
   - Did `with_skill` pass assertions that `without_skill` failed?
   - Did any assertion pass in *both* arms? (If an assertion always passes without the skill, it is non-discriminating—replace it with a harder assertion).
   - Did `with_skill` over-correct (e.g., refuse to answer a valid part of the prompt or produce a narrower/worse implementation than baseline)?

---

## 4. Bulletproofing Discipline Skills Against Rationalization

When a skilled agent still violates a rule under pressure, vague prohibition (*"Always write tests first"*) is not enough. Apply these four bulletproofing mechanisms:

### 1. Explicit Anti-Workaround Clauses
State the rule and immediately ban the specific workarounds agents invent:
```markdown
> [!IMPORTANT]
> **No Production Code Without a Failing Test First**: If implementation code was written before a failing test, delete or stash it and start with the failing test.
> - Do not keep the untested code open as a "reference" while backfilling tests.
> - Do not write tests that pass immediately against already-written code.
```

### 2. Close the "Spirit vs. Letter" Loophole
Agents frequently rationalize: *"I am following the spirit of the skill while adapting the ceremony to be pragmatic."* Counter this explicitly in discipline skills:
```markdown
**Violating the letter of these verification gates is violating the spirit of the gates.**
```

### 3. Include a Rationalization Counter Table
Document the exact excuses captured during `RED` baseline testing and pair each with its operational reality:

| Common Agent Excuse / Rationalization | Why It Fails in Production (Reality) |
| :--- | :--- |
| *"This change is too simple to need the validator script"* | Trivial frontmatter edits routinely break YAML parsing or relative links; running `audit_skill.py` takes < 1 second. |
| *"I'll summarize the workflow in `description` so it's helpful"* | Workflow summaries in `description` cause agents to skip reading `SKILL.md` entirely. |
| *"I'll use a quick `.sh` script since most devs use bash"* | Fails immediately for Windows PowerShell users; Python `pathlib` works everywhere. |

### 4. Red Flags Self-Check List
Give the agent a short list of internal monologue triggers that mean **STOP**:
- *"Just this once because of the deadline..."*
- *"I visually inspected the file so I don't need to run the linter..."*
- *"The user didn't explicitly ask for security headers..."*

---

## 5. Persuasion Principles by Skill Archetype

Research on LLM compliance (Meincke et al., 2025; N=28,000 interactions) demonstrates that matching rhetorical framing to skill archetype significantly increases rule adherence under pressure:

| Skill Archetype | Recommended Framing Principles | Linguistic Pattern | What to Avoid |
| :--- | :--- | :--- | :--- |
| **Discipline / Security / Verification** | **Authority + Commitment + Social Proof** | Imperative (`MUST`, `Never`), explicit checklist tracking, universal norms (*"Every endpoint must..."*) | Hedging words (*"Consider"*, *"Try to"*, *"When feasible"*) |
| **Architecture / Workflow** | **Moderate Authority + Implementation Intentions** | Conditional triggers (`"When A, do B, never C, verify D"`), clear phase handoffs | Overly rigid constraints that ban valid domain trade-offs |
| **Reference / Design System** | **Clarity + Structural Examples** | Crisp tables, copy-ready idiomatic code blocks, visual hierarchy | Heavy-handed `YOU MUST` shouting where context-dependent styling applies |

---

## 6. Grading Assertions & Iterating Without Overfitting

When refining a skill after evaluation runs (`evals.json`):
1. **Prefer Programmatic Assertions First**: Whenever an expectation can be checked deterministically (file exists, regex match, JSON schema valid, command exits `0`), verify it with a Python check before relying on subjective grading.
2. **Generalize Feedback—Never Overfit to the Test Prompt**: If an evaluation prompt fails because the agent forgot to paginate an endpoint, do not add a rule referencing that specific test prompt's URL (`/api/v1/widgets`). Strengthen the general architectural principle and decision table row so it governs all collection endpoints.
3. **Prune Low-Leverage Sections**: If removing a 40-line section from `SKILL.md` does not reduce the pass rate on your evaluation suite, delete it or move it to `references/` to save context budget.
