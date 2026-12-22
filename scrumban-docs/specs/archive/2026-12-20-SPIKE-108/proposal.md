---
story_id: SPIKE-108
parent_prd: PRD-2026-001
board_column: verification
class_of_service: standard
complexity: medium
surfaces: [backend, infra]
capabilities: [test-graphs]
base_branch: dev
git_branch: story/SPIKE-108
audit_round: 3
round_limit: 3
est_agent_min: 35
est_human_min: 15
started_at: 2026-12-19
rework_note: ""
---

# Proposal: [SPIKE-108] Generate matching test graphs

## Summary
- Deliver a tested recipe that builds one small graph and stores it in both GeoPackage and PostGIS, with matching node and edge counts.
- The recipe also creates the weighted graphs in `data/compare_graphs/` that the integration tests expect.
- Explain why the graphs built separately in STORY-101 differ by about 0.3%.
- It writes only to three new PostGIS schemas ending in `_test`. `enc_west` is only read.
- No production code changes. A defect found on the way becomes its own story.

- **Parent PRD**: `PRD-2026-001` (REQ-04) | **Class of Service**: `standard` | **Complexity**: `medium`
- **Persona & JTBD**: As a Maintainer, when I prepare the integration tests, I want to build the same small test graph in both backends with documented commands, so I can run STORY-108 without undocumented steps.

## Why
The integration tests need `fine_graph_test_graph.gpkg`, the same graph in PostGIS, and weighted graphs in `data/compare_graphs/`. None of them exists here, and no document says how to make them. STORY-108 cannot start without them.

What is known before starting:
- **Where the name comes from**: the workflow names a graph `{mode}_graph_{name_suffix}`. Mode `fine` with suffix `test_graph` gives `fine_graph_test_graph`.
- **How to get matching graphs**: the PostGIS workflow can save the same graph to a GeoPackage and to PostGIS in one run. Building once and saving twice should give equal counts.
- **Why separate builds differ (assumption before the work; see `recipe.md` for the answer)**: in STORY-101, GeoPackage gave 371,849 nodes and PostGIS 372,893. The logs show two differences. The area to fill was not the same size (1,009,125 and 977,218 possible points). PostGIS also splits areas above 50,000 points into regions.
- **Charts**: `enc_west` holds the same 47 charts as `data/test_files/ENC_SET_TEST`, and so needs no import.
- **Database**: the PostGIS database has no `graph` schema today, although `config/test_config.yml` names it.

## What Changes
- **ADDED**: `recipe.md`, its workflow settings, and scripts that build the graphs and check prerequisites and results, all in the card folder
- **ADDED**: the generated graphs, which git ignores
- **MODIFIED**: the STORY-108 backlog entry gets the results and the open points from STORY-102
- **ADDED**: five backlog stories for defects found: STORY-110 to STORY-114

## Out of Scope
- Moving the recipe into `tests/TESTS_GUIDE.md`, changing `config/test_config.yml` and porting integration tests (STORY-108)
- Making separately built graphs identical. If the cause is a defect, it becomes a story.

## Capabilities & Disjoint File Ownership
- **Capability Affected**: `test-graphs` (`scrumban-docs/specs/capabilities/test-graphs/spec.md`)
- **Files / Modules Owned**:
  - `scrumban-docs/specs/changes/SPIKE-108/`
  - `scrumban-docs/backlog/PRD-2026-001-backlog.md` (only the STORY-108 entry and any new defect story)
