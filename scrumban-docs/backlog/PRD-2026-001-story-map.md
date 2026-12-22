# Story map: PRD-2026-001

Ranked stories with acceptance criteria: `PRD-2026-001-backlog.md`.

**Personas**: Route Planner (runs the graph workflow), Maintainer (ships releases), Upgrader (changes library versions).

| | 1. Load charts and ports | 2. Build and weight a graph | 3. Find a route | 4. Use and share the route | 5. Verify and release |
|:--|:--|:--|:--|:--|:--|
| **Steps** | Install, import, update | Grid, graph, weights | Search, smooth | Export, store, check depth | Test, snapshot, release |
| **Slice 0: v0.1.6 skeleton** | `101` Create graphs on a fresh install | `101` Create graphs on a fresh install | `101` Create graphs on a fresh install | — | `102` Run the tests without touching PostGIS |
| **Slice 1: v0.1.6** | — | `104` Keep chart attributes correct on pandas 3<br>`107` Classify every chart layer correctly<br>`109` Find the failing weight step quickly<br>`110` Weigh a graph without closing other database sessions | `105` Respect one-way edges when searching for a route | `106` Export a detailed route to GeoPackage | `103` Verify upgrades against real chart data<br>`SPIKE-108` Generate matching test graphs<br>`108` Check a release against real PostGIS |
| **Slice 2: v0.1.7 must have** | `201` Update charts from a list of files<br>`202` Keep every feature when charts update | `203` Create a grid from any GeoPackage chart set<br>`204` Create a PostGIS grid when layers are missing<br>`205` See how a GeoPackage graph was made<br>`206` See how a PostGIS graph was made | — | — | — |
| **Slice 3: v0.1.7 should have** | `209` Keep the port list in PostGIS | `111` Get one regular grid from a large PostGIS graph<br>`113` Find both ends of every edge in a weighted PostGIS graph<br>`114` Get the same source details from both backends<br>`115` Compare chart numbers the same way on every backend | — | `207` Open and save RTZ routes<br>`208` See a route as a table and a corridor<br>`210` Keep routes in PostGIS<br>`211` Check chart depths along a route | `112` Trust the result of `compare_graphs.py` |

- **Slice 0** proves the whole path: a fresh install creates a graph, and a safe test command confirms it. `STORY-101` spans the first three activities.
- **Slice 1** completes v0.1.6: defect fixes and the test safety net, with no new public API.
- **Slice 2** holds the P0 requirements of v0.1.7.
- **Slice 3** holds the P1 requirements, four defects found by `SPIKE-108` (`STORY-111` to `STORY-114`), one found in the review of `STORY-104` (`STORY-115`), one found by `STORY-108` (`STORY-116`) and tests found missing in the audit of `STORY-109` (`STORY-117`). If v0.1.7 runs out of capacity, drop these first, starting from the bottom of the ranking.
