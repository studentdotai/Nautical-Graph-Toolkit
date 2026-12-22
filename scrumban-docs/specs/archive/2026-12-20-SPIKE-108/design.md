# Technical Design: [SPIKE-108]

## 1. Interface Contract (locked before parallel work starts)

**Files in the card folder**
- `recipe.md`: prerequisites, commands, run times, file sizes, counts, and the answer to the 0.3% question.
- `recipe/workflow_config.yml`: the workflow settings, passed with `--config`. `config/workflow_config.yml` is not changed.
- `recipe/build_test_graphs.sh`: runs all steps.
- `recipe/check_recipe.py`, with four commands. Each exits with 0 when all is well, and otherwise names each problem and exits with 1.
  - `prerequisites`: charts, scripts, database and free disk space; for anything missing, where to get it.
  - `sessions`: other active database sessions.
  - `prepare`: after the prerequisites, records the state of the protected data, then creates the three schemas empty and marks them with a comment.
  - `results`: compares both copies of the graph, and the protected data with the baseline.

**Steps of the recipe**
1. Check the prerequisites and record the baseline.
2. Run `maritime_graph_postgis_workflow.py` for a small area near San Francisco, saving the fine graph to GeoPackage and PostGIS.
3. Copy the GeoPackage to the path in `test_config.yml`.
4. Run `maritime_weights_workflow.py` on both copies, for `weights` and `weights_open`.
5. Check the results, and compare the weighted graphs with `compare_graphs.py` and `compare_weights.py`.

**Outputs.** File and table names are the ones already in `config/test_config.yml`.

| What | Where |
| :--- | :--- |
| Undirected graph | `data/test_files/fine_graph_test_graph.gpkg`; `fine_graph_test_graph_nodes` and `_edges` |
| Weighted graphs, GeoPackage | `data/compare_graphs/test_graph_directed_mem_v22w.gpkg` and `_v22o.gpkg` |
| Weighted graphs, PostGIS | `test_graph_directed_postgis_v22w` and `_v22o` |
| Schemas | `ngt_source_graph_test`, `ngt_source_grid_test`, `ngt_source_routes_test` |

**Size target**: under 50,000 possible grid points, so PostGIS does not split the area, and less than 1 GB for everything kept.

**Why new schema names**: the PRD allows writes only to schemas ending in `_test`. STORY-108 then changes `graph_schema` in `test_config.yml`. From that point `_pg_safety.py` protects the schema, so no test can drop it.

**The 0.3% question**: build the small area separately with each workflow, then compare the area to fill, the number of points and the node coordinates. Repeat with an area above 50,000 points. This separates the effect of the area from the effect of splitting. For the large area, the two graphs from STORY-101 were used, so no `ngt_compare_*_test` schema was needed.

## 2. Data, Security & Failure Notes
- **Writes to the database**: only the three schemas above. The settings file is checked for them before every run. An existing schema with one of these names but without the recipe's comment stops the run.
- **Protected data**: `enc_west` in PostGIS is compared before and after by row count and content checksum per table, and `data/enc_west.gpkg` by checksum. The `graph` schema must still not exist.
- **Other sessions**: `maritime_weights_workflow.py` closes every other active session when it starts. The recipe therefore runs its PostGIS steps one at a time and stops if somebody else is active. During development this closed one session, which was the recipe's own.
- **Record of protected data**: kept between runs. `prepare` stops if the charts or the list of schemas no longer match it, unless `--accept-changes` is given.
- **Chart file**: the GeoPackage steps open it for writing, so they get a copy.
- **Credentials**: read from `.env` by the existing scripts. The check script never prints them.
- **Repeated runs**: the recipe replaces its own tables and files. A second full run must give the same counts.
- **Kept or removed**: the final graphs and schemas stay for STORY-108. Temporary outputs and the schemas of the 0.3% comparison (`ngt_compare_*_test`) are removed at the end.
- **Memory**: `maintenance_work_mem` is lowered from 4 GB to 1 GB for this small graph.
- **Time limit**: if matching graphs are not reached after two hours of work, the card reports what was found and stops.

**Telemetry**: not applicable; this library collects none.

## 3. Verification Command
`ruff check --isolated --select E9,F63,F7,F82 src tests scripts && pytest tests/core tests/utils`

This is the board's quality check and shows that nothing else broke. The recipe itself is verified by two full runs and `check_recipe.py results`; their output is recorded in `recipe.md`.
