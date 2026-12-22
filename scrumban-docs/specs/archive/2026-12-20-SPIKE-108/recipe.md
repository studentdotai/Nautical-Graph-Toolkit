# Recipe: matching test graphs in GeoPackage and PostGIS

Builds one small graph near San Francisco, stores it in both backends, and creates the weighted graphs that the integration tests expect. Tested on 2026-12-19.

## Before you start

- The `nautical` environment, and `DB_*` in `.env`.
- The 47 charts in `data/test_files/ENC_SET_TEST`. They are in the repository as `data/ENC_SF_LA_SET.7z`.
- The same charts imported as the PostGIS schema `enc_west` and as `data/enc_west.gpkg`.
- 3 GB of free disk space.
- **Nobody else using the database.** The weights workflow closes all other active sessions when it starts (`STORY-110`). The recipe stops if it finds one, but cannot protect a query that starts just after the check. Idle connections, such as an open pgAdmin window, are not affected.

Check it without changing anything:

```bash
python <recipe folder>/check_recipe.py prerequisites
```

It lists everything that is missing and where to get it.

## Build

From the project folder:

```bash
bash <recipe folder>/build_test_graphs.sh
```

This takes about 6 minutes on 16 cores. It can be run again at any time, also after a failed run, without cleanup. While it runs, and after a failed run, the graphs are incomplete: do not use them until a run ends with `Done`.

| Step | Time |
| :--- | :-: |
| Record the protected data, create empty schemas | 3 s |
| Undirected graph, saved to both backends | 1 min 27 s |
| Four weighted graphs | 3 min 20 s |
| Check the results | 4 s |
| Compare the weighted graphs | 40 to 50 s |

If a step fails, the script names the log in `output/test_graphs/logs/`. The last comparison is for information only and never stops the run. The workflows also write logs to `scripts/logs/`.

If the charts or the list of schemas changed since the last run, the script stops, because an earlier run could be the cause. If you made the change yourself, run `check_recipe.py prepare --accept-changes` once and build again. This command also empties the three recipe schemas, so the PostGIS graphs are gone until the build ends.

## Result

| Graph | Nodes | Edges | GeoPackage | PostGIS tables (`_nodes`, `_edges`) |
| :--- | :-: | :-: | :--- | :--- |
| Undirected | 12,461 | 48,516 | `data/test_files/fine_graph_test_graph.gpkg` (16 MB) | `fine_graph_test_graph` |
| Weighted, `weights` | 12,461 | 97,032 | `data/compare_graphs/test_graph_directed_mem_v22w.gpkg` (40 MB) | `test_graph_directed_postgis_v22w` |
| Weighted, `weights_open` | 12,461 | 97,032 | `data/compare_graphs/test_graph_directed_mem_v22o.gpkg` (42 MB) | `test_graph_directed_postgis_v22o` |

- The tables are in `ngt_source_graph_test` (680 MB). `ngt_source_grid_test` (2 MB) and `ngt_source_routes_test` (48 kB) hold helper data. All three carry the comment `ngt-test-graph-recipe`; the recipe replaces only schemas with that comment.
- Nodes and edges have the same numbers in both backends: edge `fid` in the GeoPackage is `id` in PostGIS. In the undirected GeoPackage, the edge column `id` is one lower than `fid`.
- Settings are in `recipe/workflow_config.yml`, a copy of `config/workflow_config.yml` with each change marked `recipe`.

## What was checked

| Check | Result |
| :--- | :--- |
| Complete runs | Five, one of them directly after a failed run. Same counts each time |
| Same content | Between the first two complete runs, all values were identical. Only the row order of exported PostGIS files changes |
| Working data | The content of all 114 tables of `enc_west`, its indexes and `data/enc_west.gpkg` are unchanged. No `graph` schema was created |
| A failing step | With stub programs: a failed graph or weighting step names its log and the script stops, after weighting steps that run at the same time have finished; a failed comparison does not stop the run |
| `prepare` | Stops if the chart file or the list of schemas changed since the last run, or if its record is damaged |
| `prerequisites` | Names missing charts, scripts, chart file and database. Refuses a schema that does not end in `_test` or was not created by the recipe |
| `sessions` | Reports another active session |
| `results` | Reports a removed edge, changed chart data and a new schema |
| Integration tests on the final graphs, read-only connection | 64 passed in `test_bearing_cross_backend`, `test_buffer_methods` and `test_buffer_geometry_utils` |

**Limit of the last line**: the two buffer files did not compare anything with PostGIS. Their SQL names the schema `graph`, which does not exist here. They then leave PostGIS out and still pass. `STORY-108` must fix this.

## Differences between the weighted graphs

All columns and the geometry of all edges were compared. Nodes, geometry and every column not listed here are the same in both backends. Only the weighted GeoPackage files have the helper column `_idx_id`. The undirected graphs differ only in the edge `id` described above.

| Compared | Edges that differ | Details |
| :--- | :-: | :--- |
| `weights` and `weights_open`, same backend | 0 | In the columns that both have. 2 columns exist only with `weights`, 31 only with `weights_open` |
| GeoPackage and PostGIS, final weight | 154 of 97,032 (0.16%) | `adjusted_weight`, `penalty_factor`, `wt_zone_penalty` and `ft_buffer_zone_dist`. The edges are placed in different coastal zones (3, 4 or 12 NM) |
| GeoPackage and PostGIS, `ft_sounding_point` | 16 | Two have 3.0 m and 2.7 m. For the other 14 only one backend has a depth: 8 only in GeoPackage, 6 only in PostGIS. A numeric tolerance does not cover these |
| GeoPackage and PostGIS, bearings | 15,406 | `dir_edge_fwd`, and `dir_diff` on 2,852 edges. Up to 1 degree, the rounding step |
| `source_id` and `target_id` | 48,516 | Empty in PostGIS on every reverse edge. A defect (`STORY-113`) |
| `wt_static_sources`, only in `weights` graphs | 23,718 | GeoPackage names the chart layers behind the weight; PostGIS names none. A defect (`STORY-114`). On all other edges both name no layer, but the empty text is written differently |

Why the zones and depths differ was not examined.

`compare_graphs.py` gives these results: `schema` fails, because it expects `hazard_score` and `preference_score`. These columns exist only when `smooth_weights` is on; it is off by default and in this recipe. `dtypes` warns about `source_id` and `target_id` and wrongly calls the values identical. The difference in `wt_static_sources` is not reported. All three are in `STORY-112`. The other checks pass.

## Why separately built graphs differ by 0.3%

In STORY-101 the backends gave 371,849 nodes (GeoPackage) and 372,893 (PostGIS).

1. **Main cause: PostGIS splits large areas.** Above 50,000 possible points it divides the area into 4, 9 or 16 regions, and each region starts its own grid. That graph has 16 regions, with four different row positions and four different column positions. 312,005 PostGIS nodes do not lie on the GeoPackage grid. Filling the same PostGIS area with one grid gives 371,878 nodes, so splitting adds 1,015 of the 1,044 extra nodes (`STORY-111`).
2. **Small cause: points exactly on an edge of the area.** Rounding decides whether such a point is inside, and the backends round differently. This also happens in small areas:
   - Base graph of this recipe, built separately: 15,942 and 15,914 nodes. The 28 extra GeoPackage nodes all lie on the eastern edge.
   - Fine graph, built separately: 12,620 and 12,461 nodes. The gap comes from one column on a vertical edge (x = -122.71333), with 218 nodes in GeoPackage and 56 in PostGIS. The areas also start 0.00005 degrees apart, which changes the count by a few nodes at most.

The logs of STORY-101 also show different numbers of possible points (1,009,125 and 977,218). The scripts calculate them differently, and the two areas differ a little. This does not explain the 0.3%: only 14 PostGIS nodes have no GeoPackage node nearby.

**Conclusion**: graphs built separately will not match. Tests that compare backends must use one graph saved to both, as this recipe does.
