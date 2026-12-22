VERDICT: PASS
CODE_FINGERPRINT: 4f861d073bc9f5f9

## Summary
- **Round 2 finding is closed**: STORY-112 and `recipe.md` now say that `hazard_score` and `preference_score` exist only with `smooth_weights`, which is off by default (`graph_config.yml:100`). STORY-112 keeps the check for smooth graphs and has a scenario for it (2a).
- **Record of protected data**: works as described. I ran `prepare` in a scratch folder with a stub database. A new or missing schema, a changed table, a changed chart file and a damaged record (empty, cut off, wrong JSON, not UTF-8) each stop it before any SQL write, and the old record stays. `--accept-changes` records the new state, and the next normal run passes.
- **Current state**: `prerequisites` and `results` report OK, with 12,461 nodes and 48,516 or 97,032 edges in both backends. There is no `graph` schema. I recalculated the weight, sounding, bearing, edge end and `wt_static_sources` differences in `recipe.md`; all match.
- **STORY-108**: correct and well scoped. Its known points match the data and the code, including the missing protection of `ngt_source_routes_test`. The integration tests in both trees do not compare `source_id`, `target_id` or source names between backends, so it does not have to wait for STORY-113 or STORY-114.
- **STORY-110 to STORY-114**: the causes in STORY-110 and STORY-112 to STORY-114 match the code, and the stories do not overlap. For STORY-111 I confirmed only that the function exists, and rely on the measurements from round 2. The card changes nothing in `src`, `tests`, `scripts` or `config`.

Not run, as instructed: the build, `prepare` against the project, the PostGIS workflows and the integration tests.

## Findings
None.

## Notes
Non-blocking, most useful first.

1. **STORY-108: leftover test schemas stop the recipe.** The list of schemas covers every schema except the recipe's own three. Schemas kept by `--keep-test-schemas`, left by an interrupted test run, or in use by a test run at the same time would make `prepare` or `results` report a problem. This is safe, but misleading once tests and recipe are used together. Suggested fix: when the script moves into the project, ignore schemas that carry the `ngt-pytest` comment.
2. **STORY-108, scenario 3 names the wrong schema.** It protects "the `graph` schema", but the story itself moves the graphs to `ngt_source_graph_test`. Name that schema instead.
3. **STORY-114 changes a default result.** GeoPackage graphs made in `mem` mode with default options will no longer name their source layers. The exports in `weight_optimization.py:265` and `:354` read `wt_static_sources`, so they may lose this data unless `include_sources` is on. I did not trace who uses them. The story should mention this and ask for a changelog entry.
4. **Two errors still end in a traceback** instead of a `PROBLEM` line: `results` when `data/enc_west.gpkg` is missing (`FileNotFoundError`, reproduced), and a record with all four keys but wrong value types (for example `"tables": []`). Both happen without any write.
5. **ADR**: none needed for this card. STORY-111 changes node positions in large PostGIS graphs, so consider a short record there.
6. **About this audit**: `sessions` reported another active session twice, then OK three times. The first report may have been my own read-only query; I did not identify the second. The scratch folder was shared with another process. My scripts used the general names `q.py`, `stub.py` and `proj/` there and may have replaced files of the same name. If the other audit reports odd stub results, repeat that check.
