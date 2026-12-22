VERDICT: CHANGES
CODE_FINGERPRINT: 0ea473ca73dbdf9b

## Summary
- The port holds: 142 old test functions (100 identical, 41 changed and none weaker, 1 replaced by a stronger one), 152 cases, the mapping in `design.md` is correct, and no covered line or branch is lost (7 lines and 5 branches gained).
- 152 cases pass with networking disabled and a minimal environment. `git diff dev -- src` is empty, ruff passes, and the ported files match the Reference Tree except for the added test.
- The added test failed for every penalty and bonus mutation tried: not applied, wrong value, applied to all edges, and penalty and bonus swapped.
- The example commands and the fixture note in the docs are correct.
- One gap: scenario Q4 does not hold for the configuration step.

## Findings
1. scrumban-docs/specs/changes/STORY-109/specs/test-safety/spec.md:23-26 and tests/TESTS_GUIDE.md:179 [blocking] Q4 says that when configuration returns wrong results, the file for that step (`test_base_weights.py`) fails and no other file fails except `test_weights_open.py`. Mutations in a scratch copy of `src/` contradict this:
   - `blocking_threshold` read as 500.0: only `test_dynamic_weights.py` fails (`test_tier1_blocking_grounding`), and `test_base_weights.py` passes.
   - Configuration loaded as `{}` (what `load_config` returns when loading raises): `test_zone_penalties.py` (`test_apply_zone_penalties_gdf_maps_distances`) fails as well as `test_base_weights.py`.

   The card broke only the layer list (`tasks.md`, "Configuration: layer list"). The scenario becomes a permanent requirement at archive. Fix, either way:
   - Narrow Q4 and the `TESTS_GUIDE.md` table or note to what holds, for example that wrong configuration values can also fail the file of the step that uses them.
   - Or check the configured constants in `test_base_weights.py` and make the dynamic and zone tests independent of the default configuration.

## Notes
All non-blocking.
- No weight test fails for these mutations: `max_penalty`, the UKC restricted penalty or `aggr_mode` changed in configuration; the fallback used instead of the configured layer list; `exp` penalty aggregation turned into `max`; depth aggregation `min` turned into `max`; static penalty, static bonus or deep-water bonus ignored in dynamic weights; smooth-mode hazard ignored. The old file also passes with each of these except the layer-list fallback, which was not run against it, so the port lost nothing there. "The file for that step fails" is therefore true only for some kinds of breakage; consider wording Q4 accordingly while fixing finding 1.
- `test_chart_attributes.py` catches the depth aggregation mutation. For the other mutations, the rest of the unit suite gave no conclusion: the scratch copy lacked some files, so several tests could not run.
- `tests/core/weights/test_static_weights.py:92`: the expected value is read from the classifier, so the test does not detect a wrong multiplier in the classification data. For `fairwy` the multiplier is 1, so a constant 1.0 would also pass.
- `proposal.md:35-46`: "150" and "all 150 tests pass" describe the package before the added test; the final count is 152.
