VERDICT: CHANGES
CODE_FINGERPRINT: d0eb60f0f2f7fe34

## Summary
- The round 2 commit changes only wording: the spec, proposal, tasks and `tests/TESTS_GUIDE.md`, plus card files. No test or `src/` file changed, and `git diff dev -- src` is empty. The 152 weight tests pass.
- The round 1 finding is resolved. The new scenario holds: a wrong value for each of the four zones, changed one at a time, fails `test_zone_penalties.py`, and `blocking_threshold` values from 0.5 to 998.9 fail `test_dynamic_weights.py`.
- The other broken steps tried (layer list returned empty, tier rules, enrichment, static blocking, penalty, bonus, zone penalties, `WeightsOpen` static columns, PostGIS table names) fail only the file of their step.
- One claim in the first Q4 scenario is false for the dynamic weights step: `test_zone_penalties.py` fails as well. This is not new in the round 2 commit; the step was already in the round 1 scenario, and round 1 did not report it.
- Mutations were applied at runtime by a pytest plugin in the scratchpad. The repository code was not edited.

## Findings
1. scrumban-docs/specs/changes/STORY-109/specs/test-safety/spec.md:24-26 [blocking] The scenario says that when the result of dynamic weights is missing, no file other than `test_dynamic_weights.py` and `test_weights_open.py` fails. Three tests in `test_zone_penalties.py` call `calculate_dynamic_weights_gdf` and check its `penalty_factor`. Two ways of removing the result of `BaseWeights.calculate_dynamic_weights_gdf` contradict the scenario:
   - Return the input edges unchanged: 24 failures, in `test_dynamic_weights.py` (18), `test_weights_open.py` (3) and `test_zone_penalties.py` (3).
   - Return neutral factors (blocking 1, penalty 1, bonus 1, `adjusted_weight` equal to `weight`): `test_dynamic_weights.py` (8) and `test_zone_penalties.py` (2: `test_compliance_zone_none_fallback_uses_wt_zone_penalty`, `test_compliance_zone_per_zone_selective`).

   The counts in `tasks.md` (dynamic 4, open 1) differ from both, so they come from a narrower change and do not support the claim for a missing result. The scenario becomes a permanent requirement at archive. Fix (wording only):
   - `spec.md:26`: "**THEN** the file for that step fails, and no other file fails, except `test_weights_open.py` when the broken step is shared with `WeightsOpen`, and `test_zone_penalties.py` when the broken step is dynamic weights".
   - `tests/TESTS_GUIDE.md:187-189`: add that if `test_zone_penalties.py` fails together with `test_dynamic_weights.py`, look at `test_dynamic_weights.py` first, because the zone tests also check how dynamic weights use the zones.
   - `proposal.md:47` and the "Dynamic weights" row of the broken-steps table in `tasks.md` record measurements. Either rerun with the whole dynamic result removed and record what fails, or keep the rows and state which narrower change they describe.

## Notes
All non-blocking.
- "Layer list" is ambiguous (`spec.md:24`, `proposal.md:43`). The claim holds when the layer list step returns an empty list. With `static_layers` removed from the configuration or set to `[]`, all 152 tests pass, because the fallback is used. `proposal.md` "Out of Scope" already discloses this. Since the scenario becomes permanent, consider "the layer list step returns an empty list" in the same edit.
- When the configuration loads as `{}`, `test_zone_penalties.py` (1) fails as well as `test_base_weights.py`. The new sentence in `TESTS_GUIDE.md` speaks of a wrong value only; "a wrong or missing value" would cover this too.
- `blocking_threshold` is also the fallback factor for `lndare` in static weights when no classification is found. A too low value fails no test in `test_static_weights.py`; the scenario holds for dynamic weights, its main user.
