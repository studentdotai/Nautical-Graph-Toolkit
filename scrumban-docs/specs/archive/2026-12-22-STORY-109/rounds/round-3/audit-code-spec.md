VERDICT: PASS
CODE_FINGERPRINT: a3f2e3b2715ea7fa

## Summary
- Since round 2 only wording changed: under `tests/` and `src/`, `git diff HEAD~1 HEAD` touches `tests/TESTS_GUIDE.md` only, and `git diff dev -- src` is empty. The uncommitted card changes are the board column, a timeline event and this round's folder.
- The round 2 finding is resolved. The general rule in Q4 is true: with the result of each listed step removed, the file of that step failed, and the other failing files hold tests that use that step (zone and `WeightsOpen` tests for dynamic weights, `WeightsOpen` and layer pre-load tests for static weights). The pre-load cases in `test_enrichment.py` fail when the static step does not run, not when only its columns are removed.
- The new static scenario is true: static blocking, penalty and bonus, each held neutral alone, fail `test_static_weights.py`.
- The guide's reading order held in every run where several files failed: the first failing file in the listed order was that of the broken step, including a configuration that loads as `{}`.
- The rows of the new results table in `tasks.md` name the right files; the "columns missing" row for static weights (13 / 15 / 4) reproduces exactly when `BaseWeights._apply_static_weights_core_gdf` returns its input unchanged. The unbroken package passes (152 cases). Mutations were applied at runtime by a pytest plugin in the scratchpad; repository code was not edited. The full unit suite is covered by the round 3 gate (1013 passed).

## Findings
None.

## Notes
1. [non-blocking] `scrumban-docs/specs/changes/STORY-109/tasks.md:12` (task 3.1): it still says the guide states that `test_weights_open.py` can also fail. The guide now says this as a general rule about files whose tests use the result, without naming that file.
2. [non-blocking] `scrumban-docs/specs/changes/STORY-109/specs/test-safety/spec.md:26` and `tests/TESTS_GUIDE.md:187`: "tests use the result of that step" is slightly narrow for the four pre-load cases in `test_enrichment.py:225-272`, which check layer loading and the calculator call of static weighting rather than its output. "Use that step" would be more exact.
