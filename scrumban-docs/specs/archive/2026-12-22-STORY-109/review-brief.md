# Review Brief: [STORY-109] Find the failing weight step quickly

## Summary
- **Change**: `tests/core/weights/`, with one test file per weight step, replaces `tests/core/test_weights.py` (2,484 lines). If a step stops working, its own file fails.
- **Nothing is lost**: each of the 142 old test functions has a counterpart: 100 are identical, 41 are changed but not weaker, and 1 is replaced by a stronger one. No covered line or branch is lost.
- **One test added** (2 cases): neither version noticed when static penalties or bonuses stopped working.
- **The toolkit itself does not change**: `git diff dev -- src` is empty.

| Change | File |
| :--- | :--- |
| 150 ported cases and 2 new ones | `tests/core/weights/` (7 test files, `conftest.py`) |
| Deleted | `tests/core/test_weights.py` |
| "Which step failed?" table | `tests/TESTS_GUIDE.md` |
| Example command, fixture note | `README.md`, `documentation/project/contributing.md`, `tests/core/conftest.py` |

## Auditor Verdicts

| Round | `verify-gate` | `auditor-code-spec` (sonnet) |
| :-: | :--- | :--- |
| 1 | PASS | CHANGES: scenario Q4 claimed for the whole configuration what was only checked for the layer list |
| 2 | PASS | CHANGES: scenario Q4 said no other file fails, but the zone tests also check dynamic weights |
| 3 (`a3f2e3b2715ea7fa`) | PASS: 1,013 tests in 122 s (limit 300 s) | PASS, no findings |

Both corrections changed only wording in the card and `tests/TESTS_GUIDE.md`; the tests are the same since round 1. After round 3, two wording notes of the auditor were applied to `tasks.md` and the spec.

## Assumptions Made
- **The steps were broken by a plugin outside the repository.** No permanent test repeats this check.
- **The integration tests were not run**, because neither they nor `src/` changed.

## For the Human
1. `specs/test-safety/spec.md`, the three Q4 scenarios. They differ from the card you approved: the step's own file fails, and other files can fail too if their tests use that step. Q4 also covers wrong configuration values now.
2. `tests/core/weights/test_static_weights.py`, `test_caution_and_safe_features_set_their_tier`: the only new test. It takes the expected value from the classification data, so it does not notice a wrong multiplier there.
3. `tests/TESTS_GUIDE.md`, "Weights: which step failed?": is the reading order useful to you?
4. **Left out, possible new story**: the audit found calculations that no weight test checks, such as `max_penalty`, `aggr_mode`, and the effect of static penalties and bonuses on dynamic weights. The list is in `proposal.md` under "Out of Scope".
