VERDICT: PASS
CODE_FINGERPRINT: 763023252b59d013

## Summary
- **Round 1 findings**: all three are fixed, and each fix has a test.
  1. Schema names are matched with `fullmatch`. I called `validate_test_schema` directly: a trailing newline, a leading newline and a 64-character name are refused, and 63 characters are accepted.
  2. Naming `real_test_s57_converter.py` with `-m integration` now gives 4 skipped tests with a reason. `design.md`, `TESTS_GUIDE.md` and `SKILL.md` describe this correctly.
  3. `test_default_simplify_tolerance` checks the default of 0.0001, which matches the default in `geometry_utils.py:469`.
- **Other changes since round 1**: I found no blocking defect. A schema name in use is refused before any SQL runs and is released when its fixture ends. `drop_test_schema` no longer has an option to drop an untagged schema, so the code now matches "never dropped" in the spec.
- **Evidence repeated**: 466 unit tests pass with `-n auto` (14.5 s), and also without networking (16.4 s). With empty `DB_*` settings, all 126 integration tests skip, 62 of them through the guard. Five pins were added and none changed. Three Reference Tree integration modules use `require_tag=False`, as `design.md` says.
- **Replaced tests**: 17 old test function names are gone. I compared each with its replacement in the branch diff: 14 became parametrized cases with the same inputs and expected values, and three "not empty" checks became checks of actual content. I also read the diffs of the other ported core and utils tests and found no weakened test. The missing-plugin scenario now has an automated test.

## Findings
None.

## Notes
Non-blocking.

- **`SKILL.md` does not say that `test_enc_factory.py` is switched off**: `.claude/skills/integration-tests/SKILL.md` still presents it as runnable (lines 126-130, 180-181, 199-202 and 313), including a run time. The comment in `enc_factory.ipynb` recommends the same command. It is safe, but it only reports a skip. `TESTS_GUIDE.md` explains this; add one line to `SKILL.md`, or leave it to STORY-108.
- **Kept schemas can be replaced in the same run**: with `--keep-test-schemas`, a name is released when its test ends. A later test that uses the same base name then replaces the kept schema, so only the last one remains. STORY-108 should use a different base name per test, or the guide should mention this.
- **Cleanup stops at the first error** (`tests/conftest.py`, `_schema_factory`): if one drop fails, the fixture's remaining schemas stay behind. They are tagged, so the next run that uses the same names replaces them.
- **`test_integration_tests_are_found_when_requested`** checks that tests are found, but not that there are 126. I confirmed the number by hand.
- **`-m` check is a text search**: an expression such as `-m "not (integration and slow)"` still selects integration tests. The spec does not cover this case, and the guard still applies.
- **Generated rules**: `dev/rules/CLAUDE.md:76` still gives `pytest -v` as the integration command, and lines 31 and 71 name `core__real_data`. Onboarding generates this file and it is outside this card, so refresh it there.
- **Not checked**: the "shown failing first" claims, the individual random seeds, the list of packages installed in `nautical`, the trial compile itself, and anything that needs a live PostGIS. The schema fixtures are tested only with a stub connection.
