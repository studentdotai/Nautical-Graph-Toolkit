# Review brief: [STORY-102] Run the tests without touching PostGIS

## Summary
- Plain `pytest` runs only the 466 unit tests, in 9 to 18 seconds. Integration tests run only when `-m` names `integration`.
- Five old test files that can replace or drop PostGIS tables (62 tests) are skipped until STORY-108 replaces them.
- New shared fixtures create test schemas and drop only those that end in `_test`, are not named in the config files and carry the test tag.
- `tests/core__real_data` is now `tests/core_integ`. The updated unit tests come from the Reference Tree.
- Five packages were added to `requirements.txt`; no existing pin changed. Nothing under `src/` changed.

## Auditor verdicts

| Lens | Round 1 | Round 2 |
| :--- | :--- | :--- |
| Code and spec | CHANGES: three findings, all fixed | PASS, no findings |
| Architecture | PASS, no findings | PASS, no findings |

Gate: PASS, round 2, fingerprint `763023252b59d013`.

## Assumptions Made
- Integration tests were never run against the database. With an empty `DB_NAME`, all 126 skip. The schema fixtures were tested only with a stub connection; STORY-108 will be their first real use.
- The Reference Tree's option to drop an untagged schema (`require_tag=False`) was removed, because the spec says such a schema is never dropped.
- `documentation/project/devlog.md` keeps the old folder name because it is history. `dev/rules/CLAUDE.md` and `REPO_MAP.md` are generated, so onboarding must refresh them.

## For the Human
Look at:
1. `tests/_pg_safety.py` and `_schema_factory` in `tests/conftest.py`: which schemas may be created and dropped.
2. `pytest_collection_modifyitems` in `tests/conftest.py` and `tests/core_integ/conftest.py`: what runs and what is skipped.
3. `tests/TESTS_GUIDE.md`: the test commands and rules.

Open points, none blocking:
- **STORY-108, porting**: three Reference Tree modules use `require_tag=False`. `S57Advanced(overwrite=True)` recreates the schema and loses the tag, so cleanup then refuses it. Create the schema with `pg_test_schema` and convert with `overwrite=False`.
- **STORY-108, cleanup**: if one drop fails, the fixture's other schemas stay until the next run. Two separate integration runs at the same time would use the same schema names.
- **STORY-108, kept schemas**: with `--keep-test-schemas`, a later test that uses the same base name replaces the kept schema.
- **Documentation**: the integration-tests `SKILL.md` does not say that `test_enc_factory.py` is switched off. Two messages printed by `enc_factory.ipynb` still show a command that selects no tests.
- **Manual script**: naming `deep_test_s57_workflow.py` in pytest creates an empty `deep_test_results.log`.
