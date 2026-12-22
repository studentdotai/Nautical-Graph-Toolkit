VERDICT: PASS
CODE_FINGERPRINT: e2034c05696561cd

## Summary
- **Schema safety**: the shared fixtures check the name before any SQL, create and tag in one transaction, and check the name and tag again before dropping. Parallel workers get separate names. `_pg_safety.py` is identical to the Reference Tree version.
- **Keeping integration tests out**: both layers work (the `pytest.ini` default and the `tests/conftest.py` hook). `pytest -n auto` passes 461 tests; `-m integration` collects 126 of 587.
- **Guard for old modules**: the list of five is complete for the modules pytest collects by default. I read the PostGIS code in the other three (`test_bearing_cross_backend`, `test_buffer_methods`, `test_buffer_geometry_utils`): they only run `SELECT` queries. The existing `--setup-plan` test confirms that no fixture is set up for the five.
- **Dependencies and config**: `requirements.txt` gains five pins and changes none. There is no library code change and no production schema migration.
- **Later stories**: directory-based markers already cover `tests/core/weights/` (STORY-109) and `tests/utils_integ/`. The snapshot fixtures for STORY-103 can be added without restructuring.

## Findings
None.

## Notes
Settle before or during STORY-108:
1. **`tests/_pg_safety.py:103`**: `drop_test_schema(..., require_tag=False)` drops an untagged `_test` schema. The spec and `TESTS_GUIDE.md:62` say this never happens. It is not blocking because only unit tests use the option, the fixtures always require the tag, and the docstring states the exception. However, three Reference Tree modules that STORY-108 would port use it, and `test_enc_factory` there uses a name without a worker id. Either remove the option, or describe the exception in the spec and require proof that the schema did not exist before the run.
2. **`tests/conftest.py`, `_schema_factory`**: `pg_test_schema("graph")` and `pg_session_schema("graph")` give the same name in one worker. The second call would drop the first schema while it is in use, because it looks like a tagged leftover. Two separate runs without xdist also share the `main` names. Use distinct names, or refuse a name already created in the session.
3. **`tests/conftest.py`, cleanup loop**: if one drop fails, the remaining schemas are not dropped. There is also no lock timeout, so an open transaction in a test could block cleanup.
4. **`tests/_pg_safety.py:24`**: `$` with `.match` accepts a trailing newline (`'ports_main_test\n'` passes); use `fullmatch`. Names over 63 bytes also pass. PostgreSQL shortens them, so cleanup would not find the schema and would leave it behind. Neither case can drop a production schema.
5. **Protected names** come from the config files only. Schemas set through `POSTGIS_ENC_SCHEMA` or `POSTGIS_GRAPH_SCHEMA` are not included; the suffix and tag checks still apply.
6. **`tests/utils/test_suite_selection.py`, `test_integration_tests_are_found_when_requested`** accepts only `tests/core_integ/`. It will fail when the first test is added to `tests/utils_integ/`.

Documentation:
7. **`real_test_s57_converter.py`**: `design.md` and `TESTS_GUIDE.md:51` say pytest does not collect it. That holds for folder runs, but naming the file with `-m integration` collects 4 tests, and the integration-tests `SKILL.md` gives that command. From reading the code, those tests write GeoPackage files, not PostGIS, so the stated database risk applies only to `deep_test_s57_workflow.py`. `SKILL.md` also names a test that does not exist (`::test_small_enc`).
8. **`enc_factory.ipynb`** still suggests `pytest tests/core_integ/test_enc_factory.py`, which now selects nothing.
9. **Outside this card's files**: `MEMORY.md:18` and `dev/rules/CLAUDE.md:76` give `pytest -v` as the integration command; it now runs only unit tests. `dev/rules/CLAUDE.md` and `REPO_MAP.md` still name `core__real_data`. Refresh them through onboarding.

Other:
10. `test_buffer_methods.py` and `test_buffer_geometry_utils.py` have `graph.` and `enc_west.` fixed in their SQL, so the schema settings do not affect them.
11. A short ADR on the two test tiers and the `ngt-pytest` tag would help, because later stories depend on both.

**How this was checked**: database variables were emptied for every pytest run, and no integration test was run directly. The unit suite itself starts two read-only integration files without data. I did not repeat the run with networking disabled or check the claim about the 17 merged tests. Collecting `deep_test_s57_workflow.py` by name created an empty `deep_test_results.log` in the repository root (its import opens a log file); I deleted it.
