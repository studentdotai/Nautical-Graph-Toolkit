VERDICT: PASS
CODE_FINGERPRINT: 763023252b59d013

## Summary
- **Schema names**: `fullmatch` and the 63-character limit close round-1 note 4. Valid names are ASCII only, so characters equal bytes. Both checks run before any SQL.
- **`require_tag` removed**: the code now matches the spec, which says an untagged schema is never dropped. No caller remains in this repository. STORY-108 still has a workable route (note 1).
- **In-use registry**: a name is added only after the create transaction commits, and released at teardown before the drops. A failed create or drop therefore does not block the name. Each xdist worker has its own registry, and the worker id in the name keeps workers apart.
- **Manual scripts**: tests in both files get a skip mark before fixtures run. Normal runs still do not find the files.
- **Compatibility**: no change under `src/` in the whole card, and no production schema migration. 466 unit tests pass with `-n auto`; `-m integration` collects 126 of 592.

## Findings
None.

## Notes
For STORY-108:
1. **How to port the `require_tag=False` modules**: `design.md` says they must be adapted, but not why or how. `S57Advanced(overwrite=True)` drops and recreates the schema (`src/nautical_graph_toolkit/utils/db_utils.py:65-68`), which removes the tag. Cleanup then raises an error and leaves an untagged schema, which every later run refuses until someone removes it by hand. The route that fits the rules is to create the schema with `pg_test_schema` and run the converter with `overwrite=False`, which uses `CREATE SCHEMA IF NOT EXISTS` and keeps the tag. A test of `overwrite=True` itself needs a step that restores the tag, and a plan for interrupted runs (STORY-108 scenario 4). Add this to the STORY-108 card.

`tests/conftest.py`, still open from round 1:
2. **Cleanup loop (line 222)**: if one drop fails, the remaining schemas are not dropped. I confirmed this with a stub. The leftovers are tagged, so the next run that uses the same names replaces them. There is also no lock timeout.
3. **Separate runs**: the registry covers one process. Two pytest runs without xdist at the same time both use `main` names, and one can drop the other's schema. `TESTS_GUIDE.md:62` ("only one fixture at a time") should say "within one run", or warn against parallel integration runs.
4. **Error text (line 212)**: asking for the same name twice in one test is also refused, but the message says "another fixture".

Documentation:
5. **`enc_factory.ipynb`**: only the comment was corrected. Two printed messages in the same cell still suggest `pytest tests/core_integ/test_enc_factory.py`, which selects nothing. With the corrected command, the guard skips the file until STORY-108.
6. **`deep_test_s57_workflow.py`**: naming it in pytest still imports it, which creates `deep_test_results.log` in the current folder. The skip mark cannot prevent this. From reading the file, the import does not connect to the database.
7. **`dev/rules/CLAUDE.md`** still names `core__real_data`. It is generated, so refresh it through onboarding.

Round-1 notes 5 (schemas set through environment variables), 10 (schema names fixed in SQL) and 11 (ADR on test tiers and the tag) remain optional follow-ups.

**How this was checked**: pytest ran with an empty `DB_NAME`. One integration module was run that way and skipped for missing data. Registry failure paths were run with stubs, not a real database. I did not name `deep_test_s57_workflow.py` in pytest, so its skip is confirmed by reading only.
