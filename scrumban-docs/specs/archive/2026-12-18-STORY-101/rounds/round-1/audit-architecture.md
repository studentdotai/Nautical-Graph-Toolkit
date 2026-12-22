VERDICT: CHANGES
CODE_FINGERPRINT: ecb7357df531e202

## Summary
- The version fix is sound. With pandas 3.1.2 and SQLAlchemy's reported version set to 2.0.41 in memory, `pd.read_sql` fails with `'Engine' object has no attribute 'cursor'`; with 2.0.42 it works. Only the SQLAlchemy pin changed, and `requirements.in` still resolves to exactly the pins in `requirements.txt`. `setup.py` declares no dependencies, so there is no third layer to keep in step.
- The drift check has one gap: it ignores `python-dateutil`, which pandas always requires and which the pip layer pins (finding 1).
- Imports are safe. Seven core and utils modules each import cleanly in a fresh interpreter. The `TYPE_CHECKING` names are used only in quoted annotations, and so is `BaseGeometry` in `port_utils.py`.
- Compatibility is kept. No public signature, CLI flag, file format or schema changes, and there is no data migration. The two runtime fixes replace paths that always raised `NameError`.
- Evidence checked: ruff finds 8 undefined names on `dev` and 0 on HEAD; 359 tests pass; both run logs match the table in `design.md`, show database-side creation and contain no fallback. Not verifiable now, because the environment and schemas were removed: the test run in the fresh environment, the 283-object comparison and the full test run on 2.0.42.

## Findings
1. tests/core/test_environment_versions.py:18 [blocking] The version check does not meet its own requirement and misses a package that can drift in the same way as SQLAlchemy.
   - **Requirement**: `specs/runtime-environment/spec.md:29` says the tests fail when "an installed package is older than the minimum that the installed pandas declares". The fixed list `CHECKED_PACKAGES` covers only NumPy, SQLAlchemy and psycopg2; line 51 skips everything else without a message.
   - **Gap**: pandas 3.1.2 declares `python-dateutil>=2.9.0` without any extra. Passing `python-dateutil>=99` to `find_version_problems` returns `[]`.
   - **Why it matters**: `requirements.txt:361` pins `python-dateutil==2.9.0.post0`, right at that minimum. A dry run in `nautical` shows the pip layer would replace Conda's 4.0.0 with it. Today's versions are compatible, but if a later pandas 3.x raises the minimum, a fresh install breaks and this check still passes.
   - **Fix**: add `"python-dateutil": ("python-dateutil",)` to `CHECKED_PACKAGES`, add it to the `TestFindVersionProblems` data, and add a case where it is too old. Alternatively, build the list from pandas' requirements that apply, keeping only the `psycopg2-binary` alias. Update the package list in `design.md` section 1. Narrowing the spec sentence instead would leave this gap open.

## Notes
Non-blocking.
- **Install guide, worth fixing in the same rework** (`documentation/getting-started/install.md:438`): running `uv pip install --no-deps -r requirements.txt` again helps an older environment after a pull. It does not help on a fresh install, where the pins were just installed and a failure means a pin is too low for the installed pandas. For that case, say to raise the minimum in `requirements.in`, recompile and reinstall. Recompiling alone may keep the old pin.
- **Side effects of that command**: in `nautical`, the dry run lists 14 packages that would be downgraded, including `packaging`, `requests` and `setuptools`. Point readers to the dry run in step 6 first. These pins predate this card.
- **Limit of the check**: it finds versions below pandas' minimum, not a pip package replacing a different but compatible Conda version. `requirements.txt` pins `numpy==2.4.6` although the guide says NumPy belongs only in Conda. The two versions match today; this also predates the card.
- **SQLAlchemy `<2.1`**: if a later pandas 3.x needs 2.1, the check reports it and the limit must be raised by hand. That is reasonable.
- **Outdated text**: `THIRD_PARTY_LICENSES.md:52` still says SQLAlchemy 2.0.41+.
- **ADR**: none needed, since version limits are easy to reverse.
