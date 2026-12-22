VERDICT: CHANGES
CODE_FINGERPRINT: 8b8aa3e8b2078fb8

## Summary
- 6 of 8 scenarios are fully met. Two in the packaging requirement have a reproduced gap: Q3 (S-63 data can be packaged) and Q4 (a missing chart update is accepted). Both fixes are small.
- I built the source distribution from a clean export of HEAD, unpacked it and ran the unit tests on its own `src/` with networking disabled: 800 passed, none skipped. `ruff` passes, and the wheel (475 KB) contains no tests or chart data.
- The ported files match the Reference Tree apart from licence headers, trailing newlines, one docstring line, the hash check and the documented `make_snapshots.py` changes. All 9 data files and `manifest.json` are byte-identical. No test was weakened.
- The claims in `tasks.md` that I re-ran hold: the failures before the change (18 of 26, 2 of 5, 3 of 4) and all four deliberate errors. The hand-calculated edge weight is arithmetically correct (0.04636 NM; 9.89598).

## Findings
1. MANIFEST.in:22 [blocking] The source distribution can include S-63 data (packaging Q3: "no S-63 data"; Q2: "exactly those files"). `recursive-include tests/data/snapshots/s57 *.000 *.001 *.002` packages any chart below that folder, and encrypted S-63 cells use the same extensions. Reproduced: a stray `s57/XX/GB1.000` was packaged. The unit tests do fail while such a file is present, but building the distribution does not run them, and `DECOYS` (`tests/utils/test_source_distribution.py:35`) contains no chart file.
   Fix: name the files, for example `include tests/data/snapshots/s57/US5OAKFF/US5OAKFF.00[0-2]` and the same for `US5OAKFG`, and add a decoy such as `SNAPSHOTS + "s57/GB5X01SW/GB5X01SW.000"`. Tried in a scratch copy: with the decoy, 2 tests fail under the current rule and all 4 pass with the named files.
2. scripts/make_snapshots.py:238 [blocking] A missing chart update is accepted (packaging Q4: a missing chart input must exit with 1, name the path and leave the snapshots unchanged). Only the `.000` files are checked, although the comment on line 237 and `design.md` say every input is. Reproduced with `US5OAKFF.001` removed from `--enc-root` and `.002` still there: exit code 0, the snapshots were overwritten, the chart GeoPackage has 3,644 features instead of 3,650, and the old `.001` stays in the output folder without a manifest entry.
   Fix: before writing, check for each chart that the update numbers have no gap from `.000` to the highest one present; otherwise exit with 1 and name the first missing path. Add this case to `test_missing_input_changes_nothing`.

## Notes
1. A gap check cannot notice that the last update is missing (`.002` here), because the number of updates varies between chart editions. If that matters, print the updates found for each chart.
2. `design.md` says `config/*.yml`, but `MANIFEST.in` names the two existing files. The code is stricter; only the design text is out of date.
3. `tests/utils/test_source_distribution.py` does not copy `documentation/`, so the private files test does not cover that folder. Its packaging rule existed before this card, and my build from a clean export showed no unexpected files there.
