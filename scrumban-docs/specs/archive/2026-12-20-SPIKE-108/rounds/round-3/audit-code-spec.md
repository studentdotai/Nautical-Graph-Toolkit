VERDICT: PASS
CODE_FINGERPRINT: 4f861d073bc9f5f9

## Summary
- The blocking finding of round 2 is closed, and so are its notes. `recipe.md` now lists `wt_static_sources`, and STORY-108, STORY-112 and STORY-114 cover it.
- I compared every shared column, all nodes and all geometry of the three graph pairs again with read-only queries. The table in `recipe.md` is complete, and every count in it is correct.
- The changes to `check_recipe.py` work. With a stubbed database, `prepare` stopped before any write when a schema had appeared or disappeared, or when the record was damaged.
- `prerequisites`, `sessions` and `results` pass on the delivered graphs. The 466 unit tests pass. The branch changes nothing in `src`, `tests`, `scripts` or `config`.
- Not run, because of the safety limits: the recipe, `prepare` on the real database and the integration tests. The fifth complete run and the 64 passed integration tests were judged from the logs and file times only.

## Findings
None.

## Notes
Round 2 finding:
- **`wt_static_sources`: closed.** GeoPackage names layers on 23,718 edges and PostGIS on none. The code lines named in STORY-114 are correct, including the warning that `WeightsOpen` needs this data.

Round 2 notes, all closed:
- **Shared columns**: 2 columns exist only with `weights` and 31 only with `weights_open`, in both backends. The shared ones are identical.
- **Bearings**: `dir_edge_fwd` differs on 15,406 edges and `dir_diff` on 2,852, by at most 1 degree.
- **Depths**: 16 edges differ: 8 only in GeoPackage, 6 only in PostGIS, 2 with 3.0 and 2.7.
- **List of schemas**: compared before any write. The recipe's own three schemas are correctly left out.
- **Damaged files**: an empty, cut-off or incomplete `baseline.json` and a GeoPackage that is damaged or has no `dsid` table now give a `PROBLEM` line. `--accept-changes` recovers from a damaged record.
- **Parallel steps after a failure**: described correctly.

The changed cause in STORY-112 is also correct: the two score columns depend on `smooth_weights`, which is off by default.

Non-blocking:
- `recipe.md:78`: "different coastal zones (3, 4 or 12 NM)" is not exact for most of the 154 edges. On 106 of them GeoPackage has the 12 NM zone and PostGIS has no zone (`ft_buffer_zone_dist` is 0 and the penalty is 1.0). The others are 3 and 4 NM (32 edges), and 4 and 12 NM (16 edges). This would help whoever looks for the cause in STORY-108.
- `check_recipe.py` still has no automated tests. STORY-108 now asks for them, which is acceptable for a spike.
