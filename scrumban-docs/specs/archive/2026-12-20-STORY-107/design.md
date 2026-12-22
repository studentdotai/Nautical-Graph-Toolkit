# Technical Design: [STORY-107]

## 1. Interface Contract (locked before parallel work starts)
No function signature, option or file format changes.

**Default classes: `S57Classifier._DEFAULT_CLASSIFICATION_DB`**
- Every key is upper case. As in the Reference Tree, the keys are converted once, when the module is imported.
- No two names become equal when converted, so all 198 entries remain. Their classes, factors and buffers do not change.

| Call | Today | After |
| :--- | :--- | :--- |
| `get_classification("BRGARE")` | `None` | The bridge area class |
| `get_classification("brgare")` | Found, with `acronym` = `brgare` | Found, with `acronym` = `BRGARE` |
| `import_learned_multipliers({"lokare": 12})` | Skipped with a warning | Accepted as `LOKARE` |
| CSV from `generate_static_files()` | 23 lower-case names | All names upper case |

Nothing in `src` or `scripts` reads the returned `acronym`.

**Table conversion: `Miscellaneous.gdf_to_df`**

| Input | Result |
| :--- | :--- |
| Every geometry is a point | Plain table with `longitude` and `latitude` |
| Any geometry is missing or is not a point | Plain table without geometry or coordinates |
| No rows, or no geometry column | Plain table (unchanged) |

The check uses `shapely.geometry.Point` instead of `gpd.points.Point`, which no longer exists.

**Custom CSV: `S57Classifier._load_from_csv`**
- `RiskMultiplier` and `BufferMeters` must be finite and not negative. `0` stays valid; the defaults use it for informational layers.
- A value that breaks this raises `ValueError` naming the row and the field, like the existing errors. No classifier is created, so nothing is half loaded.
- All 198 default classes meet the rule, so a CSV written by `generate_static_files()` still loads.
- Not in the Reference Tree. Approved by the maintainer on 2026-12-20 (decision 6 in the backlog).

## 2. Data, Security & Failure Notes
- **Data**: no migration. Stored graphs change only when a user weights them again with one of the 23 layers in `static_layers`.
- **Feature columns**: none of the 23 entries lists attributes to extract, so enrichment does not change.
- **Untrusted input**: a custom classification CSV. An invalid class or text instead of a number stops loading with an error that names the row. So does a risk multiplier or buffer that is `nan`, infinite or negative. Custom classes are kept separate from the defaults.
- **Changed results**: edges in the 23 layers get their defined weights. List this under "Fixed" in the changelog, which is generated from this card.

**Telemetry**: not applicable; this library collects none.

## 3. Verification Command
`ruff check --isolated --select E9,F63,F7,F82 src tests scripts && pytest tests/core tests/utils`

This is the board's quality check. PostGIS is not tested here: it uses the same classifier and the same upper-case lookup, and STORY-108 runs its weighting against a real database.
