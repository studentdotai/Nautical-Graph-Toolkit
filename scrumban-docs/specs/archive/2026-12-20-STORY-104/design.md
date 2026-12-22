# Technical Design: [STORY-104]

## 1. Interface Contract (locked before parallel work starts)
No public function, option or file format changes.

**List attributes: `_unify_dataframe`**

| Value in the column | Result |
| :--- | :--- |
| `None`, `NaN` or `pd.NA` | `[]` |
| Text with a JSON list, such as `[1, 3]` | `['1', '3']` |
| A real list | The same list with its items as text (unchanged) |
| Other text, or malformed JSON such as `[bad` | The same text (unchanged) |
| Any other type in the column | The column is skipped with a warning (unchanged) |

- Columns of type `object`, `str` and `string` are processed.
- Lists must be tested before missing values, because `pd.isna()` on a list returns an array.

**Numeric attributes: `_enrich_edges_core_gdf` and `_enrich_depth_layers_batched`**
- If the layer's configured `dtype` is `float` or `int`, its attributes are converted with `pd.to_numeric(errors='coerce')` before several attributes are combined, missing values are filtered and features are compared.
- Text that is not a number becomes missing. It no longer hides a valid value from another feature.
- The two existing column checks (`weights.py:1084` and `:1220`) convert `object` and text columns.
- Columns that are already numeric give the same result as before.

## 2. Data, Security & Failure Notes
- **Data**: no migration. Stored files and tables change only when a user enriches a graph again.
- **Untrusted text**: chart text is parsed only with `json.loads`, never executed. Any parsing error, including very deep nesting or a very long number, leaves the value as text.
- **Changed results**: only text attributes are affected. List any difference under "Fixed" in the changelog.

**Telemetry**: not applicable; this library collects none.

## 3. Verification Command
`ruff check --isolated --select E9,F63,F7,F82 src tests scripts && pytest tests/core tests/utils`

This is the board's quality check. It does not use PostGIS, so this is also needed, with the output recorded in the card:
- `pytest -m integration -p no:randomly tests/core_integ/test_chart_attributes_postgis.py`

The environment has only pandas 3. The tests therefore run each text case with both column types, `object` (pandas 2) and `str` (pandas 3). pandas 2 itself is not tested.
