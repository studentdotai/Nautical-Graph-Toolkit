# Technical Design: [STORY-106]

## 1. Interface Contract (locked before parallel work starts)
No function name, parameter or return type changes. Both functions still return `True` or `False`.

**`Route.save_detailed_route_to_file`** (`pathfinding_lite.py:2405`)

| Input | Today | After |
| :--- | :--- | :--- |
| `output_format` other than `auto`, `csv`, `gpkg`, `geojson` | `True`, nothing written | `False`; the logged error names the three formats; no file or folder is created |
| `auto` with an unknown file extension | `False`; the error does not name the formats | `False`; the error names the three formats |
| GeoPackage, edges with `geom` | `False` | `True`; `geom` is stored as `geom_json` |
| GeoPackage, other lists, tuples and dictionaries | Stored as Python text | Stored as JSON text |
| CSV and GeoJSON | Work | Unchanged |

- The change to the edges is made on a copy, just before the GeoPackage layer is written. The caller's `detailed_route_info` does not change.
- `geom` is renamed because GeoPackage uses that name for its own geometry column.
- Layers, unchanged: `route_edges` (or `layer_name`), `route`, and `smoothed_segments` for smoothed routes.

**`AstarMaritimeSmooth.export_debug_gpkg`** (`pathfinding_lite.py:1297`)
- The existing file is deleted just before the first layer is written, and only if there are layers to write.
- If deleting raises `OSError`, a warning with the path and the reason is logged and `False` is returned. This differs from the Reference Tree, which lets the error through.

## 2. Data, Security & Failure Notes
- **Trust boundary**: none. The caller chooses the output path, as today. No database or network is used.
- **Deleted data**: only the file at the given debug path. This matches the docstring, "Overwrites existing files". Other files in the folder are not touched.
- **Failure**: errors are logged and reported as `False`. If the old debug file cannot be deleted, the calculated route is still returned. Other errors in a debug export, such as a folder that cannot be created, still reach the caller, as today.
- **Telemetry**: not applicable; this library collects none.

**Tests**
- The two test files are ported unchanged. If one needs an edit, the reason is recorded in `tasks.md`.
- The ported tests do not check everything in the scenarios, so `test_route_export.py` adds:

| Test | Scenario | Today |
| :--- | :--- | :--- |
| Every attribute of a real detailed route is a column, with `geom` as `geom_json`; the input is unchanged | Q4 | Fails |
| Added list and dictionary attributes equal the originals after `json.loads` | Q4 | Fails |
| An unsupported format and an unknown extension: the error names `csv`, `gpkg` and `geojson`; no file or folder is created | Q2 | Fails |
| A second debug export leaves the other files in the folder unchanged | Q3 | Expected to pass; protects against a regression |
| The old debug file cannot be deleted (`Path.unlink` patched to raise `OSError`, which also works when tests run as root): the export returns `False`, and `detailed_route` still returns the route | Q3 | Fails: the old file is never deleted, so the export returns `True` |

- Exported files are read back with `pyogrio`, not with this project's code.
- The debug tests write to `test_output/` in the project folder, which git ignores, and clean up after themselves.

## 3. Verification Command
`ruff check --isolated --select E9,F63,F7,F82 src tests scripts && pytest tests/core tests/utils`

This is the board's quality check, and it covers the whole card. The limit is 300 s. It took 101 s in `STORY-105`; the 51 ported tests take about 35 s when run one after another.
