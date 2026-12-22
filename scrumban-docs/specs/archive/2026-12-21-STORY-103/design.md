# Technical Design: [STORY-103]

## 1. Interface Contract (locked before parallel work starts)
Nothing in `src/` changes.

**Data: `tests/data/snapshots/`**

| File | Content |
| :--- | :--- |
| `s57/US5OAKFF/`, `s57/US5OAKFG/` | The original NOAA charts, each with 2 updates |
| `goldengate_enc.gpkg.gz` | The same charts converted by this project (3,650 features) |
| `goldengate_graph_weighted.gpkg.gz` | A real weighted graph cut to the area (9,680 nodes, 57,516 edges) |
| `goldengate_routes.geojson` | The routes of the same run, one per search pass |
| `manifest.json` | Hash, size and origin of every data file, and the library versions used |

**Helpers: `tests/_snapshots.py`**
- `load_manifest()`, `file_sha256(path)`, `extract_graph_gpkg(dir)`, `extract_enc_gpkg(dir)` and `load_routes()` keep their Reference Tree signatures, because `STORY-105` and `STORY-106` use them.
- New: `verify_snapshot(name)` compares a file with its hash in `manifest.json`. A different or missing file raises an error that contains its relative path. The two `extract_` functions and `load_routes()` call it first.
- `test_snapshot_integrity.py` runs it for all 9 data files, including the 6 original chart files.

**Fixtures: `tests/conftest.py`** (one per test session): `snapshot_manifest`, `goldengate_graph` (read-only), `goldengate_routes`, `goldengate_enc_gpkg`, `goldengate_enc_factory`.

**Script: `scripts/make_snapshots.py [--source-dir DIR] [--out-dir DIR] [--enc-root DIR]`**
- Ported without the `graph_metadata` step. Exit code 0 on success; 1 with the missing path if an input is absent.
- Change to the port: all inputs are checked before anything is written. The ported version checks the charts only after it has replaced the graph and routes.
- A gap in a chart's updates, such as `.002` without `.001`, counts as a missing input. A missing last update cannot be noticed, because the number of updates varies.

**Source distribution: `MANIFEST.in`**
- Adds `pytest.ini`, the two existing `config` files, `tests/*.md` and the snapshot files.
- Snapshot files are named one by one, not with the Reference Tree's `*`. A stray permit or S-63 chart is then not packaged; S-63 charts use the same file extensions as the NOAA charts.
- The wheel stays unchanged: no tests and no data.

## 2. Data, Security & Failure Notes
- **Licence**: the charts are U.S. Government work in the public domain. `THIRD_PARTY_LICENSES.md` gets the NOAA section and the note "not for navigation". Its SQLAlchemy version is corrected to match `requirements.in`, as noted in the audit of `STORY-101`.
- **Private data**: a test builds the source distribution from a temporary copy that contains decoy `.env`, permit and S-63 chart files. None may be packaged, and the packaged data must be exactly the files in the manifest plus `manifest.json` and `README.md`.
- **Repository size**: about 11 MB, permanently in git history. The files must not be recreated without need, because each new version adds up to that much again.
- **Working data**: tests write only to temporary folders. No PostGIS schema and nothing in `data/` is touched.

**Independent values**
- A reader of about 40 lines in the test counts the objects in the original chart files from their raw bytes (ISO 8211 format). It imports neither GDAL nor this project.
- Expected before updates: 1,215 features in `US5OAKFF` and 2,425 in `US5OAKFG`; soundings 258 and 949; depth areas 74 and 179.
- The project's converter must give the same counts for the charts without their updates.
- One edge weight is also calculated by hand, with the working shown in the test.

**Telemetry**: not applicable; this library collects none.

## 3. Verification Command
`ruff check --isolated --select E9,F63,F7,F82 src tests scripts && pytest tests/core tests/utils`

This is the board's quality check, and it covers the whole card. It took about 20 s before this card; the ported tests add about 35 s when run one after another. The limit is 300 s.
