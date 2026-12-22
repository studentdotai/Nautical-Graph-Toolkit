# Real-data test snapshots

Clipped copies of **real pipeline output**, used by the unit tests so they check behaviour
against real data instead of hand-built fixtures. Nothing here is edited by hand.

| File | Content |
|---|---|
| `goldengate_graph_weighted.gpkg.gz` | Weighted H3 graph (`nodes`, `edges`, 41 edge columns) clipped to the Golden Gate approach. Gzipped GeoPackage; `tests/_snapshots.py` extracts it to a temp dir. |
| `goldengate_routes.geojson` | The real run's `pass1` (scout), `pass2` (Dijkstra) and `pass3` (string-pulled) routes, each reduced to its longest contiguous run inside the box. |
| `goldengate_enc.gpkg.gz` | ENC layers (69 layers, 3,650 features) for cells US5OAKFF + US5OAKFG with their `.001/.002` updates applied: the project's own `S57Advanced.convert_to_layers` output, same schema as the pipeline's `enc_west.gpkg`. Read in tests through the real `ENCDataFactory` (GeoPackage backend, no database). |
| `s57/<CELL>/<CELL>.000/.001/.002` | The raw NOAA S-57 cells US5OAKFF and US5OAKFG (base + 2 updates each), unmodified. Input of the GDAL-contract tests (`tests/core/test_s57_gdal_contract.py`) and of the ENC snapshot. |
| `manifest.json` | Source files (size + sha256), bbox, selection rules, GDAL/Python/library versions at generation time, counts, sha256 of every shipped file. |

## Run metadata

The ship had a draft of 5.4 m. Its height was not recorded, so weights that depend on vertical clearance are not
compared exactly.

## Attribution

Derived from NOAA Electronic Navigational Charts (ENC), a U.S. Government work in the public
domain. Source: <https://www.nauticalcharts.noaa.gov/>. Cells covering the box: US5OAKFF and
US5OAKFG (Golden Gate approach and traffic separation scheme). Not for navigation.

## Selection rules (fixed in `scripts/make_snapshots.py`, never chosen by test outcome)

- Box = union of the M_COVR coverage of ENC cells US5OAKFF + US5OAKFG
  (lon -122.55..-122.40, lat 37.80..37.875).
- An edge is kept iff both endpoints are nodes inside the box. Nodes whose every edge crosses
  the boundary stay as isolated nodes (`graph.isolated_nodes` in the manifest).
- A route snapshot is the longest contiguous run of route vertices inside the box.
- The ENC snapshot is not clipped or edited: it is exactly what the converter produces for the two raw cells
  (source `.000/.001/.002` hashes are in the manifest).

## How tests use them

- Independent oracles: `networkx.dijkstra_path` on the same graph, the real run's `pass2` node sequence
  (computed on the full graph by the real pipeline), the real run's stored weight columns (inputs and outputs of
  a PostGIS/SQL run, compared with the Python `WeightCalculator`), `pyproj` local-projection distances for buffers.
- Invariants: valid directed paths, endpoints kept, metrics equal a recomputation.
- Values recomputed by today's code are regression pins, not proof of correctness.
- The shared graph fixture is frozen; `.copy()` before changing it. Never edit these files:
  `tests/_snapshots.py` compares them with the manifest hashes on loading and names a file that differs.
- `tests/core/test_snapshot_integrity.py` counts the chart features without GDAL and calculates one edge weight by hand.

## Regenerating

**The graph and the routes cannot be recreated:** the output of their run (`workflow_h3_ship1_20260821_133549`) was
not kept. A new run gives a different graph, so replacing them means reviewing every expected value that uses them.
The chart GeoPackage can be recreated from the raw cells in `s57/`.

```bash
python scripts/make_snapshots.py --source-dir <output folder of a weighted H3 run> \
    --enc-root tests/data/snapshots/s57 --out-dir <new folder>
```

Regeneration rewrites the manifest (hashes, versions, date). GeoPackage bytes are not reproducible (SQLite
timestamps), so a rerun changes the `.gz` files even when the content is identical: compare content before
committing a new blob, to avoid growing git history by megabytes for nothing. Review the manifest diff in code
review. If new GDAL or library versions change the clipped data, that is a finding to look at,
not something to quietly overwrite.
