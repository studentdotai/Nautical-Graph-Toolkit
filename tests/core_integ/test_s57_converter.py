"""Real-data S-57 converter integration tests (S57Base / S57Advanced).

Requires S-57 ENC data in ``paths.enc_root`` (config/test_config.yml); skipped when it is absent.

Each test prints a short report (visible with plain ``-v``, no ``-s`` needed). GDAL's
"StringList ... converting to String(JSON)" warnings are expected and are silenced.

Outputs are written to a local, per-run folder for quick inspection (e.g. in QGIS)::

    tests/core_integ/test_output/s57_converter/<YYYYmmdd_HHMMSS>/
        by_enc_output/*.gpkg        (test 3, one GeoPackage per ENC)
        merged_by_layer.gpkg        (test 4, all ENCs merged per layer)

Folders are kept between runs (one run is roughly 460 MB) - delete old ones by hand.
``tests/core_integ/test_output/`` is git-ignored.

Test 5 repeats the by-layer merge into a PostGIS ``*_test`` schema and compares it to test 4's
GeoPackage; it is skipped when PostGIS is not configured. Keep the schema for inspection with
``--keep-test-schemas``.
"""
import contextlib
import logging
from datetime import datetime
from pathlib import Path

import pytest

pytest.importorskip("osgeo", reason="GDAL python bindings not available")
from osgeo import gdal  # noqa: E402

from nautical_graph_toolkit.core.s57_data import S57Base, S57Advanced, S57AdvancedConfig  # noqa: E402
from tests import _pg_safety  # noqa: E402

logger = logging.getLogger(__name__)

_OUTPUT_BASE = Path(__file__).parent / "test_output" / "s57_converter"

# Open options S57Advanced uses (s57_data.py, _extract_file_info). Discovery must open the cells the same
# way, otherwise GDAL exposes a different layer set (e.g. the Edge/Face/node primitive layers).
S57_OPEN_OPTIONS = [
    'RETURN_PRIMITIVES=OFF', 'SPLIT_MULTIPOINT=ON', 'ADD_SOUNDG_DEPTH=ON',
    'UPDATES=APPLY', 'LNAM_REFS=ON', 'RECODE_BY_DSSI=ON', 'LIST_AS_STRING=OFF', 'RETURN_LINKAGES=ON',
]

# PostGIS bookkeeping tables that are not ENC layers.
_PG_SYSTEM_TABLES = {"spatial_ref_sys", "geometry_columns", "geography_columns", "raster_columns", "raster_overviews"}


# ─── helpers / fixtures ───────────────────────────────────────────────────────

@contextlib.contextmanager
def quiet_gdal():
    """Silence GDAL's (expected, non-actionable) conversion warnings."""
    gdal.PushErrorHandler("CPLQuietErrorHandler")
    try:
        yield
    finally:
        gdal.PopErrorHandler()


@pytest.fixture
def emit(capsys):
    """``emit(line)`` prints immediately, bypassing capture, so reports show with plain ``-v``."""
    def _emit(msg: str = "") -> None:
        with capsys.disabled():
            print(msg)
    return _emit


@pytest.fixture(scope="module")
def S57_DATA_ROOT(enc_root) -> Path:
    """Directory with ENC folders (paths.enc_root); skips when no .000 files exist."""
    return enc_root


@pytest.fixture(scope="module")
def RUN_OUTPUT_DIR() -> Path:
    """Local per-run output directory: tests/core_integ/test_output/s57_converter/<timestamp>/."""
    out = _OUTPUT_BASE / datetime.now().strftime("%Y%m%d_%H%M%S")
    out.mkdir(parents=True, exist_ok=True)
    return out


@pytest.fixture(scope="module")
def discovered(S57_DATA_ROOT, RUN_OUTPUT_DIR) -> dict:
    """Source cells and the unique layer names found across them (shared by tests 2, 4, 5).

    Layers are opened with the converter's own open options, so this is the layer set the converters can produce.
    """
    converter = S57Base(
        input_path=S57_DATA_ROOT,
        output_dest=str(RUN_OUTPUT_DIR / "discovery.gpkg"),
        output_format="gpkg",
    )
    converter.find_s57_files()

    layers: set[str] = set()
    for s57_file in converter.s57_files:
        try:
            ds = gdal.OpenEx(str(s57_file), gdal.OF_VECTOR, open_options=S57_OPEN_OPTIONS)
            if ds:
                for i in range(ds.GetLayerCount()):
                    layer = ds.GetLayerByIndex(i)
                    if layer:
                        layers.add(layer.GetName())
                ds = None  # close dataset
        except Exception as e:
            logger.warning(f"Could not read layers from {s57_file.name}: {e}")
    return {"files": list(converter.s57_files), "layers": layers}


def _gpkg_layer_names(path: Path) -> set[str]:
    ds = gdal.OpenEx(str(path), gdal.OF_VECTOR)
    assert ds is not None, f"Could not open {path}"
    try:
        return {ds.GetLayerByIndex(i).GetName() for i in range(ds.GetLayerCount())}
    finally:
        ds = None


@pytest.fixture(scope="module")
def merged_gpkg(S57_DATA_ROOT, RUN_OUTPUT_DIR) -> dict:
    """Runs the by-layer GeoPackage merge once; shared by tests 4 (GPKG checks) and 5 (PostGIS parity)."""
    output_file = RUN_OUTPUT_DIR / "merged_by_layer.gpkg"
    converter = S57Advanced(
        input_path=S57_DATA_ROOT,
        output_dest=str(output_file),
        output_format="gpkg",
        overwrite=True,
        config=_advanced_config(),
    )
    with quiet_gdal():
        converter.convert_to_layers()
    return {"path": output_file}


def _advanced_config() -> S57AdvancedConfig:
    return S57AdvancedConfig(
        auto_tune_batch_size=True,
        enable_debug_logging=False,
        enable_parallel_processing=False,  # Disable for test simplicity
        batch_size=5,  # Small batch for testing
    )


# ─── tests ────────────────────────────────────────────────────────────────────

def test_1_initialization_errors(S57_DATA_ROOT, RUN_OUTPUT_DIR, postgis_engine_optional, emit):
    """Tests that the class raises errors for invalid inputs."""
    emit("\n--- Test 1: Initialization and Validation ---")
    n_cells = len(list(S57_DATA_ROOT.rglob("*.000")))
    emit(f"  ENC source dir : {S57_DATA_ROOT}  (exists, {n_cells} .000 file(s))")
    emit(f"  Output dir     : {RUN_OUTPUT_DIR}")

    # Test 1a: Invalid input directory
    with pytest.raises(ValueError, match="Input path not found"):
        S57Base(
            input_path="./this_directory_does_not_exist",
            output_dest=str(RUN_OUTPUT_DIR / "test.gpkg"),
            output_format="gpkg",
        )
    emit("  OK: missing input directory -> ValueError('Input path not found')")

    # Test 1b: Invalid output format
    with pytest.raises(ValueError, match="Unsupported output format"):
        S57Base(
            input_path=S57_DATA_ROOT,
            output_dest=str(RUN_OUTPUT_DIR / "test.gpkg"),
            output_format="shapefile",  # Not a supported format
        )
    emit("  OK: output_format='shapefile' -> ValueError('Unsupported output format')")

    # Test 1c: Invalid PostGIS connection string (for S57Base)
    with pytest.raises((ValueError, TypeError), match=r"(?i)connection string|dict"):
        S57Base(
            input_path=S57_DATA_ROOT,
            output_dest="dbname=test",  # Missing the "PG:" prefix
            output_format="postgis",
        )
    emit("  OK: PostGIS destination without 'PG:' prefix -> rejected")

    if postgis_engine_optional is None:
        emit("  PostGIS        : not available (DB_NAME unset or unreachable) - test 5 will be skipped")
    else:
        url = postgis_engine_optional.url
        emit(f"  PostGIS        : available ({url.host}:{url.port}/{url.database}); "
             "test schemas must end in '_test'")
    emit("--- Test 1 Complete ---")


def test_2_file_and_layer_discovery(S57_DATA_ROOT, discovered, request, emit):
    """Tests finding .000 files and discovering layers within them."""
    emit("\n--- Test 2: File and Layer Discovery ---")
    files, all_layers = discovered["files"], discovered["layers"]
    emit(f"  ENC source dir : {S57_DATA_ROOT}")

    assert len(files) > 0, "FAIL: No S-57 files were found."
    assert len(all_layers) > 0, "FAIL: No layers were discovered."
    emit(f"SUCCESS: Found {len(files)} S-57 file(s). "
         f"Discovered {len(all_layers)} unique layers across {len(files)} S-57 files.")

    if request.config.getoption("verbose") >= 2:  # -vv
        emit("  Files : " + ", ".join(sorted(f.name for f in files)))
        emit("  Layers: " + ", ".join(sorted(all_layers)))
    else:
        emit(f"  Sample layers: {sorted(all_layers)[:5]}...  (use -vv for the full lists)")

    assert 'DEPARE' in all_layers, "Key layer 'DEPARE' not found."
    assert 'SOUNDG' in all_layers, "Key layer 'SOUNDG' not found."
    emit("--- Test 2 Complete ---")


def test_3_convert_by_enc(S57_DATA_ROOT, RUN_OUTPUT_DIR, emit):
    """Tests the 'by_enc' conversion mode using S57Base (GeoPackage output)."""
    emit("\n--- Test 3: Conversion Mode 'by_enc' (S57Base) ---")
    output_enc_dir = RUN_OUTPUT_DIR / "by_enc_output"
    output_enc_dir.mkdir(parents=True, exist_ok=True)

    # Use S57Base for one-to-one conversion
    converter = S57Base(
        input_path=S57_DATA_ROOT,
        output_dest=str(output_enc_dir),
        output_format="gpkg",
        overwrite=True,
    )

    emit(f"  Input  : {S57_DATA_ROOT}")
    emit(f"  Output : {output_enc_dir}")
    with quiet_gdal():
        converter.convert_by_enc()

    # Verification
    s57_file_count = len(list(S57_DATA_ROOT.rglob("*.000")))
    gpkg_files = list(output_enc_dir.glob("*.gpkg"))
    total_size_mb = sum(f.stat().st_size for f in gpkg_files) / (1024 ** 2)

    emit("Verification:")
    emit(f"  - Input .000 files: {s57_file_count}")
    emit(f"  - Output .gpkg files: {len(gpkg_files)}")
    emit(f"  - Total output size: {total_size_mb:.2f} MB")

    assert s57_file_count == len(gpkg_files), "FAIL: The number of output files does not match the number of input files."

    emit("SUCCESS: Correct number of GeoPackage files created.")
    emit("ACTION: Open the files in QGIS from the output folder above.")
    emit("--- Test 3 Complete ---")


def test_4_convert_by_layer(discovered, merged_gpkg, emit):
    """Tests the 'by_layer' conversion mode using S57Advanced (GeoPackage output)."""
    emit("\n--- Test 4: Conversion Mode 'by_layer' (S57Advanced, GeoPackage) ---")
    output_file: Path = merged_gpkg["path"]

    emit("Verification:")
    assert output_file.exists(), f"FAIL: The output file '{output_file}' was not created."
    emit(f"SUCCESS: The output file '{output_file}' was created.")
    emit(f"  - File size: {output_file.stat().st_size / (1024 ** 2):.2f} MB")

    ds = gdal.OpenEx(str(output_file))
    assert ds is not None, "FAIL: Could not open output file for verification"
    try:
        merged_layers = {ds.GetLayerByIndex(i).GetName() for i in range(ds.GetLayerCount())}
        layer_count = len(merged_layers)
        source_layers = {n.lower() for n in discovered["layers"]}  # GPKG stores lowercase names
        merged_layers = {n.lower() for n in merged_layers}
        emit(f"  - The GeoPackage contains {layer_count} layers "
             f"(sources have {len(source_layers)} unique layers).")
        assert layer_count > 10, "FAIL: The merged file seems to have too few layers."

        # The merge must not invent layers: everything in the output comes from the source cells.
        extra = sorted(merged_layers - source_layers)
        assert layer_count <= len(source_layers) and not extra, (
            f"FAIL: merged file has {layer_count} layers, sources only {len(source_layers)}; "
            f"layers not present in sources: {extra}"
        )
        missing = sorted(source_layers - merged_layers)
        if missing:
            emit(f"  - Source layers not in merged file ({len(missing)}): {missing}")

        # ENC source stamping: every feature carries its source chart in dsid_dsnm
        depare_layer = ds.GetLayerByName('DEPARE')
        assert depare_layer is not None, "FAIL: DEPARE layer missing from merged file"
        field_names = [
            depare_layer.GetLayerDefn().GetFieldDefn(i).GetName().lower()
            for i in range(depare_layer.GetLayerDefn().GetFieldCount())
        ]
        emit(f"  - DEPARE layer has {depare_layer.GetFeatureCount()} features")
        assert 'dsid_dsnm' in field_names, "FAIL: ENC source tracking (dsid_dsnm) field not found"
    finally:
        ds = None  # Close the file

    emit("--- Test 4 Complete ---")


def test_5_convert_by_layer_postgis(S57_DATA_ROOT, merged_gpkg, discovered, postgis_engine, postgis_db_params,
                                    pg_test_schema, emit):
    """By-layer merge into a PostGIS test schema must match the GeoPackage result of test 4."""
    from sqlalchemy import text

    emit("\n--- Test 5: Conversion Mode 'by_layer' (S57Advanced, PostGIS) ---")
    schema = pg_test_schema("s57_merge")
    emit(f"  Input  : {S57_DATA_ROOT}")
    emit(f"  Output : PostGIS {postgis_db_params['host']}:{postgis_db_params['port']}/"
         f"{postgis_db_params['dbname']} schema '{schema}'")

    converter = S57Advanced(
        input_path=S57_DATA_ROOT,
        output_dest=postgis_db_params,
        output_format="postgis",
        overwrite=False,  # True would recreate the schema without the test tag
        schema=schema,
        config=_advanced_config(),
    )
    with quiet_gdal():
        converter.convert_to_layers()

    with postgis_engine.connect() as conn:
        tables = {
            r[0] for r in conn.execute(
                text("SELECT table_name FROM information_schema.tables "
                     "WHERE table_schema = :s AND table_type = 'BASE TABLE'"),
                {"s": schema},
            )
        } - _PG_SYSTEM_TABLES
        pg_depare = conn.execute(text(f'SELECT count(*) FROM "{schema}"."depare"')).scalar()

    gpkg_path: Path = merged_gpkg["path"]
    gpkg_layers = {n.lower() for n in _gpkg_layer_names(gpkg_path)}
    source_layers = {n.lower() for n in discovered["layers"]}
    pg_layers = {t.lower() for t in tables}

    ds = gdal.OpenEx(str(gpkg_path))
    try:
        gpkg_depare = ds.GetLayerByName("DEPARE").GetFeatureCount()
    finally:
        ds = None

    emit("Verification:")
    emit(f"  - PostGIS tables: {len(pg_layers)}   GeoPackage layers: {len(gpkg_layers)}   "
         f"source layers: {len(source_layers)}")
    emit(f"  - DEPARE features: PostGIS {pg_depare}   GeoPackage {gpkg_depare}")

    assert len(pg_layers) <= len(source_layers) and not (pg_layers - source_layers), (
        f"FAIL: PostGIS has tables that are not in the sources: {sorted(pg_layers - source_layers)}"
    )
    assert pg_layers == gpkg_layers, (
        f"FAIL: layer sets differ - only in PostGIS: {sorted(pg_layers - gpkg_layers)}; "
        f"only in GeoPackage: {sorted(gpkg_layers - pg_layers)}"
    )
    assert pg_depare == gpkg_depare, "FAIL: DEPARE feature counts differ between PostGIS and GeoPackage"
    emit("SUCCESS: PostGIS result matches the GeoPackage result.")
    emit("--- Test 5 Complete ---")


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
