"""
conftest.py — fixtures for real-data integration tests in tests/core_integ/.

All fixtures that require external resources (GeoPackage file, PostGIS database)
skip gracefully when the corresponding resources are unavailable.

Configuration is loaded from config/test_config.yml (checked into the repo for
reproducibility). Override any value with the matching environment variable below.

Environment variable overrides:
    POSTGIS_ENC_SCHEMA            PostGIS ENC schema (default from test_config.yml)
    POSTGIS_GRAPH_SCHEMA          PostGIS graph schema (default from test_config.yml)
    POSTGIS_UNDIRECTED_GRAPH_NAME Undirected graph name (default from test_config.yml)
    POSTGIS_GRAPH_NAME            Directed graph name (default from test_config.yml)
    GPKG_SOURCE_PATH              Path to undirected graph .gpkg (default from test_config.yml)
    ENC_GPKG_PATH                 Path to ENC data .gpkg (default from test_config.yml)

DB credentials (loaded from .env — secrets, not stored in test_config.yml):
    DB_NAME, DB_USER, DB_PASSWORD, DB_HOST, DB_PORT

Other:
    KEEP_TEST_OUTPUT              Set to "1" or "true" to preserve output after tests
"""

import os
import shutil
import time
from pathlib import Path
from unittest.mock import MagicMock

import pytest

from tests._test_config import load_test_config, resolve_path as _shared_resolve_path
from tests.core_integ.data_checks import require_gpkg, require_postgis_tables

# The chart updater commits every small change. Waiting for the disk each time takes hours on a slow disk,
# and it protects only against a power failure, which does not matter for test files. GDAL reads this variable.
os.environ.setdefault("OGR_SQLITE_SYNCHRONOUS", "OFF")

_test_cfg = load_test_config()
_postgis_cfg = _test_cfg.get("postgis", {})
_paths_cfg = _test_cfg.get("paths", {})
_integration_cfg = _test_cfg.get("integration", {})
_compare_cfg = _test_cfg.get("compare", {})


_resolve_path = _shared_resolve_path


# Integration marker, postgis_db_params, postgis_engine, keep_test_output and
# pg_test_schema live in tests/conftest.py (shared with tests/utils_integ/).


@pytest.fixture(scope="session")
def gpkg_source_path() -> Path:
    """Path to undirected graph GeoPackage.

    Priority: GPKG_SOURCE_PATH env var → test_config.yml paths.gpkg_graph_source.
    Skips if the resolved path does not exist.
    """
    raw = os.getenv("GPKG_SOURCE_PATH") or _paths_cfg.get("gpkg_graph_source")
    if not raw:
        pytest.skip("gpkg_graph_source not configured (test_config.yml or GPKG_SOURCE_PATH)")
    p = _resolve_path(raw)
    require_gpkg(p, "GeoPackage source", tables=("edges",))
    return p


@pytest.fixture(scope="session")
def gpkg_directed_path() -> Path:
    """Path to directed, enriched GeoPackage (must have ft_orient).

    Priority: GPKG_DIRECTED_PATH env var → test_config.yml compare.gpkg_weights.
    Skips if the resolved path does not exist or lacks ft_orient.
    """
    raw = os.getenv("GPKG_DIRECTED_PATH") or _compare_cfg.get("gpkg_weights")
    if not raw:
        pytest.skip("compare.gpkg_weights not configured (test_config.yml or GPKG_DIRECTED_PATH)")
    p = _resolve_path(raw)
    require_gpkg(p, "Directed GeoPackage")
    return p


@pytest.fixture(scope="session")
def postgis_schema() -> str:
    """PostGIS ENC schema (legacy alias for postgis_enc_schema)."""
    return os.getenv("POSTGIS_ENC_SCHEMA") or _postgis_cfg.get("enc_schema", "enc_west")


@pytest.fixture(scope="session")
def postgis_table_prefix(postgis_db_params, postgis_graph_schema) -> str:
    """Undirected graph name used as table prefix (legacy alias for postgis_undirected_graph_name)."""
    val = os.getenv("POSTGIS_UNDIRECTED_GRAPH_NAME") or _postgis_cfg.get("graph_name")
    if not val:
        pytest.skip("postgis.graph_name not set in test_config.yml")
    require_postgis_tables(postgis_db_params, postgis_graph_schema, [f"{val}_edges"])
    return val


@pytest.fixture(scope="session")
def base_graph_mock():
    """BaseGraph with mocked factory. Sufficient for GPKG / GDF conversion methods."""
    from nautical_graph_toolkit.core.graph import BaseGraph

    factory = MagicMock()
    factory.manager.connect.return_value = None
    return BaseGraph(factory)


@pytest.fixture(scope="session")
def base_graph_postgis(postgis_engine, pg_graph_schema):
    """BaseGraph on the shared session engine, writing to the graph TEST schema (never ``graph``)."""
    return make_pg_base_graph(postgis_engine, pg_graph_schema)


@pytest.fixture(scope="session")
def convert_output_dir():
    """Persistent output directory for converted graphs."""
    out = Path(__file__).parent / "test_output" / "convert_directed"
    out.mkdir(parents=True, exist_ok=True)
    return out


@pytest.fixture(scope="session")
def enc_gpkg_path() -> Path:
    """Path to ENC data GeoPackage.

    Priority: ENC_GPKG_PATH env var → test_config.yml paths.enc_gpkg.
    Skips if the resolved path does not exist.
    """
    raw = os.getenv("ENC_GPKG_PATH") or _paths_cfg.get("enc_gpkg")
    if not raw:
        pytest.skip("enc_gpkg not configured (test_config.yml or ENC_GPKG_PATH)")
    p = _resolve_path(raw)
    require_gpkg(p, "ENC GeoPackage")
    return p


@pytest.fixture(scope="session")
def enc_names(gpkg_source_path, enc_gpkg_path) -> list:
    """ENC chart names.

    If ENC_NAMES env var is set, uses those directly.
    Otherwise auto-discovers by:
      1. Building a bounding-box buffer around the graph edges
         via Buffer.create_buffer_from_gpkg()
      2. Querying ENCDataFactory(enc_gpkg_path).get_encs_by_boundary(buffer)
    """
    val = os.getenv("ENC_NAMES")
    if val:
        return [n.strip() for n in val.split(",") if n.strip()]

    from nautical_graph_toolkit.utils.geometry_utils import Buffer
    from nautical_graph_toolkit.core.s57_data import ENCDataFactory

    buffer = Buffer.create_buffer_from_gpkg(str(gpkg_source_path), buffer_size_nm=5.0)
    factory = ENCDataFactory(source=str(enc_gpkg_path))
    names = factory.get_encs_by_boundary(buffer)
    if not names:
        pytest.skip("No ENCs found within graph boundary in ENC_GPKG_PATH")
    return names


@pytest.fixture(scope="session")
def postgis_enc_schema() -> str:
    """PostGIS schema where ENC data is loaded.

    Priority: POSTGIS_ENC_SCHEMA env var → test_config.yml postgis.enc_schema → 'enc_west'.
    """
    return os.getenv("POSTGIS_ENC_SCHEMA") or _postgis_cfg.get("enc_schema", "enc_west")


@pytest.fixture(scope="session")
def postgis_graph_schema() -> str:
    """PostGIS schema where graph tables are stored.

    Priority: POSTGIS_GRAPH_SCHEMA env var → test_config.yml postgis.graph_schema → 'graph'.
    """
    return os.getenv("POSTGIS_GRAPH_SCHEMA") or _postgis_cfg.get("graph_schema", "graph")


@pytest.fixture(scope="session")
def postgis_undirected_graph_name(postgis_db_params, postgis_graph_schema) -> str:
    """Pre-loaded undirected graph name in PostGIS.

    Priority: POSTGIS_UNDIRECTED_GRAPH_NAME env var → test_config.yml postgis.graph_name.
    Skips if neither is configured.
    """
    val = os.getenv("POSTGIS_UNDIRECTED_GRAPH_NAME") or _postgis_cfg.get("graph_name")
    if not val:
        pytest.skip("postgis.graph_name not set in test_config.yml and POSTGIS_UNDIRECTED_GRAPH_NAME not set")
    require_postgis_tables(postgis_db_params, postgis_graph_schema, [f"{val}_edges"])
    return val


@pytest.fixture(scope="session")
def enrich_output_dir() -> Path:
    """Persistent output directory for enrichment test outputs."""
    out = Path(__file__).parent / "test_output" / "enrich_cross_backend"
    out.mkdir(parents=True, exist_ok=True)
    return out


@pytest.fixture(scope="session")
def postgis_graph_name(postgis_db_params, postgis_graph_schema) -> str:
    """Directed graph name in PostGIS (for bearing/edge tests).

    Priority: POSTGIS_GRAPH_NAME env var → test_config.yml postgis.directed_graph_name.
    Skips if neither is configured.
    """
    val = os.getenv("POSTGIS_GRAPH_NAME") or _postgis_cfg.get("directed_graph_name")
    if not val:
        pytest.skip("postgis.directed_graph_name not set in test_config.yml and POSTGIS_GRAPH_NAME not set")
    require_postgis_tables(postgis_db_params, postgis_graph_schema, [f"{val}_edges"])
    return val

# ─── Data roots (config/test_config.yml paths.*) ──────────────────────────────

@pytest.fixture(scope="session")
def enc_root() -> Path:
    """Directory with S-57 ``.000`` cells (paths.enc_root). Skips when absent or empty."""
    raw = os.getenv("ENC_ROOT") or _paths_cfg.get("enc_root")
    if not raw:
        pytest.skip("paths.enc_root not configured (test_config.yml or ENC_ROOT)")
    root = _resolve_path(raw)
    if not root.is_dir() or not any(root.rglob("*.000")):
        pytest.skip(f"S-57 data not found in '{root}'")
    return root


def _optional_dir(env_var: str, cfg_key: str) -> Path | None:
    raw = os.getenv(env_var) or _paths_cfg.get(cfg_key)
    if not raw:
        return None
    root = _resolve_path(raw)
    return root if root.is_dir() else None


@pytest.fixture(scope="session")
def enc_root_update_old() -> Path | None:
    """Optional dir with the OUTDATED cells for update tests (paths.enc_root_update0); ``None`` if absent."""
    return _optional_dir("ENC_ROOT_UPDATE0", "enc_root_update0")


@pytest.fixture(scope="session")
def enc_root_update_new() -> Path | None:
    """Optional dir with the NEWER cells applied by update tests (paths.enc_root_update1); ``None`` if absent."""
    return _optional_dir("ENC_ROOT_UPDATE1", "enc_root_update1")


# ─── PostGIS: optional engine, test schemas, production-schema guard ──────────

@pytest.fixture(scope="session")
def postgis_engine_optional():
    """SQLAlchemy engine, or ``None`` when PostGIS is not configured/reachable (never skips).

    For tests that compare several backends and degrade to GDF/SQL-only without a database.
    """
    db_name = os.getenv("DB_NAME")
    if not db_name:
        yield None
        return
    from sqlalchemy import create_engine, text
    from sqlalchemy.engine import URL

    url = URL.create(
        "postgresql+psycopg2",
        username=os.getenv("DB_USER", "postgres"), password=os.getenv("DB_PASSWORD", ""),
        host=os.getenv("DB_HOST", "localhost"), port=int(os.getenv("DB_PORT", "5432")),
        database=db_name,
    )
    engine = create_engine(url, pool_size=2, max_overflow=0)
    try:
        with engine.connect() as conn:
            conn.execute(text("SELECT 1"))
    except Exception as exc:
        print(f"\n  [PostGIS] connection failed: {exc}")
        engine.dispose()
        yield None
        return
    yield engine
    engine.dispose()


@pytest.fixture(scope="session")
def pg_graph_schema(pg_session_schema) -> str:
    """Fresh tagged ``graph_<worker>_test`` schema: all directed/enriched/weighted graph tables go here."""
    return pg_session_schema(_integration_cfg.get("schemas", {}).get("graph", "graph"))


@pytest.fixture(scope="session")
def pg_grid_schema(pg_session_schema) -> str:
    """Fresh tagged ``grid_<worker>_test`` schema: land-grid / ring tables go here."""
    return pg_session_schema(_integration_cfg.get("schemas", {}).get("grid", "grid"))


@pytest.fixture(scope="session", autouse=True)
def production_schema_guard(postgis_engine_optional):
    """Fail the run if the content of a configured working schema is different afterwards.

    Tests only read these schemas and write to ``*_test`` schemas. No-op without PostGIS.
    """
    engine = postgis_engine_optional
    if engine is None:
        yield
        return
    from tests import _pg_safety

    schemas = _pg_safety.configured_schemas()
    before = _pg_safety.schema_content(engine, schemas)
    yield
    changes = _pg_safety.content_changes(before, _pg_safety.schema_content(engine, schemas))
    assert not changes, (
        "Working schemas changed during the integration tests: " + "; ".join(changes)
        + ". If other work changed them at the same time, run the tests again without it."
    )


def _copy_table(conn, source: str, target: str) -> None:
    """Copy a table with its indexes; without them, one enrichment query takes over 8 minutes."""
    from sqlalchemy import text

    conn.execute(text(f"DROP TABLE IF EXISTS {target} CASCADE"))
    conn.execute(text(f"CREATE TABLE {target} (LIKE {source} INCLUDING ALL)"))
    conn.execute(text(f"INSERT INTO {target} SELECT * FROM {source}"))
    conn.execute(text(f"ANALYZE {target}"))


def copy_graph_tables(engine, src_schema: str, dst_schema: str, prefix: str) -> None:
    """Copy ``{prefix}_nodes`` / ``{prefix}_edges`` from a source schema into a test schema.

    ``convert_to_directed_postgis`` reads and writes ONE schema, so the (read-only)
    production graph is copied into the test schema first. Refuses non-test destinations.
    """
    from tests import _pg_safety

    _pg_safety.validate_test_schema(dst_schema)
    with engine.begin() as conn:
        for suffix in ("_nodes", "_edges"):
            _copy_table(conn, f'"{src_schema}"."{prefix}{suffix}"', f'"{dst_schema}"."{prefix}{suffix}"')


# ═══════════════════════════════════════════════════════════════════════════════
# Graph-preparation pipeline (stage 2): shared, READ-ONLY session products.
#
#   undirected graph ─► directed base ─► enriched (GDF mem / SQL / PostGIS)
#
# Weight functions (static, directional, dynamic) write in place, so each consumer
# takes its own copy (``copy_gpkg`` / ``clone_pg_graph``) and never mutates these.
# PostGIS products live in the tagged ``graph_<worker>_test`` schema; the production
# graph is only copied from, never written to.
# ═══════════════════════════════════════════════════════════════════════════════

def _spatialite_ok() -> bool:
    import sqlite3

    try:
        conn = sqlite3.connect(":memory:")
        conn.enable_load_extension(True)
        try:
            conn.load_extension("mod_spatialite")
        except Exception:
            conn.load_extension("spatialite")
        conn.close()
        return True
    except Exception:
        return False


@pytest.fixture(scope="session")
def spatialite_available() -> bool:
    return _spatialite_ok()


@pytest.fixture(scope="session")
def graph_work_dir(keep_test_output):
    """Scratch directory for graph-preparation GeoPackages (removed unless KEEP_TEST_OUTPUT)."""
    out = Path(__file__).parent / "test_output" / "graph_prep"
    out.mkdir(parents=True, exist_ok=True)
    yield out
    if not keep_test_output:
        shutil.rmtree(out, ignore_errors=True)


@pytest.fixture(scope="session")
def copy_gpkg(graph_work_dir):
    """Factory: ``copy_gpkg(src, "name.gpkg")`` -> private writable copy in the work dir."""
    def _copy(src: Path, name: str) -> Path:
        dst = graph_work_dir / name
        if dst.exists():
            dst.unlink()
        shutil.copy2(src, dst)
        return dst

    return _copy


@pytest.fixture(scope="session")
def directed_base_gpkg(gpkg_source_path, graph_work_dir):
    """Undirected source graph converted to a directed GeoPackage (mem mode). Read-only product."""
    from nautical_graph_toolkit.core.graph import BaseGraph

    factory = MagicMock()
    factory.manager.connect.return_value = None
    target = graph_work_dir / "directed_base.gpkg"
    if target.exists():
        target.unlink()
    BaseGraph(factory).convert_to_directed_gpkg(str(gpkg_source_path), str(target), mode="mem")
    return target


@pytest.fixture(scope="session")
def mock_weights():
    """``Weights`` with a mocked factory; enough for every GeoPackage code path."""
    from nautical_graph_toolkit.core.weights import Weights

    factory = MagicMock()
    factory.manager.connect.return_value = None
    return Weights(factory)


@pytest.fixture(scope="session")
def enriched_gdf_gpkg(mock_weights, directed_base_gpkg, copy_gpkg, enc_gpkg_path, enc_names):
    """Directed graph enriched via the GDF (mem) backend. Read-only product."""
    path = copy_gpkg(directed_base_gpkg, "enriched_gdf.gpkg")
    mock_weights.enrich_edges_with_features_gpkg(
        graph_gpkg_path=str(path), enc_data_path=str(enc_gpkg_path), enc_names=enc_names,
        is_directed=True, include_sources=True, mode="mem",
    )
    return path


@pytest.fixture(scope="session")
def enriched_sql_gpkg(mock_weights, directed_base_gpkg, copy_gpkg, enc_gpkg_path, enc_names,
                      spatialite_available):
    """Directed graph enriched via the SQL (SpatiaLite) backend. Read-only product."""
    if not spatialite_available:
        pytest.skip("mod_spatialite not available")
    path = copy_gpkg(directed_base_gpkg, "enriched_sql.gpkg")
    mock_weights.enrich_edges_with_features_gpkg(
        graph_gpkg_path=str(path), enc_data_path=str(enc_gpkg_path), enc_names=enc_names,
        is_directed=True, include_sources=True, mode="sql",
    )
    return path


def make_pg_base_graph(engine, schema: str):
    """``BaseGraph`` bound to a real engine, writing to ``schema`` (must be a test schema)."""
    from nautical_graph_toolkit.core.graph import BaseGraph

    from tests import _pg_safety

    _pg_safety.validate_test_schema(schema)
    factory = MagicMock()
    factory.manager.engine = engine
    factory.manager.connect.return_value = None
    return BaseGraph(factory, graph_schema_name=schema)


def make_pg_weights(engine, enc_schema: str, cls=None):
    """``Weights`` (or ``cls``) bound to a real engine; ``manager.schema`` = ENC schema (read-only)."""
    if cls is None:
        from nautical_graph_toolkit.core.weights import Weights as cls

    factory = MagicMock()
    factory.manager.engine = engine
    factory.manager.connect.return_value = None
    factory.manager.schema = enc_schema  # required for LNDARE TIER2 land geometry
    return cls(factory)


def clone_pg_graph(engine, schema: str, src_prefix: str, dst_prefix: str) -> str:
    """Private copy of ``{src_prefix}_nodes/_edges`` under ``dst_prefix`` inside a test schema."""
    from tests import _pg_safety

    _pg_safety.validate_test_schema(schema)
    with engine.begin() as conn:
        for suffix in ("_nodes", "_edges"):
            _copy_table(conn, f'"{schema}"."{src_prefix}{suffix}"', f'"{schema}"."{dst_prefix}{suffix}"')
    return dst_prefix


def check_pg_matches_gpkg(engine, schema: str, prefix: str, directed_gpkg: Path) -> None:
    """Fail fast if the PostGIS undirected graph and the GPKG graph differ in size.

    Per-edge comparisons by ``id`` are meaningless when the two graphs are out of sync.
    """
    import geopandas as gpd
    from sqlalchemy import text

    gpkg_edges = len(gpd.read_file(str(directed_gpkg), layer="edges", engine="fiona"))
    gpkg_nodes = len(gpd.read_file(str(directed_gpkg), layer="nodes", engine="fiona"))
    with engine.connect() as conn:
        pg_edges = conn.execute(text(f'SELECT COUNT(*) FROM "{schema}"."{prefix}_edges"')).scalar()
        pg_nodes = conn.execute(text(f'SELECT COUNT(*) FROM "{schema}"."{prefix}_nodes"')).scalar()
    problems = []
    if gpkg_edges != pg_edges * 2:
        problems.append(f"  edges: GPKG directed={gpkg_edges} vs PostGIS undirected={pg_edges} (x2={pg_edges * 2})")
    if gpkg_nodes != pg_nodes:
        problems.append(f"  nodes: GPKG={gpkg_nodes} vs PostGIS={pg_nodes}")
    if problems:
        pytest.fail(
            f"Source graph mismatch between GPKG and PostGIS: update '{prefix}' in PostGIS or "
            "GPKG_SOURCE_PATH so both use the same graph.\n" + "\n".join(problems)
        )


@pytest.fixture(scope="session")
def pg_source_graph(postgis_engine, postgis_db_params, postgis_graph_schema,
                    postgis_undirected_graph_name, pg_graph_schema, directed_base_gpkg) -> str:
    """Production undirected graph copied (read-only source) into the graph TEST schema.

    Returns the table prefix inside ``pg_graph_schema``. Verifies it matches the GPKG graph.
    """
    check_pg_matches_gpkg(postgis_engine, postgis_graph_schema, postgis_undirected_graph_name,
                          directed_base_gpkg)
    copy_graph_tables(postgis_engine, postgis_graph_schema, pg_graph_schema, postgis_undirected_graph_name)
    return postgis_undirected_graph_name


@pytest.fixture(scope="session")
def pg_directed_base(postgis_engine, pg_graph_schema, pg_source_graph) -> str:
    """Directed copy of the source graph inside the graph test schema. Read-only product."""
    prefix = f"directed_base_{int(time.time())}"
    make_pg_base_graph(postgis_engine, pg_graph_schema).convert_to_directed_postgis(
        source_table_prefix=pg_source_graph, target_table_prefix=prefix,
        edges_schema=pg_graph_schema, drop_existing=True,
    )
    return prefix


@pytest.fixture(scope="session")
def pg_enriched(postgis_engine, pg_graph_schema, pg_directed_base, postgis_enc_schema, enc_names) -> str:
    """Directed graph enriched via PostGIS inside the graph test schema. Read-only product."""
    prefix = clone_pg_graph(postgis_engine, pg_graph_schema, pg_directed_base,
                            f"enriched_{int(time.time())}")
    make_pg_weights(postgis_engine, postgis_enc_schema).enrich_edges_with_features_postgis(
        graph_name=prefix, enc_names=enc_names, schema_name=pg_graph_schema,
        enc_schema=postgis_enc_schema, is_directed=True, include_sources=True,
    )
    return prefix
