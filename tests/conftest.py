"""
Shared pytest fixtures and configuration for all tests.

Directory → marker mapping (applied automatically, see ``pytest_collection_modifyitems``):
    tests/core/, tests/utils/                    → ``unit``         (default run)
    tests/core_integ/, tests/utils_integ/   → ``integration``  (opt-in: ``-m integration``)

PostGIS test schemas are created through the ``pg_test_schema`` factory, which
enforces the ``_test`` suffix and tags/untags schemas safely (see ``tests/_pg_safety.py``).
They are dropped after each test unless ``--keep-test-schemas`` or ``KEEP_TEST_OUTPUT=1``.
"""

import logging
import os
from pathlib import Path

import pytest
from dotenv import load_dotenv

from tests import _pg_safety

PROJECT_ROOT = Path(__file__).resolve().parent.parent
TESTS_ROOT = Path(__file__).resolve().parent

# DB credentials only (secrets) — everything else comes from config/*.yml
load_dotenv(PROJECT_ROOT / ".env")

logger = logging.getLogger(__name__)

_UNIT_DIRS = ("core", "utils")
_INTEGRATION_DIRS = ("core_integ", "utils_integ")


# ─── Options & collection ─────────────────────────────────────────────────────

def pytest_addoption(parser):
    parser.addoption(
        "--keep-test-schemas",
        action="store_true",
        default=False,
        help="Keep PostGIS *_test schemas created by tests (default: drop them at teardown).",
    )


# Integration execution order (module stems). Stage 1 imports data, stage 2 prepares the
# graph, stage 3 exercises utilities. This is execution order only: every stage reads
# committed source data and none requires a previous stage to have run in the same session.
INTEGRATION_ORDER = (
    # 1. data import
    "test_s57_converter",
    "test_deep_s57_converter",
    "test_enc_factory",
    # 2. graph preparation
    "test_convert_to_directed_real",
    "test_enrich_features_cross_backend",
    "test_static_weights_cross_backend",
    "test_directional_weights_cross_backend",
    "test_dynamic_weights_cross_backend",
    # 3. utilities
    "test_buffer_methods",
    "test_buffer_geometry_utils",
    "test_buffer_land_geometry_utils",
    "test_bearing_cross_backend",
    "test_working_schema_check_postgis",
)
_ORDER_INDEX = {name: i for i, name in enumerate(INTEGRATION_ORDER)}


# Not trylast: the integration marker must be added before pytest's own `-m` deselection runs.
def pytest_collection_modifyitems(config, items):
    """Mark tests by top-level directory, then order integration modules by stage.

    Integration tests are left out unless ``-m`` names them. pytest.ini alone is not enough,
    because any ``-m`` on the command line (such as ``-m "not slow"``) replaces its default.
    """
    for item in items:
        try:
            top = Path(str(item.fspath)).resolve().relative_to(TESTS_ROOT).parts[0]
        except (ValueError, IndexError):
            continue
        if top in _INTEGRATION_DIRS:
            item.add_marker(pytest.mark.integration)
        elif top in _UNIT_DIRS:
            item.add_marker(pytest.mark.unit)

    if "integration" not in (config.option.markexpr or ""):
        left_out = [item for item in items if item.get_closest_marker("integration")]
        items[:] = [item for item in items if not item.get_closest_marker("integration")]
        if left_out:
            config.hook.pytest_deselected(items=left_out)

    # Stable sort: listed modules in stage order, everything else keeps its relative position after them.
    items.sort(key=lambda it: _ORDER_INDEX.get(Path(str(it.fspath)).stem, len(_ORDER_INDEX)))


# ─── Paths & config ───────────────────────────────────────────────────────────

@pytest.fixture
def project_root():
    """Return the project root directory."""
    return PROJECT_ROOT


@pytest.fixture
def test_data_dir(project_root):
    """Return the test data directory."""
    return project_root / "data" / "ENC_ROOT"


@pytest.fixture
def test_output_dir(tmp_path):
    """Create a temporary directory for test outputs."""
    return tmp_path / "test_output"


def _load_yaml_config(name: str) -> dict:
    import yaml

    cfg_path = PROJECT_ROOT / "config" / name
    if not cfg_path.exists():
        pytest.skip(f"config not found: {cfg_path}")
    with open(cfg_path) as f:
        return yaml.safe_load(f) or {}


@pytest.fixture(scope="session")
def workflow_config() -> dict:
    """Parsed config/workflow_config.yml (single source of truth for workflow tunables)."""
    return _load_yaml_config("workflow_config.yml")


@pytest.fixture(scope="session")
def test_config() -> dict:
    """Parsed config/test_config.yml (shared integration-test parameters)."""
    return _load_yaml_config("test_config.yml")


@pytest.fixture(scope="session")
def configured_simplify_tolerance(workflow_config) -> float:
    """weighting.buffer_zones.simplify_tolerance from workflow_config.yml (must be > 0)."""
    tol = workflow_config.get("weighting", {}).get("buffer_zones", {}).get("simplify_tolerance")
    if not tol or tol <= 0:
        pytest.skip("weighting.buffer_zones.simplify_tolerance not set (>0) in workflow_config.yml")
    return float(tol)


# ─── Output retention ─────────────────────────────────────────────────────────

@pytest.fixture(scope="session")
def keep_test_output() -> bool:
    """True if KEEP_TEST_OUTPUT=1|true|yes. Preserves output files/tables after tests."""
    return os.getenv("KEEP_TEST_OUTPUT", "").lower() in ("1", "true", "yes")


@pytest.fixture(scope="session")
def keep_test_schemas(request, keep_test_output) -> bool:
    """True if ``--keep-test-schemas`` was passed or KEEP_TEST_OUTPUT is set."""
    return request.config.getoption("--keep-test-schemas") or keep_test_output


# ─── PostGIS (one engine per session) ─────────────────────────────────────────

def load_postgis_params() -> dict:
    """PostGIS connection params from DB_* env vars. Skips if not configured or unreachable."""
    db_name = os.getenv("DB_NAME")
    if not db_name:
        pytest.skip("PostGIS not configured (DB_NAME not set)")
    params = {
        "dbname": db_name,
        "user": os.getenv("DB_USER", "postgres"),
        "password": os.getenv("DB_PASSWORD", ""),
        "host": os.getenv("DB_HOST", "localhost"),
        "port": os.getenv("DB_PORT", "5432"),
    }
    psycopg2 = pytest.importorskip("psycopg2")
    try:
        psycopg2.connect(connect_timeout=5, **params).close()
    except Exception as e:
        pytest.skip(f"PostGIS not reachable: {e}")
    return params


@pytest.fixture(scope="session")
def postgis_db_params() -> dict:
    """See :func:`load_postgis_params`."""
    return load_postgis_params()


@pytest.fixture(scope="session")
def postgis_engine(postgis_db_params):
    """Single SQLAlchemy engine shared by all test-side DB work; disposed at session end."""
    from sqlalchemy import create_engine
    from sqlalchemy.engine import URL

    p = postgis_db_params
    url = URL.create(
        "postgresql+psycopg2",
        username=p["user"], password=p["password"],
        host=p["host"], port=int(p["port"]), database=p["dbname"],
    )
    engine = create_engine(url, pool_size=2, max_overflow=0)
    yield engine
    engine.dispose()


_schemas_in_use: set[str] = set()


def _schema_factory(postgis_engine, keep_test_schemas, worker_id):
    """Generator behind ``pg_test_schema`` (function scope) and ``pg_session_schema`` (session scope)."""
    worker = "main" if worker_id == "master" else worker_id
    created: list[str] = []

    def _make(base: str) -> str:
        name = _pg_safety.validate_test_schema(f"{base}_{worker}{_pg_safety.TEST_SCHEMA_SUFFIX}")
        if name in _schemas_in_use:
            raise RuntimeError(f"Schema {name!r} is already in use by another fixture; choose another name")
        with postgis_engine.begin() as conn:
            _pg_safety.create_test_schema(conn, name)
        _schemas_in_use.add(name)
        created.append(name)
        return name

    yield _make

    _schemas_in_use.difference_update(created)
    for name in created:
        if keep_test_schemas:
            logger.warning("Keeping test schema %r (--keep-test-schemas / KEEP_TEST_OUTPUT)", name)
            continue
        with postgis_engine.begin() as conn:
            _pg_safety.drop_test_schema(conn, name)


@pytest.fixture
def pg_test_schema(postgis_engine, keep_test_schemas, worker_id):
    """Factory: ``pg_test_schema("ports")`` → fresh, tagged schema ``ports_<worker>_test``.

    The worker id (``gw0``…, or ``main`` without xdist) keeps parallel workers apart.
    All created schemas are re-validated and dropped at teardown unless kept.
    """
    yield from _schema_factory(postgis_engine, keep_test_schemas, worker_id)


@pytest.fixture(scope="session")
def pg_session_schema(postgis_engine, keep_test_schemas, worker_id):
    """Session-scoped twin of ``pg_test_schema`` for stages that share a schema (graph prep, grid)."""
    yield from _schema_factory(postgis_engine, keep_test_schemas, worker_id)


# ─── Real-data snapshots (tests/data/snapshots, built by scripts/make_snapshots.py) ──────────

@pytest.fixture(scope="session")
def snapshot_manifest() -> dict:
    from tests._snapshots import load_manifest

    return load_manifest()


@pytest.fixture(scope="session")
def goldengate_graph(tmp_path_factory):
    """Golden Gate approach graph: a clipped copy of a real weighted H3 graph (nx.DiGraph).

    Loaded through the project's own ``BaseGraph.load_graph_from_gpkg``. Structure is frozen;
    tests that need to change it must ``.copy()`` first. Takes a few seconds, once per session
    (once per xdist worker).
    """
    from unittest.mock import MagicMock

    import networkx as nx

    from nautical_graph_toolkit.core.graph import BaseGraph
    from tests._snapshots import extract_graph_gpkg

    gpkg = extract_graph_gpkg(tmp_path_factory.mktemp("goldengate"))
    graph = BaseGraph(MagicMock()).load_graph_from_gpkg(str(gpkg), directed=True)
    return nx.freeze(graph)


@pytest.fixture(scope="session")
def goldengate_routes() -> dict:
    """Real-run routes clipped to the snapshot box: ``{"pass1"|"pass2"|"pass3": {coords, properties}}``."""
    from tests._snapshots import load_routes

    return load_routes()


@pytest.fixture(scope="session")
def goldengate_enc_gpkg(tmp_path_factory):
    """Path to the decompressed ENC layer GeoPackage (``S57Advanced`` output for US5OAKFF + US5OAKFG)."""
    from tests._snapshots import extract_enc_gpkg

    return extract_enc_gpkg(tmp_path_factory.mktemp("goldengate_enc"))


@pytest.fixture(scope="session")
def goldengate_enc_factory(goldengate_enc_gpkg):
    """Real ``ENCDataFactory`` (GPKGManager, file backend, no database) over the ENC snapshot."""
    from nautical_graph_toolkit.core.s57_data import ENCDataFactory

    return ENCDataFactory(str(goldengate_enc_gpkg))
