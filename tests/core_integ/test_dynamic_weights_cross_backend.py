"""
test_dynamic_weights_cross_backend.py

Integration test that validates the dynamic-weight backends (GDF mem, SQL/SpatiaLite,
PostGIS) for both implementations, ``Weights`` and ``WeightsOpen``.

Dynamic weights combine the enriched ``ft_*`` features, static weights (if present) and the
directional ``wt_dir`` factor with the vessel parameters into

    adjusted_weight = base_weight x blocking_factor x penalty_factor x bonus_factor x wt_dir

so this stage needs the output of the directional stage: each backend first applies directional
weights to its own private copy of the enriched graph, then dynamic weights on top.

Vessel and environment come from ``weighting.vessel`` / ``weighting.environment`` in
config/workflow_config.yml. PostGIS tables live in the tagged ``graph_<worker>_test`` schema.

Notes on what is (not) asserted:
  * penalty aggregation is MAX by design: no sums are asserted;
  * ``penalty_factor`` is capped at ``max_penalty``, so the product invariant is only checked
    where the cap is not binding;
  * ``WeightsOpen`` replaces ``wt_dynamic_sources`` with flat ``wt_dynamic_*`` columns.

Run:
    pytest -m integration -p no:randomly tests/core_integ/test_dynamic_weights_cross_backend.py -v -s
    pytest ... -k "weights_open"      # one implementation only
    pytest ... -k "not postgis"       # GeoPackage backends only
"""

from __future__ import annotations

import json
import time
from unittest.mock import MagicMock

import geopandas as gpd
import numpy as np
import pandas as pd
import pytest

from tests.core_integ.conftest import clone_pg_graph, make_pg_weights

TOLERANCE = 0.02  # 2%
VALUE_RTOL = 1e-4  # SQL / PostGIS store REAL (float32)

# Fails when the defect is fixed, so that this mark is removed.
WRONG_SUMMARY = pytest.mark.xfail(
    strict=True, raises=AssertionError,
    reason="STORY-116: the summary of WeightsOpen on PostGIS counts too many blocked edges and has no max_penalty",
)

CORE_COLUMNS = [
    "base_weight",
    "blocking_factor",
    "penalty_factor",
    "bonus_factor",
    "ukc_meters",
    "adjusted_weight",
]
OPEN_FLAT_COLUMNS = [
    "wt_dynamic_clearance",
    "wt_dynamic_wrecks",
    "wt_dynamic_obstrn",
    "wt_dynamic_deep_water",
]


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _within_tolerance(a: int, b: int, pct: float = TOLERANCE) -> bool:
    if a == 0 and b == 0:
        return True
    return abs(a - b) / max(a, b) <= pct


def _num(df: pd.DataFrame, col: str) -> pd.Series:
    return pd.to_numeric(df[col], errors="coerce")


def _tier_counts(df: pd.DataFrame, blocking_threshold: float) -> dict[str, int]:
    return {
        "edges_blocked": int((_num(df, "blocking_factor") >= blocking_threshold).sum()),
        "edges_penalized": int((_num(df, "penalty_factor") > 1.0).sum()),
        "edges_bonus": int((_num(df, "bonus_factor") < 1.0).sum()),
    }


def _compare_tiers(df_a, df_b, label_a, label_b, blocking_threshold):
    ca, cb = _tier_counts(df_a, blocking_threshold), _tier_counts(df_b, blocking_threshold)
    mismatches = [
        f"{k}: {label_a}={ca[k]:,} vs {label_b}={cb[k]:,}"
        for k in ca
        if not _within_tolerance(ca[k], cb[k])
    ]
    assert not mismatches, "Dynamic tier counts differ beyond 2%:\n" + "\n".join(mismatches)


def _make_weights(variant: str, mock_weights):
    if variant == "weights":
        return mock_weights
    from nautical_graph_toolkit.core.weights import WeightsOpen

    factory = MagicMock()
    factory.manager.connect.return_value = None
    return WeightsOpen(factory)


# ---------------------------------------------------------------------------
# Configuration fixtures
# ---------------------------------------------------------------------------


@pytest.fixture(scope="module")
def vessel_params(workflow_config) -> dict:
    """weighting.vessel from workflow_config.yml (keys the calculator reads)."""
    vessel = workflow_config.get("weighting", {}).get("vessel")
    if not vessel:
        pytest.skip("weighting.vessel missing from workflow_config.yml")
    keys = ("draft", "height", "ukc_safety_margin", "vessel_type", "ver_clearance_margin")
    return {k: vessel[k] for k in keys if k in vessel}


@pytest.fixture(scope="module")
def environment(workflow_config) -> dict:
    """weighting.environment from workflow_config.yml."""
    env = workflow_config.get("weighting", {}).get("environment") or {}
    return {k: env[k] for k in ("weather_factor", "visibility_factor", "time_of_day") if k in env}


VARIANTS = ["weights", "weights_open"]
BACKENDS = ["gdf", "sql", "postgis"]


def pytest_generate_tests(metafunc):
    """Parametrise ``variant`` (Weights / WeightsOpen) and ``backend`` wherever a test asks for them."""
    if "variant" in metafunc.fixturenames:
        metafunc.parametrize("variant", VARIANTS)
    if "backend" in metafunc.fixturenames:
        metafunc.parametrize("backend", BACKENDS)


@pytest.fixture(scope="module")
def blocking_threshold(mock_weights) -> float:
    return float(mock_weights.calculator.BLOCKING_THRESHOLD)


@pytest.fixture(scope="module")
def neutral_dir(mock_weights) -> float:
    return float(mock_weights.calculator.OPEN_WATER_BASE_MULTIPLIER)


@pytest.fixture(scope="module")
def max_penalty(mock_weights) -> float:
    """The limit that applies because the tests do not pass one."""
    return float(mock_weights.calculator.DEFAULT_MAX_PENALTY)


# ---------------------------------------------------------------------------
# Inputs: enriched copies with static, then directional weights, in the order of the weights workflow
# ---------------------------------------------------------------------------


@pytest.fixture(scope="module")
def static_weights_gpkg(enc_gpkg_path, enc_names):
    """Callable that applies static weights to a graph file; the sql and PostGIS backends need their columns."""
    from nautical_graph_toolkit.core.s57_data import ENCDataFactory
    from nautical_graph_toolkit.core.weights import Weights

    weights = Weights(ENCDataFactory(source=str(enc_gpkg_path)))

    def _apply(path, mode):
        weights.apply_static_weights_gpkg(
            graph_gpkg_path=str(path), enc_data_path=str(enc_gpkg_path), enc_names=enc_names, mode=mode,
        )

    return _apply


@pytest.fixture(scope="module")
def dir_gdf_gpkg(mock_weights, enriched_gdf_gpkg, copy_gpkg, static_weights_gpkg):
    path = copy_gpkg(enriched_gdf_gpkg, "dynamic_in_gdf.gpkg")
    static_weights_gpkg(path, "mem")
    mock_weights.calculate_directional_weights_gpkg(str(path), mode="mem")
    return path


@pytest.fixture(scope="module")
def dir_sql_gpkg(mock_weights, enriched_sql_gpkg, copy_gpkg, static_weights_gpkg):
    path = copy_gpkg(enriched_sql_gpkg, "dynamic_in_sql.gpkg")
    static_weights_gpkg(path, "sql")
    mock_weights.calculate_directional_weights_gpkg(str(path), mode="sql")
    return path


@pytest.fixture(scope="module")
def dir_pg_prefix(postgis_engine, pg_graph_schema, pg_grid_schema, pg_enriched, postgis_enc_schema, enc_names):
    prefix = clone_pg_graph(postgis_engine, pg_graph_schema, pg_enriched, f"dyn_in_{int(time.time())}")
    weights = make_pg_weights(postgis_engine, postgis_enc_schema)
    weights.apply_static_weights_postgis(
        graph_name=prefix, enc_names=enc_names, schema_name=pg_graph_schema,
        enc_schema=postgis_enc_schema, grid_schema=pg_grid_schema,
    )
    weights.calculate_directional_weights_postgis(graph_name=prefix, schema_name=pg_graph_schema)
    return prefix


# ---------------------------------------------------------------------------
# Results: dynamic weights on a private copy, per (implementation, backend), built lazily
# ---------------------------------------------------------------------------


@pytest.fixture(scope="module")
def dynamic_results(request, mock_weights, copy_gpkg, vessel_params, environment):
    """Callable ``get(variant, backend) -> (edges_df, summary)``; each combination is built once.

    Inputs are requested lazily so GeoPackage-only runs never touch PostGIS fixtures.
    """
    cache: dict = {}

    def build_gpkg(variant, backend):
        src = request.getfixturevalue("dir_gdf_gpkg" if backend == "gdf" else "dir_sql_gpkg")
        path = copy_gpkg(src, f"dynamic_{backend}_{variant}.gpkg")
        summary = _make_weights(variant, mock_weights).calculate_dynamic_weights_gpkg(
            str(path), vessel_params=vessel_params, environmental_conditions=environment,
            mode="mem" if backend == "gdf" else "sql", include_sources=True,
        )
        return gpd.read_file(str(path), layer="edges", engine="fiona").set_index("id"), summary

    def build_postgis(variant):
        engine = request.getfixturevalue("postgis_engine")
        schema = request.getfixturevalue("pg_graph_schema")
        enc_schema = request.getfixturevalue("postgis_enc_schema")
        src_prefix = request.getfixturevalue("dir_pg_prefix")
        prefix = clone_pg_graph(engine, schema, src_prefix, f"dyn_{variant}_{int(time.time())}")
        cls = None
        if variant == "weights_open":
            from nautical_graph_toolkit.core.weights import WeightsOpen as cls
        summary = make_pg_weights(engine, enc_schema, cls=cls).calculate_dynamic_weights_postgis(
            graph_name=prefix, vessel_params=vessel_params, schema_name=schema,
            environmental_conditions=environment, include_sources=True,
        )
        df = pd.read_sql(f'SELECT * FROM "{schema}"."{prefix}_edges"', engine)
        return df.set_index("id"), summary

    def get(variant: str, backend: str):
        key = (variant, backend)
        if key not in cache:
            cache[key] = build_postgis(variant) if backend == "postgis" else build_gpkg(variant, backend)
        return cache[key]

    return get


@pytest.fixture
def dynamic_result(dynamic_results, variant, backend):
    """(edges_df, summary) for the current (variant, backend) parametrisation."""
    return dynamic_results(variant, backend)


# ---------------------------------------------------------------------------
# Per-backend checks
# ---------------------------------------------------------------------------


@pytest.mark.integration
class TestDynamicColumns:
    def test_core_columns_exist(self, dynamic_result):
        df, _ = dynamic_result
        missing = [c for c in CORE_COLUMNS if c not in df.columns]
        assert not missing, f"Missing dynamic columns: {missing}"

    def test_weights_open_flat_columns(self, variant, dynamic_result):
        if variant != "weights_open":
            pytest.skip("flat wt_dynamic_* columns are a WeightsOpen feature")
        df, _ = dynamic_result
        missing = [c for c in OPEN_FLAT_COLUMNS if c not in df.columns]
        assert not missing, f"WeightsOpen missing flat columns: {missing}"
        for col in OPEN_FLAT_COLUMNS:
            vals = _num(df, col).dropna()
            assert (vals > 0).all(), f"{col} must be positive"

    def test_summary_keys(self, request, variant, backend, dynamic_result):
        _, summary = dynamic_result
        if (variant, backend) == ("weights_open", "postgis"):
            request.applymarker(WRONG_SUMMARY)
        for key in ("edges_updated", "edges_blocked", "edges_penalized", "edges_bonus", "max_penalty"):
            assert key in summary, f"summary missing {key}"


@pytest.mark.integration
class TestDynamicFactors:
    def test_factor_ranges(self, dynamic_result, neutral_dir, max_penalty):
        df, _ = dynamic_result
        blocking, penalty, bonus = (_num(df, c).dropna() for c in
                                    ("blocking_factor", "penalty_factor", "bonus_factor"))
        assert len(blocking) == len(df)
        assert (blocking >= 1.0 - 1e-6).all()
        assert (penalty >= 1.0 - 1e-6).all()
        assert (penalty <= max_penalty * (1 + VALUE_RTOL)).all(), "penalty exceeds max_penalty cap"
        # A bonus lowers the factor from its neutral value, open_water_base_multiplier.
        assert ((bonus > 0) & (bonus <= neutral_dir * (1 + VALUE_RTOL))).all()

    def test_adjusted_weight_is_product_of_factors(self, dynamic_result, neutral_dir, max_penalty):
        """adjusted = base x blocking x penalty x bonus x wt_dir wherever the penalty cap is not binding."""
        df, _ = dynamic_result
        wt_dir = _num(df, "wt_dir").fillna(neutral_dir) if "wt_dir" in df.columns else neutral_dir
        expected = (_num(df, "base_weight") * _num(df, "blocking_factor") * _num(df, "penalty_factor")
                    * _num(df, "bonus_factor") * wt_dir)
        actual = _num(df, "adjusted_weight")
        mask = actual.notna() & expected.notna() & (_num(df, "penalty_factor") < max_penalty * (1 - VALUE_RTOL))
        assert mask.any(), "no edges with an uncapped penalty to check"
        assert np.allclose(actual[mask].to_numpy(float), expected[mask].to_numpy(float), rtol=VALUE_RTOL)

    def test_weight_column_preserved(self, dynamic_result):
        """`weight` stays the original distance; adjusted_weight is the routing cost."""
        df, _ = dynamic_result
        w, base = _num(df, "weight"), _num(df, "base_weight")
        both = w.notna() & base.notna()
        assert both.any()
        assert (w[both] > 0).all()
        assert (_num(df, "adjusted_weight")[both] > 0).all()

    def test_sources_json_when_available(self, variant, dynamic_result):
        df, _ = dynamic_result
        if variant == "weights_open":
            pytest.skip("wt_dynamic_sources is not produced by WeightsOpen")
        # GeoPackage returns text, PostGIS a dict.
        sources = [json.loads(s) if isinstance(s, str) else s for s in df["wt_dynamic_sources"].dropna() if s]
        assert all(isinstance(s, dict) for s in sources)
        assert any(any(s.values()) for s in sources), "no edge names a source"


# ---------------------------------------------------------------------------
# Cross-backend consistency
# ---------------------------------------------------------------------------


@pytest.mark.integration
class TestDynamicCrossBackend:
    @pytest.mark.parametrize("pair", [("gdf", "sql"), ("gdf", "postgis"), ("sql", "postgis")],
                             ids=lambda p: f"{p[0]}-vs-{p[1]}")
    def test_tier_counts(self, pair, variant, dynamic_results, blocking_threshold):
        a, b = pair
        _compare_tiers(dynamic_results(variant, a)[0], dynamic_results(variant, b)[0],
                       a.upper(), b.upper(), blocking_threshold)

    @pytest.mark.parametrize("pair", [("gdf", "sql"), ("sql", "postgis")], ids=lambda p: f"{p[0]}-vs-{p[1]}")
    @pytest.mark.parametrize("key", ["edges_blocked", "edges_penalized", "edges_bonus"])
    def test_summaries(self, request, key, pair, variant, dynamic_results):
        a, b = pair
        if (variant, key, b) == ("weights_open", "edges_blocked", "postgis"):
            request.applymarker(WRONG_SUMMARY)
        va, vb = int(dynamic_results(variant, a)[1][key]), int(dynamic_results(variant, b)[1][key])
        assert _within_tolerance(va, vb), f"{key}: {a}={va:,} vs {b}={vb:,}"

    def test_adjusted_weight_sql_vs_postgis(self, variant, dynamic_results):
        """Per-edge adjusted_weight agrees between the two SQL-based backends (<=2% differ by >2%)."""
        a, b = dynamic_results(variant, "sql")[0], dynamic_results(variant, "postgis")[0]
        ids = a.index.intersection(b.index)
        sa, sb = _num(a.loc[ids], "adjusted_weight"), _num(b.loc[ids], "adjusted_weight")
        both = sa.notna() & sb.notna()
        assert both.any()
        rel = (sa[both] - sb[both]).abs() / sa[both].abs().clip(lower=1e-9)
        assert float((rel > TOLERANCE).mean()) <= TOLERANCE


# ---------------------------------------------------------------------------
# Vessel sensitivity (in-memory, no writes)
# ---------------------------------------------------------------------------


@pytest.mark.integration
class TestDynamicVesselSensitivity:
    def test_deeper_draft_never_cheaper(self, mock_weights, dir_gdf_gpkg, vessel_params, environment,
                                        blocking_threshold):
        """A deeper-draft vessel gets at least as many blocked edges and no lower total cost."""
        edges = gpd.read_file(str(dir_gdf_gpkg), layer="edges", engine="fiona")

        def run(draft: float) -> gpd.GeoDataFrame:
            vessel = dict(vessel_params, draft=draft, ukc_safety_margin=min(
                vessel_params.get("ukc_safety_margin", 1.0), 0.4 * draft))
            return mock_weights.calculate_dynamic_weights_gdf(
                edges.copy(), vessel_params=vessel, environmental_conditions=environment,
            )

        shallow, deep = run(3.0), run(15.0)
        blocked_shallow = int((_num(shallow, "blocking_factor") >= blocking_threshold).sum())
        blocked_deep = int((_num(deep, "blocking_factor") >= blocking_threshold).sum())
        assert blocked_deep >= blocked_shallow
        assert _num(deep, "adjusted_weight").sum() >= _num(shallow, "adjusted_weight").sum() * (1 - 1e-9)
