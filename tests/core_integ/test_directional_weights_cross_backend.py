"""
test_directional_weights_cross_backend.py

Integration test that validates the directional-weight backends (GDF mem, SQL/SpatiaLite,
PostGIS) on the same enriched, directed graph.

Directional weights compare each edge's bearing (``dir_edge_fwd``) with the S-57 traffic
orientation (``ft_orient``) and assign ``wt_dir`` from configured angle bands
(``weight_settings.directional_weights.angle_bands``).

Inputs are the read-only enriched products from tests/core_integ/conftest.py
(``enriched_gdf_gpkg`` / ``enriched_sql_gpkg`` / ``pg_enriched``); every backend runs on its
own private copy. PostGIS tables live in the tagged ``graph_<worker>_test`` schema.

Run:
    pytest -m integration -p no:randomly tests/core_integ/test_directional_weights_cross_backend.py -v -s
    pytest ... -k "not postgis"       # GeoPackage backends only

Environment: same as the enrich / static tests (GPKG_SOURCE_PATH, ENC_GPKG_PATH, ENC_NAMES,
DB_* and the postgis.* keys of config/test_config.yml).
"""

from __future__ import annotations

import time

import geopandas as gpd
import numpy as np
import pandas as pd
import pytest

from tests.core_integ.conftest import clone_pg_graph, make_pg_weights

TOLERANCE = 0.02  # 2%
SUMMARY_KEYS = (
    "edges_with_orient",
    "edges_rewarded",
    "edges_small_penalty",
    "edges_moderate_penalty",
    "edges_opposite",
    "edges_twoway_reversed",
)
DIR_COLUMNS = ["dir_edge_fwd", "dir_diff", "wt_dir", "dir_band"]


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _within_tolerance(a: int, b: int, pct: float = TOLERANCE) -> bool:
    if a == 0 and b == 0:
        return True
    return abs(a - b) / max(a, b) <= pct


def _has_orient(df: pd.DataFrame) -> pd.Series:
    return pd.to_numeric(df["ft_orient"], errors="coerce").notna()


def _band_counts(df: pd.DataFrame) -> dict[int, int]:
    bands = pd.to_numeric(df["dir_band"], errors="coerce").dropna().astype(int)
    return bands.value_counts().to_dict()


def _compare_band_counts(df_a, df_b, label_a, label_b):
    ca, cb = _band_counts(df_a), _band_counts(df_b)
    mismatches = [
        f"band {band}: {label_a}={ca.get(band, 0):,} vs {label_b}={cb.get(band, 0):,}"
        for band in sorted(set(ca) | set(cb))
        if not _within_tolerance(ca.get(band, 0), cb.get(band, 0))
    ]
    assert not mismatches, "dir_band counts differ beyond 2%:\n" + "\n".join(mismatches)


def _compare_summaries(sa: dict, sb: dict, label_a, label_b):
    mismatches = [
        f"{key}: {label_a}={sa[key]:,} vs {label_b}={sb[key]:,}"
        for key in SUMMARY_KEYS
        if key in sa and key in sb and not _within_tolerance(int(sa[key]), int(sb[key]))
    ]
    assert not mismatches, "Directional summary counts differ beyond 2%:\n" + "\n".join(mismatches)


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


@pytest.fixture(scope="module")
def dir_config(mock_weights):
    """(angle_bands sorted by max_angle, neutral wt_dir) from the same config the code uses."""
    bands = mock_weights._load_directional_config()[1]
    return bands, float(mock_weights.calculator.OPEN_WATER_BASE_MULTIPLIER)


@pytest.fixture(scope="module")
def directional_gdf_result(mock_weights, enriched_gdf_gpkg, copy_gpkg):
    """Directional weights via GDF (mem) on a private copy. Returns (edges_df, summary)."""
    path = copy_gpkg(enriched_gdf_gpkg, "directional_gdf.gpkg")
    summary = mock_weights.calculate_directional_weights_gpkg(str(path), mode="mem")
    gdf = gpd.read_file(str(path), layer="edges", engine="fiona")
    return gdf.set_index("id"), summary


@pytest.fixture(scope="module")
def directional_sql_result(mock_weights, enriched_sql_gpkg, copy_gpkg):
    """Directional weights via SQL (SpatiaLite) on a private copy. Returns (edges_df, summary)."""
    path = copy_gpkg(enriched_sql_gpkg, "directional_sql.gpkg")
    summary = mock_weights.calculate_directional_weights_gpkg(str(path), mode="sql")
    gdf = gpd.read_file(str(path), layer="edges", engine="fiona")
    return gdf.set_index("id"), summary


@pytest.fixture(scope="module")
def directional_postgis_result(postgis_engine, pg_graph_schema, pg_enriched, postgis_enc_schema):
    """Directional weights via PostGIS on a private copy in the graph TEST schema."""
    prefix = clone_pg_graph(postgis_engine, pg_graph_schema, pg_enriched, f"dir_{int(time.time())}")
    weights_pg = make_pg_weights(postgis_engine, postgis_enc_schema)
    summary = weights_pg.calculate_directional_weights_postgis(graph_name=prefix, schema_name=pg_graph_schema)
    df = pd.read_sql(f'SELECT * FROM "{pg_graph_schema}"."{prefix}_edges"', postgis_engine)
    return df.set_index("id"), summary


@pytest.fixture(params=["gdf", "sql", "postgis"])
def directional_df(request):
    """Edges frame of each backend, so per-backend checks run once per backend."""
    return request.getfixturevalue(f"directional_{request.param}_result")[0]


# ---------------------------------------------------------------------------
# Per-backend checks
# ---------------------------------------------------------------------------


@pytest.mark.integration
class TestDirectionalColumns:
    def test_columns_exist(self, directional_df):
        missing = [c for c in DIR_COLUMNS if c not in directional_df.columns]
        assert not missing, f"Missing directional columns: {missing}"

    def test_enrichment_provided_orientation(self, directional_df):
        """The enriched graph must carry some ft_orient, otherwise nothing is exercised."""
        assert _has_orient(directional_df).sum() > 0, "No edges with ft_orient in the enriched graph"


@pytest.mark.integration
class TestDirectionalRanges:
    def test_bearing_range(self, directional_df):
        fwd = pd.to_numeric(directional_df["dir_edge_fwd"], errors="coerce").dropna()
        assert len(fwd) > 0
        assert (fwd >= 0).all() and (fwd < 360).all()

    def test_dir_diff_range(self, directional_df):
        diff = pd.to_numeric(directional_df["dir_diff"], errors="coerce").dropna()
        assert len(diff) > 0
        assert (diff >= 0).all() and (diff <= 180 + 1e-6).all()

    def test_dir_diff_only_where_orient(self, directional_df):
        has = _has_orient(directional_df)
        diff = pd.to_numeric(directional_df["dir_diff"], errors="coerce")
        assert int(diff.notna().sum()) == int(has.sum())


@pytest.mark.integration
class TestDirectionalWeights:
    def test_wt_dir_values_are_configured_weights(self, directional_df, dir_config):
        """Every wt_dir is either a configured band weight or the neutral value."""
        bands, neutral = dir_config
        allowed = np.array([b["weight"] for b in bands] + [neutral], dtype=float)
        wt = pd.to_numeric(directional_df["wt_dir"], errors="coerce").dropna().to_numpy(dtype=float)
        assert len(wt) > 0
        ok = np.isclose(wt[:, None], allowed[None, :], rtol=1e-5).any(axis=1)
        assert ok.all(), f"{int((~ok).sum()):,} wt_dir values not in configured weights {sorted(set(allowed))}"

    def test_edges_without_orient_are_neutral(self, directional_df, dir_config):
        _, neutral = dir_config
        wt = pd.to_numeric(directional_df.loc[~_has_orient(directional_df), "wt_dir"], errors="coerce")
        wt = wt.dropna()
        if wt.empty:
            pytest.skip("Every edge has ft_orient (or wt_dir is NULL without it)")
        assert np.allclose(wt.to_numpy(dtype=float), neutral, rtol=1e-5)

    def test_band_matches_dir_diff(self, directional_df, dir_config):
        """dir_band is the first band whose max_angle >= dir_diff (<=2% at float boundaries)."""
        bands, _ = dir_config
        sub = directional_df[_has_orient(directional_df)]
        diff = pd.to_numeric(sub["dir_diff"], errors="coerce").to_numpy(dtype=float)
        band = pd.to_numeric(sub["dir_band"], errors="coerce").to_numpy(dtype=float)
        valid = ~np.isnan(diff) & ~np.isnan(band)
        assert valid.any()
        limits = np.array([b["max_angle"] for b in bands], dtype=float)
        expected = np.searchsorted(limits, diff[valid], side="left")
        expected = np.minimum(expected, len(bands) - 1)
        mismatch = float((expected != band[valid]).mean())
        assert mismatch <= TOLERANCE, f"{mismatch:.2%} of edges have a dir_band inconsistent with dir_diff"

    def test_bands_in_range(self, directional_df, dir_config):
        bands, _ = dir_config
        b = pd.to_numeric(directional_df["dir_band"], errors="coerce").dropna()
        assert ((b >= 0) & (b < len(bands))).all()


# ---------------------------------------------------------------------------
# Cross-backend consistency
# ---------------------------------------------------------------------------


@pytest.mark.integration
class TestDirectionalBandCounts:
    def test_gdf_vs_sql(self, directional_gdf_result, directional_sql_result):
        _compare_band_counts(directional_gdf_result[0], directional_sql_result[0], "GDF", "SQL")

    def test_gdf_vs_postgis(self, directional_gdf_result, directional_postgis_result):
        _compare_band_counts(directional_gdf_result[0], directional_postgis_result[0], "GDF", "PostGIS")

    def test_sql_vs_postgis(self, directional_sql_result, directional_postgis_result):
        _compare_band_counts(directional_sql_result[0], directional_postgis_result[0], "SQL", "PostGIS")


@pytest.mark.integration
class TestDirectionalSummaries:
    def test_summary_keys(self, directional_gdf_result):
        missing = [k for k in SUMMARY_KEYS if k not in directional_gdf_result[1]]
        assert not missing, f"Summary missing keys: {missing}"

    def test_gdf_vs_sql(self, directional_gdf_result, directional_sql_result):
        _compare_summaries(directional_gdf_result[1], directional_sql_result[1], "GDF", "SQL")

    def test_gdf_vs_postgis(self, directional_gdf_result, directional_postgis_result):
        _compare_summaries(directional_gdf_result[1], directional_postgis_result[1], "GDF", "PostGIS")

    def test_sql_vs_postgis(self, directional_sql_result, directional_postgis_result):
        _compare_summaries(directional_sql_result[1], directional_postgis_result[1], "SQL", "PostGIS")

    def test_summary_matches_frame(self, directional_gdf_result):
        df, summary = directional_gdf_result
        assert summary["edges_with_orient"] == int(_has_orient(df).sum())


@pytest.mark.integration
class TestDirectionalValues:
    def test_wt_dir_agrees_gdf_vs_postgis(self, directional_gdf_result, directional_postgis_result):
        """Per-edge wt_dir agrees on the edges both backends weighted (<=2% differ by >2%)."""
        a, b = directional_gdf_result[0], directional_postgis_result[0]
        ids = a.index.intersection(b.index)
        sa = pd.to_numeric(a.loc[ids, "wt_dir"], errors="coerce")
        sb = pd.to_numeric(b.loc[ids, "wt_dir"], errors="coerce")
        both = sa.notna() & sb.notna()
        assert both.any()
        rel = (sa[both] - sb[both]).abs() / sa[both].abs().clip(lower=1e-9)
        assert float((rel > TOLERANCE).mean()) <= TOLERANCE


# ---------------------------------------------------------------------------
# PostGIS reset
# ---------------------------------------------------------------------------


@pytest.mark.integration
class TestDirectionalReset:
    def test_reset_clears_directional_columns_only(
        self, postgis_engine, pg_graph_schema, pg_enriched, postgis_enc_schema
    ):
        """reset_directional_weights_postgis NULLs dir_* / wt_dir and leaves other columns intact."""
        prefix = clone_pg_graph(postgis_engine, pg_graph_schema, pg_enriched, f"dirreset_{int(time.time())}")
        weights_pg = make_pg_weights(postgis_engine, postgis_enc_schema)
        weights_pg.calculate_directional_weights_postgis(graph_name=prefix, schema_name=pg_graph_schema)
        table = f'"{pg_graph_schema}"."{prefix}_edges"'

        before = pd.read_sql(f"SELECT id, weight, ft_orient, wt_dir FROM {table} ORDER BY id", postgis_engine)
        assert before["wt_dir"].notna().any(), "directional weights were not applied before the reset"

        summary = weights_pg.reset_directional_weights_postgis(
            graph_name=prefix, schema_name=pg_graph_schema, reset_adjusted_weight=False,
        )
        assert summary["edges_reset"] == len(before)

        after = pd.read_sql(
            f"SELECT id, weight, ft_orient, wt_dir, dir_edge_fwd, dir_diff FROM {table} ORDER BY id",
            postgis_engine,
        )
        assert after["wt_dir"].isna().all()
        assert after["dir_edge_fwd"].isna().all() and after["dir_diff"].isna().all()
        pd.testing.assert_series_equal(before["weight"], after["weight"])
        pd.testing.assert_series_equal(before["ft_orient"], after["ft_orient"])
