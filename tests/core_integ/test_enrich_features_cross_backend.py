"""
test_enrich_features_cross_backend.py

Integration test that validates all three enrichment backends (GDF, SQL, PostGIS)
produce consistent edge enrichment output for the same graph + ENC data.

Run:
    # Tier 1: GDF vs SQL only
    ENC_GPKG_PATH=/path/to/enc.gpkg \\
    ENC_NAMES="US5CA13M,US5CA14M" \\
    GPKG_SOURCE_PATH=/path/to/undirected.gpkg \\
    pytest -m integration -p no:randomly tests/core_integ/test_enrich_features_cross_backend.py -v -s

    # Include PostGIS tier
    DB_NAME=maritime DB_USER=postgres ... \\
    POSTGIS_UNDIRECTED_GRAPH_NAME=fine_graph_01 \\
    POSTGIS_ENC_SCHEMA=public \\
    pytest -m integration -p no:randomly tests/core_integ/test_enrich_features_cross_backend.py -v -s

    # Keep output files / test schemas for inspection
    KEEP_TEST_OUTPUT=1 pytest ...

    # Run only column existence and count checks
    pytest ... -k "TestColumnExistence or TestFeatureCounts"

Environment Variables:
    GPKG_SOURCE_PATH              Undirected graph GeoPackage (required)
    ENC_GPKG_PATH                 ENC data GeoPackage (required)
    ENC_NAMES                     Comma-separated chart names (optional; auto-discovered if not set)
    DB_NAME etc.                  PostGIS connection params (optional)
    POSTGIS_GRAPH_SCHEMA          PostGIS graph schema (default: graph)
    POSTGIS_UNDIRECTED_GRAPH_NAME Pre-loaded graph name in PostGIS (optional)
    POSTGIS_ENC_SCHEMA            PostGIS ENC schema (default: public)
    KEEP_TEST_OUTPUT              Set to 1/true to preserve output files
"""

from __future__ import annotations


import geopandas as gpd
import pandas as pd
import pytest

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

WEIGHT_COLUMNS = [
    "base_weight",
    "adjusted_weight",
    "blocking_factor",
    "penalty_factor",
    "bonus_factor",
    "ukc_meters",
]
FEATURE_COLUMNS = [
    "ft_orient",
    "ft_trafic",
    "ft_ver_clearance",
    "ft_hor_clearance",
    "ft_depth",
    "ft_sounding_point",
    "ft_sounding",
]
SOURCE_COLUMNS = [col + "_sources" for col in FEATURE_COLUMNS]
# Only weight + feature columns are guaranteed to exist; _sources columns are
# conditionally created (only for layers that support source tracking).
ALL_EXPECTED_COLUMNS = WEIGHT_COLUMNS + FEATURE_COLUMNS

TOLERANCE = 0.02  # 2%


# ---------------------------------------------------------------------------
# Helper functions
# ---------------------------------------------------------------------------


def _count_non_null(df: pd.DataFrame, col: str) -> int:
    """Count non-null values for a column (handles missing columns gracefully)."""
    if col not in df.columns:
        return 0
    return int(df[col].notna().sum())


def _within_tolerance(a: int, b: int, pct: float = TOLERANCE) -> bool:
    """True if a and b are within pct of each other."""
    if a == 0 and b == 0:
        return True
    return abs(a - b) / max(a, b) <= pct


def _compare_counts(df_a: pd.DataFrame, df_b: pd.DataFrame, label_a: str, label_b: str) -> None:
    """Compare non-null counts for all FEATURE_COLUMNS; assert within TOLERANCE."""
    mismatches = []
    for col in FEATURE_COLUMNS:
        count_a = _count_non_null(df_a, col)
        count_b = _count_non_null(df_b, col)
        if not _within_tolerance(count_a, count_b):
            mismatches.append(f"{col}: {label_a}={count_a:,} vs {label_b}={count_b:,}")
    assert not mismatches, "Feature count mismatches beyond 2%:\n" + "\n".join(mismatches)


def _compare_nullability(df_a: pd.DataFrame, df_b: pd.DataFrame, label_a: str, label_b: str) -> None:
    """Compare _sources columns: both NULL or both not-NULL for each edge id."""
    common_ids = df_a.index.intersection(df_b.index)
    mismatches = []
    for col in SOURCE_COLUMNS:
        if col not in df_a.columns or col not in df_b.columns:
            continue
        mask_a = df_a.loc[common_ids, col].notna()
        mask_b = df_b.loc[common_ids, col].notna()
        n_mismatch = int((mask_a != mask_b).sum())
        pct = n_mismatch / len(common_ids) if common_ids.size > 0 else 0.0
        if pct > TOLERANCE:
            mismatches.append(f"{col}: {n_mismatch:,} nullability mismatches ({pct:.1%})")
    assert not mismatches, "Sources nullability mismatches:\n" + "\n".join(mismatches)


def _compare_values(df_a: pd.DataFrame, df_b: pd.DataFrame, label_a: str, label_b: str) -> None:
    """Per-edge value comparison for FEATURE_COLUMNS; assert within TOLERANCE."""
    common_ids = df_a.index.intersection(df_b.index)
    mismatches = []
    for col in FEATURE_COLUMNS:
        if col not in df_a.columns or col not in df_b.columns:
            continue
        # Coerce to numeric — some backends store feature values as object/str dtype
        s_a = pd.to_numeric(df_a.loc[common_ids, col], errors="coerce")
        s_b = pd.to_numeric(df_b.loc[common_ids, col], errors="coerce")
        both_valid = s_a.notna() & s_b.notna()
        if both_valid.any():
            denom = s_a[both_valid].abs().clip(lower=1e-9)
            rel_diff = (s_a[both_valid] - s_b[both_valid]).abs() / denom
            exceed = int((rel_diff > TOLERANCE).sum())
            pct_exceed = exceed / int(both_valid.sum())
            if pct_exceed > TOLERANCE:
                mismatches.append(
                    f"{col}: {exceed:,}/{int(both_valid.sum()):,} edges differ > 2% "
                    f"({label_a} vs {label_b})"
                )
    assert not mismatches, "Value mismatches:\n" + "\n".join(mismatches)


# ---------------------------------------------------------------------------
# Module-scoped fixtures
#
# The enriched products (enriched_gdf_gpkg / enriched_sql_gpkg / pg_enriched) are built once
# per session in tests/core_integ/conftest.py and are read-only here. PostGIS output lives
# in the tagged graph_<worker>_test schema; production schemas are never written.
# ---------------------------------------------------------------------------


@pytest.fixture(scope="module")
def enriched_gdf_df(enriched_gdf_gpkg):
    """Edges enriched via GDF (mem) backend. Index = 'id'."""
    return gpd.read_file(str(enriched_gdf_gpkg), layer="edges", engine="fiona").set_index("id")


@pytest.fixture(scope="module")
def enriched_sql_df(enriched_sql_gpkg):
    """Edges enriched via SQL (SpatiaLite) backend. Index = 'id'."""
    return gpd.read_file(str(enriched_sql_gpkg), layer="edges", engine="fiona").set_index("id")


@pytest.fixture(scope="module")
def enriched_postgis_df(postgis_engine, pg_graph_schema, pg_enriched):
    """Edges enriched via PostGIS backend (graph test schema). Skips if PostGIS not configured."""
    df = pd.read_sql(f'SELECT * FROM "{pg_graph_schema}"."{pg_enriched}_edges"', postgis_engine)
    return df.set_index("id")


# ---------------------------------------------------------------------------
# TestColumnExistence
# ---------------------------------------------------------------------------


@pytest.mark.integration
class TestColumnExistence:
    """Verify all expected columns are created by each backend."""

    def test_columns_gdf(self, enriched_gdf_df):
        missing = [c for c in ALL_EXPECTED_COLUMNS if c not in enriched_gdf_df.columns]
        assert not missing, f"GDF backend missing columns: {missing}"

    def test_columns_sql(self, enriched_sql_df):
        missing = [c for c in ALL_EXPECTED_COLUMNS if c not in enriched_sql_df.columns]
        assert not missing, f"SQL backend missing columns: {missing}"

    def test_columns_postgis(self, enriched_postgis_df):
        missing = [c for c in ALL_EXPECTED_COLUMNS if c not in enriched_postgis_df.columns]
        assert not missing, f"PostGIS backend missing columns: {missing}"


# ---------------------------------------------------------------------------
# TestFeatureCounts
# ---------------------------------------------------------------------------


@pytest.mark.integration
class TestFeatureCounts:
    """Verify feature coverage counts across backends are within 2% tolerance."""

    def test_gdf_vs_sql(self, enriched_gdf_df, enriched_sql_df):
        _compare_counts(enriched_gdf_df, enriched_sql_df, "GDF", "SQL")

    def test_gdf_vs_postgis(self, enriched_gdf_df, enriched_postgis_df):
        _compare_counts(enriched_gdf_df, enriched_postgis_df, "GDF", "PostGIS")

    def test_sql_vs_postgis(self, enriched_sql_df, enriched_postgis_df):
        _compare_counts(enriched_sql_df, enriched_postgis_df, "SQL", "PostGIS")


# ---------------------------------------------------------------------------
# TestSourcesNullability
# ---------------------------------------------------------------------------


@pytest.mark.integration
class TestSourcesNullability:
    """Verify _sources columns have consistent nullability across backends."""

    def test_gdf_vs_sql(self, enriched_gdf_df, enriched_sql_df):
        _compare_nullability(enriched_gdf_df, enriched_sql_df, "GDF", "SQL")

    def test_gdf_vs_postgis(self, enriched_gdf_df, enriched_postgis_df):
        _compare_nullability(enriched_gdf_df, enriched_postgis_df, "GDF", "PostGIS")

    def test_sql_vs_postgis(self, enriched_sql_df, enriched_postgis_df):
        _compare_nullability(enriched_sql_df, enriched_postgis_df, "SQL", "PostGIS")


# ---------------------------------------------------------------------------
# TestValueAlignment
# ---------------------------------------------------------------------------


@pytest.mark.integration
class TestValueAlignment:
    """Verify per-edge feature values agree across backends within 2% tolerance."""

    def test_gdf_vs_sql(self, enriched_gdf_df, enriched_sql_df):
        _compare_values(enriched_gdf_df, enriched_sql_df, "GDF", "SQL")

    def test_gdf_vs_postgis(self, enriched_gdf_df, enriched_postgis_df):
        _compare_values(enriched_gdf_df, enriched_postgis_df, "GDF", "PostGIS")

    def test_sql_vs_postgis(self, enriched_sql_df, enriched_postgis_df):
        _compare_values(enriched_sql_df, enriched_postgis_df, "SQL", "PostGIS")


# ---------------------------------------------------------------------------
# TestSummaryReport
# ---------------------------------------------------------------------------


@pytest.mark.integration
class TestSummaryReport:
    """Print a comparison table of feature counts per backend."""

    def test_print_comparison_table(self, enriched_gdf_df, enriched_sql_df, request):
        """Print enrichment summary for GDF, SQL, and (optionally) PostGIS backends."""
        backends: dict[str, pd.DataFrame | None] = {
            "GDF": enriched_gdf_df,
            "SQL": enriched_sql_df,
        }
        # Include PostGIS if available
        try:
            backends["PostGIS"] = request.getfixturevalue("enriched_postgis_df")
        except pytest.FixtureLookupError:
            pass

        col_w = 18
        hdr_w = 14
        pct_w = 10
        total_w = col_w + hdr_w * (len(backends) + 1) + pct_w  # +1 for Delta column

        header = (
            f"{'Column':<{col_w}}"
            + "".join(f"{name:>{hdr_w}}" for name in backends)
            + f"{'Delta':>{hdr_w}}"
            + f"{'%Delta':>{pct_w}}"
        )
        print(f"\n{'=' * total_w}")
        print("Enrichment feature counts per backend")
        print("=" * total_w)
        print(header)
        print("-" * total_w)

        total_edges = next((len(df) for df in backends.values() if df is not None), 0)

        for col in FEATURE_COLUMNS:
            row = f"{col:<{col_w}}"
            counts = []
            for df in backends.values():
                cnt = _count_non_null(df, col) if df is not None else None
                counts.append(cnt)
                row += f"{cnt if cnt is not None else 'N/A':>{hdr_w}}"
            # Delta column
            valid = [c for c in counts if c is not None]
            delta = max(valid) - min(valid) if len(valid) >= 2 else 0
            pct = (delta / total_edges * 100) if total_edges > 0 else 0.0
            marker = " !!!" if pct >= 2.0 else ""
            pct_str = f"{pct:.2f}%"
            row += f"{delta:>{hdr_w}}{marker}"
            row += f"{pct_str:>{pct_w}}"
            print(row)

        print("-" * total_w)
        print(f"{'Total edges':<{col_w}}" + "".join(
            f"{len(df) if df is not None else 'N/A':>{hdr_w}}" for df in backends.values()
        ) + f"{'':>{hdr_w}}" + f"{'':>{pct_w}}")
        print("=" * total_w)
