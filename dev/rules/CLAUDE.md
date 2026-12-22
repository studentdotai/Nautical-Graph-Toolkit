# Project Technical Guide (`dev/rules/CLAUDE.md`)

> **Project-local rules take precedence over this file:** `/dev/rules-local/CLAUDE.md`

Comprehensive project-specific technical knowledge for AI coding agents working in **Nautical Graph Toolkit**.

## File Purpose & Navigation

This file provides **project-specific technical knowledge (`WHAT`)** about **Nautical Graph Toolkit**:
- **For behavioral guidelines and operational procedures (`HOW/WHEN`)**: See `/dev/rules/AGENTS.md`
- **For coding conventions and security standards**: See `/dev/rules/CODE_STANDARDS.md`
- **For build, test, and Scrumban task workflows**: See `/dev/rules/WORKFLOW.md`
- **For AST file-by-file symbol skeletons**: See `/.memsearch/memory/REPO_MAP.md`

## Project Identity

- **Product Name**: Nautical Graph Toolkit
- **Version**: 0.1.0
- **Purpose**: A comprehensive maritime analysis toolkit for converting NOAA S-57 Electronic Navigational Charts (ENC) into analysis-ready geospatial formats, generating intelligent maritime routing networks, and performing advanced vessel route optimization. Convert ENC data • Build maritime routing networks • Optimize vessel passages
- **License**: AGPL-3.0
- **Runtime**: Python 3.10+

## Core Architecture (`REPO_MAP.md` Summary)

The repository is organized into the following structural layers (see `/.memsearch/memory/REPO_MAP.md` for complete AST class and function signatures):

- **`scripts/`** (9 mapped file(s)): `compare_graphs.py` (class CheckResult, class GpkgGraphSource, get_columns(), load_all()), `compare_weights.py` (load_config(), parse_args(), class GpkgEdgeSource, get_columns()), `graph_alignment_test.py` (class PipelineSpec, class GenerationResult, class WeightComparisonResult, print_summary()), `import_s57.py` (setup_logging(), validate_environment(), validate_input_paths(), validate_output_paths()), `maritime_graph_geopackage_workflow.py` (class YamlCompat, safe_load(), class WorkflowLogger, get_logger()), `maritime_graph_postgis_workflow.py` (class YamlCompat, safe_load(), class WorkflowLogger, get_logger())
- **`src/nautical_graph_toolkit/`** (17 mapped file(s)): `graph.py` (class GraphConfigManager, get_value(), set_value(), add_to_list()), `pathfinding_lite.py` (class Astar, find_nearest_node(), compute_route(), class AstarImproved), `s57_data.py` (class S57Base, find_s57_files(), convert_by_enc(), class S57AdvancedConfig), `weight_calculator.py` (class WeightCalculator, validate_vessel_params(), validate_env_conditions(), encode_depth_bands()), `weight_optimization.py` (class GraphWeightOptimizer, validate_against_weights(), export_for_pytorch(), encode_vessel_params()), `weights.py` (class BaseWeights, load_config(), calculator(), get_feature_layers_from_classifier())
- **`tests/`** (1 mapped file(s)): `conftest.py` (project_root(), test_data_dir(), test_output_dir())
- **`tests/core/`** (6 mapped file(s)): `test_buffer_zone_classify.py` (land_square(), edges_gdf(), class TestBuildBufferZonesGdf, test_zone_assignment()), `test_convert_to_directed.py` (base_graph(), sample_edges(), class TestConvertToDirectedGdf, test_gdf_doubles_edges()), `test_fillet_smoothing.py` (class DummyManager, save_route(), load_route(), class TestResolveFilletRadius), `test_graph_config_manager.py` (config_path(), config_manager(), test_config_manager_loads_valid_config(), test_config_manager_raises_on_missing_file()), `test_string_pulling.py` (class DummyManager, save_route(), load_route(), class TestBuildObstacleSpace), `test_weights.py` (mock_factory(), weights_instance(), sample_edges_gdf(), class TestBaseWeightsInit)
- **`tests/core__real_data/`** (11 mapped file(s)): `conftest.py` (gpkg_source_path(), gpkg_directed_path(), postgis_db_params(), postgis_schema()), `deep_test_s57_workflow.py` (class TestConfig, class ComparisonResult, class S57DeepTester, run_comprehensive_test()), `real_test_s57_converter.py` (setup(), test_1_initialization_errors(), test_2_file_and_layer_discovery(), test_3_convert_by_enc()), `test_bearing_cross_backend.py` (extract_edge_coordinates(), calculate_bearing_gdf(), calculate_bearing_sql(), calculate_bearing_postgis()), `test_buffer_geometry_utils.py` (postgis_engine(), table_accumulator(), fmt(), compare_graph_to_geometry()), `test_buffer_land_geometry_utils.py` (compare_land_to_graph(), assert_backends_agree(), postgis_engine(), table_accumulator())
- **`tests/utils/`** (4 mapped file(s)): `test_bearing.py` (class TestBearingScalar, test_due_north(), test_due_east(), test_due_south()), `test_buffer_zones.py` (class TestBuildRingZones, land_square(), test_default_distances_returns_three_rings(), test_rings_are_non_empty()), `test_s57_classifier.py` (classifier(), class TestNavClassEnum, test_navclass_enum_values(), test_navclass_enum_names()), `test_s57_utils.py` (s57_utils(), test_get_attributes_df(), test_get_objects_df(), test_get_properties_df())

## Key Dependencies & Versions

### Critical Pinned Constraints

- `annotated-types==0.7.0` (pinned constraint)
- `anyio==4.12.0` (pinned constraint)
- `argon2-cffi==25.1.0` (pinned constraint)
- `argon2-cffi-bindings==25.1.0` (pinned constraint)
- `arrow==1.4.0` (pinned constraint)
- `asttokens==3.0.0` (pinned constraint)
- `async-lru==2.0.5` (pinned constraint)
- `attrs==25.4.0` (pinned constraint)
- `babel==2.17.0` (pinned constraint)
- `backrefs==6.1` (pinned constraint)

### Core Stack Dependencies

- `gdal>=3.10,<3.11`
- `libgdal>=3.10,<3.11`
- `geopandas>=1.1`
- `pandas>=2.3`
- `fiona>=1.10`
- `shapely>=2.0`
- `pyproj>=3.0`
- `numpy>=2.0`
- `beautifulsoup4>=4.13.4`
- `geoalchemy2>=0.18.0`
- `h3>=4.3.1`
- `jupyter>=1.1.1`

## Data Locations & Repository Layout

- **Source Directories**: `src/`
- **Living Specifications & Active Story Sandboxes**: `scrumban-docs/specs/capabilities/`, `scrumban-docs/specs/changes/`, `scrumban-docs/specs/archive/`
- **PRDs, Story Maps & Backlogs, Sprint Records**: `scrumban-docs/prd/`, `scrumban-docs/backlog/`, `scrumban-docs/sprints/<sprint-id>/`
- **AST Structural Map**: `.memsearch/memory/REPO_MAP.md`
- **Canonical Memory & Project State**: `MEMORY.md`, `.memsearch/PROJECT.md`, `.memsearch/USER.md`
- **Test Directories**: `tests/`, `tests/core/`, `tests/core__real_data/`, `tests/utils/`

## Testing Structure

- **Fast Unit Tests**: `pytest` (fast execution, isolated unit verification)
- **Integration / Full Verification Suite**: `pytest -v` (end-to-end validation)

## Cross-References

- **Agent Operational Rules**: `/dev/rules/AGENTS.md`
- **Code Standards**: `/dev/rules/CODE_STANDARDS.md`
- **Development Workflow**: `/dev/rules/WORKFLOW.md`
- **Spec-Driven Scrumban Context**: `/scrumban-docs/specs/project-context.md`
- **Durable Memory**: `/MEMORY.md` and `/.memsearch/PROJECT.md`
