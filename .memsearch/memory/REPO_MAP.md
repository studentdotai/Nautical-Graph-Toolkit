# Repository AST Structural Map

## `scripts/compare_graphs.py`
```python
def _get_comparable_columns(
def _classify_dtype(dtype) -> str:
@dataclass
class CheckResult:
class GpkgGraphSource:
    def __init__(self, path: str, label: str):
    def get_columns(self) -> list[str]:
    def load_all(self) -> pd.DataFrame:
class PostgisGraphSource:
    def __init__(self, engine, schema: str, table: str, label: str):
    def get_columns(self) -> list[str]:
    def load_all(self) -> pd.DataFrame:
def _header(title: str) -> str:
def _separator() -> str:
def _result_line(passed: bool, detail: str) -> str:
def check_schema(sources: dict[str, object]) -> CheckResult:
def check_dtypes(
def check_structure(
def _compute_near_boundary_edges(
def _compare_pair(
def check_cross_backend(
def export_per_feature_csv(
def check_symmetry(
def check_weight_formula(
def print_summary(all_results: list[CheckResult]) -> bool:
def _build_postgis_engine():
def main():
```

## `scripts/compare_weights.py`
```python
def load_config() -> dict:
def parse_args(config_defaults: dict) -> argparse.Namespace:
class GpkgEdgeSource:
    def __init__(self, path: str, label: str):
    def get_columns(self) -> list:
    def get_wt_layer_columns(self) -> list:
    def load_pass1(self) -> pd.DataFrame:
    def load_pass2(self, ids: list[int], columns: list[str]) -> pd.DataFrame:
class PostgisEdgeSource:
    def __init__(self, engine, schema: str, table: str, label: str):
    def get_columns(self) -> list:
    def get_wt_layer_columns(self) -> list:
    def load_pass1(self) -> pd.DataFrame:
    def load_pass2(self, ids: list[int], columns: list[str]) -> pd.DataFrame:
@dataclass
class ComparisonResult:
    def print_summary(self):
def _find_diverging_ids(left_p1: pd.DataFrame, right_p1: pd.DataFrame,
def _build_diff_df(left_df: pd.DataFrame, right_df: pd.DataFrame,
def run_comparison(
def main():
```

## `scripts/graph_alignment_test.py`
```python
@dataclass
class PipelineSpec:
@dataclass
class GenerationResult:
@dataclass
class WeightComparisonResult:
    def print_summary(self):
def _gpkg_get_columns(path: str) -> list:
def _gpkg_get_wt_layer_columns(path: str) -> list:
def _gpkg_load_pass1(path: str) -> pd.DataFrame:
def _gpkg_load_pass2(path: str, ids: list, columns: list) -> pd.DataFrame:
def _find_weight_diverging_ids(left_p1: pd.DataFrame, right_p1: pd.DataFrame,
def _build_weight_diff_df(
def compare_weights_gpkg(
class AlignmentTestRunner:
    def __init__(self, args: argparse.Namespace):
    def _parse_selection(self, arg_value: str, both_values: list) -> list:
    def _build_pipeline_specs(self) -> list[PipelineSpec]:
    def _run_single_pipeline(self, spec: PipelineSpec) -> GenerationResult:
    def phase1_generate(self):
    def phase2_graph_alignment(self):
    def _build_weight_comparison_pairs(
    def phase3_weight_alignment(self):
    def phase4_summary(self):
    def _collect_phase2_failing_ids(
    def _export_failure_subsets(self) -> None:
    def _discover_existing_outputs(self):
    def run(self):
def parse_args() -> argparse.Namespace:
def _validate_gpkg_arg(args: argparse.Namespace) -> None:
def _validate_pg_table_arg(args: argparse.Namespace) -> None:
def main():
```

## `scripts/import_s57.py`
```python
def setup_logging(verbose: bool = False, quiet: bool = False, log_file: Optional[str] = None) -> logging.Logger:
def validate_environment(logger: logging.Logger) -> bool:
def validate_input_paths(args: argparse.Namespace, logger: logging.Logger) -> bool:
def validate_output_paths(args: argparse.Namespace, logger: logging.Logger) -> bool:
def validate_postgis_connection(db_params: Dict[str, Any], logger: logging.Logger) -> bool:
def validate_update_source(args: argparse.Namespace, logger: logging.Logger) -> bool:
def run_preflight_validation(args: argparse.Namespace, db_params: Dict[str, Any], logger: logging.Logger) -> bool:
def convert_base(args: argparse.Namespace, db_params: Dict[str, Any], logger: logging.Logger) -> bool:
def convert_advanced(args: argparse.Namespace, db_params: Dict[str, Any], logger: logging.Logger) -> bool:
def update_database(args: argparse.Namespace, db_params: Dict[str, Any], logger: logging.Logger) -> bool:
def verify_output(args: argparse.Namespace, db_params: Dict[str, Any], logger: logging.Logger) -> bool:
def export_benchmark(args: argparse.Namespace, duration: float, logger: logging.Logger) -> bool:
def create_parser() -> argparse.ArgumentParser:
def main():
```

## `scripts/maritime_graph_geopackage_workflow.py`
```python
    class YamlCompat:
        @staticmethod
        def safe_load(f):
class WorkflowLogger:
    def __init__(self, log_dir: Path, console_level: str = "INFO", file_level: str = "INFO"):
    def get_logger(self, name: str) -> logging.Logger:
    def info(self, msg: str):
    def debug(self, msg: str, exc_info: bool = False):
    def warning(self, msg: str):
    def error(self, msg: str, exc_info: bool = False):
class WorkflowConfig:
    def __init__(self, config_path: Path):
    def _construct_graph_names(self):
    def get(self, key: str, default: Any = None) -> Any:
    def override(self, key: str, value: Any):
class PerformanceTracker:
    def __init__(self):
    def start_step(self, step_name: str):
    def end_step(self):
    def get_summary(self) -> Dict[str, Any]:
class MaritimeWorkflow:
    def __init__(
    def _initialize_database(self):
    def _get_weighting_mode(self, step_name: str) -> str:
    def _validate_configuration(self) -> bool:
    def run(self) -> bool:
    def run_base_graph(self) -> bool:
    def _resolve_custom_ports(self, cfg: dict):
    def run_fine_graph(self) -> bool:
    def run_weighting(self) -> bool:
    def run_pathfinding(self) -> bool:
    def _print_summary(self):
def main():
```

## `scripts/maritime_graph_postgis_workflow.py`
```python
    class YamlCompat:
        @staticmethod
        def safe_load(f):
class WorkflowLogger:
    def __init__(self, log_dir: Path, console_level: str = "INFO", file_level: str = "INFO"):
    def get_logger(self, name: str) -> logging.Logger:
    def info(self, msg: str):
    def debug(self, msg: str, exc_info: bool = False):
    def warning(self, msg: str):
    def error(self, msg: str, exc_info: bool = False):
class WorkflowConfig:
    def __init__(self, config_path: Path):
    def _construct_graph_names(self):
    def get(self, key: str, default: Any = None) -> Any:
    def override(self, key: str, value: Any):
class PerformanceTracker:
    def __init__(self):
    def start_step(self, step_name: str):
    def end_step(self):
    def get_summary(self) -> Dict[str, Any]:
class MaritimeWorkflow:
    def __init__(
    def _initialize_database(self):
    def _validate_configuration(self) -> bool:
    def run(self) -> bool:
    def run_base_graph(self) -> bool:
    def _resolve_custom_ports(self, cfg: dict):
    def run_fine_graph(self) -> bool:
    def run_weighting(self) -> bool:
    def run_pathfinding(self) -> bool:
    def _print_summary(self):
def main():
```

## `scripts/maritime_weights_workflow.py`
```python
    class YamlCompat:
        @staticmethod
        def safe_load(f):
class WorkflowLogger:
    def __init__(self, log_dir: Path, console_level: str = "INFO", file_level: str = "INFO"):
    def get_logger(self, name: str) -> logging.Logger:
    def info(self, msg: str):
    def debug(self, msg: str, exc_info: bool = False):
    def warning(self, msg: str):
    def error(self, msg: str, exc_info: bool = False):
class WorkflowConfig:
    def __init__(self, config_path: Path):
    def _construct_graph_names(self):
    def get(self, key: str, default: Any = None) -> Any:
    def override(self, key: str, value: Any):
class PerformanceTracker:
    def __init__(self):
    def start_step(self, step_name: str):
    def end_step(self):
    def get_summary(self) -> Dict[str, Any]:
class MaritimeWeightsWorkflow:
    def __init__(
    def _initialize_postgis(self, output_dir: Optional[Path] = None):
    def _initialize_geopackage(self, data_dir: Optional[Path], output_dir: Optional[Path]):
    def _resolve_geopackage_file(self, graph_name: str) -> Path:
    def _validate_configuration(self) -> bool:
    def _discover_encs(self) -> bool:
    def step_convert_to_directed(self) -> bool:
    def step_enrich_features(self) -> bool:
    def step_apply_static_weights(self) -> bool:
    def step_apply_directional_weights(self) -> bool:
    def step_apply_dynamic_weights(self) -> bool:
    def step_pathfinding(self) -> bool:
    def step_export(self) -> bool:
    def run(self) -> bool:
    def _print_summary(self):
def main():
```

## `scripts/ngt.py`
```python
def _cleanup_tmp_files():
def load_config() -> dict:
def load_config_from(path: str) -> dict:
def discover_configs() -> list[str]:
def discover_graph_files() -> list[str]:
def _compute_graph_names(cfg: dict) -> tuple[str, str]:
def prompt_graph_name(label: str, default: str, graph_files: list[str] | None = None) -> str | None:
def prompt_config() -> str | None:
def show_title():
def _fmt_slice_str(fine_cfg: dict) -> str:
def show_config_table(cfg: dict):
def prompt_dry_run() -> bool:
def confirm_and_run(cmd: list[str]):
def load_port_names() -> list[str] | None:
def _find_port(port_names: list[str], query: str) -> str | None:
def prompt_port(port_names: list[str], label: str, default: str = "") -> str | None:
def patch_config_with_ports(
def show_h3_layers_table():
def prompt_graph_mode(cfg: dict) -> str | None:
def prompt_fine_spacing(cfg: dict) -> float | None:
def prompt_name_suffix(cfg: dict) -> str | None:
def prompt_vessel_params(cfg: dict) -> dict | None:
def discover_enc_dirs() -> list[str]:
def prompt_input_path() -> str | None:
def get_overrides_import(mode: str) -> list[str]:
def flow_import(cfg: dict):
def _resolve_reference_bbox(cfg: dict) -> dict[str, float] | None:
    def _coords_from_config(section: dict) -> tuple[tuple[float, float], tuple[float, float]] | None:
def _outward_round(value: float, decimals: int, side: str) -> float:
def prompt_slice_boundaries(current_bbox: dict, ref_bbox: dict | None = None) -> dict:
def prompt_skip_steps() -> dict:
def prompt_manual_graph(label: str, backend: str) -> str | None:
def prompt_step_edits(step_name: str, defaults_summary: str) -> bool:
def prompt_base_graph_params(cfg: dict) -> dict:
def prompt_fine_graph_params(cfg: dict) -> dict:
def prompt_weighting_params(cfg: dict) -> dict:
def prompt_pathfinding_params(cfg: dict) -> dict:
def _write_temp_config(cfg: dict) -> str:
def flow_graph(cfg: dict):
def prompt_skip_weights() -> dict:
def get_extra_weights_flags() -> list[str]:
def prompt_workflow_overrides(backend: str) -> list[str]:
def flow_weights(cfg: dict):
def main():
```

## `scripts/weight_benchmark.py`
```python
class BenchmarkConfig:
    def __init__(self, config_path: Path):
    def get(self, key: str, default=None):
class WorkflowLogger:
    def __init__(self, log_dir: Path, console_level: str = "INFO", file_level: str = "INFO"):
    def get_logger(self, name: str) -> logging.Logger:
    def info(self, msg: str):
    def debug(self, msg: str, exc_info: bool = False):
    def warning(self, msg: str):
    def error(self, msg: str, exc_info: bool = False):
class StageTimer:
    def __init__(self):
    def __enter__(self) -> 'StageTimer':
    def __exit__(self, *_):
class BenchmarkResults:
    def __init__(self):
    def add(self, system: str, stage: str, elapsed: float):
    def print_table(self):
    def save_json(self, path: Path):
    def save_csv(self, path: Path):
class ColumnComparison:
    def __init__(self, cols: List[str], tol: float = AGREE_TOL):
    def add(self, system: str, df: Any):
    def _pairs(self, systems: List[str]):
    def compute(self, systems: List[str]) -> Dict:
    def print_table(self, systems: List[str]):
    def save_csv(self, path: "Path"):
def _pick_winner(available: Dict[str, float]) -> str:
class WeightBenchmark:
    def __init__(
    def run(self) -> BenchmarkResults:
    def _resolve_enc_list(self) -> List[str]:
    def _run_system(self, system_name: str):
    def _collect_columns_gpkg(self, system_name: str, gpkg_path: str):
    def _collect_columns_inmemory(self, system_name: str, graph):
    def _collect_columns_postgis(self, system_name: str, table_prefix: str, schema: str):
    def _run_system_gpkg(self, system_name: str, w):
    def _run_system_inmemory(self, system_name: str, w):
    def _reset_db_state_postgis(self, system_name: str):
    def _run_system_postgis(self, system_name: str, w):
    def _save_route_geojson(self, system_name: str, route_detail: dict, timestamp: str):
    def _save_routes_combined(self, timestamp: str):
    def _cleanup_tmp(self):
def build_parser() -> argparse.ArgumentParser:
def main():
```

## `src/nautical_graph_toolkit/core/graph.py`
```python
class GraphConfigManager:
    def __init__(self, config_path: Union[str, Path]) -> None:
    def get_value(self, key_path: str) -> Any:
    def set_value(self, key_path: str, new_value: Any) -> None:
    def add_to_list(self, key_path: str, item_to_add: Dict[str, Any]) -> None:
    def save(self, output_path: Optional[Union[str, Path]] = None) -> None:
class GraphUtils:
    @classmethod
    def _get_table(cls, conn, schema: str, table_name: str) -> Table:
    @staticmethod
    def haversine(lon1: float, lat1: float, lon2: float, lat2: float) -> float:
    @staticmethod
    def miles_to_decimal(nautical_miles: float) -> float:
    @staticmethod
    def _tuple_str(node) -> str:
    @staticmethod
    def to_geojson_feature(geom):
    @staticmethod
    def node_id_map(nodes_source) -> Dict[int, Tuple[float, float]]:
        def _parse(node_str):
    @staticmethod
    def connect_nodes(data_manager, source_id: int, target_id: int, custom_weight: Optional[float] = None,
    @classmethod
    def _validate_nodes_exist(cls, conn, schema: str, nodes_table: str, source_id: int, target_id: int) -> Dict:
    @classmethod
    def _edge_exists(cls, conn, schema: str, edges_table: str, source_id: int, target_id: int) -> bool:
    @classmethod
    def _get_node_details(cls, conn, schema: str, nodes_table: str, source_id: int, target_id: int) -> Dict:
    @staticmethod
    def _calculate_edge_weight(conn, db_type: str, source_geom: str, target_geom: str) -> float:
    @classmethod
    def _create_edge_record(cls, conn, schema: str, db_type: str, edges_table: str,
class PerformanceMetrics:
    def __init__(self) -> None:
    def start_timer(self, operation: str) -> None:
    def end_timer(self, operation: str) -> float:
    def record_metric(self, key: str, value: Any) -> None:
    def get_summary(self) -> Dict[str, Any]:
    def log_summary(self, operation_name: str = "Graph Operation") -> None:
class BaseGraph:
    def __init__(self, data_factory: ENCDataFactory, graph_schema_name: str = 'public') -> None:
    @staticmethod
    def _validate_identifier(identifier: str, identifier_type: str = "identifier") -> str:
    def _build_qualified_name(self, schema: str = None, table: str = None) -> str:
    def create_base_grid(self, port_boundary: Polygon, departure_port: Point, arrival_port: Point,
    def create_base_graph(self, grid_data: Union[str, Dict[str, Any]], spacing_nm: float = 0.1, keep_largest_component: bool = False, max_points: int = 1000000, max_edge_factor: float = 3, bridge_components: bool = False, max_subdivision_factor: int = 4, table_prefix: str = None, grid_schema: str = "grid") -> nx.Graph:
    def _bridge_disconnected_components(self, graph: nx.Graph, spacing_deg: float, max_edge_factor: float, subdivision_factor: int = 1) -> nx.Graph:
    def create_grid_subgraph(self, polygon: Union[Polygon, MultiPolygon], spacing: float, max_edge_factor: float = 2.0, max_points: int = 1000000, max_subdivision_factor: int = 4, table_prefix: str = None, grid_schema: str = "grid") -> nx.Graph:
    def _create_grid_subgraph_database_side(self, polygon: Union[Polygon, MultiPolygon], spacing: float, max_edge_factor: float = 2.0, max_points: int = 1000000, max_subdivision_factor: int = 4, table_prefix: str = None, grid_schema: str = "grid") -> nx.Graph:
    def _create_grid_subgraph_memory_based(self, polygon: Union[Polygon, MultiPolygon], spacing: float, max_edge_factor: float = 2.0) -> nx.Graph:
    def save_graph_to_gpkg(self, graph: nx.Graph, output_path: str):
    def save_grid_to_gpkg(self, geometry: BaseGeometry, layer_name: str, output_path: str):
    def export_postgis_to_gpkg(self, graph_name: str, output_path: str,
    @staticmethod
    def _parse_numpy_tuple(tuple_str: str) -> tuple:
    def load_graph_from_gpkg(self, gpkg_path: str, directed: bool = True) -> nx.Graph:
    def convert_to_directed_gpkg(
    def convert_to_directed_sql(self, source_path: str, target_path: str) -> Dict[str, int]:
    def convert_to_directed_gdf(
    def _convert_gpkg_to_directed_mem(
    def save_graph_to_postgis(self, graph: nx.Graph, table_prefix: str = "graph",
    def load_graph_from_postgis(self, table_prefix: str = "graph", directed: bool = True) -> nx.Graph:
    def save_graph_to_postgis_optimized(self, graph: nx.Graph, table_prefix: str = "graph",
        @contextmanager
        def get_raw_connection():
        def _process_in_chunks(data, size):
        def _bulk_copy_nodes(node_chunk, raw_conn):
        def _bulk_copy_edges(edge_chunk, raw_conn):
    def convert_to_directed_postgis(self, source_table_prefix: str = "graph_base",
    def convert_to_directed_nx(self, table_prefix: str = "graph_base") -> nx.DiGraph:
    def create_simple_grid(self, route_buffer: Polygon, enc_names: List[str], grid_layers: List[Dict], subtract_layers: List[Dict]) -> str:
        def get_geoms_for_layers(layer_configs: List[Dict]) -> List[BaseGeometry]:
class FineGraph(BaseGraph):
    def __init__(self, data_factory: ENCDataFactory, route_schema_name: str, graph_schema_name: str = 'public'):
    def create_fine_grid(self, route_buffer: Polygon, enc_names: List[str],
    def filter_layer_by_buffer(self, layer_name: str, enc_names: List[str], route_buffer: Polygon) -> (gpd.GeoDataFrame, str):
        def decimal_default(obj):
class H3Graph(BaseGraph):
    def __init__(self, data_factory: ENCDataFactory, route_schema_name: str = None, graph_schema_name: str = 'public'):
    def create_h3_graph(self, route_buffer: Polygon, enc_names: List[str],
        def get_center(cell):
        def add_edge(cell_a, cell_b):
    def _enhance_bridge_connectivity(self, G, all_hexagons, res_to_cells, cell_to_res,
class EdgeCleaner:
    def __init__(self, data_factory: ENCDataFactory):
    def create_land_mask_from_fine_grid(self, route_buffer: Polygon, enc_names: List[str],
    def _create_fallback_land_mask(self, route_buffer: Polygon, enc_names: List[str]) -> Polygon:
    def analyze_land_crossing_edges(self, graph: nx.Graph, route_buffer: Polygon,
    def apply_land_crossing_penalties(self, graph: nx.Graph, analysis_results: Dict) -> int:
    def clean_graph_edges(self, graph: nx.Graph, route_buffer: Polygon,
def main_config_example() -> None:
def main_graph_creation() -> None:
def main() -> None:
```

## `src/nautical_graph_toolkit/core/pathfinding_lite.py`
```python
def _build_edge_tree(graph: nx.Graph) -> Tuple[list, list, Any]:
class Astar:
    def __init__(self, graph: nx.Graph, min_cost_factor: float = 1.0):
    def _heuristic(self, node1: Tuple[float, float], node2: Tuple[float, float]) -> float:
    def find_nearest_node(self, point: Point) -> Optional[Tuple[float, float]]:
    def _get_edge_tree(self):
    def compute_route(self, start_point: Point, end_point: Point,
class AstarImproved(Astar):
    def __init__(self, graph: nx.Graph, min_cost_factor: float = 1.0):
    def _pilot_quantity(self, start_node: Tuple[float, float], target_node: Tuple[float, float],
    def _improved_heuristic(self, current_node: Tuple[float, float], target_node: Tuple[float, float],
    def compute_route_improved(self, start_point: Point, end_point: Point,
class AstarMaritime(AstarImproved):
    def __init__(
    @staticmethod
    def _buffer_degrees_at_lat(nm: float, center_lat: float) -> float:
    def _build_corridor_polygon(self, path: List[Tuple[float, float]]) -> Any:
    def _build_rx_graph(self, *, refresh: bool = True) -> Tuple[Any, Dict[Tuple[float, float], int]]:
    def _pass1_astar_rx(
    def _get_tss_nodes_in_bbox(
    def _extract_subgraph(
    def get_maritime_metrics(self) -> Optional[dict]:
    def compute_route_maritime(
class AstarMaritimeSmooth(AstarMaritime):
    def __init__(
    def _build_obstacle_space(
    def _load_mask_geometries(self) -> None:
    def _load_land_grid(self) -> Optional[Any]:
    def _build_navigability_mask(self, buf_poly: Any) -> Any:
    @staticmethod
    def _line_intersects_obstacles(p1: tuple, p2: tuple, obstacle_tree: Optional[Any]) -> bool:
    def _string_pull(
    def _aggregate_shortcut_metadata(
    def get_shortcut_metadata(self) -> Optional[List[dict]]:
    def compute_route_maritime_smooth(
    def export_debug_gpkg(self, output_path: Union[str, Path]) -> bool:
        def _edge_geom(u, v, data):
class Route:
    def __init__(self, graph: nx.Graph, data_manager: Any,
    @staticmethod
    def _calculate_route_distance(route: LineString) -> float:
    @staticmethod
    def _haversine_nm(p1: tuple, p2: tuple) -> float:
    @staticmethod
    def _bearing_deg(p1: tuple, p2: tuple) -> float:
    def _has_line_of_sight(self, p1: tuple, p2: tuple) -> bool:
    @staticmethod
    def _resolve_fillet_radius(ft_buffer_zone_dist: float) -> float:
    def _build_nearest_edge_tree(self):
    def _find_nearest_edge_data(self, vertex: tuple) -> Optional[dict]:
    @staticmethod
    def _compute_fillet(p1: tuple, p2: tuple, p3: tuple, radius_deg: float):
    def _check_arc_safety(self, arc_points: list, tangent_a: tuple, tangent_b: tuple) -> bool:
    def apply_fillet_smoothing(
    def _resolve_waypoint(self, wp: Union[int, Point, Tuple[float, float]],
    def base_route(self, departure_point: Point, arrival_point: Point,
    def save_route(self, route_geom: LineString, route_name: str, overwrite: bool = False) -> bool:
    def load_route(self, route_name: str) -> Optional[LineString]:
    def detailed_route(self, departure_point: Point, arrival_point: Point,
    def save_route_to_file(self, route_name: str, output_path: Union[str, 'Path'],
    def save_detailed_route_to_file(self, detailed_route_info: dict, output_path: Union[str, Path],
    def forced_route(
```

## `src/nautical_graph_toolkit/core/s57_data.py`
```python
class S57Base:
    def __init__(self, input_path: Union[str, Path], output_dest: Union[str, Dict[str, Any]], output_format: str, overwrite: bool = False):
    def _validate_inputs(self):
    def find_s57_files(self):
    def convert_by_enc(self):
class S57AdvancedConfig:
    def __init__(self, 
    def _validate_config(self):
    def _validate_system_resources(self):
    def _validate_compatibility(self):
    def _validate_parallel_config(self):
    def _validate_final_config(self):
    def _calculate_optimal_batch_size(self) -> int:
    def _get_available_memory_mb(self) -> float:
    def adjust_for_file_count(self, file_count: int) -> None:
    def validate_for_dataset(self, file_count: int, total_size_mb: Optional[float] = None) -> Dict[str, Any]:
    def is_configuration_safe(self) -> bool:
    def get_configuration_summary(self) -> str:
    def get_memory_info(self) -> Dict[str, Any]:
class S57Advanced:
    def __init__(self, input_path: Union[str, Path], output_dest: Union[str, Dict[str, Any]], 
    def _setup_connector(self):
    def convert_to_layers(self, progress_callback: Optional[callable] = None):
    def _preprocess_files(self):
    def _extract_file_info(self, s57_file: Path) -> Dict:
    def _process_layer_optimized(self, layer_name: str, unified_schema: Dict):
    def _process_layer_batch(self, layer_name: str, batch: List, dest_path: str, is_first_batch: bool):
    def _build_unified_schema(self) -> Dict[str, Dict]:
    def _get_destination_path(self) -> str:
    def _add_enc_stamping_to_memory_dataset(self, mem_ds: ogr.DataSource, layer_name: str, enc_name: str, enc_edition: int = None, enc_update: int = None):
    def _cleanup_cache(self):
    def _ogr_type_to_fiona(self, field_defn: ogr.FieldDefn) -> str:
    def _ogr_geom_to_fiona(self, ogr_geom_type: int) -> str:
    def _parallel_file_discovery(self) -> List[Path]:
    def _validate_s57_file(self, file_path: Path) -> bool:
    def _parallel_preprocess_files(self) -> Dict[str, Dict]:
    def _sequential_preprocess_files(self) -> Dict[str, Dict]:
    def _cleanup_parallel_resources(self):
class S57Updater:
    def __init__(self, output_format: str, dest_conn: Union[str, Path, Dict[str, Any]], 
    def _setup_connector(self):
    def _validate_inputs(self):
    def connect(self):
    def update_from_location(self, update_path: Union[str, Path], force_overwrite: bool = False, 
    def _open_ogr_destination(self) -> ogr.DataSource:
    def _discover_update_candidates(self, update_path: Path, force_overwrite: bool):
    def _discover_force_install_candidates(self, update_path: Path, enc_filter: Optional[List[str]]):
    def _get_database_enc_versions(self) -> Dict[str, Dict[str, int]]:
    def _get_database_enc_versions_ogr(self) -> Dict[str, Dict[str, int]]:
    def _get_database_enc_versions_sqlalchemy(self) -> Dict[str, Dict[str, int]]:
    def _extract_enc_info(self, s57_file: Path) -> Dict[str, Any]:
    def _should_update_enc(self, new_version: Dict[str, int], existing_version: Optional[Dict[str, int]], 
    def _process_layer_centric_updates(self):
    def _process_force_clean_install(self):
    def _force_delete_all_enc_data(self, session: Optional[Session]):
    def _force_delete_sql(self, session: Session, enc_names: List[str]):
    def _force_delete_ogr(self, enc_names: List[str]):
    def _force_add_all_enc_data(self, session: Optional[Session]):
    def _group_updates_by_layer(self) -> Dict[str, List[Dict]]:
    def _check_dsid_duplicates(self, session: Session):
    def _clean_dsid_duplicates(self, session: Session, enc_name: str):
    def _process_dsid_updates(self, session: Session):
    def _process_dsid_updates_sqlalchemy(self, session: Session):
    def _add_dsid_feature(self, candidate: Dict, dsid_layer: ogr.Layer):
    def _process_layer_updates(self, session: Session, layer_name: str, enc_updates: List[Dict]):
    def _process_dsid_updates_ogr(self):
    def _add_layer_features(self, candidate: Dict, input_layer: ogr.Layer) -> int:
    def _remove_old_features(self, session: Session, layer_name: str, enc_updates: List[Dict]):
    def _remove_old_features_ogr(self, layer_name: str, enc_updates: List[Dict]):
    def force_update_from_location(self, update_path: Union[str, Path], 
    def _validate_updates(self):
    def _check_for_duplicates(self) -> List[Dict]:
    def _verify_enc_presence(self) -> List[str]:
    def _check_version_consistency(self) -> List[Dict]:
    def _finalize_change_report(self):
    def get_change_summary(self) -> pd.DataFrame:
    def cleanup_resources(self):
    def save_update_report(self, report_dir: str = "update_reports") -> str:
    def _get_existing_version(self, session: Session, inspector: inspect, enc_name: str) -> Optional[Dict[str, Any]]:
    def _write_layer_features(self, dest_ds: ogr.DataSource, input_layer: ogr.Layer, enc_name: str,
class ENCDataFactory:
    def __init__(self, source: Union[str, Path, Dict[str, Any]], schema: Optional[str] = 'public'):
    def _get_manager(self, source: Union[str, Path, Dict[str, Any]], schema: Optional[str]):
    def _unify_dataframe(self, gdf: gpd.GeoDataFrame) -> gpd.GeoDataFrame:
                        def parse_and_standardize(item):
    def get_layer(self, layer_name: str, filter_by_enc: Optional[List[str]] = None,
    def get_enc_summary(self, check_noaa: bool = False, force_noaa_refresh: bool = False) -> pd.DataFrame:
    def get_layers_summary(self, include_empty: bool = False) -> pd.DataFrame:
    def get_encs_by_usage_band(self, usage_band: int) -> List[str]:
    def get_enc_bounding_boxes(self, enc_names: List[str]) -> gpd.GeoDataFrame:
    def get_encs_by_boundary(self, boundary_geom: BaseGeometry) -> List[str]:
    def create_s57_grid(self, port_boundary: Polygon, departure_point: Point, arrival_point: Point,
    def save_route(self, route_geom: LineString, route_name: str, **kwargs):
    def load_route(self, route_name: str, **kwargs) -> Optional[LineString]:
class PostGISManager:
    def __init__(self, db_params: Dict[str, Any], schema: str = 'public'):
    def connect(self):
    @property
    def connector(self) -> 'PostGISConnector':
    def get_layer(self, layer_name: str, filter_by_enc: Optional[List[str]] = None) -> gpd.GeoDataFrame:
    def check_and_prepare(self, overwrite: bool = False):
    def get_layers_summary(self, include_empty: bool = False) -> pd.DataFrame:
    def _bytes_to_human(self, size_bytes: int) -> str:
    def get_table_sizes(self, include_empty: bool = False, table_name: Optional[str] = None, schema_name: str = 'graph') -> pd.DataFrame:
    def get_encs_by_usage_band(self, usage_band: Union[int, List[int]]) -> List[str]:
    def get_enc_bounding_boxes(self, enc_names: List[str]) -> gpd.GeoDataFrame:
    def get_enc_summary(self, check_noaa: bool = False, force_noaa_refresh: bool = False) -> pd.DataFrame:
            def get_status(row):
    def verify_feature_update_status(self, layer_name: str = None) -> pd.DataFrame:
    def create_s57_grid(self, port_boundary: Polygon, departure_point: Point, arrival_point: Point,
            def load_geojson(json_str):
    def _ensure_navigable_area_table(self, grid_schema: str, table_prefix: str) -> str:
    def _write_polygon_to_indexed_table(self, polygon: Union[Polygon, MultiPolygon], grid_schema: str, table_name: str) -> None:
    def _create_subdivided_table(self, grid_schema: str, table_prefix: str, nav_table: str, max_vertices: int = 256) -> str:
    def _cleanup_subdivided_table(self, grid_schema: str, sub_table: str) -> None:
    def create_grid_graph_nodes_and_edges(self, polygon: Union[Polygon, MultiPolygon], spacing: float, max_edge_factor: float = 2.0, max_points: int = 1000000, max_subdivision_factor: int = 4, table_prefix: str = "graph", grid_schema: str = "grid") -> Dict[str, Any]:
    def _build_grid_query(self, contains_expr: str) -> text:
    def _create_grid_graph_single(self, spacing: float, max_edge_factor: float,
    def _create_grid_graph_subdivided(self, polygon: Union[Polygon, MultiPolygon], spacing: float, max_edge_factor: float, max_points: int, max_subdivision_factor: int, grid_schema: str, nav_table: str, table_prefix: str = "graph") -> Dict[str, Any]:
    def _connect_boundary_nodes(self, nodes: List[Dict], spacing: float, max_edge_factor: float) -> List[Dict]:
    def save_route(self, route_geom: LineString, route_name: str, schema_name: str = "routes", table_name: str = "routes", overwrite: bool = False):
    def load_route(self, route_name: str, schema_name: str = "routes", table_name: str = "routes") -> Optional[LineString]:
class SpatiaLiteManager:
    def __init__(self, db_path: Union[str, Path], routes_db_path: Optional[Union[str, Path]] = None):
    def connect(self):
            @event.listens_for(self.engine, "connect")
            def load_spatialite(dbapi_conn, connection_record):
    def check_active_queries(self, *args, **kwargs):
    def check_table_locks(self, *args, **kwargs):
    def check_table_bloat(self, *args, **kwargs):
    def terminate_backend(self, *args, **kwargs):
    def check_database_health(self, *args, **kwargs):
    def get_layer(self, layer_name: str, filter_by_enc: Optional[List[str]] = None) -> gpd.GeoDataFrame:
    def get_layers_summary(self, include_empty: bool = False) -> pd.DataFrame:
    def get_encs_by_usage_band(self, usage_band: Union[int, List[int]]) -> List[str]:
    def get_enc_bounding_boxes(self, enc_names: List[str]) -> gpd.GeoDataFrame:
    def get_enc_summary(self, check_noaa: bool = False, force_noaa_refresh: bool = False) -> pd.DataFrame:
            def get_status(row):
    def verify_feature_update_status(self, layer_name: str = None) -> pd.DataFrame:
    def create_s57_grid(self, port_boundary: Polygon, departure_point: Point, arrival_point: Point,
    def create_grid_graph_nodes_and_edges(self, polygon: Union[Polygon, MultiPolygon], spacing: float, max_edge_factor: float = 2.0, max_subdivision_factor: int = 4) -> Dict[str, Any]:
    def save_route(self, route_geom: LineString, route_name: str, table_name: str = "routes", overwrite: bool = False):
    def load_route(self, route_name: str, table_name: str = "routes") -> Optional[LineString]:
class GPKGManager:
    def __init__(self, gpkg_path: Union[str, Path], routes_db_path: Optional[Union[str, Path]] = None):
    def connect(self):
    def check_active_queries(self, *args, **kwargs):
    def check_table_locks(self, *args, **kwargs):
    def check_table_bloat(self, *args, **kwargs):
    def terminate_backend(self, *args, **kwargs):
    def check_database_health(self, *args, **kwargs):
    def get_layer(self, layer_name: str, filter_by_enc: Optional[List[str]] = None) -> gpd.GeoDataFrame:
    def get_layers_summary(self, include_empty: bool = False) -> pd.DataFrame:
    def get_encs_by_usage_band(self, usage_band: Union[int, List[int]]) -> List[str]:
    def get_enc_bounding_boxes(self, enc_names: List[str]) -> gpd.GeoDataFrame:
    def get_enc_summary(self, check_noaa: bool = False, force_noaa_refresh: bool = False) -> pd.DataFrame:
            def get_status(row):
    def verify_feature_update_status(self, layer_name: str = None) -> pd.DataFrame:
    def create_s57_grid(self, port_boundary: Polygon, departure_point: Point, arrival_point: Point,
    def create_grid_graph_nodes_and_edges(self, polygon: Union[Polygon, MultiPolygon], spacing: float, max_edge_factor: float = 2.0, max_subdivision_factor: int = 4) -> Dict[str, Any]:
    def save_route(self, route_geom: LineString, route_name: str, table_name: str = "routes", overwrite: bool = False):
    def load_route(self, route_name: str, table_name: str = "routes") -> Optional[LineString]:
```

## `src/nautical_graph_toolkit/core/weight_calculator.py`
```python
class WeightCalculator:
    def __init__(self, classifier, blocking_threshold: float = 999.0,
    @staticmethod
    def _extract_vessel_params(vessel_params: dict) -> tuple:
    @staticmethod
    def validate_vessel_params(
    @staticmethod
    def validate_env_conditions(
    def encode_depth_bands(self, depth: float, draft: float, safety_margin: float) -> float:
    def encode_ver_clearance_meters(
    def calculate_bearing(self, point1: Tuple[float, float],
    def calculate_angular_difference(self, angle1: float, angle2: float) -> float:
    def calculate_directional_factor_from_bands(self, dir_diff: float,
    def calculate_dynamic_safety_margin(self, base_safety_margin: float,
    def calculate_tier_degradation(
    def apply_static_weights_vectorized(
        def _process_chunk(chunk: gpd.GeoDataFrame) -> gpd.GeoDataFrame:
                def _update_src(current_json, tier_key, layer, value, count):
    def compute_dynamic_edge(
    def calculate_blocking_factor(self, edge_data: Dict[str, Any],
    def calculate_penalty_factor(self, edge_data: Dict[str, Any],
    def calculate_bonus_factor(self, edge_data: Dict[str, Any],
    def _compute_preference_score(self, edge_data: Dict[str, Any],
    def _compute_hazard_score(self, edge_data: Dict[str, Any],
    def _calculate_bonus_factor_smooth(self, edge_data: Dict[str, Any],
    def _calculate_penalty_factor_smooth(self, edge_data: Dict[str, Any],
    def _build_preference_score_sql_expr(self) -> str:
    def _build_hazard_score_sql_expr(self) -> str:
    def _build_preference_score_gpkg_expr(self) -> str:
    def _build_hazard_score_gpkg_expr(self) -> str:
    def _calculate_smooth_weights_sql(
    def _calculate_smooth_weights_postgis(
    def _calculate_smooth_weights_gdf(
        def _col(name: str, default: float = np.nan) -> pd.Series:
```

## `src/nautical_graph_toolkit/core/weight_optimization.py`
```python
class GraphWeightOptimizer:
    def __init__(self, config: Dict[str, Any] = None):
    def validate_against_weights(
    def export_for_pytorch(
    def encode_vessel_params(self, vessel_params: Dict[str, Any]) -> np.ndarray:
    def load_historical_routes(
    def import_learned_weights(
class FineTuning:
    def __init__(self, data_factory: ENCDataFactory, graph_schema: str = 'graph', config_path: Union[str, Path] = None):
    def reapply_directional_weights(self, table_prefix: str = "graph",
    def _execute_batch_update(self, conn, edges_qualified: str, updates: List[Dict]) -> None:
```

## `src/nautical_graph_toolkit/core/weights.py`
```python
class BaseWeights(ABC):
    def __init__(self, data_factory: ENCDataFactory, classifier_csv_path: Optional[str] = None,
    @staticmethod
    def _cleanup_spatialite_artifacts(conn) -> int:
    def load_config(self, config_path: Optional[str] = None) -> Dict[str, Any]:
    def _get_static_layers_from_config(self) -> List[str]:
    def _load_directional_config(
    @property
    def calculator(self) -> WeightCalculator:
    def _apply_tier_weight(self, tier: str, weight: float, current_values: Dict[str, float],
    def get_feature_layers_from_classifier(self) -> Dict[str, Dict[str, Any]]:
    def clean_graph_postgis(self, graph_name: str, schema_name: str = 'graph') -> Dict[str, Any]:
    def clean_graph_gpkg(self, graph_gpkg_path: str, mode: str = "mem",
    def enrich_edges_with_features_gpkg(
    def enrich_edges_with_features_gdf(
    def _enrich_edges_gdf_file(
        def file_feature_loader(layer_name: str) -> gpd.GeoDataFrame:
    def _enrich_edges_core_gdf(
    def _enrich_depth_layers_batched(
    @staticmethod
    def _sjoin_and_aggregate(
    @staticmethod
    def _propagate_features_to_reverse_edges_gdf(
    def enrich_edges_with_features_postgis(self, graph_name: str,
    def _propagate_features_to_reverse_edges_postgis(self, graph_name: str,
    def _enrich_depth_hybrid_sql(
    def enrich_edges_with_features_sql(self,
    def _propagate_features_to_reverse_edges_gpkg(self,
    def _propagate_features_to_reverse_edges_gpkg_fallback(self,
    def _identify_land_intersecting_edges_geopandas(
    def calculate_dynamic_weights_gdf(
        def _col(name: str, default: float = np.nan) -> pd.Series:
    def calculate_dynamic_weights_gpkg(
    def calculate_dynamic_weights_sql(
    def calculate_directional_weights_postgis(self, graph_name: str,
    def calculate_directional_weights_sql(self,
    def calculate_directional_weights_gdf(
    def calculate_directional_weights_gpkg(
    def reset_directional_weights_postgis(self, graph_name: str,
    def _apply_static_weights_core_gdf(
    def _resolve_lndare_geometry(
    def _generate_land_geometry(
    def _gpkg_read_edges(self, gpkg_path: str, engine: str = "pyogrio") -> gpd.GeoDataFrame:
    def _gpkg_write_edges(self, edges_gdf: gpd.GeoDataFrame, gpkg_path: str, engine: str = "pyogrio") -> None:
    def build_buffer_zones_gdf(
    def build_buffer_zones_postgis(
    def build_buffer_zones_sql(
    def _apply_zone_penalties_gdf(self, edges_gdf: "gpd.GeoDataFrame") -> "gpd.GeoDataFrame":
    def _apply_zone_penalties_sql(self, gpkg_path: str, conn=None) -> None:
class Weights(BaseWeights):
    def __init__(self, data_factory: ENCDataFactory, classifier_csv_path: Optional[str] = None,
    def apply_static_weights_gdf(
    def apply_static_weights_sql(self,
                def _src_set_sql(tier: str, key: str, factor: float) -> str:
    def apply_static_weights_gpkg(
    def apply_static_weights_postgis(self, graph_name: str,
    def calculate_dynamic_weights_postgis(self, graph_name: str,
    def _apply_lndare_optimization_geopandas(
    def _apply_lndare_from_geometry(
class WeightsOpen(BaseWeights):
    def __init__(self, data_factory: ENCDataFactory, classifier_csv_path: Optional[str] = None,
    def get_feature_layers_from_classifier(self) -> Dict[str, Dict[str, Any]]:
    def apply_static_weights_gdf(
    def apply_static_weights_gpkg(
    def calculate_dynamic_weights_gdf(
        def _col(name: str, default: float = np.nan) -> pd.Series:
    def apply_static_weights_postgis(
    def calculate_dynamic_weights_postgis(
    def apply_static_weights_sql(
    def calculate_dynamic_weights_sql(
```

## `src/nautical_graph_toolkit/utils/db_utils.py`
```python
class DatabaseConnector:
    def __init__(self, dest: Union[str, Path, Dict[str, Any]], schema: str = 'public'):
    def connect(self):
    def check_and_prepare(self, overwrite: bool = False):
class PostGISConnector(DatabaseConnector):
    def __init__(self, db_params: Dict[str, Any], schema: str = 'public'):
    def connect(self):
    def check_and_prepare(self, overwrite: bool = False):
    def get_schemas(self) -> List[str]:
    def get_tables_in_schema(self, schema_name: str) -> List[str]:
    def get_schema_summary(self) -> pd.DataFrame:
    def get_table(self, table_name: str, schema_name: str = None, limit: int = None) -> 'gpd.GeoDataFrame':
    def get_features(
    def validate_database_integrity(self, check_layers: List[str] = None) -> pd.DataFrame:
    def check_active_queries(self) -> pd.DataFrame:
    def check_table_locks(self, schema: Optional[str] = None,
    def check_table_bloat(self, schema: Optional[str] = None,
    def terminate_backend(self, pid: int) -> bool:
    def terminate_all_backends(
    def check_database_health(self, schema: Optional[str] = None,
    def drop_schema(self, schema_name: str):
    def drop_columns(self, table_name: str, columns: Union[str, List[str]],
class FileDBConnector(DatabaseConnector):
    def __init__(self, file_path: Union[str, Path]):
    def connect(self):
    def check_and_prepare(self, overwrite: bool = False):
    def drop_columns(self, layer_name: str, columns: Union[str, List[str]]) -> Dict[str, Any]:
    def get_features(
        def _quote_value(v: Any) -> str:
```

## `src/nautical_graph_toolkit/utils/geometry_utils.py`
```python
class Buffer:
    @staticmethod
    def _nm_to_degrees(nautical_miles: float) -> float:
    @staticmethod
    def _degrees_to_nm(degrees: float, latitude: float = None) -> float:
    @staticmethod
    def create_buffer(geometry: BaseGeometry, distance_nm: float) -> BaseGeometry:
    @staticmethod
    def create_buffer_from_gpkg(gpkg_path: Union[str, Path], buffer_size_nm: float, layer: str = 'edges') -> BaseGeometry:
    @staticmethod
    def create_buffer_from_postgis(
    @staticmethod
    def apply_buffer_fast_gdf(feats_gdf: "gpd.GeoDataFrame", buffer_m: float, quad_segs: int = 16) -> "gpd.GeoDataFrame":
    @staticmethod
    def apply_buffer_fast_sql(buffer_m: float, lat_expr: str) -> tuple:
    @staticmethod
    def apply_buffer_fast_postgis(buffer_m: float, lat_expr: str) -> str:
    @staticmethod
    def apply_buffer_fine_gdf(feats_gdf: "gpd.GeoDataFrame", buffer_m: float) -> "gpd.GeoDataFrame":
    @staticmethod
    def apply_buffer_fine_sql(con, feats_gdf: "gpd.GeoDataFrame", buffer_m: float) -> str:
    @staticmethod
    def apply_buffer_fine_postgis(buffer_m: float, edge_geom: str, feat_geom: str) -> str:
    @staticmethod
    def resolve_method(buffer_method: str, features_gdf: "gpd.GeoDataFrame") -> str:
    @staticmethod
    def _normalize_ring_geometry(geometry: BaseGeometry) -> BaseGeometry:
    @staticmethod
    def build_ring_zones_gpkg(
    @staticmethod
    def build_ring_zones_postgis(
    @staticmethod
    def build_ring_zone_case_postgis(
class Bearing:
    @staticmethod
    def bearing_scalar(point1: Tuple[float, float],
    @staticmethod
    def angular_difference_scalar(angle1: float, angle2: float) -> float:
    @staticmethod
    def bearing_gdf(start_x: "np.ndarray", start_y: "np.ndarray",
    @staticmethod
    def angular_difference_gdf(a1: "np.ndarray",
    @staticmethod
    def bearing_sql(geom_col: str, round: bool = True) -> str:
    @staticmethod
    def angular_difference_sql(expr1: str, expr2: str) -> str:
    @staticmethod
    def bearing_postgis(geom_col: str, round: bool = True) -> str:
    @staticmethod
    def angular_difference_postgis(expr1: str, expr2: str) -> str:
class Slicer:
    @staticmethod
    def slice_by_bbox(
class Grid:
    @staticmethod
    def progressive_grid(
    @staticmethod
    def _resolve_backend(factory: 'ENCDataFactory', backend: str) -> str:
    @staticmethod
    def _create_grid_geopandas(
    @staticmethod
    def _pg_query_union_intersection(engine, schema: str, table: str, geom_col: str,
    @staticmethod
    def _pg_query_union_intersection_polygons(engine, schema: str, table: str, geom_col: str,
    @staticmethod
    def _create_grid_postgis(
    @staticmethod
    def _filter_polygonal_geometries(geoms: 'gpd.GeoSeries') -> 'gpd.GeoSeries':
    @staticmethod
    def _format_results(
    @staticmethod
    def save_to_gpkg(
    @staticmethod
    def save_to_postgis(
```

## `src/nautical_graph_toolkit/utils/logging_utils.py`
```python
def get_status_icons() -> Dict[str, str]:
class SafeStreamHandler(logging.StreamHandler):
    def emit(self, record):
def get_safe_logger(
```

## `src/nautical_graph_toolkit/utils/misc_utils.py`
```python
class Miscellaneous:
    def __init__(self):
    @staticmethod
    def perf_test(function, name: str = "", iterations: int = 1):
    @staticmethod
    def shp_to_gdf(input_file_path: str, crs: int = 4326) -> gpd.GeoDataFrame:
    @staticmethod
    def shapely_polygon_to_geojson(polygon: Union[BaseGeometry]) -> dict:
    @staticmethod
    def _standardize_enc_name_column(df: pd.DataFrame) -> pd.DataFrame:
    @staticmethod
    def name_list_to_bands(name_list: List[str]) -> Dict[str, List[str]]:
    @staticmethod
    def gdf_to_df(gdf: gpd.GeoDataFrame) -> pd.DataFrame:
    @staticmethod
    def miles_to_decimal(nautical_miles: float) -> float:
class CoordinateConverter:
    @staticmethod
    def dmh_to_decimal(degrees: float, minutes: float, hemisphere: str) -> float:
    @staticmethod
    def decimal_to_dmh(decimal_degrees: float, is_latitude: bool) -> tuple:
    @staticmethod
    def string_to_float(coord_string: str) -> float:
    @staticmethod
    def dms_string_to_decimal(coord_string: str) -> float:
```

## `src/nautical_graph_toolkit/utils/notebook_utils.py`
```python
class BenchmarkLoader:
    def __init__(self, output_dir: Optional[Path] = None):
    def get_default_output_dir(self) -> Path:
    def discover_benchmark_files(self) -> List[Path]:
    def load_benchmark_data(self) -> pd.DataFrame:
    def filter_benchmarks(
    def calculate_statistics(self, df: pd.DataFrame) -> Dict[str, Any]:
    def load_estimates(
def load_estimates(
class BenchmarkLogger:
    def __init__(self, output_dir: Optional[Path] = None):
    def get_default_output_dir(self) -> Path:
    def configure_base_graph(
    def configure_fine_graph(
    def configure_weighted_graph(
    def start_timer(self, step_name: str) -> None:
    def end_step(self, step_name: str) -> float:
    def set_result(self, key: str, value: Any) -> None:
    def _get_csv_filename(self) -> str:
    def export_benchmark(self) -> Path:
    def _format_metric_label(self, key: str) -> str:
    def get_current_benchmark_summary(
    def visualize_performance(
    def load_estimates(
```

## `src/nautical_graph_toolkit/utils/plot_utils.py`
```python
class PlotlyChart:
	def __init__(self, misc_utils: Miscellaneous = None):
	@staticmethod
	def get_trace_list(fig, group=False):
	@staticmethod
	def get_trace_by_name(fig, trace_name: str) -> Union[int, None]:
	@staticmethod
	def get_trace_item_by_name(fig, trace_name: str, param_name: str):
	@staticmethod
	def remove_trace(fig, trace_name: str):
	def trace_enc_bbox_changes(self, base_gdf: gpd.GeoDataFrame, new_enc_list: list, old_enc_list: list) -> dict:
	@staticmethod
	def plotly_base_config(figure) -> dict:
	@staticmethod
	def plotly_dinamic_zoom(distance: float) -> int:
	@staticmethod
	def set_zoom_to(figure, geometry, zoom_level: int = 7):
	@staticmethod
	def update_legend(figure, traceorder='normal', legend_text="Legend", font_size=16, font_color="black"):
	@staticmethod
	def set_trace_visibility(figure, trace_name: str) -> None:
	@staticmethod
	def create_base_map(title: str ="Global map", mapbox_token: str = None,
	@staticmethod
	def add_geo_grids(figure):
	@staticmethod
	def add_ports_trace(figure, port_df, name="Ports", color: str = 'black', show_legend=True):
	@staticmethod
	def add_single_port_trace(figure, port_series, name="Ports", leg_group="Ports", leg_title="", color: str = 'black', show_legend=True):
	@staticmethod
	def add_node_trace(figure, nodes_data):
	@staticmethod
	def add_edge_trace(figure, edges_data):
	@staticmethod
	def add_edge_trace_batch(figure, edges_data, batch_size=400000, line_color='blue', line_width=2,
	@staticmethod
	def add_weighted_edge_trace(figure, edges_data, weight_column_index=None, weight_attribute=None,
	@staticmethod
	def add_weighted_edge_trace_gl(figure, edges_data, edge_width=1, colorscale='Viridis',
	@staticmethod
	def add_route_trace(figure, line, name="Route", color="blue", width=3, showlegend=True):
	def add_enc_bbox_trace(self, figure, bbox_df, usage_bands: List[int], line_width: int = 1, show_legend=True):
	def add_grid_trace(self, figure, grid_geojson, name="Grid", color="blue", fill_opacity=0.5,
	def _add_single_grid_trace(self, figure, grid_geojson, name, color, fill_opacity, line_width, line_color, showlegend, plot_type):
	@staticmethod
	def add_graph_trace(figure, graph, node_color='red', node_size=6, edge_color='blue', edge_width=2,
	@staticmethod
	def add_graph_trace_v2(figure, graph, node_color='red', node_size=6, edge_color='blue', edge_width=2,
	def update_enc_bbox_trace(self, figure, changes: dict, enc_bbox: 'gpd.GeoDataFrame'):
	@staticmethod
	def add_boundary_trace(figure, boundary_df, name: str = 'Boundary', show_legend=True,
	@staticmethod
	def add_layer_trace(figure, layer_df, name="Layer Trace", color="blue", fill_opacity=0.5, buffer_size: int = 10):
	@staticmethod
	def add_highlight_layer_trace(figure, layer_df, buffer_size=0.005, name="Highlighted Feature",
	@staticmethod
	def add_polygon_trace(fig, polygon, simplify_tolerance=None, densify_distance=None,
	def save_layer_by_usage_band(self, factory, layer_name: str, enc_list: List[str], output_path: str):
	def bbox_plot_plotly(self, bbox_df, port_df, port_names=None, usage_bands=None, show_ports: bool = True):
```

## `src/nautical_graph_toolkit/utils/port_utils.py`
```python
class PortData:
    def __init__(self):
    def _load_port_shapefile(self) -> 'gpd.GeoDataFrame':
    def _load_port_acronyms(self) -> 'pd.DataFrame':
    def _load_and_merge_custom_ports(self) -> 'gpd.GeoDataFrame':
    def _initialize_custom_ports_file(self):
    def create_custom_port(self, port_name: str, lon: float, lat: float, country: str = 'CUSTOM',
    def delete_custom_port(self, port_name: str):
    def update_custom_port(self, port_name: str, **kwargs):
    def update_custom_port_coords(self, port_name: str, new_lon: float, new_lat: float):
    def get_port_names(self) -> list:
    def get_port_by_name(self, port_name: str) -> 'pd.Series':
    def get_port_index(self, port_name: str) -> int:
    def format_port_string(self, port_series: 'pd.Series') -> str:
    def get_port_details_df(self, port_series: 'pd.Series') -> 'pd.DataFrame':
class Boundaries:
    def create_geo_boundary(self, geometries: Union[gpd.GeoDataFrame, gpd.GeoSeries, List['BaseGeometry']],
        def _rnd(_value):
```

## `src/nautical_graph_toolkit/utils/postgis_table_manager.py`
```python
def _sanitize_for_name(qualified_table: str) -> str:
class PostgisTableManager:
    def __init__(self, conn, qualified_table: str, key_column: str = 'id',
    @property
    def temp_name(self) -> str:
    def create(self, columns: Dict[str, str]) -> None:
    def add_columns(self, columns: Dict[str, str]) -> None:
    def upsert_from_select(self, insert_sql: str, params: Optional[Dict] = None) -> int:
    def bulk_update_from(self, target_columns: List[str],
    def ctas_swap(self, select_expr: str, schema: str, table: str,
    def should_use_ctas(self, estimated_pct: float = 0.5) -> bool:
    def _parse_qualified_table(self) -> tuple:
    def drop(self) -> None:
    @staticmethod
    def vacuum_analyze(schema: str, table: str, engine) -> None:
```

## `src/nautical_graph_toolkit/utils/route_utils.py`
```python
class RTZ:
    def __init__(
    def from_linestring(self, linestring) -> "RTZ":
    def from_coordinates(self, coordinates: list[tuple[float, float]]) -> "RTZ":
    @classmethod
    def from_geojson(
    def to_xml(self) -> str:
    def save(self, output_path: Union[str, Path]) -> Path:
    def _set_coordinates(self, coords: list[tuple[float, float]]) -> None:
    def _leg_attrs(self) -> dict:
    @staticmethod
    def _parse_geojson(
    @staticmethod
    def _pretty_print(xml_string: str) -> str:
```

## `src/nautical_graph_toolkit/utils/s57_classification.py`
```python
class NavClass(Enum):
class S57Classifier:
    def __init__(self, csv_path: Optional[str] = None):
    @staticmethod
    def _load_from_csv(csv_path: str) -> Dict[str, Tuple[Any, ...]]:
    def get_classification(self, acronym: str) -> Optional[Dict[str, Any]]:
    def get_nav_class(self, acronym: str) -> NavClass:
    def is_traversable(self, acronym: str) -> bool:
    def import_learned_multipliers(self, learned_multipliers: Dict[str, float],
    def export_learned_multipliers(self) -> Dict[str, float]:
    def save_learned_multipliers(self, path: str):
    def load_learned_multipliers(self, path: str):
    def get_cost_factor(self, acronym: str) -> float:
    @classmethod
    def generate_static_files(cls, csv_path: str = 's57_classification.csv', summary_path: str = 's57_summary.txt'):
    @classmethod
    def _generate_csv(cls, output_filename: str):
    @classmethod
    def _generate_layer_summary(cls, output_filename: str):
```

## `src/nautical_graph_toolkit/utils/s57_utils.py`
```python
class NoaaChart(BaseModel):
    @field_validator('update_application_date', 'issue_date', mode='before')
    @classmethod
    def parse_date(cls, value: Any) -> Optional[datetime]:
class S57Utils:
    def __init__(self):
    def get_attributes_df(self) -> Optional['pd.DataFrame']:
    def get_objects_df(self) -> Optional['pd.DataFrame']:
    def get_properties_df(self) -> Optional['pd.DataFrame']:
    def _load_attributes_df(self, csv_filename: str = 's57attributes.csv'):
    def _load_objects_df(self, csv_filename: str = 's57objectclasses.csv'):
    def _load_properties_df(self):
    def get_attribute_name(self, acronym: str) -> Optional[str]:
    def get_attribute_type(self, acronym: str) -> Optional[str]:
    def get_attributes_by_type(self, attr_type: str) -> List[str]:
    def get_object_class_name(self, acronym: str) -> Optional[str]:
    @staticmethod
    def _parse_s57_string_value(s: str) -> str:
    def s57_properties_convert(self, acronym_str: str, property_value: Any, prop_mixed: bool = False,
        def _lookup_id(value_id: Any) -> str:
class NoaaDatabase:
    def __init__(self):
    def get_dataframe(self, force_refresh: bool = False) -> pd.DataFrame:
    def get_charts(self, force_refresh: bool = False, as_dataframe: bool = False) -> Union[List[NoaaChart], pd.DataFrame]:
    def save_to_csv(self, filename: Optional[str] = None):
    def _scrape_enc_data(self):
```

## `tests/conftest.py`
```python
@pytest.fixture
def project_root():
@pytest.fixture
def test_data_dir(project_root):
@pytest.fixture
def test_output_dir(tmp_path):
```

## `tests/core/test_buffer_zone_classify.py`
```python
@pytest.fixture
def land_square():
@pytest.fixture
def edges_gdf(land_square):
def _make_mock():
class TestBuildBufferZonesGdf:
    def test_zone_assignment(self, land_square, edges_gdf):
    def test_fallback_to_last_land_geom(self, land_square, edges_gdf):
    def test_no_land_geometry_raises(self, edges_gdf):
    def test_custom_distances(self, land_square, edges_gdf):
    def test_all_open_water(self):
    def test_simplify_tolerance_passthrough(self, land_square, edges_gdf):
```

## `tests/core/test_convert_to_directed.py`
```python
@pytest.fixture
def base_graph():
@pytest.fixture
def sample_edges():
class TestConvertToDirectedGdf:
    def test_gdf_doubles_edges(self, base_graph, sample_edges):
    def test_id_strategy(self, base_graph, sample_edges):
    def test_source_target_swap(self, base_graph, sample_edges):
    def test_source_target_id_swap(self, base_graph, sample_edges):
    def test_coordinate_swap(self, base_graph, sample_edges):
    def test_geometry_reversal(self, base_graph, sample_edges):
    def test_opposite_edge_lookup(self, base_graph, sample_edges):
    def test_crs_preserved(self, base_graph, sample_edges):
    def test_preserves_extra_columns(self, base_graph, sample_edges):
    def test_empty_gdf(self, base_graph):
class TestConvertToDirectedGpkgRoundtrip:
    def test_gpkg_roundtrip(self, base_graph, sample_edges, tmp_path):
    def test_fid_alignment(self, base_graph, sample_edges, tmp_path):
class TestConvertToDirectedGdfFileMode:
    @staticmethod
    def _write_source_gpkg(path, nodes_gdf, edges_gdf):
    def test_file_mode_roundtrip(self, base_graph, sample_edges, tmp_path):
    def test_file_mode_geometry_reversal(self, base_graph, sample_edges, tmp_path):
    def test_validation_both_gdf_and_paths(self, base_graph, sample_edges, tmp_path):
    def test_validation_one_path_only(self, base_graph, tmp_path):
    def test_validation_no_args(self, base_graph):
class TestBackendParityFixes:
    @staticmethod
    def _write_source_gpkg(path, nodes_gdf, edges_gdf):
    def test_gdf_default_source_col_swaps_source_str_target_str(
    def test_gdf_file_mode_source_str_not_null(
    def test_gdf_file_mode_no_edge_id_column(
    def test_sql_mode_only_allowed_layers(
```

## `tests/core/test_fillet_smoothing.py`
```python
class DummyManager:
    def save_route(self, **kwargs):
    def load_route(self, name):
def _build_graph(coords, edge_attrs=None):
def _route_with_graph(G):
class TestResolveFilletRadius:
    def test_pilot_zone(self):
    def test_coastal_4nm(self):
    def test_coastal_12nm(self):
    def test_open_water(self):
    def test_missing_value(self):
class TestComputeFillet:
    def test_collinear_returns_none(self):
    def test_90_degree_turn_produces_arc(self):
    def test_radius_clamped_for_sharp_corner(self):
    def test_coincident_points_return_none(self):
    def test_sub_5deg_turn_returns_none(self):
class TestApplyFilletSmoothing:
    def test_straight_path_no_fillet(self):
    def test_single_bend_produces_fillet(self):
    def test_less_than_3_points_returns_early(self):
    def test_output_is_valid_linestring(self):
class TestNearestEdgeLookup:
    def test_finds_nearest_edge_data(self):
    def test_open_water_default(self):
    def test_radius_assigned_from_zone(self):
class TestBlockingSafety:
    def test_blocked_arc_falls_back(self):
class TestCheckArcSafety:
    def test_no_blocking_geoms_passes(self):
    def test_blocking_geom_detected(self):
class TestAngleGating:
    def _make_route_with_bend(self, turn_deg):
    def test_sub_5deg_turn_no_fillet(self):
    def test_above_5deg_turn_gets_fillet(self):
    def test_90deg_turn_gets_fillet(self):
class TestSegmentDecomposition:
    def test_straight_route_one_leg(self):
    def test_single_bend_structure(self):
    def test_segment_types_valid(self):
    def test_leg_has_distance_and_bearing(self):
    def test_arc_has_required_fields(self):
    def test_arc_direction_values(self):
    def test_coords_reconstruct_linestring(self):
class TestHelperMethods:
    def test_haversine_nm_known_distance(self):
    def test_bearing_deg_north(self):
    def test_bearing_deg_east(self):
```

## `tests/core/test_graph_config_manager.py`
```python
@pytest.fixture
def config_path(project_root):
@pytest.fixture
def config_manager(config_path):
@pytest.mark.unit
def test_config_manager_loads_valid_config(config_path):
@pytest.mark.unit
def test_config_manager_raises_on_missing_file():
@pytest.mark.unit
def test_get_simple_value(config_manager):
@pytest.mark.unit
def test_get_nested_value(config_manager):
@pytest.mark.unit
def test_get_boolean_value(config_manager):
@pytest.mark.unit
def test_get_nonexistent_key_returns_none(config_manager):
@pytest.mark.unit
def test_get_list_value(config_manager):
@pytest.mark.unit
def test_get_nested_list_element(config_manager):
@pytest.mark.unit
def test_set_simple_value(config_manager):
@pytest.mark.unit
def test_set_nested_value(config_manager):
@pytest.mark.unit
def test_set_boolean_value(config_manager):
@pytest.mark.unit
def test_preserves_config_path(config_manager, config_path):
@pytest.mark.unit
def test_yaml_object_is_configured(config_manager):
```

## `tests/core/test_string_pulling.py`
```python
class DummyManager:
    def save_route(self, **kwargs):
    def load_route(self, name):
def _build_graph(coords, edge_attrs=None):
def _smooth_with_graph(G, sp_buffer_nm=0.05):
class TestBuildObstacleSpace:
    def test_preferred_edges_excluded_from_obstacles(self):
    def test_blocking_edges_included(self):
    def test_penalty_edges_excluded_from_obstacles(self):
    def test_neutral_edges_excluded_from_obstacles(self):
    def test_returns_buffer_polygon(self):
class TestLineIntersectsObstacles:
    def test_none_tree_returns_false(self):
    def test_obstacle_intersection_detected(self):
class TestStringPullCore:
    def test_straight_path_collapses(self):
    def test_zigzag_reduced(self):
    def test_preserves_start_and_end(self):
    def test_long_path_completes(self):
    def test_path_of_two_returns_unchanged(self):
    def test_obstacle_keeps_intermediate_nodes(self):
class TestShortcutMetadata:
    def test_segment_count(self):
    def test_required_keys(self):
    def test_graph_edge_not_shortcut(self):
    def test_non_graph_edge_is_shortcut(self):
class TestAstarMaritimeSmoothE2E:
    def test_compute_route_returns_linestring(self):
    def test_metrics_include_sp_fields(self):
    def test_pass_used_is_pass3(self):
    def test_smoothed_fewer_or_equal_nodes(self):
    def test_shortcut_metadata_populated(self):
class TestDetailedRouteIntegration:
    def test_base_route_dispatches_to_smooth(self):
    def test_detailed_route_includes_shortcut_metadata(self):
    def test_pipeline_with_fillet_smoothing(self):
```

## `tests/core/test_weights.py`
```python
@pytest.fixture
def mock_factory():
@pytest.fixture
def weights_instance(mock_factory):
@pytest.fixture
def sample_edges_gdf():
class TestBaseWeightsInit:
    @pytest.mark.unit
    def test_init_defaults_are_loaded(self, weights_instance):
    @pytest.mark.unit
    def test_init_raises_deep_water_bonus_lte_1(self, mock_factory):
    @pytest.mark.unit
    def test_init_raises_anchorage_bonus_lte_1(self, mock_factory):
    @pytest.mark.unit
    def test_load_config_builtin_default_returns_dict(self, weights_instance):
    @pytest.mark.unit
    def test_load_config_invalid_path_returns_empty_dict(self, weights_instance):
    @pytest.mark.unit
    def test_get_static_layers_from_config_returns_list(self, weights_instance):
    @pytest.mark.unit
    def test_default_static_layers_fallback(self, mock_factory):
class TestApplyTierWeight:
    def _neutral_values(self, w: Weights):
    @pytest.mark.unit
    def test_blocking_uses_max_aggregation(self, weights_instance):
    @pytest.mark.unit
    def test_blocking_with_higher_value_updates(self, weights_instance):
    @pytest.mark.unit
    def test_penalty_uses_max_aggregation(self, weights_instance):
    @pytest.mark.unit
    def test_bonus_uses_max_aggregation(self, weights_instance):
    @pytest.mark.unit
    def test_bonus_clamps_to_max_1(self, weights_instance):
    @pytest.mark.unit
    def test_tracking_dict_updated_for_blocking(self, weights_instance):
    @pytest.mark.unit
    def test_tracking_dict_updated_for_penalty(self, weights_instance):
    @pytest.mark.unit
    def test_tracking_dict_updated_for_bonus(self, weights_instance):
    @pytest.mark.unit
    def test_no_tracking_dict_works(self, weights_instance):
class TestApplyStaticWeightsGdf:
    @pytest.mark.unit
    def test_returns_geodataframe(self, weights_instance, sample_edges_gdf):
    @pytest.mark.unit
    def test_weight_columns_initialized_neutral(self, weights_instance, sample_edges_gdf):
    @pytest.mark.unit
    def test_no_features_leaves_neutral_weights(
    @pytest.mark.unit
    def test_dangerous_feature_raises_blocking(
    @pytest.mark.unit
    def test_non_overlapping_feature_leaves_other_edge_neutral(
    @pytest.mark.unit
    def test_usage_band_filtering_applied(
    @pytest.mark.unit
    def test_lndare_with_polygon_land_area_layer(
    @pytest.mark.unit
    def test_lndare_with_non_intersecting_polygon(
    @pytest.mark.unit
    def test_informational_layer_skipped(
    @pytest.mark.unit
    def test_custom_static_layers_used(
    @pytest.mark.unit
    def test_id_is_index_name_not_column(self, weights_instance, sample_edges_gdf):
class TestEnrichEdgesWithFeaturesGdf:
    @pytest.mark.unit
    def test_raises_if_both_modes(self, weights_instance, sample_edges_gdf):
    @pytest.mark.unit
    def test_raises_if_neither_mode(self, weights_instance):
    @pytest.mark.unit
    def test_raises_path_mode_missing_enc_data_path(self, weights_instance):
    @pytest.mark.unit
    def test_gdf_mode_returns_geodataframe(self, weights_instance, sample_edges_gdf):
    @pytest.mark.unit
    def test_gdf_mode_initializes_weight_columns(
    @pytest.mark.unit
    def test_gdf_mode_no_id_column(self, weights_instance, sample_edges_gdf):
    @pytest.mark.unit
    def test_empty_factory_leaves_ft_columns_absent(
    @pytest.mark.unit
    def test_factory_get_layer_called_for_feature_layers(
    @pytest.mark.unit
    def test_with_depth_data_populates_ft_depth(
    @pytest.mark.unit
    def test_include_sources_adds_ft_depth_sources(
    @pytest.mark.unit
    def test_ft_orient_column_has_float_dtype(
        def _feature_loader(layer_name):
    @pytest.mark.unit
    def test_ft_orient_float_dtype_when_empty(
class TestStaticWeightsVectorizedPrecision:
    @pytest.fixture
    def calculator(self):
    @pytest.fixture
    def edges_2d(self):
    @pytest.fixture
    def dangerous_classification(self):
    @pytest.mark.unit
    def test_3d_polygon_features_intersect_2d_edges(
    @pytest.mark.unit
    def test_per_feature_buffer_deg_matches_postgis(self, calculator):
    @pytest.mark.unit
    def test_non_contiguous_index_correct_recovery(
    @pytest.mark.unit
    def test_point_buffer_count_reasonable(
    @pytest.mark.unit
    def test_point_not_on_edge_bbox_still_blocks(
class TestBufferMethodResolution:
    @pytest.fixture
    def calculator(self):
    @pytest.fixture
    def dangerous_classification_500m(self):
    @pytest.fixture
    def nearby_edge(self):
    @pytest.mark.unit
    def test_resolve_method_fast_for_line_only(self):
    @pytest.mark.unit
    def test_resolve_method_fine_for_point(self):
    @pytest.mark.unit
    def test_resolve_method_fine_for_area(self):
    @pytest.mark.unit
    def test_resolve_method_explicit_fast_passthrough(self):
    @pytest.mark.unit
    def test_resolve_method_explicit_fine_passthrough(self):
    @pytest.mark.unit
    def test_resolve_method_fallback_line_geometry(self):
    @pytest.mark.unit
    def test_resolve_method_fallback_point_geometry(self):
    @pytest.mark.unit
    @pytest.mark.parametrize('method', ['fast', 'fine', 'auto'])
    def test_buffer_method_blocks_nearby_point(
    @pytest.mark.unit
    def test_fast_fine_diverge_for_point_at_boundary(self, calculator, dangerous_classification_500m):
    @pytest.mark.unit
    def test_fast_fine_agree_for_line_feature(self, calculator, dangerous_classification_500m):
class TestInformationalSkipPreLoad:
    @pytest.fixture
    def mock_factory(self):
    @pytest.fixture
    def weights_instance(self, mock_factory):
    @pytest.fixture
    def sample_edges(self):
    @pytest.mark.unit
    @pytest.mark.parametrize('layer', ['lights', 'airare', 'buisgl'])
    def test_informational_layer_not_loaded(self, weights_instance, sample_edges, mock_factory, layer):
    @pytest.mark.unit
    def test_non_informational_layer_is_loaded(self, weights_instance, sample_edges, mock_factory):
    @pytest.mark.unit
    def test_buffer_method_accepted_in_gdf_backend(self, weights_instance, sample_edges, mock_factory):
class TestWeightCalculatorValidation:
    @pytest.fixture
    def default_vessel(self):
    @pytest.mark.unit
    def test_validate_vessel_params_defaults(self, default_vessel):
    @pytest.mark.unit
    def test_validate_vessel_params_override(self, default_vessel):
    @pytest.mark.unit
    def test_validate_vessel_params_negative_draft(self, default_vessel):
    @pytest.mark.unit
    def test_validate_vessel_params_zero_height(self, default_vessel):
    @pytest.mark.unit
    def test_validate_env_conditions_defaults(self):
    @pytest.mark.unit
    def test_validate_env_conditions_invalid_time(self):
    @pytest.mark.unit
    def test_validate_env_conditions_negative_weather(self):
class TestDynamicWeightsGdf:
    @pytest.fixture
    def weights_no_smooth(self, weights_instance):
    @pytest.fixture
    def vessel_params(self):
    @pytest.fixture
    def edges_with_depth(self):
    @pytest.mark.unit
    def test_tier1_blocking_grounding(self, weights_no_smooth, edges_with_depth, vessel_params):
    @pytest.mark.unit
    def test_tier2_penalty_bands(self, weights_no_smooth, edges_with_depth, vessel_params):
    @pytest.mark.unit
    def test_tier3_deep_water_bonus(self, weights_no_smooth, edges_with_depth, vessel_params):
    @pytest.mark.unit
    def test_no_depth_penalized(self, weights_no_smooth, edges_with_depth, vessel_params):
    @pytest.mark.unit
    def test_adjusted_weight_formula(self, weights_no_smooth, edges_with_depth, vessel_params):
    @pytest.mark.unit
    def test_penalty_cap_enforced(self, weights_no_smooth, vessel_params):
    @pytest.mark.unit
    def test_missing_columns_handled(self, weights_no_smooth, vessel_params):
    @pytest.mark.unit
    def test_wt_dir_incorporated(self, weights_no_smooth, vessel_params):
    @pytest.mark.unit
    def test_wt_dir_neutral_is_2(self, weights_no_smooth, vessel_params):
class TestDynamicWeightsSmoothGdf:
    @pytest.fixture
    def weights_smooth(self, weights_instance):
    @pytest.fixture
    def vessel_params(self):
    @pytest.fixture
    def edges_varied(self):
    @pytest.mark.unit
    def test_smooth_runs_without_error(self, weights_smooth, edges_varied, vessel_params):
    @pytest.mark.unit
    def test_smooth_bonus_range(self, weights_smooth, edges_varied, vessel_params):
    @pytest.mark.unit
    def test_smooth_penalty_range(self, weights_smooth, edges_varied, vessel_params):
    @pytest.mark.unit
    def test_smooth_penalty_cap(self, weights_smooth, vessel_params):
    @pytest.mark.unit
    def test_smooth_bonus_floor(self, weights_smooth, vessel_params):
    @pytest.mark.unit
    def test_smooth_dynamic_columns_populated(self, weights_smooth, edges_varied, vessel_params):
    @pytest.mark.unit
    def test_smooth_scores_stored(self, weights_smooth, edges_varied, vessel_params):
    @pytest.mark.unit
    def test_smooth_deep_fairway_preferred(self, weights_smooth, vessel_params):
    @pytest.mark.unit
    def test_smooth_wt_dir_incorporated(self, weights_smooth, vessel_params):
class TestDynamicWeightsGpkgDispatcher:
    @pytest.mark.unit
    def test_invalid_mode_raises(self, weights_instance):
    @pytest.mark.unit
    def test_mem_mode_file_not_found(self, weights_instance):
    @pytest.mark.unit
    def test_sql_mode_file_not_found(self, weights_instance):
class TestZonePenalties:
    @pytest.mark.unit
    def test_apply_zone_penalties_gdf_maps_distances(self, weights_instance):
    @pytest.mark.unit
    def test_apply_zone_penalties_gdf_no_column(self, weights_instance):
    @pytest.mark.unit
    def test_compliance_zone_none_fallback_uses_wt_zone_penalty(self, weights_instance):
    @pytest.mark.unit
    def test_compliance_zone_all_ones_no_zone_contribution(self, weights_instance):
    @pytest.mark.unit
    def test_compliance_zone_per_zone_selective(self, weights_instance):
    @pytest.mark.unit
    def test_compliance_zone_clamped_to_min_one(self, weights_instance):
    @pytest.mark.unit
    def test_compliance_zone_scalar_broadcast(self, weights_instance):
class TestStaticSourcesTupleFormat:
    @pytest.mark.unit
    def test_sources_stores_tuple_format(self, weights_instance, sample_edges_gdf, mock_factory):
    @pytest.mark.unit
    def test_sources_n_counts_feature_intersections(
    @pytest.mark.unit
    def test_lndare_n_is_always_one(self, weights_instance, sample_edges_gdf, mock_factory):
@pytest.fixture
def weights_open_instance(mock_factory):
class TestWeightsOpenStaticGdf:
    @pytest.mark.unit
    def test_aggregated_columns_match_weights(
    @pytest.mark.unit
    def test_aggregated_columns_match_with_lndare(
    @pytest.mark.unit
    def test_wt_static_sources_not_in_output(
    @pytest.mark.unit
    def test_aggregated_columns_match_with_dangerous_layer(
    @pytest.mark.unit
    def test_blocking_tier_flat_column_populated(
    @pytest.mark.unit
    def test_postgis_signature_has_buffer_zone_params(self):
    @pytest.mark.unit
    def test_weights_postgis_signature_has_grid_params(self):
    @pytest.mark.unit
    def test_gpkg_signature_has_missing_params(self):
class TestWeightsOpenFlatColumns:
    @pytest.mark.unit
    def test_flat_columns_created_for_layers(
    @pytest.mark.unit
    def test_flat_columns_have_correct_values(
    @pytest.mark.unit
    def test_unaffected_edges_have_neutral_values(
    @pytest.mark.unit
    def test_lndare_flat_columns(
    @pytest.mark.unit
    def test_multiple_layers_all_get_flat_columns(
    @pytest.mark.unit
    def test_flat_column_n_is_integer_dtype(
class TestWeightsOpenInformationalSkip:
    @pytest.mark.unit
    @pytest.mark.parametrize('layer', ['lights', 'airare', 'buisgl'])
    def test_informational_layer_not_loaded(
    @pytest.mark.unit
    def test_informational_layer_flat_column_stays_neutral(
@pytest.fixture
def dynamic_edges_gdf():
@pytest.fixture
def dynamic_edges_with_tracking():
class TestWeightsOpenDynamicGdf:
    @pytest.mark.unit
    def test_matching_columns_match_parent(
    @pytest.mark.unit
    def test_individual_tracking_columns_exist(
    @pytest.mark.unit
    def test_deep_water_tracking(
    @pytest.mark.unit
    def test_clearance_tracking_non_neutral(
    @pytest.mark.unit
    def test_hazard_tracking_non_neutral(
    @pytest.mark.unit
    def test_anchorage_tracking_non_neutral(
class TestWeightsOpenSmoothGdf:
    @pytest.fixture
    def weights_open_smooth(self, weights_open_instance):
    @pytest.fixture
    def weights_smooth_ref(self, weights_instance):
    @pytest.fixture
    def edges_varied(self):
    @pytest.mark.unit
    def test_smooth_runs_without_error(self, weights_open_smooth, edges_varied):
    @pytest.mark.unit
    def test_smooth_tracking_columns_present(self, weights_open_smooth, edges_varied):
    @pytest.mark.unit
    def test_smooth_parity_with_weights(
class TestPostgisTableManagerInit:
    @pytest.mark.unit
    def test_valid_memory_params(self):
    @pytest.mark.unit
    def test_invalid_memory_param_raises(self):
    @pytest.mark.unit
    def test_default_memory_params(self):
    @pytest.mark.unit
    def test_temp_name_derived_from_table(self):
class TestPostgisTableManagerCreateDrop:
    @pytest.mark.unit
    def test_create_emits_correct_sql(self):
    @pytest.mark.unit
    def test_create_adds_unique_index_when_no_pk(self):
    @pytest.mark.unit
    def test_create_skips_index_when_pk_inline(self):
    @pytest.mark.unit
    def test_drop_emits_sql(self):
    @pytest.mark.unit
    def test_drop_idempotent(self):
class TestPostgisTableManagerAddColumns:
    @pytest.mark.unit
    def test_add_columns_emits_alter_table(self):
class TestPostgisTableManagerUpsert:
    @pytest.mark.unit
    def test_upsert_from_select_returns_rowcount(self):
class TestPostgisTableManagerBulkUpdate:
    @pytest.mark.unit
    def test_bulk_update_generates_correct_sql(self):
    @pytest.mark.unit
    def test_bulk_update_with_source_expr(self):
class TestPostgisTableManagerShouldUseCtas:
    @pytest.mark.unit
    def test_above_threshold_returns_true(self):
    @pytest.mark.unit
    def test_below_threshold_returns_false(self):
    @pytest.mark.unit
    def test_zero_main_count_returns_false(self):
    @pytest.mark.unit
    def test_null_main_count_returns_false(self):
class TestPostgisTableManagerParseQualified:
    @pytest.mark.unit
    def test_parse_schema_table(self):
    @pytest.mark.unit
    def test_parse_unqualified_defaults_to_public(self):
class TestSanitizeForName:
    @pytest.mark.unit
    def test_strips_quotes_and_dots(self):
    @pytest.mark.unit
    def test_removes_special_chars(self):
    @pytest.mark.unit
    def test_deterministic(self):
```

## `tests/core__real_data/conftest.py`
```python
def _load_test_config() -> dict:
def _resolve_path(raw: str) -> Path:
@pytest.fixture(scope="session")
def gpkg_source_path() -> Path:
@pytest.fixture(scope="session")
def gpkg_directed_path() -> Path:
@pytest.fixture(scope="session")
def postgis_db_params() -> dict:
@pytest.fixture(scope="session")
def postgis_schema() -> str:
@pytest.fixture(scope="session")
def postgis_table_prefix() -> str:
@pytest.fixture(scope="session")
def base_graph_mock():
@pytest.fixture(scope="session")
def base_graph_postgis(postgis_db_params, postgis_graph_schema):
@pytest.fixture(scope="session")
def keep_test_output() -> bool:
@pytest.fixture(scope="session")
def convert_output_dir():
@pytest.fixture(scope="session")
def enc_gpkg_path() -> Path:
@pytest.fixture(scope="session")
def enc_names(gpkg_source_path, enc_gpkg_path) -> list:
@pytest.fixture(scope="session")
def postgis_enc_schema() -> str:
@pytest.fixture(scope="session")
def postgis_graph_schema() -> str:
@pytest.fixture(scope="session")
def postgis_undirected_graph_name() -> str:
@pytest.fixture(scope="session")
def enrich_output_dir() -> Path:
@pytest.fixture(scope="session")
def postgis_graph_name() -> str:
```

## `tests/core__real_data/deep_test_s57_workflow.py`
```python
@dataclass
class TestConfig:
    def __post_init__(self):
@dataclass 
class ComparisonResult:
class S57DeepTester:
    def __init__(self, config: TestConfig):
    def _setup_test_environment(self):
    def _cleanup_existing_outputs(self):
            extension = 'sqlite' if format_name == 'spatialite' else format_name
    def _test_postgis_connectivity(self):
    def _get_engine(self, format_name: str, data_source: Optional[str] = None):
    def _cleanup_test_environment(self):
    def run_comprehensive_test(self) -> Dict[str, Any]:
    def analyze_update_readiness(self) -> pd.DataFrame:
    def _extract_dsid_info_from_directory(self, directory: Path, dir_label: str) -> pd.DataFrame:
    def _extract_single_file_dsid(self, s57_file: Path) -> Optional[Dict[str, Any]]:
    def _test_initial_imports(self):
    def _select_test_dataset(self) -> List[Path]:
    def _test_format_import(self, format_name: str, test_encs: List[Path]) -> Dict[str, Any]:
    def _test_postgis_import(self, test_encs: List[Path]) -> Dict[str, Any]:
    def _test_file_format_import(self, format_name: str, test_encs: List[Path]) -> Dict[str, Any]:
        extension = 'sqlite' if format_name == 'spatialite' else format_name
    def _analyze_import_completeness(self, format_name: str, data_source, layer_names: List[str], engine=None) -> Dict[str, Any]:
    def _analyze_postgis_layer_metadata(self, schema_name: str, layer_name: str, engine) -> tuple:
    def _analyze_file_layer_metadata(self, file_path: str, layer_name: str, format_name: str) -> tuple:
    def _test_update_workflows(self):
    def _test_postgis_updates(self):
    def _test_file_based_updates(self, format_name: str):
    def _run_file_update_test(self, format_name: str, target_file: Path, update_type: str):
    def _extract_and_compare_data(self):
    def _extract_format_data(self, format_name: str) -> Dict[str, Dict]:
    def _extract_postgis_metadata(self, result: Dict) -> Dict[str, Dict]:
    def _extract_file_metadata(self, result: Dict) -> Dict[str, Dict]:
    def _get_ogr_field_value(self, feature, field_name: str) -> Optional[str]:
    def _compare_dsid_versions(self, data_root_df: pd.DataFrame, update_root_df: pd.DataFrame) -> pd.DataFrame:
    def _compare_versions(self, data_ed: Optional[int], data_up: Optional[int], 
    def _compare_datasets(self, format_a: str, data_a: Dict[str, Dict],
    def _compare_layer_data_old_removed(self, layer_name: str, gdf_a, gdf_b,
    def _compare_datasets_multilevel(self, format_a: str, data_a: Dict[str, Dict],
    def _level1_comparison(self, format_a: str, data_a: Dict[str, Dict],
    def _save_level1_report(self, format_pair: str, layer_comparison: Dict, missing_in_a: set, missing_in_b: set):
    def _level2_comparison(self, format_a: str, data_a: Dict[str, Dict],
    def _save_level2_report(self, format_pair: str, column_comparison: Dict):
    def _level3_comparison(self, format_a: str, data_a: Dict[str, Dict],
    def _save_level3_layer_metadata_report(self, format_pair: str, layer_name: str,
    def _save_update_readiness_report(self, update_analysis: pd.DataFrame):
    def _validate_property_completeness(self, import_results: Dict[str, Any]) -> None:
    def _verify_missing_properties(self, format_name: str, missing_props: set, data_source: str) -> Tuple[set, set]:
    def _generate_comprehensive_report(self) -> Dict[str, Any]:
    def _generate_recommendations(self) -> List[str]:
    def _calculate_performance_metrics(self) -> Dict[str, Any]:
    def _print_summary_report(self, report: Dict[str, Any]):
def load_postgis_credentials(args: argparse.Namespace) -> Optional[Dict[str, str]]:
def main():
```

## `tests/core__real_data/real_test_s57_converter.py`
```python
def setup():
def test_1_initialization_errors():
def test_2_file_and_layer_discovery():
def test_3_convert_by_enc():
def test_4_convert_by_layer():
def main():
```

## `tests/core__real_data/test_bearing_cross_backend.py`
```python
def extract_edge_coordinates(geom_values) -> tuple:
def calculate_bearing_gdf(edges_gdf: gpd.GeoDataFrame) -> gpd.GeoDataFrame:
def _open_spatialite_gpkg(gpkg_path: Path) -> tuple:
def calculate_bearing_sql(gpkg_path: Path) -> pd.DataFrame:
def calculate_bearing_postgis(
def calculate_dir_diff_gdf(edges_gdf: gpd.GeoDataFrame) -> gpd.GeoDataFrame:
def calculate_dir_diff_sql(gpkg_path: Path) -> pd.DataFrame:
def calculate_dir_diff_postgis(
def assign_dir_band_gdf(edges_gdf: gpd.GeoDataFrame) -> gpd.GeoDataFrame:
def compare_results(
def log_problematic_edges(
@pytest.fixture(scope="session")
def test_edge_ids() -> list | None:
@pytest.fixture(scope="session")
def edges_base(gpkg_directed_path: Path, test_edge_ids: list | None) -> gpd.GeoDataFrame:
@pytest.fixture(scope="session")
def postgis_engine(postgis_db_params: dict):
@pytest.fixture(scope="session")
def postgis_edges(postgis_engine, postgis_graph_name: str, postgis_graph_schema: str, test_edge_ids: list | None) -> pd.DataFrame:
@pytest.fixture(scope="session")
def bearing_output_dir(keep_test_output: bool) -> Path:
@pytest.mark.integration
class TestBearingGDFBackend:
    def test_calculate_dir_edge_fwd(self, edges_base: gpd.GeoDataFrame):
    def test_calculate_dir_diff(self, edges_base: gpd.GeoDataFrame):
    def test_assign_dir_band(self, edges_base: gpd.GeoDataFrame):
@pytest.mark.integration
class TestBearingSQLBackend:
    def test_calculate_dir_edge_fwd(self, gpkg_directed_path: Path):
    def test_calculate_dir_diff(self, gpkg_directed_path: Path):
@pytest.mark.integration
class TestBearingPostGISBackend:
    def test_calculate_dir_edge_fwd(self, postgis_engine, postgis_graph_name: str, postgis_graph_schema: str):
    def test_calculate_dir_diff(self, postgis_engine, postgis_graph_name: str, postgis_graph_schema: str):
@pytest.mark.integration
class TestBackendConsistency:
    def test_gdf_vs_sql_dir_edge_fwd(
    def test_gdf_vs_sql_dir_diff(
    def test_gdf_vs_postgis_dir_edge_fwd(
    def test_gdf_vs_postgis_dir_diff(
    def test_report_problematic_edges(
```

## `tests/core__real_data/test_buffer_geometry_utils.py`
```python
@pytest.fixture(scope="session", autouse=True)
def _reset_gpkg_cache():
def _load_gpkg_data(layer_name: str) -> dict:
@pytest.fixture(scope="module")
def postgis_engine():
@pytest.fixture(scope="module", autouse=True)
def table_accumulator(postgis_engine):
            def fmt(cnt, t):
def _count_gdf(
def _open_spatialite(graph_gpkg: Path) -> sqlite3.Connection | None:
def _count_sql(
def _count_postgis(
def _export_buffers_to_gpkg(export_dir: Path) -> None:
def compare_graph_to_geometry(
def assert_backends_agree(
class TestBufferGeometryUtils:
    @pytest.mark.integration
    @pytest.mark.parametrize("layer_name", LAYERS)
    @pytest.mark.parametrize("strategy", STRATEGIES)
    def test_buffer_strategy(
```

## `tests/core__real_data/test_buffer_land_geometry_utils.py`
```python
@pytest.fixture(scope="session", autouse=True)
def _reset_land_cache():
def _build_buffer(edges_gdf: gpd.GeoDataFrame):
def _build_land_geom_gdf(edges_gdf: gpd.GeoDataFrame):
def _build_land_geom_postgis(edges_gdf: gpd.GeoDataFrame, engine):
def _vertex_count(geom) -> int:
def _count_gdf(
def _count_sql(
def _count_postgis(
def compare_land_to_graph(
def assert_backends_agree(
@pytest.fixture(scope="module")
def postgis_engine():
@pytest.fixture(scope="module", autouse=True)
def table_accumulator(postgis_engine):
        def fmt(cnt, t):
def _export_land_to_gpkg(export_dir: Path) -> None:
class TestBufferLandGeometryUtils:
    @pytest.mark.integration
    @pytest.mark.parametrize("strategy", STRATEGIES)
    def test_land_intersection(
def _build_rings_gdf(land_geom, strategy: str) -> list[dict]:
def _build_rings_postgis_cte(engine, land_geom, strategy: str) -> str | None:
def _count_ring_gdf(
def _count_ring_sql(
def _count_ring_postgis_wkb(
def _count_ring_postgis_cte(
def compare_ring_to_graph(
def _export_rings_to_gpkg(export_dir: Path) -> None:
@pytest.fixture(scope="module", autouse=True)
def ring_table_accumulator(postgis_engine):
            def fmt(cnt, t):
class TestBufferRingZonesGeometryUtils:
    @pytest.mark.integration
    @pytest.mark.parametrize("distance_nm", RING_DISTANCES)
    @pytest.mark.parametrize("strategy", STRATEGIES)
    def test_ring_zones(
```

## `tests/core__real_data/test_buffer_methods.py`
```python
class BufferMethod:
    def __init__(
    def __repr__(self) -> str:
def _load_gpkg_data(layer_name: str) -> dict:
@pytest.fixture(scope="module")
def postgis_engine():
@pytest.fixture(scope="module", autouse=True)
def table_accumulator(postgis_engine):
            def fmt(cnt, t):
def _compute_buffered_gdf(
def _count_gdf(
def _count_sql(
def _count_postgis(
def _export_buffers_to_gpkg(export_dir: Path) -> None:
def _query_postgis_count(engine, sql: str) -> int | None:
def _query_gpkg_count(gpkg: Path, layer: str) -> int | None:
def _print_verification(
class TestBufferMethods:
    @pytest.mark.integration
    @pytest.mark.parametrize("layer_name", LAYERS)
    @pytest.mark.parametrize("method", METHODS, ids=lambda m: m.name)
    def test_point_features(self, layer_name, method, postgis_engine, table_accumulator):
```

## `tests/core__real_data/test_convert_to_directed_real.py`
```python
def _spatialite_available() -> bool:
def _drop_postgis_test_tables(base_graph, target_prefix: str, schema: str) -> None:
@pytest.mark.integration
@pytest.mark.slow
class TestConvertToDirectedGpkg:
    @pytest.fixture(scope="class")
    def gpkg_mem_result(self, base_graph_mock, gpkg_source_path, convert_output_dir, keep_test_output):
    @pytest.fixture(scope="class")
    def gpkg_sql_result(self, base_graph_mock, gpkg_source_path, convert_output_dir, keep_test_output):
    def test_mem_mode_doubles_edge_count(self, gpkg_mem_result):
    def test_mem_mode_id_column(self, gpkg_mem_result):
    def test_mem_mode_source_target_swap(self, gpkg_mem_result):
    def test_mem_mode_geometry_reversed(self, gpkg_mem_result):
    def test_sql_mode_doubles_edge_count(self, gpkg_sql_result):
    def test_sql_mode_id_column(self, gpkg_sql_result):
    def test_sql_mode_source_target_swap(self, gpkg_sql_result):
    def test_sql_mode_geometry_reversed(self, gpkg_sql_result):
    def test_sql_mem_mode_structural_equivalence(self, gpkg_mem_result, gpkg_sql_result):
    def test_directed_graph_loadable_gpkg(self, base_graph_mock, gpkg_mem_result):
@pytest.mark.integration
@pytest.mark.slow
class TestConvertToDirectedPostGIS:
    @pytest.fixture(scope="class")
    def postgis_result(self, base_graph_postgis, postgis_table_prefix, postgis_graph_schema, keep_test_output):
    def test_postgis_doubles_edge_count(self, postgis_result):
    def test_postgis_id_column(self, postgis_result, base_graph_postgis, postgis_graph_schema):
    def test_postgis_source_target_swap(self, postgis_result, base_graph_postgis, postgis_graph_schema):
    def test_postgis_geometry_reversed(self, postgis_result, base_graph_postgis, postgis_graph_schema):
    def test_directed_graph_loadable_postgis(self, postgis_result, base_graph_postgis):
```

## `tests/core__real_data/test_enc_factory.py`
```python
@pytest.fixture(scope="module")
def test_environment():
def _configure_test_layers(gpkg_path):
def _discover_available_layers(gpkg_path):
@pytest.mark.integration
@pytest.mark.slow
def test_unanimous_output_across_formats(test_environment):
def _test_single_layer(layer_name, factory_pg, factory_gpkg, factory_sqlite, test_results, all_layers):
def _report_test_results(test_results):
def _compare_file_formats(gdf_gpkg, gdf_sqlite, gdf_pg, layer_name=None, all_layers=None):
def _normalize_dtypes(gdf):
                def safe_to_string(x):
def _log_mismatch_details(gdf_gpkg, gdf_sqlite, gdf_pg, error, layer_name=None):
```

## `tests/core__real_data/test_enrich_features_cross_backend.py`
```python
def _count_non_null(df: pd.DataFrame, col: str) -> int:
def _within_tolerance(a: int, b: int, pct: float = TOLERANCE) -> bool:
def _compare_counts(df_a: pd.DataFrame, df_b: pd.DataFrame, label_a: str, label_b: str) -> None:
def _compare_nullability(df_a: pd.DataFrame, df_b: pd.DataFrame, label_a: str, label_b: str) -> None:
def _compare_values(df_a: pd.DataFrame, df_b: pd.DataFrame, label_a: str, label_b: str) -> None:
def _spatialite_available() -> bool:
@pytest.fixture(scope="module")
def weights_instance():
@pytest.fixture(scope="module")
def directed_base_gpkg(base_graph_mock, gpkg_source_path, enrich_output_dir, keep_test_output):
@pytest.fixture(scope="module")
def directed_gdf_gpkg(directed_base_gpkg, enrich_output_dir, keep_test_output):
@pytest.fixture(scope="module")
def directed_sql_gpkg(directed_base_gpkg, enrich_output_dir, keep_test_output):
@pytest.fixture(scope="module")
def enriched_gdf_df(weights_instance, directed_gdf_gpkg, enc_gpkg_path, enc_names):
@pytest.fixture(scope="module")
def enriched_sql_df(weights_instance, directed_sql_gpkg, enc_gpkg_path, enc_names):
@pytest.fixture(scope="module")
def enriched_postgis_df(
@pytest.mark.integration
class TestColumnExistence:
    def test_columns_gdf(self, enriched_gdf_df):
    def test_columns_sql(self, enriched_sql_df):
    def test_columns_postgis(self, enriched_postgis_df):
@pytest.mark.integration
class TestFeatureCounts:
    def test_gdf_vs_sql(self, enriched_gdf_df, enriched_sql_df):
    def test_gdf_vs_postgis(self, enriched_gdf_df, enriched_postgis_df):
    def test_sql_vs_postgis(self, enriched_sql_df, enriched_postgis_df):
@pytest.mark.integration
class TestSourcesNullability:
    def test_gdf_vs_sql(self, enriched_gdf_df, enriched_sql_df):
    def test_gdf_vs_postgis(self, enriched_gdf_df, enriched_postgis_df):
    def test_sql_vs_postgis(self, enriched_sql_df, enriched_postgis_df):
@pytest.mark.integration
class TestValueAlignment:
    def test_gdf_vs_sql(self, enriched_gdf_df, enriched_sql_df):
    def test_gdf_vs_postgis(self, enriched_gdf_df, enriched_postgis_df):
    def test_sql_vs_postgis(self, enriched_sql_df, enriched_postgis_df):
@pytest.mark.integration
class TestSummaryReport:
    def test_print_comparison_table(self, enriched_gdf_df, enriched_sql_df, request):
```

## `tests/core__real_data/test_static_weights_cross_backend.py`
```python
def _count_modified(df: pd.DataFrame, col: str, neutral: float) -> int:
def _within_tolerance(a: int, b: int, pct: float = TOLERANCE) -> bool:
def _compare_static_counts(
def _compare_static_values(
def _compare_summaries(
def _spatialite_available() -> bool:
def _normalize_summary(raw: dict) -> dict:
@pytest.fixture(scope="module")
def static_output_dir():
@pytest.fixture(scope="module")
def weights_instance(enc_gpkg_path):
@pytest.fixture(scope="module")
def directed_base_gpkg(base_graph_mock, gpkg_source_path, static_output_dir, keep_test_output):
@pytest.fixture(scope="module")
def directed_gdf_gpkg(directed_base_gpkg, static_output_dir, keep_test_output):
@pytest.fixture(scope="module")
def directed_sql_gpkg(directed_base_gpkg, static_output_dir, keep_test_output):
@pytest.fixture(scope="module")
def weighted_gdf_result(weights_instance, directed_gdf_gpkg, enc_gpkg_path, enc_names):
@pytest.fixture(scope="module")
def weighted_sql_result(weights_instance, directed_sql_gpkg, enc_gpkg_path, enc_names):
@pytest.fixture(scope="module")
def weighted_postgis_result(
@pytest.fixture(scope="module")
def weighted_gdf_df(weighted_gdf_result):
@pytest.fixture(scope="module")
def weighted_gdf_summary(weighted_gdf_result):
@pytest.fixture(scope="module")
def weighted_sql_df(weighted_sql_result):
@pytest.fixture(scope="module")
def weighted_sql_summary(weighted_sql_result):
@pytest.fixture(scope="module")
def weighted_postgis_df(weighted_postgis_result):
@pytest.fixture(scope="module")
def weighted_postgis_summary(weighted_postgis_result):
@pytest.mark.integration
class TestColumnExistence:
    def test_columns_gdf(self, weighted_gdf_df):
    def test_columns_sql(self, weighted_sql_df):
    def test_columns_postgis(self, weighted_postgis_df):
@pytest.mark.integration
class TestWeightDefaults:
    @pytest.mark.parametrize("col,neutral", list(NEUTRAL_VALUES.items()))
    def test_defaults_gdf(self, weighted_gdf_df, col, neutral):
    @pytest.mark.parametrize("col,neutral", list(NEUTRAL_VALUES.items()))
    def test_defaults_sql(self, weighted_sql_df, col, neutral):
    @pytest.mark.parametrize("col,neutral", list(NEUTRAL_VALUES.items()))
    def test_defaults_postgis(self, weighted_postgis_df, col, neutral):
@pytest.mark.integration
class TestAggregateCounts:
    def test_gdf_vs_sql(self, weighted_gdf_summary, weighted_sql_summary):
    def test_gdf_vs_postgis(self, weighted_gdf_summary, weighted_postgis_summary):
    def test_sql_vs_postgis(self, weighted_sql_summary, weighted_postgis_summary):
@pytest.mark.integration
class TestWeightDistribution:
    def test_gdf_vs_sql(self, weighted_gdf_df, weighted_sql_df):
    def test_gdf_vs_postgis(self, weighted_gdf_df, weighted_postgis_df):
    def test_sql_vs_postgis(self, weighted_sql_df, weighted_postgis_df):
@pytest.mark.integration
class TestPerEdgeWeightValues:
    def test_sql_vs_postgis(self, weighted_sql_df, weighted_postgis_df):
@pytest.mark.integration
class TestSummaryReport:
    def test_print_comparison_table(
@pytest.mark.integration
class TestSourcesTupleFormat:
    def test_all_leaf_values_are_tuples(self, weighted_gdf_df):
    def test_lndare_n_is_one(self, weighted_gdf_df):
@pytest.mark.integration
class TestAggregationUnchanged:
    def test_blocking_neutral_value_for_open_water(self, weighted_gdf_df):
    def test_penalty_neutral_value_for_open_water(self, weighted_gdf_df):
    def test_aggregation_consistency_with_sources(self, weighted_gdf_df):
```

## `tests/utils/test_bearing.py`
```python
class TestBearingScalar:
    def test_due_north(self):
    def test_due_east(self):
    def test_due_south(self):
    def test_due_west(self):
    def test_default_is_rounded(self):
    def test_northeast(self):
    def test_range_always_0_360(self):
class TestBearingRounding:
    def test_round_produces_integers(self):
    def test_no_round_produces_floats(self):
    def test_gdf_rounding(self):
class TestAngularDifferenceScalar:
    def test_same_angle(self):
    def test_opposite(self):
    def test_wraparound(self):
    def test_wraparound_reverse(self):
    def test_max_is_180(self):
class TestBearingGdf:
    def test_matches_scalar(self):
    def test_vectorized(self):
class TestAngularDifferenceGdf:
    def test_basic(self):
    def test_nan_propagation(self):
class TestBearingSql:
    def test_contains_geomfromgpb(self):
    def test_contains_azimuth(self):
    def test_contains_mod_360(self):
    def test_round_returns_integer(self):
    def test_no_round_returns_float(self):
class TestBearingPostgis:
    def test_contains_geography_cast(self):
    def test_contains_azimuth(self):
    def test_contains_mod_360(self):
    def test_round_returns_integer(self):
    def test_no_round_returns_numeric(self):
class TestAngularDifferenceSql:
    def test_sql_uses_min(self):
    def test_postgis_uses_least(self):
```

## `tests/utils/test_buffer_zones.py`
```python
class TestBuildRingZones:
    @pytest.fixture
    def land_square(self):
    def test_default_distances_returns_three_rings(self, land_square):
    def test_rings_are_non_empty(self, land_square):
    def test_rings_do_not_overlap_with_land(self, land_square):
    def test_rings_are_non_overlapping(self, land_square):
    def test_union_equals_largest_buffer(self, land_square):
    def test_custom_distances(self, land_square):
    def test_unsorted_distances_are_sorted(self, land_square):
    def test_fine_mode_produces_valid_rings(self, land_square):
    def test_none_geometry_raises(self):
    def test_empty_geometry_raises(self):
    def test_multipolygon_land(self):
    def test_simplify_reduces_vertices(self):
    def test_simplify_zero_skips(self, land_square):
    def test_ring_geometries_are_polygonal_not_geometry_collection(self, land_square):
    def test_normalize_ring_geometry_with_geometry_collection(self):
    def test_normalize_ring_geometry_with_single_polygon(self):
    def test_normalize_ring_geometry_with_multipolygon(self):
    def test_normalize_ring_geometry_with_empty_collection(self):
class TestBuildRingZonesPostgis:
    def test_returns_with_clause(self):
    def test_fast_mode_uses_degree_buffer(self):
    def test_fast_mode_uses_apply_buffer_fast_postgis(self):
    def test_fine_mode_uses_geography(self):
    def test_custom_distances(self):
    def test_prefixed_land_table(self):
    def test_simplify_appears_in_sql(self):
    def test_simplify_disabled_with_zero(self):
    def test_custom_simplify_tolerance(self):
class TestBuildRingZoneCasePostgis:
    def test_returns_case_expression(self):
    def test_smallest_zone_first(self):
    def test_custom_edge_geom(self):
```

## `tests/utils/test_s57_classifier.py`
```python
@pytest.fixture
def classifier():
class TestNavClassEnum:
    @pytest.mark.unit
    def test_navclass_enum_values(self):
    @pytest.mark.unit
    def test_navclass_enum_names(self):
    @pytest.mark.unit
    def test_navclass_enum_length(self):
class TestS57ClassifierInitialization:
    @pytest.mark.unit
    def test_classifier_initializes_with_default_database(self):
    @pytest.mark.unit
    def test_classifier_database_contains_common_objects(self):
class TestClassificationRetrieval:
    @pytest.mark.unit
    def test_get_classification_returns_dict(self, classifier):
    @pytest.mark.unit
    def test_get_classification_has_required_fields(self, classifier):
    @pytest.mark.unit
    def test_get_classification_case_insensitive(self, classifier):
    @pytest.mark.unit
    def test_get_classification_unknown_object_returns_none(self, classifier):
    @pytest.mark.unit
    def test_get_nav_class_for_fairway(self, classifier):
    @pytest.mark.unit
    def test_get_nav_class_for_wreck(self, classifier):
    @pytest.mark.unit
    def test_get_nav_class_for_land(self, classifier):
    @pytest.mark.unit
    def test_get_nav_class_for_light(self, classifier):
    @pytest.mark.unit
    def test_get_nav_class_unknown_defaults_to_informational(self, classifier):
class TestTraversability:
    @pytest.mark.unit
    def test_is_traversable_for_fairway(self, classifier):
    @pytest.mark.unit
    def test_is_traversable_for_wreck(self, classifier):
    @pytest.mark.unit
    def test_is_traversable_for_land(self, classifier):
    @pytest.mark.unit
    def test_is_traversable_for_light(self, classifier):
    @pytest.mark.unit
    def test_is_traversable_for_unknown_defaults_true(self, classifier):
    @pytest.mark.unit
    def test_dangerous_objects_are_not_traversable(self, classifier):
class TestCostFactor:
    @pytest.mark.unit
    def test_cost_factor_safe_less_than_one(self, classifier):
    @pytest.mark.unit
    def test_cost_factor_dangerous_is_infinite(self, classifier):
    @pytest.mark.unit
    def test_cost_factor_caution_greater_than_one(self, classifier):
    @pytest.mark.unit
    def test_cost_factor_unknown_is_neutral(self, classifier):
    @pytest.mark.unit
    def test_cost_factor_matches_risk_multiplier(self, classifier):
class TestClassificationDetails:
    @pytest.mark.unit
    def test_fairway_classification_details(self, classifier):
    @pytest.mark.unit
    def test_wreck_classification_details(self, classifier):
    @pytest.mark.unit
    def test_tss_crossing_classification_details(self, classifier):
    @pytest.mark.unit
    def test_light_classification_details(self, classifier):
class TestBoundaryConditions:
    @pytest.mark.unit
    def test_empty_string_classification(self, classifier):
    @pytest.mark.unit
    def test_whitespace_only_acronym(self, classifier):
    @pytest.mark.unit
    def test_very_long_acronym(self, classifier):
    @pytest.mark.unit
    def test_special_characters_in_acronym(self, classifier):
class TestDatabaseIntegrity:
    @pytest.mark.unit
    def test_all_database_entries_have_required_fields(self, classifier):
    @pytest.mark.unit
    def test_all_classifications_are_retrievable(self, classifier):
    @pytest.mark.unit
    def test_dangerous_objects_have_correct_properties(self, classifier):
```

## `tests/utils/test_s57_utils.py`
```python
@pytest.fixture
def s57_utils():
@pytest.mark.unit
def test_get_attributes_df(s57_utils):
@pytest.mark.unit
def test_get_objects_df(s57_utils):
@pytest.mark.unit
def test_get_properties_df(s57_utils):
@pytest.mark.unit
def test_attributes_df_not_empty(s57_utils):
@pytest.mark.unit
def test_objects_df_not_empty(s57_utils):
@pytest.mark.unit
def test_properties_df_not_empty(s57_utils):
```
