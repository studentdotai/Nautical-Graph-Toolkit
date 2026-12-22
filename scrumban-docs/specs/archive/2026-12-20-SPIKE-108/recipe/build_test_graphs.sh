#!/usr/bin/env bash
# Builds the small test graphs in GeoPackage and PostGIS (see recipe.md).
# Run from the project folder in the "nautical" environment. Safe to run again:
# it replaces only its own files and schemas.
set -euo pipefail

recipe="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
config="$recipe/workflow_config.yml"
work="output/test_graphs"
build="$work/build"
graph="fine_graph_test_graph"

[ -f config/test_config.yml ] || { echo "Run this from the project folder" >&2; exit 1; }
export PYTHONUNBUFFERED=1

fail() { echo "Failed; see $1" >&2; exit 1; }
step() { echo; echo "=== $(date +%T) $*"; }

step "Check prerequisites, record protected data, create empty schemas"
python "$recipe/check_recipe.py" prepare

rm -rf "$build"
mkdir -p "$build/charts" "$work/logs" data/test_files data/compare_graphs
# The GeoPackage steps open the chart file for writing, so they get a copy.
cp data/enc_west.gpkg "$build/charts/enc_west.gpkg"

step "Undirected graph: built once, saved to GeoPackage and PostGIS"
python scripts/maritime_graph_postgis_workflow.py --config "$config" --output-dir "$build/graph" \
    --skip-weighting --skip-pathfinding > "$work/logs/graph.log" 2>&1 || fail "$work/logs/graph.log"
[ -f "$build/graph/$graph.gpkg" ] || fail "$work/logs/graph.log"
cp "$build/graph/$graph.gpkg" "data/test_files/$graph.gpkg"

step "Weighted graphs: both backends, both weight classes"
source_file="$PWD/data/test_files/$graph.gpkg"
weigh() {  # backend, weights class, name of the weighted graph, source graph, further options
    local backend="$1" class="$2" target="$3" source="$4"; shift 4
    python scripts/maritime_weights_workflow.py --config "$config" --backend "$backend" \
        --weights-class "$class" --source-graph "$source" --target-graph "$target" \
        --output-dir "$build/weighted" --skip-pathfinding "$@" > "$work/logs/$target.log" 2>&1 \
        || { echo "Failed; see $work/logs/$target.log" >&2; return 1; }
}
weigh_postgis() {  # one at a time: the workflow closes all other active sessions when it starts
    python "$recipe/check_recipe.py" sessions || return 1
    weigh postgis "$@"
}
weigh geopackage weights      test_graph_directed_mem_v22w "$source_file" --mode mem --data-dir "$build/charts" & job_w=$!
weigh geopackage weights_open test_graph_directed_mem_v22o "$source_file" --mode mem --data-dir "$build/charts" & job_o=$!
failed=0
{ weigh_postgis weights test_graph_directed_postgis_v22w "$graph" \
    && weigh_postgis weights_open test_graph_directed_postgis_v22o "$graph"; } || failed=1
wait "$job_w" || failed=1
wait "$job_o" || failed=1
[ "$failed" = 0 ] || exit 1
cp "$build"/weighted/test_graph_directed_mem_v22{w,o}.gpkg data/compare_graphs/

step "Check the results"
python "$recipe/check_recipe.py" results

step "Compare the weighted graphs (for information; see recipe.md for the known differences)"
schema="$(python -c 'import sys, yaml; print(yaml.safe_load(open(sys.argv[1]))["database"]["graph_schema"])' "$config")"
for c in w o; do
    python scripts/compare_graphs.py --gdf "$build/weighted/test_graph_directed_mem_v22$c.gpkg" \
        --postgis "$build/weighted/test_graph_directed_postgis_v22$c.gpkg" > "$work/logs/compare_graphs_v22$c.log" 2>&1 || true
    echo "compare_graphs v22$c:"; grep -E '^  \[(PASS|WARN|FAIL)\]' "$work/logs/compare_graphs_v22$c.log" || echo "  no result; see the log"
done
python scripts/compare_weights.py --pg-schema "$schema" --output-dir "$work/compare_weights" > "$work/logs/compare_weights.log" 2>&1 || true
echo "compare_weights:"
grep -E "^  \[[1-4]\] .* vs [A-Za-z]+$|Diverging edges" "$work/logs/compare_weights.log" || echo "  no result; see the log"

rm -rf "$build"
step "Done"
