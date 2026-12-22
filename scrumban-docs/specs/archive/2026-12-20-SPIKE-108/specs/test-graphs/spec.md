# Delta Specification: test-graphs (SPIKE-108)

## ADDED Requirements

### Requirement: Generate matching test graphs
The project SHALL have a documented recipe that creates the same small graph in GeoPackage and PostGIS, and the weighted graphs that the integration tests expect, without changing working data.

#### Scenario: [Q1 Happy Path] Both backends hold the same graph
- **GIVEN** PostGIS with the chart schema `enc_west`, made from the 47 charts in `data/test_files/ENC_SET_TEST`
- **WHEN** a Maintainer follows the recipe
- **THEN** both backends hold the same small graph with equal node and edge counts, and the weighted graphs exist under the names in `config/test_config.yml`

#### Scenario: [Q2 Validation & Boundary] Something the recipe needs is missing
- **GIVEN** a missing chart set, script or database
- **WHEN** the prerequisites are checked
- **THEN** the check fails before anything is written, names what is missing and says where to get it

#### Scenario: [Q3 Security & Authorization] Working data stays unchanged
- **GIVEN** the chart schema `enc_west` and the file `data/enc_west.gpkg`
- **WHEN** the recipe runs
- **THEN** it writes only to schemas whose names end in `_test`, both are unchanged, and no `graph` schema is created

#### Scenario: [Q4 Failure & Resilience] The recipe is run again
- **GIVEN** the recipe has already been run
- **WHEN** it is run again from the start
- **THEN** it finishes without manual cleanup and gives the same counts
