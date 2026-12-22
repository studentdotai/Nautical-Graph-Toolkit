# Delta Specification: chart-attributes (STORY-108)

## ADDED Requirements

### Requirement: Read layers without geometry
The system SHALL read chart layers that have no geometry, such as `dsid`, `c_aggr` and `c_asso`, with `get_layer` from every backend, and return them as a table without a geometry column.

#### Scenario: [Q1 Happy Path] Chart information from every backend
- **GIVEN** the same charts in PostGIS, GeoPackage and SpatiaLite
- **WHEN** `get_layer` reads `dsid`, `c_aggr` or `c_asso`
- **THEN** every backend returns the same rows with the same standardised column names, as a table without geometry

#### Scenario: [Q2 Validation & Boundary] Filter by chart
- **GIVEN** the layer `dsid`, which stores chart names with the ending `.000`
- **WHEN** it is read with a chart name without that ending, as for all other layers
- **THEN** the row of that chart is returned

#### Scenario: [Q3 Security & Authorization] Unexpected layer or chart name
- **GIVEN** a layer name that does not exist, or a chart name that contains SQL
- **WHEN** `get_layer` is called
- **THEN** the result is empty, and the text is never run as SQL

#### Scenario: [Q4 Failure & Resilience] Layers with geometry stay the same
- **GIVEN** a layer with geometry
- **WHEN** it is read from any backend
- **THEN** the result is the same as before this change, including geometry and coordinate system; a database error is still raised, not hidden

### Requirement: Same columns from every backend
The system SHALL return the same columns and values for a chart layer from PostGIS, GeoPackage and SpatiaLite, including columns that hold lists of numbers, such as `mask` and `name_rcid`.

#### Scenario: [Q1 Happy Path] Lists of numbers from SpatiaLite
- **GIVEN** the same charts in PostGIS, GeoPackage and SpatiaLite
- **WHEN** `get_layer` reads any layer from each of them
- **THEN** all three return the same columns, rows and values, except for row numbers that a backend assigns itself

#### Scenario: [Q2 Validation & Boundary] Filter and row order
- **GIVEN** a SpatiaLite file with an index on the chart name, so that rows are read in another order than they are stored
- **WHEN** a layer is read with or without a chart filter
- **THEN** every list belongs to its own feature, and a missing list stays missing

#### Scenario: [Q3 Security & Authorization] Chart name with SQL
- **GIVEN** a chart name that contains SQL
- **WHEN** a layer with lists of numbers is read from SpatiaLite
- **THEN** the result is empty, and the text is never run as SQL

#### Scenario: [Q4 Failure & Resilience] Stored charts stay as they are
- **GIVEN** a SpatiaLite file that was imported before this change
- **WHEN** a layer is read
- **THEN** the lists are returned without a new import, and the file is not changed
