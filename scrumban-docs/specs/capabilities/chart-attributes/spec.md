# Capability Specification: chart-attributes

## Active Requirements

### Requirement: Read list attributes the same way
The system SHALL convert list attributes stored as JSON text to lists, and missing values to empty lists, whichever text type pandas uses.

#### Scenario: [Q1 Happy Path] List stored as text
- **GIVEN** a list attribute read as JSON text with missing values
- **WHEN** the layer is loaded on pandas 3
- **THEN** the values become lists of text, and missing values become empty lists

#### Scenario: [Q2 Validation & Boundary] Different kinds of missing values
- **GIVEN** a list attribute in an `object`, `str` or `string` column, with `None`, `NaN` or `pd.NA`
- **WHEN** the layer is loaded
- **THEN** each missing value becomes an empty list, and the other values are still converted

#### Scenario: [Q3 Security & Authorization] Malformed text in a chart
- **GIVEN** a list attribute that contains malformed JSON
- **WHEN** the layer is loaded
- **THEN** the value stays plain text, is never executed, and loading continues

#### Scenario: [Q4 Failure & Resilience] Same result from every backend
- **GIVEN** the same chart in SpatiaLite, GeoPackage and PostGIS
- **WHEN** the list attributes that all three contain are loaded
- **THEN** all three return the same types and values

### Requirement: Compare numeric attributes as numbers
In-memory enrichment SHALL convert numeric chart attributes to numbers before it compares them, and treat text that is not a number as missing.

#### Scenario: [Q1 Happy Path] Clearances stored as text
- **GIVEN** two bridges over one edge, with the clearances "9" and "10" stored as text
- **WHEN** the edges are enriched
- **THEN** the edge gets the number 9

#### Scenario: [Q2 Validation & Boundary] A value that is not a number
- **GIVEN** one feature with a valid text clearance and one with text that is not a number, on the same edge
- **WHEN** the edges are enriched
- **THEN** the edge gets the valid number; an edge with only invalid text gets a missing value

#### Scenario: [Q3 Security & Authorization] N/A - no trust boundary
- **GIVEN** this requirement only converts values already loaded from a chart
- **WHEN** the change is reviewed
- **THEN** no new input, credential or permission is involved

#### Scenario: [Q4 Failure & Resilience] Enrich a graph again
- **GIVEN** edges that already have a clearance column stored as text
- **WHEN** they are enriched again on pandas 3
- **THEN** enrichment finishes, and the column contains numbers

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

## Technical Guardrails & Lessons Learned (Progressive Disclosure)

| Guardrail Rule (1-Line Summary) | Read Detailed `learn/` File When... | Reference File |
| :--- | :--- | :--- |
