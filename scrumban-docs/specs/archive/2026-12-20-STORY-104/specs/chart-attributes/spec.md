# Delta Specification: chart-attributes (STORY-104)

## ADDED Requirements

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
