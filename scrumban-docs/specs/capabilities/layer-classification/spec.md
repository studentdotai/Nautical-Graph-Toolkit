# Capability Specification: layer-classification

## Active Requirements

### Requirement: Find every default layer class
The system SHALL find the class of every layer in the default classification, whether its name is given in upper or lower case, and use it when weighting a graph.

#### Scenario: [Q1 Happy Path] Inland layers are classified
- **GIVEN** the layers BRGARE, LOKARE, PRTARE and BUNSTA
- **WHEN** they are classified by their upper-case or lower-case names
- **THEN** each returns its defined class, and BRGARE is reported as impassable

#### Scenario: [Q2 Validation & Boundary] Unknown layer
- **GIVEN** a layer name that is not in the classification
- **WHEN** it is classified
- **THEN** no class is returned, and its cost factor is neutral

#### Scenario: [Q3 Security & Authorization] Invalid custom classification
- **GIVEN** a classification CSV with an invalid class, text where a number is expected, or a risk multiplier or buffer that is `nan`, infinite or negative
- **WHEN** it is loaded
- **THEN** loading stops with an error that names the row, and the default classes are unchanged

#### Scenario: [Q2 Validation & Boundary] Zero in a custom classification
- **GIVEN** a classification CSV with a risk multiplier and buffer of 0
- **WHEN** it is loaded
- **THEN** the row is accepted

#### Scenario: [Q4 Failure & Resilience] Only edges in these layers change
- **GIVEN** a graph with one edge through a bridge area, one through a lock area and one outside both
- **WHEN** static weights are applied with both layers selected
- **THEN** the first edge gets the blocking factor of a bridge area, the second gets the penalty of a lock area, and the third stays neutral

#### Scenario: [Q4 Failure & Resilience] Default layers give the same weights
- **GIVEN** a graph weighted with the default layers before this change
- **WHEN** it is weighted again after the change
- **THEN** all static weights are identical

### Requirement: Convert a layer to a plain table
The system SHALL convert a GeoDataFrame to a plain table, and add longitude and latitude columns when every geometry is a point.

#### Scenario: [Q1 Happy Path] Table of points
- **GIVEN** a table in which every geometry is a point
- **WHEN** it is converted
- **THEN** the result has longitude and latitude columns and no geometry column

#### Scenario: [Q2 Validation & Boundary] Other geometry
- **GIVEN** a table in which a geometry is missing or is not a point
- **WHEN** it is converted
- **THEN** geometry is dropped without an error, and no coordinates are added

#### Scenario: [Q3 Security & Authorization] N/A - no trust boundary
- **GIVEN** this requirement only converts a table already in memory
- **WHEN** the change is reviewed
- **THEN** no new input, credential or permission is involved

#### Scenario: [Q4 Failure & Resilience] Table without rows
- **GIVEN** a table without rows
- **WHEN** it is converted
- **THEN** the result is an empty plain table, without an error

## Technical Guardrails & Lessons Learned (Progressive Disclosure)

| Guardrail Rule (1-Line Summary) | Read Detailed `learn/` File When... | Reference File |
| :--- | :--- | :--- |
