# Capability Specification: route-export

## Active Requirements

### Requirement: Export a detailed route to GeoPackage
The system SHALL export a calculated route with all its edge attributes to GeoPackage, SHALL report an export that is not possible as a failure, and SHALL replace an earlier debug export completely.

#### Scenario: [Q1 Happy Path] Export a calculated route
- **GIVEN** a detailed route calculated on the recorded Golden Gate graph
- **WHEN** it is exported to GeoPackage
- **THEN** the export returns `True`, and the file contains a readable edge layer with one line per edge and a readable route layer

#### Scenario: [Q2 Validation & Boundary] Unsupported format
- **GIVEN** a detailed route, and a format or file extension that is not supported
- **WHEN** the export is requested
- **THEN** it returns `False`, the logged error names `csv`, `gpkg` and `geojson`, and nothing is written

#### Scenario: [Q3 Security & Authorization] N/A - no trust boundary; only the given debug file is replaced
- **GIVEN** a folder with an earlier debug export and other files, at a path chosen by the caller, so that no permission or outside input is involved
- **WHEN** a debug export runs again to the same path
- **THEN** the file contains only the new layers and the other files are unchanged; if the old file cannot be deleted, the export returns `False` and the calculated route is still returned

#### Scenario: [Q4 Failure & Resilience] Attributes that GeoPackage cannot store
- **GIVEN** a detailed route whose edge attributes include lists or dictionaries, such as `geom`
- **WHEN** it is exported to GeoPackage
- **THEN** they are stored as JSON text, `geom` is stored as `geom_json`, and every other attribute keeps its name

## Technical Guardrails & Lessons Learned (Progressive Disclosure)

| Guardrail Rule (1-Line Summary) | Read Detailed `learn/` File When... | Reference File |
| :--- | :--- | :--- |
