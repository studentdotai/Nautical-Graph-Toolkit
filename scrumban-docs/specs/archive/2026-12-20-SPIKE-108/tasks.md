# Implementation Tasks: [SPIKE-108]

## 1. Preparation
- [x] 1.1 Write the settings file and `check_recipe.py prerequisites`; show that it names a missing chart folder, script and database
- [x] 1.2 Write `check_recipe.py prepare` and record `enc_west`, `data/enc_west.gpkg` and the existing schemas
- [x] 1.3 Write `check_recipe.py results`; show that it fails while the graphs do not exist

## 2. Recipe
- [x] 2.1 Choose the small area and build the undirected graph in both backends; counts match
- [x] 2.2 Build the weighted graphs for both weight classes in both backends; compare them with the existing scripts
- [x] 2.3 Run the three active integration test files on the generated graphs through a read-only connection; record passes, skips and failures

## 3. Answers
- [x] 3.1 Find the cause of the 0.3% difference with separate builds, below and above 50,000 points
- [x] 3.2 Write a backlog story for each defect found

## 4. Repeat and record
- [x] 4.1 Run the recipe again from the start without cleanup; counts are the same
- [x] 4.2 Confirm that the protected data is unchanged; remove temporary outputs and comparison schemas
- [x] 4.3 Write `recipe.md`: commands, input charts, settings, run times, file sizes and counts
- [x] 4.4 Update the STORY-108 backlog entry with the results and the open points from STORY-102
- [x] 4.5 Run `verify-gate SPIKE-108` and fix every failure
