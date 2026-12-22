#!/usr/bin/env python3
# Copyright (C) 2024-2025 Viktor Kolbasov <contact@studentdotai.com>
#
# This program is free software: you can redistribute it and/or modify
# it under the terms of the GNU Affero General Public License as published by
# the Free Software Foundation, either version 3 of the License, or
# (at your option) any later version.
#
# This program is distributed in the hope that it will be useful,
# but WITHOUT ANY WARRANTY; without even the implied warranty of
# MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
# GNU Affero General Public License for more details.
#
# You should have received a copy of the GNU Affero General Public License
# along with this program.  If not, see <https://www.gnu.org/licenses/>.


"""WeightCalculator checked against a real pipeline run (Golden Gate snapshot).

The snapshot graph carries both the *inputs* (``ft_*`` features, ``wt_static_*``) and the
*outputs* (``wt_dynamic_*``, ``blocking_factor``, ``penalty_factor``, ``bonus_factor``,
``dir_*``, ``wt_dir``, ``adjusted_weight``) of a real weighting run (Aug 2026, SQL path; the backend is
not recorded in the output, the run folder holds only GeoPackages). Feeding the stored inputs to the Python ``WeightCalculator`` and comparing
with the stored outputs is a parity check against an independent implementation, with no
hand-made expectations.

Run parameters. Only these are used, and none was fitted to make a test pass:

* draft 5.4 m -- documented by the run's output name (``detailed_route_5.4m_draft.geojson``) and
  by ``ukc_meters == ft_depth - 5.4`` on every edge (asserted below).
* UKC safety margin 2.0 m -- the project default (``config/workflow_config.yml``). The real data only
  contains the deep (1.0), safe (2.5) and grounding (999) UKC bands, so it cannot distinguish
  other margins; the shallow/restricted bands are not covered here.
* The run's vessel height / vertical-clearance margin are **not recorded anywhere**. They only
  matter for the 128 Golden Gate Bridge edges (``ft_ver_clearance`` 70.5 m), which are therefore
  excluded from exact parity and asserted structurally.
"""

import math
from unittest.mock import MagicMock

import pytest

from nautical_graph_toolkit.core.weight_calculator import WeightCalculator

RUN_DRAFT = 5.4
SAFETY_MARGIN = 2.0
MAX_PENALTY = 100.0  # penalty cap observed as the stored maximum and equal to WeightCalculator.DEFAULT_MAX_PENALTY
VESSEL = {"draft": RUN_DRAFT, "height": 30.0, "ukc_safety_margin": SAFETY_MARGIN,
          "ver_clearance_margin": 5.0, "vessel_type": "cargo"}


@pytest.fixture(scope="module")
def calc():
    return WeightCalculator(MagicMock(name="S57Classifier"))


@pytest.fixture(scope="module")
def edges(goldengate_graph):
    """[(u, v, attrs)] -- attrs as loaded by the project (NaN columns are absent)."""
    return list(goldengate_graph.edges(data=True))


@pytest.fixture(scope="module")
def plain_edges(edges):
    """Edges whose weights do not depend on the unrecorded vessel height (no vertical clearance)."""
    return [e for e in edges if "ft_ver_clearance" not in e[2]]


def assert_all_close(pairs, rel=1e-9, abs_=1e-9):
    bad = [(i, got, want) for i, got, want in pairs if not math.isclose(got, want, rel_tol=rel, abs_tol=abs_)]
    assert not bad, f"{len(bad)} mismatches, first: {bad[:3]}"


# --------------------------------------------------------------------------- data covers the cases

class TestSnapshotCoversTheCases:
    """Guards against vacuous parity tests: the real data must actually contain each case."""

    def test_ukc_bands_present_in_data(self, edges):
        bands = {d.get("wt_dynamic_ukc_band", 1.0) for _, _, d in edges}
        assert {1.0, 2.5, 999.0} <= bands  # deep, safe, grounding

    def test_two_way_lane_edges_present(self, edges):
        assert sum("ft_orient_rev" in d for _, _, d in edges) > 0

    def test_bridge_edges_present(self, edges):
        assert sum("ft_ver_clearance" in d for _, _, d in edges) > 0

    def test_all_directional_bands_present(self, edges):
        names = {d.get("dir_band_name") for _, _, d in edges}
        assert {"aligned", "small deviation", "big deviation", "crossing", "opposite"} <= names


# --------------------------------------------------------------------------- composition identity

def test_adjusted_weight_is_product_of_all_factors(edges):
    """adjusted_weight = weight * blocking * penalty * bonus * wt_dir, on every edge of the real run."""
    pairs = [
        (d["id"],
         d["weight"] * d.get("blocking_factor", 1.0) * d.get("penalty_factor", 1.0)
         * d.get("bonus_factor", 1.0) * d.get("wt_dir", 1.0),
         d["adjusted_weight"])
        for _, _, d in edges
    ]
    assert_all_close(pairs, rel=1e-9)


# --------------------------------------------------------------------------- dynamic weights

class TestDynamicParity:
    def test_ukc_meters_is_depth_minus_draft(self, edges):
        """Documents why draft = 5.4: stored ukc_meters (written for deep-water edges) equals depth - 5.4."""
        with_ukc = [d for _, _, d in edges if "ukc_meters" in d]
        assert with_ukc
        assert_all_close([(d["id"], d["ft_depth"] - RUN_DRAFT, d["ukc_meters"]) for d in with_ukc])

    def test_compute_dynamic_edge_ukc_band_and_deep_water_bonus(self, calc, plain_edges):
        pairs_band, pairs_bonus = [], []
        for _, _, d in plain_edges:
            r = calc.compute_dynamic_edge(d, RUN_DRAFT, VESSEL["height"], SAFETY_MARGIN,
                                          VESSEL["ver_clearance_margin"], "cargo")
            pairs_band.append((d["id"], r["wt_dynamic_ukc_band"], d.get("wt_dynamic_ukc_band", 1.0)))
            pairs_bonus.append((d["id"], r["wt_dynamic_deep_water"] * r["wt_dynamic_anchorage"],
                                d.get("wt_dynamic_bonus", 1.0)))
        assert_all_close(pairs_band)
        assert_all_close(pairs_bonus)

    def test_blocking_factor(self, calc, edges):
        """Static blocking (300/900/...) or grounding (UKC <= 0 -> 999); vertical clearance never blocks here."""
        assert_all_close([(d["id"], calc.calculate_blocking_factor(d, VESSEL), d.get("blocking_factor", 1.0))
                          for _, _, d in edges])

    def test_bonus_factor(self, calc, edges):
        assert_all_close([(d["id"], calc.calculate_bonus_factor(d, VESSEL), d.get("bonus_factor", 1.0))
                          for _, _, d in edges])

    def test_penalty_factor_including_zone_penalty(self, calc, plain_edges):
        """Stored penalty = min(calculate_penalty_factor * wt_zone_penalty, cap).

        The zone multiplier and the final cap are applied outside ``calculate_penalty_factor`` (see
        ``Weights`` dynamic step), so the same composition is restated here.
        """
        pairs = [
            (d["id"],
             min(calc.calculate_penalty_factor(d, VESSEL, max_penalty=MAX_PENALTY) * d.get("wt_zone_penalty", 1.0),
                 MAX_PENALTY),
             d["penalty_factor"])
            for _, _, d in plain_edges
        ]
        assert_all_close(pairs)

    def test_bridge_edges_were_penalised_for_restricted_clearance(self, calc, edges):
        """The real run's vessel was tall enough for the 70.5 m bridge to be a restricted clearance.

        Height and margin are unrecorded, so only the stored fact is asserted: the dynamic penalty on
        every bridge edge is at least the restricted-clearance penalty (50), possibly capped at 100.
        """
        bridge = [d for _, _, d in edges if "ft_ver_clearance" in d]
        assert all(d["ft_ver_clearance"] == pytest.approx(70.5) for d in bridge)
        assert all(d["wt_dynamic_penalty"] >= calc.CLEARANCE_RESTRICTED_PENALTY for d in bridge)


# --------------------------------------------------------------------------- directional weights

class TestDirectionalParity:
    def test_edge_bearing_matches_stored_integer_bearing(self, calc, edges):
        """``dir_edge_fwd`` is the edge bearing quantised to an integer by the SQL path (truncation).

        The H3 bearings are near-integers, so float noise at an integer boundary can make the Python
        bearing exceed the stored value by exactly 1 deg (observed on ~0.14% of edges). Maintainer:
        a 1 deg difference is the expected deviation between the SQL (PostGIS / GeoPackage-SpatiaLite)
        conversion and Python and only affects edges at a sector boundary. The bound asserted is that
        quantisation: 0 <= python - stored <= 1 degree (circular).
        """
        deltas = []
        for u, v, d in edges:
            diff = (calc.calculate_bearing(u, v) - int(d["dir_edge_fwd"]) + 180.0) % 360.0 - 180.0
            deltas.append(diff)
        assert min(deltas) >= -1e-6 and max(deltas) <= 1.0 + 1e-6

    def test_dir_diff_is_smallest_angle_to_lane_orientation(self, calc, edges):
        """dir_diff = min(angle to ft_orient, angle to ft_orient_rev); the reverse applies to two-way lanes."""
        pairs = []
        for _, _, d in edges:
            if "ft_orient" not in d:
                continue
            angles = [calc.calculate_angular_difference(d["dir_edge_fwd"], d["ft_orient"])]
            if "ft_orient_rev" in d:
                angles.append(calc.calculate_angular_difference(d["dir_edge_fwd"], d["ft_orient_rev"]))
            pairs.append((d["id"], min(angles), d["dir_diff"]))
        assert len(pairs) > 30000
        assert_all_close(pairs, abs_=1e-6)

    def test_band_name_and_weight_from_dir_diff(self, calc, edges):
        bands = list(calc.DEFAULT_ANGLE_BANDS)
        wrong = []
        for _, _, d in edges:
            if "ft_orient" not in d:
                continue
            name = next(b["name"] for b in bands if d["dir_diff"] <= b["max_angle"])
            weight = calc.calculate_directional_factor_from_bands(d["dir_diff"], bands)
            if name != d["dir_band_name"] or weight != d["wt_dir"]:
                wrong.append((d["id"], name, d["dir_band_name"], weight, d["wt_dir"]))
        assert not wrong, wrong[:3]

    def test_edges_without_lane_orientation_get_the_neutral_open_water_weight(self, edges):
        no_lane = [d for _, _, d in edges if "ft_orient" not in d]
        assert no_lane
        assert all(d["wt_dir"] == 2.0 and d.get("dir_band_name") is None for d in no_lane)
