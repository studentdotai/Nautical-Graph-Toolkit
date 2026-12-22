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

"""
test_s57_utils.py

Unit tests for the S57Utils class.
Tests loading and validation of S-57 attribute, object, and property data.
"""

import pytest
import pandas as pd
from nautical_graph_toolkit.utils.s57_utils import S57Utils


@pytest.fixture
def s57_utils():
    """Fixture providing an S57Utils instance."""
    return S57Utils()


def test_get_attributes_df(s57_utils):
    """Test that get_attributes_df returns a valid DataFrame."""
    df = s57_utils.get_attributes_df()
    assert isinstance(df, pd.DataFrame)
    assert not df.empty
    assert 'attribute' in df.columns
    assert 'attributetype' in df.columns


def test_get_objects_df(s57_utils):
    """Test that get_objects_df returns a valid DataFrame."""
    df = s57_utils.get_objects_df()
    assert isinstance(df, pd.DataFrame)
    assert not df.empty
    assert 'objectclass' in df.columns


def test_get_properties_df(s57_utils):
    """Test that get_properties_df returns a valid DataFrame."""
    df = s57_utils.get_properties_df()
    assert isinstance(df, pd.DataFrame)
    assert not df.empty
    assert 'Acronym' in df.columns
    assert 'Meaning' in df.columns
    assert 'ID' in df.columns


# Reference values below are fixed by the IHO S-57 Edition 3.1 object/attribute catalogue.

def test_attributes_df_content(s57_utils):
    """Attribute catalogue (indexed by acronym): AGENCY is code 1, "Agency responsible for production"."""
    df = s57_utils.get_attributes_df()
    assert df.index.is_unique
    row = df.loc["agency"]
    assert row["code"] == 1
    assert row["attribute"] == "Agency responsible for production"
    assert row["attributetype"] == "A"


def test_objects_df_content(s57_utils):
    """Object catalogue (indexed by acronym): ADMARE is code 1, "Administration area (Named)"."""
    df = s57_utils.get_objects_df()
    assert df.index.is_unique
    row = df.loc["admare"]
    assert row["code"] == 1
    assert row["objectclass"] == "Administration area (Named)"
    assert "Area" in row["primitives"]


def test_properties_df_content(s57_utils):
    """Enumerated values: BCNSHP (beacon shape) value 1 is "stake, pole, perch, post"."""
    df = s57_utils.get_properties_df()
    bcnshp = df.loc[df["Acronym"] == "BCNSHP"].set_index("ID")["Meaning"]
    assert bcnshp[1.0] == "stake, pole, perch, post"
    assert not df.duplicated(subset=["Acronym", "ID"]).any(), "(Acronym, ID) must be unique"
