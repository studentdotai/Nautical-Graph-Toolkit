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
test_graph_config_manager.py

Unit tests for the GraphConfigManager class.
Tests YAML configuration loading, value retrieval, and modification.
"""

import pytest
import yaml

from nautical_graph_toolkit.core.graph import GraphConfigManager


@pytest.fixture
def config_path(project_root):
    """Fixture providing the path to the test graph configuration file."""
    return project_root / "src" / "nautical_graph_toolkit" / "data" / "graph_config.yml"


@pytest.fixture
def config_manager(config_path):
    """Fixture providing a GraphConfigManager instance."""
    return GraphConfigManager(config_path)


@pytest.fixture
def raw_config(config_path) -> dict:
    """The same file parsed independently with PyYAML — ground truth for get_value()."""
    with open(config_path) as f:
        return yaml.safe_load(f)


def test_config_manager_loads_valid_config(config_path):
    """Test that GraphConfigManager successfully loads a valid configuration file."""
    manager = GraphConfigManager(config_path)
    assert isinstance(manager.data, dict)
    assert {"graph_type", "layers", "fine_settings", "weight_settings"} <= set(manager.data)


def test_config_manager_raises_on_missing_file():
    """Test that GraphConfigManager raises FileNotFoundError for missing files."""
    with pytest.raises(FileNotFoundError, match="Configuration file not found"):
        GraphConfigManager("/nonexistent/path/to/config.yml")


def test_get_simple_value(config_manager, raw_config):
    """Test retrieving a simple top-level configuration value."""
    graph_type = config_manager.get_value('graph_type')
    assert graph_type == raw_config['graph_type']
    assert graph_type in ['h3', 'fine']


def test_get_nested_value(config_manager, raw_config):
    """Test retrieving a nested configuration value using dot notation."""
    spacing = config_manager.get_value('fine_settings.spacing_nm')
    assert spacing == pytest.approx(raw_config['fine_settings']['spacing_nm'])
    assert spacing > 0


def test_get_boolean_value(config_manager, raw_config):
    """Test retrieving a boolean configuration value."""
    keep_largest = config_manager.get_value('keep_largest_component')
    assert isinstance(keep_largest, bool)
    assert keep_largest is raw_config['keep_largest_component']


def test_get_nonexistent_key_returns_none(config_manager):
    """Test that retrieving a nonexistent key returns None."""
    result = config_manager.get_value('nonexistent.key.path')
    assert result is None


def test_get_list_value(config_manager, raw_config):
    """Test retrieving a mapping-of-lists configuration value."""
    layers = config_manager.get_value('layers')
    assert set(layers) == set(raw_config['layers'])
    assert 'navigable' in layers


def test_get_nested_list_element(config_manager, raw_config):
    """Test retrieving a nested list element by index."""
    first_layer = config_manager.get_value('layers.navigable.0')
    assert dict(first_layer) == raw_config['layers']['navigable'][0]
    assert 'layer' in first_layer


def test_set_simple_value(config_manager):
    """Test setting a simple configuration value."""
    original_value = config_manager.get_value('graph_type')
    new_value = 'fine' if original_value == 'h3' else 'h3'

    config_manager.set_value('graph_type', new_value)
    assert config_manager.get_value('graph_type') == new_value


def test_set_nested_value(config_manager):
    """Test setting a nested configuration value."""
    original_value = config_manager.get_value('fine_settings.spacing_nm')
    new_value = 0.5 if original_value != 0.5 else 0.2

    config_manager.set_value('fine_settings.spacing_nm', new_value)
    assert config_manager.get_value('fine_settings.spacing_nm') == new_value


def test_set_boolean_value(config_manager):
    """Test setting a boolean configuration value."""
    original_value = config_manager.get_value('keep_largest_component')
    new_value = not original_value

    config_manager.set_value('keep_largest_component', new_value)
    assert config_manager.get_value('keep_largest_component') == new_value


def test_preserves_config_path(config_manager, config_path):
    """Test that the config manager preserves the configuration file path."""
    assert config_manager.config_path == config_path


def test_yaml_object_is_configured(config_manager):
    """Test that the YAML object is properly configured."""
    assert config_manager.yaml.preserve_quotes is True