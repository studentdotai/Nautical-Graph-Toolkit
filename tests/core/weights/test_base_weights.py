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
tests/core/weights/test_base_weights.py

BaseWeights init/config helpers, tier weights, calculator validation.

Shared fixtures live in tests/core/weights/conftest.py.
"""

import pytest

from nautical_graph_toolkit.core.weights import BaseWeights, Weights


# ─── TestBaseWeightsInit ─────────────────────────────────────────────────────

class TestBaseWeightsInit:

    def test_init_defaults_are_loaded(self, weights_instance):
        w = weights_instance
        # Constants are now held exclusively by _calculator (single source of truth)
        assert hasattr(w, '_calculator')
        assert hasattr(w._calculator, 'BLOCKING_THRESHOLD')
        assert hasattr(w._calculator, 'DEFAULT_MAX_PENALTY')
        assert hasattr(w._calculator, 'MIN_BONUS_FACTOR')
        assert hasattr(w._calculator, 'OPEN_WATER_BASE_MULTIPLIER')
        assert w._calculator.BLOCKING_THRESHOLD > 1.0
        assert w._calculator.DEFAULT_MAX_PENALTY > 1.0

    def test_init_raises_deep_water_bonus_lte_1(self, mock_factory, mocker):
        bad_config = {
            'weight_settings': {
                'constants': {
                    'blocking_threshold': 999.0,
                    'max_penalty': 100.0,
                    'min_bonus_factor': 1.0,
                    'open_water_base_multiplier': 2.0,
                    'soundg_buffer_meters': 50.0,
                },
                'dynamic_weights': {
                    'deep_water_bonus': 0.5,    # invalid — must be > 1.0
                    'anchorage_bonus': 1.5,
                },
            }
        }
        mocker.patch.object(BaseWeights, 'load_config', return_value=bad_config)
        with pytest.raises(ValueError, match="DEEP_WATER_BONUS"):
            Weights(mock_factory)

    def test_init_raises_anchorage_bonus_lte_1(self, mock_factory, mocker):
        bad_config = {
            'weight_settings': {
                'constants': {
                    'blocking_threshold': 999.0,
                    'max_penalty': 100.0,
                    'min_bonus_factor': 1.0,
                    'open_water_base_multiplier': 2.0,
                    'soundg_buffer_meters': 50.0,
                },
                'dynamic_weights': {
                    'deep_water_bonus': 1.5,
                    'anchorage_bonus': 0.8,    # invalid — must be > 1.0
                },
            }
        }
        mocker.patch.object(BaseWeights, 'load_config', return_value=bad_config)
        with pytest.raises(ValueError, match="ANCHORAGE_BONUS"):
            Weights(mock_factory)

    def test_load_config_builtin_default_returns_dict(self, weights_instance):
        config = weights_instance.load_config()
        assert isinstance(config, dict)
        assert 'weight_settings' in config, f"top-level keys: {sorted(config)}"

    def test_load_config_invalid_path_returns_empty_dict(self, weights_instance):
        result = weights_instance.load_config('/nonexistent/path/config.yml')
        assert result == {}

    def test_get_static_layers_from_config_returns_list(self, weights_instance):
        layers = weights_instance.default_static_layers
        assert isinstance(layers, list)
        assert all(isinstance(layer, str) for layer in layers)
        assert 'lndare' in layers, f"static layers: {layers}"
        assert len(layers) == len(set(layers)), "static layers must not repeat"

    def test_default_static_layers_fallback(self, mock_factory, mocker):
        # Config with weight_settings but no static_layers → triggers hardcoded fallback
        config_no_static = {
            'weight_settings': {
                'constants': {},
                'dynamic_weights': {},
            }
        }
        mocker.patch.object(BaseWeights, 'load_config', return_value=config_no_static)
        w = Weights(mock_factory)
        assert 'lndare' in w.default_static_layers


# ─── TestApplyTierWeight ─────────────────────────────────────────────────────

class TestApplyTierWeight:

    def _neutral_values(self, w: Weights):
        return {
            'wt_static_blocking': 1.0,
            'wt_static_penalty': 1.0,
            'wt_static_bonus': 0.0,
        }

    def test_blocking_uses_max_aggregation(self, weights_instance):
        cv = self._neutral_values(weights_instance)
        cv['wt_static_blocking'] = 5.0
        result = weights_instance._apply_tier_weight('blocking', 3.0, cv)
        assert result['wt_static_blocking'] == 5.0    # max(5.0, 3.0)

    def test_blocking_with_higher_value_updates(self, weights_instance):
        cv = self._neutral_values(weights_instance)
        cv['wt_static_blocking'] = 3.0
        result = weights_instance._apply_tier_weight('blocking', 9.0, cv)
        assert result['wt_static_blocking'] == 9.0    # max(3.0, 9.0)

    def test_penalty_uses_max_aggregation(self, weights_instance):
        cv = self._neutral_values(weights_instance)
        weights_instance._apply_tier_weight('penalty', 3.0, cv)
        weights_instance._apply_tier_weight('penalty', 2.0, cv)
        assert cv['wt_static_penalty'] == pytest.approx(3.0)    # max(1.0, 3.0, 2.0)

    def test_bonus_uses_max_aggregation(self, weights_instance):
        cv = self._neutral_values(weights_instance)
        cv['wt_static_bonus'] = 0.3
        result = weights_instance._apply_tier_weight('bonus', 0.8, cv)
        assert result['wt_static_bonus'] == pytest.approx(0.8)    # max(0.3, 0.8)

    def test_bonus_clamps_to_max_1(self, weights_instance):
        cv = self._neutral_values(weights_instance)
        cv['wt_static_bonus'] = 0.5
        result = weights_instance._apply_tier_weight('bonus', 1.5, cv)
        # clamped = min(1.5, 1.0) = 1.0; max(0.5, 1.0) = 1.0
        assert result['wt_static_bonus'] == pytest.approx(1.0)

    def test_tracking_dict_updated_for_blocking(self, weights_instance):
        cv = self._neutral_values(weights_instance)
        tracking = {'static_blocking': {}, 'static_penalty': {}, 'static_bonus': {}}
        weights_instance._apply_tier_weight(
            'blocking', 7.0, cv, layer_name='wrecks', tracking=tracking
        )
        # [weight, N] tuple format
        assert tracking['static_blocking']['wrecks'] == [pytest.approx(7.0), 1]

    def test_tracking_dict_updated_for_penalty(self, weights_instance):
        cv = self._neutral_values(weights_instance)
        tracking = {'static_blocking': {}, 'static_penalty': {}, 'static_bonus': {}}
        weights_instance._apply_tier_weight(
            'penalty', 3.0, cv, layer_name='resare', tracking=tracking
        )
        weights_instance._apply_tier_weight(
            'penalty', 3.0, cv, layer_name='resare', tracking=tracking
        )
        # base_factor constant (3.0), N increments to 2
        assert tracking['static_penalty']['resare'] == [pytest.approx(3.0), 2]
        # Aggregated penalty uses MAX: max(1.0, 3.0) = 3.0
        assert cv['wt_static_penalty'] == pytest.approx(3.0)

    def test_tracking_dict_updated_for_bonus(self, weights_instance):
        cv = self._neutral_values(weights_instance)
        tracking = {'static_blocking': {}, 'static_penalty': {}, 'static_bonus': {}}
        weights_instance._apply_tier_weight(
            'bonus', 0.8, cv, layer_name='fairwy', tracking=tracking
        )
        # [weight, N] tuple format; max(0.0, min(0.8, 1.0)) = 0.8
        assert tracking['static_bonus']['fairwy'][0] == pytest.approx(0.8)
        assert tracking['static_bonus']['fairwy'][1] == 1
        assert tracking['static_bonus']['fairwy'][0] <= 1.0

    def test_no_tracking_dict_works(self, weights_instance):
        cv = self._neutral_values(weights_instance)
        result = weights_instance._apply_tier_weight(
            'blocking', 5.0, cv, layer_name='obstrn', tracking=None
        )
        assert result['wt_static_blocking'] == pytest.approx(5.0)


# ─── TestWeightCalculatorValidation ─────────────────────────────────────────

class TestWeightCalculatorValidation:
    """Tests for validate_vessel_params / validate_env_conditions."""

    @pytest.fixture
    def default_vessel(self):
        return {
            'vessel_type': 'cargo',
            'draft': 7.5,
            'height': 30.0,
            'ukc_safety_margin': 2.0,
            'ver_clearance_margin': 5.0,
        }

    def test_validate_vessel_params_defaults(self, default_vessel):
        from nautical_graph_toolkit.core.weight_calculator import WeightCalculator
        result = WeightCalculator.validate_vessel_params({}, default_vessel)
        assert result['draft'] == 7.5
        assert result['vessel_type'] == 'cargo'
        assert result['vessel_height'] == 30.0

    def test_validate_vessel_params_override(self, default_vessel):
        from nautical_graph_toolkit.core.weight_calculator import WeightCalculator
        result = WeightCalculator.validate_vessel_params({'draft': 10.0}, default_vessel)
        assert result['draft'] == 10.0

    def test_validate_vessel_params_negative_draft(self, default_vessel):
        from nautical_graph_toolkit.core.weight_calculator import WeightCalculator
        with pytest.raises(ValueError, match="Draft must be positive"):
            WeightCalculator.validate_vessel_params({'draft': -1.0}, default_vessel)

    def test_validate_vessel_params_zero_height(self, default_vessel):
        from nautical_graph_toolkit.core.weight_calculator import WeightCalculator
        with pytest.raises(ValueError, match="Vessel height must be positive"):
            WeightCalculator.validate_vessel_params({'height': 0.0}, default_vessel)

    def test_validate_env_conditions_defaults(self):
        from nautical_graph_toolkit.core.weight_calculator import WeightCalculator
        result = WeightCalculator.validate_env_conditions(None)
        assert result['weather_factor'] == 1.0
        assert result['time_of_day'] == 'day'

    def test_validate_env_conditions_invalid_time(self):
        from nautical_graph_toolkit.core.weight_calculator import WeightCalculator
        with pytest.raises(ValueError, match="Time of day"):
            WeightCalculator.validate_env_conditions({'time_of_day': 'dusk'})

    def test_validate_env_conditions_negative_weather(self):
        from nautical_graph_toolkit.core.weight_calculator import WeightCalculator
        with pytest.raises(ValueError, match="Weather factor must be non-negative"):
            WeightCalculator.validate_env_conditions({'weather_factor': -0.5})
