"""Regression tests for control-path fixes."""
from datetime import datetime, timedelta, timezone

import pandas as pd
import pytest

from src.heat_source_channels import SolarChannel
from src.model_wrapper import _current_indoor_from, get_enhanced_model_wrapper
from src.physics_features import _interpolate_forecast


def test_planning_uses_current_room_temperature_before_the_lag():
    features = {"indoor_temp_current": 22.05, "indoor_temp_lag_30m": 22.25}
    assert _current_indoor_from(features) == 22.05
    assert _current_indoor_from({"indoor_temp_lag_30m": 22.25}) == 22.25
    assert _current_indoor_from({}, 21.0) == 21.0


def test_pv_forecast_is_the_value_at_the_requested_time():
    start = datetime(2026, 6, 1, 10, tzinfo=timezone.utc)
    series = pd.Series(
        [10000.0, 11000.0, 12000.0],
        index=[start + timedelta(hours=h) for h in range(3)],
    )
    at = _interpolate_forecast(series, start + timedelta(hours=1.5))
    assert at == pytest.approx(11500.0)
    assert _interpolate_forecast(series, start + timedelta(hours=3)) == 0.0


def test_rounding_comparison_reacts_to_the_outlet_over_the_horizon():
    wrapper = get_enhanced_model_wrapper()
    wrapper._current_features = {"inlet_temp": 25.0, "delta_t": 2.5}

    def predict(outlet, **kwargs):
        return wrapper.predict_indoor_temp(
            outlet_temp=outlet, outdoor_temp=5.0, current_indoor=22.29,
            pv_power=0.0, **kwargs,
        )

    one_cycle = predict(28.0) - predict(27.0)
    horizon = predict(28.0, horizon_hours=4) - predict(27.0, horizon_hours=4)
    assert horizon > max(one_cycle, 0.0)


def test_one_pv_residual_is_not_learned_once_per_cycle():
    solar = SolarChannel()
    context = {
        "pv_power": 4000.0,
        "pv_power_history": [4000.0] * 6,
        "raw_prediction_error": 0.2,
    }
    values = []
    for _ in range(24):
        solar.record_learning(0.2, dict(context))
        values.append(solar.pv_heat_weight)
    changes = sum(a != b for a, b in zip(values, values[1:]))
    from src.heat_source_channels import _get_min_records_for_learning

    assert changes <= 24 // _get_min_records_for_learning()


def test_rounding_works_without_a_search_delta_t():
    wrapper = get_enhanced_model_wrapper()
    wrapper._current_features = {"inlet_temp": 25.0, "delta_t": 2.5}
    wrapper._search_delta_t_floor = None
    values = [
        wrapper.predict_indoor_temp(
            outlet_temp=outlet, outdoor_temp=5.0, current_indoor=22.3,
            pv_power=0.0, horizon_hours=4,
        )
        for outlet in (27.0, 28.0)
    ]
    assert values[1] > values[0]
