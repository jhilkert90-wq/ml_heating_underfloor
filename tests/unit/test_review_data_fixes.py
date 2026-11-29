"""Regression tests for data-path fixes."""
from datetime import datetime, timedelta, timezone
from unittest.mock import MagicMock, patch

import pandas as pd
import pytest
import requests

from src import ha_client as ha_module
from src.live_history import _close_binary_states
from src.price_optimizer import PriceLevel, PriceOptimizer
from src.sensor_buffer import SensorBuffer
from src.training_grid import coarsen_history, resample_to_step


def _frame(step, rows=12):
    return pd.DataFrame(
        {
            "_time": pd.date_range(
                "2026-01-01", periods=rows, freq=f"{step}min", tz="UTC"
            ),
            "x": range(rows),
        }
    )


def test_resample_averages_5_minute_data_onto_the_cycle_grid():
    result = resample_to_step(_frame(5), 10)
    assert list(result["x"]) == [0.5, 2.5, 4.5, 6.5, 8.5, 10.5]


def test_resample_keeps_coarse_data_and_drops_gaps():
    frame = _frame(10)
    assert resample_to_step(frame, 10) is frame
    gappy = _frame(5).drop(index=[4, 5])
    assert len(resample_to_step(gappy, 10)) == 5


def test_coarsen_history_aligns_to_the_newest_value():
    assert coarsen_history([9, 1, 3, 5, 7], 5, 10) == [2.0, 6.0]
    assert coarsen_history([1, 2], 10, 10) == [1, 2]


def test_flat_price_day_is_normal():
    level = PriceOptimizer().classify_price(0.30, [0.30] * 24)
    assert level == PriceLevel.NORMAL


def test_minutes_since_defrost_counts_from_switch_off():
    now = datetime.now(timezone.utc)
    rows = [
        (now - timedelta(minutes=60), 0.0),
        (now - timedelta(minutes=50), 1.0),
        (now - timedelta(minutes=2), 0.0),
    ]
    buffer = SensorBuffer()
    buffer.hydrate({"d": _close_binary_states(rows, now)})
    assert buffer.get_minutes_since_active("d", now) == pytest.approx(
        2, abs=0.01
    )


def test_sensor_still_on_is_active_now_and_numbers_stay_unchanged():
    now = datetime.now(timezone.utc)
    on = [(now - timedelta(minutes=20), 1.0)]
    assert _close_binary_states(on, now)[-1] == (now, 1.0)
    numeric = [(now - timedelta(minutes=5), 21.4)]
    assert _close_binary_states(numeric, now) == numeric


def _client():
    return ha_module.HAClient("http://ha", "token")


def test_failed_weather_request_gives_no_forecast():
    with patch.object(
        ha_module.requests, "post", side_effect=requests.ConnectionError
    ):
        assert _client().get_hourly_forecast(n=4) == []
        assert _client().get_calibrated_hourly_forecast(12.0, n=4) == []


def test_missing_forecast_entry_takes_the_neighbouring_temperature():
    response = MagicMock()
    response.json.return_value = {
        "service_response": {
            "weather.home": {
                "forecast": [{}, {"temperature": 8}, {}, {"temperature": 0}]
            }
        }
    }
    with patch.object(ha_module.requests, "post", return_value=response):
        assert _client().get_hourly_forecast(n=5) == [8, 8, 8, 0, 0]
