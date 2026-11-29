import logging
from datetime import datetime, timedelta, timezone
from unittest.mock import MagicMock

import pytest

from src import config, live_history as lh

INDOOR = "sensor.rt_new"


@pytest.fixture(autouse=True)
def entities(monkeypatch):
    monkeypatch.setattr(config, "INDOOR_TEMP_ENTITY_ID", INDOOR)
    monkeypatch.setattr(config, "ACTUAL_OUTLET_TEMP_ENTITY_ID", "sensor.out")
    monkeypatch.setattr(config, "PV_POWER_ENTITY_ID", "sensor.pv")
    monkeypatch.setattr(config, "INLET_TEMP_ENTITY_ID", "sensor.in")
    monkeypatch.setattr(config, "TRAINING_DATA_SOURCE", "auto")
    monkeypatch.setattr(config, "HISTORY_STEP_MINUTES", 10)


def _records(entity_id, changes):
    """changes: [(minutes_ago, state)] as returned with minimal_response."""
    now = datetime.now(timezone.utc)
    rows = [
        {"state": str(state),
         "last_changed": (now - timedelta(minutes=ago)).isoformat()}
        for ago, state in changes
    ]
    rows[0]["entity_id"] = entity_id
    return rows


def _ha(*entity_records):
    ha = MagicMock()
    ha.get_history_bulk.return_value = list(entity_records)
    return ha


def _influx(count=18):
    influx = MagicMock()
    influx.fetch_indoor_history.side_effect = lambda n: [20.0] * n
    influx.fetch_outlet_history.side_effect = lambda n: [30.0] * n
    influx.fetch_pv_history.side_effect = lambda n: [0.0] * n
    influx.fetch_inlet_history.side_effect = lambda n: [25.0] * n
    influx.get_history_sample_count.return_value = count
    return influx


def test_resample_holds_last_state_and_skips_unavailable():
    end = datetime(2026, 1, 1, 12, tzinfo=timezone.utc)
    at = lambda ago: end - timedelta(minutes=ago)
    samples = [(at(60), 1.0), (at(25), None), (at(15), 3.0), (at(5), 5.0)]
    values, covered = lh.resample_samples(samples, end, 6, 10)
    assert values == pytest.approx([1.0, 1.0, 1.0, 1.0, 3.0, 4.0])
    assert covered == 6


def test_resample_without_data():
    end = datetime.now(timezone.utc)
    assert lh.resample_samples([], end, 6, 10) == (None, 0)


def test_ha_history_is_preferred():
    ha = _ha(_records(INDOOR, [(200, 22.0), (30, 21.5)]))
    influx = _influx()
    values, count = lh.fetch_live_histories(ha, influx, 18, 7)["indoor"]
    assert count == 18
    assert values[0] == pytest.approx(22.0)
    assert values[-1] == pytest.approx(21.5)
    influx.fetch_indoor_history.assert_not_called()
    assert ha.get_history_bulk.call_count == 1


def test_influx_fallback_when_ha_has_nothing():
    values, count = lh.fetch_live_histories(
        _ha(), _influx(), 18, 7
    )["indoor"]
    assert values == [20.0] * 18 and count == 18


def test_ha_failure_falls_back():
    ha = MagicMock()
    ha.get_history_bulk.side_effect = RuntimeError("boom")
    result = lh.fetch_live_histories(ha, _influx(), 18, 7)
    assert result["inlet"] == ([25.0] * 7, 18)


def test_partial_ha_history_loses_to_better_influx_coverage():
    ha = _ha(_records(INDOOR, [(15, 22.0)]))
    values, _ = lh.fetch_live_histories(ha, _influx(18), 18, 7)["indoor"]
    assert values == [20.0] * 18


def test_partial_ha_history_wins_over_empty_influx():
    ha = _ha(_records(INDOOR, [(15, 22.0)]))
    values, count = lh.fetch_live_histories(ha, _influx(0), 18, 7)["indoor"]
    assert count == 2 and values == pytest.approx([22.0] * 18)


def test_warning_when_no_source_has_data(caplog):
    with caplog.at_level(logging.WARNING):
        lh.fetch_live_histories(_ha(), _influx(0), 18, 7)
    assert f"No history for {INDOOR}" in caplog.text


def test_influx_only_skips_ha(monkeypatch):
    monkeypatch.setattr(config, "TRAINING_DATA_SOURCE", "influx")
    ha = _ha()
    lh.fetch_live_histories(ha, _influx(), 18, 7)
    ha.get_history_bulk.assert_not_called()


def test_ha_only_skips_influx(monkeypatch):
    monkeypatch.setattr(config, "TRAINING_DATA_SOURCE", "ha_history")
    influx = _influx()
    values, count = lh.fetch_live_histories(_ha(), influx, 18, 7)["indoor"]
    assert values == [21.0] * 18 and count == 0
    influx.fetch_indoor_history.assert_not_called()


def test_recent_readings_ha_first_influx_for_missing():
    defrost = "binary_sensor.defrost"
    ha = _ha(_records(defrost, [(100, "off"), (20, "on"), (10, "unavailable")]))
    influx = MagicMock()
    influx.fetch_recent_history.return_value = {INDOOR: [("t", 1.0)]}
    result = lh.fetch_recent_readings(ha, influx, [defrost, INDOOR, ""])
    assert [value for _, value in result[defrost]] == [0.0, 1.0]
    assert result[INDOOR] == [("t", 1.0)]
    influx.fetch_recent_history.assert_called_once_with(
        [INDOOR], lookback_minutes=120
    )
