"""Live status lines and the InfluxDB mapping page."""
import json
import os
import sys
from datetime import datetime, timedelta, timezone
from unittest.mock import MagicMock

import pytest

sys.path.insert(
    0, os.path.join(os.path.dirname(__file__), "..", "..", "dashboard")
)

from components import influx_mapping as page  # noqa: E402
from components import live_status as live  # noqa: E402
from src import influx_mapping  # noqa: E402

UTC = timezone.utc
NOW = datetime(2026, 11, 29, 12, 0, tzinfo=UTC)


@pytest.mark.parametrize(
    "states, level, fragment",
    [
        ({}, live.WARNING, "not reachable"),
        ({"sensor.b": {"state": "1"}}, live.ERROR, "does not exist"),
        ({"sensor.a": {"state": "unavailable"}}, live.WARNING, "unavailable"),
        (
            {
                "sensor.a": {
                    "state": "22.1",
                    "attributes": {"unit_of_measurement": "°C"},
                    "last_updated": "2026-11-29T11:57:00+00:00",
                }
            },
            live.OK,
            "22.1 °C (updated 3 min ago)",
        ),
    ],
)
def test_home_assistant_status(states, level, fragment):
    status = live.describe_ha(" sensor.a ", states, NOW)
    assert status[0] == level and fragment in status[1]


def test_influx_recent_status():
    service = MagicMock()
    service.fetch_series.return_value = [(NOW - timedelta(minutes=5), 21.5)]
    assert live.describe_influx_recent(service, "sensor.a", now=NOW) == (
        live.OK, "21.5 (5 min ago)",
    )
    service.fetch_series.return_value = []
    assert live.describe_influx_recent(service, "sensor.a")[0] == live.WARNING
    service.fetch_series.side_effect = RuntimeError("401")
    assert live.describe_influx_recent(service, "sensor.a") == (
        live.ERROR, "InfluxDB query failed: 401",
    )


def test_segment_status_reports_days_and_converted_value():
    segment = influx_mapping.parse_segments(
        [{"entity_id": "old", "until": "2026-03-03T00:00:00Z", "offset": -1}]
    )[0]
    service = MagicMock()
    service.query_series.return_value = [
        (datetime(2026, 3, 2, tzinfo=UTC), 20.0),
        (datetime(2026, 3, 3, tzinfo=UTC), 22.0),
    ]
    level, text = live.describe_segment(service, segment, NOW)
    assert level == live.OK
    assert text == (
        "Data on 2 days, 2026-03-01 to 2026-03-02, last value 21 (stored 22)"
    )
    service.query_series.return_value = []
    assert live.describe_segment(service, segment, NOW)[0] == live.ERROR


def test_segment_in_the_future_is_not_queried():
    segment = influx_mapping.parse_segments(
        [{"entity_id": "x", "from": "2027-01-01T00:00:00Z"}]
    )[0]
    service = MagicMock()
    assert live.describe_segment(service, segment, NOW)[0] == live.WARNING
    service.query_series.assert_not_called()


def test_every_filled_row_gets_a_status():
    rows = [
        {"entity_id": "a", "until": "2026-01-01 00:00", "field": "value"},
        {"entity_id": "", "field": "value"},
        {"entity_id": "b", "until": "nonsense"},
    ]
    result = page.row_statuses(rows, lambda segment: (live.OK, "fine"))
    assert [(number, status[0]) for number, _, status in result] == [
        (1, live.OK), (3, live.ERROR),
    ]


def test_rows_roundtrip():
    entries = page.rows_to_entries(
        [
            {
                "entity_id": " old ", "measurement": None, "field": "value",
                "tags": "a=1, b = 2", "from": "", "until": "2026-01-05 12:00",
                "offset": -0.2, "scale": 1.0,
            }
        ]
    )
    assert entries[0]["tags"] == {"a": "1", "b": "2"}
    assert "scale" not in entries[0]
    row = page.entries_to_rows(entries)[0]
    assert row["until"] == "2026-01-05 12:00" and row["offset"] == -0.2
    with pytest.raises(influx_mapping.MappingError):
        page.rows_to_entries([{"entity_id": "a", "tags": "broken"}])


def test_input_sensors_lists_read_ones_first_without_outputs():
    sensors = page.input_sensors(
        {
            "openweathermap_temp_entity": "weather.home",
            "indoor_temp_entity": "sensor.rt",
            "avg_other_rooms_temp_entity": "sensor.rt",
            "mae_entity": "sensor.mae",
            "tv_status_entity": "",
            "cycle_interval_minutes": 10,
        }
    )
    assert [(s["entity_id"], s["read"]) for s in sensors] == [
        ("sensor.rt", True), ("weather.home", False),
    ]


def test_settings_page_shows_status_below_entity_fields(monkeypatch, tmp_path):
    from streamlit.testing.v1 import AppTest

    options = tmp_path / "options.json"
    options.write_text(json.dumps({"indoor_temp_entity": "sensor.rt"}))

    def app():
        import settings_service
        from components import live_status, settings

        settings.fetch_addon_options = lambda: {
            "indoor_temp_entity": "sensor.rt"
        }
        live_status.ha_states = lambda: {"sensor.rt": {"state": "21.7"}}
        settings.render_settings()

    # AppTest runs the script in this process: restore what it replaces.
    from components import settings as settings_module

    monkeypatch.setattr(
        settings_module, "fetch_addon_options",
        settings_module.fetch_addon_options,
    )
    monkeypatch.setattr(live, "ha_states", live.ha_states)

    at = AppTest.from_function(app, default_timeout=60).run()
    assert not at.exception
    captions = [c.value for c in at.caption]
    assert "✅ Home Assistant: 21.7" in captions
    field = next(
        t for t in at.text_input
        if t.key == "settings_field_indoor_temp_entity"
    )
    field.set_value("sensor.typo").run()
    assert any(
        "'sensor.typo' does not exist" in c.value for c in at.caption
    )


def test_new_old_name_ends_where_the_current_name_begins():
    first = datetime(2026, 11, 28, 12, 5, tzinfo=UTC)
    service = MagicMock()
    service.query_series.side_effect = [
        [(datetime(2026, 11, 29, tzinfo=UTC), 1.0)], [(first, 1.0)],
    ]
    expected = (first - timedelta(minutes=5)).astimezone()
    assert page.suggested_until(
        service, "sensor.new", {"entity_id": "old"}
    ) == expected.strftime("%Y-%m-%d %H:%M")
    assert page.suggested_until(
        service, "sensor.new", {"entity_id": "new"}
    ) == ""
    service.query_series.side_effect = RuntimeError("down")
    assert page.suggested_until(
        service, "sensor.new", {"entity_id": "old"}
    ) == ""
