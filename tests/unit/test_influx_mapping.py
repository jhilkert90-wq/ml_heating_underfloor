"""Sensor mapping for differently named InfluxDB history."""
import json
from datetime import datetime, timedelta, timezone

import pytest

from src import influx_mapping as m

UTC = timezone.utc
START = datetime(2026, 1, 1, tzinfo=UTC)
STOP = datetime(2026, 1, 11, tzinfo=UTC)


def _entry(name="old", **extra):
    return {"entity_id": name, **extra}


def test_pieces_chain_old_and_new_names():
    segments = m.parse_segments(
        [_entry(until="2026-01-05T00:00:00+00:00", offset=-0.2)]
    )
    pieces = m.resolve_pieces("sensor.new", segments, START, STOP)
    assert [(p.selector.entity_id, p.offset) for p in pieces] == [
        ("old", -0.2),
        ("new", 0.0),
    ]
    assert pieces[0].stop == pieces[1].start == datetime(2026, 1, 5, tzinfo=UTC)


def test_gaps_use_the_current_name_and_default_measurement():
    segments = m.parse_segments(
        [
            _entry(
                "a",
                **{"from": "2026-01-03T00:00:00Z", "until": "2026-01-04T00:00:00Z"},
            )
        ]
    )
    pieces = m.resolve_pieces(
        "sensor.new", segments, START, STOP, default_measurement="kWh"
    )
    assert [p.selector.entity_id for p in pieces] == ["new", "a", "new"]
    assert pieces[0].selector.measurement == "kWh"
    assert pieces[1].selector.measurement is None


def test_boundaries_follow_the_aggregation_grid():
    segments = m.parse_segments([_entry(until="2026-01-05T00:07:00Z")])
    pieces = m.resolve_pieces(
        "sensor.new", segments, START, STOP, grid_seconds=300
    )
    assert pieces[0].stop == datetime(2026, 1, 5, 0, 5, tzinfo=UTC)


def test_segment_outside_the_range_is_ignored():
    segments = m.parse_segments([_entry(until="2025-01-01T00:00:00Z")])
    pieces = m.resolve_pieces("sensor.new", segments, START, STOP)
    assert [(p.selector.entity_id, p.start, p.stop) for p in pieces] == [
        ("new", START, STOP)
    ]


@pytest.mark.parametrize(
    "entries",
    [
        [{}],
        [{"field": "value"}],
        [_entry(scale=0)],
        [_entry(offset="abc")],
        [_entry(offset=float("nan"))],
        [_entry(until="yesterday")],
        [_entry(**{"from": "2026-02-01", "until": "2026-01-01"})],
        [_entry("a"), _entry("b")],
        [_entry(tags={"entity_id": "x"})],
        [_entry("a\nb")],
    ],
)
def test_invalid_entries_are_rejected(entries):
    with pytest.raises(m.MappingError):
        m.parse_segments(entries)


def test_adjacent_periods_are_allowed():
    border = "2026-01-05T00:00:00Z"
    assert len(
        m.parse_segments(
            [_entry("b", **{"from": border}), _entry("a", until=border)]
        )
    ) == 2


def test_save_load_and_remove(tmp_path):
    path = str(tmp_path / "sub" / "map.json")
    assert m.load_mappings(path) == {}
    m.save_sensor("sensor.new", [_entry()], path)
    m.save_sensor("sensor.other", [_entry("x")], path)
    assert set(m.load_mappings(path)) == {"sensor.new", "sensor.other"}
    assert m.segments_for("new", path)[0].selector.entity_id == "old"
    m.save_sensor("sensor.new", [], path)
    assert set(m.load_mappings(path)) == {"sensor.other"}


def test_invalid_save_keeps_the_file(tmp_path):
    path = tmp_path / "map.json"
    m.save_sensor("sensor.new", [_entry()], str(path))
    before = path.read_text()
    with pytest.raises(m.MappingError):
        m.save_sensor("sensor.new", [_entry("a"), _entry("b")], str(path))
    assert path.read_text() == before


def test_broken_file_is_ignored_but_not_overwritten(tmp_path):
    path = tmp_path / "map.json"
    path.write_text("{broken")
    assert m.load_mappings(str(path)) == {}
    with pytest.raises(m.MappingError):
        m.save_sensor("sensor.new", [_entry()], str(path))
    assert path.read_text() == "{broken"


def test_changed_file_is_reloaded(tmp_path):
    path = tmp_path / "map.json"
    path.write_text(json.dumps({"sensors": {"sensor.a": [_entry()]}}))
    assert "sensor.a" in m.load_mappings(str(path))
    path.write_text(json.dumps({"sensors": {"sensor.bb": [_entry()]}}))
    assert "sensor.bb" in m.load_mappings(str(path))


def test_time_without_offset_is_local_time():
    local = datetime(2026, 1, 5, 12, 0)
    assert m.parse_time("2026-01-05 12:00") == local.astimezone(UTC)
    assert m.parse_time("") is None
    assert m.parse_time(None) is None
    assert m.parse_time("2026-01-05T12:00:00+01:00") == datetime(
        2026, 1, 5, 11, 0, tzinfo=UTC
    ) + timedelta()
