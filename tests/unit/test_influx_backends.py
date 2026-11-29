"""InfluxDB 1.x backend and mapped sensors in InfluxService."""
import json
from datetime import datetime, timedelta, timezone
from unittest.mock import MagicMock, patch

import pandas as pd
import pytest

from src import config, influx_mapping, influx_v1
from src.influx_mapping import Selector
from src.influx_service import InfluxService

UTC = timezone.utc
START = datetime(2026, 1, 1, tzinfo=UTC)
STOP = START + timedelta(hours=1)


@pytest.fixture(autouse=True)
def settings(monkeypatch, tmp_path):
    monkeypatch.setattr(config, "INFLUX_BUCKET", "home_assistant/autogen")
    monkeypatch.setattr(
        config, "INFLUX_MAPPING_FILE", str(tmp_path / "map.json")
    )
    monkeypatch.setattr(config, "HISTORY_STEP_MINUTES", 10)


def _response(*documents, status=200):
    response = MagicMock(status_code=status)
    response.text = "\n".join(json.dumps(d) for d in documents)
    response.json.return_value = documents[0] if documents else {}
    return response


def _series(*rows, name="°C"):
    return {
        "results": [
            {
                "series": [
                    {
                        "name": name,
                        "columns": ["time", "value"],
                        "values": [list(row) for row in rows],
                    }
                ]
            }
        ]
    }


def _v1_service():
    service = InfluxService("http://db:8086", "", None, version="v1")
    service.v1.session = MagicMock()
    return service


def test_query_escapes_names_and_uses_retention_policy():
    query = influx_v1.build_series_query(
        Selector(entity_id="a'b\\c", measurement='m"x', tags=(("t", "v"),)),
        "autogen", START, STOP, 300, "max",
    )
    assert 'FROM "autogen"."m\\"x"' in query
    assert "\"entity_id\" = 'a\\'b\\\\c'" in query
    assert "\"t\" = 'v'" in query
    assert 'max("value")' in query
    assert query.endswith("GROUP BY time(300s) fill(none)")


def test_query_without_measurement_searches_all():
    query = influx_v1.build_series_query(
        Selector(entity_id="x"), None, START, STOP
    )
    assert "FROM /.*/ WHERE" in query and "GROUP BY" not in query


def test_unknown_aggregation_is_not_injected():
    query = influx_v1.build_series_query(
        Selector(entity_id="x"), None, START, STOP, 60, "drop"
    )
    assert 'mean("value")' in query


def test_v1_selected_and_has_no_flux_client():
    service = InfluxService("http://db:8086", "", None, version="v1")
    assert service.version == "v1" and service.query_api is None
    service.close()


def _names(*names):
    return {"results": [{"series": [
        {"name": "measurements", "columns": ["name"],
         "values": [[n] for n in names]},
    ]}]}


def test_v1_asks_each_measurement_and_stamps_window_end():
    service = _v1_service()
    epoch = int(START.timestamp() * 1000)
    service.v1.session.post.side_effect = [
        _response(_names("°C", "other")),
        _response(_series((epoch, 1.0), (epoch + 300000, None))),
        _response(_series((epoch, 3.0), name="other")),
    ]
    rows = service.query_series(Selector(entity_id="x"), START, STOP, 300)
    assert rows == [(START + timedelta(minutes=5), 2.0)]
    queries = [
        c.kwargs["data"]["q"]
        for c in service.v1.session.post.call_args_list
    ]
    assert queries[0] == "SHOW MEASUREMENTS WHERE \"entity_id\" = 'x'"
    assert '"autogen"."°C"' in queries[1]
    assert '"autogen"."other"' in queries[2]


def test_v1_booleans_are_aggregated_locally():
    service = _v1_service()
    epoch = int(START.timestamp() * 1000)
    error = {"results": [{"error": "unsupported mean iterator type: boolean"}]}
    service.v1.session.post.side_effect = [
        _response(error),
        _response(_series((epoch + 1000, True), (epoch + 2000, False))),
    ]
    rows = service.query_series(
        Selector(entity_id="x", measurement="m"), START, STOP, 300
    )
    assert rows == [(START + timedelta(minutes=5), 0.5)]


@pytest.mark.parametrize(
    "response",
    [
        _response({"error": "authorization failed"}, status=401),
        _response({"results": [{"error": "database not found"}]}),
    ],
)
def test_v1_errors_are_raised(response):
    service = _v1_service()
    service.v1.session.post.return_value = response
    with pytest.raises(influx_v1.InfluxV1Error):
        service.query_series(Selector(entity_id="x"), START, STOP)


def test_v1_write_sends_line_protocol():
    service = _v1_service()
    service.v1.session.post.return_value = MagicMock(status_code=204)
    service.write_feature_importances({"a": 0.5}, bucket="features/one_week")
    call = service.v1.session.post.call_args
    assert call.args[0].endswith("/write")
    assert call.kwargs["params"] == {
        "db": "features", "precision": "ns", "rp": "one_week",
    }
    assert call.kwargs["data"].startswith(b"feature_importance")


def _v2_service():
    with patch("src.influx_service.InfluxDBClient"):
        return InfluxService("http://db", "token", "org", version="v2")


def test_v2_unmapped_sensor_keeps_the_original_query():
    service = _v2_service()
    service.query_api.query_data_frame.return_value = pd.DataFrame()
    service.fetch_history("sensor.new", 3, 1.0)
    query = service.query_api.query_data_frame.call_args.args[0]
    assert 'r["entity_id"] == "new"' in query and "toFloat" not in query


def test_v2_mapped_sensor_queries_each_name():
    influx_mapping.save_sensor(
        "sensor.new",
        [
            {
                "entity_id": 'old"${x}',
                "measurement": "°C",
                "until": (
                    datetime.now(UTC) - timedelta(minutes=30)
                ).isoformat(),
            }
        ],
    )
    service = _v2_service()
    service.query_api.query_data_frame.return_value = pd.DataFrame()
    assert service.fetch_history("sensor.new", 6, 1.5) == [1.5] * 6
    queries = [
        c.args[0] for c in service.query_api.query_data_frame.call_args_list
    ]
    assert len(queries) == 2
    assert 'r["entity_id"] == "old\\"\\${x}"' in queries[0]
    assert 'r["_measurement"] == "°C"' in queries[0]
    assert "toFloat()" in queries[0]
    assert 'r["entity_id"] == "new"' in queries[1]


def test_training_data_merges_chained_sensor_with_plain_ones():
    now = datetime.now(UTC).replace(microsecond=0)
    influx_mapping.save_sensor(
        "sensor.new",
        [{"entity_id": "old", "until": (now - timedelta(hours=1)).isoformat(),
          "offset": 1.0}],
    )
    service = _v2_service()
    plain = pd.DataFrame({"_time": [now], "other": [5.0]})
    old = pd.DataFrame(
        {"_time": [now - timedelta(hours=2)], "_value": [20.0]}
    )
    new = pd.DataFrame({"_time": [now], "_value": [22.0]})
    service.query_api.query_data_frame.side_effect = [plain, old, new]
    result = service.get_training_data(
        3, entity_ids=["sensor.new", "sensor.other"]
    )
    assert list(result["new"]) == [21.0, 22.0]
    assert result["other"].iloc[-1] == 5.0
    assert result["_time"].is_monotonic_increasing


def test_one_failing_period_keeps_the_others():
    service = _v2_service()
    segments = influx_mapping.parse_segments(
        [{"entity_id": "old", "until": "2026-01-01T00:30:00Z"}]
    )
    service.query_api.query_data_frame.side_effect = [
        RuntimeError("boom"),
        pd.DataFrame({"_time": [STOP], "_value": [2.0]}),
    ]
    assert service.fetch_series(
        "sensor.new", START, STOP, segments=segments
    ) == [(STOP, 2.0)]


def test_v1_search_combines_measurements_entities_and_fields():
    service = _v1_service()
    fields = {"results": [{"series": [
        {"name": "°C", "columns": ["fieldKey"], "values": [["value"]]},
        {"name": "plain", "columns": ["fieldKey"], "values": [["x"]]},
    ]}]}
    tags = {"results": [{"series": [
        {"name": "°C", "columns": ["key", "value"],
         "values": [["entity_id", "rt_alt"]]},
    ]}]}
    service.v1.session.post.side_effect = [
        _response(fields), _response(tags),
    ]
    assert service.search_series("RT_") == [
        {"measurement": "°C", "entity_id": "rt_alt", "field": "value"}
    ]


@pytest.mark.parametrize(
    "version, bucket, expected",
    [
        ("v1", "ml/autogen", "ml_shadow/autogen"),
        ("v1", "ml_shadow/autogen", "ml_shadow/autogen"),
        ("v1", "ml", "ml_shadow"),
        ("v2", "ml", "ml_shadow"),
    ],
)
def test_shadow_suffix_goes_to_the_database(
    monkeypatch, version, bucket, expected
):
    monkeypatch.setattr(config, "SHADOW_MODE", True)
    service = _v1_service() if version == "v1" else _v2_service()
    assert service._get_generated_metrics_bucket(bucket) == expected


def test_v1_search_lists_fields_of_the_configured_retention_policy(
    monkeypatch,
):
    monkeypatch.setattr(config, "INFLUX_BUCKET", "ha/long term")
    service = _v1_service()
    queries = []

    def query(statement, database, timeout=None):
        queries.append((statement, database))
        return []

    monkeypatch.setattr(service.v1, "query", query)
    service.search_series("rt")
    assert queries[0] == ('SHOW FIELD KEYS FROM "long term"./.*/', "ha")
