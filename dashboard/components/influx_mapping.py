"""
ML Heating Dashboard - InfluxDB sensor mapping.

Assigns differently named InfluxDB history to the configured input sensors.
"""

from __future__ import annotations

import math
from datetime import datetime, timedelta, timezone
from typing import Any, Mapping

import pandas as pd
import streamlit as st

from components.live_status import (
    ERROR,
    OPEN_SEARCH_DAYS,
    describe_ha,
    describe_influx_recent,
    describe_segment,
    ha_states,
    render_status,
)
from settings_service import fetch_addon_options, load_local_options
from src import config, influx_mapping
from src.influx_mapping import MappingError
from src.influx_service import InfluxService

#: Options whose history is actually read from InfluxDB.
INFLUX_READ_KEYS = (
    "indoor_temp_entity",
    "outdoor_temp_entity",
    "outlet_temp_entity",
    "actual_target_outlet_temp_entity",
    "inlet_temp_entity",
    "flow_rate_entity",
    "power_consumption_entity",
    "thermal_power_entity",
    "pv_power_entity",
    "wind_speed_entity",
    "living_room_temp_entity",
    "fireplace_status_entity",
    "tv_status_entity",
    "dhw_status_entity",
    "defrost_status_entity",
    "disinfection_status_entity",
    "dhw_boost_heater_entity",
    "heat_forecast_electricity_counter_entity",
    "heat_forecast_thermal_counter_entity",
    "heat_forecast_dhw_counter_entity",
    "heat_forecast_standby_counter_entity",
    "heat_forecast_defrost_electricity_counter_entity",
    "heat_forecast_defrost_thermal_counter_entity",
)

#: Entities which the add-on writes itself.
_OUTPUT_KEYS = frozenset(
    {"target_outlet_temp_entity", "mae_entity", "rmse_entity"}
)

_COLUMNS = (
    "entity_id", "measurement", "field", "tags",
    "from", "until", "offset", "scale",
)
_TIME_FORMAT = "%Y-%m-%d %H:%M"


def input_sensors(options: Mapping[str, Any]) -> list[dict[str, Any]]:
    """Configured input entities, those read from InfluxDB first."""
    sensors: dict[str, dict[str, Any]] = {}
    for key, value in options.items():
        if not key.endswith(("_entity", "_entity_id")) or key in _OUTPUT_KEYS:
            continue
        if not isinstance(value, str) or "." not in value.strip():
            continue
        entry = sensors.setdefault(
            value.strip(),
            {"entity_id": value.strip(), "keys": [], "read": False},
        )
        entry["keys"].append(key)
        entry["read"] = entry["read"] or key in INFLUX_READ_KEYS

    def order(sensor: dict[str, Any]) -> tuple:
        positions = [
            INFLUX_READ_KEYS.index(key)
            for key in sensor["keys"]
            if key in INFLUX_READ_KEYS
        ]
        return (min(positions, default=len(INFLUX_READ_KEYS)), sensor["keys"][0])

    return sorted(sensors.values(), key=order)


def _blank(value: Any) -> bool:
    if value is None:
        return True
    if isinstance(value, float) and math.isnan(value):
        return True
    return isinstance(value, str) and not value.strip()


def _parse_tags(text: str) -> dict[str, str]:
    tags: dict[str, str] = {}
    for part in text.split(","):
        if not part.strip():
            continue
        name, separator, value = part.partition("=")
        if not separator or not name.strip() or not value.strip():
            raise MappingError(
                f"Tags must look like name=value, name2=value2 (got '{part}')."
            )
        tags[name.strip()] = value.strip()
    return tags


def rows_to_entries(rows: list[Mapping[str, Any]]) -> list[dict[str, Any]]:
    """Editor rows to mapping file entries (empty rows are dropped)."""
    entries = []
    for row in rows:
        entry: dict[str, Any] = {}
        for column in ("entity_id", "measurement", "field"):
            if not _blank(row.get(column)):
                entry[column] = str(row[column]).strip()
        if not _blank(row.get("tags")):
            entry["tags"] = _parse_tags(str(row["tags"]))
        for column in ("from", "until"):
            if not _blank(row.get(column)):
                moment = influx_mapping.parse_time(str(row[column]), column)
                entry[column] = moment.astimezone().isoformat()
        for column, default in (("offset", 0.0), ("scale", 1.0)):
            value = row.get(column)
            if not _blank(value) and value != default:
                entry[column] = value
        # A row holding nothing but the prefilled field name is empty.
        if entry and entry != {"field": "value"}:
            entries.append(entry)
    return entries


def entries_to_rows(
    entries: list[Mapping[str, Any]],
) -> list[dict[str, Any]]:
    """Mapping file entries to editor rows (times in local time)."""
    rows = []
    for entry in entries:
        times = {}
        for column in ("from", "until"):
            moment = influx_mapping.parse_time(entry.get(column), column)
            times[column] = (
                moment.astimezone().strftime(_TIME_FORMAT) if moment else ""
            )
        rows.append(
            {
                "entity_id": entry.get("entity_id") or "",
                "measurement": entry.get("measurement") or "",
                "field": entry.get("field") or "value",
                "tags": ", ".join(
                    f"{k}={v}" for k, v in (entry.get("tags") or {}).items()
                ),
                **times,
                "offset": float(entry.get("offset", 0.0)),
                "scale": float(entry.get("scale", 1.0)),
            }
        )
    return rows


def preview_chain(
    service: Any,
    entity_id: str,
    entries: list[Mapping[str, Any]],
    days: int,
    now: datetime | None = None,
) -> tuple[pd.DataFrame, list[dict[str, Any]]]:
    """
    Read the chained history as the add-on would.

    Returns the samples (``time``, ``value``, ``source``) and one summary per
    queried period.
    """
    segments = influx_mapping.parse_segments(list(entries))
    stop = now or datetime.now(timezone.utc)
    start = stop - timedelta(days=days)
    every = 300 if days <= 3 else 3600 if days <= 62 else 86400
    measurement = _default_measurement(entity_id)
    pieces = influx_mapping.resolve_pieces(
        entity_id, segments, start, stop,
        default_measurement=measurement, grid_seconds=every,
    )
    frames, summary = [], []
    for piece in pieces:
        selector = piece.selector
        source = " / ".join(
            part
            for part in (
                selector.measurement,
                selector.entity_id,
                None if selector.field == "value" else selector.field,
                ", ".join(f"{k}={v}" for k, v in selector.tags),
            )
            if part
        )
        row: dict[str, Any] = {
            "source": source,
            "from": piece.start.astimezone().strftime(_TIME_FORMAT),
            "until": piece.stop.astimezone().strftime(_TIME_FORMAT),
            "values": 0,
            "first value": "",
            "last value": "",
            "mean": None,
            "error": "",
        }
        try:
            samples = [
                (moment, value * piece.scale + piece.offset)
                for moment, value in service.query_series(
                    selector, piece.start, piece.stop, every,
                    "last" if measurement else "mean",
                )
            ]
        except Exception as exc:  # shown to the user
            row["error"] = str(exc)
            samples = []
        if samples:
            values = [value for _, value in samples]
            row.update(
                {
                    "values": len(values),
                    "first value": samples[0][0]
                    .astimezone().strftime(_TIME_FORMAT),
                    "last value": samples[-1][0]
                    .astimezone().strftime(_TIME_FORMAT),
                    "mean": round(sum(values) / len(values), 3),
                }
            )
            frames.append(
                pd.DataFrame(
                    {
                        "time": [m.astimezone() for m, _ in samples],
                        "value": values,
                        "source": source,
                    }
                )
            )
        summary.append(row)
    data = (
        pd.concat(frames, ignore_index=True)
        if frames
        else pd.DataFrame(columns=["time", "value", "source"])
    )
    return data, summary


def _counter_entities() -> frozenset[str]:
    names = (
        "ELECTRICITY", "THERMAL", "DHW", "STANDBY",
        "DEFROST_ELECTRICITY", "DEFROST_THERMAL",
    )
    return frozenset(
        value
        for value in (
            getattr(config, f"HEAT_FORECAST_{name}_COUNTER_ENTITY_ID", "")
            for name in names
        )
        if value
    )


def _current_options() -> dict[str, Any]:
    try:
        return fetch_addon_options()
    except Exception:
        return load_local_options()


@st.cache_resource(show_spinner=False)
def _service() -> InfluxService:
    return InfluxService(config.INFLUX_URL, config.INFLUX_TOKEN, config.INFLUX_ORG)


def _default_measurement(entity_id: str) -> str | None:
    if entity_id in _counter_entities():
        return InfluxService._forecast_measurement(entity_id)
    return None


@st.cache_data(ttl=60, show_spinner=False)
def _recent_status(
    entity_ids: tuple[str, ...], mapping_stamp: str
) -> dict[str, tuple[str, str]]:
    """Latest InfluxDB value per sensor (``mapping_stamp`` busts the cache)."""
    result: dict[str, tuple[str, str]] = {}
    errors = 0
    for entity_id in entity_ids:
        if errors >= 2:  # do not wait for every sensor of a dead server
            result[entity_id] = (ERROR, "not checked (InfluxDB errors)")
            continue
        result[entity_id] = describe_influx_recent(
            _service(), entity_id, _default_measurement(entity_id)
        )
        errors = errors + 1 if result[entity_id][0] == ERROR else 0
    return result


@st.cache_data(ttl=60, show_spinner=False)
def _segment_status(segment: influx_mapping.Segment) -> tuple[str, str]:
    return describe_segment(_service(), segment)


def row_statuses(
    rows: list[Mapping[str, Any]],
    check: Any,
) -> list[tuple[int, str, tuple[str, str]]]:
    """``(row number, label, status)`` for every filled editor row."""
    result = []
    for number, row in enumerate(rows, start=1):
        try:
            entries = rows_to_entries([row])
            if not entries:
                continue
            segment = influx_mapping.parse_segment(entries[0])
        except MappingError as exc:
            result.append((number, "", (ERROR, str(exc))))
            continue
        selector = segment.selector
        label = selector.entity_id or selector.measurement or "tags"
        result.append((number, label, check(segment)))
    return result


def _render_live_status(
    entity_id: str, rows: list[Mapping[str, Any]], saved: str
) -> None:
    st.markdown("**Live status**")
    render_status(describe_ha(entity_id, ha_states()))
    with st.spinner("Checking InfluxDB ..."):
        render_status(
            _recent_status((entity_id,), saved)[entity_id],
            "InfluxDB with the saved mapping, last 24 h: ",
        )
        statuses = row_statuses(rows, _segment_status)
    for number, label, status in statuses:
        name = f" '{label}'" if label else ""
        render_status(status, f"Row {number}{name}: ")
    if not statuses:
        st.caption("Add a row to see here whether it finds data.")
    if st.button("Refresh status", key="influx_map_refresh"):
        _recent_status.clear()
        _segment_status.clear()
        ha_states.clear()
        st.rerun()


def first_seen(
    service: Any, entity_id: str, now: datetime | None = None
) -> datetime | None:
    """First InfluxDB value stored under the entity's own name (about 5 min)."""
    selector = influx_mapping.Selector(
        entity_id=influx_mapping.short_id(entity_id),
        measurement=_default_measurement(entity_id),
    )
    now = now or datetime.now(timezone.utc)
    days = service.query_series(
        selector, now - timedelta(days=OPEN_SEARCH_DAYS), now, 86400, "last",
        timeout_seconds=30,
    )
    if not days:
        return None
    day_end = days[0][0]
    samples = service.query_series(
        selector, day_end - timedelta(days=1), day_end, 300, "last",
        timeout_seconds=30,
    )
    # Windows are stamped with their end.
    return samples[0][0] - timedelta(minutes=5) if samples else None


def suggested_until(
    service: Any, entity_id: str, hit: Mapping[str, str]
) -> str:
    """'until' for a newly added old name: where the current name begins."""
    if hit.get("entity_id") == influx_mapping.short_id(entity_id):
        return ""
    try:
        moment = first_seen(service, entity_id)
    except Exception:
        return ""
    return moment.astimezone().strftime(_TIME_FORMAT) if moment else ""


def _render_search(entity_id: str, rows_key: str, revision_key: str) -> None:
    st.subheader("1. Find existing data in InfluxDB")
    columns = st.columns([3, 1, 1])
    term = columns[0].text_input(
        "Part of the old name (entity_id or measurement)",
        key="influx_map_term",
    )
    days = 730
    if str(config.INFLUX_VERSION).lower() != "v1":
        days = columns[1].number_input(
            "Search days back", 1, 3650, 730, key="influx_map_search_days"
        )
    if columns[2].button("Search", key="influx_map_search"):
        try:
            with st.spinner("Searching InfluxDB ..."):
                st.session_state["influx_map_hits"] = _service().search_series(
                    term, days=int(days)
                )
        except Exception as exc:
            st.session_state.pop("influx_map_hits", None)
            st.error(f"InfluxDB search failed: {exc}")

    hits = st.session_state.get("influx_map_hits")
    if hits is None:
        return
    if not hits:
        st.info("Nothing found.")
        return
    st.caption(f"{len(hits)} series found (at most 500 are listed).")
    st.dataframe(pd.DataFrame(hits), hide_index=True)
    choice = st.selectbox(
        "Series to assign",
        range(len(hits)),
        format_func=lambda i: (
            f"{hits[i]['entity_id'] or '(no entity_id)'}  |  "
            f"measurement {hits[i]['measurement']}  |  field {hits[i]['field']}"
        ),
        key="influx_map_choice",
    )
    if st.button(f"Add to {entity_id}", key="influx_map_add"):
        new_row = entries_to_rows([hits[choice]])[0]
        new_row["until"] = suggested_until(_service(), entity_id, hits[choice])
        st.session_state[rows_key] = st.session_state[
            f"{rows_key}_edited"
        ] + [new_row]
        st.session_state[f"{rows_key}_edited"] = st.session_state[rows_key]
        # A new widget key makes the editor show the changed rows.
        st.session_state[revision_key] += 1
        st.rerun()


def render_influx_mapping() -> None:
    st.header("InfluxDB Mapping")
    st.write(
        "Use this page when your existing InfluxDB history is stored under "
        "other names than your current sensors. Outside the periods listed "
        "here, a sensor is read under its own name."
    )
    path = influx_mapping.mapping_path()
    st.caption(
        f"InfluxDB {config.INFLUX_VERSION} · {config.INFLUX_URL} · "
        f"bucket/database '{config.INFLUX_BUCKET}' · file {path}"
    )
    source = str(config.TRAINING_DATA_SOURCE).lower()
    if source == "ha_history":
        st.warning(
            "training_data_source is 'ha_history': InfluxDB is not read for "
            "training or live control, so this mapping has little effect."
        )
    elif source == "auto":
        st.info(
            "The mapping affects InfluxDB reads only. With "
            "training_data_source 'auto', live control reads the Home "
            "Assistant history first; calibration reads InfluxDB first."
        )
    try:
        document = influx_mapping.read_document(path)
    except MappingError as exc:
        st.error(f"{exc}\n\nFix or delete the file; it is currently ignored.")
        return
    stored = document.get("sensors", {})

    sensors = input_sensors(_current_options())
    known = {sensor["entity_id"] for sensor in sensors}
    sensors += [
        {"entity_id": entity_id, "keys": ["not configured"], "read": False}
        for entity_id in stored
        if entity_id not in known
    ]
    if not sensors:
        st.warning("No input sensors are configured.")
        return
    by_id = {sensor["entity_id"]: sensor for sensor in sensors}

    saved = repr(stored)
    with st.spinner("Checking all sensors ..."):
        states = ha_states()
        recent = _recent_status(
            tuple(s["entity_id"] for s in sensors if s["read"]), saved
        )
    icons = {"ok": "✅", "warning": "⚠️", "error": "❌"}

    def cell(status: tuple[str, str] | None) -> str:
        return f"{icons[status[0]]} {status[1]}" if status else "–"

    def ha_cell(sensor_id: str) -> str:
        level, text = describe_ha(sensor_id, states)
        if states and sensor_id not in states:
            text = "not found"
        return cell((level, text.removeprefix("Home Assistant: ")))

    st.dataframe(
        pd.DataFrame(
            [
                {
                    "sensor": sensor["entity_id"],
                    "Home Assistant now": ha_cell(sensor["entity_id"]),
                    "InfluxDB (last 24 h)": cell(
                        recent.get(sensor["entity_id"])
                    ),
                    "setting": ", ".join(sensor["keys"]),
                    "mapped names": len(stored.get(sensor["entity_id"], [])),
                }
                for sensor in sensors
            ]
        ),
        hide_index=True,
    )
    st.caption(
        "'–' under InfluxDB: the add-on does not read this sensor from "
        "InfluxDB."
    )

    entity_id = st.selectbox(
        "Sensor",
        list(by_id),
        format_func=lambda e: f"{', '.join(by_id[e]['keys'])}  ({e})",
        key="influx_map_sensor",
    )
    if not by_id[entity_id]["read"]:
        st.info(
            "The add-on currently does not read this sensor's history from "
            "InfluxDB."
        )

    rows_key = f"influx_map_rows_{entity_id}"
    revision_key = f"{rows_key}_revision"
    if rows_key not in st.session_state:
        st.session_state[rows_key] = entries_to_rows(stored.get(entity_id, []))
        st.session_state[revision_key] = 0
    st.session_state.setdefault(
        f"{rows_key}_edited", st.session_state[rows_key]
    )

    editor_key = (
        f"influx_map_editor_{entity_id}_{st.session_state[revision_key]}"
    )
    if editor_key not in st.session_state:
        # Streamlit drops the editor's state when it is not shown (other
        # sensor or page): continue from the last edited rows.
        st.session_state[rows_key] = st.session_state[f"{rows_key}_edited"]

    search_area = st.container()

    st.subheader("2. Names and periods")
    timezone_name = datetime.now().astimezone().strftime("%Z, UTC%z")
    st.caption(
        f"Times are local ({timezone_name}) as YYYY-MM-DD HH:MM; empty means "
        "unlimited. 'until' is the moment of the change to the next name. "
        "Value used = stored value × scale + offset. Periods must not overlap."
    )
    frame = pd.DataFrame(st.session_state[rows_key], columns=list(_COLUMNS))
    for column in ("offset", "scale"):
        frame[column] = frame[column].astype(float)
    for column in _COLUMNS[:6]:
        frame[column] = frame[column].astype(str)
    edited = st.data_editor(
        frame,
        num_rows="dynamic",
        hide_index=True,
        key=editor_key,
        column_config={
            "entity_id": st.column_config.TextColumn("entity_id (old name)"),
            "measurement": st.column_config.TextColumn("measurement"),
            "field": st.column_config.TextColumn("field", default="value"),
            "tags": st.column_config.TextColumn("tags (name=value, ...)"),
            "from": st.column_config.TextColumn("from"),
            "until": st.column_config.TextColumn("until"),
            "offset": st.column_config.NumberColumn(
                "offset", default=0.0, format="%.3f"
            ),
            "scale": st.column_config.NumberColumn(
                "scale", default=1.0, format="%.6g"
            ),
        },
    )
    current_rows = edited.to_dict("records")
    st.session_state[f"{rows_key}_edited"] = current_rows

    with search_area:
        _render_search(entity_id, rows_key, revision_key)

    _render_live_status(entity_id, current_rows, saved)

    try:
        entries = rows_to_entries(current_rows)
        segments = influx_mapping.parse_segments(entries)
    except MappingError as exc:
        st.error(str(exc))
        return
    if segments and segments[-1].end is None:
        st.warning(
            "The newest row has no 'until': from its start on, only that row "
            f"is read and the current name of {entity_id} is not used. Set "
            "'until' to the moment of the change."
        )

    st.subheader("3. Check and save")
    days = st.slider(
        "Preview period (days back)", 1, 730, 60, key="influx_map_days"
    )
    columns = st.columns(2)
    preview = columns[0].button("Preview", key="influx_map_preview")
    if columns[1].button("Save", type="primary", key="influx_map_save"):
        try:
            influx_mapping.save_sensor(entity_id, entries, path)
        except MappingError as exc:
            st.error(str(exc))
        else:
            st.session_state.pop(rows_key, None)
            st.session_state.pop(f"{rows_key}_edited", None)
            st.session_state["influx_map_saved"] = entity_id
            _recent_status.clear()
            st.rerun()
    if st.session_state.pop("influx_map_saved", None) == entity_id:
        st.success(
            f"Saved mapping for {entity_id}. It is used from the next query "
            "on; no restart needed. Run a calibration to learn from the older "
            "data."
        )

    if preview:
        try:
            with st.spinner("Reading InfluxDB ..."):
                data, summary = preview_chain(
                    _service(), entity_id, entries, days
                )
        except Exception as exc:
            st.error(f"Preview failed: {exc}")
            return
        st.dataframe(pd.DataFrame(summary), hide_index=True)
        if data.empty:
            st.warning("No values in this period.")
            return
        import plotly.express as px

        st.plotly_chart(
            px.line(data, x="time", y="value", color="source"),
            use_container_width=True,
        )
