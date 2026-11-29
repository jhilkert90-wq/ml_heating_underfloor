"""
Live status lines which show whether an entered sensor actually delivers data.

Used below the entity fields on the Settings page (Home Assistant) and on the
InfluxDB Mapping page (InfluxDB).
"""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from typing import Any, Mapping

import streamlit as st

OK, WARNING, ERROR = "ok", "warning", "error"
_ICONS = {OK: "✅", WARNING: "⚠️", ERROR: "❌"}

#: Seconds between two automatic refreshes of the Home Assistant status.
REFRESH_SECONDS = 30
#: How far back an open-ended mapping entry is searched.
OPEN_SEARCH_DAYS = 1825
_QUERY_TIMEOUT_SECONDS = 20

Status = tuple[str, str]


def is_entity_key(key: str) -> bool:
    return key.endswith(("_entity", "_entity_id"))


def format_age(seconds: float) -> str:
    seconds = max(0, int(seconds))
    if seconds < 60:
        return f"{seconds} s ago"
    if seconds < 3600:
        return f"{seconds // 60} min ago"
    if seconds < 48 * 3600:
        return f"{seconds // 3600} h ago"
    return f"{seconds // 86400} d ago"


def format_value(value: float) -> str:
    return f"{round(value, 3):g}" if abs(value) < 1e6 else f"{value:.0f}"


@st.cache_data(ttl=10, show_spinner=False)
def ha_states() -> dict[str, Any]:
    """All Home Assistant states; empty if Home Assistant is not reachable."""
    try:
        from src.ha_client import create_ha_client

        return create_ha_client().get_all_states()
    except Exception:
        return {}


def describe_ha(
    entity_id: str,
    states: Mapping[str, Any],
    now: datetime | None = None,
) -> Status:
    """Current Home Assistant state of one entity."""
    entity_id = entity_id.strip()
    if not states:
        return WARNING, "Home Assistant is not reachable, status unknown."
    data = states.get(entity_id)
    if data is None:
        return ERROR, f"'{entity_id}' does not exist in Home Assistant."
    state = data.get("state")
    if state in (None, "", "unknown", "unavailable"):
        return WARNING, f"Entity exists, but its state is '{state}'."
    unit = (data.get("attributes") or {}).get("unit_of_measurement") or ""
    text = f"Home Assistant: {state} {unit}".rstrip()
    stamp = data.get("last_updated") or data.get("last_changed")
    try:
        moment = datetime.fromisoformat(str(stamp).replace("Z", "+00:00"))
        age = (now or datetime.now(timezone.utc)) - moment
        text += f" (updated {format_age(age.total_seconds())})"
    except (ValueError, TypeError):
        pass
    return OK, text


def describe_influx_recent(
    service: Any,
    entity_id: str,
    measurement: str | None = None,
    now: datetime | None = None,
) -> Status:
    """Latest InfluxDB value of the last 24 h, using the saved mapping."""
    now = now or datetime.now(timezone.utc)
    try:
        samples = service.fetch_series(
            entity_id,
            now - timedelta(hours=24),
            now,
            300,
            "last",
            default_measurement=measurement,
            timeout_seconds=_QUERY_TIMEOUT_SECONDS,
        )
    except Exception as exc:
        return ERROR, f"InfluxDB query failed: {exc}"
    if not samples:
        return WARNING, "No values in the last 24 h."
    moment, value = samples[-1]
    # Windows are stamped with their end, so the age is a lower bound.
    return OK, (
        f"{format_value(value)} "
        f"({format_age((now - moment).total_seconds())})"
    )


def describe_segment(
    service: Any, segment: Any, now: datetime | None = None
) -> Status:
    """How much data one mapping entry finds in its period."""
    now = now or datetime.now(timezone.utc)
    stop = min(segment.end or now, now)
    start = segment.start or stop - timedelta(days=OPEN_SEARCH_DAYS)
    if start >= stop:
        return WARNING, "The period lies in the future; nothing to read yet."
    try:
        samples = service.query_series(
            segment.selector,
            start,
            stop,
            86400,
            "last",
            timeout_seconds=_QUERY_TIMEOUT_SECONDS,
        )
    except Exception as exc:
        return ERROR, f"InfluxDB query failed: {exc}"
    if not samples:
        return ERROR, (
            "No data found. Check entity_id, measurement, field, tags and "
            "the period."
        )

    def day(moment: datetime) -> str:
        # A window stamped 00:00 belongs to the day before.
        return (moment - timedelta(seconds=1)).strftime("%Y-%m-%d")

    stored = samples[-1][1]
    used = stored * segment.scale + segment.offset
    text = (
        f"Data on {len(samples)} days, {day(samples[0][0])} to "
        f"{day(samples[-1][0])}, last value {format_value(used)}"
    )
    if used != stored:
        text += f" (stored {format_value(stored)})"
    return OK, text


def render_status(status: Status, prefix: str = "") -> None:
    level, text = status
    st.caption(f"{_ICONS[level]} {prefix}{text}")


def _ha_status_body(entity_id: str) -> None:
    if entity_id.strip():
        render_status(describe_ha(entity_id, ha_states()))
    else:
        st.caption("— not configured")


def render_ha_status(entity_id: str) -> None:
    """Status line below an entity field, refreshed while the page is open."""
    fragment = getattr(st, "fragment", None)
    if fragment is None:  # Streamlit < 1.37: refreshed on each interaction
        _ha_status_body(entity_id)
    else:
        fragment(run_every=REFRESH_SECONDS)(_ha_status_body)(entity_id)
