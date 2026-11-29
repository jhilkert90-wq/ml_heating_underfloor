"""
Sensor history for the live control loop.

``TRAINING_DATA_SOURCE`` selects where the history comes from:

* ``"auto"``       – Home Assistant history first, InfluxDB as fallback
* ``"ha_history"`` – only the HA history API
* ``"influx"``     – only InfluxDB

The HA recorder already holds a sensor which InfluxDB does not (yet) export,
e.g. right after the indoor sensor was exchanged.
"""
import logging
import math
from datetime import datetime, timedelta, timezone
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

try:
    from . import config
    from .influx_service import INLET_HISTORY_FALLBACK_DEFAULT
except ImportError:
    import config  # type: ignore
    from influx_service import INLET_HISTORY_FALLBACK_DEFAULT  # type: ignore

# A live cycle must not hang as long as a calibration download may.
HA_TIMEOUT_SECONDS = 20

_BINARY_PREFIXES = ("binary_sensor.", "input_boolean.")

# None marks the start of an unavailable period.
Samples = List[Tuple[datetime, Optional[float]]]


def _source() -> str:
    return str(getattr(config, "TRAINING_DATA_SOURCE", "auto")).lower()


def _parse_value(entity_id: str, state: Any) -> Optional[float]:
    if entity_id.startswith(_BINARY_PREFIXES):
        text = str(state).lower()
        if text in ("on", "true", "1"):
            return 1.0
        if text in ("off", "false", "0"):
            return 0.0
        return None
    try:
        value = float(state)
    except (TypeError, ValueError):
        return None
    return value if math.isfinite(value) else None


def fetch_ha_samples(
    ha_client: Any,
    entity_ids: Sequence[str],
    start: datetime,
    end: datetime,
) -> Dict[str, Samples]:
    """Return time-sorted HA state changes per entity (empty on failure)."""
    entity_ids = [e for e in dict.fromkeys(entity_ids) if e]
    fetch = getattr(ha_client, "get_history_bulk", None)
    if not entity_ids or not callable(fetch):
        return {}
    try:
        response = fetch(entity_ids, start, end, timeout=HA_TIMEOUT_SECONDS)
    except Exception as exc:
        logging.warning("HA history request failed: %s", exc)
        return {}
    if not isinstance(response, list):
        return {}

    result: Dict[str, Samples] = {}
    for records in response:
        if not isinstance(records, list):
            continue
        # With minimal_response only the first record names the entity.
        entity_id = next(
            (
                r.get("entity_id")
                for r in records
                if isinstance(r, Mapping) and r.get("entity_id")
            ),
            None,
        )
        if entity_id not in entity_ids:
            continue
        samples: Samples = []
        for record in records:
            if not isinstance(record, Mapping):
                continue
            raw_time = record.get("last_changed") or record.get("last_updated")
            try:
                stamp = datetime.fromisoformat(
                    str(raw_time).replace("Z", "+00:00")
                )
            except ValueError:
                continue
            if stamp.tzinfo is None:
                stamp = stamp.replace(tzinfo=timezone.utc)
            samples.append(
                (stamp, _parse_value(entity_id, record.get("state")))
            )
        if any(value is not None for _, value in samples):
            result[entity_id] = sorted(samples, key=lambda item: item[0])
    return result


def resample_samples(
    samples: Samples, end: datetime, steps: int, step_minutes: int
) -> Tuple[Optional[List[float]], int]:
    """
    Time-weighted mean per step, oldest first, ending at ``end``.

    A state stays valid until the next change, so rarely reporting sensors
    produce no gaps.  Steps without any valid state are forward- and then
    backward-filled.  Returns ``(values, covered_steps)``.
    """
    step = timedelta(minutes=step_minutes)
    start = end - steps * step
    buckets: List[Optional[float]] = []
    for index in range(steps):
        bucket_start = start + index * step
        bucket_end = bucket_start + step
        weighted = 0.0
        seconds = 0.0
        for position, (stamp, value) in enumerate(samples):
            valid_until = (
                samples[position + 1][0]
                if position + 1 < len(samples)
                else end
            )
            overlap = (
                min(valid_until, bucket_end) - max(stamp, bucket_start)
            ).total_seconds()
            if value is None or overlap <= 0:
                continue
            weighted += value * overlap
            seconds += overlap
        buckets.append(weighted / seconds if seconds > 0 else None)

    covered = sum(value is not None for value in buckets)
    if not covered:
        return None, 0
    previous = next(value for value in buckets if value is not None)
    filled: List[float] = []
    for value in buckets:
        previous = previous if value is None else value
        filled.append(previous)
    return filled, covered


def _influx_history(
    influx_service: Any, method: str, entity_id: str, steps: int
) -> Tuple[list, int]:
    values = getattr(influx_service, method)(steps)
    get_count = getattr(influx_service, "get_history_sample_count", None)
    count = get_count(entity_id) if callable(get_count) else 0
    return values, count if isinstance(count, int) else 0


def fetch_live_histories(
    ha_client: Any,
    influx_service: Any,
    steps: int,
    inlet_steps: int,
) -> Dict[str, Tuple[list, int]]:
    """
    Histories for the feature builder.

    Returns ``{name: (values, sample_count)}`` for ``outlet``, ``indoor``,
    ``pv`` and ``inlet``.
    """
    requests = {
        "outlet": (
            config.ACTUAL_OUTLET_TEMP_ENTITY_ID,
            steps, "fetch_outlet_history", 40.0,
        ),
        "indoor": (
            config.INDOOR_TEMP_ENTITY_ID,
            steps, "fetch_indoor_history", 21.0,
        ),
        "pv": (config.PV_POWER_ENTITY_ID, steps, "fetch_pv_history", 0.0),
        "inlet": (
            config.INLET_TEMP_ENTITY_ID,
            inlet_steps, "fetch_inlet_history",
            INLET_HISTORY_FALLBACK_DEFAULT,
        ),
    }
    source = _source()
    step_minutes = max(1, int(getattr(config, "HISTORY_STEP_MINUTES", 10)))
    end = datetime.now(timezone.utc)

    samples: Dict[str, Samples] = {}
    if source != "influx":
        longest = max(steps, inlet_steps)
        samples = fetch_ha_samples(
            ha_client,
            [request[0] for request in requests.values()],
            end - timedelta(minutes=longest * step_minutes),
            end,
        )

    result: Dict[str, Tuple[list, int]] = {}
    for name, (entity_id, length, method, default) in requests.items():
        ha_values, ha_count = resample_samples(
            samples.get(entity_id, []), end, length, step_minutes
        )
        if source != "influx" and ha_count >= length:
            result[name] = (ha_values, ha_count)
            continue

        if source == "ha_history":
            values, count = [default] * length, 0
        else:
            values, count = _influx_history(
                influx_service, method, entity_id, length
            )
        # Incomplete HA history still wins unless InfluxDB covers more.
        if ha_count and ha_count >= count:
            values, count = ha_values, ha_count
        elif not count:
            logging.warning(
                "No history for %s (source=%s): trend features of this "
                "sensor are unreliable.",
                entity_id, source,
            )
        result[name] = (values, count)
    return result


def _close_binary_states(
    rows: Samples, end: datetime
) -> Samples:
    """
    Mark until when an on/off sensor was on.

    HA reports changes only, so "on" would appear to end at the moment it
    started. Add an "on" reading right before each switch-off, and one at
    ``end`` if the sensor is still on.
    """
    if not rows or any(value not in (0.0, 1.0, None) for _, value in rows):
        return rows
    result: List[Tuple[datetime, float]] = []
    for position, (stamp, value) in enumerate(rows):
        result.append((stamp, value))
        if value != 1.0:
            continue
        if position + 1 == len(rows):
            if end > stamp:
                result.append((end, value))
        elif rows[position + 1][1] == 0.0:
            before_off = rows[position + 1][0] - timedelta(milliseconds=1)
            if before_off > stamp:
                result.append((before_off, value))
    return result


def fetch_recent_readings(
    ha_client: Any,
    influx_service: Any,
    entity_ids: Sequence[str],
    lookback_minutes: int = 120,
) -> Dict[str, List[Tuple[datetime, float]]]:
    """Raw readings to hydrate the sensor buffer at startup."""
    entity_ids = [e for e in dict.fromkeys(entity_ids) if e]
    source = _source()
    result: Dict[str, List[Tuple[datetime, float]]] = {}

    if source != "influx":
        end = datetime.now(timezone.utc)
        samples = fetch_ha_samples(
            ha_client,
            entity_ids,
            end - timedelta(minutes=lookback_minutes),
            end,
        )
        for entity_id, rows in samples.items():
            result[entity_id] = [
                (stamp, value)
                for stamp, value in _close_binary_states(rows, end)
                if value is not None
            ]

    missing = [e for e in entity_ids if e not in result]
    if missing and source != "ha_history":
        result.update(
            influx_service.fetch_recent_history(
                missing, lookback_minutes=lookback_minutes
            )
        )

    for entity_id in entity_ids:
        if not result.get(entity_id):
            logging.warning(
                "No recent history for %s (source=%s).", entity_id, source
            )
    return result
