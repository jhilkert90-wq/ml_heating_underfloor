"""
Mapping of configured input sensors to differently named InfluxDB data.

Existing InfluxDB history often uses other names than today's Home Assistant
entities (renamed or exchanged sensors, another export schema).  A mapping
describes, per configured entity, in which period which InfluxDB series holds
its data::

    {
      "version": 1,
      "sensors": {
        "sensor.rt_mittel": [
          {"entity_id": "rt_alt", "measurement": "°C", "field": "value",
           "tags": {}, "from": null, "until": "2026-11-28T12:00:00+01:00",
           "scale": 1.0, "offset": -0.2}
        ]
      }
    }

Outside all listed periods the entity is read under its own name.  The file is
re-read whenever it changes, so no restart is needed.  It only affects
InfluxDB reads, never the Home Assistant history.
"""
import json
import logging
import math
import os
import tempfile
import threading
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any, Dict, List, Mapping, Optional, Tuple

try:
    from . import config
except ImportError:
    import config  # type: ignore

MAPPING_VERSION = 1


class MappingError(ValueError):
    """Raised for an invalid sensor mapping."""


@dataclass(frozen=True)
class Selector:
    """Identifies one InfluxDB series."""

    entity_id: Optional[str] = None
    measurement: Optional[str] = None
    field: str = "value"
    tags: Tuple[Tuple[str, str], ...] = ()

    def tag_filters(self) -> List[Tuple[str, str]]:
        filters = list(self.tags)
        if self.entity_id:
            filters.insert(0, ("entity_id", self.entity_id))
        return filters


@dataclass(frozen=True)
class Segment:
    """A selector valid for ``start <= time < end`` (None = unbounded)."""

    selector: Selector
    start: Optional[datetime] = None
    end: Optional[datetime] = None
    scale: float = 1.0
    offset: float = 0.0


@dataclass(frozen=True)
class Piece:
    """A bounded query window together with its value transformation."""

    selector: Selector
    start: datetime
    stop: datetime
    scale: float = 1.0
    offset: float = 0.0


def short_id(entity_id: str) -> str:
    return entity_id.split(".", 1)[-1]


def mapping_path() -> Optional[str]:
    path = getattr(config, "INFLUX_MAPPING_FILE", None)
    return path if isinstance(path, str) and path else None


def _text(raw: Any, name: str) -> Optional[str]:
    if raw is None:
        return None
    if not isinstance(raw, str):
        raise MappingError(f"'{name}' must be text.")
    if any(ord(char) < 32 for char in raw):
        raise MappingError(f"'{name}' must not contain control characters.")
    return raw.strip() or None


def _number(raw: Any, name: str, default: float) -> float:
    if raw is None or raw == "":
        return default
    try:
        value = float(raw)
    except (TypeError, ValueError) as exc:
        raise MappingError(f"'{name}' must be a number.") from exc
    if not math.isfinite(value):
        raise MappingError(f"'{name}' must be finite.")
    return value


def parse_time(raw: Any, name: str = "time") -> Optional[datetime]:
    """Parse an ISO timestamp; values without an offset are local time."""
    text = _text(raw, name)
    if text is None:
        return None
    try:
        moment = datetime.fromisoformat(text.replace("Z", "+00:00"))
        return moment.astimezone(timezone.utc)
    except (ValueError, OverflowError, OSError) as exc:
        raise MappingError(
            f"'{name}' is not a valid date/time: {text}"
        ) from exc


def parse_segment(raw: Any) -> Segment:
    if not isinstance(raw, Mapping):
        raise MappingError("Each mapping entry must be an object.")
    tags_raw = raw.get("tags") or {}
    if not isinstance(tags_raw, Mapping):
        raise MappingError("'tags' must be an object of name/value pairs.")
    tags = []
    for key, value in tags_raw.items():
        key_text, value_text = _text(key, "tag name"), _text(value, "tag value")
        if not key_text or value_text is None:
            raise MappingError("Tag names and values must not be empty.")
        if key_text == "entity_id":
            raise MappingError("Use the 'entity_id' entry, not a tag.")
        tags.append((key_text, value_text))
    selector = Selector(
        entity_id=_text(raw.get("entity_id"), "entity_id"),
        measurement=_text(raw.get("measurement"), "measurement"),
        field=_text(raw.get("field"), "field") or "value",
        tags=tuple(sorted(tags)),
    )
    if not (selector.entity_id or selector.measurement or selector.tags):
        raise MappingError(
            "An entry needs at least an entity_id, a measurement or a tag."
        )
    start = parse_time(raw.get("from"), "from")
    end = parse_time(raw.get("until"), "until")
    if start and end and start >= end:
        raise MappingError("'from' must be before 'until'.")
    scale = _number(raw.get("scale"), "scale", 1.0)
    if scale == 0:
        raise MappingError("'scale' must not be 0.")
    return Segment(
        selector=selector,
        start=start,
        end=end,
        scale=scale,
        offset=_number(raw.get("offset"), "offset", 0.0),
    )


def parse_segments(raw: Any) -> List[Segment]:
    """Parse and validate all entries of one sensor (sorted by start)."""
    if not isinstance(raw, list):
        raise MappingError("The entries of a sensor must be a list.")
    minimum = datetime.min.replace(tzinfo=timezone.utc)
    maximum = datetime.max.replace(tzinfo=timezone.utc)
    segments = sorted(
        (parse_segment(item) for item in raw),
        key=lambda s: s.start or minimum,
    )
    for first, second in zip(segments, segments[1:]):
        if (first.end or maximum) > (second.start or minimum):
            raise MappingError(
                "Periods overlap. Set 'until' of the older entry to at most "
                "'from' of the newer one."
            )
    return segments


def parse_mapping(document: Any) -> Dict[str, List[Segment]]:
    if not isinstance(document, Mapping):
        raise MappingError("The mapping file must contain an object.")
    sensors = document.get("sensors", {})
    if not isinstance(sensors, Mapping):
        raise MappingError("'sensors' must be an object.")
    result = {}
    for entity_id, raw in sensors.items():
        try:
            segments = parse_segments(raw)
        except MappingError as exc:
            raise MappingError(f"{entity_id}: {exc}") from exc
        if segments:
            result[str(entity_id)] = segments
    return result


_cache_lock = threading.Lock()
_cache: Dict[str, Tuple[Tuple[int, int], Dict[str, List[Segment]]]] = {}


def read_document(path: str) -> Dict[str, Any]:
    """Return the stored JSON document (empty document if there is no file)."""
    try:
        with open(path, "r", encoding="utf-8") as handle:
            document = json.load(handle)
    except FileNotFoundError:
        return {"version": MAPPING_VERSION, "sensors": {}}
    except (OSError, ValueError) as exc:
        raise MappingError(f"Cannot read {path}: {exc}") from exc
    parse_mapping(document)
    return document


def load_mappings(path: Optional[str] = None) -> Dict[str, List[Segment]]:
    """
    Load the mapping, cached until the file changes.

    A missing file means "no mapping".  An invalid file is reported once and
    ignored, so that the control loop keeps running.
    """
    path = path or mapping_path()
    if not path:
        return {}
    try:
        stat = os.stat(path)
    except OSError:
        return {}
    stamp = (stat.st_mtime_ns, stat.st_size)
    with _cache_lock:
        cached = _cache.get(path)
        if cached and cached[0] == stamp:
            return cached[1]
        try:
            mappings = parse_mapping(read_document(path))
        except MappingError as exc:
            logging.error("Ignoring InfluxDB sensor mapping: %s", exc)
            mappings = {}
        _cache[path] = (stamp, mappings)
        return mappings


def save_sensor(
    entity_id: str, entries: List[Mapping[str, Any]], path: Optional[str] = None
) -> None:
    """Validate and store the entries of one sensor (empty list removes it)."""
    path = path or mapping_path()
    if not path:
        raise MappingError("No mapping file path configured.")
    parse_segments(list(entries))
    document = read_document(path)
    sensors = dict(document.get("sensors", {}))
    if entries:
        sensors[entity_id] = [dict(entry) for entry in entries]
    else:
        sensors.pop(entity_id, None)
    document = {"version": MAPPING_VERSION, "sensors": sensors}

    directory = os.path.dirname(os.path.abspath(path))
    temporary = None
    try:
        os.makedirs(directory, exist_ok=True)
        with tempfile.NamedTemporaryFile(
            "w", encoding="utf-8", dir=directory, suffix=".tmp", delete=False
        ) as handle:
            temporary = handle.name
            json.dump(document, handle, indent=2, ensure_ascii=False)
        os.chmod(temporary, 0o644)
        os.replace(temporary, path)
    except OSError as exc:
        if temporary and os.path.exists(temporary):
            os.unlink(temporary)
        raise MappingError(f"Cannot write {path}: {exc}") from exc


def segments_for(
    entity_id: str, path: Optional[str] = None
) -> List[Segment]:
    """Segments of an entity; also matches an entity given without domain."""
    mappings = load_mappings(path)
    if entity_id in mappings:
        return mappings[entity_id]
    if "." not in entity_id:
        for key, segments in mappings.items():
            if short_id(key) == entity_id:
                return segments
    return []


def resolve_pieces(
    entity_id: str,
    segments: List[Segment],
    start: datetime,
    stop: datetime,
    *,
    default_measurement: Optional[str] = None,
    grid_seconds: Optional[int] = None,
) -> List[Piece]:
    """
    Split ``start``..``stop`` into query windows, oldest first.

    Gaps between segments are read under the entity's own name.  With
    ``grid_seconds`` the inner boundaries are moved down to the aggregation
    grid, so that no window is split between two series.
    """
    default = Selector(
        entity_id=short_id(entity_id), measurement=default_measurement
    )

    def boundary(moment: datetime) -> datetime:
        if grid_seconds:
            epoch = moment.timestamp()
            moment = datetime.fromtimestamp(
                epoch - epoch % grid_seconds, tz=timezone.utc
            )
        return min(max(moment, start), stop)

    pieces: List[Piece] = []
    cursor = start
    for segment in segments:
        lower = boundary(segment.start) if segment.start else start
        upper = boundary(segment.end) if segment.end else stop
        if upper <= cursor or lower >= stop:
            continue
        lower = max(lower, cursor)
        if lower > cursor:
            pieces.append(Piece(default, cursor, lower))
        if upper > lower:
            pieces.append(
                Piece(
                    segment.selector, lower, upper,
                    segment.scale, segment.offset,
                )
            )
        cursor = upper
    if cursor < stop:
        pieces.append(Piece(default, cursor, stop))
    return pieces
