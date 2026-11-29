"""
This module provides an interface for interacting with InfluxDB.

It abstracts the complexities of querying InfluxDB 2.x (Flux) or 1.x
(InfluxQL), offering methods to fetch historical data, PV forecasts, and
training data sets.  Sensors with differently named InfluxDB history are
resolved through :mod:`influx_mapping`.
"""
from dataclasses import replace
from datetime import datetime, timedelta, timezone
from typing import Optional, Dict, List, Tuple
import pandas as pd
import numpy as np
import logging
import atexit
import re
import warnings
import threading
from influxdb_client import InfluxDBClient, QueryApi, Point
from influxdb_client.client.write_api import SYNCHRONOUS

# Support both package-relative and direct import for notebooks
try:
    from . import config  # Package-relative import
    from . import influx_mapping, influx_v1
    from .shadow_mode import get_effective_influx_features_bucket
except ImportError:
    import config  # type: ignore # Direct import fallback for notebooks
    import influx_mapping  # type: ignore
    import influx_v1  # type: ignore
    from shadow_mode import get_effective_influx_features_bucket  # type: ignore


INLET_HISTORY_FALLBACK_DEFAULT = 30.0

_DURATION_SECONDS = {"s": 1, "m": 60, "min": 60, "h": 3600, "d": 86400}


def _duration_seconds(text: str) -> int:
    match = re.fullmatch(r"(\d+)\s*(s|min|m|h|d)", str(text).strip())
    if not match:
        raise ValueError(f"Unsupported frequency: {text}")
    return int(match.group(1)) * _DURATION_SECONDS[match.group(2)]


def _as_utc(moment: datetime) -> datetime:
    if moment.tzinfo is None:
        return moment.replace(tzinfo=timezone.utc)
    return moment.astimezone(timezone.utc)


def _flux_string(value: str) -> str:
    escaped = (
        value.replace("\\", "\\\\").replace('"', '\\"').replace("${", "\\${")
    )
    return f'"{escaped}"'


def _setting(name: str) -> str:
    value = getattr(config, name, "")
    return value if isinstance(value, str) else ""


def _combine(values: List[float], agg_fn: str) -> float:
    """Merge the aggregates which several series have for the same window."""
    if agg_fn == "max":
        return max(values)
    if agg_fn == "min":
        return min(values)
    if agg_fn == "sum":
        return sum(values)
    if agg_fn == "first":
        return values[0]
    if agg_fn == "last":
        return values[-1]
    return sum(values) / len(values)


class InfluxService:
    """A service for interacting with InfluxDB."""

    def __init__(
        self, url, token, org, version=None, username=None, password=None
    ):
        """
        Initializes the InfluxDB client.

        ``version`` ("v1" or "v2"), ``username`` and ``password`` default to
        the configuration.  Version 1 ignores ``token`` and ``org``.
        """
        self._url = url
        self._token = token
        self._org = org
        self._forecast_clients: Dict[int, InfluxDBClient] = {}
        self._forecast_client_lock = threading.Lock()
        requested = str(version or _setting("INFLUX_VERSION") or "v2").lower()
        self.version = "v1" if requested == "v1" else "v2"
        self.client: Optional[InfluxDBClient] = None
        self.query_api: Optional[QueryApi] = None
        self.v1: Optional[influx_v1.InfluxV1Client] = None
        if self.version == "v1":
            self.v1 = influx_v1.InfluxV1Client(
                url,
                _setting("INFLUX_USERNAME") if username is None else username,
                _setting("INFLUX_PASSWORD") if password is None else password,
            )
            self.write_api = influx_v1.InfluxV1WriteApi(self.v1)
        else:
            self.client = InfluxDBClient(url=url, token=token, org=org)
            self.query_api = self.client.query_api()
            self.write_api = self.client.write_api(write_options=SYNCHRONOUS)
        self._history_sample_counts: Dict[str, int] = {}

    def _get_generated_metrics_bucket(self, bucket: Optional[str] = None) -> str:
        """Resolve the generated-metrics bucket with shadow deployment suffixing."""
        requested_bucket = (
            bucket
            or getattr(config, "INFLUX_FEATURES_BUCKET", None)
            or "ml_heating_features"
        )
        policy = None
        if getattr(self, "version", "v2") == "v1":
            # The suffix belongs to the database, not the retention policy.
            requested_bucket, policy = influx_v1.split_database(
                requested_bucket
            )
        effective = get_effective_influx_features_bucket(
            requested_bucket,
            shadow_deployment=getattr(config, "SHADOW_MODE", False),
        )
        return f"{effective}/{policy}" if policy else effective

    def close(self):
        """Closes the InfluxDB client connection."""
        for client in self._forecast_clients.values():
            client.close()
        self._forecast_clients.clear()
        if getattr(self, "v1", None):
            self.v1.close()
        if hasattr(self, 'client') and self.client:
            try:
                self.client.close()
            except Exception:
                pass
            self.client = None

    def _forecast_query_data_frame(self, query: str, timeout_seconds: int):
        from influxdb_client.client.warnings import MissingPivotFunction

        timeout_ms = max(10, min(300, int(timeout_seconds))) * 1000
        with self._forecast_client_lock:
            client = self._forecast_clients.get(timeout_ms)
            if client is None:
                client = InfluxDBClient(
                    url=self._url,
                    token=self._token,
                    org=self._org,
                    timeout=timeout_ms,
                )
                self._forecast_clients[timeout_ms] = client
        with warnings.catch_warnings():
            warnings.filterwarnings(
                "ignore",
                category=MissingPivotFunction,
            )
            return client.query_api().query_data_frame(query)

    # ------------------------------------------------------------------
    # Generic series access (InfluxDB 1.x and mapped sensors)
    # ------------------------------------------------------------------

    def _use_series(self, entity_id: str) -> bool:
        """Whether the Flux queries by entity name cannot be used."""
        return self.version == "v1" or bool(
            influx_mapping.segments_for(entity_id)
        )

    def query_series(
        self,
        selector: "influx_mapping.Selector",
        start: datetime,
        stop: datetime,
        every_seconds: Optional[int] = None,
        agg_fn: str = "mean",
        timeout_seconds: Optional[int] = None,
    ) -> List[Tuple[datetime, float]]:
        """
        Read one InfluxDB series, sorted by time.

        With ``every_seconds`` the values are aggregated and stamped with the
        end of their window (like Flux ``aggregateWindow``).
        """
        if start >= stop:
            return []
        if agg_fn not in influx_v1.AGGREGATIONS:
            agg_fn = "mean"
        if self.version == "v1":
            return self._query_series_v1(
                selector, start, stop, every_seconds, agg_fn, timeout_seconds
            )
        return self._query_series_v2(
            selector, start, stop, every_seconds, agg_fn, timeout_seconds
        )

    def _query_series_v1(
        self, selector, start, stop, every_seconds, agg_fn, timeout_seconds
    ) -> List[Tuple[datetime, float]]:
        database, policy = influx_v1.split_database(config.INFLUX_BUCKET)
        if selector.measurement:
            measurements = [selector.measurement]
        else:
            # A query across all measurements silently omits those whose
            # field type differs (e.g. booleans): ask each one by name.
            measurements = [
                row[0]
                for series in self.v1.query(
                    influx_v1.build_measurements_query(selector),
                    database,
                    timeout_seconds,
                )
                for row in series.get("values", [])
            ]

        windows: Dict[datetime, List[float]] = {}
        samples: List[Tuple[datetime, float]] = []
        errors = []
        for measurement in measurements:
            try:
                rows = self._query_measurement_v1(
                    replace(selector, measurement=measurement),
                    database, policy, start, stop,
                    every_seconds, agg_fn, timeout_seconds,
                )
            except influx_v1.InfluxV1Error as exc:
                errors.append(exc)
                logging.warning(
                    "InfluxDB: query for %s in measurement %s failed: %s",
                    selector.entity_id or selector.field, measurement, exc,
                )
                continue
            for moment, value in rows:
                if every_seconds:
                    windows.setdefault(moment, []).append(value)
                else:
                    samples.append((moment, value))
        if errors and len(errors) == len(measurements):
            raise errors[0]
        if every_seconds:
            return [
                (moment, _combine(values, agg_fn))
                for moment, values in sorted(windows.items())
            ]
        return sorted(samples, key=lambda item: item[0])

    def _query_measurement_v1(
        self, selector, database, policy, start, stop,
        every_seconds, agg_fn, timeout_seconds,
    ) -> List[Tuple[datetime, float]]:
        """Samples of one measurement (several tag series are merged)."""

        def read(every: Optional[int]) -> List[Tuple[datetime, float]]:
            statement = influx_v1.build_series_query(
                selector, policy, start, stop, every, agg_fn
            )
            rows = []
            for series in self.v1.query(statement, database, timeout_seconds):
                columns = series.get("columns", [])
                time_index = columns.index("time")
                value_index = columns.index("value")
                for row in series.get("values", []):
                    value = influx_v1.to_float(row[value_index])
                    if value is None:
                        continue
                    moment = datetime.fromtimestamp(
                        row[time_index] / 1000.0, tz=timezone.utc
                    )
                    rows.append((moment, value))
            return rows

        try:
            rows = read(every_seconds)
        except influx_v1.InfluxV1Error as exc:
            if not every_seconds or "boolean" not in str(exc).lower():
                raise
            # InfluxQL cannot average booleans: aggregate them here.
            windows: Dict[datetime, List[float]] = {}
            for moment, value in sorted(read(None), key=lambda item: item[0]):
                epoch = moment.timestamp()
                end = datetime.fromtimestamp(
                    epoch - epoch % every_seconds + every_seconds,
                    tz=timezone.utc,
                )
                windows.setdefault(min(end, stop), []).append(value)
            return [
                (moment, _combine(values, agg_fn))
                for moment, values in windows.items()
            ]
        if not every_seconds:
            return rows
        # InfluxQL stamps the start of a window; use its end.
        step = timedelta(seconds=every_seconds)
        return [(min(moment + step, stop), value) for moment, value in rows]

    def _query_series_v2(
        self, selector, start, stop, every_seconds, agg_fn, timeout_seconds
    ) -> List[Tuple[datetime, float]]:
        filters = [f'r["_field"] == {_flux_string(selector.field)}']
        if selector.measurement:
            filters.append(
                f'r["_measurement"] == {_flux_string(selector.measurement)}'
            )
        filters.extend(
            f"r[{_flux_string(key)}] == {_flux_string(value)}"
            for key, value in selector.tag_filters()
        )
        lines = [
            f'from(bucket: {_flux_string(config.INFLUX_BUCKET)})',
            f'  |> range(start: time(v: "{start.isoformat()}"), '
            f'stop: time(v: "{stop.isoformat()}"))',
        ]
        lines.extend(f"  |> filter(fn: (r) => {item})" for item in filters)
        # Series of different types (float, int, bool) cannot be grouped.
        lines.append("  |> toFloat()")
        lines.append('  |> group(columns: ["_field"])')
        lines.append('  |> sort(columns: ["_time"])')
        if every_seconds:
            lines.append(
                f"  |> aggregateWindow(every: {int(every_seconds)}s, "
                f"fn: {agg_fn}, createEmpty: false)"
            )
        lines.append('  |> keep(columns: ["_time", "_value"])')
        query = "\n".join(lines)
        if timeout_seconds:
            raw = self._forecast_query_data_frame(query, timeout_seconds)
        else:
            raw = self.query_api.query_data_frame(query)
        frame = pd.concat(raw, ignore_index=True) if isinstance(raw, list) else raw
        if frame.empty or not {"_time", "_value"}.issubset(frame):
            return []
        samples = []
        for stamp, raw_value in frame[["_time", "_value"]].itertuples(
            index=False, name=None
        ):
            value = influx_v1.to_float(raw_value)
            if value is None:
                continue
            moment = pd.Timestamp(stamp).to_pydatetime()
            samples.append((_as_utc(moment), value))
        return sorted(samples, key=lambda item: item[0])

    def fetch_series(
        self,
        entity_id: str,
        start: datetime,
        stop: datetime,
        every_seconds: Optional[int] = None,
        agg_fn: str = "mean",
        default_measurement: Optional[str] = None,
        timeout_seconds: Optional[int] = None,
        segments: Optional[list] = None,
    ) -> List[Tuple[datetime, float]]:
        """
        History of a configured sensor, chained across all its mapped names.

        Raises the query error if no period could be read at all.
        """
        if segments is None:
            segments = influx_mapping.segments_for(entity_id)
        pieces = influx_mapping.resolve_pieces(
            entity_id,
            segments,
            _as_utc(start),
            _as_utc(stop),
            default_measurement=default_measurement,
            grid_seconds=every_seconds,
        )
        samples: List[Tuple[datetime, float]] = []
        errors = []
        for piece in pieces:
            try:
                rows = self.query_series(
                    piece.selector, piece.start, piece.stop,
                    every_seconds, agg_fn, timeout_seconds,
                )
            except Exception as exc:
                errors.append(exc)
                logging.warning(
                    "InfluxDB query for %s (%s - %s) failed: %s",
                    entity_id, piece.start, piece.stop, exc,
                )
                continue
            samples.extend(
                (moment, value * piece.scale + piece.offset)
                for moment, value in rows
            )
        if errors and len(errors) == len(pieces):
            raise errors[0]
        return samples

    def _series_frame(
        self,
        entity_id: str,
        column: str,
        start: datetime,
        stop: datetime,
        every_seconds: Optional[int],
    ) -> pd.DataFrame:
        samples = self.fetch_series(entity_id, start, stop, every_seconds)
        if not samples:
            return pd.DataFrame()
        frame = pd.DataFrame(samples, columns=["_time", column])
        frame["_time"] = pd.to_datetime(frame["_time"], utc=True)
        return frame

    def search_series(
        self, term: str = "", days: int = 730, limit: int = 500
    ) -> List[Dict[str, str]]:
        """
        List measurement / entity_id / field combinations in the history bucket.

        ``term`` filters (case-insensitive) on entity_id or measurement.
        InfluxDB 1.x searches the whole database, 2.x the last ``days`` days.
        """
        term = term.strip().lower()
        found = set()
        if self.version == "v1":
            database, policy = influx_v1.split_database(config.INFLUX_BUCKET)
            fields: Dict[str, List[str]] = {}
            # Without FROM only the default retention policy is listed.
            statement = "SHOW FIELD KEYS"
            if policy:
                statement += f" FROM {influx_v1.quote_identifier(policy)}./.*/"
            for series in self.v1.query(statement, database):
                fields[series.get("name", "")] = [
                    row[0] for row in series.get("values", [])
                ]
            entities: Dict[str, List[str]] = {}
            for series in self.v1.query(
                'SHOW TAG VALUES WITH KEY = "entity_id"', database
            ):
                entities[series.get("name", "")] = [
                    row[1] for row in series.get("values", [])
                ]
            for measurement, field_names in fields.items():
                for entity in entities.get(measurement) or [""]:
                    if term and not (
                        term in entity.lower() or term in measurement.lower()
                    ):
                        continue
                    found.update(
                        (measurement, entity, field) for field in field_names
                    )
        else:
            lines = [
                f'from(bucket: {_flux_string(config.INFLUX_BUCKET)})',
                f"  |> range(start: -{max(1, int(days))}d)",
            ]
            if term:
                pattern = re.escape(term).replace("/", "\\/")
                lines.append(
                    "  |> filter(fn: (r) => r._measurement =~ "
                    f"/(?i){pattern}/ or (exists r.entity_id and "
                    f"r.entity_id =~ /(?i){pattern}/))"
                )
            lines.append("  |> first()")
            lines.append(
                '  |> keep(columns: ["_measurement", "entity_id", "_field"])'
            )
            raw = self._forecast_query_data_frame("\n".join(lines), 120)
            for frame in raw if isinstance(raw, list) else [raw]:
                for row in frame.to_dict("records"):
                    entity = row.get("entity_id")
                    found.add(
                        (
                            str(row.get("_measurement", "")),
                            entity if isinstance(entity, str) else "",
                            str(row.get("_field", "")),
                        )
                    )
        # "value" is the field Home Assistant stores the state in.
        ordered = sorted(
            found, key=lambda item: (item[1], item[0], item[2] != "value", item[2])
        )
        return [
            {"measurement": m, "entity_id": e, "field": f}
            for m, e, f in ordered[:limit]
        ]

    @staticmethod
    def _forecast_measurement(entity_id: str) -> str:
        """Resolve the Home Assistant unit measurement for forecast sensors."""
        if entity_id == config.DEFROST_STATUS_ENTITY_ID:
            return "state"
        if entity_id in (
            config.POWER_CONSUMPTION_ENTITY_ID,
            getattr(config, "THERMAL_POWER_ENTITY_ID", ""),
        ):
            return "W"
        if entity_id == config.OUTDOOR_TEMP_ENTITY_ID:
            return "°C"
        return "kWh"

    def check_write_permission(self, bucket: Optional[str] = None) -> bool:
        """Check if we can write to the features bucket.

        Attempts a harmless health-check and a dry-run write to detect
        authentication or missing-bucket errors early.  Returns True when
        the write succeeds, False otherwise (errors are logged as warnings).
        """
        write_bucket = self._get_generated_metrics_bucket(bucket)
        write_org = getattr(config, "INFLUX_ORG", None)
        try:
            # Write a test point to verify permissions.  Uses a dedicated
            # health-check measurement to avoid polluting real data.
            p = (
                Point("ml_healthcheck")
                .tag("source", "startup_check")
                .field("ok", True)
            )
            self.write_api.write(
                bucket=write_bucket, org=write_org, record=p
            )
            logging.info(
                "✅ InfluxDB write permission verified for bucket '%s'",
                write_bucket,
            )
            return True
        except Exception as e:
            error_msg = str(e)
            if self.version == "v1":
                logging.warning(
                    "⚠️ InfluxDB 1.x write check failed for database '%s': %s. "
                    "The database must exist (CREATE DATABASE) and the user "
                    "needs WRITE permission.",
                    write_bucket,
                    e,
                )
            elif "unauthorized" in error_msg.lower() or "401" in error_msg:
                logging.warning(
                    "⚠️ InfluxDB WRITE PERMISSION DENIED for bucket '%s'. "
                    "The INFLUX_TOKEN does not have write access. "
                    "Metrics export to InfluxDB will fail. "
                    "Please update the token with read+write permissions.",
                    write_bucket,
                )
            elif "not found" in error_msg.lower() or "404" in error_msg:
                logging.warning(
                    "⚠️ InfluxDB bucket '%s' NOT FOUND. "
                    "Please create the bucket in InfluxDB or update "
                    "INFLUX_FEATURES_BUCKET in your configuration.",
                    write_bucket,
                )
            else:
                logging.warning(
                    "⚠️ InfluxDB write check failed for bucket '%s': %s",
                    write_bucket,
                    e,
                )
            return False

    def get_pv_forecast(self) -> list[float]:
        """
        Retrieves the PV (photovoltaic) power forecast for the next 4 hours.

        It queries InfluxDB for two separate PV forecast entities, sums them,
        and then aligns the data to hourly intervals.
        """
        if self.version == "v1":
            return self._get_pv_forecast_v1()

        flux_query = """
            import "experimental"

            stop = experimental.addDuration(d: 4h, to: now())

            from(bucket: "home_assistant/autogen")
            |> range(start: -1h, stop: stop)
            |> filter(fn: (r) => r["_measurement"] == "W")
            |> filter(fn: (r) => r["_field"] == "value")
            |> filter(fn: (r) =>
                r["entity_id"] == "pvForecastWattsPV1" or
                r["entity_id"] == "pvForecastWattsPV2"
            )
            |> group()
            |> pivot(
                rowKey: ["_time"],
                columnKey: ["entity_id"],
                valueColumn: "_value"
            )
            |> map(
                fn: (r) => ({
                    _time: r._time,
                    total: (if exists r["pvForecastWattsPV1"] then
                        r["pvForecastWattsPV1"]
                    else
                        0.0) + (if exists r["pvForecastWattsPV2"] then
                        r["pvForecastWattsPV2"]
                    else
                        0.0),
                })
            )
            |> sort(columns: ["_time"])
            |> yield(name: "4h_total_forecast")
        """
        try:
            raw = self.query_api.query_data_frame(flux_query)
        except Exception:
            return [0.0, 0.0, 0.0, 0.0]

        df = (
            pd.concat(raw, ignore_index=True)
            if isinstance(raw, list)
            else raw
        )
        if df.empty or "_time" not in df.columns or "total" not in df.columns:
            return [0.0, 0.0, 0.0, 0.0]

        df["_time"] = pd.to_datetime(df["_time"], utc=True)
        df.sort_values("_time", inplace=True)
        return self._align_pv_forecast(df.set_index("_time")["total"])

    def _get_pv_forecast_v1(self) -> list[float]:
        now = datetime.now(timezone.utc)
        totals: Dict[datetime, float] = {}
        try:
            for name in ("pvForecastWattsPV1", "pvForecastWattsPV2"):
                for moment, value in self.fetch_series(
                    name,
                    now - timedelta(hours=1),
                    now + timedelta(hours=4),
                    default_measurement="W",
                ):
                    totals[moment] = totals.get(moment, 0.0) + value
        except Exception:
            return [0.0, 0.0, 0.0, 0.0]
        if not totals:
            return [0.0, 0.0, 0.0, 0.0]
        series = pd.Series(totals)
        series.index = pd.to_datetime(series.index, utc=True)
        return self._align_pv_forecast(series)

    @staticmethod
    def _align_pv_forecast(series: pd.Series) -> list[float]:
        # Align forecast to the next 4 full hours.
        now_utc = pd.Timestamp(datetime.now(timezone.utc))
        first_anchor = now_utc.ceil("h")
        anchors = pd.date_range(
            start=first_anchor, periods=4, freq="h", tz="UTC"
        )

        series = series.sort_index()
        # Find the nearest forecast value for each hourly anchor.
        matched = series.reindex(
            anchors, method="nearest", tolerance=pd.Timedelta("30min")
        )
        results = [float(x) if pd.notna(x) else 0.0 for x in matched.tolist()]

        return results

    def fetch_history(
        self,
        entity_id: str,
        steps: int,
        default_value: float,
        agg_fn: str = "mean",
    ) -> list[float]:
        """
        Fetches historical data for a given entity_id.

        It retrieves data for a specified number of steps, with each step's
        duration defined in the config. The aggregation function used in the
        Flux `aggregateWindow` can be selected via `agg_fn` (e.g. "mean"
        or "max"). The output is padded/resampled to a specified length if
        necessary.
        """
        minutes = steps * config.HISTORY_STEP_MINUTES
        entity_id_short = entity_id.split(".", 1)[-1]
        self._history_sample_counts[entity_id] = 0

        # Sanitize aggregation function
        valid_aggs = ("mean", "max", "min", "last", "first", "sum")
        agg_fn = agg_fn if agg_fn in valid_aggs else "mean"

        if self._use_series(entity_id):
            try:
                now = datetime.now(timezone.utc)
                samples = self.fetch_series(
                    entity_id,
                    now - timedelta(minutes=minutes),
                    now,
                    config.HISTORY_STEP_MINUTES * 60,
                    agg_fn,
                )
                df = pd.DataFrame(
                    {"value": [value for _, value in samples[-steps:]]},
                    dtype=float,
                )
                return self._shape_history(entity_id, df, steps, default_value)
            except Exception as exc:
                logging.warning(
                    "Could not fetch InfluxDB history for %s: %s",
                    entity_id, exc,
                )
                return [default_value] * steps

        flux_query = f"""
        from(bucket: "{config.INFLUX_BUCKET}")
          |> range(start: -{minutes}m)
          |> filter(fn: (r) => r["entity_id"] == "{entity_id_short}")
          |> filter(fn: (r) => r["_field"] == "value")
        |> aggregateWindow(
            every: {config.HISTORY_STEP_MINUTES}m,
            fn: {agg_fn},
            createEmpty: false
        )
          |> pivot(
              rowKey:["_time"], columnKey: ["_field"], valueColumn: "_value"
          )
          |> keep(columns:["_time","value"])
          |> sort(columns:["_time"])
          |> tail(n: {steps})
        """
        try:
            df = self.query_api.query_data_frame(flux_query)
            df = (
                pd.concat(df, ignore_index=True)
                if isinstance(df, list)
                else df
            )
            return self._shape_history(entity_id, df, steps, default_value)
        except Exception:
            # Return a default list if the query fails.
            return [default_value] * steps

    def _shape_history(
        self,
        entity_id: str,
        df: pd.DataFrame,
        steps: int,
        default_value: float,
    ) -> list[float]:
        """Fill, pad and resample a ``value`` column to ``steps`` entries."""
        sample_count = int(df["value"].count())
        # Forward-fill and back-fill to handle any missing data points.
        df["value"] = df["value"].ffill().bfill()
        values = df["value"].tolist()
        self._history_sample_counts[entity_id] = sample_count

        # Ensure the result has the desired number of steps.
        if len(values) < steps:
            padding = [
                values[-1] if values else default_value
            ] * (steps - len(values))
            values.extend(padding)

        # Resample the data to the exact number of steps required.
        if len(values) != steps:
            # Create an array of original indices
            original_indices = np.linspace(0, 1, len(values))
            # Create an array of new indices
            new_indices = np.linspace(0, 1, steps)
            # Interpolate the values at the new indices
            values = np.interp(new_indices, original_indices, values)

        return [float(v) for v in values]

    def fetch_counter_history(
        self,
        entity_ids: List[str],
        start: datetime,
        stop: datetime,
        *,
        timeout_seconds: int = 60,
    ) -> Dict[str, List[Tuple[datetime, float]]]:
        """Fetch hourly last values for configured energy counters and sensors."""
        result: Dict[str, List[Tuple[datetime, float]]] = {
            entity_id: [] for entity_id in entity_ids
        }
        short_ids = [entity_id.split(".", 1)[-1] for entity_id in entity_ids]
        if not short_ids or any(not re.fullmatch(r"[A-Za-z0-9_]+", item) for item in short_ids):
            return result
        start_utc = start.astimezone(timezone.utc).isoformat()
        stop_utc = stop.astimezone(timezone.utc).isoformat()
        for entity_id, short_id in zip(entity_ids, short_ids):
            entity_result: List[Tuple[datetime, float]] = []
            measurement = self._forecast_measurement(entity_id)
            if self._use_series(entity_id):
                try:
                    result[entity_id] = self.fetch_series(
                        entity_id, start, stop, 3600, "last",
                        default_measurement=measurement,
                        timeout_seconds=timeout_seconds,
                    )
                except Exception as exc:
                    logging.warning(
                        "Could not fetch hourly heat-forecast history for "
                        "%s: %s", entity_id, exc,
                    )
                continue
            flux_query = f"""
        from(bucket: "{config.INFLUX_BUCKET}")
          |> range(start: time(v: "{start_utc}"), stop: time(v: "{stop_utc}"))
          |> filter(fn: (r) => r["_measurement"] == "{measurement}")
          |> filter(fn: (r) => r["entity_id"] == "{short_id}")
          |> filter(fn: (r) => r["_field"] == "value")
          |> aggregateWindow(every: 1h, fn: last, createEmpty: false)
          |> keep(columns: ["_time", "_value", "entity_id"])
          |> sort(columns: ["_time"])
        """
            try:
                frames = self._forecast_query_data_frame(
                    flux_query, timeout_seconds
                )
                frame = (
                    pd.concat(frames, ignore_index=True)
                    if isinstance(frames, list)
                    else frames
                )
                if frame.empty or not {"_time", "_value"}.issubset(frame):
                    continue
                for row in frame[["_time", "_value"]].itertuples(
                    index=False, name=None
                ):
                    timestamp, raw_value = row
                    try:
                        value = float(raw_value)
                        moment = pd.Timestamp(timestamp).to_pydatetime()
                    except (TypeError, ValueError):
                        continue
                    if np.isfinite(value):
                        entity_result.append(
                            (moment.astimezone(timezone.utc), value)
                        )
                result[entity_id] = entity_result
            except Exception as exc:
                logging.warning(
                    "Could not fetch hourly heat-forecast history for %s: %s",
                    entity_id,
                    exc,
                )
        return result

    def fetch_minute_history(
        self,
        entity_ids: List[str],
        start: datetime,
        stop: datetime,
        *,
        agg_fn: str = "last",
        timeout_seconds: int = 60,
    ) -> Dict[str, List[Tuple[datetime, float]]]:
        """Fetch timestamped one-minute sensor history for defrost initialization."""
        result: Dict[str, List[Tuple[datetime, float]]] = {
            entity_id: [] for entity_id in entity_ids
        }
        if agg_fn not in ("last", "max", "mean"):
            agg_fn = "last"
        start_utc = start.astimezone(timezone.utc).isoformat()
        stop_utc = stop.astimezone(timezone.utc).isoformat()
        for entity_id in entity_ids:
            short_id = entity_id.split(".", 1)[-1]
            if not re.fullmatch(r"[A-Za-z0-9_]+", short_id):
                continue
            measurement = self._forecast_measurement(entity_id)
            if self._use_series(entity_id):
                try:
                    result[entity_id] = self.fetch_series(
                        entity_id, start, stop, 60, agg_fn,
                        default_measurement=measurement,
                        timeout_seconds=timeout_seconds,
                    )
                except Exception as exc:
                    logging.warning(
                        "Could not fetch minute heat-forecast history for "
                        "%s: %s", entity_id, exc,
                    )
                continue
            flux_query = f"""
        from(bucket: "{config.INFLUX_BUCKET}")
          |> range(start: time(v: "{start_utc}"), stop: time(v: "{stop_utc}"))
          |> filter(fn: (r) => r["_measurement"] == "{measurement}")
          |> filter(fn: (r) => r["entity_id"] == "{short_id}")
          |> filter(fn: (r) => r["_field"] == "value")
          |> aggregateWindow(every: 1m, fn: {agg_fn}, createEmpty: false)
          |> keep(columns: ["_time", "_value"])
          |> sort(columns: ["_time"])
        """
            try:
                frames = self._forecast_query_data_frame(
                    flux_query, timeout_seconds
                )
                frame = (
                    pd.concat(frames, ignore_index=True)
                    if isinstance(frames, list)
                    else frames
                )
                if frame.empty or not {"_time", "_value"}.issubset(frame):
                    continue
                samples = []
                for timestamp, raw_value in frame[["_time", "_value"]].itertuples(
                    index=False, name=None
                ):
                    try:
                        value = float(raw_value)
                        moment = pd.Timestamp(timestamp).to_pydatetime()
                    except (TypeError, ValueError):
                        continue
                    if np.isfinite(value):
                        samples.append((moment.astimezone(timezone.utc), value))
                result[entity_id] = samples
            except Exception as exc:
                logging.warning(
                    "Could not fetch minute heat-forecast history for %s: %s",
                    entity_id,
                    exc,
                )
        return result

    def get_history_sample_count(self, entity_id: str) -> int:
        """Return the count of real history points from the last fetch."""
        return self._history_sample_counts.get(entity_id, 0)

    def fetch_binary_history(self, entity_id: str, steps: int) -> list[float]:
        """
        Convenience wrapper for fetching binary signals (e.g. defrost,
        fireplace) using `max` aggregation so short pulses are preserved as
        1.0 in the aggregated windows.
        """
        return self.fetch_history(entity_id, steps, 0.0, agg_fn="max")

    def fetch_outlet_history(self, steps: int) -> list[float]:
        """Fetches the historical heating outlet temperature."""
        return self.fetch_history(
            config.ACTUAL_OUTLET_TEMP_ENTITY_ID, steps, 40.0
        )

    def fetch_indoor_history(self, steps: int) -> list[float]:
        """Fetches the historical indoor temperature."""
        return self.fetch_history(
            config.INDOOR_TEMP_ENTITY_ID, steps, 21.0
        )

    def fetch_pv_history(self, steps: int) -> list[float]:
        """Fetches the historical PV power."""
        return self.fetch_history(
            config.PV_POWER_ENTITY_ID, steps, 0.0
        )

    def fetch_inlet_history(self, steps: int) -> list[float]:
        """Fetches the historical return (inlet) temperature."""
        return self.fetch_history(
            config.INLET_TEMP_ENTITY_ID, steps, INLET_HISTORY_FALLBACK_DEFAULT
        )

    def fetch_recent_history(
        self,
        entities: list[str],
        lookback_minutes: int = 120,
    ) -> Dict[str, List[Tuple[datetime, float]]]:
        """
        Fetch recent raw history for sensor buffer hydration.

        Args:
            entities: List of entity IDs to fetch
            lookback_minutes: How far back to query (default 120 mins)

        Returns:
            Dictionary mapping entity_id -> list of (timestamp, value) tuples
        """
        # Strip domain prefixes if present
        entity_ids_short = []
        for entity in entities:
            if "." in entity:
                entity_ids_short.append(entity.split(".", 1)[-1])
            else:
                entity_ids_short.append(entity)

        results = {}

        for i, entity_short in enumerate(entity_ids_short):
            original_entity = entities[i]
            try:
                if self._use_series(original_entity):
                    now = datetime.now(timezone.utc)
                    readings = self.fetch_series(
                        original_entity,
                        now - timedelta(minutes=lookback_minutes),
                        now,
                    )
                    if readings:
                        results[original_entity] = readings
                    continue

                # Query raw values (no aggregation)
                flux_query = f"""
                from(bucket: "{config.INFLUX_BUCKET}")
                |> range(start: -{lookback_minutes}m)
                |> filter(fn: (r) => r["_field"] == "value")
                |> filter(fn: (r) => r["entity_id"] == "{entity_short}")
                |> pivot(
                    rowKey: ["_time"],
                    columnKey: ["entity_id"],
                    valueColumn: "_value"
                )
                |> sort(columns: ["_time"])
                """

                raw = self.query_api.query_data_frame(flux_query)
                df = (
                    pd.concat(raw, ignore_index=True)
                    if isinstance(raw, list)
                    else raw
                )

                if not df.empty:
                    # Convert to list of tuples
                    readings = []
                    for _, row in df.iterrows():
                        ts = pd.to_datetime(row["_time"]).to_pydatetime()
                        # Ensure timezone awareness
                        if ts.tzinfo is None:
                            ts = ts.replace(tzinfo=timezone.utc)

                        # Get value (column name matches entity_short)
                        if entity_short in row:
                            val = float(row[entity_short])
                            readings.append((ts, val))

                    results[original_entity] = readings

            except Exception as e:
                logging.warning(
                    f"Failed to fetch recent history for {entity_short}: {e}"
                )
                continue

        return results

    def fetch_historical_data(
        self,
        entities: list[str],
        start_time: datetime,
        end_time: datetime,
        freq: str = "30m"
    ) -> pd.DataFrame:
        """
        Fetch historical data for multiple entities over a time range.

        This method supports the notebook pattern where multiple entities
        are fetched over a specific datetime range.

        Args:
            entities: List of entity names (can include domain prefix or
                      generic names)
            start_time: Start datetime
            end_time: End datetime
            freq: Resampling frequency (default "30min")

        Returns:
            DataFrame with time index and entity columns
        """
        # Map generic entity names to actual config entity IDs
        entity_mapping = {
            'indoor_temperature': config.INDOOR_TEMP_ENTITY_ID,
            'outdoor_temperature': config.OUTDOOR_TEMP_ENTITY_ID,
            'outlet_temperature': config.ACTUAL_OUTLET_TEMP_ENTITY_ID,
            'pv_power': config.PV_POWER_ENTITY_ID,
            'dhw_heating': config.DHW_STATUS_ENTITY_ID,
            'heat_pump_heating': config.ACTUAL_OUTLET_TEMP_ENTITY_ID,
            'ml_target_temperature': config.TARGET_OUTLET_TEMP_ENTITY_ID,
            'ml_control_mode': 'sensor.ml_control_mode',
        }

        # Map entities to real entity IDs, fallback to original if not mapped
        real_entities = []
        for entity in entities:
            mapped_entity = entity_mapping.get(entity, entity)
            real_entities.append(mapped_entity)

        # Strip domain prefixes if present
        entity_ids_short = []
        original_names = []  # Keep track for column mapping later
        for i, entity in enumerate(real_entities):
            if "." in entity:
                entity_ids_short.append(entity.split(".", 1)[-1])
            else:
                entity_ids_short.append(entity)
            # Keep original name for mapping
            original_names.append(entities[i])

        # BULLETPROOF APPROACH: Query each entity separately to avoid OR
        # operator issues. This completely sidesteps the Flux syntax problems
        # by using proven single-entity queries

        # Query each entity separately using proven single-entity method
        entity_dataframes = []
        for i, entity_short in enumerate(entity_ids_short):
            original_entity = entities[i]

            flux_query = ""
            try:
                # Use single entity query (we know this works)
                real_entity = real_entities[i]
                if self._use_series(real_entity):
                    df_single = self._series_frame(
                        real_entity,
                        entity_short,
                        start_time,
                        end_time,
                        _duration_seconds(freq),
                    )
                else:
                    # Ensure timestamps are ISO formatted for Flux
                    start_str = start_time.isoformat()
                    if not start_str.endswith("Z") and "+00:00" in start_str:
                        start_str = start_str.replace("+00:00", "Z")

                    end_str = end_time.isoformat()
                    if not end_str.endswith("Z") and "+00:00" in end_str:
                        end_str = end_str.replace("+00:00", "Z")

                    # Ensure freq is Flux-compatible (e.g. 30min -> 30m)
                    flux_freq = freq.replace("min", "m")

                    # Use time() function to ensure strings are parsed as timestamps
                    flux_query = f"""
                    from(bucket: "{config.INFLUX_BUCKET}")
                    |> range(start: time(v: "{start_str}"), stop: time(v: "{end_str}"))
                    |> filter(fn: (r) => r["_field"] == "value")
                    |> filter(fn: (r) => r["entity_id"] == "{entity_short}")
                    |> group(columns: ["entity_id"])
                    |> aggregateWindow(every: {flux_freq}, fn: mean, createEmpty: false)
                    |> pivot(
                        rowKey: ["_time"],
                        columnKey: ["entity_id"],
                        valueColumn: "_value"
                    )
                    |> sort(columns: ["_time"])
                    """

                    logging.debug(f"Querying entity: {entity_short}")
                    raw = self.query_api.query_data_frame(flux_query)
                    df_single = (
                        pd.concat(raw, ignore_index=True)
                        if isinstance(raw, list)
                        else raw
                    )

                if not df_single.empty:
                    df_single["_time"] = pd.to_datetime(
                        df_single["_time"], utc=True
                    )

                    # Rename column to expected name
                    entity_lower = original_entity.lower()
                    if "indoor" in entity_lower:
                        new_name = "indoor_temperature"
                    elif "outdoor" in entity_lower:
                        new_name = "outdoor_temperature"
                    elif ("outlet" in entity_lower or "flow" in entity_lower):
                        new_name = "outlet_temperature"
                    elif ("pv" in entity_lower or "power" in entity_lower):
                        new_name = "pv_power"
                    elif ("dhw" in entity_lower and "heat" in entity_lower):
                        new_name = "dhw_heating"
                    elif ("heat" in entity_lower and "pump" in entity_lower):
                        new_name = "heat_pump_heating"
                    elif "target" in entity_lower:
                        new_name = "ml_target_temperature"
                    elif "mode" in entity_lower:
                        new_name = "ml_control_mode"
                    else:
                        new_name = original_entity.replace(".", "_")

                    # Rename the data column
                    if entity_short in df_single.columns:
                        df_single.rename(
                            columns={entity_short: new_name}, inplace=True
                        )

                        # Keep only time and value columns to avoid merge conflicts
                        cols_to_keep = ["_time", new_name]
                        df_single = df_single[cols_to_keep]

                    entity_dataframes.append(df_single)

            except Exception as e:
                logging.warning(f"Failed to query entity {entity_short}: {e}")
                if flux_query:
                    logging.error(f"Flux Query: {flux_query}")
                continue

        # Combine all entity dataframes
        if not entity_dataframes:
            return pd.DataFrame()

        # Start with the first dataframe
        result_df = entity_dataframes[0].copy()

        # Merge additional dataframes on time
        for df_additional in entity_dataframes[1:]:
            result_df = pd.merge(
                result_df, df_additional, on="_time", how="outer"
            )

        # Sort by time and clean up
        result_df.sort_values("_time", inplace=True)
        result_df.set_index("_time", inplace=True)
        result_df.index.name = "time"
        result_df.reset_index(inplace=True)

        # Fill missing values
        result_df.ffill(inplace=True)
        result_df.bfill(inplace=True)

        logging.debug(
            f"Successfully combined {len(entity_dataframes)} entities "
            f"into DataFrame with shape {result_df.shape}"
        )
        return result_df

    def get_training_data(
        self,
        lookback_hours: int,
        entity_ids: Optional[List[str]] = None,
    ) -> pd.DataFrame:
        """
        Fetches a comprehensive dataset for model training.

        It queries multiple entities over a specified lookback period,
        pivots the data into a wide format, and performs cleaning steps
        like filling missing values.

        Parameters
        ----------
        lookback_hours : int
            How many hours of history to fetch.
        entity_ids : list[str], optional
            Full HA entity IDs to query (e.g. ``["sensor.rt_mittelwert", ...]``).
            When *None* (default), all entities needed for heating + cooling
            calibration are queried.  Pass a reduced list for cooling-only
            calibration to cut InfluxDB payload.
        """
        if entity_ids is None:
            entity_ids = [
                config.ACTUAL_OUTLET_TEMP_ENTITY_ID,
                config.ACTUAL_TARGET_OUTLET_TEMP_ENTITY_ID,
                config.INDOOR_TEMP_ENTITY_ID,
                config.TV_STATUS_ENTITY_ID,
                config.DHW_STATUS_ENTITY_ID,
                config.DEFROST_STATUS_ENTITY_ID,
                config.DISINFECTION_STATUS_ENTITY_ID,
                config.DHW_BOOST_HEATER_STATUS_ENTITY_ID,
                config.OUTDOOR_TEMP_ENTITY_ID,
                config.PV_POWER_ENTITY_ID,
                config.INLET_TEMP_ENTITY_ID,
                config.FLOW_RATE_ENTITY_ID,
                config.POWER_CONSUMPTION_ENTITY_ID,
                config.FIREPLACE_STATUS_ENTITY_ID,
                config.LIVING_ROOM_TEMP_ENTITY_ID,
                config.WIND_SPEED_ENTITY_ID,
            ]

        series_ids = [eid for eid in entity_ids if self._use_series(eid)]
        plain_ids = [
            eid.split(".", 1)[-1]
            for eid in entity_ids
            if eid not in series_ids
        ]
        stop = datetime.now(timezone.utc)
        start = stop - timedelta(hours=lookback_hours)
        df = pd.DataFrame()
        if plain_ids:
            # With chained sensors both parts must end at the same instant,
            # otherwise the newest window gets two different timestamps.
            df = self._query_training_flux(
                lookback_hours,
                plain_ids,
                (start, stop) if series_ids else None,
            )
        columns = set()
        for entity_id in series_ids:
            column = entity_id.split(".", 1)[-1]
            if not column or column in columns or column in df.columns:
                continue
            columns.add(column)
            try:
                frame = self._series_frame(
                    entity_id, column, start, stop, 300
                )
            except Exception as exc:
                logging.warning(
                    "Could not fetch training data for %s: %s", entity_id, exc
                )
                continue
            if frame.empty:
                continue
            df = (
                frame
                if df.empty
                else pd.merge(df, frame, on="_time", how="outer")
            )

        if series_ids and not df.empty:
            df = df.sort_values("_time").reset_index(drop=True)
        # Return raw pivoted data without gap-filling so that the
        # caller (fetch_historical_data_for_calibration) can detect
        # per-entity coverage gaps before deciding how to fill them.
        return df

    def _query_training_flux(
        self,
        lookback_hours: int,
        short_ids: List[str],
        window: Optional[Tuple[datetime, datetime]] = None,
    ) -> pd.DataFrame:
        """5-minute means of all entities stored under their own names."""
        entity_filter = " or\n                ".join(
            f'r["entity_id"] == "{sid}"' for sid in short_ids
        )

        time_range = f"start: -{lookback_hours}h"
        if window:
            time_range = (
                f'start: time(v: "{window[0].isoformat()}"), '
                f'stop: time(v: "{window[1].isoformat()}")'
            )

        flux_query = f"""
            from(bucket: "{config.INFLUX_BUCKET}")
            |> range({time_range})
            |> filter(fn: (r) => r["_field"] == "value")
            |> filter(fn: (r) =>
                {entity_filter}
            )
            |> aggregateWindow(every: 5m, fn: mean, createEmpty: false)
            |> pivot(
                rowKey:["_time"],
                columnKey:["entity_id"],
                valueColumn:"_value"
            )
            |> sort(columns:["_time"])
        """
        try:
            raw = self.query_api.query_data_frame(flux_query)
            df = (
                pd.concat(raw, ignore_index=True)
                if isinstance(raw, list)
                else raw
            )
            df["_time"] = pd.to_datetime(df["_time"], utc=True)
            df.sort_values("_time", inplace=True)

            return df
        except Exception as exc:
            logging.warning("Could not fetch training data: %s", exc)
            return pd.DataFrame()

    def write_feature_importances(
        self,
        importances: dict,
        bucket: Optional[str] = None,
        org: Optional[str] = None,
        measurement: str = "feature_importance",
        timestamp: Optional[datetime] = None,
    ) -> None:
        """
        Write feature importances as a single InfluxDB point.

        The measurement will be `feature_importance` (configurable). Each
        feature name is written as a field with its importance score.

        Args:
            importances: Mapping of feature name -> importance (float).
            bucket: Target bucket name. If None, uses
                    config.INFLUX_FEATURES_BUCKET.
            org: Influx organization. If None, uses config.INFLUX_ORG.
            measurement: Measurement name to write into.
            timestamp: Optional datetime object to use as the point's
                       timestamp. Defaults to the current UTC time if not
                       provided.
        """
        if not importances:
            logging.debug("No importances to write to InfluxDB.")
            return

        # STRICT SEPARATION: Feature data MUST go to features bucket
        # Do NOT fallback to config.INFLUX_BUCKET (historic data)
        write_bucket = self._get_generated_metrics_bucket(bucket)
        write_org = org or getattr(config, "INFLUX_ORG", None)

        try:
            # Use provided timestamp or current UTC time
            point_time = timestamp if timestamp else datetime.now(timezone.utc)
            p = Point(measurement).tag("source", "ml_heating").time(point_time)

            # Add model exported field as string representation of timestamp
            # if we use an actual timestamp for the point.
            p = p.field("exported", point_time.isoformat())

            # Add each feature as a field (field keys must be strings)
            for feature, val in importances.items():
                # Influx field names may contain dots; replace with
                # underscore for safety
                field_key = feature.replace(".", "_")
                try:
                    p = p.field(field_key, float(val))
                except Exception:
                    # If conversion fails, store 0.0 and log
                    logging.exception(
                        "Failed to convert importance for %s", feature
                    )
                    p = p.field(field_key, 0.0)

            self.write_api.write(bucket=write_bucket, org=write_org, record=p)
            logging.debug(
                "Wrote feature importances to Influx bucket '%s' "
                "(measurement=%s) with timestamp %s",
                write_bucket, measurement, point_time.isoformat()
            )
        except Exception as e:
            logging.exception(
                "Failed to write feature importances to InfluxDB: %s", e
            )
            raise

    def write_prediction_metrics(
        self,
        prediction_metrics: dict,
        bucket: Optional[str] = None,
        org: Optional[str] = None,
        timestamp: Optional[datetime] = None,
    ) -> None:
        """
        Write prediction accuracy metrics to InfluxDB.

        Exports MAE/RMSE tracking data and prediction accuracy percentages
        for the adaptive learning system monitoring.

        Args:
            prediction_metrics: Dict from PredictionMetrics.get_metrics()
            bucket: Target bucket name. If None, uses config.INFLUX_BUCKET.
            org: Influx organization. If None, uses config.INFLUX_ORG.
            timestamp: Optional datetime for the point timestamp.
        """
        if not prediction_metrics:
            logging.debug("No prediction metrics to write to InfluxDB.")
            return

        # STRICT SEPARATION: Prediction metrics go to features bucket
        # as they are generated data, not historic sensor data
        write_bucket = self._get_generated_metrics_bucket(bucket)
        write_org = org or getattr(config, "INFLUX_ORG", None)

        try:
            point_time = timestamp if timestamp else datetime.now(timezone.utc)
            p = (
                Point("ml_prediction_metrics")
                .tag("source", "ml_heating")
                .tag("version", "2.0")
                .time(point_time)
            )

            # MAE metrics for different time windows
            if "1h" in prediction_metrics:
                p = p.field(
                    "mae_1h", float(prediction_metrics["1h"].get("mae", 0.0))
                )
                p = p.field(
                    "rmse_1h", float(prediction_metrics["1h"].get("rmse", 0.0))
                )

            if "6h" in prediction_metrics:
                p = p.field(
                    "mae_6h", float(prediction_metrics["6h"].get("mae", 0.0))
                )
                p = p.field(
                    "rmse_6h", float(prediction_metrics["6h"].get("rmse", 0.0))
                )

            if "24h" in prediction_metrics:
                p = p.field(
                    "mae_24h", float(prediction_metrics["24h"].get("mae", 0.0))
                )
                p = p.field(
                    "rmse_24h",
                    float(prediction_metrics["24h"].get("rmse", 0.0))
                )

            if "all" in prediction_metrics:
                p = p.field(
                    "total_predictions",
                    int(prediction_metrics["all"].get("count", 0))
                )

            # Prediction accuracy breakdown
            accuracy_breakdown = prediction_metrics.get(
                "accuracy_breakdown", {}
            )
            if accuracy_breakdown:
                p = p.field(
                    "accuracy_excellent_pct",
                    float(accuracy_breakdown.get("excellent", {})
                          .get("percentage", 0.0))
                )
                p = p.field(
                    "accuracy_very_good_pct",
                    float(accuracy_breakdown.get("very_good", {})
                          .get("percentage", 0.0))
                )
                p = p.field(
                    "accuracy_good_pct",
                    float(accuracy_breakdown.get("good", {})
                          .get("percentage", 0.0))
                )
                p = p.field(
                    "accuracy_acceptable_pct",
                    float(accuracy_breakdown.get("acceptable", {})
                          .get("percentage", 0.0))
                )

            # Trend analysis
            trends = prediction_metrics.get("trends", {})
            if trends and not trends.get("insufficient_data"):
                p = p.field(
                    "mae_improvement_pct",
                    float(trends.get("mae_improvement_percentage", 0.0))
                )
                p = p.field(
                    "is_improving", bool(trends.get("is_improving", False))
                )

            # Calculate 24h prediction count (approximate)
            total_predictions = prediction_metrics.get("all", {}).get(
                "count", 0
            )
            # Max 288 predictions in 24h (5min intervals)
            predictions_24h = min(288, total_predictions)
            p = p.field("predictions_24h", int(predictions_24h))

            self.write_api.write(bucket=write_bucket, org=write_org, record=p)

            logging.debug(
                "Wrote prediction metrics to InfluxDB bucket '%s' "
                "with MAE(1h)=%.3f",
                write_bucket,
                prediction_metrics.get("1h", {}).get("mae", 0.0)
            )

        except Exception as e:
            logging.exception(
                "Failed to write prediction metrics to InfluxDB: %s", e
            )
            raise

    def write_thermal_learning_metrics(
        self,
        thermal_model,
        bucket: Optional[str] = None,
        org: Optional[str] = None,
        timestamp: Optional[datetime] = None,
    ) -> None:
        """
        Write thermal model learning metrics to InfluxDB.

        Exports current thermal parameters, learning progress, and
        adaptive learning effectiveness metrics.

        Args:
            thermal_model: ThermalEquilibriumModel instance with learning data
            bucket: Target bucket name. If None, uses config.INFLUX_BUCKET.
            org: Influx organization. If None, uses config.INFLUX_ORG.
            timestamp: Optional datetime for the point timestamp.
        """
        try:
            # Get adaptive learning metrics from thermal model
            learning_metrics = thermal_model.get_adaptive_learning_metrics()

            if learning_metrics.get('insufficient_data'):
                logging.debug(
                    "Insufficient thermal learning data for export "
                    "(History: %s/%s)",
                    learning_metrics.get('history_len', '?'),
                    learning_metrics.get('required_len', '5')
                )
                return

            # STRICT SEPARATION: Thermal learning metrics go to features bucket
            # as they are generated data, not historic sensor data
            write_bucket = self._get_generated_metrics_bucket(bucket)
            write_org = org or getattr(config, "INFLUX_ORG", None)
            point_time = timestamp if timestamp else datetime.now(timezone.utc)

            # Write thermal parameters measurement
            p = (
                Point("ml_thermal_parameters")
                .tag("source", "ml_heating")
                .tag("parameter_type", "current")
                .time(point_time)
            )

            # Core thermal parameters
            current_params = learning_metrics.get('current_parameters', {})

            heat_loss_coefficient = current_params.get(
                'heat_loss_coefficient',
                getattr(thermal_model, 'heat_loss_coefficient', 0.0)
            )
            outlet_effectiveness = current_params.get(
                'outlet_effectiveness',
                getattr(thermal_model, 'outlet_effectiveness', 0.0)
            )

            p = p.field("outlet_effectiveness", float(outlet_effectiveness))
            p = p.field("heat_loss_coefficient", float(heat_loss_coefficient))
            p = p.field(
                "thermal_time_constant",
                float(current_params.get(
                    'thermal_time_constant',
                    thermal_model.thermal_time_constant
                ))
            )
            p = p.field(
                "pv_heat_weight",
                float(current_params.get(
                    'pv_heat_weight', getattr(thermal_model, 'pv_heat_weight', 0.0)
                ))
            )
            p = p.field(
                "fireplace_heat_weight",
                float(current_params.get(
                    'fireplace_heat_weight',
                    getattr(thermal_model, 'fireplace_heat_weight', 0.0)
                ))
            )
            p = p.field(
                "tv_heat_weight",
                float(current_params.get(
                    'tv_heat_weight', getattr(thermal_model, 'tv_heat_weight', 0.0)
                ))
            )
            p = p.field(
                "solar_lag_minutes",
                float(current_params.get(
                    'solar_lag_minutes',
                    getattr(thermal_model, 'solar_lag_minutes', 0.0)
                ))
            )
            p = p.field(
                "slab_time_constant_hours",
                float(current_params.get(
                    'slab_time_constant_hours',
                    getattr(thermal_model, 'slab_time_constant_hours', 0.0)
                ))
            )
            p = p.field(
                "heat_source_channels_enabled",
                bool(learning_metrics.get('heat_source_channels_enabled', False))
            )

            if learning_metrics.get('heat_source_channels_enabled', False):
                p = p.field(
                    "delta_t_floor",
                    float(current_params.get('delta_t_floor', 0.0))
                )
                p = p.field(
                    "cloud_factor_exponent",
                    float(current_params.get('cloud_factor_exponent', 1.0))
                )
                p = p.field(
                    "solar_decay_tau_hours",
                    float(current_params.get('solar_decay_tau_hours', 0.0))
                )
                p = p.field(
                    "fp_heat_output_kw",
                    float(current_params.get('fp_heat_output_kw', 0.0))
                )
                p = p.field(
                    "fp_decay_time_constant",
                    float(current_params.get('fp_decay_time_constant', 0.0))
                )
                p = p.field(
                    "room_spread_delay_minutes",
                    float(current_params.get('room_spread_delay_minutes', 0.0))
                )

            # Learning metadata
            p = p.field(
                "learning_confidence",
                float(learning_metrics.get('learning_confidence', 1.0))
            )
            p = p.field(
                "current_learning_rate",
                float(learning_metrics.get('current_learning_rate', 0.01))
            )
            p = p.field(
                "parameter_updates_total",
                int(learning_metrics.get('parameter_updates', 0))
            )

            # Calculate parameter corrections as percentages
            try:
                baseline_effectiveness = getattr(
                    thermal_model,
                    'base_outlet_effectiveness',
                    thermal_model.outlet_effectiveness
                )
                correction_pct = (
                    (thermal_model.outlet_effectiveness -
                     baseline_effectiveness) / baseline_effectiveness
                ) * 100
                p = p.field(
                    "outlet_effectiveness_correction_pct",
                    float(correction_pct)
                )
            except (AttributeError, ZeroDivisionError):
                p = p.field("outlet_effectiveness_correction_pct", 0.0)

            # Parameter stability metrics
            p = p.field(
                "thermal_time_constant_stability",
                float(learning_metrics.get(
                    'thermal_time_constant_stability', 0.0
                ))
            )
            p = p.field(
                "heat_loss_coefficient_stability",
                float(learning_metrics.get(
                    'heat_loss_coefficient_stability', 0.0
                ))
            )
            p = p.field(
                "outlet_effectiveness_stability",
                float(learning_metrics.get(
                    'outlet_effectiveness_stability', 0.0
                ))
            )

            # Calculate 24h parameter updates
            # Max 288 updates in 24h
            parameter_updates_24h = min(
                learning_metrics.get('parameter_updates', 0), 288
            )
            p = p.field("parameter_updates_24h", int(parameter_updates_24h))

            self.write_api.write(bucket=write_bucket, org=write_org, record=p)

            logging.debug(
                "Wrote thermal learning metrics to InfluxDB: "
                "effectiveness=%.3f, confidence=%.2f",
                thermal_model.outlet_effectiveness,
                learning_metrics.get('learning_confidence', 1.0)
            )

        except Exception as e:
            logging.exception(
                "Failed to write thermal learning metrics to InfluxDB: %s", e
            )
            raise

    def write_learning_phase_metrics(
        self,
        learning_phase_data: dict,
        bucket: Optional[str] = None,
        org: Optional[str] = None,
        timestamp: Optional[datetime] = None,
    ) -> None:
        """
        Write learning phase classification metrics to InfluxDB.

        Exports current learning phase, stability scores, and learning
        distribution statistics for hybrid learning monitoring.

        Args:
            learning_phase_data: Dict with learning phase information
            bucket: Target bucket name. If None, uses config.INFLUX_BUCKET.
            org: Influx organization. If None, uses config.INFLUX_ORG.
            timestamp: Optional datetime for the point timestamp.
        """
        if not learning_phase_data:
            logging.debug("No learning phase data to write to InfluxDB.")
            return

        # STRICT SEPARATION: Learning phase metrics go to features bucket
        # as they are generated data, not historic sensor data
        write_bucket = self._get_generated_metrics_bucket(bucket)
        write_org = org or getattr(config, "INFLUX_ORG", None)

        try:
            point_time = timestamp if timestamp else datetime.now(timezone.utc)
            current_phase = learning_phase_data.get(
                'current_learning_phase', 'unknown'
            )

            p = (
                Point("ml_learning_phase")
                .tag("source", "ml_heating")
                .tag("learning_phase", current_phase)
                .time(point_time)
            )

            # Current learning state
            p = p.field("current_learning_phase", str(current_phase))
            p = p.field(
                "stability_score",
                float(learning_phase_data.get('stability_score', 0.0))
            )
            p = p.field(
                "learning_weight_applied",
                float(learning_phase_data.get('learning_weight_applied', 0.0))
            )
            p = p.field(
                "stable_period_duration_min",
                int(learning_phase_data.get('stable_period_duration_min', 0))
            )

            # Learning distribution (24h counts)
            learning_updates_24h = learning_phase_data.get(
                'learning_updates_24h', {}
            )
            p = p.field(
                "high_confidence_updates_24h",
                int(learning_updates_24h.get('high_confidence', 0))
            )
            p = p.field(
                "low_confidence_updates_24h",
                int(learning_updates_24h.get('low_confidence', 0))
            )
            p = p.field(
                "skipped_updates_24h",
                int(learning_updates_24h.get('skipped', 0))
            )

            # Learning effectiveness metrics
            p = p.field(
                "learning_efficiency_pct",
                float(learning_phase_data.get('learning_efficiency_pct', 0.0))
            )
            p = p.field(
                "correction_stability",
                float(learning_phase_data.get('correction_stability', 0.0))
            )
            p = p.field(
                "false_learning_prevention_pct",
                float(learning_phase_data.get(
                    'false_learning_prevention_pct', 0.0
                ))
            )

            self.write_api.write(bucket=write_bucket, org=write_org, record=p)

            logging.debug(
                "Wrote learning phase metrics to InfluxDB: "
                "phase=%s, stability=%.2f",
                current_phase,
                learning_phase_data.get('stability_score', 0.0)
            )

        except Exception as e:
            logging.exception(
                "Failed to write learning phase metrics to InfluxDB: %s", e
            )
            raise

    def write_trajectory_prediction_metrics(
        self,
        trajectory_data: dict,
        bucket: Optional[str] = None,
        org: Optional[str] = None,
        timestamp: Optional[datetime] = None,
    ) -> None:
        """
        Write trajectory prediction metrics to InfluxDB.

        Exports trajectory accuracy, overshoot prevention, and forecast
        integration quality metrics for monitoring trajectory predictions.

        Args:
            trajectory_data: Dict with trajectory prediction metrics
            bucket: Target bucket name. If None, uses config.INFLUX_BUCKET.
            org: Influx organization. If None, uses config.INFLUX_ORG.
            timestamp: Optional datetime for the point timestamp.
        """
        if not trajectory_data:
            logging.debug(
                "No trajectory prediction data to write to InfluxDB."
            )
            return

        # STRICT SEPARATION: Trajectory metrics go to features bucket
        # as they are generated data, not historic sensor data
        write_bucket = self._get_generated_metrics_bucket(bucket)
        write_org = org or getattr(config, "INFLUX_ORG", None)

        try:
            point_time = timestamp if timestamp else datetime.now(timezone.utc)
            prediction_horizon = trajectory_data.get(
                'prediction_horizon', '4h'
            )

            p = (
                Point("ml_trajectory_prediction")
                .tag("source", "ml_heating")
                .tag("prediction_horizon", prediction_horizon)
                .time(point_time)
            )

            # Trajectory accuracy by different horizons
            trajectory_accuracy = trajectory_data.get(
                'trajectory_accuracy', {}
            )
            p = p.field(
                "trajectory_mae_1h",
                float(trajectory_accuracy.get('mae_1h', 0.0))
            )
            p = p.field(
                "trajectory_mae_2h",
                float(trajectory_accuracy.get('mae_2h', 0.0))
            )
            p = p.field(
                "trajectory_mae_4h",
                float(trajectory_accuracy.get('mae_4h', 0.0))
            )

            # Overshoot prevention metrics
            overshoot_data = trajectory_data.get('overshoot_prevention', {})
            p = p.field(
                "overshoot_predicted",
                bool(overshoot_data.get('overshoot_predicted', False))
            )
            p = p.field(
                "overshoot_prevented_24h",
                int(overshoot_data.get('prevented_24h', 0))
            )
            p = p.field(
                "undershoot_prevented_24h",
                int(overshoot_data.get('undershoot_prevented_24h', 0))
            )

            # Convergence analysis
            convergence_data = trajectory_data.get('convergence', {})
            p = p.field(
                "convergence_time_avg_min",
                float(convergence_data.get('avg_time_minutes', 0.0))
            )
            p = p.field(
                "convergence_accuracy_pct",
                float(convergence_data.get('accuracy_percentage', 0.0))
            )

            # Forecast integration quality
            forecast_data = trajectory_data.get('forecast_integration', {})
            p = p.field(
                "weather_forecast_available",
                bool(forecast_data.get('weather_available', False))
            )
            p = p.field(
                "pv_forecast_available",
                bool(forecast_data.get('pv_available', False))
            )
            p = p.field(
                "forecast_integration_quality",
                float(forecast_data.get('quality_score', 0.0))
            )

            self.write_api.write(bucket=write_bucket, org=write_org, record=p)

            logging.debug(
                "Wrote trajectory prediction metrics to InfluxDB: "
                "horizon=%s, mae_1h=%.3f",
                prediction_horizon,
                trajectory_accuracy.get('mae_1h', 0.0)
            )

        except Exception as e:
            logging.exception(
                "Failed to write trajectory prediction metrics to "
                "InfluxDB: %s",
                e
            )
            raise

    def write_shadow_mode_benchmarks(
        self,
        benchmark_data: dict,
        bucket: Optional[str] = None,
        org: Optional[str] = None,
        timestamp: Optional[datetime] = None,
    ) -> None:
        """
        Write shadow mode ML vs Heat Curve benchmark data to InfluxDB.

        Exports comparison data showing ML predictions vs actual heat curve
        settings for energy efficiency analysis and model validation.

        Args:
            benchmark_data: Dict with ML vs heat curve comparison data
            bucket: Target bucket name. If None, uses config.INFLUX_BUCKET.
            org: Influx organization. If None, uses config.INFLUX_ORG.
            timestamp: Optional datetime for the point timestamp.
        """
        if not benchmark_data:
            logging.debug(
                "No shadow mode benchmark data to write to InfluxDB."
            )
            return

        # STRICT SEPARATION: Shadow benchmarks go to features bucket
        # as they are generated data, not historic sensor data
        write_bucket = self._get_generated_metrics_bucket(bucket)
        write_org = org or getattr(config, "INFLUX_ORG", None)

        try:
            point_time = timestamp if timestamp else datetime.now(timezone.utc)

            p = (
                Point("ml_heating_shadow_benchmark")
                .tag("source", "ml_heating")
                .tag("mode", "shadow")
                .time(point_time)
            )

            # Core benchmark metrics
            p = p.field(
                "ml_outlet_prediction",
                float(benchmark_data.get('ml_outlet_prediction', 0.0))
            )
            p = p.field(
                "heat_curve_outlet_actual",
                float(benchmark_data.get('heat_curve_outlet_actual', 0.0))
            )
            p = p.field(
                "efficiency_advantage",
                float(benchmark_data.get('efficiency_advantage', 0.0))
            )

            # Additional contextual data if available
            if 'target_temp' in benchmark_data:
                p = p.field(
                    "target_temp", float(benchmark_data['target_temp'])
                )
            if 'outdoor_temp' in benchmark_data:
                p = p.field(
                    "outdoor_temp", float(benchmark_data['outdoor_temp'])
                )

            # Calculate efficiency metrics
            ml_prediction = benchmark_data.get('ml_outlet_prediction', 0.0)
            hc_actual = benchmark_data.get('heat_curve_outlet_actual', 0.0)

            if hc_actual > 0:
                # Energy savings percentage (positive = ML more efficient)
                energy_savings_pct = (
                    (hc_actual - ml_prediction) / hc_actual
                ) * 100
                p = p.field("energy_savings_pct", float(energy_savings_pct))

                # Efficiency comparison category
                if energy_savings_pct > 5:
                    efficiency_category = "ml_much_better"
                elif energy_savings_pct > 1:
                    efficiency_category = "ml_better"
                elif energy_savings_pct > -1:
                    efficiency_category = "similar"
                elif energy_savings_pct > -5:
                    efficiency_category = "hc_better"
                else:
                    efficiency_category = "hc_much_better"

                p = p.tag("efficiency_category", efficiency_category)

            self.write_api.write(bucket=write_bucket, org=write_org, record=p)

            logging.debug(
                "Wrote shadow mode benchmark to InfluxDB: "
                "ML=%.1f°C, HC=%.1f°C, advantage=%+.1f°C",
                ml_prediction,
                hc_actual,
                benchmark_data.get('efficiency_advantage', 0.0)
            )

        except Exception as e:
            logging.exception(
                "Failed to write shadow mode benchmark data to InfluxDB: %s", e
            )
            raise

    def write_thermodynamic_metrics(
        self,
        metrics: dict,
        bucket: Optional[str] = None,
        org: Optional[str] = None,
        timestamp: Optional[datetime] = None,
    ) -> None:
        """
        Write thermodynamic metrics (COP, Power, Delta T) to InfluxDB.

        Args:
            metrics: Dict containing cop_realtime, thermal_power_kw,
                     delta_t, etc.
            bucket: Target bucket name. If None, uses config.INFLUX_BUCKET.
            org: Influx organization. If None, uses config.INFLUX_ORG.
            timestamp: Optional datetime for the point timestamp.
        """
        if not metrics:
            return

        # STRICT SEPARATION: Thermodynamic metrics go to features bucket
        # as they are generated data, not historic sensor data
        write_bucket = self._get_generated_metrics_bucket(bucket)
        write_org = org or getattr(config, "INFLUX_ORG", None)

        try:
            point_time = timestamp if timestamp else datetime.now(timezone.utc)
            p = (
                Point("ml_thermodynamics")
                .tag("source", "ml_heating")
                .time(point_time)
            )

            p = p.field(
                "cop_realtime", float(metrics.get("cop_realtime", 0.0))
            )
            p = p.field(
                "thermal_power_kw",
                float(metrics.get("thermal_power_kw", 0.0))
            )
            p = p.field("delta_t", float(metrics.get("delta_t", 0.0)))
            p = p.field("flow_rate", float(metrics.get("flow_rate", 0.0)))
            p = p.field("inlet_temp", float(metrics.get("inlet_temp", 0.0)))

            self.write_api.write(bucket=write_bucket, org=write_org, record=p)
            logging.debug("Wrote thermodynamic metrics to InfluxDB")
        except Exception as e:
            logging.error("Failed to write thermodynamic metrics: %s", e)
            raise


def create_influx_service():
    """
    Factory function to create an instance of the InfluxService.

    It reads the necessary connection details from the config module.
    """
    return InfluxService(
        config.INFLUX_URL, config.INFLUX_TOKEN, config.INFLUX_ORG
    )


# Singleton instance for global access
_influx_service_instance = None


def get_influx_service():
    """
    Get the global InfluxService instance.

    Creates a singleton instance on first call for efficient resource usage.
    Used by benchmarking and other systems that need InfluxDB access.

    Returns:
        InfluxService instance or None if configuration is missing
    """
    global _influx_service_instance

    if _influx_service_instance is None:
        try:
            _influx_service_instance = create_influx_service()
            logging.debug("Created InfluxService singleton instance")
        except Exception as e:
            logging.warning(f"Failed to create InfluxService: {e}")
            _influx_service_instance = None

    return _influx_service_instance


def reset_influx_service():
    """Reset the singleton instance (useful for testing)."""
    global _influx_service_instance
    if _influx_service_instance:
        try:
            _influx_service_instance.close()
        except Exception:
            pass
    _influx_service_instance = None


def _cleanup_influx_service():
    """Cleanup function to close the InfluxService on exit."""
    reset_influx_service()


atexit.register(_cleanup_influx_service)
