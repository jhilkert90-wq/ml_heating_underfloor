"""
Minimal InfluxDB 1.x HTTP client (InfluxQL) used by :mod:`influx_service`.
"""
import json
import math
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional, Tuple

import requests

try:
    from .influx_mapping import Selector
except ImportError:
    from influx_mapping import Selector  # type: ignore

AGGREGATIONS = ("mean", "max", "min", "last", "first", "sum")


class InfluxV1Error(RuntimeError):
    """An InfluxDB 1.x request failed."""


def split_database(bucket: str) -> Tuple[str, Optional[str]]:
    """Split ``"database/retention_policy"`` (the policy is optional)."""
    database, _, policy = str(bucket).partition("/")
    return database, policy or None


def quote_identifier(name: str) -> str:
    return '"' + name.replace("\\", "\\\\").replace('"', '\\"') + '"'


def quote_string(value: str) -> str:
    return "'" + value.replace("\\", "\\\\").replace("'", "\\'") + "'"


def _rfc3339(moment: datetime) -> str:
    return moment.astimezone(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%fZ")


def _tag_conditions(selector: Selector) -> List[str]:
    return [
        f"{quote_identifier(key)} = {quote_string(value)}"
        for key, value in selector.tag_filters()
    ]


def build_measurements_query(selector: Selector) -> str:
    """Names of all measurements holding the selector's tags."""
    conditions = " AND ".join(_tag_conditions(selector))
    where = f" WHERE {conditions}" if conditions else ""
    return f"SHOW MEASUREMENTS{where}"


def build_series_query(
    selector: Selector,
    retention_policy: Optional[str],
    start: datetime,
    stop: datetime,
    every_seconds: Optional[int] = None,
    agg_fn: str = "mean",
) -> str:
    """SELECT for one series; aggregated when ``every_seconds`` is given."""
    field = quote_identifier(selector.field)
    if every_seconds:
        agg_fn = agg_fn if agg_fn in AGGREGATIONS else "mean"
        column = f'{agg_fn}({field}) AS "value"'
    else:
        column = f'{field} AS "value"'
    source = (
        quote_identifier(selector.measurement)
        if selector.measurement
        else "/.*/"
    )
    if retention_policy:
        source = f"{quote_identifier(retention_policy)}.{source}"
    conditions = _tag_conditions(selector)
    conditions.append(f"time >= {quote_string(_rfc3339(start))}")
    conditions.append(f"time < {quote_string(_rfc3339(stop))}")
    query = f"SELECT {column} FROM {source} WHERE {' AND '.join(conditions)}"
    if every_seconds:
        query += f" GROUP BY time({int(every_seconds)}s) fill(none)"
    return query


def to_float(value: Any) -> Optional[float]:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if math.isfinite(number) else None


class InfluxV1Client:
    """Talks to the ``/query`` and ``/write`` endpoints of InfluxDB 1.x."""

    def __init__(
        self,
        url: str,
        username: str = "",
        password: str = "",
        timeout: float = 30,
    ):
        self.url = url.rstrip("/")
        self.timeout = timeout
        self.session = requests.Session()
        if username:
            self.session.auth = (username, password or "")

    def close(self) -> None:
        self.session.close()

    @staticmethod
    def _error_text(response: requests.Response) -> str:
        try:
            message = response.json().get("error", response.text)
        except (ValueError, AttributeError):
            message = response.text
        return f"HTTP {response.status_code}: {str(message).strip()}"

    def query(
        self,
        statement: str,
        database: str,
        timeout: Optional[float] = None,
    ) -> List[Dict[str, Any]]:
        """Run one InfluxQL statement and return its series."""
        # Chunked responses avoid the server's max-row-limit truncation.
        try:
            response = self.session.post(
                f"{self.url}/query",
                data={
                    "db": database,
                    "q": statement,
                    "epoch": "ms",
                    "chunked": "true",
                },
                timeout=timeout or self.timeout,
            )
        except requests.RequestException as exc:
            raise InfluxV1Error(f"InfluxDB not reachable: {exc}") from exc
        if response.status_code != 200:
            raise InfluxV1Error(self._error_text(response))

        series: List[Dict[str, Any]] = []
        try:
            documents = [
                json.loads(line)
                for line in response.text.splitlines()
                if line.strip()
            ]
        except ValueError as exc:
            raise InfluxV1Error("Invalid response from InfluxDB.") from exc
        for document in documents:
            if document.get("error"):
                raise InfluxV1Error(document["error"])
            for result in document.get("results", []):
                if result.get("error"):
                    raise InfluxV1Error(result["error"])
                series.extend(result.get("series", []))
        return series

    def write_lines(self, lines: str, bucket: str) -> None:
        database, policy = split_database(bucket)
        params = {"db": database, "precision": "ns"}
        if policy:
            params["rp"] = policy
        try:
            response = self.session.post(
                f"{self.url}/write",
                params=params,
                data=lines.encode("utf-8"),
                timeout=self.timeout,
            )
        except requests.RequestException as exc:
            raise InfluxV1Error(f"InfluxDB not reachable: {exc}") from exc
        if response.status_code not in (200, 204):
            raise InfluxV1Error(self._error_text(response))


class InfluxV1WriteApi:
    """Offers the ``write()`` signature of the InfluxDB 2.x write API."""

    def __init__(self, client: InfluxV1Client):
        self.client = client

    def write(self, bucket: str, org: Any = None, record: Any = None) -> None:
        line = record.to_line_protocol()
        if line:
            self.client.write_lines(line, bucket)
