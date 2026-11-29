"""
Time-grid helpers for calibration data.

Historical data arrives on a 5-minute grid, while the control loop and the
feature history work with their own step lengths. Code that counts rows
("steps per hour", "the last 18 samples") has to use the same grid.
"""
from typing import List, Optional, Sequence

import pandas as pd


def data_step_minutes(df: pd.DataFrame) -> Optional[float]:
    """Typical spacing of ``df["_time"]`` in minutes (``None`` if unknown)."""
    if "_time" not in df.columns or len(df) < 2:
        return None
    times = pd.to_datetime(df["_time"], utc=True, errors="coerce")
    deltas = times.sort_values().diff().dt.total_seconds().dropna()
    deltas = deltas[deltas > 0]
    if deltas.empty:
        return None
    return float(deltas.median()) / 60.0


def resample_to_step(df: pd.DataFrame, step_minutes: int) -> pd.DataFrame:
    """
    Average numeric columns onto a ``step_minutes`` grid.

    Data that is already as coarse as the requested step is returned
    unchanged. Empty windows (gaps) are dropped.
    """
    current = data_step_minutes(df)
    if current is None or current >= step_minutes * 0.9:
        return df
    frame = df.copy()
    frame["_time"] = pd.to_datetime(frame["_time"], utc=True, errors="coerce")
    frame = frame.dropna(subset=["_time"]).set_index("_time").sort_index()
    numeric = frame.apply(pd.to_numeric, errors="coerce")
    result = numeric.resample(f"{int(step_minutes)}min").mean()
    return result.dropna(how="all").reset_index()


def coarsen_history(
    values: Sequence[float],
    from_step_minutes: Optional[float],
    to_step_minutes: float,
) -> List[float]:
    """
    Average a history (oldest first) onto a coarser step.

    Groups are aligned to the newest value; an incomplete oldest group is
    dropped.
    """
    values = list(values)
    if not from_step_minutes or from_step_minutes <= 0:
        return values
    size = int(round(to_step_minutes / from_step_minutes))
    if size <= 1 or len(values) < size:
        return values
    result = []
    for end in range(len(values), size - 1, -size):
        group = pd.Series(values[end - size:end], dtype=float)
        result.append(float(group.mean()))
    return result[::-1]
