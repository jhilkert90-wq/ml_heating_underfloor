"""Data layer for identifying the two-node model (P3b).

Shared by the CSV fit script, the nightly Home Assistant ingest and the nightly
fit, so every source is turned into the same 10-minute grid with the same rules:

* everything in UTC, value = mean over (t - 10 min, t]
* ``P``  heat into the floor loop [kW]: thermal power, 0 while DHW is active,
  negative while defrosting
* ``heating``  floor loop heated (supply - return >= 1 K and no DHW)
* ``fireplace`` / ``sun``  share of the interval the flag was on
* ``ok``  interval has enough measurements for room, outdoor, supply, return
  and power

Grid columns: RT, AT, VLT, RLT, P, PV (W), sun, fireplace, dhw, heating, ok.
"""

from __future__ import annotations

from dataclasses import replace
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

from . import two_node_model as tn

GRID = "10min"
DATA_RULES_VERSION = 1
GRID_COLUMNS = ["RT", "AT", "VLT", "RLT", "P", "PV", "sun", "fireplace", "dhw", "heating", "ok"]
LEADS = np.array([6, 12, 18, 24, 36, 48])  # steps (1, 2, 3, 4, 6, 8 h)
HORIZON = 48
WARMUP = 72  # 12 h screed observer before each window
FIT_NAMES = ["cr", "cs", "r", "u", "gpv", "bl", "q0", "s0", "eta"]
FIT_LB = {"cr": 0.5, "cs": 0.5, "r": 0.05, "u": 0.02, "gpv": 0.0, "bl": 0.0,
          "q0": -2.0, "s0": -4.0, "eta": 0.05, "gfp": 0.0}
FIT_UB = {"cr": 80.0, "cs": 80.0, "r": 10.0, "u": 0.6, "gpv": 5.0, "bl": 1.0,
          "q0": 2.0, "s0": 4.0, "eta": 1.0, "gfp": 15.0}
# Scale of a "normal" parameter change for the regularisation towards a prior.
PRIOR_SCALE = {"cr": 5.0, "cs": 1.0, "r": 0.2, "u": 0.02, "gpv": 0.2, "bl": 0.1,
               "q0": 0.2, "s0": 0.5, "eta": 0.1, "gfp": 1.0}
PARAM_KEYS = ["cr", "cs", "r", "u", "gpv", "bl", "gfp", "q0", "s0", "eta"]
MIN_KNOWN_SHARE = 0.5


def utc(t) -> pd.Timestamp:
    t = pd.Timestamp(t)
    return t.tz_localize("UTC") if t.tzinfo is None else t.tz_convert("UTC")


def grid_index(start, end) -> pd.DatetimeIndex:
    """10-min labels (interval ends) of the complete intervals inside (start, end]."""
    # interval (L - 10 min, L] must start at or after ``start``
    first = utc(start).ceil(GRID) + pd.Timedelta(GRID)
    return pd.date_range(first, utc(end).floor(GRID), freq=GRID)


def finalize(g: pd.DataFrame) -> pd.DataFrame:
    """Derived columns shared by all sources."""
    g = g.copy()
    for col in ("sun", "fireplace", "dhw"):
        g[col] = g[col].fillna(0.0) if col in g else 0.0
    g["heating"] = (((g.VLT - g.RLT) >= 1.0) & (g.dhw < 0.5)).astype(float)
    if "ok" not in g:
        g["ok"] = g[["RT", "AT", "P", "VLT", "RLT"]].notna().all(axis=1)
    g["ok"] = g["ok"].astype(bool) & g[["RT", "AT", "P", "VLT", "RLT", "PV"]].notna().all(axis=1)
    return g


# ---------------------------------------------------------------------------
# Home Assistant state changes -> grid
# ---------------------------------------------------------------------------
def events_to_minutes(
    events: Sequence[Tuple[pd.Timestamp, Optional[float]]], start, end,
) -> pd.Series:
    """Zero-order hold of state changes, sampled every minute in [start, end).

    ``None`` / NaN (unavailable) holds as NaN until the next valid state.
    """
    minutes = pd.date_range(utc(start).floor("min"), utc(end).ceil("min"), freq="1min", inclusive="left")
    if not len(events):
        return pd.Series(np.nan, index=minutes)
    ev = pd.Series(
        [np.nan if v is None else float(v) for _, v in events],
        index=pd.DatetimeIndex([utc(t) for t, _ in events]),
    ).sort_index()
    ev = ev[~ev.index.duplicated(keep="last")]
    pos = ev.index.searchsorted(minutes, side="right") - 1
    vals = np.where(pos >= 0, ev.to_numpy()[np.clip(pos, 0, None)], np.nan)
    return pd.Series(vals, index=minutes)


def minutes_to_grid(series: pd.Series, index: pd.DatetimeIndex) -> Tuple[pd.Series, pd.Series]:
    """10-min mean of minute samples in (t-10, t] and share of valid minutes."""
    shifted = series.copy()
    shifted.index = shifted.index + pd.Timedelta("1min")   # minute m covers (m, m+1]
    mean = shifted.resample(GRID, label="right", closed="right").mean().reindex(index)
    share = shifted.notna().resample(GRID, label="right", closed="right").mean().reindex(index)
    return mean, share.fillna(0.0)


def grid_from_events(
    events: Dict[str, Sequence[Tuple[pd.Timestamp, Optional[float]]]], start, end,
) -> pd.DataFrame:
    """Build the grid from HA state changes.

    ``events`` keys: room, outdoor, outlet, inlet, power_w, pv_w and optional
    dhw, fireplace, sun (0/1).  Power is in W like the sensors.
    """
    idx = grid_index(start, end)
    lo = idx[0] - pd.Timedelta(GRID) if len(idx) else utc(start)
    hi = idx[-1] if len(idx) else utc(end)
    m = {k: events_to_minutes(v, lo, hi) for k, v in events.items()}
    dhw_min = m.get("dhw")
    power = m["power_w"] / 1000.0
    if dhw_min is not None:
        power = power.where(~(dhw_min.fillna(0.0) > 0.5), 0.0)
    g = pd.DataFrame(index=idx)
    shares = []
    for col, key in (("RT", "room"), ("AT", "outdoor"), ("VLT", "outlet"), ("RLT", "inlet")):
        g[col], share = minutes_to_grid(m[key], idx)
        shares.append(share)
    g["P"], share = minutes_to_grid(power, idx)
    shares.append(share)
    pv, _ = minutes_to_grid(m["pv_w"].clip(lower=0.0), idx) if "pv_w" in m else (pd.Series(0.0, index=idx), None)
    g["PV"] = pv.fillna(0.0)
    for col in ("dhw", "fireplace", "sun"):
        if col in m:
            g[col], _ = minutes_to_grid(m[col], idx)
    g["ok"] = np.all([s.to_numpy() >= MIN_KNOWN_SHARE for s in shares], axis=0)
    return finalize(g)


# ---------------------------------------------------------------------------
# CSV exports -> grid (format of the identification exports)
# ---------------------------------------------------------------------------
ROOM_WEIGHTS = {"RT_Flur_OG": 2, "RT_K1": 1, "RT_K2": 1, "RT_K3": 1,
                "RT_AZ": 1, "RT_WZ": 1, "RT_Flur_EG": 1}


def _read_time_csv(path: str, col: str) -> pd.DataFrame:
    df = pd.read_csv(path)
    df[col] = pd.to_datetime(df[col], utc=True, format="ISO8601")
    df = df.set_index(col).sort_index()
    return df[~df.index.duplicated(keep="first")]


def _agg(series: pd.Series, how: str = "mean") -> pd.Series:
    return series.resample(GRID, label="right", closed="right").agg(how)


def pv_to_grid(pv: pd.DataFrame, index: pd.DatetimeIndex) -> pd.Series:
    """PV [W] on the grid from a HA history export (statistics + state changes)."""
    ts = pd.to_datetime(pv["last_changed"], utc=True, format="ISO8601")
    val = pd.to_numeric(pv["state"], errors="coerce")
    frame = pd.DataFrame({"ts": ts, "v": val}).dropna().drop_duplicates("ts").sort_values("ts")
    is_stat = (
        (frame.ts.dt.minute == 0) & (frame.ts.dt.second == 0)
        & (frame.ts.dt.microsecond == 0)
    )
    out = pd.Series(np.nan, index=index)
    # hourly statistics: value describes the hour that ENDS at the stamp
    for stamp, v in frame.loc[is_stat, ["ts", "v"]].itertuples(index=False):
        mask = (index > stamp - pd.Timedelta("1h")) & (index <= stamp)
        out[mask] = v
    events = frame.loc[~is_stat].set_index("ts").v
    if len(events):
        first = events.index.min()
        minutes = pd.date_range(first.ceil("min"), index.max(), freq="1min")
        held = events.reindex(events.index.union(minutes)).ffill().reindex(minutes)
        ev_grid = held.resample(GRID, label="right", closed="right").mean()
        sel = index > first
        out[sel] = ev_grid.reindex(index[sel]).values
    return out


def grid_from_csv(
    sensors_csv: str, rooms_csv: str, pv_csv: str, start: str,
    fireplace_threshold: float = 55.0,
) -> pd.DataFrame:
    t0 = utc(start)
    rooms = _read_time_csv(rooms_csv, "time").loc[t0 - pd.Timedelta("13h"):]
    sens = _read_time_csv(sensors_csv, "time").loc[t0 - pd.Timedelta("13h"):]
    pv = pd.read_csv(pv_csv)

    rt = sum(rooms[c] * w for c, w in ROOM_WEIGHTS.items()) / sum(ROOM_WEIGHTS.values())
    end = min(rooms.index.max(), sens.index.max()).floor(GRID)
    idx = pd.date_range((t0 - pd.Timedelta("12h")).ceil(GRID), end, freq=GRID)
    g = pd.DataFrame(index=idx)
    g["RT"] = _agg(rt).reindex(idx)
    g["RT_n"] = _agg(rt, "count").reindex(idx).fillna(0)
    for c in ("VLT", "RLT", "AT", "Helligkeit"):
        g[c] = _agg(sens[c]).reindex(idx)
    g["sens_n"] = _agg(sens["AT"], "count").reindex(idx).fillna(0)
    dhw = sens["Pth_WW"] > 0
    g["dhw"] = _agg(dhw.astype(float)).reindex(idx)
    g["fireplace"] = _agg((sens["BT53"] > fireplace_threshold).astype(float), "max").reindex(idx)
    g["sun"] = _agg(sens["Sonnenschutz_aktiv"]).reindex(idx) if "Sonnenschutz_aktiv" in sens else 0.0
    p_slab = sens["Pth"].where(~dhw, 0.0).fillna(sens["Pth_H"].where(~dhw, 0.0))
    g["P"] = _agg(p_slab).reindex(idx) / 1000.0
    g["PV"] = pv_to_grid(pv, idx)
    dark = g["Helligkeit"].fillna(0) < 50
    g.loc[g.PV.isna() & dark, "PV"] = 0.0
    g["PV"] = g["PV"].interpolate(limit=6)
    g["ok"] = (g.RT_n >= 5) & (g.sens_n >= 3)
    return finalize(g)


# ---------------------------------------------------------------------------
# Windows / simulation
# ---------------------------------------------------------------------------
def window_starts(g: pd.DataFrame, t_from, t_to, with_fireplace=False, every=3) -> np.ndarray:
    """Start indices with complete data; fireplace windows only if requested.

    ``with_fireplace=False`` excludes windows touching a fireplace period
    (3 h before start to end of horizon), ``True`` returns only those.
    """
    bad = ~g["ok"].to_numpy(dtype=bool)
    fire = g.fireplace.to_numpy() > 0
    times = g.index
    i0 = max(int(np.searchsorted(times, utc(t_from))), WARMUP + 18)
    i1 = min(int(np.searchsorted(times, utc(t_to))), len(g) - HORIZON - 1)
    out = []
    for i in range(i0, i1, every):
        if bad[i - WARMUP:i + HORIZON + 1].any():
            continue
        # contiguous 10-min grid required (store may have holes)
        if times[i + HORIZON] - times[i - WARMUP] != pd.Timedelta(GRID) * (HORIZON + WARMUP):
            continue
        if fire[i - 18:i + HORIZON + 1].any() == with_fireplace:
            out.append(i)
    return np.array(out, dtype=int)


class Windows:
    """Arrays for many start windows (axis 0 = window, axis 1 = step)."""

    def __init__(self, g: pd.DataFrame, starts: np.ndarray):
        def take(col, off, n):
            a = g[col].to_numpy(float)
            return np.stack([a[i + off:i + off + n] for i in starts]) if len(starts) else np.empty((0, n))

        self.starts = starts
        self.rt0 = g.RT.to_numpy(float)[starts] if len(starts) else np.empty(0)
        self.obs = take("RT", 1, HORIZON)[:, LEADS - 1]
        self.ta = take("AT", 1, HORIZON)
        self.pv = take("PV", 1, HORIZON) / 1000.0
        self.sun = take("sun", 1, HORIZON)
        self.fire = take("fireplace", 1, HORIZON)
        self.outlet = take("VLT", 1, HORIZON)
        self.heating = take("heating", 1, HORIZON)
        self.w_p = take("P", -WARMUP + 1, WARMUP)
        self.w_rt = take("RT", -WARMUP + 1, WARMUP)
        self.w_rlt0 = g.RLT.to_numpy(float)[starts - WARMUP] if len(starts) else np.empty(0)

    def __len__(self):
        return len(self.starts)


def screed_at_start(p: tn.TwoNodeParams, w: Windows) -> np.ndarray:
    ts = w.w_rlt0 + p.s0
    for k in range(WARMUP):
        ts = ts + tn.STEP_H * (w.w_p[:, k] - (ts - w.w_rt[:, k]) / p.r) / p.cs
    return ts


def predict(p: tn.TwoNodeParams, w: Windows) -> np.ndarray:
    gain = tn.gains_kw(p, w.pv, w.sun, w.fire)
    tr, _ = tn.simulate(p, w.rt0, screed_at_start(p, w), w.ta, gain,
                        outlet=w.outlet, heating=w.heating)
    return tr[:, LEADS - 1]


def metrics(pred: np.ndarray, obs: np.ndarray) -> Dict[str, Tuple[float, float]]:
    err = obs - pred
    if not len(err):
        return {f"{l / 6:g}h": (float("nan"), float("nan")) for l in LEADS}
    return {f"{l / 6:g}h": (float(np.abs(err[:, k]).mean()), float(err[:, k].mean()))
            for k, l in enumerate(LEADS)}


# ---------------------------------------------------------------------------
# Fit
# ---------------------------------------------------------------------------
def fit(
    train: Windows,
    base: tn.TwoNodeParams,
    fire: Optional[Windows] = None,
    prior: Optional[tn.TwoNodeParams] = None,
    prior_weight: float = 0.0,
    fixed: Iterable[str] = (),
    x0: Optional[tn.TwoNodeParams] = None,
) -> tn.TwoNodeParams:
    """Least squares on multi-step prediction errors.

    ``prior`` + ``prior_weight`` pull poorly identified directions towards the
    prior (penalty per parameter = weight * sqrt(N) * change / PRIOR_SCALE);
    ``fixed`` parameters keep the value of ``base``; ``x0`` is the start point
    (warm start), default the previous best guess.
    """
    from scipy.optimize import least_squares

    fixed = set(fixed)
    names = [n for n in FIT_NAMES if n not in fixed]
    start = x0 or base
    x_init = [min(FIT_UB[n] - 1e-6, max(FIT_LB[n] + 1e-6, getattr(start, n))) for n in names]
    def penalty(p: tn.TwoNodeParams, keys, n_res: int) -> List[float]:
        # weighted by the size of the data set the parameters are fitted on
        if prior is None or prior_weight <= 0:
            return []
        w = prior_weight * np.sqrt(max(1, n_res))
        return [w * (getattr(p, k) - getattr(prior, k)) / PRIOR_SCALE[k] for k in keys]

    def res(theta):
        p = replace(base, **dict(zip(names, theta)), gfp=0.0)
        return np.concatenate([(train.obs - predict(p, train)).ravel(), penalty(p, names, train.obs.size)])

    sol = least_squares(res, x_init, bounds=([FIT_LB[n] for n in names], [FIT_UB[n] for n in names]),
                        diff_step=1e-3, max_nfev=300)
    p = replace(base, **dict(zip(names, map(float, sol.x))), gfp=0.0)
    if fire is not None and len(fire) and "gfp" not in fixed:
        g0 = min(FIT_UB["gfp"] - 1e-6, max(1e-6, getattr(start, "gfp")))

        def res_f(th):
            q = replace(p, gfp=float(th[0]))
            return np.concatenate([(fire.obs - predict(q, fire)).ravel(), penalty(q, ["gfp"], fire.obs.size)])

        sol_f = least_squares(res_f, [g0], bounds=([0.0], [FIT_UB["gfp"]]))
        p = replace(p, gfp=float(sol_f.x[0]))
    elif "gfp" in fixed:
        p = replace(p, gfp=base.gfp)
    return p


def at_bounds(p: tn.TwoNodeParams, names: Iterable[str]) -> List[str]:
    hits = []
    for n in names:
        v, lo, hi = getattr(p, n), FIT_LB[n], FIT_UB[n]
        tol = 1e-3 * max(1.0, abs(hi - lo))
        if v <= lo + tol or v >= hi - tol:
            hits.append(n)
    return hits


def eigen_time_constants(p: tn.TwoNodeParams) -> List[float]:
    a = np.array([[-(1 / p.r + p.u) / p.cr, 1 / (p.r * p.cr)],
                  [1 / (p.r * p.cs), -(1 / p.r + p.kw) / p.cs]])
    return sorted(float(t) for t in -1 / np.linalg.eigvals(a).real)


def heating_curve(p: tn.TwoNodeParams, target: float = 22.3, temps=(-10, 0, 10)) -> Dict[int, float]:
    return {ta: float(tn.steady_state(p, target, ta, p.q0)["outlet"]) for ta in temps}


def report(p: tn.TwoNodeParams, sets: Dict[str, Windows]) -> str:
    lines = ["Two-node model (P3b) identification", "=" * 40, "Parameters:"]
    for k, v in p.as_dict().items():
        lines.append(f"  {k:9s} {v:10.4f}")
    lines.append("Eigen time constants [h]: " + ", ".join(f"{t:.1f}" for t in eigen_time_constants(p)))
    d = tn.step_response(p, 2.0, hours=24)
    t02 = (np.argmax(d >= 0.2) + 1) * tn.STEP_H if np.any(d >= 0.2) else float("nan")
    lines.append(f"Step +2 K supply: +{d[23]:.2f} K after 4 h, +0.2 K after {t02:.1f} h")
    lines.append("Heating curve for 22.3 °C: " + ", ".join(
        f"{ta:+d} °C -> {tn.steady_state(p, 22.3, ta, p.q0)['outlet']:.1f} °C" for ta in (-10, -5, 0, 5, 10)))
    lines.append("")
    lines.append("Prediction error (MAE / bias, K), observed - predicted:")
    for name, w in sets.items():
        if not len(w):
            continue
        m = metrics(predict(p, w), w.obs)
        persist = metrics(np.repeat(w.rt0[:, None], len(LEADS), axis=1), w.obs)
        lines.append(f"  {name} ({len(w)} windows)")
        lines.append("    P3b        " + "  ".join(f"{k} {v[0]:.3f}({v[1]:+.2f})" for k, v in m.items()))
        lines.append("    no change  " + "  ".join(f"{k} {v[0]:.3f}({v[1]:+.2f})" for k, v in persist.items()))
    return "\n".join(lines)


def options_json(p: tn.TwoNodeParams) -> Dict[str, float]:
    return {f"two_node_{k}": round(getattr(p, k), 4) for k in PARAM_KEYS}
