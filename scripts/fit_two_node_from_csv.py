#!/usr/bin/env python3
"""Fit the two-node room + screed model (P3b) from CSV exports.

Input files (format of the exports used for the identification):

* sensors CSV  (``time`` + columns AT, VLT, RLT, Pth, Pth_H, Pth_WW, BT53,
  Sonnenschutz_aktiv, Helligkeit, ...), ~2 min resolution
* rooms CSV    (``time`` + RT_AZ, RT_Flur_EG, RT_Flur_OG, RT_K1..K3, RT_WZ ...),
  ~1 min resolution
* PV CSV       (``entity_id,state,last_changed``; Home Assistant history export:
  hourly statistics rows stamped at the full hour, later state changes)

Data rules:

* everything in UTC; duplicate time stamps (DST, re-imports) are dropped
* 10-minute grid, value = mean over (t - 10 min, t]
* room temperature = (2 * Flur_OG + K1 + K2 + K3 + AZ + WZ + Flur_EG) / 8
  (Home Assistant uses two Flur OG sensors; the export holds one)
* PV hourly statistics (stamp hh:00:00.000) = mean of the *preceding* hour;
  state changes are held until the next change; ``unavailable`` is dropped;
  hours without a row count as 0 W when it is dark
* heating  = Pth_H > 0, DHW = Pth_WW > 0 (no heat into the screed),
  defrost = Pth < 0 (negative heat), fireplace = BT53 > fireplace threshold
* windows with data gaps are not used

Usage::

    python scripts/fit_two_node_from_csv.py --sensors sensordaten.csv \\
        --rooms RT.csv --pv history_pv.csv --start 2026-10-01 --split 2026-11-10

Writes ``two_node_params.json`` (add-on option names) and ``two_node_report.txt``.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from typing import Dict, Tuple

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))

from src import two_node_model as tn  # noqa: E402

GRID = "10min"
LEADS = np.array([6, 12, 18, 24, 36, 48])  # steps (1, 2, 3, 4, 6, 8 h)
HORIZON = 48
WARMUP = 72  # 12 h screed observer before each window
FIT_NAMES = ["cr", "cs", "r", "u", "gpv", "bl", "q0", "s0", "eta"]
FIT_X0 = [20.0, 5.0, 1.0, 0.14, 0.8, 0.4, 0.3, 0.0, 0.8]
FIT_LB = [0.5, 0.5, 0.05, 0.02, 0.0, 0.0, -2.0, -4.0, 0.05]
FIT_UB = [80.0, 80.0, 10.0, 0.6, 5.0, 1.0, 2.0, 4.0, 1.0]
ROOM_WEIGHTS = {"RT_Flur_OG": 2, "RT_K1": 1, "RT_K2": 1, "RT_K3": 1,
                "RT_AZ": 1, "RT_WZ": 1, "RT_Flur_EG": 1}


# ---------------------------------------------------------------------------
# Loading / grid
# ---------------------------------------------------------------------------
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


def build_grid(
    sensors_csv: str, rooms_csv: str, pv_csv: str, start: str,
    fireplace_threshold: float = 30.0,
) -> pd.DataFrame:
    t0 = _utc(start)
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
    g["heating"] = (((g.VLT - g.RLT) >= 1.0) & (g.dhw < 0.5)).astype(float)
    g["sun"] = g["sun"].fillna(0.0)
    g["fireplace"] = g["fireplace"].fillna(0.0)
    return g


# ---------------------------------------------------------------------------
# Windows / simulation
# ---------------------------------------------------------------------------
def _utc(t) -> pd.Timestamp:
    t = pd.Timestamp(t)
    return t.tz_localize("UTC") if t.tzinfo is None else t.tz_convert("UTC")


def window_starts(g: pd.DataFrame, t_from, t_to, with_fireplace=False, every=3) -> np.ndarray:
    """Start indices with complete data; fireplace windows only if requested.

    ``with_fireplace=False`` excludes windows touching a fireplace period
    (3 h before start to end of horizon), ``True`` returns only those.
    """
    need = ["RT", "AT", "P", "VLT", "RLT", "PV"]
    bad = g[need].isna().any(axis=1).to_numpy() | (g.RT_n.to_numpy() < 5) | (g.sens_n.to_numpy() < 3)
    fire = g.fireplace.to_numpy() > 0
    times = g.index
    i0 = max(int(np.searchsorted(times, _utc(t_from))), WARMUP + 18)
    i1 = min(int(np.searchsorted(times, _utc(t_to))), len(g) - HORIZON - 1)
    out = []
    for i in range(i0, i1, every):
        if bad[i - WARMUP:i + HORIZON + 1].any():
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
        self.rt0 = g.RT.to_numpy(float)[starts]
        self.obs = take("RT", 1, HORIZON)[:, LEADS - 1]
        self.ta = take("AT", 1, HORIZON)
        self.pv = take("PV", 1, HORIZON) / 1000.0
        self.sun = take("sun", 1, HORIZON)
        self.fire = take("fireplace", 1, HORIZON)
        self.outlet = take("VLT", 1, HORIZON)
        self.heating = take("heating", 1, HORIZON)
        # warm-up (screed observer from measured power and room temperature)
        self.w_p = take("P", -WARMUP + 1, WARMUP)
        self.w_rt = take("RT", -WARMUP + 1, WARMUP)
        self.w_rlt0 = g.RLT.to_numpy(float)[starts - WARMUP]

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
    return {f"{l / 6:g}h": (float(np.abs(err[:, k]).mean()), float(err[:, k].mean()))
            for k, l in enumerate(LEADS)}


# ---------------------------------------------------------------------------
# Fit
# ---------------------------------------------------------------------------
def fit(train: Windows, base: tn.TwoNodeParams, fire: Windows | None = None) -> tn.TwoNodeParams:
    from dataclasses import replace
    from scipy.optimize import least_squares

    def res(theta):
        p = replace(base, **dict(zip(FIT_NAMES, theta)), gfp=0.0)
        return (train.obs - predict(p, train)).ravel()

    sol = least_squares(res, FIT_X0, bounds=(FIT_LB, FIT_UB), diff_step=1e-3, max_nfev=300)
    p = replace(base, **dict(zip(FIT_NAMES, map(float, sol.x))), gfp=0.0)
    if fire is not None and len(fire):
        sol_f = least_squares(
            lambda th: (fire.obs - predict(replace(p, gfp=float(th[0])), fire)).ravel(),
            [1.0], bounds=([0.0], [15.0]),
        )
        p = replace(p, gfp=float(sol_f.x[0]))
    return p


def report(p: tn.TwoNodeParams, sets: Dict[str, Windows]) -> str:
    lines = ["Two-node model (P3b) identification", "=" * 40, "Parameters:"]
    for k, v in p.as_dict().items():
        lines.append(f"  {k:9s} {v:10.4f}")
    a = np.array([[-(1 / p.r + p.u) / p.cr, 1 / (p.r * p.cr)],
                  [1 / (p.r * p.cs), -(1 / p.r + p.kw) / p.cs]])
    lines.append("Eigen time constants [h]: " + ", ".join(
        f"{t:.1f}" for t in sorted(-1 / np.linalg.eigvals(a).real)))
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
    keys = ["cr", "cs", "r", "u", "gpv", "bl", "gfp", "q0", "s0", "eta"]
    return {f"two_node_{k}": round(getattr(p, k), 4) for k in keys}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--sensors", required=True)
    ap.add_argument("--rooms", required=True)
    ap.add_argument("--pv", required=True)
    ap.add_argument("--start", default="2026-10-01", help="first day used (UTC)")
    ap.add_argument("--split", default=None, help="validation starts here (default: last 30 %%)")
    ap.add_argument("--flow-lpm", type=float, default=13.2, help="heating circuit flow")
    ap.add_argument("--fireplace-threshold", type=float, default=30.0, help="BT53 [°C]")
    ap.add_argument("--out-dir", default=".")
    args = ap.parse_args(argv)

    g = build_grid(args.sensors, args.rooms, args.pv, args.start, args.fireplace_threshold)
    t_start, t_end = _utc(args.start), g.index.max()
    split = _utc(args.split) if args.split else t_start + 0.7 * (t_end - t_start)
    train = Windows(g, window_starts(g, t_start, split))
    val = Windows(g, window_starts(g, split, t_end))
    fire = Windows(g, window_starts(g, t_start, t_end, with_fireplace=True))
    print(f"grid {g.index.min()} .. {t_end}: train {len(train)}, validation {len(val)}, fireplace {len(fire)} windows")
    if len(train) < 50:
        print("not enough clean training windows", file=sys.stderr)
        return 1
    p = fit(train, tn.TwoNodeParams(flow_lpm=args.flow_lpm), fire)
    text = report(p, {"train": train, "validation": val, "fireplace": fire})
    print(text)
    os.makedirs(args.out_dir, exist_ok=True)
    with open(os.path.join(args.out_dir, "two_node_params.json"), "w", encoding="utf-8") as fh:
        json.dump(options_json(p), fh, indent=2)
    with open(os.path.join(args.out_dir, "two_node_report.txt"), "w", encoding="utf-8") as fh:
        fh.write(text + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
