#!/usr/bin/env python3
"""Summarise two_node_log.jsonl (written next to unified_thermal_state.json).

Prints the prediction accuracy of the two-node model (P3b) and of the legacy
trajectory for the published outlet, per lead time and day / night, and how
far the controller variants B (long horizon) and C (screed cascade) differ
from the published outlet.

Usage::

    python scripts/analyze_two_node_shadow.py /config/ml_heating/two_node_log.jsonl [--since 2026-12-01]
"""

from __future__ import annotations

import argparse
import json
import sys

import pandas as pd


def load(path: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    rows = []
    with open(path, encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line:
                try:
                    rows.append(json.loads(line))
                except json.JSONDecodeError:
                    continue
    res = pd.DataFrame([r for r in rows if r.get("type") == "resolved"])
    cyc = [r for r in rows if r.get("type") == "cycle"]
    cyc_df = pd.DataFrame([{
        "ts": r["ts"], "room": (r.get("meas") or {}).get("room"), "target": r.get("target"),
        "published": (r.get("A") or {}).get("outlet"), "B": (r.get("B") or {}).get("outlet"),
        "C": (r.get("C") or {}).get("outlet"), "screed": (r.get("state") or {}).get("screed"),
        "dist_kw": (r.get("state") or {}).get("dist_kw"),
    } for r in cyc])
    for df in (res, cyc_df):
        if len(df):
            df["ts"] = pd.to_datetime(df["ts"], utc=True)
    return res, cyc_df


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("log")
    ap.add_argument("--since", default=None, help="UTC date, e.g. 2026-12-01")
    args = ap.parse_args(argv)
    res, cyc = load(args.log)
    if args.since:
        since = pd.Timestamp(args.since, tz="UTC")
        res = res[res.ts >= since] if len(res) else res
        cyc = cyc[cyc.ts >= since] if len(cyc) else cyc
    if not len(res) and not len(cyc):
        print("no data")
        return 1
    if len(res):
        res = res.dropna(subset=["actual"])
        local_hour = res.ts.dt.tz_convert("Europe/Berlin").dt.hour
        res["part"] = ["night" if (h >= 22 or h < 6) else "day" for h in local_hour]
        print("Prediction error for the published outlet (MAE / bias = actual - predicted, K)")
        for (lead, part), grp in res.groupby(["lead_h", "part"]):
            out = [f"  {lead:>4g} h {part:5s} n={len(grp):4d}"]
            for key in ("p3b", "p3b_nodist", "p3b_constdist", "legacy"):
                if f"e_{key}" not in grp:
                    continue
                e = pd.to_numeric(grp[f"e_{key}"], errors="coerce").dropna()
                out.append(f"{key} {e.abs().mean():.3f}({e.mean():+.3f})" if len(e) else f"{key}   -  ")
            print("  ".join(out))
    if len(cyc):
        print("\nController variants vs. published outlet (K)")
        for key in ("B", "C"):
            d = (pd.to_numeric(cyc[key]) - pd.to_numeric(cyc["published"])).dropna()
            print(f"  {key}: mean {d.mean():+.2f}  |mean| {d.abs().mean():.2f}  p10 {d.quantile(.1):+.2f}  p90 {d.quantile(.9):+.2f}")
        room = pd.to_numeric(cyc.room) - pd.to_numeric(cyc.target)
        print(f"\nRoom - target while logging: mean {room.mean():+.2f} K, below -0.2 K: {(room < -0.2).mean() * 100:.0f} % of cycles")
        print(f"Disturbance estimate: mean {pd.to_numeric(cyc.dist_kw).mean():+.2f} kW")
    return 0


if __name__ == "__main__":
    sys.exit(main())
