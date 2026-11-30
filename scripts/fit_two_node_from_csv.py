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
  (default 55 °C = switching point of binary_sensor.kamin_an)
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
from src.two_node_data import (  # noqa: E402,F401  (re-exported for tests / callers)
    GRID, HORIZON, LEADS, WARMUP, FIT_NAMES, ROOM_WEIGHTS, Windows, fit, metrics,
    options_json, predict, pv_to_grid, report, screed_at_start, utc as _utc,
    window_starts,
)
from src.two_node_data import grid_from_csv as build_grid  # noqa: E402


def export_grid(g, path: str) -> None:
    """Write the grid in the add-on store format (seed for the nightly fit)."""
    from src.two_node_data import GRID_COLUMNS

    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    out = g[GRID_COLUMNS].copy()
    out.index.name = "ts"
    out.to_csv(path, compression="gzip" if path.endswith(".gz") else None)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--sensors", required=True)
    ap.add_argument("--rooms", required=True)
    ap.add_argument("--pv", required=True)
    ap.add_argument("--start", default="2026-10-01", help="first day used (UTC)")
    ap.add_argument("--split", default=None, help="validation starts here (default: last 30 %%)")
    ap.add_argument("--flow-lpm", type=float, default=13.2, help="heating circuit flow")
    ap.add_argument("--fireplace-threshold", type=float, default=55.0,
                    help="BT53 [°C]; same switching point as fireplace_status_entity")
    ap.add_argument("--out-dir", default=".")
    ap.add_argument("--export-grid", default=None, metavar="FILE",
                    help="also write the 10-min grid (e.g. two_node_seed.csv.gz); copy it to "
                         "<state dir>/two_node_data/seed/ to seed the nightly fit")
    args = ap.parse_args(argv)

    g = build_grid(args.sensors, args.rooms, args.pv, args.start, args.fireplace_threshold)
    if args.export_grid:
        export_grid(g, args.export_grid)
        print(f"grid written to {args.export_grid}")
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
