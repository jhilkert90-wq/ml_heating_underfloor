#!/usr/bin/env python3
"""Evaluate trajectory_bias_log.jsonl over several days.

Usage:
    python scripts/analyze_trajectory_bias.py [LOG.jsonl] [--since YYYY-MM-DD]

Default log: trajectory_bias_log.jsonl next to UNIFIED_STATE_FILE (also reads a
rotated ``.1`` file when present).  Output sections:

1. Skill per lead time: MAE / bias of the raw model vs. the bias-corrected one
   (only eligible, i.e. HP running / no fireplace / stable setpoint, samples).
2. Offset (delta_eq_k) per day, how often it sat on the cap, how many windows
   were excluded and why.
3. What-if outlets per day: what the search would have asked with / without the
   learned bias (mean difference, upper-bound saturation share).
4. Parameter replay: re-runs the estimator on the logged 1 h residuals for a
   grid of ALPHA / CAP values and reports the causal 1 h MAE - this answers
   "do the parameters fit?" without changing the live system.
"""
import argparse
import json
import os
import sys
from collections import Counter, defaultdict
from statistics import mean


def load(path, since):
    rows = []
    for candidate in (path + ".1", path):
        if os.path.exists(candidate):
            with open(candidate, encoding="utf-8") as handle:
                for line in handle:
                    line = line.strip()
                    if not line:
                        continue
                    try:
                        rows.append(json.loads(line))
                    except ValueError:
                        continue
    if since:
        rows = [r for r in rows if r.get("ts", "") >= since]
    rows.sort(key=lambda r: r.get("ts", ""))
    return rows


def default_path():
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    from src import config

    return config.TRAJECTORY_BIAS_LOG_FILE or os.path.join(
        os.path.dirname(config.UNIFIED_STATE_FILE), "trajectory_bias_log.jsonl"
    )


def fmt(value, digits=3):
    return "n/a" if value is None else f"{value:.{digits}f}"


def skill(resolved):
    print("\n== 1. Prognosegüte pro Vorlaufzeit (nur eligible) ==")
    print("lead_h     n   MAE_raw  MAE_corr   bias_raw  bias_corr")
    for lead in sorted({r["lead_h"] for r in resolved}):
        rr = [r for r in resolved if r["lead_h"] == lead and r["eligible"]
              and r.get("e_raw") is not None and r.get("e_corr") is not None]
        if not rr:
            continue
        print(
            f"{lead:6g} {len(rr):5d}  {mean(abs(r['e_raw']) for r in rr):8.3f}"
            f"  {mean(abs(r['e_corr']) for r in rr):8.3f}"
            f"  {mean(r['e_raw'] for r in rr):+9.3f}  {mean(r['e_corr'] for r in rr):+9.3f}"
        )
    reasons = Counter(r["skip_reason"] or "eligible" for r in resolved)
    print("Fenster:", dict(reasons))


def per_day(cycles, cap):
    print("\n== 2./3. Offset und What-if-Outlet pro Tag ==")
    print("Tag         cycles  delta_used(mean/min/max)   Outlet: publ  ohne  mit  (mit-ohne)  Sättigung")
    days = defaultdict(list)
    for c in cycles:
        days[c["ts"][:10]].append(c)
    cap_hit = 0
    for day, rows in sorted(days.items()):
        du = [r["delta_used"] for r in rows if r.get("delta_used") is not None]
        what = [r for r in rows if r.get("outlet_no_bias") is not None]
        sat = sum(1 for r in what if (r.get("search_status") or {}).get("with_bias") != "ok")
        diff = [r["outlet_with_bias"] - r["outlet_no_bias"] for r in what]
        pub = [r["outlet_published"] for r in rows if r.get("outlet_published") is not None]
        print(
            f"{day} {len(rows):6d}   {fmt(mean(du) if du else None):>6}/"
            f"{fmt(min(du) if du else None):>6}/{fmt(max(du) if du else None):>6}"
            f"   {fmt(mean(pub) if pub else None, 1):>6} "
            f"{fmt(mean(r['outlet_no_bias'] for r in what) if what else None, 1):>5} "
            f"{fmt(mean(r['outlet_with_bias'] for r in what) if what else None, 1):>5} "
            f"{fmt(mean(diff) if diff else None, 2):>7}   {sat}/{len(what)}"
        )
        cap_hit += sum(1 for v in du if abs(v) >= cap - 1e-3)
    print(f"Zyklen mit Offset an der Kappung (±{cap} K): {cap_hit}")


def replay(resolved):
    print("\n== 4. Parameter-Replay auf den geloggten 1h-Residuen (kausal) ==")
    fit_rows = sorted(
        (r for r in resolved if r["lead_h"] == 1.0 and r["eligible"]
         and r.get("e_raw") is not None and r.get("sens")),
        key=lambda r: r["ts"],
    )
    if len(fit_rows) < 8:
        print(f"zu wenig eligible 1h-Samples ({len(fit_rows)}), später erneut ausführen")
        return
    print(f"{len(fit_rows)} Samples   Raw-MAE = {mean(abs(r['e_raw']) for r in fit_rows):.3f}")
    print("ALPHA  CAP    MIN_N   MAE_corr   mean_corr_err")
    best = None
    for alpha in (0.1, 0.2, 0.3, 0.5):
        for cap in (0.75, 1.0, 1.5, 2.0):
            for min_n in (1, 3, 6):
                delta, n, errs = 0.0, 0, []
                for r in fit_rows:
                    used = delta if n >= min_n else 0.0
                    errs.append(r["e_raw"] - r["sens"] * used)  # error BEFORE learning from it
                    meas = max(-2 * cap, min(2 * cap, r["e_raw"] / r["sens"]))
                    n += 1
                    delta = max(-cap, min(cap, delta + max(alpha, 1.0 / n) * (meas - delta)))
                mae = mean(abs(e) for e in errs)
                if best is None or mae < best[0]:
                    best = (mae, alpha, cap, min_n)
                if min_n == 3:
                    print(f"{alpha:5.2f} {cap:5.2f} {min_n:6d}   {mae:8.3f}   {mean(errs):+9.3f}")
    print(f"Beste Kombination im Replay: ALPHA={best[1]} CAP={best[2]} MIN_N={best[3]} (MAE {best[0]:.3f})")
    print("Hinweis: erst nach mehreren Tagen mit unterschiedlicher PV/Außentemperatur belastbar.")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("log", nargs="?")
    parser.add_argument("--since")
    parser.add_argument("--cap", type=float, default=1.5, help="TRAJECTORY_BIAS_CAP_K used live")
    args = parser.parse_args()
    path = args.log or default_path()
    rows = load(path, args.since)
    if not rows:
        print(f"keine Daten in {path}")
        return 1
    cycles = [r for r in rows if r.get("type") == "cycle"]
    resolved = [r for r in rows if r.get("type") == "resolved"]
    print(f"{path}: {len(cycles)} Zyklen, {len(resolved)} aufgelöste Prognosen, "
          f"{rows[0]['ts']} .. {rows[-1]['ts']}")
    skill(resolved)
    per_day(cycles, args.cap)
    replay(resolved)
    return 0


if __name__ == "__main__":
    sys.exit(main())
