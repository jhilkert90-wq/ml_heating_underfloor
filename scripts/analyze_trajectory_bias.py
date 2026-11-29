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

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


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


def _bucket(value, edges, labels):
    if value is None:
        return "unbekannt"
    for edge, label in zip(edges, labels):
        if value < edge:
            return label
    return labels[-1]


def regimes(resolved, lead=1.0):
    """Fehler (actual-raw) nach Regime: Steigung, Sollwertverschiebung, PV.

    Zeigt, ob die Trajektorie dynamische Situationen systematisch falsch
    bewertet. Alle Fenster mit Messwert zaehlen (auch setpoint_changed),
    nur Kamin/WP-aus/ungueltig bleiben draussen.
    """
    rows = [
        r for r in resolved
        if r["lead_h"] == lead and r.get("e_raw") is not None and r.get("regime")
        and r.get("skip_reason") in (None, "setpoint_changed", "obs_gap")
    ]
    print(f"\n== 5. Fehler (actual-raw) nach Regime, Vorlauf {lead:g} h, n={len(rows)} ==")
    if not rows:
        print("noch keine Daten mit Regime-Merkmalen")
        return
    groups = [
        ("trend60 [K/h]", "trend60", (-0.05, 0.05), ("fallend <-0.05", "flach", "steigend >0.05")),
        ("dOutlet 60min [K]", "d_outlet_60", (-0.5, 0.5), ("gesenkt", "stabil", "erhoeht")),
        ("PV [W]", "pv_now", (100, 1000), ("~0", "mittel", "hoch")),
        ("Alter Sollwertstufe [min]", "sp_age_min", (60, 180), ("<60", "60-180", ">180/keine")),
    ]
    for title, key, edges, labels in groups:
        print(f"\n{title}")
        print("  Klasse              n   bias(e)   MAE")
        buckets = defaultdict(list)
        for r in rows:
            buckets[_bucket(r["regime"].get(key), edges, labels)].append(r["e_raw"])
        for name in list(labels) + ["unbekannt"]:
            es = buckets.get(name)
            if es:
                print(f"  {name:<18} {len(es):4d}  {mean(es):+8.3f}  {mean(abs(e) for e in es):6.3f}")
    xs = [(r["regime"]["trend60"], r["e_raw"]) for r in rows if r["regime"].get("trend60") is not None]
    if len(xs) >= 10:
        mx = mean(x for x, _ in xs)
        my = mean(y for _, y in xs)
        sxx = sum((x - mx) ** 2 for x, _ in xs)
        if sxx > 1e-9:
            k = sum((x - mx) * (y - my) for x, y in xs) / sxx
            print(f"\nLineare Naeherung e ~ {my - k*mx:+.3f} + {k:+.3f} * trend60  (k<0: Prognose ueberschwingt bei steigender Temperatur)")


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


def replay_errors(fit_rows, alpha, cap, min_n):
    """Causal errors: a prediction only sees windows resolved before it."""
    from src.trajectory_bias import update_offset

    by_resolution = sorted(fit_rows, key=lambda r: r["ts"])
    delta, n, last_end, learned = 0.0, 0, "", 0
    errs = []
    for row in sorted(fit_rows, key=lambda r: r["made_ts"]):
        while (learned < len(by_resolution)
               and by_resolution[learned]["ts"] <= row["made_ts"]):
            past = by_resolution[learned]
            learned += 1
            cooling = bool(past.get("hp_off_cooling"))
            if not cooling and past["made_ts"] < last_end:
                continue  # overlaps the last fitted window
            delta, _ = update_offset(
                delta, n, past["e_raw"], past["sens"], alpha, cap,
                weighted=not cooling,
            )
            n += 1
            if not cooling:
                last_end = past["ts"]
        used = delta if n >= min_n else 0.0
        errs.append(row["e_raw"] - row["sens"] * used)
    return errs


def replay(resolved):
    print("\n== 4. Parameter-Replay auf den geloggten 1h-Residuen (kausal) ==")
    fit_rows = sorted(
        (r for r in resolved if r["lead_h"] == 1.0 and r["eligible"]
         and r.get("e_raw") is not None and r.get("sens") and r.get("made_ts")),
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
                errs = replay_errors(fit_rows, alpha, cap, min_n)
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
    regimes(resolved)
    return 0


if __name__ == "__main__":
    sys.exit(main())
