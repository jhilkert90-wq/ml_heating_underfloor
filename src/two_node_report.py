"""Readable evaluation of the two-node shadow logs and the nightly fit.

Pure functions (no Streamlit) used by the dashboard tab "Zwei-Knoten-Modell"
and by ``scripts/analyze_two_node_shadow.py``.  Texts are German on purpose:
they are shown to the user in the add-on dashboard.
"""

from __future__ import annotations

import json
import math
import os
from datetime import datetime, timedelta, timezone
from typing import Any, Dict, Iterable, List, Optional, Tuple

import numpy as np
import pandas as pd

from . import two_node_model as tn

LEADS = (1.0, 2.0, 4.0, 8.0)
PRED_KEYS = ("p3b", "p3b_nodist", "p3b_constdist", "legacy")
PRED_LABELS = {
    "p3b": "Zwei-Knoten (Zusatzwärme klingt ab)",
    "p3b_nodist": "Zwei-Knoten (ohne Zusatzwärme)",
    "p3b_constdist": "Zwei-Knoten (Zusatzwärme konstant)",
    "legacy": "aktuelles Regelmodell",
}
VARIANT_LABELS = {"config": "fester Satz (Add-on-Optionen)", "auto": "nächtlich gefitteter Satz"}
# Readiness criteria from plans/p3b_two_node_model.md
READY_MAE_4H = 0.15
READY_RATIO = 0.5
MIN_SAMPLES = 20

PARAM_INFO: Dict[str, Tuple[str, str, str]] = {
    "cr": ("Wärmespeicher Raum/Gebäude", "kWh/K",
           "Wärme, die Luft, Wände und Möbel je Grad speichern. Je größer, desto träger reagiert der Raum."),
    "cs": ("Wärmespeicher Estrich", "kWh/K",
           "Wärme, die der Estrich je Grad aufnimmt. Bestimmt, wie lange die Fußbodenheizung vorlädt."),
    "r": ("Widerstand Estrich → Raum", "K/kW",
          "Wie schwer der Estrich seine Wärme an den Raum abgibt. Kleiner = der Boden gibt schneller ab."),
    "u": ("Wärmeverlust nach außen", "kW/K",
          "Heizleistung, die je Grad Unterschied zwischen innen und außen verloren geht."),
    "gpv": ("Sonnenwärme je kW PV", "kW/kW",
            "Raumwärme durch die Sonne, gemessen an der PV-Leistung."),
    "bl": ("Wirkung Sonnenschutz", "Anteil",
           "Anteil der Sonnenwärme, den der Sonnenschutz abhält."),
    "gfp": ("Kaminwärme", "kW", "Wärme des Kamins in den Raum, solange er an ist."),
    "q0": ("Interne Gewinne", "kW",
           "Grundwärme von Geräten und Personen. Kann leicht negativ werden, wenn sie andere Effekte ausgleicht."),
    "s0": ("Estrich minus Rücklauf", "K",
           "Wie viel wärmer der Estrich im Mittel ist als das Rücklaufwasser."),
    "eta": ("Wärmeübergang Wasser → Estrich", "Anteil",
            "1 = das Heizwasser gibt seine Wärme vollständig an den Estrich ab."),
}


def _f(v: Any, digits: int = 2) -> str:
    """German number format."""
    try:
        x = float(v)
    except (TypeError, ValueError):
        return "–"
    if not math.isfinite(x):
        return "–"
    return f"{x:.{digits}f}".replace(".", ",")


def _diff_words(delta: float) -> str:
    """'0,6 K höheren' style wording; values within 0,05 K count as equal."""
    if abs(delta) < 0.05:
        return "etwa gleich viel"
    return f"{_f(abs(delta), 1)} K {'mehr' if delta > 0 else 'weniger'}"


def _local(ts: Any) -> str:
    try:
        t = pd.Timestamp(ts)
        if t.tzinfo is None:
            t = t.tz_localize("UTC")
        return t.tz_convert("Europe/Berlin").strftime("%d.%m.%Y %H:%M")
    except Exception:
        return str(ts or "–")


# ---------------------------------------------------------------------------
# Shadow log
# ---------------------------------------------------------------------------
def load_log(path: str, since: Optional[pd.Timestamp] = None) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Read a two-node JSONL log (and its rotated ``.1`` part)."""
    rows: List[Dict[str, Any]] = []
    for p in (path + ".1", path):
        if not os.path.exists(p):
            continue
        with open(p, encoding="utf-8") as fh:
            for line in fh:
                line = line.strip()
                if not line:
                    continue
                try:
                    rows.append(json.loads(line))
                except ValueError:
                    continue
    res = pd.DataFrame([r for r in rows if r.get("type") == "resolved"])
    cyc = pd.DataFrame([{
        "ts": r.get("ts"),
        "room": (r.get("meas") or {}).get("room"),
        "target": r.get("target"),
        "published": (r.get("A") or {}).get("outlet"),
        "B": (r.get("B") or {}).get("outlet"),
        "C": (r.get("C") or {}).get("outlet"),
        "C_hp_off": (r.get("C") or {}).get("hp_off"),
        "screed": (r.get("state") or {}).get("screed"),
        "dist_kw": (r.get("state") or {}).get("dist_kw"),
        "fireplace": (r.get("meas") or {}).get("fireplace"),
    } for r in rows if r.get("type") == "cycle"])
    for df in (res, cyc):
        if len(df):
            df["ts"] = pd.to_datetime(df["ts"], utc=True, format="ISO8601", errors="coerce")
    if since is not None:
        res = res[res.ts >= since] if len(res) else res
        cyc = cyc[cyc.ts >= since] if len(cyc) else cyc
    return res, cyc


def _night(ts: pd.Series) -> pd.Series:
    h = ts.dt.tz_convert("Europe/Berlin").dt.hour
    return (h >= 22) | (h < 6)


def summarize(res: pd.DataFrame, cyc: pd.DataFrame) -> Dict[str, Any]:
    out: Dict[str, Any] = {"n_cycles": int(len(cyc)), "n_resolved": 0, "leads": {}}
    times = pd.concat([d.ts for d in (res, cyc) if len(d)]) if (len(res) or len(cyc)) else pd.Series(dtype="datetime64[ns, UTC]")
    if len(times):
        out["from"], out["to"] = times.min(), times.max()
    if len(res):
        res = res.dropna(subset=["actual"])
        out["n_resolved"] = int(len(res))
        night = _night(res.ts)
        for lead in LEADS:
            grp = res[res.lead_h == lead]
            lo: Dict[str, Any] = {"n": int(len(grp))}
            for key in PRED_KEYS:
                col = f"e_{key}"
                if col not in grp:
                    continue
                e = pd.to_numeric(grp[col], errors="coerce").dropna()
                if not len(e):
                    continue
                en = pd.to_numeric(grp.loc[night[grp.index], col], errors="coerce").dropna()
                ed = pd.to_numeric(grp.loc[~night[grp.index], col], errors="coerce").dropna()
                lo[key] = {"mae": float(e.abs().mean()), "bias": float(e.mean()), "n": int(len(e)),
                           "mae_night": float(en.abs().mean()) if len(en) else None,
                           "mae_day": float(ed.abs().mean()) if len(ed) else None}
            out["leads"][lead] = lo
    if len(cyc):
        pub = pd.to_numeric(cyc.published, errors="coerce")
        night = _night(cyc.ts)
        for key in ("B", "C"):
            d = (pd.to_numeric(cyc[key], errors="coerce") - pub).dropna()
            if len(d):
                dn = d[night[d.index]]
                out[key] = {"mean": float(d.mean()), "abs": float(d.abs().mean()),
                            "higher": float((d > 0.2).mean()), "lower": float((d < -0.2).mean()),
                            "night_mean": float(dn.mean()) if len(dn) else None}
        if "C_hp_off" in cyc:
            out["C_hp_off_share"] = float(pd.Series(cyc.C_hp_off).fillna(False).astype(bool).mean())
        dev = (pd.to_numeric(cyc.room, errors="coerce") - pd.to_numeric(cyc.target, errors="coerce")).dropna()
        if len(dev):
            out["room"] = {"mean": float(dev.mean()), "below_02": float((dev < -0.2).mean()),
                           "above_03": float((dev > 0.3).mean())}
        dist = pd.to_numeric(cyc.dist_kw, errors="coerce").dropna()
        if len(dist):
            out["dist"] = {"mean": float(dist.mean()), "min": float(dist.min()), "max": float(dist.max())}
    return out


def explain(summary: Dict[str, Any], variant: str = "config") -> List[str]:
    """German sentences that explain the evaluation."""
    lines: List[str] = []
    label = VARIANT_LABELS.get(variant, variant)
    if not summary.get("n_cycles") and not summary.get("n_resolved"):
        return [f"Für den {label} liegen im gewählten Zeitraum noch keine Daten vor."]
    if "from" in summary:
        lines.append(f"**Zeitraum:** {_local(summary['from'])} bis {_local(summary['to'])} – "
                     f"{summary['n_cycles']} Heizzyklen, {summary['n_resolved']} überprüfte Vorhersagen.")
    leads = summary.get("leads", {})
    l4 = leads.get(4.0, {})
    if l4.get("n", 0) < MIN_SAMPLES:
        lines.append(f"**Genauigkeit:** Noch zu wenige überprüfte 4-Stunden-Vorhersagen ({l4.get('n', 0)}, "
                     f"mindestens {MIN_SAMPLES} nötig). Eine Vorhersage wird erst geprüft, wenn ihre Zeit erreicht ist.")
    else:
        p, lg = l4.get("p3b"), l4.get("legacy")
        if p:
            s = (f"**Genauigkeit nach 4 Stunden:** Das Zwei-Knoten-Modell lag im Mittel {_f(p['mae'])} K "
                 f"neben der gemessenen Raumtemperatur")
            if lg:
                ratio = lg["mae"] / p["mae"] if p["mae"] > 0 else float("nan")
                s += (f", das aktuelle Regelmodell {_f(lg['mae'])} K. Das Zwei-Knoten-Modell trifft damit "
                      f"{_f(ratio, 1)}-mal so genau." if ratio >= 1 else
                      f", das aktuelle Regelmodell {_f(lg['mae'])} K. Hier ist das aktuelle Modell genauer.")
            else:
                s += "."
            lines.append(s)
            if abs(p["bias"]) >= 0.03:
                direction = "zu kalt" if p["bias"] > 0 else "zu warm"
                lines.append(f"**Tendenz:** Das Zwei-Knoten-Modell sagt die Raumtemperatur im Mittel um "
                             f"{_f(abs(p['bias']))} K {direction} voraus.")
            else:
                lines.append("**Tendenz:** Keine nennenswerte systematische Abweichung (unter 0,03 K).")
            if p.get("mae_night") is not None and p.get("mae_day") is not None:
                lines.append(f"**Tag und Nacht:** nachts (22–6 Uhr) {_f(p['mae_night'])} K, tagsüber "
                             f"{_f(p['mae_day'])} K Abweichung nach 4 h.")
        for lead in (1.0, 8.0):
            lo = leads.get(lead, {})
            if lo.get("p3b") and lo.get("n", 0) >= MIN_SAMPLES:
                txt = f"Nach {int(lead)} h: Zwei-Knoten {_f(lo['p3b']['mae'])} K"
                if lo.get("legacy"):
                    txt += f", aktuelles Modell {_f(lo['legacy']['mae'])} K"
                elif lead > 4:
                    txt += " (das aktuelle Modell rechnet nicht so weit voraus)"
                lines.append(txt + ".")
        variants = {k: l4[k]["mae"] for k in ("p3b", "p3b_nodist", "p3b_constdist") if l4.get(k)}
        lo8 = leads.get(8.0, {})
        variants8 = {k: lo8[k]["mae"] for k in ("p3b", "p3b_nodist", "p3b_constdist") if lo8.get(k)}
        if len(variants8) >= 2 and lo8.get("n", 0) >= MIN_SAMPLES:
            best = min(variants8, key=variants8.get)
            lines.append(f"**Zusatzwärme (Personen, Sonne, …):** Über 8 h trifft die Variante "
                         f"„{PRED_LABELS[best]}“ am besten (" + ", ".join(
                             f"{PRED_LABELS[k].split('(')[1].rstrip(')')} {_f(v)} K" for k, v in variants8.items()) + ").")
        elif len(variants) >= 2:
            best = min(variants, key=variants.get)
            lines.append(f"**Zusatzwärme:** Nach 4 h trifft „{PRED_LABELS[best]}“ am besten.")
    for key, name in (("C", "Regler C (Estrich-Kaskade)"), ("B", "Regler B (12-h-Vorausschau)")):
        c = summary.get(key)
        if not c:
            continue
        s = (f"**{name}:** hätte im Mittel {_diff_words(c['mean'])} Vorlauf gefahren als tatsächlich "
             f"gesendet (in {_f(c['higher'] * 100, 0)} % der Zyklen mehr als 0,2 K höher, in "
             f"{_f(c['lower'] * 100, 0)} % mehr als 0,2 K niedriger)")
        if c.get("night_mean") is not None:
            s += f"; nachts (22–6 Uhr) im Mittel {_diff_words(c['night_mean'])}"
        lines.append(s + ".")
    if summary.get("C_hp_off_share") is not None:
        lines.append(f"Regler C hätte die Wärmepumpe in {_f(summary['C_hp_off_share'] * 100, 0)} % der "
                     f"Zyklen pausiert (Raum warm genug, Estrich muss nicht nachgeladen werden).")
    room = summary.get("room")
    if room:
        word = "über" if room["mean"] >= 0 else "unter"
        lines.append(f"**Komfort (mit der aktuellen Regelung):** Die Raumtemperatur lag im Mittel "
                     f"{_f(abs(room['mean']))} K {word} dem Ziel, in {_f(room['below_02'] * 100, 0)} % der Zeit "
                     f"mehr als 0,2 K darunter, in {_f(room['above_03'] * 100, 0)} % mehr als 0,3 K darüber.")
    dist = summary.get("dist")
    if dist:
        sign = "mehr" if dist["mean"] >= 0 else "weniger"
        lines.append(f"**Unerklärte Wärme:** Das Haus bekam im Mittel {_f(abs(dist['mean']))} kW {sign} Wärme, als "
                     f"das Modell aus Wärmepumpe, Sonne, Kamin und Grundwärme erwartet (Spanne "
                     f"{_f(dist['min'])} bis {_f(dist['max'])} kW). Positive Werte entstehen z. B. durch "
                     f"Personen oder Kochen, negative durch Lüften.")
    lines.extend(readiness(summary))
    return lines


def readiness(summary: Dict[str, Any]) -> List[str]:
    l4 = summary.get("leads", {}).get(4.0, {})
    p, lg = l4.get("p3b"), l4.get("legacy")
    if not p or l4.get("n", 0) < 100:
        return ["**Bewertung:** Für eine Empfehlung braucht es mindestens 100 überprüfte 4-h-Vorhersagen "
                "(etwa 2–3 Tage Heizbetrieb)."]
    ok_abs = p["mae"] <= READY_MAE_4H
    ok_rel = lg is not None and p["mae"] <= READY_RATIO * lg["mae"]
    if ok_abs and ok_rel:
        return [f"**Bewertung:** ✅ Die Kriterien für den Umstieg sind erfüllt (Abweichung nach 4 h ≤ "
                f"{_f(READY_MAE_4H)} K und höchstens halb so groß wie beim aktuellen Modell)."]
    missing = []
    if not ok_abs:
        missing.append(f"Abweichung nach 4 h {_f(p['mae'])} K > {_f(READY_MAE_4H)} K")
    if lg is None:
        missing.append("Vergleich mit dem aktuellen Modell nicht möglich (keine Werte des aktuellen Modells im Log)")
    elif not ok_rel:
        missing.append(f"nicht mindestens doppelt so genau wie das aktuelle Modell "
                       f"({_f(p['mae'])} K gegenüber {_f(lg['mae'])} K)")
    return ["**Bewertung:** ⏳ Noch nicht alle Kriterien für den Umstieg erfüllt: " + "; ".join(missing) + "."]


def accuracy_table(summary: Dict[str, Any]) -> pd.DataFrame:
    rows = []
    for lead, lo in summary.get("leads", {}).items():
        for key in PRED_KEYS:
            if lo.get(key):
                rows.append({"Vorhersage für": f"{int(lead)} h", "Modell": PRED_LABELS[key],
                             "mittlere Abweichung (K)": round(lo[key]["mae"], 3),
                             "Tendenz (K, + = zu kalt vorhergesagt)": round(lo[key]["bias"], 3),
                             "Anzahl": lo[key]["n"]})
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Nightly fit
# ---------------------------------------------------------------------------
def reason_text(code: Dict[str, Any]) -> str:
    c = code.get("code")
    if c == "no_data":
        return "Im Datenspeicher liegen noch zu wenige Daten (Startdaten hochladen oder ein paar Nächte warten)."
    if c == "few_windows":
        return (f"Zu wenige vollständige Zeitfenster: {code.get('train')} zum Lernen (mindestens "
                f"{code.get('min_train')}) und {code.get('val')} zum Prüfen (mindestens {code.get('min_val')}). "
                "Lücken entstehen durch fehlende Sensorwerte, Neustarts oder Warmwasser.")
    if c == "bounds":
        names = ", ".join(PARAM_INFO.get(p, (p,))[0] for p in code.get("params", []))
        return (f"Der Fit stößt an eine erlaubte Grenze ({names}). Das deutet auf zu wenig aussagekräftige "
                "Daten hin; die bisherigen Werte bleiben.")
    if c == "worse":
        return (f"Die neuen Werte hätten die zurückgehaltenen Tage schlechter vorhergesagt "
                f"({_f(code.get('new'), 3)} K statt {_f(code.get('old'), 3)} K nach 4 h).")
    if c == "curve":
        return (f"Die Heizkurve hätte sich um {_f(code.get('change'))} K verschoben – mehr als die erlaubten "
                "1 K pro Nacht.")
    if c == "tau":
        return "Die berechneten Zeitkonstanten wären physikalisch unplausibel."
    if c == "invalid":
        return "Die neuen Werte sind ungültig."
    if c == "error":
        return f"Der Lauf ist mit einem Fehler abgebrochen: {code.get('message')}"
    return str(code.get("text") or c)


def fit_reasons(fit: Dict[str, Any]) -> List[str]:
    codes = fit.get("reason_codes")
    if codes:
        return [reason_text(c) for c in codes]
    return [str(r) for r in fit.get("reasons", [])]


def fit_headline(status: Optional[Dict[str, Any]]) -> Tuple[str, str]:
    """(level, text) with level in success / warning / info / error."""
    if not status:
        return "info", ("Der nächtliche Fit ist noch nicht gelaufen. Er startet jede Nacht zur eingestellten Zeit "
                        "oder sofort über den Knopf „Fit jetzt starten“.")
    fit = status.get("fit") or {}
    when = _local(status.get("finished_at"))
    if fit.get("status") == "accepted":
        return "success", (f"Letzter Lauf {when}: neue Werte übernommen. Sie sagen die zurückgehaltenen Tage mit "
                           f"{_f((fit.get('val_mae_new') or {}).get('4h'), 3)} K Abweichung nach 4 h voraus "
                           f"(vorher {_f((fit.get('val_mae_current') or {}).get('4h'), 3)} K).")
    if fit.get("status") == "error":
        return "error", f"Letzter Lauf {when}: Fehler. " + " ".join(fit_reasons(fit))
    return "warning", f"Letzter Lauf {when}: keine neuen Werte übernommen. " + " ".join(fit_reasons(fit))


def param_table(sets: Dict[str, Optional[Dict[str, float]]]) -> pd.DataFrame:
    """Rows per parameter, one column per parameter set."""
    rows = []
    for k, (name, unit, desc) in PARAM_INFO.items():
        row = {"Größe": name, "Einheit": unit}
        for label, vals in sets.items():
            row[label] = None if not vals or k not in vals else round(float(vals[k]), 3)
        row["Bedeutung"] = desc
        rows.append(row)
    return pd.DataFrame(rows)


def describe_changes(old: Optional[Dict[str, float]], new: Optional[Dict[str, float]],
                     min_rel: float = 0.03) -> List[str]:
    if not old or not new:
        return []
    out = []
    for k, (name, unit, _) in PARAM_INFO.items():
        if k not in old or k not in new:
            continue
        a, b = float(old[k]), float(new[k])
        scale = max(abs(a), 1e-9)
        rel = (b - a) / scale
        if abs(b - a) < max(min_rel * abs(a), 0.01):
            continue
        word = "steigt" if b > a else "sinkt"
        out.append(f"{name} {word} von {_f(a, 3)} auf {_f(b, 3)} {unit} ({'+' if rel >= 0 else ''}{_f(rel * 100, 0)} %).")
    return out


def derived(params: Dict[str, float], base: Optional[tn.TwoNodeParams] = None) -> Dict[str, Any]:
    """Heating curve, step response and time constants of a parameter set."""
    from dataclasses import replace
    p = replace(base or tn.TwoNodeParams(), **{k: float(v) for k, v in params.items() if k in PARAM_INFO})
    curve = {ta: float(tn.steady_state(p, 22.3, ta, p.q0)["outlet"]) for ta in range(-15, 21, 5)}
    d = tn.step_response(p, 2.0, hours=24)
    t02 = (int(np.argmax(d >= 0.2)) + 1) * tn.STEP_H if np.any(d >= 0.2) else None
    a = np.array([[-(1 / p.r + p.u) / p.cr, 1 / (p.r * p.cr)],
                  [1 / (p.r * p.cs), -(1 / p.r + p.kw) / p.cs]])
    taus = sorted(float(t) for t in -1 / np.linalg.eigvals(a).real)
    return {"curve": curve, "step_02_h": t02, "step_4h": float(d[23]), "taus": taus}


def _round(v: Any, digits: int = 3) -> Optional[float]:
    try:
        return round(float(v), digits)
    except (TypeError, ValueError):
        return None


def history_table(path: str, limit: int = 60) -> pd.DataFrame:
    rows = []
    if not os.path.exists(path):
        return pd.DataFrame()
    with open(path, encoding="utf-8") as fh:
        lines = fh.readlines()[-limit:]
    for line in lines:
        try:
            r = json.loads(line)
        except ValueError:
            continue
        fit = r.get("fit") or {}
        rows.append({
            "Lauf": _local(r.get("finished_at") or r.get("started_at")),
            "Ergebnis": {"accepted": "✅ übernommen", "rejected": "⚠️ nicht übernommen",
                         "error": "❌ Fehler"}.get(fit.get("status"), "– (nur Daten)"),
            "Abweichung 4 h vorher (K)": _round((fit.get("val_mae_current") or {}).get("4h")),
            "Abweichung 4 h neu (K)": _round((fit.get("val_mae_new") or {}).get("4h")),
            "Daten (Tage)": round((pd.Timestamp(r["store_to"]) - pd.Timestamp(r["store_from"])).total_seconds() / 86400, 1)
            if r.get("store_from") and r.get("store_to") else None,
            "Begründung": " ".join(fit_reasons(fit)) if fit.get("status") != "accepted" else "",
            "begrenzt": ", ".join(PARAM_INFO.get(k, (k,))[0] for k in (fit.get("clipped") or {})),
        })
    return pd.DataFrame(rows[::-1])


def next_run(fit_time: str, last_run: Optional[Dict[str, Any]], now: Optional[datetime] = None) -> datetime:
    now = (now or datetime.now().astimezone())
    try:
        hh, mm = (int(x) for x in str(fit_time).split(":", 1))
    except ValueError:
        hh, mm = 3, 15
    today = now.replace(hour=hh, minute=mm, second=0, microsecond=0)
    ran_today = bool(last_run and last_run.get("date") == now.date().isoformat())
    if now < today and not ran_today:
        return today
    return today + timedelta(days=1)
