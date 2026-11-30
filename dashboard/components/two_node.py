"""Dashboard tab "Zwei-Knoten-Modell": nightly fit results and log evaluation.

Everything here only reads files written by the add-on (two_node_data/*,
two_node_log.jsonl, two_node_auto_log.jsonl) and writes two kinds of files:
the flag that starts the nightly fit now, and uploaded seed grids.
"""

from __future__ import annotations

import os
from datetime import datetime, timedelta, timezone

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from src import config
from src import two_node_fit as tf
from src import two_node_report as rep

_PERIODS = {
    "letzte 24 Stunden": timedelta(hours=24),
    "letzte 3 Tage": timedelta(days=3),
    "letzte 7 Tage": timedelta(days=7),
    "letzte 14 Tage": timedelta(days=14),
    "alles": None,
}


def _log_dir() -> str:
    try:
        from dashboard.data_service import _find_state_file
        path = _find_state_file()
    except Exception:
        path = None
    return os.path.dirname(path or config.UNIFIED_STATE_FILE) or "."


def _log_path(variant: str) -> str:
    from src.two_node_shadow import log_file_name
    return os.path.join(_log_dir(), log_file_name(variant))


def _config_params() -> dict:
    return {k: float(getattr(config, f"TWO_NODE_{k.upper()}")) for k in rep.PARAM_INFO}


def _auto_params() -> dict | None:
    data = tf._read_json(os.path.join(tf.data_dir(), tf.PARAMS_FILE))
    return (data or {}).get("params")


# ---------------------------------------------------------------------------
# Sections
# ---------------------------------------------------------------------------
def _render_fit_status() -> None:
    st.subheader("Nächtlicher Fit")
    status = tf.status()
    level, text = rep.fit_headline(status)
    getattr(st, level)(text)

    last = tf._read_json(os.path.join(tf.data_dir(), tf.LAST_RUN_FILE))
    nxt = rep.next_run(config.TWO_NODE_FIT_TIME, last)
    c1, c2, c3, c4 = st.columns(4)
    if status and status.get("store_from") and status.get("store_to"):
        days = (pd.Timestamp(status["store_to"]) - pd.Timestamp(status["store_from"])).total_seconds() / 86400
        c1.metric("Datenbasis", f"{days:.0f} Tage".replace(".", ","),
                  help=f"{rep._local(status['store_from'])} bis {rep._local(status['store_to'])}")
    else:
        c1.metric("Datenbasis", "–")
    last_txt = rep._local(status.get("finished_at")) if status else "–"
    c2.metric("Letzter Lauf", last_txt[:6] + last_txt[10:] if len(last_txt) > 10 else last_txt,
              help=last_txt)
    c3.metric("Nächster Lauf", nxt.strftime("%d.%m. %H:%M") if config.TWO_NODE_FIT_ENABLED else "aus")
    source = config.TWO_NODE_PARAMS_SOURCE if _auto_params() else "config"
    c4.metric("Sensoren zeigen", "gefitteten Satz" if source == "auto" else "festen Satz",
              help="Einstellbar mit two_node_params_source (config | auto).")

    if config.TWO_NODE_MODE != "shadow":
        st.warning("Das Zwei-Knoten-Modell ist aus. Mit `two_node_mode: shadow` in der Add-on-Konfiguration "
                   "laufen Beobachter, Vorhersagen und der nächtliche Fit mit.")
    elif not config.TWO_NODE_FIT_ENABLED:
        st.info("Der nächtliche Fit ist ausgeschaltet (`two_node_fit_enabled: false`).")

    b1, b2 = st.columns(2)
    with b1:
        st.markdown("**Fit sofort starten**")
        st.caption("Startet innerhalb des nächsten Regelzyklus (höchstens 10 Minuten). Holt neue Daten aus "
                   "Home Assistant und fittet neu. Die Regelung wird dadurch nicht verändert.")
        if st.button("▶️ Fit jetzt starten", key="two_node_fit_now"):
            try:
                os.makedirs(os.path.dirname(tf.FLAG_FILE), exist_ok=True)
                with open(tf.FLAG_FILE, "w", encoding="utf-8") as fh:
                    fh.write(datetime.now(timezone.utc).isoformat())
                st.success("Fit angefordert. Ergebnis erscheint hier nach dem Lauf (Seite neu laden).")
            except OSError as exc:
                st.error(f"Konnte den Fit nicht anfordern: {exc}")
    with b2:
        st.markdown("**Startdaten hochladen**")
        st.caption("Datei `two_node_seed.csv.gz` aus dem CSV-Export. Sie füllt die Zeit vor dem HA-Verlauf; "
                   "wird beim nächsten Fit übernommen. Wo HA-Daten vorliegen, haben diese Vorrang.")
        up = st.file_uploader("Startdaten", type=["gz", "csv"], key="two_node_seed",
                              label_visibility="collapsed")
        if up is not None:
            seed_dir = os.path.join(tf.data_dir(), "seed")
            os.makedirs(seed_dir, exist_ok=True)
            name = os.path.basename(up.name) or "two_node_seed.csv.gz"
            with open(os.path.join(seed_dir, name), "wb") as fh:
                fh.write(up.getbuffer())
            st.success(f"{name} gespeichert. Übernahme beim nächsten Fit – am schnellsten mit „Fit jetzt starten“.")

    if status and status.get("fit"):
        _render_last_fit(status["fit"])


def _render_last_fit(fit: dict) -> None:
    with st.expander("Details des letzten Laufs", expanded=fit.get("status") == "accepted"):
        if fit.get("n_train"):
            st.markdown(
                f"Gelernt aus **{fit.get('n_train')}** Zeitfenstern, geprüft an **{fit.get('n_val')}** Fenstern "
                f"der letzten Tage, Kamin-Fenster: {fit.get('n_fireplace', 0)}. "
                f"Spanne der Außentemperatur: {rep._f(fit.get('at_range_k'), 1)} K."
            )
        if fit.get("fixed"):
            st.info("Der Wärmeverlust nach außen wurde festgehalten: die Außentemperatur schwankte zu wenig, um "
                    "ihn von den internen Gewinnen zu unterscheiden.")
        sets = {"fest (Optionen)": _config_params(),
                "gefittet (aktiv)": _auto_params(),
                "Vorschlag letzter Lauf": fit.get("params_raw")}
        st.dataframe(rep.param_table(sets), hide_index=True, width="stretch")
        changes = rep.describe_changes(fit.get("params_current"), fit.get("params_new"))
        if changes:
            st.markdown("**Übernommene Änderungen:**" if fit.get("status") == "accepted"
                        else "**Vorgeschlagene, aber nicht übernommene Änderungen:**")
            st.markdown("\n".join(f"- {c}" for c in changes))
        if fit.get("clipped"):
            names = ", ".join(rep.PARAM_INFO.get(k, (k,))[0] for k in fit["clipped"])
            st.caption(f"Begrenzt auf ±{int(config.TWO_NODE_FIT_MAX_STEP * 100)} % pro Nacht: {names}. "
                       "Der Rest folgt in den nächsten Nächten, falls die Daten es bestätigen.")


def _render_curves() -> None:
    st.subheader("Heizkurve und Trägheit")
    sets = {"fester Satz": _config_params()}
    auto = _auto_params()
    if auto:
        sets["gefitteter Satz"] = auto
    fig = go.Figure()
    rows = []
    for label, params in sets.items():
        d = rep.derived(params)
        temps = list(d["curve"])
        fig.add_trace(go.Scatter(x=temps, y=[d["curve"][t] for t in temps], mode="lines+markers", name=label))
        rows.append({"Satz": label,
                     "Vorlauf bei −10 °C": round(d["curve"][-10], 1),
                     "Vorlauf bei 0 °C": round(d["curve"][0], 1),
                     "Vorlauf bei +10 °C": round(d["curve"][10], 1),
                     "+0,2 K Raum nach (h)": None if d["step_02_h"] is None else round(d["step_02_h"], 1),
                     "Estrich lädt in (h)": round(d["taus"][0], 1),
                     "Haus reagiert in (h)": round(d["taus"][1], 1)})
    fig.update_layout(xaxis_title="Außentemperatur (°C)", yaxis_title="Vorlauf für 22,3 °C Raum (°C)",
                      height=320, margin=dict(l=10, r=10, t=10, b=10))
    st.plotly_chart(fig, width="stretch")
    st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")
    st.caption("Heizkurve: Vorlauf, der den Raum im Gleichgewicht auf 22,3 °C hält (ohne Sonne, Kamin, "
               "Personen). „+0,2 K Raum nach“: so lange dauert es, bis 2 K mehr Vorlauf den Raum um 0,2 K "
               "erwärmen. „Estrich lädt“ und „Haus reagiert“ sind die beiden Zeitkonstanten des Modells.")


def _render_history() -> None:
    st.subheader("Bisherige Läufe")
    table = rep.history_table(os.path.join(tf.data_dir(), tf.HISTORY_FILE))
    if table.empty:
        st.info("Noch keine Läufe.")
        return
    st.dataframe(table, hide_index=True, width="stretch")
    plot = table.dropna(subset=["Abweichung 4 h neu (K)"]).iloc[::-1]
    if len(plot) >= 2:
        fig = go.Figure()
        fig.add_trace(go.Scatter(x=plot["Lauf"], y=plot["Abweichung 4 h vorher (K)"], name="vorher"))
        fig.add_trace(go.Scatter(x=plot["Lauf"], y=plot["Abweichung 4 h neu (K)"], name="neu"))
        fig.update_layout(yaxis_title="Abweichung nach 4 h (K)", height=260, margin=dict(l=10, r=10, t=10, b=10))
        st.plotly_chart(fig, width="stretch")


def _render_log_evaluation() -> None:
    st.subheader("Log-Auswertung")
    st.caption("Wertet die Shadow-Logs aus: wie genau die Modelle die Raumtemperatur vorhersagen und welchen "
               "Vorlauf die Regler B und C gefahren hätten. Nichts davon hat die Heizung beeinflusst.")
    period = st.selectbox("Zeitraum", list(_PERIODS), index=2, key="two_node_period")
    cols = st.columns(2)
    for col, variant in zip(cols, ("config", "auto")):
        path = _log_path(variant)
        exists = os.path.exists(path) or os.path.exists(path + ".1")
        with col:
            label = "📊 Log auswerten – fester Satz" if variant == "config" else "📊 Log auswerten – gefitteter Satz"
            if st.button(label, key=f"two_node_eval_{variant}", disabled=not exists):
                delta = _PERIODS[period]
                since = pd.Timestamp(datetime.now(timezone.utc) - delta) if delta else None
                res, cyc = rep.load_log(path, since)
                st.session_state[f"two_node_eval_{variant}_result"] = (period, rep.summarize(res, cyc))
            if not exists:
                st.caption("Noch kein Log vorhanden" + (" – entsteht nach dem ersten übernommenen Fit."
                                                        if variant == "auto" else "."))
    for variant in ("config", "auto"):
        stored = st.session_state.get(f"two_node_eval_{variant}_result")
        if not stored:
            continue
        period_label, summary = stored
        title = rep.VARIANT_LABELS[variant]
        st.markdown(f"#### {title[:1].upper() + title[1:]} – {period_label}")
        st.markdown("\n".join(f"- {line}" for line in rep.explain(summary, variant)))
        table = rep.accuracy_table(summary)
        if not table.empty:
            four = table[table["Vorhersage für"] == "4 h"]
            if len(four):
                fig = go.Figure(go.Bar(x=four["Modell"], y=four["mittlere Abweichung (K)"]))
                fig.update_layout(yaxis_title="mittlere Abweichung nach 4 h (K)", height=260,
                                  margin=dict(l=10, r=10, t=10, b=10))
                st.plotly_chart(fig, width="stretch", key=f"two_node_bar_{variant}")
            with st.expander("Alle Zahlen"):
                st.dataframe(table, hide_index=True, width="stretch")


def _render_glossary() -> None:
    with st.expander("Was bedeuten die Begriffe?"):
        st.markdown("""
- **Zwei-Knoten-Modell:** beschreibt das Haus mit zwei Wärmespeichern – dem Raum (Luft, Wände, Möbel) und dem
  Estrich. Die Wärmepumpe heizt den Estrich, nur der Estrich heizt den Raum. Deshalb reagiert der Raum erst nach
  Stunden auf eine Vorlaufänderung.
- **Shadow:** das Modell rechnet jeden Zyklus mit, steuert aber nichts. Die Heizung läuft weiter mit der
  bisherigen Regelung.
- **Fester / gefitteter Satz:** fest = die Werte aus der Add-on-Konfiguration; gefittet = jede Nacht aus dem
  HA-Verlauf neu berechnet und nur übernommen, wenn sie die letzten Tage besser vorhersagen.
- **Abweichung nach 4 h:** wie weit die vor 4 Stunden vorhergesagte Raumtemperatur im Mittel von der
  gemessenen abweicht.
- **Unerklärte Wärme:** was das Haus an Wärme bekommt oder verliert, ohne dass das Modell die Ursache kennt
  (Personen, Kochen, Lüften, Sonne durch Fenster ohne PV).
- **Regler C (Estrich-Kaskade):** berechnet, wie warm der Estrich sein muss, damit der Raum das Ziel hält, und
  welcher Vorlauf den Estrich in etwa 2,5 Stunden dorthin bringt.
- **Regler B (12-h-Vorausschau):** probiert alle Vorläufe aus und wählt den, bei dem die vorhergesagte
  Raumtemperatur in den nächsten 12 Stunden am wenigsten vom Ziel abweicht.
""")


def render_two_node() -> None:
    st.header("🧱 Zwei-Knoten-Modell (Raum + Estrich)")
    st.caption("Ergebnisse des nächtlichen Fits und Auswertung der Shadow-Logs. Alles hier ist Beobachtung – "
               "die Heizung wird weiter von der bisherigen Regelung gesteuert.")
    _render_fit_status()
    st.divider()
    _render_curves()
    st.divider()
    _render_history()
    st.divider()
    _render_log_evaluation()
    _render_glossary()
