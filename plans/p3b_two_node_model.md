# Plan: Zwei-Knoten-Modell (P3b, Raum + Estrich) mit Schalter

## TL;DR
Das heutige Trajektorienmodell reagiert ~7× zu schnell (Vorlauf +2 K → RT +0,2 K nach 1,2 h,
real ~8,5 h). Ein physikalisches 2R2C-Modell „P3b“ (Raum + Estrich, Wärme über
Heizkreis-Durchfluss) trifft die Realität 4–5× genauer. Umsetzung in Phasen hinter dem Schalter
`two_node_mode: off | shadow`:
1. **Startwerte fest** aus dem CSV-Fit, dazu ein **Fit-Skript für das CSV-Format** (Weg 1 + 2).
2. **Shadow**: P3b-Vorhersage + Estrich-Beobachter laufen in jedem Zyklus mit, ohne die Regelung zu
   ändern. Drei Regelvarianten werden nebeneinander geloggt:
   A = aktuelle Regelung, B = langer Horizont (12 h) mit P3b, C = Kaskade über den Estrich.
3. Erst nach Auswertung der Shadow-Daten wird über `apply` und das Regelprinzip entschieden.
4. Spätere Phase: nächtliche, geprüfte Parameter-Nachführung aus einem internen Datenpuffer.

## Umsetzungsstand
- Phase 0–4 umgesetzt (Shadow-Modus inkl. Sensoren und Log, siehe docs/TWO_NODE_MODEL.md).
- Abweichungen vom Plan nach Replay mit den CSV-Daten (25.–30.11.):
  - Störgröße passt sich langsam an (`two_node_disturbance_sigma_kw` 0,001): schnellere
    Werte verschlechterten die 4-h-Vorhersage (0,099 statt 0,085 K).
  - Kaskade C ohne I-Anteil (Ti = 0): im Shadow integriert ein I-Anteil Fehler des echten
    Reglers auf (lief auf −2 K Estrich-Soll weg); die Störgröße übernimmt den Offset-Ausgleich.
  - Vorsteuerung von C nur über 2 × Estrichzeit (5 h), sonst senkt die Mittagssonne den
    Estrich-Soll schon in der Nacht.
  - Startparameter = Ausgabe von `scripts/fit_two_node_from_csv.py` (leicht andere Werte als
    in der Analyse, s. Tabelle unten = Analysewerte).
- Phase 5 (Auswertung nach 2 Wochen): `scripts/analyze_two_node_shadow.py`.

## Kontext / Befunde (externe Analyse, 1.10.–30.11.2026)
- 10-min-Raster, UTC, Fit 1.10.–10.11., Validierung 10.–30.11., Vorhersage 1–8 h mit realem Vorlauf.
- MAE Validierung (K) bei 1 h / 4 h / 8 h:
  - Produktion: 0,174 / 0,442 / 0,551
  - Produktion + Level-Bias (online nachgespielt): 0,154 / 0,533 / 0,826 – der Offset pendelte
    108× zwischen ±1,5 K → Fehler ist Dynamik, kein Versatz.
  - **P3b: 0,039 / 0,098 / 0,141**; Abendstarts Nov in die Nacht: 0,068 K nach 4 h (Prod. 0,36 K).
- Physik: Gesamtzeitkonstante ≈ 200 h, Eigenzeitkonstanten 2,4 h (Estrich) und 43 h (Haus).
- Heizkurve P3b für RT 22,3 °C: −10 °C → 31,4 °C, 0 °C → 28,4 °C, +10 °C → 25,4 °C Vorlauf.

### Gleichungen (P3b, Variante A)
```
Cs·dTs/dt = P − (Ts − Tr)/R
Cr·dTr/dt = (Ts − Tr)/R − U·(Tr − Ta) + gpv·PV_kW·(1 − bl·Sonnenschutz) + gfp·Kamin + q0
P (Planung) = η·ṁcp·max(0, Vorlauf − Ts)   wenn WP heizt (Spreizung ≥ 1 K, kein WW), sonst 0
P (Beobachter) = gemessene Wärmeleistung (Pth), bei Warmwasser 0, beim Enteisen negativ
ṁcp = 13,2 l/min · 4,186 / 60 = 0,921 kW/K (Heizkreis, aus flow_rate_entity)
```

### Startparameter (Fit aus CSV)
| Parameter | Wert | Einheit |
|---|---|---|
| Cr | 24.497 | kWh/K |
| Cs | 4.666 | kWh/K |
| R | 1.058 | K/kW |
| U | 0.139 | kW/K |
| gpv | 0.823 | kW pro kW PV |
| bl | 0.418 | Anteil PV-Wärme, den der Sonnenschutz wegnimmt |
| gfp | 1.20 | kW (Kamin, BT53 > 30 bzw. fireplace_status_entity) |
| q0 | 0.246 | kW (interne Gewinne) |
| s0 | 0.534 | K (Estrich = Rücklauf + s0 beim Start) |
| η | 1.0 | – |

## Entscheidungen (mit dem Nutzer geklärt)
- Erst **nur Shadow**, mit Vergleich A (aktuell) / B (langer Horizont) / C (Kaskade Estrich).
- Parameter: **feste Startwerte + Fit-Skript** für das jetzige CSV-Format; keine InfluxDB-Automatik.
- Sonnenschutz: `binary_sensor.sonnenschutz_sensor` (neue Option `sun_protection_entity`).
- Wärmeleistung: `thermal_power_entity` (`sensor.nibe_th_leistung`) = CSV-Spalte `Pth`.
- TV: immer aus → kein TV-Term in P3b.
- RT: `sensor.rt_mittel` = (2 Flur-OG-Sensoren + K1 + K2 + K3 + AZ + WZ + Flur EG)/8.
  Im CSV fehlt der 2. Flur-OG-Sensor → im Fit-Skript 2× `RT_Flur_OG` (Abweichung ~0,05 K, egal
  für die Dynamik).
- `Vol` (Volumenstrom WP) wird nicht verwendet; Heizkreis-Durchfluss ist konstant 13,2 l/min.

## Phasen

### Phase 0 – Fit-Skript für das CSV-Format (Weg 2)
**Hängt ab von: nichts | Risiko: niedrig**
- `scripts/fit_two_node_from_csv.py`: Eingabe = die drei Dateien wie hochgeladen
  (`sensordaten_*.csv`, `RT_*.csv`, `history_pv.csv`), Optionen `--start`, `--split`, `--out`.
- Datenregeln (aus der Analyse übernommen, mit Tests abgesichert):
  - alles in UTC; doppelte Zeitstempel verwerfen (Zeitumstellung); 10-min-Mittel über (t−10, t].
  - RT nach obiger Formel aus der 1-min-Datei.
  - PV: Stundenstatistik = Mittel der **vorangehenden** Stunde; ab Wechsel auf Einzelwerte
    Treppenfunktion; `unavailable` verwerfen; fehlende Nachtstunden = 0 (Helligkeit < 50).
  - Heizen `Pth_H > 0`, Warmwasser `Pth_WW > 0` (→ Estrichleistung 0), Enteisen `Pth < 0`,
    Kamin `BT53 > 30`.
  - Fenster mit Datenlücken (RT < 5 Werte oder Sensoren < 3 Werte je 10 min) verwerfen.
- Ablauf: Fit (least squares, Vorhersagefehler 1/2/3/4/6/8 h), dann Kamin-Term separat, dann
  Bericht: Parameter, MAE je Horizont für Produktion und P3b, Sprungantwort, Heizkurve.
- Ausgabe: `two_node_params.json` (direkt als Add-on-Optionen übertragbar) + Textbericht.
- Akzeptanz: reproduziert die Werte oben auf den hochgeladenen CSVs (±5 %).

### Phase 1 – Modellkern
**Hängt ab von: nichts (parallel zu Phase 0) | Risiko: niedrig**
- Neues Modul `src/two_node_model.py` (rein, ohne HA/Config-Zugriff im Kern):
  `simulate(params, state, inputs) -> (Tr[], Ts[])`, `steady_state_outlet(...)`,
  `steady_state_slab(...)`, `step_response(...)`.
- Gemeinsam von Fit-Skript, Beobachter und Shadow-Reglern genutzt (eine Implementierung).
- Tests: Gleichgewicht (Simulation über 400 h endet auf Ziel), Sprungantwort-Zeiten wie im
  Analysebericht, Warmwasser/Enteisen-Gating, Kamin-/PV-/Sonnenschutz-Term.

### Phase 2 – Estrich-Beobachter (live)
**Hängt ab von: Phase 1 | Risiko: mittel**
- `src/slab_observer.py`: Kalman-Filter, Zustand [Tr, Ts, qd] (qd = langsame Störleistung, kW).
  Eingänge: gemessene Wärmeleistung (WW → 0), AT, PV, Sonnenschutz, Kamin.
  Messungen: RT; Rücklauf als Estrich-Messung nur bei laufender Heizung (Spreizung ≥ 1 K).
- Läuft in **jedem** Zyklus inklusive Blockade-, Grace- und Idle-Zyklen (reine Messung), mit dem
  tatsächlichen Zeitabstand seit dem letzten Update (nicht fest 10 min).
- Persistenz in `operational_state["two_node"]` (Zustand + Kovarianz + Zeitstempel); nach
  Neustart mit > 2 h Pause: Neustart aus Rücklauf + s0.
- Neue Config: `sun_protection_entity` (optional).

### Phase 3 – Shadow-Vorhersage und Genauigkeits-Log
**Hängt ab von: Phase 2 | Risiko: niedrig**
- Schalter `two_node_mode: off | shadow` (Standard `off`), alle P3b-Parameter als Optionen
  `two_node_cr`, `two_node_cs`, … mit den Startwerten oben; `two_node_horizon_hours: 12`.
- Jeder Heizzyklus: P3b-Vorhersage RT bei 1/2/4/8 h mit dem **veröffentlichten** Vorlauf und
  AT-/PV-Prognosen; die Produktions-Rohvorhersage wird parallel gespeichert.
- Auflösung wie beim Trajectory-Bias-Log (fällige Vorhersagen gegen Messung), JSONL
  `two_node_log.jsonl` neben der State-Datei, mit Rotation.
- HA-Sensoren: `sensor.ml_heating_two_node_slab_temp`, `…_disturbance_kw`,
  `…_mae_4h` (rollierend, P3b vs. Produktion).

### Phase 4 – Shadow-Regler B und C
**Hängt ab von: Phase 3 | Risiko: mittel**
- **B (langer Horizont):** bestehende Kandidatensuche/`select_trajectory_outlet` mit
  P3b-Simulator über 12 h, Komfortband-Kosten über den ganzen Verlauf, stündliche AT-/PV-
  Prognosen; Grenzen wie heute (clamp, inlet + 5).
- **C (Kaskade über den Estrich):**
  - außen: Estrich-Soll = stationärer Estrich für Ziel-RT bei prognostiziertem AT/PV (Mittel
    der nächsten 12 h) + langsamer I-Anteil auf RT-Fehler (Ti ≈ 12 h, Anti-Windup, nur
    aktiv ohne Kamin/Blockade);
  - innen: Vorlauf = Estrich-Soll + benötigte Leistung/ṁcp + Kp·(Estrich-Soll − Ts_geschätzt),
    so dass der Estrich in ~2–3 h den Sollwert erreicht; clamp und Slew wie heute.
- Beide Ergebnisse werden **nur geloggt** (Log + HA-Attribute), nichts wird gesendet.

### Phase 5 – Auswertung und Entscheidung
**Hängt ab von: 2 Wochen Shadow-Daten | Risiko: niedrig**
- Skript `scripts/analyze_two_node_shadow.py`: Vorhersage-MAE P3b vs. Produktion je Horizont,
  Tag/Nacht, mit/ohne Kamin; Vorlaufempfehlungen A/B/C im Vergleich.
- Offline-Regelsimulation: B und C geschlossen auf dem P3b-Modell über die CSV-Daten
  (inklusive der Problemnächte); Komfort (Abweichung vom Soll, Zeit unter Soll − 0,2 K) und
  Energie.
- Entscheidungskriterien für `apply` (Vorschlag): P3b-MAE nach 4 h ≤ 0,15 K über 14 Tage und
  ≤ 50 % der Produktion; Regler B oder C in der Simulation ohne Nacht-Unterschreitung > 0,2 K.

### Phase 6 – später: `apply` + Parameter-Nachführung
- `two_node_mode: apply` mit dem in Phase 5 gewählten Regler (B oder C).
- Nächtlicher, geprüfter Nachfit aus internem 10-min-Datenpuffer (~30 Tage, keine InfluxDB):
  Übernahme nur bei besserer Validierung auf zurückgehaltenen Tagen, Parameter in Grenzen,
  max. Änderung je Lauf begrenzt; altes Parameterset bleibt als Rückfall gespeichert.

## Nicht im Umfang
- Kühlbetrieb (P3b nur Heizen).
- Änderungen an der bestehenden Regelung, Lernlogik oder dem Trajectory-Bias-Lerner.
- InfluxDB-Abfragen.

## Risiken
- Parameter stammen aus −8 … +24 °C; bei starkem Frost ungeprüft → Phase 0-Skript mit neuen
  CSVs erneut laufen lassen.
- Planungsmodell nutzt „WP heizt bei Vorlauf > Estrich“; Taktung/Mindestlaufzeit der NIBE ist
  nicht modelliert.
- Kamin nur als An/Aus (1,2 kW), ohne Ausklingen.
