# Plan: Nächtlicher Fit des Zwei-Knoten-Modells aus HA-Sensoren (Phase 6 vorgezogen)

## TL;DR
Jede Nacht holt das Add-on den Verlauf der benötigten HA-Sensoren **seit dem letzten Lauf** (normalerweise nur der Vortag), rechnet ihn mit
denselben Regeln wie `scripts/fit_two_node_from_csv.py` auf ein 10-min-Raster und hängt ihn an
einen eigenen, persistenten Datenspeicher (rollierend, 60 Tage) an. Bereits gerasterte Tage werden
nie erneut aus HA geholt, sondern aus dem Speicher wiederverwendet. Danach fittet es P3b neu, prüft den
Fit gegen zurückgehaltene Tage und gegen Plausibilitätsgrenzen und übernimmt ihn nur, wenn er
besser ist. Der gefittete Parametersatz („auto“) läuft **parallel** zum festen Satz („config“)
im Shadow mit: eigener Beobachter, eigene Vorhersagen, eigener Regler C, eigenes Log.
Umgeschaltet wird erst nach Auswertung (`two_node_params_source: config | auto`).

## Entscheidungen (geklärt)
- Regler **C** (Estrich-Kaskade) ist der bevorzugte Regler; B läuft im Shadow weiter mit.
- Daten kommen aus **HA** (REST `/api/history/period`, vorhandenes `ha_client.get_history_bulk`),
  nicht aus InfluxDB.
- Netto-Wärme = `thermal_power_entity` (`sensor.nibe_th_leistung`, Abtauung negativ, bei
  Warmwasser 0). Der NIBE-Wärmemengenzähler wird **nicht** verwendet (zählt Abtauenergie als
  zusätzliche Heizwärme).
- Der Fit läuft parallel; keine automatische Übernahme in die Regelung.

## Umsetzungsstand
- A–F umgesetzt (`src/two_node_data.py`, `src/two_node_fit.py`, Varianten in
  `src/two_node_shadow.py`, Verdrahtung in `src/cycle_routes.py`, Doku in
  docs/TWO_NODE_MODEL.md).
- Geprüft: HA-Ereignis-Raster gegen CSV-Raster auf denselben Daten (Energie ±0,1 %),
  Ende-zu-Ende mit Seed + simuliertem HA-Verlauf (Lauf 1,3 s, Fit angenommen).
- Abweichung: η = 1 gilt nicht als „Grenze getroffen“ (physikalische Obergrenze).

## Datenfluss
```
03:15 Uhr (einmal pro Nacht; Begründung siehe „Startzeit“)
 ├─ 1. Ingest: HA-Verlauf [letzter gespeicherter Zeitpunkt − 1 h, jetzt − 10 min]
 │     Entities: indoor_temp, outdoor_temp, outlet_temp, inlet_temp, thermal_power,
 │               pv_power, dhw_status, defrost_status, fireplace_status, sun_protection, flow_rate
 │     Abfrage tageweise (minimal_response, no_attributes)
 ├─ 2. Raster: Ereignisse halten (Treppenfunktion), 1-min, 10-min-Mittel über (t−10, t] in UTC
 │     Regeln wie CSV-Skript: Warmwasser → Estrichwärme 0, Abtauung negativ, Heizen = Spreizung ≥ 1 K
 │     und kein WW, Lücken > 30 min → ungültig, Nachtstunden ohne PV-Wert → 0
 ├─ 3. Speicher: /config/ml_heating/two_node_data/grid.csv.gz (Upsert per Zeitstempel,
 │     ältere Zeilen als `two_node_fit_window_days` + 7 Tage werden gelöscht; Metadaten: letzter Zeitstempel,
 │     Datenregel-Version → bei geänderter Regel wird neu aus HA aufgebaut)
 ├─ 4. Fit (Unterprozess, nice, Timeout 10 min):
 │     Training = Fenster ohne die letzten 4 Tage, Validierung = letzte 4 Tage
 │     Zielfunktion wie CSV-Skript (Vorhersagefehler 1/2/3/4/6/8 h) + Regularisierung zum
 │     aktuell aktiven Auto-Satz (verhindert Springen bei wenig Anregung)
 │     Kamin-Term separat auf Kamin-Fenstern
 │     Warmstart mit dem zuletzt angenommenen Auto-Satz (schneller, stabiler)
 ├─ 5. Prüfung (alle müssen erfüllt sein, sonst „abgelehnt“ mit Grund):
 │     - genug Daten: ≥ 10 Tage, ≥ 200 saubere Fenster
 │     - Validierungs-MAE nach 4 h nicht schlechter als der bisherige Auto-Satz (Toleranz 2 %)
 │     - Parameter innerhalb der Add-on-Grenzen, keine Grenze getroffen
 │     - Änderung je Nacht begrenzt (je Parameter max. ±15 %; darüber wird anteilig übernommen)
 │     - Heizkurve bei −10/0/+10 °C ändert sich ≤ 1 K, Eigenzeitkonstanten plausibel
 │     - Außentemperatur-Spanne im Fenster < 5 K → U bleibt fest (nicht identifizierbar)
 └─ 6. Ergebnis: two_node_params_auto.json + two_node_fit_history.jsonl + Sensor
```

## Phasen

### A – Gemeinsame Datenschicht
**Risiko: niedrig**
- Raster- und Fensterlogik aus `scripts/fit_two_node_from_csv.py` nach `src/two_node_data.py`
  verschieben (Ereignisse → 10-min-Raster, Fenster, Vorhersage, Fit, Report). Das CSV-Skript nutzt
  danach dieselben Funktionen; seine Tests bleiben gültig.
- Eingang abstrahiert: „Spalten-Mapping“ (CSV-Namen ↔ HA-Entities), damit CSV und HA identisch
  verarbeitet werden.
- Unterschiede HA ↔ CSV festhalten: RT kommt direkt aus `sensor.rt_mittel` (statt aus den
  Einzelräumen); Warmwasser aus `binary_sensor.warmwassermodus` (statt `Pth_WW > 0`); Kamin aus
  `fireplace_status_entity` (`binary_sensor.kamin_an`, schaltet bei BT53 ≥ 55 °C).
  Das CSV-Seeding nutzt dafür ebenfalls BT53 > 55 °C, damit beide Quellen gleich zählen.

### B – Nächtlicher Ingest aus HA
**Risiko: mittel (Datenmenge, HA-Last)**
- `src/two_node_ingest.py`: holt den Verlauf ab dem letzten gespeicherten Zeitpunkt, tageweise,
  mit Wiederholung bei Fehlern; Raster per Upsert in den Speicher.
- Erster Lauf: alles, was der HA-Recorder hergibt. Bei dir liegen Daten ab **14.11.2026** vor;
  die Aufbewahrung wurde auf 10 Jahre erhöht, der Verlauf wächst also ab jetzt lückenlos.
- Weil HA den vollen Verlauf behält, ist der eigene Speicher jederzeit aus HA neu aufbaubar
  (Befehl „Speicher neu aufbauen“, z. B. nach geänderten Datenregeln). Er bleibt trotzdem die
  Quelle für den Fit: 45 Tage × 11 Entities in voller Auflösung jede Nacht aus der HA-Datenbank zu
  lesen wäre unnötig langsam und belastet HA.

### C – Seeding aus deinen CSV-Exporten
**Risiko: niedrig**
- Deckt die Lücke **1.10.–13.11.** ab (vor dem Beginn des HA-Verlaufs); ab 14.11. haben die
  HA-Daten Vorrang (bei Überschneidung gewinnt HA).
- `scripts/fit_two_node_from_csv.py --export-grid` schreibt das 10-min-Raster der CSVs im
  Speicherformat; per Datei-Ablage (`/config/ml_heating/two_node_data/seed/`) übernimmt das
  Add-on es beim nächsten Lauf. Damit stehen sofort die 60 Tage Okt–Nov zur Verfügung, statt
  Wochen zu warten.

### D – Nächtlicher Fit mit Prüfung
**Risiko: mittel**
- Planer im Hauptloop: einmal pro Tag nach `two_node_fit_time` (Standard 03:15 Ortszeit),
  Zustand `last_fit_date` im Unified State; startet Ingest + Fit als Unterprozess (wie der
  Live-Vergleichsexport), damit der Regelzyklus nie blockiert.
- Manuell auslösbar: Dashboard-Knopf bzw. Flag-Datei `/data/config/two_node_fit_flag` und
  CLI `python -m src.two_node_fit`.
- Ausgabe:
  - `two_node_params_auto.json` (aktueller Auto-Satz, mit Datum, Datenbasis, Validierung)
  - `two_node_fit_history.jsonl` (jeder Lauf: angenommen/abgelehnt, Grund, alte/neue Werte, MAE)
  - Sensor `sensor.ml_heating_two_node_fit` (Status, Parameter, MAE alt/neu, Tage, AT-Spanne)

### E – Paralleler Shadow mit beiden Parametersätzen
**Risiko: niedrig**
- Zweite Laufzeit-Instanz „auto“ neben „config“: eigener Beobachter (Zustand
  `operational_state.two_node_auto`), eigene Vorhersagen und Regler B/C, eigenes Log
  `two_node_auto_log.jsonl`. Beide lesen dieselben Messwerte.
- Neue Option `two_node_params_source: config | auto` (Standard `config`) bestimmt, welcher Satz
  die bestehenden Sensoren füllt; der andere erscheint als Attribut (`mae_4h_other` usw.).
- `scripts/analyze_two_node_shadow.py` vergleicht beide Logs.

### F – Beobachter-Eingang: Leistung als Intervallmittel
**Risiko: niedrig, Nutzen hoch**
- Heute nutzt der Beobachter den Momentanwert von `Pth` zum Zyklusbeginn und hält ihn 10 min.
  Fällt der Zeitpunkt in eine Abtauung (≈ 7 min alle ~80 min), wird −7 kW für 10 min
  angenommen; umgekehrt fehlt Abtauung, die zwischen zwei Zyklen liegt. Das verfälscht Estrich
  und Störwärme.
- Neu: Mittelwert von `thermal_power_entity` über das letzte Intervall (aktives Sampling /
  Sensorpuffer, Rückfall Momentanwert). Gilt für beide Parametersätze.

## Neue Optionen (Vorschlag)
| Option | Standard | Bedeutung |
|---|---|---|
| `two_node_fit_enabled` | true (wenn `two_node_mode: shadow`) | nächtlicher Ingest + Fit |
| `two_node_fit_time` | "03:15" | Startzeit (Ortszeit) |
| `two_node_fit_window_days` | 60 | rollierendes Fit-Fenster |
| `two_node_fit_validation_days` | 4 | zurückgehaltene Tage |
| `two_node_fit_max_step` | 0.15 | max. relative Änderung je Parameter und Nacht |
| `two_node_params_source` | config | welcher Satz die Sensoren füllt |

## Akzeptanz
- Ingest + Raster ergeben auf denselben Tagen dieselben Werte wie das CSV-Skript (±2 % Energie,
  ±0,05 K Temperatur), geprüft mit deinen CSVs gegen HA-Verlauf der letzten Tage.
- Fit-Laufzeit auf dem HA-Host < 2 min; Regelzyklen laufen ungestört weiter.
- Nach 14 Tagen: Auto-Satz im Log mindestens so gut wie der feste Satz (MAE nach 4 h).

## Risiken
- **Recorder-Datenbank:** Mit 10 Jahren Aufbewahrung wächst die HA-Datenbank; schnell
  aktualisierende Sensoren (z. B. Leistung) machen den Großteil aus. Für den Fit reicht der
  eigene Speicher; HA wird nur nachts für den Vortag abgefragt.
- **Wenig Anregung:** gleichförmiges Wetter → U und interne Gewinne nicht trennbar; Schutz durch
  feste U, Regularisierung und Schrittbegrenzung.
- **Saisonwechsel:** Sonne/Beschattung im Frühjahr anders als im November; das rollierende
  Fenster passt sich an, die Schrittbegrenzung verhindert Sprünge.
- **Sensor-Umbenennungen** in HA → Ingest meldet fehlende Entities, Fit wird ausgesetzt.

## Startzeit 03:15
- nach Mitternacht: der Vortag ist vollständig im HA-Recorder
- außerhalb 02:00–03:00: an den Tagen der Zeitumstellung gibt es diese Stunde doppelt bzw. gar nicht
- nachts ist die Last auf dem HA-Host gering, Warmwasser und PV-Spitzen sind vorbei
- das Ergebnis steht vor dem morgendlichen Heizen bereit

## Kamin (geklärt, 30.11.)
`binary_sensor.kamin_an` = BT53 ≥ 55 °C. Neu gefittet mit dieser Schwelle (CSV 1.10.–30.11.):
Kaminwärme **5,05 kW** solange an (statt 1,18 kW bei BT53 > 30), ≈ 15 kWh pro Kaminabend.
Fehler in Kamin-Fenstern nach 4 h 0,097 statt 0,146 K. Ein zusätzlicher Abklingterm nach dem
Abschalten (τ 1–4 h) brachte keine Verbesserung. Die übrigen Parameter verschieben sich mit
(q0 wird leicht negativ, gpv ≈ 1,0) – ein Hinweis auf begrenzte Identifizierbarkeit, den der
nächtliche Fit mit Regularisierung und Schrittbegrenzung abfängt.

## Offene Fragen
1. ~~Recorder-Aufbewahrung~~ – geklärt: HA-Verlauf ab 14.11.2026, Aufbewahrung jetzt 10 Jahre.
2. ~~Kamin-Schwelle~~ – geklärt: `kamin_an` bei BT53 ≥ 55 °C, neu gefittet (s. o.).
3. ~~Startzeit~~ – 03:15 bestätigt.
4. ~~Fit-Fenster~~ – 60 Tage.
