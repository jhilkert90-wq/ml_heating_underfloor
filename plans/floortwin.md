# FloorTwin – eigenes Repository

FloorTwin (Zwei-Knoten-Modell + Regler C, ab 0.4.0) ist seit dem 01.12.2026 ein eigenes Add-on in
eigenem Repository: **https://github.com/jhilkert90-wq/FloorTwin**
(Gesamtplan dort in `plans/ROADMAP.md`).

Dieses Repository (ML Heating Underfloor, Legacy) bleibt auf 0.3.x eingefroren und bekommt nur noch
Fehlerbehebungen. Beide Add-ons schreiben dieselben gemeinsamen Sensoren
(`target_outlet_temp_entity`, `sensor.ml_heating_state`, `sensor.ml_heating_two_node_*`, Preis-Sensoren),
sodass zwischen ihnen gewechselt werden kann. Es darf immer nur eines aktiv regeln.

