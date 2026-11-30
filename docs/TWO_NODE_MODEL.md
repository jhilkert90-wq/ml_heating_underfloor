# Two-node room + screed model (P3b) – shadow mode

The legacy trajectory model reacts about seven times faster than an
underfloor-heated house with a heavy screed (supply +2 K → room +0.2 K after
~1.2 h in the model, ~8 h in reality).  The two-node model describes the house
with two heat stores and is identified from measured data:

```
Cs·dTs/dt = P − (Ts − Tr)/R
Cr·dTr/dt = (Ts − Tr)/R − U·(Tr − Ta) + gpv·PV·(1 − bl·sun_protection) + gfp·fireplace + q0 + q_dist
P (planning) = eta · flow · cp · max(0, supply − Ts)      (capped at heat_forecast_max_heating_kw)
P (observer) = measured thermal power (DHW → 0, defrost negative)
```

Implementation: `src/two_node_model.py` (maths), `src/two_node_shadow.py`
(runtime), steps `step_two_node_observe` / `step_two_node_shadow` in
`src/cycle_routes.py`.

## Switch

`two_node_mode: off | shadow` (default `off`).  In `shadow` nothing that is
sent to the heat pump changes.

| Option | Default | Meaning |
|---|---|---|
| `two_node_cr`, `two_node_cs` | 24.46 / 4.29 kWh/K | room / screed heat capacity |
| `two_node_r` | 1.107 K/kW | screed → room resistance |
| `two_node_u` | 0.131 kW/K | heat loss |
| `two_node_gpv`, `two_node_bl` | 0.778 kW/kW, 0.382 | PV heat gain, share removed by sun protection |
| `two_node_gfp`, `two_node_q0` | 1.18 kW, 0.152 kW | fireplace heat, internal gains |
| `two_node_s0`, `two_node_eta` | 0.47 K, 1.0 | screed − return temperature, loop effectiveness |
| `two_node_flow_lpm` | 13.2 | heating circuit flow if `flow_rate_entity` is unavailable |
| `two_node_horizon_hours` | 12 | horizon of predictions / controller B |
| `two_node_disturbance_sigma_kw` | 0.001 | adaptation of the unexplained heat (slow, over days) |
| `two_node_disturbance_decay_hours` | 3 h | the disturbance estimate fades with this time constant in predictions and B/C (0 = constant) |
| `two_node_cascade_kp` | 2.0 K/K | controller C: screed target per K room deviation |
| `two_node_cascade_ti_hours` | 0 (off) | controller C integral time (see below) |
| `two_node_cascade_slab_hours` | 2.5 h | controller C: time to move the screed to its target |
| `sun_protection_entity` | – | binary sensor, on while the blinds are down |

Defaults are the output of `scripts/fit_two_node_from_csv.py` on 1 Oct – 30 Nov
2026 data (validation 10–30 Nov: MAE 0.039 / 0.097 / 0.139 K after 1 / 4 / 8 h).

## What runs in shadow mode

* **Observer – every cycle, including blocking, grace and idle cycles.**
  Kalman filter on room, screed and unexplained heat.  Inputs are read
  directly from Home Assistant (thermal power, room, outdoor, supply, return,
  PV, DHW, fireplace, sun protection), using the real time since the previous
  update.  The return temperature measures the screed while the floor is
  heated.  A pause > 2 h restarts the observer.
* **Predictions – heating cycles.**  Room temperature after 1/2/4/8 h for the
  published outlet with the P3b model: with the decaying disturbance
  estimate (`p3b`), without it (`p3b_nodist`) and with it held constant
  (`p3b_constdist`) and with the legacy trajectory (up to its own horizon).  They are
  resolved against measurements later.
* **Controller B – long horizon.**  Constant outlet (0.1 K grid) with the
  smallest comfort-band violation (±0.1 K) over the horizon, using the
  outdoor and PV forecasts.
* **Controller C – screed cascade.**  Screed target = steady state for the
  target room temperature (outdoor / PV / disturbance averaged over the next
  2 × `two_node_cascade_slab_hours`) + Kp · room deviation; outlet = screed
  + power needed to reach that screed target in `two_node_cascade_slab_hours`.
  The integral part is off by default: the observer disturbance already
  removes steady offsets, and in shadow operation an integrator would wind up
  on errors of the real controller that C cannot influence.

## Outputs

* `two_node_log.jsonl` in the same folder as `unified_thermal_state.json`
  (rotated to `.1` above 20 MB): one `cycle` row per heating cycle (inputs,
  observer state, predictions, B, C) and one `resolved` row per resolved
  prediction.
* Observer state in `operational_state.two_node` of the unified state file.
* Sensors:
  * `sensor.ml_heating_two_node_slab_temp` – estimated screed temperature
    (attributes: room estimate, disturbance, return, heat into the floor)
  * `sensor.ml_heating_two_node_predicted_indoor` – P3b room temperature in
    4 h for the published outlet (attributes: all leads, legacy prediction)
  * `sensor.ml_heating_two_node_outlet_long_horizon` – controller B
  * `sensor.ml_heating_two_node_outlet_cascade` – controller C
  * `sensor.ml_heating_two_node_mae` – rolling 48 h MAE after 4 h
    (attributes: all leads, P3b and legacy)

## Nightly fit from Home Assistant (parameter set "auto")

With `two_node_mode: shadow` and `two_node_fit_enabled: true` (default) the add-on
starts `python -m src.two_node_fit` once per night at `two_node_fit_time`
(default 03:15 local) in a low-priority subprocess:

1. **Ingest** – HA history (`/api/history/period`) of room, outdoor, supply,
   return, thermal power, PV, DHW, fireplace and sun protection since the last
   stored time stamp, turned into the 10-min grid (`src/two_node_data.py`, same
   rules as the CSV script) and added to the persistent store
   `two_node_data/grid.csv.gz` next to the unified state file (rolling
   `two_node_fit_window_days` + 7 days). Stored days are never fetched again.
2. **Seed** – grid files in `two_node_data/seed/` (written by
   `scripts/fit_two_node_from_csv.py --export-grid`) are merged once; HA data
   wins where both exist. Use this for the time before the HA history starts.
3. **Fit** – last `two_node_fit_window_days` (default 60), newest
   `two_node_fit_validation_days` (default 4) held out; warm start and a weak
   prior at the current auto set; U fixed when the outdoor range < 5 K.
4. **Checks** – enough windows, no parameter at its bound (η = 1 is the physical
   limit and allowed), validation MAE after 4 h not worse than the current set
   (2 % tolerance), per-parameter change limited to `two_node_fit_max_step`
   (larger changes applied partially), heating curve change ≤ 1 K, plausible
   time constants. Accepted sets go to `two_node_data/params_auto.json`; every
   run is appended to `fit_history.jsonl`, the last one is in `fit_status.json`
   and `fit_run.log`.

Manual run: create `/data/config/two_node_fit_flag` (picked up within one cycle).

The **auto** set runs in parallel to the **config** set (add-on options): own
observer (`operational_state.two_node_auto`), own predictions and B/C, own log
`two_node_auto_log.jsonl`. `two_node_params_source: config | auto` decides which
set fills the sensors; the other one is shown as `auto_*` / `config_*`
attributes. `sensor.ml_heating_two_node_fit` shows the validation MAE after
4 h of the auto set and the last run's status.

The observers use the **mean** heat into the floor over the interval since the
last update (HA history of `thermal_power_entity`, DHW minutes = 0), so short
defrosts between two cycles are counted correctly.

## Dashboard tab "Zwei-Knoten-Modell"

The add-on dashboard (Ingress) has its own tab for the two-node model, so no
Python is needed in Home Assistant:

* **Nächtlicher Fit** – result of the last run in plain words (accepted, or
  why not), data basis, last and next run, which set the sensors show.
  *Fit jetzt starten* writes the flag file (start within one cycle).
  *Startdaten hochladen* stores a `two_node_seed.csv.gz` in
  `two_node_data/seed/`. The details list every parameter (fixed, fitted,
  last proposal) with an explanation and the changes in sentences.
* **Heizkurve** – outlet needed to hold the target per outdoor temperature for
  both sets, plus time constants and reaction time.
* **Verlauf** – one row per nightly run.
* **Log-Auswertung** – choose a period and press *Log auswerten* for the fixed
  or the fitted set: prediction accuracy (P3b vs. current model, day/night),
  bias, how far controllers B and C deviate from the published outlet, room
  deviation, unexplained heat and whether the switch criteria are met
  (MAE after 4 h ≤ 0.15 K and at most half of the current model).
* **Begriffe** – glossary.

The texts come from `src/two_node_report.py`.

## Refitting from CSV exports

```
python scripts/fit_two_node_from_csv.py --sensors sensordaten.csv --rooms RT.csv \
    --pv history_pv.csv --start 2026-10-01 --split 2026-11-10 --out-dir out/ \
    --export-grid out/two_node_seed.csv.gz    # optional: seed for the nightly fit
```

Writes `two_node_params.json` (add-on option names) and a report.  Data rules
(UTC, end-of-hour PV statistics, DHW / defrost / fireplace handling, room
temperature formula) are documented in the script.

## Evaluating the shadow data

```
python scripts/analyze_two_node_shadow.py /config/ml_heating/two_node_log.jsonl --since 2026-12-01
```

Prints the prediction error per lead and day/night for P3b and the legacy
model, and how far B and C deviate from the published outlet.
