# Changelog - ML Heating Underfloor

## [0.3.28] - 2026-12-01

### Fixed
- Two-node observer: the mean heat into the floor over the interval since the last update is now integrated exactly. Rounding the interval to whole minutes added a minute at the edges (e.g. 11 instead of 10 samples), which mis-weighted short defrosts at the interval boundaries.
- Nightly two-node fit: the control loop no longer keeps a file handle on `fit_run.log` open after starting the fit subprocess.

### Changed
- FloorTwin (two-node model with controller C) continues as a separate add-on in its own repository: https://github.com/jhilkert90-wq/FloorTwin. This add-on stays on 0.3.x and receives fixes only.

## [0.3.26] - 2026-11-30

### Added
- **Nightly two-node fit from Home Assistant** (`two_node_fit_enabled`, `two_node_fit_time` 03:15, `two_node_fit_window_days` 60, `two_node_fit_validation_days` 4, `two_node_fit_max_step` 0.15): reads the HA history into a persistent 10-min data store next to the unified state file (`two_node_data/`), optionally seeded with the CSV export, refits the two-node parameters in a low-priority subprocess and only accepts a set that predicts the held-out days at least as well, with step and heating-curve limits. Fireplace = `fireplace_status_entity` (e.g. BT53 ≥ 55 °C).
- **Parallel "auto" parameter set**: own observer, predictions, controllers B/C and log `two_node_auto_log.jsonl`; `two_node_params_source: config | auto` selects which set fills the sensors. New `sensor.ml_heating_two_node_fit`.
- **Dashboard tab "Zwei-Knoten-Modell"**: result of the nightly fit in plain German (accepted or why not, parameters with explanations, changes, heating curves, history), button "Fit jetzt starten", seed-file upload, and buttons that evaluate the shadow logs of the fixed and the fitted set with readable explanations.

### Changed
- The two-node observers use the mean thermal power over the interval since the last update (HA history), so short defrosts between cycles are counted.

## [0.3.25] - 2026-11-30

### Added
- Two-node shadow: option `two_node_disturbance_decay_hours` (default 3 h). The estimated unexplained heat (e.g. guests) fades in predictions and controllers B/C instead of being assumed for the whole 12 h horizon; the log additionally records predictions with the disturbance held constant (`p3b_constdist`).

### Fixed
- **Live trajectory comparison export**: when the configured trajectory search differs from the fixed offline comparison profile (e.g. `trajectory_search_early_steps` ≠ 3) the replay no longer fails with a warning every cycle; it logs one info line and stops until restart. New option `trajectory_comparison_export` (default true) to switch the export off.

## [0.3.24] - 2026-11-30

### Added
- **Two-node room + screed model (P3b), shadow mode** (`two_node_mode: off | shadow`, see docs/TWO_NODE_MODEL.md): screed observer in every cycle (Kalman filter driven by the measured thermal power, also in blocking/grace/idle cycles), P3b predictions next to the legacy trajectory, controller variants B (12 h horizon) and C (screed cascade), `two_node_log.jsonl` next to the unified state file and `sensor.ml_heating_two_node_*` sensors. Control is not changed.
- `scripts/fit_two_node_from_csv.py` (identification from the CSV exports) and `scripts/analyze_two_node_shadow.py` (evaluation of the shadow log).
- Option `sun_protection_entity`.

## [0.3.23] - 2026-11-30

### Fixed
- **Outlet reference band**: the base-curve reference now uses the same physics as the trajectory simulation (effective floor temperature = outlet − ΔT_floor/2, learned trajectory level bias included). Before, the reference sat ΔT_floor/2 (1.4–2.4 K on cold nights) too low and the ±2 K band capped the outlet below the required value.
- **Outlet bounds**: the published outlet is clamped to `clamp_min_abs`/`clamp_max_abs` after gradual control, EMA and setpoint hold (cooling: lower bound only, so the RECOVERY gate can still publish the inlet temperature). After a DHW blockade a supply temperature outside the bounds is no longer used as the gradual-control baseline (previously e.g. 47 °C could be published).

### Changed
- **Trajectory bias learning**: blocking (defrost/DHW), grace and idle cycles now record room temperatures, so defrost/DHW runs no longer leave observation gaps that drop the windows across them. New option `trajectory_bias_fit_spacing_h` (default 0.5): fitted 1 h windows may now start every 30 min instead of every 60 min, roughly halving the time to absorb a level error. Set 1.0 for the previous behaviour.

## [0.3.22] - 2026-11-29

### Fixed (code review 2026-11-29)
- HA history: values could land under the wrong sensor when one entity had no history.
- ML correction calibrations count steps per control cycle; the 5-minute training data is now resampled to that grid. PV history in the physics calibration likewise. **Recalibrate the ML correction models.**
- `indoor_temp_gradient` was about 17 times too large.
- Minutes since defrost were overstated after a restart.
- A measured 21.0 °C is no longer treated as missing history.
- A failed weather request no longer produces a 0 °C forecast.
- A flat price day is no longer classified as cheap.
- Planning starts from the current room temperature instead of the value of about 25 minutes ago.
- PV forecast "h" is now the value expected h hours from now.
- Smart rounding compares both outlet values over the planning horizon including the slab.
- PV channel: daytime residuals are learned once per learning window instead of every cycle.
- Trajectory bias: windows need the heat pump running in 80 % of the cycles; windows with less are learned only if the room cools unnoticed (below target, colder than at the start and than predicted), exclude DHW/disinfection/boost interruptions and large setpoint jumps, only non-overlapping windows are fitted with sensitivity weighting, the offset is reset on recalibration, no longer affects learning calls in `apply` mode, what-if bounds match the search, and the replay script is causal. **Discard older shadow logs.**

### Added
- InfluxDB 1.x support (InfluxQL, user/password) for reading and writing, selectable with `influx_version: v1|v2` (default `v2`). For v1, bucket options name `database` or `database/retention_policy`; the features database must already exist.
- Sensor mapping for differently named InfluxDB history: per input sensor any number of entries (entity_id, measurement, field, tags, valid from/until, scale, offset) are chained with the current name. Edited on the new dashboard page "InfluxDB Mapping" (name search, preview, save); stored in `influx_sensor_mapping.json` next to the thermal state file and applied without restart.
- Live status on the dashboard: below every entity field on the Settings page the current Home Assistant value (refreshed every 30 s); on the "InfluxDB Mapping" page the latest InfluxDB value per sensor and, for every mapping row, whether it finds data (days, date range, last value). The Settings page therefore no longer uses a form.

### Fixed
- Dashboard Settings page crashed (`ValueError: ... is not in list`) when a numeric drop-down option such as `trajectory_search_early_steps` had a number as value or default.

## [0.3.20] - 2026-11-29

### Added
- Trajectory bias log: regime features (`d_outlet_60`, `sp_age_min`; resolved rows carry `regime` with trend60/pv_now) and `analyze_trajectory_bias.py` section 5 (prediction error by slope / setpoint shift / PV).

### Fixed
- Trajectory bias: resolved windows containing an observation gap > 20 min (blocking/defrost cycles) are skipped (`obs_gap`) instead of being used for fitting; log rows now carry `max_gap_min`.

## [0.3.19] - 2026-11-29

### Fixed
- Trajectory bias: resolved windows containing an observation gap > 20 min (blocking/defrost cycles) are skipped (`obs_gap`) instead of being used for fitting; log rows now carry `max_gap_min`.

## [0.3.18] - 2026-11-29

### Added
- **Trajectory level-bias correction** (`src/trajectory_bias.py`): learns a persistent equilibrium offset (`eq_bias_k`) from 1 h-ahead trajectory residuals, stored in `operational_state.trajectory_bias` of the unified thermal state. Mode `shadow` (default) only learns and logs, `apply` uses the offset in all trajectory simulations.
- `trajectory_bias_log.jsonl` next to `unified_thermal_state.json`: one `cycle` row per cycle (raw/corrected predictions at 0.5/1/2/3 h, what-if outlets with and without bias) and one `resolved` row per elapsed lead time. Evaluate with `scripts/analyze_trajectory_bias.py`.

## [0.3.17] - 2026-11-29

### Fixed
- Live control loop and sensor-buffer startup now read Home Assistant history first with InfluxDB as fallback (`training_data_source: auto`). Previously they read InfluxDB only, so a sensor missing there silently yielded zero indoor trends. A warning is logged when no source has data.

## [Unreleased]

### Added
- `price_cost_price_lookahead_hours` (default 3, 0 = off): cost-mode price look-ahead. Compares the grid price now with the weighted mean of the next hours; a coming rise banks heat (upward offset, `max` with cheap/PV), a coming fall defers heating (downward offset, `min` with the expensive setback). Dead band = `price_cost_min_spread_eur_kwh`; the 24 h cheap/expensive logic is unchanged. New diagnostics on `sensor.ml_heating_cost_offset`: `lookahead_up_offset_k`, `lookahead_down_offset_k`, `lookahead_delta_eur_kwh`; sources `price_lookahead` / `price_lookahead_defer`.
- `price_cost_pv_lookahead_hours` (default 3): the cost-mode PV target offset now averages the PV coverage over the current hour and the PV forecast (1 = old behaviour, current hour only). Anticipates sun and damps cloud-induced jumps. `cost_pv_share_now` (overshoot-skip condition) stays current-hour only.

### Changed
- Calm check now judges heat demand against the price/PV-adjusted target (same as the surplus check); the raw target is only used to detect user target changes.
- Heat forecast cost offset uses the measured HP power mean (`HPPowerTracker`) instead of the fixed fallback.

### Removed
- `hp_start_estimate_use_for_cost_mode` and the "HP starts within 4 cycles" gate on the cost-mode overshoot skip. The skip now only depends on `price_cost_disable_overshoot_correction`, a positive offset and full PV coverage.

### Known
- PV coverage uses gross PV against HP power + the flat `price_cost_household_power_offset_kw` (0.7 kW); no measured household load yet.

## [0.3.13] - 2026-11-23

### Added
- Add `price_cost_pv_target_offset_k` (default +0.5 K) as the only new cost-aware setting. PV pre-heating starts at a fixed 30% load coverage and scales linearly to the configured maximum at full coverage.
- Publish separate cheap-grid, PV and expensive-grid offset diagnostics on the cost-offset sensor.

### Changed
- Keep the existing `price_band_up_c` as the maximum cheap-grid pre-heat band. Cheap-grid and PV offsets are combined with `max`, not added.
- Combine cost-aware PV and forecast-trajectory PV with `max`, so their effective ceiling is the larger of `price_cost_pv_target_offset_k` and `pv_traj_heating_target_offset`.

## [0.3.12] - 2026-11-23

### Added
- Add an immutable `CycleSnapshot` for post-blocking grace decisions and log its capture time, outlet, inlet, loop ΔT and defrost state for diagnostics.

### Fixed
- Use one Home Assistant state payload throughout the initial grace decision instead of mixing repeated state fetches.
- When grace recovery aborts because the heating spread has returned or the wait stagnates, defer regular prediction to the next controller cycle instead of running a second outlet search seconds later with a different sensor snapshot. This prevents the observed post-defrost double search (for example 6.84 K followed by 2.73 K ΔT in the same cycle).

## [0.3.9] - 2026-11-15

### Added
- New `heating_correction_mode: trajectory` (heating only): every outlet between the current minimum and min(max, inlet + 5 °C) is simulated over the full trajectory horizon in 0.1 K steps and the one with the smallest squared deviation outside target ±0.1 K is used (ties: lowest outlet when the room is above the band, otherwise nearest the last published outlet). Each heating cycle logs a comparison of the physics and trajectory results, in shadow form for the other modes. Selector failures fall back to the physics result. Gradual control, EMA and the hold remain downstream; cooling is unchanged. Switch back by selecting another mode.

### Changed
- Disabling the setpoint hold (`setpoint_hold_enabled: false`) now also disables the setpoint hysteresis and the heating-surplus outlet-increase limit, so the computed outlet is no longer held back at the previous value; EMA smoothing and the slew limit remain active. Behavior with the hold enabled is unchanged.
- The AI code review workflow no longer runs automatically on pull requests; the trigger is disabled (restorable in `.github/workflows/ai-code-review.yaml`).

## [0.3.6] - 2026-11-14

### Added
- Persist UTF-8 offline comparison diagnostics alongside its CSV/JSON reports.
- Add an offline-only comparison of the corrected heating controller and a joint trajectory comfort-band optimizer, with explicit missing-start scenarios, shared simulator/stabilizers, CSV/JSON results and reconstruction limits; no live-control or configuration changes.

### Changed
- Default offline comparison exports to the effective unified-state directory while retaining an explicit output override and leaving the existing state file unchanged.

### Fixed
- Close forecast accuracy hours after counter-history repair, retain the previous anchor across restarts, retry stale/incomplete history with HA fallback and log rejection reasons without weakening counter validity checks.
- Log heating search collapse at DEBUG, identify true boundary saturation with its signed end error, and show both requested and clamped correction outlets.
- Log the classified grid price separately from cost-mode target offsets and forward the grid level to its existing HA attribute without changing effective price-level semantics.
- Let heating surplus reductions without heat demand bypass setpoint hold and outlet hysteresis, while preserving holds on increases and existing cooling behavior.
- Prevent gradual control from increasing the heating outlet above its baseline during room surplus without heat demand, including after target changes.
- Use the lower heating bound for zero-sensitivity FD-Newton reductions instead of retaining an excessive outlet; the caller continues to enforce active search bounds.
- Keep heating outlet reference regularization one-sided outside the search tolerance, preventing reference-driven increases during overshoot and decreases during undershoot.
- Derive heating candidate start delays from degree minutes when the external sensor is idle without a known start time, rather than suppressing heat-pump output for every candidate. Preserve existing start/runtime handling in other cases.

## [0.3.5] - 2026-11-14

### Fixed
- Log heating search collapse at DEBUG, identify true boundary saturation with its signed end error, and show both requested and clamped correction outlets.
- Log the classified grid price separately from cost-mode target offsets and forward the grid level to its existing HA attribute without changing effective price-level semantics.
- Let heating surplus reductions without heat demand bypass setpoint hold and outlet hysteresis, while preserving holds on increases and existing cooling behavior.
- Prevent gradual control from increasing the heating outlet above its baseline during room surplus without heat demand, including after target changes.
- Use the lower heating bound for zero-sensitivity FD-Newton reductions instead of retaining an excessive outlet; the caller continues to enforce active search bounds.
- Keep heating outlet reference regularization one-sided outside the search tolerance, preventing reference-driven increases during overshoot and decreases during undershoot.
- Derive heating candidate start delays from degree minutes when the external sensor is idle without a known start time, rather than suppressing heat-pump output for every candidate. Preserve existing start/runtime handling in other cases.

## [0.3.4] - 2026-11-14

### Added
- Add a dashboard switch and maximum cycle limit for setpoint hold. Forecast-driven hold durations respect the configured minimum and maximum.

## [Unreleased]

### Added
- Add a setpoint hold switch and maximum cycle limit under dashboard Settings > Trajectory & Prediction. Forecast-driven holds respect both configured bounds; smoothing and hysteresis remain independent. Restart the add-on after changing settings.

## [0.3.3] - 2026-11-13

### Added
- Add a default-enabled Smart Rounding checkbox under dashboard Settings > Outlet Smoothing (`smart_rounding_enabled`, standalone `SMART_ROUNDING_ENABLED`). Disabling it publishes the final heating/cooling setpoint without additional rounding or rounding predictions, while preserving safety limits, smoothing, setpoint hold and shadow behavior. Restart the add-on after changing the option.

## [0.3.2] - 2026-11-13

### Fixed
- Outlet search oscillation: while the heat pump is running, the start-estimate runtime window is now re-derived per outlet candidate (higher candidate shrinks the supply margin and extends the runtime) instead of reusing the runtime computed for the previously applied setpoint. This removed the previous-setpoint dependence of the predicted end temperature.
- Running-HP runtime windows now shorten for lower-effort outlet candidates as well as extending for higher-effort candidates.
- Last-good thermal forecasts are cached after start-estimate adjustments, so blockade holds preserve the previously published future heating profile.
- DHW slot-0 projections now use current electrical power net of standby instead of the preceding heating power mean.
- COP-fit weight clipping now enforces the configured maximum share against the final clipped total.
- Applied-versus-computed outlet telemetry now compares against a separately persisted pre-limiter computed outlet.
- Hour anchors interpolate counters across the hour boundary (anchor coverage no longer 0); accuracy accepts a small boundary tolerance
- Phantom load spikes in the forecast during DHW/defrost blockades
- Operational-state keys (`setpoint_hold_cycles_remaining`, `last_climate_mode`, `last_active_climate_mode`, `last_target_indoor_temp`) were dropped on save, so the setpoint hold never fired
- Saturation cap is re-applied after trajectory verification correction

### Added
- **WP load forecast stabilisation** (24 new `heat_forecast_*` / `cop_*` options, new `src/heat_forecast_stabilizers.py`): windowed start power with cap, runtime limit and blend-out for the start estimate; blockade hold (DHW/defrost) that keeps the last good simulation, freezes the slab start and de-duplicates publishes; 24 h sum bound to the baseline with hysteresis and smoothing; online electrical correction factor from forecast accuracy (`forecast_accuracy.correction_factor`); COP bin width and per-bin weight cap
- Logging for WP load forecast, start estimate, forecast accuracy and the outlet stabilisation helpers (INFO for state changes, DEBUG for per-cycle details)
- **Outlet search stabilisation**: ill-conditioning guard (`OUTLET_SEARCH_MIN_SENSITIVITY`) regularises flat searches towards the learned building heating curve (`OUTLET_REFERENCE_*`); calm-conditions slew limit and hysteresis (`OUTLET_CALM_SLEW_K`, `OUTLET_HYSTERESIS_K`); sensitivity-scaled FD-Newton raise (`FD_NEWTON_MIN_SENSITIVITY`)
- **Control-quality metrics**: outlet step size, applied-vs-computed deviation and room MAE split by steady/changing target in `get_metrics()['control_quality']`

### Changed
- Outlet reference band default 4 K -> 2 K; new `OUTLET_REFERENCE_ALWAYS_ACTIVE` (default true) applies the base-curve band to every search, not only ill-conditioned ones (validated by log replay)
- `COP_MIN_HOURS_PER_BIN` default 4 -> 2; COP bins are 2 K wide; slot 0 uses a windowed power mean blended with the model rate
- Add-on version bumped to 0.3.1

## [0.3.1] - 2026-11-13

### Added
- Outlet search stabilisation: sensitivity guard with regularisation towards the learned building heating curve, demand-aware slew limit and hysteresis, sensitivity-scaled FD-Newton raise, control-quality metrics.
- WP load forecast stabilisation: windowed start power, blockade hold during DHW/defrost, 24 h sum bound to the baseline, online electrical correction factor, COP bin width and weight cap (24 new options).
- Logging for WP load forecast, start estimate, forecast accuracy and outlet stabilisation.

### Changed
- `outlet_reference_band_k` default 4 -> 2 K; new `outlet_reference_always_active` (default true).
- `cop_min_hours_per_bin` default 4 -> 2; COP bins are 2 K wide.

### Fixed
- Operational-state keys were dropped on save, so the setpoint hold never fired.
- Hour anchors interpolate counters across the hour boundary; phantom forecast load during DHW/defrost removed.

## [0.2.115] - 2026-11-12

### Added
- Optional separate remaining-runtime sensors `hp_start_estimate_heating_runtime_entity_id` / `hp_start_estimate_cooling_runtime_entity_id`; a valid value takes precedence over the start sensor's `expected_runtime_min` attribute, otherwise the attribute is used.
- Option `heat_forecast_ramp_start_from_measured` (default off) seeds the forecast ramp limiter with the measured thermal power.
- With a start-estimate sensor the trajectory search re-derives the start delay per outlet candidate (degree-minutes method); the sensor delay stays the upper bound.

### Changed
- `PRICE_COST_MAX_OVERSHOOT_K` (now 0) and `HP_POWER_MIN_SAMPLES` (now 1) default to the previous behaviour; both remain opt-in.
- The forecast sensor path uses the measured thermal power or the live controller model inside the run window instead of the baseline, which is 0 when solar gain covers the load.
- `learning_weight` returns 0 for idle cycles without a start inside the cycle and the running share otherwise; `unknown` carries no information.

### Fixed
- The start-estimate reader's circuit breaker locks again after each pause once five further errors occur.
- Candidate delay uses required supply and its configured offset; controller-model fallback remains available when near-range simulation is disabled; valid runtime sensors override invalid attributes; verification starts with the candidate-specific window.

## [0.2.114] - 2026-11-12

### Fixed
- Near-range forecast controller gate also accepts measured thermal power ≥ 0.5 kW when outlet − inlet is below `delta_t_floor`.
- `sensor.ml_feature_importance` ignores PV/fireplace/TV sources with fewer than 50 learning samples.
- `sensor.ml_heating_price_level` exposes `grid_price_level` and `effective_price_level` (cost-mode/PV adjusted) separately.
- Near-range snapshots use the applied outlet target; thermal-power readings are converted from watts to kW, start-estimate energy survives current-hour reconciliation, and zero runtime remains finite.
- Heat-pump learning excludes zero-weight records and treats missing weights as 1; cost-mode overshoot limits also govern quick-target boundaries.
- Forecast accuracy requires aligned hourly counter readings and normalizes measured energy using the configured defrost policy.
- Start-estimate guide requires manual validation before enabling consuming features.

### Added
- Dashboard category "WP Load Forecast & Start Estimate" for all forecast, COP calibration, counter, near-range and start-estimate options.
- Docs: forecast behaviour, start-estimate sensor setup and `docs/HEAT_FORECAST_OPEN_ITEMS.md` (not yet implemented items).
- Optional near-range controller snapshot for the WP load forecast (`heat_forecast_near_controller_enabled`, default off): the first hours use the live outlet setpoint with a learned power scale (EMA vs. measured thermal power) and blend into the lookahead controller.
- Forecast accuracy tracking (`src/forecast_accuracy.py`): predictions at lead 1/6/24 h are compared with measured hourly counter energy; sensor attribute `accuracy` (bias, MAE, MAPE, missed/false-start rate over 24 h and 7 d).
- COP extrapolation cap (`heat_forecast_cop_extrapolation_margin`, default 0.3) outside the calibrated temperature range; attribute `cop_extrapolated_hours`.
- Step 4a-5 (partial): with `hp_start_estimate_use_for_cost_mode` the cost-mode overshoot skip is dropped when the sensor expects no heat-pump start within four cycles. Start-time shifting and short-run protection are not implemented. Off by default.
- Step 4a-4: with `hp_start_estimate_use_for_learning` HP-channel learning skips blocked (DHW/defrost) cycles and scales the learning rate by the share of the cycle the heat pump runs. Off by default.
- Step 4a-3: with `hp_start_estimate_use_for_trajectory` the binary search and trajectory verification let the heat pump contribute only inside the sensor's start/runtime window (instead of the ΔT heuristic). Off by default; without a valid sensor unchanged.
- Step 4a-2: with `hp_start_estimate_use_for_forecast` the WP load forecast raises heating energy inside the sensor's start/runtime window; attribute `hp_start_estimate` shows source and fallback reason. Off by default.
- Optional HP start/runtime estimate sensor reader (`src/hp_start_estimate.py`, options `hp_start_estimate_*`, all off by default, diagnostic only) and the Home Assistant build guide `docs/HA_WP_START_ESTIMATE_GUIDE.md` (degree-minutes and hysteresis heat pumps, heating and cooling).
- WP load forecast: options `heat_forecast_lookahead_hours`, `heat_forecast_max_ramp_kw_per_step`, `heat_forecast_smoothing_enabled` and `heat_forecast_pv_gap_mode`.
- `price_cost_max_overshoot_k` (default 0, off) limits the cost-mode overshoot-correction skip; `hp_power_min_samples` (default 1) sets the minimum samples for the measured HP power.

### Changed
- WP load forecast simulation uses a receding-horizon controller instead of a one-step on/off decision, removing 0/8 kW chatter; 6 h block smoothing is now opt-in.
- Current-hour thermal forecast is derived from the electrical remainder (consistent COP); PV forecast gaps repeat the value from 24 h earlier.

## [0.2.113] - 2026-11-12

### Added
- Dashboard option to exclude domestic hot-water demand from the heat-pump load forecast when EOS Connect manages it; actual hot-water preparation is unaffected.

## [0.2.112] - 2026-11-10

### Added
- Added a configurable 0.7 kW household baseline to cost-aware PV demand calculations and the expected-power diagnostic sensor, preventing PV from being treated as available before the household load is covered.

### Fixed
- Corrected current-hour energy projection to cover only the remaining minutes, route active shared warm-water sensor usage to DHW, and retain recent counter anchors; DHW/standby profiles now learn from short observed counter intervals, and thermal peaks are smoothed over six-hour blocks without changing their energy totals.
- Kept post-boundary restart anchors partial without known boundary energy, bounded auxiliary-counter coverage by observed samples, allocated auxiliary energy over its measured interval, and excluded the current partial-hour slot from smoothing.

## [0.2.111] - 2026-11-10

### Fixed
- Hardened heat-forecast calibration with bounded InfluxDB history queries, Home Assistant history fallback, retry backoff, current-hour counter anchors, reset-safe COP energy pairings, and same-hour price reuse.
- Corrected Home Assistant history mapping and defrost resampling, aligned counter intervals and hourly coverage, avoided empty COP backfill success, and evaluated complete reused-price lookaheads.
- Exposed forecast calibration quality and price-source diagnostics, and migrated/recovered forecast state safely.

## [0.2.110] - 2026-11-10

### Added
- Optional hourly heat-pump load forecasting for EOS Connect, including thermal heating energy, energy-counter COP calibration, one-minute-history defrost rates and event energy, DHW/standby profiles, PV/price offsets, and fireplace scenarios.
- Direct thermal-power input option for real-time thermodynamic metrics; spread-based calculation remains the default.
- EOS Connect setup and forecast-attribute documentation.

### Changed
- Forecast and calibration run asynchronously outside the heating-control path; both remain disabled by default.

### Fixed
- Corrected forecast isolation, time alignment, energy accounting, price handling, and partial-hour simulation.

## [0.2.109] - 2026-10-30

### Added
- Abort post-defrost or post-DHW grace waiting once outlet temperature exceeds inlet temperature by more than `DELTA_T_FLOOR`, allowing normal control to resume.

### Fixed
- Prevented repeated grace-period cycles after blocking ends from rapidly rerunning online learning and corrupting thermal parameters; all online learning now also remains paused during configured defrost recovery.

## [0.2.107] - 2026-10-29

### Changed
- **FD-Newton correction no longer over-corrects**: opposite-side crossings are checked per timestep, allowing only pre-existing violations at their original steps; the log reports simulated end, min and max temperatures.

## [0.2.106] - 2026-10-29

### Changed
- **Physics Newton correction now uses the trajectory simulator**: the outlet sensitivity dT/dT_outlet is measured by a one-sided finite difference on the same simulator that produced the trajectory (slab + room dynamics), and ΔT is a least-squares fit over the whole horizon instead of a single-point step with the τ/2 floor. The analytic single-zone step remains only as fallback when no simulator is available.
- **Pump-gate sensitivity follows slab dynamics**: heating/cooling reductions use finite-difference sensitivity from the evolving trajectory rather than a fixed inlet clamp, while configured outlet bounds remain enforced; real heating and cooling trajectories cover corrections at the inlet.

## [0.2.104] - 2026-10-29

### Fixed
- Grace-period stagnation now compares absolute outlet-temperature movement during warm-up and cool-down; when stagnant, it exits grace dispatch and immediately resumes normal control instead of skipping another cycle.

## [0.2.103] - 2026-10-29

### Fixed
- Grace-period stagnation detection now compares the absolute outlet-temperature change and applies to both warm-up and cool-down waits, so rising temperatures after defrost are not mistaken for stagnation.

## [0.2.102] - 2026-10-27

### Fixed
- Disabled overshoot correction (cost-mode / forecast-mode profile options) now blocks outlet reductions when a predicted overshoot occurs, including ML/Newton paths; undershoot-only correction remains enabled

## [0.2.101] - 2026-10-27

### Added
- `price_cost_disable_overshoot_correction` option: in cost-aware mode (heating) overshoot outlet correction is skipped during cheap hours when PV fully covers the heat pump demand; undershoot is still corrected

## [0.2.100] - 2026-10-26

### Added
- **Grace stagnation add-on options**: `grace_stagnation_window_minutes` and `grace_stagnation_min_drop_k` are configurable in the dashboard under Blocking

### Fixed
- **Grace-period cool-down wait**: Stagnation checks now wait for samples spanning the full measurement window and compare against the latest sample at or before its cutoff, avoiding false aborts during cooling

## [0.2.99] - 2026-10-26

### Fixed
- Smart rounding of the outlet setpoint now evaluates against the price/forecast-adjusted target, so cost-mode offsets are no longer cancelled by rounding
- Idle wait log uses the configured `CYCLE_INTERVAL_MINUTES` instead of a hard-coded 30 min constant
- Price log line reports the effective (cost-mode aware) price level; prediction log shows the adjusted target
- Warn once when `PRICE_COST_MODE_ENABLED` is set without `ELECTRICITY_PRICE_ENABLED`
- Forecast-horizon debug log no longer reports a pre-cool horizon outside cooling pre-cool

## [0.2.98] - 2026-10-26

### Fixed
- Fixed physics calibration CLI execution and outlet-search refinement after search collapse; aligned regression tests with first-cycle learning, climate-mode restarts, and fireplace decay history.

## [0.2.97] - 2026-10-26

### Added
- **Cost-aware price mode** (`price_cost_mode_enabled`, default off): target offset derived from effective hourly prices over a look-ahead window. Effective price blends the Tibber price with the feed-in tariff (`feed_in_tariff_eur_kwh`, default 0.079 €/kWh) by the PV share of expected HP demand, so nights are not over-heated when daytime PV is cheap, while cheap nights pre-heat when the day is expensive. Pre-heat/setback band (`price_band_up_c` 0.5 / `price_band_down_c` 0.2) is configurable in the dashboard.
- Cost-aware price mode uses every available PV forecast hour within the look-ahead window (not only the 4–12 trajectory hours) and is available in the dashboard Profiles page (`price_cost_mode_enabled`, `price_band_up_c`, `price_band_down_c`); detailed cost-mode log line (grid price, PV share, effective prices, window, HP power source).
- Individual monitoring sensors for cost-aware mode: `sensor.ml_heating_price_effective`, `sensor.ml_heating_cost_offset`, `sensor.ml_heating_hp_expected_power`, `sensor.ml_heating_price_window_hours`.
- Expected HP electrical power is a rolling mean of `power_consumption` only while the HP is heating (excludes hot water, disinfection, boost heater, defrost and recovery), with a configurable fallback.

### Changed
- **Forecast-driven trajectory activation**: Mode now starts when the 1h electrical PV forecast (`pv_forecast[0]`) is at or above `PV_TRAJ_THRESHOLD_W` instead of current PV; the night stop (current PV below `PV_TRAJ_ZERO_W`) is unchanged.

### Fixed
- Cost-aware target setbacks are no longer overridden by the forecast-trajectory heating boost, and PV forecast hours are aligned with tariff clock hours.

### Deprecated
- `PV_TRAJ_FORECAST_RESCUE_ENABLED` and `PV_TRAJ_RESCUE_MIN_HOURS` no longer have any effect.

## [0.2.96] - 2026-10-18

### Added
- Added scalar and outdoor-temperature OE modes selectable in add-on dashboard settings. Heating and cooling scalar baselines and calibrated support-point curves are stored independently in their respective unified thermal state files; both curves are calibrated during every matching physics calibration.
- Added per-mode OE model, scalar, and compact curve support-point attributes to the Home Assistant learning sensor, plus dashboard visibility for the selected model, active climate mode, and calibration sample coverage.
- Added bounded, locally weighted online learning corrections for the OE curve. Predictions interpolate support points by outdoor temperature when using the temperature-based equilibrium path.

### Fixed
- Heating calibration now derives `delta_t_floor` from measured supply-return ΔT, rejects negative or sub-threshold heat output, and excludes active/recent defrost and recovery samples from heating slab and heat-source calibration.
- Online heat-pump parameter learning now skips active defrost and the configured post-defrost recovery interval.
- Heating OE curve calibration now uses HP-only periods, scalar optimization ignores persisted curves, cooling curves retain cooling-specific bounds, and channel-owned curve updates persist with defrost-aware learning context.

## [0.2.93] - 2026-10-13

### Fixed
- PV post-off decay window now uses the solar surface time constant (`solar_decay_tau_hours` × `PV_ROOM_DECAY_MULTIPLIER`, default 3.0 → ~3 h) instead of the building `thermal_time_constant` (~8 h), so the heat pump is no longer frozen until deep into the night.
- `SolarChannel` computes daytime and PV-decay parameter gradients from only their matching records, preventing records retained across phase transitions from contaminating solar learning.
- AI code review now uses the supported OpenAI API with the concrete `gpt-4.1` default; missing credentials or API failures fail the workflow instead of silently skipping the review.

### Changed
- AI code review requires the `OPENAI_API_KEY` repository secret; `AI_REVIEW_MODEL` can override the default model.
- `PV_ROOM_DECAY_MULTIPLIER` is now a multiplier of `solar_decay_tau_hours` (default 2.0 → 3.0); docs, config and translations updated.

## [0.2.92] - 2026-10-12

### Fixed
- Constrain heating and cooling outlet-search bounds to within 1°C of the inlet on the heat-pump shutdown side, and safely skip searches when no natural-range intersection exists.
- Pass current inlet readings through every outlet-search path, clamp failed-search fallbacks to active bounds, and preserve those bounds after bisection.

## [0.2.91] - 2026-10-11

### Changed
- **Fireplace channel learning**: `fp_heat_output_kw` lower bound raised from 0.5 to 1.5 kW, the error-gradient step is amplified for the fireplace channel, and the living room vs. other rooms temperature differential now drives `fp_heat_output_kw` directly during fireplace sessions so it no longer stalls at the lower bound.
- Lower the fireplace room-differential learning threshold from 1.0 K to 0.5 K so learning can respond earlier during a session.

### Fixed
- Reset fireplace learning history when the sensor turns off, preventing differential learning from combining separate fireplace sessions.
- Report the fireplace channel's effective learning rate in persisted parameter-update telemetry.

## [0.2.90] - 2026-10-11

### Fixed
- Forecast-mode overshoot suppression no longer blocks correction when the predicted trajectory undershoots the indoor target

## [Unreleased]

### Fixed
- Forecast-mode overshoot suppression no longer blocks correction when the predicted trajectory undershoots the indoor target

## [0.2.89] - 2026-10-07

### Changed
- Removed maximum water-flow as a criterion for the HVAC-off balance reference; it now relies on the absolute estimated thermal power threshold

### Fixed
- Continue calculating and updating the mode-specific outlet target after climate mode turns idle, until heat-pump operation stops
- Rebuild idle features with the heating target and mode before saving after a cooling shutdown

## [0.2.88] - 2026-10-06

### Added
- Building-curve balance outdoor temperatures are published in every route (heating, cooling, idle, blocking, grace) from a persisted rolling window of samples. Two values are always exported: `*_balance_outdoor_temp_modelled` (time-weighted PV/fireplace/TV gains with each mode's own model weights; HP heat never enters it) and `*_balance_outdoor_temp_measured` (energy balance `G = HLC·(Ti−To) + dU/dt − P`, including measured heat-pump energy and room plus slab storage, so daytime preheating cancels against the night). Status is `provisional` from the minimum coverage and `full` from about 90 % of the window; gaps lower coverage instead of clearing the window.
- Measured thermal power is signed: defrost and cooling (return > flow) draw energy from the slab. DHW, disinfection and boost-heater intervals assume a diverter valve (floor power 0, last return temperature held) or can be excluded.
- Shared thermal capacities in `src/building_capacity.py`: room `tau·(OE+HLC)` and slab `flow·cp·tau_slab` from the model, manual values, or an experimental learned slab capacity (regression of slab storage rate on return-temperature change, falls back to the model).
- Dashboard group "[Balance] Building Curve & Balance Point" with settings for the method (`modelled`, `measured`, `measured_with_fallback`), window length, minimum and full coverage, maximum sample gap, storage, capacity source and manual values, DHW behaviour and the HVAC-off reference thresholds, each with English and German tooltips.

### Changed
- `*_balance_outdoor_temp`, `*_balance_gain_kw` and `*_balance_estimate_status` follow the configured method (default `measured_with_fallback`, attribute `*_balance_method_used`). The previous stable HVAC-off estimate and its thresholds moved to `*_balance_hvac_off_*` attributes and settings.
- The target-hold replay now uses the model-consistent room capacity `tau·(OE+HLC)` when the outlet effectiveness is available; previously it used `HLC·tau`, about ten times too small for this model structure. Replay results change accordingly.
- The modelled external-gain helper moved from the dashboard replay into `src/building_gain_window.py` and is shared.

## [0.2.87] - 2026-10-05

### Added
- Experimental read-only dashboard replay estimates historical thermal and electrical energy needed to follow recorded indoor targets, including external gains and effective thermal storage.

### Changed
- Heating physics calibration now honors the stability threshold and minimum duration configured in Home Assistant add-on options.
- Idle cycles publish the complete calculated feature set without running active setpoint controls or disturbing HVAC-off balance sampling.

### Fixed
- Target-hold replay now excludes samples at the effective range end, accepts `auto` climate history as heating, and validates fallback COP against the supported range.
- Target-hold replay now selects each climate mode's thermal time constant before calculating interval decay, uses valid model heat-source defaults when weights are absent, and keeps its COP input bounds consistent with measured-COP validation.
- Dashboard history replay now uses shared timestamp parsing, reports state-file read failures, and resums only selected-period energy after excluding the warm-up tail.
- Replay and dashboard now share a single history sampling interval, reject numerically unresolved intervals before simulation, and report missing heating parameters accurately.
- Dashboard requires a complete date range and rejects future or overlong replay requests before fetching history.
- Shared climate-mode aliases and extracted history validation, mode-parameter resolution, gain calculation, and selected-range aggregation into focused helpers; unexpected UI failures are logged without exposing raw exception details.

## [0.2.86] - 2026-10-05

### Changed
- Building-curve sensors now report a per-mode outdoor balance temperature estimated from stable HVAC-off observations, including sampling assumptions and acceptance thresholds. An HVAC-active/unstable observation or gap over 60 minutes clears that mode's sample window. The no-gains zero-load temperature remains available under an explicitly named attribute; the empirical estimate stays unavailable until enough low-variance samples are collected.
- Correct thermal-parameter unit descriptions and align channel clamps with configured fireplace-output, fireplace-decay, and slab-time-constant bounds. A low legacy fireplace heat weight is no longer promoted to the minimum channel startup output. Missing outdoor temperature now suppresses curve-state publication instead of substituting 0°C.

### Fixed
- Reject balance-estimate samples when hydronic sensor or indoor-history data is unavailable, persist the last active mode for idle sampling, and apply cooling-specific thermal-channel bounds.

## [0.2.85] - 2026-10-03

### Added
- **Building curve sensors**: `sensor.ml_heating_base_outlet_curve` (base outlet temperature without external heat sources) and `sensor.ml_heating_building_curve_kw` (HLC × ΔT building load) with heating (-20..20 °C) and cooling (10..40 °C) curves, raw unclamped values, polynomial coefficients (degree 1-4) and all learned parameters as attributes. New options `building_curve_enabled` and `building_curve_poly_degree`.

### Fixed
- Building curve publication now retries failed Home Assistant writes, uses heating and cooling model parameters independently, and runs while the system is idle.

## [0.2.84] - 2026-09-27

### Fixed
- Cooling pre-cool now applies the configured target offset whenever pre-cool is active, including reactive triggers where room temperature is already above the cooling target.
- Added regression coverage to ensure active pre-cooling reduces the cooling target in room-above-target scenarios.

## [0.2.83] - 2026-09-25

### Added
- Binary-search objective settings for outlet optimisation: `trajectory_search_error_mode` / `TRAJECTORY_SEARCH_ERROR_MODE` and `trajectory_search_early_steps` / `TRAJECTORY_SEARCH_EARLY_STEPS`, exposed in add-on options and dashboard settings.

### Changed
- Outlet optimisation now supports objective-mode selection between legacy horizon-end error and combined early-step comfort + horizon-end error, including configurable early-step window size.

### Fixed
- Binary search no longer returns collapsed-range midpoints in non-monotonic/discontinuous cases; it now keeps best sampled candidate and runs local refinement around the minimum sampled error.
- Binary search midpoint evaluation failures now stop the bisection loop and fall back to the best-so-far sampled candidate instead of immediately discarding a valid endpoint-derived result.
- Resolved PR merge conflicts against `main` in changelog/version files while preserving unreleased outlet-search objective changes and add-on release history continuity.

## [0.2.82] - 2026-09-25

### Added
- Outlet-search objective settings: `trajectory_search_error_mode` and `trajectory_search_early_steps` (dashboard configurable).

### Changed
- Outlet optimisation now supports both legacy horizon-end error and combined early-step comfort + horizon-end objective modes.

### Fixed
- Binary search now keeps the best sampled candidate and performs local refinement for non-monotonic/discontinuous trajectory responses instead of collapsing to a poor midpoint.

## [0.2.81] - 2026-09-24

### Added
- Forecast-trajectory heating target offset setting (`pv_traj_heating_target_offset` / `PV_TRAJ_HEATING_TARGET_OFFSET`) for heating-mode target lifting while forecast-driven trajectory scaling is active.

### Changed
- Heating forecast-trajectory control now applies its own dedicated target offset during both direct-PV and rescue-driven activation, and replaces the standard PV surplus cheap offset while forecast mode is active.

### Fixed
- Forecast-trajectory price suppression, target-offset activation, and overshoot-correction skip logic now share the same resolved forecast-trajectory state instead of separate proxy checks.
- `compute_forecast_driven_trajectory_steps()` now preserves its forecast-specific behavior when `PV_TRAJ_FORECAST_MODE_ENABLED` is false, and forecast-rescue docstrings now correctly reference `PV_TRAJ_RESCUE_MIN_HOURS`.

## [0.2.80] - 2026-09-02

### Fixed
- **Review-thread follow-ups**: `check_and_resolve_climate_mode()` now derives `heating_active` from the raw climate mode to avoid redundant Home Assistant reads and only invokes the HA state-check side effect in the explicit `off` case; the warm-restart sentinel is also cleared when a fresh wrapper starts in the same mode as a stale sentinel left from a prior restart.
- **Warm restart on climate mode change**: `check_and_resolve_climate_mode()` now detects every genuine mode transition (heat↔idle, cool↔idle, heat↔cool) using an in-memory previous-raw-mode comparison instead of relying on the newly-selected state manager's own persisted `last_climate_mode` (which self-matched the current mode and silently defeated the restart after the first transition) and instead of only checking transitions that swapped the heating/cooling state-manager object (which structurally skipped idle transitions).

## [0.2.79] - 2026-08-23

### Added
- **Mode Profiles Dashboard Page**: New "Profiles" section in the dashboard sidebar gives full visibility and editing of `heating_profile` and `cooling_profile` option blocks. Each of the 14 profileable settings (10 bool flags + 2 float + 2 int) can be individually enabled or suppressed via an "Override" checkbox — un-ticking a key removes it from the profile so the add-on falls back to the flat top-level value.

### Fixed
- `settings_service._sanitize_options` now uses all config.yaml option keys (including profile keys) as the allowed set, so `heating_profile` / `cooling_profile` dicts are correctly preserved when saving options via `update_addon_options`.
- `load_local_options` and `fetch_addon_options` now seed profile defaults from `config.yaml` so profile values returned from the Supervisor API are merged correctly.

## [0.2.78] - 2026-08-23

### Fixed
- `config_schema._parse_schema` crashes with `TypeError: unhashable type: 'dict'` when a `config.yaml` schema entry is a nested dict (e.g. `heating_profile`, `cooling_profile`); those fields are now silently skipped so the Settings page loads without error.

## [0.2.77] - 2026-08-23

### Fixed
- Dashboard sidebar directory status no longer crashes when a `/data/*` path exists but cannot be listed; unreadable paths now render as warnings.

## [0.2.76] - 2026-08-23

### Fixed
- **Dashboard startup crash**: Moved `st.set_page_config()` to module level in `dashboard/app.py` so it always runs before any other Streamlit command, preventing `StreamlitAPIException` when component imports fail (`st.error()`/`st.stop()` were being called before `set_page_config()`).

## [0.2.75] - 2026-08-23

### Added
- **Warm Restart on Climate Mode Change**: When the HVAC climate entity switches modes (e.g. `heat` → `cool` or `cool` → `heat`), the addon performs a clean `sys.exit(0)` so supervisord restarts the process with the correct mode profile applied from the first cycle. A sentinel file (`/data/config/warm_restart_mode_sentinel`) prevents restart loops.
- **Mode Profiles (`src/mode_profiles.py`)**: New module providing `apply_profile(climate_mode)` which reads `heating_profile` / `cooling_profile` blocks from `options.json` and overlays them onto config module globals at process startup. Eligible settings include all price-optimization, PV-trajectory, solar-correction, overshoot-detection, and pre-cool feature flags plus their numeric tuning knobs.
- **Addon config profile blocks**: `heating_profile` and `cooling_profile` nested option groups in `ml_heating_underfloor/config.yaml` allow users to configure independent feature sets for each HVAC mode via the HA addon UI.

### Changed
- Mode profile application now runs inside `initialize_loop_state()` before mode-dependent runtime component initialization, so profile values (including `PRE_COOL_ENABLED`) are effective from process startup.

### Fixed
- Warm-restart sentinel read errors now disable restart for that cycle to prevent repeated `sys.exit(0)` loops when sentinel access fails.
- Updated `mode_profiles` documentation to match behavior: unknown/non-profileable profile keys are logged at DEBUG level and skipped.
- Added regression coverage for warm-restart transition/sentinel edge cases and `mode_profiles` key coercion/path precedence behavior.

## [0.2.74] - 2026-08-18

### Fixed
- Hardened cooling pre-cool logic by shifting predictive offsets from the configured cooling target instead of the current room temperature, with minimum-target clamping.
- Added passive pre-cool plausibility and shadow-disagreement guards to suppress implausible overheating spikes from the trajectory path.
- Capped passive pre-cool solar contribution and added regression coverage for forecast anchoring and the reported 26.3°C cooling scenario.
- Clamped fallback pre-cool target offsets to `PRE_COOL_MAX_OFFSET_K` so fixed offsets cannot exceed the configured maximum drop.

## [0.2.73] - 2026-08-18

### Fixed
- Cooling ML calibration now resolves its target from the current Home Assistant cooling target entity before falling back to clamp-based defaults, preventing inflated thresholds such as 25.0°C during training.
- Cooling ML calibration now guards against single-class datasets and adjusts temporal train/validation splits so rare positive labels remain in the training set instead of crashing LightGBM.
- Cooling-mode runtime feature building now fetches live forecast features through the full pre-cooling horizon and preserves shorter forecast arrays by padding them instead of replacing them with current outdoor temperature.

## [0.2.72] - 2026-06-27

### Added
- Replay fast-path support in thermal feedback updates via `skip_trajectory_recompute` to avoid duplicate trajectory calculations when callers already provide trajectory-based predictions.
- Deferred persistence controls in `ThermalEquilibriumModel` (`begin_deferred_persistence`, `flush_deferred_persistence`, `end_deferred_persistence`) to keep replay updates in memory and persist once at the end.

### Changed
- Optimized notebook replay engine in `18_online_replay_calibration.ipynb` with vectorized forecast precomputation (`np.column_stack`) and precomputed PV scalar extraction.
- Replay loop now passes `skip_trajectory_recompute=True` to preserve production learning semantics while reducing per-cycle math overhead.
- Replay model creation now resolves final state destination by climate mode: heating writes to `UNIFIED_STATE_FILE` and cooling writes to `UNIFIED_STATE_FILE_COOLING`.
- Online replay now defers channel-state writes during cycle loop and performs a single final flush to unified state file at run end.

### Fixed
- **Cooling ML calibration physics features bug**: Trajectory-derived physics features (traj_predicted_error, traj_convergence_rate, etc.) now use actively-learned heat pump channel parameters (η, U, τ) from cooling thermal state instead of stale heating-mode parameters. Ensures ML training features reflect actual system behavior during cooling periods. Raises `RuntimeError` if cooling heat pump channel not initialized, forcing correct initialization order.
- **Cooling correction ML calibration S_H parameters bug**: Sensible heat (S_H) computation in cooling correction model now loads all three parameters (outlet_effectiveness, heat_loss_coefficient, thermal_time_constant) from cooling heat pump channel instead of heating state. Eliminates silent fallback to config defaults. Validates parameter types and ranges with specific error guidance.
- **Heating correction ML calibration channel-precedence mismatch**: S_H parameter loading now always prioritizes `heat_source_channels.heat_pump.parameters` when available (independent of channel history count) and refreshes unified state before reading. Prevents unintended fallback to computed baseline parameters when valid heat-pump channel parameters exist.

## [0.2.71] - 2026-06-05

### Fixed
- **CRITICAL: Residualized label reconstruction sign error** (`src/heating_correction_ml_model.py`, `src/cooling_correction_ml_model.py`) — Formula used `delta - indoor_margin/S_H` (wrong) instead of `delta + indoor_margin/S_H` (correct). This caused the ML correction to raise outlet temp during overshoot instead of lowering it. Derived from NB08's `indoor_margin = indoor - target` convention being copied into production where `indoor_margin = target - indoor`.
- **CRITICAL: Cooling calibration data pipeline broken** (`src/cooling_correction_ml_calibration.py`) — Three compounding bugs: (1) missing `purpose="cooling"` in `fetch_historical_data_for_calibration()` call; (2) wrong config attribute names (e.g., `INDOOR_TEMP_ENTITY` instead of `INDOOR_TEMP_ENTITY_ID`); (3) column renaming tried to match full entity IDs against short DataFrame column names. Now mirrors the working heating calibration pattern.

### Added
- **NB17: Label Strategy Comparison** (`notebooks/analysis/17_label_comparison.ipynb`) — Head-to-head comparison of original label `-(T_future - T_target)/S_H` vs residualized `-(T_future - T_current)/S_H` with correct math. Results: residualized wins with 8.2% lower holdout MAE (0.1625 vs 0.1770), higher R² (0.8244 vs 0.8092), and 4.1% lower CV MAE. Decision: keep residualized label with sign fix.

## [0.2.70] - 2026-06-04

### Fixed
- **CRITICAL: Residualized label reconstruction sign error** (`src/heating_correction_ml_model.py`, `src/cooling_correction_ml_model.py`) — Formula used `delta - indoor_margin/S_H` (wrong) instead of `delta + indoor_margin/S_H` (correct). This caused the ML correction to raise outlet temp during overshoot instead of lowering it. Derived from NB08's `indoor_margin = indoor - target` convention being copied into production where `indoor_margin = target - indoor`.
- **CRITICAL: Cooling calibration data pipeline broken** (`src/cooling_correction_ml_calibration.py`) — Three compounding bugs: (1) missing `purpose="cooling"` in `fetch_historical_data_for_calibration()` call; (2) wrong config attribute names (e.g., `INDOOR_TEMP_ENTITY` instead of `INDOOR_TEMP_ENTITY_ID`); (3) column renaming tried to match full entity IDs against short DataFrame column names. Now mirrors the working heating calibration pattern.

### Added
- **NB17: Label Strategy Comparison** (`notebooks/analysis/17_label_comparison.ipynb`) — Head-to-head comparison of original label `-(T_future - T_target)/S_H` vs residualized `-(T_future - T_current)/S_H` with correct math. Results: residualized wins with 8.2% lower holdout MAE (0.1625 vs 0.1770), higher R² (0.8244 vs 0.8092), and 4.1% lower CV MAE. Decision: keep residualized label with sign fix.

## [0.2.69] - 2026-06-04

### Fixed
- **CRITICAL: Residualized label reconstruction sign error** (`src/heating_correction_ml_model.py`, `src/cooling_correction_ml_model.py`) — Formula used `delta - indoor_margin/S_H` (wrong) instead of `delta + indoor_margin/S_H` (correct). This caused the ML correction to raise outlet temp during overshoot instead of lowering it. Derived from NB08's `indoor_margin = indoor - target` convention being copied into production where `indoor_margin = target - indoor`.
- **CRITICAL: Cooling calibration data pipeline broken** (`src/cooling_correction_ml_calibration.py`) — Three compounding bugs: (1) missing `purpose="cooling"` in `fetch_historical_data_for_calibration()` call; (2) wrong config attribute names (e.g., `INDOOR_TEMP_ENTITY` instead of `INDOOR_TEMP_ENTITY_ID`); (3) column renaming tried to match full entity IDs against short DataFrame column names. Now mirrors the working heating calibration pattern.

### Added
- **NB17: Label Strategy Comparison** (`notebooks/analysis/17_label_comparison.ipynb`) — Head-to-head comparison of original label `-(T_future - T_target)/S_H` vs residualized `-(T_future - T_current)/S_H` with correct math. Results: residualized wins with 8.2% lower holdout MAE (0.1625 vs 0.1770), higher R² (0.8244 vs 0.8092), and 4.1% lower CV MAE. Decision: keep residualized label with sign fix.

## [0.2.67] - 2026-06-03

### Added
- **Cooling ML correction pipeline** — Full production cooling ML correction with calibration (`src/cooling_correction_ml_calibration.py`), inference model (`src/cooling_correction_ml_model.py`), main.py CLI/flag integration, model_wrapper dispatch, dashboard button, config.yaml, and translations
- **Residualized label architecture for heating ML** — Changed label from `-(T_future - T_target)/S_H` to `-(T_future - T_current)/S_H` with reconstruction `delta = delta - indoor_margin/S_H` at inference time
- **Forward-looking outlier filtering** — 4 filters (fireplace, window-open, PV spikes, extreme label) applied after label computation in both heating and cooling calibration
- **5 NB08-derived features** — `cumulative_Q_wp_4h`, `indoor_accel`, `AT_forecast_trend`, `pv_cumulative_4h`, `thermal_momentum` added to both heating and cooling ML pipelines
- **Cooling ML config parameters** — Full `COOLING_ML_CORRECTION_*` config block in `src/config.py` with `COOLING_CORRECTION_MODE` (default "physics")
- **Dashboard cooling ML calibration** — "Calibrate ML Cooling Correction" button, settings group, schema entries
- **Test coverage for new features** — `test_cooling_correction_ml_calibration.py`, `test_cooling_correction_ml_model.py`, `test_heating_ml_nb08_features.py` (69 new tests)

### Changed
- **Heating ML calibration** (`src/heating_correction_ml_calibration.py`) — Residualized label, forward-looking outlier filtering, 5 new features, removed `indoor_temp`/`living_room_temp` from features
- **Heating ML model** (`src/heating_correction_ml_model.py`) — Residualized reconstruction in predict(), new feature extractors, `label_type`/`s_h` metadata support
- **Model wrapper** (`src/model_wrapper.py`) — Cooling mode checks `COOLING_CORRECTION_MODE` for "ml" routing to `_calculate_cooling_ml_correction()`

### Fixed
- **Deprecated `.fillna(method="ffill")`** (`src/heating_correction_ml_calibration.py`) — Replaced with `.ffill()` for pandas 2.0+ compatibility
- **Extreme label filter dead code** (both calibration files) — Labels were clipped to ±5.0 before filtering for >8.0 (unreachable); changed filter threshold to >5.0 and moved clipping after filter
- **`COOLING_OUTLET_EFFECTIVENESS` missing from config** (`src/config.py`) — Added env-var-backed config parameter (default 0.20) so it can be overridden without code changes
- **S_H degenerate fallback** (both calibration files) — Added secondary guard: abort calibration if S_H < 0.01 even after fallback to defaults
- **Silent residualized skip** (both ML models) — Added warning log when `label_type="residualized"` but S_H ≤ 0.05 causes reconstruction to be skipped
- **Outlier filter data loss** (both calibration files) — Added early abort if outlier filters reduce dataset below 100 rows

### Added
- **NB09: Cooling ML Correction — Regression Model** (`notebooks/analysis/09_cooling_ml_correction.ipynb`) — First cooling-mode overshoot/undershoot correction model using same residualized label architecture as heating NB08. Computes regression label from binary cooling CSV: `label = -(T_future - T_target) / S_H_cooling` with S_H=0.3508. Key results: adj MAE=0.2510, R²=0.9621; recon R²=0.8530; 5-fold CV: R²=0.9654±0.014 (matches heating R²=0.9653). MAE ~2x heating (0.277 vs 0.133) due to lower S_H amplifying label magnitudes, but R² parity confirms comparable model quality. 63 features (pruning unable to drop any without >0.5% MAE regression). Optuna worse than defaults (kept pre-tuning model). Residual diagnostics show slight positive bias at high PV (>8kW) — solar gain signal not fully captured.
- **NB16: Constrained Cooling OE Calibration** (`notebooks/analysis/16_constrained_cooling_oe_calibration.ipynb`) — Calibrates OE_cooling from `cooling_training_data.csv.gz` with HLC and τ locked from heating calibration. Key results: OE_cooling≈0.20 (was 0.953, 5x too high); RMSE drops from 3.06°C (production) to 2.62°C; dual-HLC (HLC_on=0.158, HLC_off=0.032) gives additional 9.7% improvement; +2°C bias at moderate outdoor temps from unmodeled solar/internal gains, near-zero bias at AT≥28°C.

### Changed
- **Constrained cooling calibration** (`src/physics_calibration_cooling.py`) — HLC and τ are now locked from heating calibration (building/slab physics are mode-invariant). OE estimation replaced naive algebraic inversion with scipy.optimize RMSE minimisation on non-saturated cooling data. This prevents the confounded HLC/OE/τ drift that caused OE=0.953 and τ=41h in online learning.
- **Cooling parameter defaults** (`src/thermal_config.py`) — `outlet_effectiveness` default 0.90→0.20 (calibrated), `thermal_time_constant` default 3.0→4.8h (same slab), OE lower bound 0.3→0.05.
- **Test updated** (`tests/unit/test_physics_calibration_cooling.py`) — `test_tau_uses_actual_outlet_when_target_outlet_missing` → `test_tau_locked_from_heating_state` to match new constrained calibration behavior.

### Added
- **NB15 Phase D-bis: Bias-corrected cross-mode analysis** — Subtracts mode-specific a0 bias (heating=-2.098°C, cooling=+0.700°C) from residuals and re-evaluates all 5 correction methods. Key result: cross-mode RMSE drops from 2.58→1.42 (45-53% improvement across all methods), closing the gap to same-mode performance (1.42 vs 1.43). This validates the "shared LUT + per-mode offset" approach — a single solar correction LUT works for both modes once the equilibrium bias is removed. Elev×Az LUT achieves best cross-mode RMSE (1.418) — even slightly better than same-mode heating (1.432).
- **NB15: Solar Weight — Heating Training Data + Cross-Dataset Comparison** (`notebooks/analysis/15_solar_weight_heating_data_comparison.ipynb`) — Repeats NB14 analysis on heating_training_data.csv.gz (85k rows, AT<18°C). Key findings: (1) Heating training data confirms NB14: solar_w near-zero in heating mode (bias=-2.05°C), positive in cooling/passive (w_pv=0.000013-0.000019); (2) Cooling/passive subset from heating data gives even smaller weights than NB14's cooling data (0.000013 vs 0.000062) — colder outdoor temps reduce solar gain visibility; (3) West windows at low elevation again dominant (0.00496 vs 0.00085 South); (4) Cross-dataset calibration shows models don't transfer well between modes (RMSE 3.14 vs 1.43 same-mode); (5) Elev×Az LUT best for in-mode correction, single weight best for cross-mode. Implementation plan: 4 priorities from lock-solar-learning to joint recalibration. 5/6 consistency checks passed.
- **NB14: Solar Weight Calibration in Heating Mode** (`notebooks/analysis/14_solar_weight_heating_calibration.ipynb`) — Investigates pv_heat_weight oscillation (0.0003↔0.003) root cause. Key findings: (1) Solar weight is undetectable in heating mode — locked HLC/OE create -2°C equilibrium bias that masks solar signal; (2) Cooling/passive mode calibration gives w_pv=0.000062 kW/W (27x smaller than production 0.001659); (3) GHI weight drops monotonically with sun elevation (0.0099 at 5-15° → 0.0012 at 55-65°) matching Fresnel window transmission theory; (4) West windows at low elevation show 20x higher weight than South (afternoon sun horizontal penetration); (5) Hour-of-day LUT is best correction method (RMSE -0.34 vs single weight); (6) Open Meteo forecast API confirmed available for PV_forecast replacement. 6/6 consistency checks passed.
- **NB13: Physics-Based Solar Model Calibration** (`notebooks/analysis/13_physics_solar_calibration.ipynb`) — Tests whether a physics-based solar model (Erbs GHI→DNI/DHI decomposition, Kasten cloud model, Open Meteo direct DNI/DHI, astral sun positions, directional S/E/W gains, EMA thermal battery) closes the dual-HLC gap. Key results: physics solar improves RMSE by only 0.0045°C (1.3%); dual-HLC gap persists (0.022°C vs 0.021°C); HLC_on/HLC_off = 2.5x confirmed as real physical effect, not solar artifact. EMA smoothing is detrimental. Best model: erbs_total_raw (RMSE=0.332°C). Critical bug found and fixed: dt_h must be 5min (not 30min) for 5-minute training data.

### Changed
- **Phase 2 prompt updated with night-filtered HLC calibration** (`prompts/plan-cooling-calibration-nb10.prompt.md`) — Night-filtered dual-HLC calibration (HLC_on=0.327, HLC_off=0.005, ratio=65.4x) confirms dual-HLC is physical, not Beschattung artifact. HLC_off lower bound kept at 0.005. Beschattung reduces apparent heat exchange by 46% but building is genuinely well-insulated when HP fan off.

### Added
- **NB12 Section F: HLC/Beschattung Analysis** — 4 cells added to NB12 for HP-off drift analysis, visualization, night-filtered re-calibration, and interpretation. Night slope=-0.003139, Day+PV=-0.001706.
- **Analysis scripts** (`scripts/section_f_analysis.py`, `scripts/analyze_hlc_dual.py`, `scripts/analyze_hlc_beschattung.py`, `scripts/analyze_hlc_full.py`) — Standalone HLC analysis scripts for faster iteration than notebook kernel.
- **Notebook 12: Solar Parameter Replacement Analysis** (`notebooks/analysis/12_solar_parameter_replacement.ipynb`) — Determines which Open Meteo radiation variable best replaces PV_Generate/pv_forecast for cooling-mode calibration, thermal model, and ML classifier. Key results: GHI wins for thermal calibration (RMSE=0.476 vs PV=0.528); GTI has highest PV correlation (r=0.700); GHI forecast outperforms PV forecast at 1-4h horizons; PV still best for ML classifier (AUC=0.945 vs GHI=0.931). Weight conversion: ghi_weight=0.004144 kW/(W/m²), proposed bounds [0.0008, 0.040].
- **Prompt: Cooling Calibration Plan** (`prompts/plan-cooling-calibration-nb10.prompt.md`) — Implementation plan for dual-HLC, OE bounds, τ cap, and PV weight changes based on NB10 findings.
- **Prompt: Pre-Cooling Adaptation Plan** (`prompts/plan-precooling-nb11.prompt.md`) — Implementation plan for LGBM threshold, trajectory margin, RECOVERY gate, and shadow-mode based on NB11 findings.
- **Notebook 10: Cooling Thermal Calibration** (`notebooks/analysis/10_cooling_thermal_calibration.ipynb`) — Offline HLC/OE/τ calibration using `cooling_training_data.csv.gz`. Key findings: dual-HLC (HP-ON=0.146 vs HP-OFF=0.016) improves RMSE by 85.8%; cooling OE=0.19 is 4.4x lower than heating; online τ=41h inflated, scipy finds 8h.
- **Open Meteo solar radiation integration** in Notebook 10 — Fetches GHI, DNI, direct, diffuse radiation from archive API (9,504 hourly records, May 2025–May 2026). SSL bypass via `verify=False` for corporate proxy. Feature ablation: GHI (RMSE=0.751°C) slightly outperforms PV (RMSE=0.755°C); GHI correlates r=0.419 with indoor_trend vs PV's r=0.387.
- **Notebook 11: Cooling Cycle Analysis** (`notebooks/analysis/11_cooling_cycle_analysis.ipynb`) — Cycle-by-cycle analysis of 157 cooling cycles from 3 production logs. LGBM pre-cool is bimodal (std=0.23) but always triggers (min=0.417 > thr=0.345); trajectory discriminates (12% rejection); prediction MAE=0.036°C; Newton correction median=-0.9°C.
- Generator scripts for reproducible notebook creation (`scripts/create_notebook_10.py`, `scripts/create_notebook_11.py`, `scripts/create_notebook_12.py`)

## [0.2.65] - 2026-06-01

### Fixed
- Cooling physics calibration now aliases the fetched actual outlet column to the target-outlet name before estimating `tau_cooling`, so the cooling τ fit no longer falls back just because the reduced cooling history fetch omits the target-outlet series.
- Add-on config export and dashboard translations now include `cooling_physics_min_outdoor_rolling_24h_c`, making the warm-season rolling-outdoor filter configurable in `config.yaml`.

## [0.2.64] - 2026-05-30

### Fixed
- **Dual-output `classifier_gate` logic bug**: `not self._reg_model` was always `False` inside the dual-output branch, reducing `classifier_gate` to requiring both models to agree; now correctly uses classifier risk alone as the gate
- **`_no_risk_result` missing new keys**: Added `predicted_delta`, `predicted_max_temp`, `reg_risk` to early-exit result dict so callers never get `KeyError`
- **`proba_cal_full` NameError**: Variable was only assigned inside `if use_calibrated:` block but referenced unconditionally in Phase 6 diagnostics; initialised to `None` before the branch
- **`_offset` unbound risk**: Initialised `_offset = 0.0` before conditional assignment in `step_pre_cooling()` to prevent potential `NameError`
- **Invalid dual-output strategy**: Added `ValueError` for unrecognised `PRE_COOL_DUAL_OUTPUT_STRATEGY` values (was silently defaulting to `classifier_gate`)

### Added
- **Dual-output cooling ML**: LGBMRegressor trained alongside classifier on `delta_indoor_8h` target; regression model saved as `cooling_ml_regressor.joblib` with threshold, MAE, AUC in metadata
- **Regression inference in CoolingMLModel**: `predict_overheating_risk()` now returns `predicted_delta`, `predicted_max_temp`, and `reg_risk` alongside classifier probability
- **Proportional pre-cooling intensity**: Offset scaled by predicted overshoot magnitude (`clip(overshoot × 0.7, 0.2K, 1.0K)`) instead of fixed 0.5K; controlled by `PRE_COOL_PROPORTIONAL` config
- **Dual-output strategy selector**: HA dropdown `pre_cool_dual_output_strategy` with `classifier_gate` (conservative, default) and `either_triggers` (aggressive) modes
- **Calibration diagnostics**: Isotonic threshold shift logging with large-shift warning; F1/precision/recall/predicted-pos-rate summary after threshold optimization
- **Config options**: `PRE_COOL_PROPORTIONAL`, `PRE_COOL_MIN_OFFSET_K`, `PRE_COOL_MAX_OFFSET_K`, `PRE_COOL_OVERSHOOT_GAIN`, `PRE_COOL_DUAL_OUTPUT_STRATEGY`, `COOLING_ML_REGRESSOR_PATH`
- **HA translations**: Tooltips for dual-output strategy and proportional intensity settings
- **Notebook 09_: R² improvement investigation (Section 4b)**: Applied techniques from heating notebooks 07_/08_ to cooling regression — variance analysis, outlier filtering, feature engineering, label choice comparison (delta vs max_indoor_8h)
- **Regression threshold optimizer**: `_optimise_regression_threshold()` helper for F1-optimal temperature threshold on regression predictions

### Changed
- **Cooling ML inference**: Uses `pd.DataFrame` instead of `np.array` for `predict_proba()` — fixes sklearn feature-name warnings in HA_LOG
- **Cooling ML calibration**: Trains with DataFrames (preserves feature names in saved model) instead of `.values.astype(float)` numpy arrays
- **Pre-cooling offset**: Now includes `[proportional]`/`[fixed]` tag and offset value in log messages
- **Pre-cooling state persistence**: Adds `pre_cool_offset_k` and `pre_cool_predicted_max` to operational state
- **CoolingMLModel.load()**: Also loads regression model with graceful fallback to classifier-only mode
- **Cooling ML: F2→F1 threshold selection**: Switched from F2 (β=2, recall-biased) to F1 (balanced precision/recall) threshold in `cooling_ml_calibration.py`. F2 produced threshold≈0.01 (predicted 95%+ positive), F1 gives threshold≈0.77 with 94.9% precision / 89.1% recall.
- **Cooling ML metadata key**: `val_f2` → `val_f1`, `threshold_method: f2_cross_validated` → `f1_cross_validated`
- **Notebook 09_ rewritten for 75-feature data**: Updated to use new training data (47,941 rows × 76 cols), removed feature engineering section (features now in CSV), added isotonic calibration analysis, dual-output approach, and R² improvement analysis sections
- **Test updated**: `test_cooling_ml_calibration.py` metadata key expectation updated `val_f2` → `val_f1`; added regression metadata test and updated mock for LGBMRegressor

## [0.2.63] - 2026-05-29

### Added
- **Cooling ML model: 23 new features** ported from heating model and newly implemented:
  - HA context features: `wind_speed`, `living_room_temp`, `fireplace_on`, `tv_on` + dynamic rolling lags (`fireplace_lag_30m/1h/2h`, `tv_lag_30m/1h`)
  - Derived physics features: `heat_loss_driving_force`, `indoor_temp_gradient`, `indoor_margin_rate`, `delta_T_indoor_lag1`, `d_inlet_temp_60min`, `is_equilibrium`, `thermal_power_rolling_1h`, `is_overshoot`, `is_hp_active`, `is_weekend`, `heat_loss_interaction`
  - Solar/shading features: `solar_thermal_proxy`, `shading_proxy`, `pv_forecast_delta`
  - Trajectory-derived features: `traj_predicted_error`, `traj_convergence_rate`, `traj_reaches_target_hours`, `traj_overshoot_magnitude`, `traj_equilibrium_gap` — vectorized analytical Newton-decay approximation at calibration, OverheatingPredictor trajectory injection at inference
- **Cooling HA entity fetch expanded**: `fetch_historical_data_for_calibration(purpose="cooling")` now fetches 11 entities (was 7) — adds wind_speed, fireplace, TV, living_room_temp
- **Trajectory injection for cooling LGBM inference**: `cycle_routes.py` injects OverheatingPredictor's trajectory result into CoolingMLModel features, enabling physics-ML bridge
- **Cooling ML Analysis Notebook** (`notebooks/analysis/09_cooling_ml_analysis.ipynb`): Full analysis of overheating classifier with 17 new derivable features, incremental pruning, regression alternative (regression wins: AUC 0.9502 vs 0.9431, F2 0.9492 vs 0.9424), Optuna HPO (AUC 0.9582, MAE 0.0827°C), threshold sensitivity analysis. Key finding: regression approach predicting `delta_indoor_8h` then thresholding at 22.93°C outperforms direct binary classification.
- **Optimized ML Training Notebook** (`notebooks/analysis/08_heating_ml_optimized.ipynb`): Residualized label architecture with 53 features, outlier filtering, incremental pruning, Optuna HPO, 5-fold TS-CV, SHAP analysis, sensor noise floor analysis, outlet temp adjustment verification
- **Residualized label as primary architecture**: `adjusted_label = -(T_future - T_current) / S_H`; at inference: `full_correction = model.predict(X) - indoor_margin / S_H`. Achieves adj R²=0.9755, recon R²=0.9042, MAE=0.1277°C
- **Outlier filtering with forward-looking label contamination**: Removes fireplace (4.4%), window-open (3.4%), PV spikes — 85,078→78,483 rows (7.8% removed). Key enabler for R²>0.90
- **Incremental PI-based pruning**: Drops features one-by-one (worst PI first, threshold PI<0.001). Removed `shortwave_radiation_wm2` and `pv_roll_1h` — 55→53 features, MAE improved 0.1304→0.1277
- **Sensor noise floor analysis**: Measured actual sensor resolutions (indoor_temp: 0.002°C, VLT/RLT: 0.02°C, AT: 0.01°C). Label quantization = 0.004°C — sensor accuracy is NOT the bottleneck
- **5 new engineered features**: `cumulative_Q_wp_4h` (142 splits), `AT_forecast_trend`, `thermal_momentum`, `indoor_accel`, `pv_cumulative_4h`
- **Outlet temperature adjustment verification**: Worked examples showing exact correction formula for undershoot/overshoot scenarios (±1.22°C per 0.6°C margin)
- **Heating ML Standalone Training Notebook** (`notebooks/analysis/07_heating_ml_standalone.ipynb`): Offline LightGBM training with HA_LOG-style output, commentable feature list for ablation, leave-one-out and group ablation analysis, `indoor_temp` dominance diagnosis with decorrelation experiments, SHAP analysis (optional), residual-based missing-feature analysis, and full diagnostic dashboard
- **Open-Meteo solar radiation enrichment** in notebook: Fetches historical `shortwave_radiation` (W/m²) from Open-Meteo archive API for 48.928°N/10.069°E, interpolates hourly data to CSV resolution (~6 min), adds `shortwave_radiation_wm2` as 52nd feature. Includes HA REST sensor configuration for live integration.
- **Residualized label experiment** (Section 11c-bis): Subtracts trivial `indoor_margin/S_H` component to isolate temperature-change perturbation; reveals `living_room_temp` as hidden dominant proxy
- **New engineered features experiment** (Section 15b): Tests `cumulative_Q_wp_4h` (112 splits), `AT_forecast_trend`, `indoor_accel`, `pv_cumulative_4h`, `thermal_momentum` — combined MAE improvement -0.0035

### Changed
- **Feature selection refined**: Removed `indoor_temp` and `living_room_temp` (redundant with `indoor_margin` in residualized framework); kept `indoor_margin` (physics input) and `is_overshoot` (HP mode signal)

## [0.2.62] - 2026-05-26

### Added
- Exposed `recovery_start_time` in Home Assistant comprehensive metrics during cooling mode.

### Changed
- Narrowed PR #73 scope to cooling recovery tracking by reverting unrelated cooling-ML calibration/model/metadata changes.
- Updated cooling recovery unit-test fixture to instantiate `EnhancedModelWrapper` directly, avoiding singleton reuse across tests.

### Fixed
- Removed inline `datetime/timezone` import in cooling gate logic and used module-level imports for consistency.

## [0.2.58] - 2026-05-25

### Fixed
- **Cooling boot state selection**: detect climate mode *before* `load_state()` so cooling boots load the correct cooling unified state file instead of the heating one.
- **`climate_mode` normalization**: read back `wrapper.climate_mode` after `set_climate_mode()` so downstream code (online learning, CycleContext) can't see an unsupported mode string such as `"off"`.
- **First-cycle online learning guard**: replaced `cycle_number > 1` check with `loop.last_cycle_end_time is not None` so online learning is correctly skipped after a network-error `continue` on the first cycle (where `last_cycle_end_time` remains `None`).
- **Isotonic calibration fallback**: replaced the `cv=2` sklearn fallback (which refits the base model from scratch) with a direct `IsotonicRegression` fitted on the frozen base model's probability outputs, keeping the deployed model identical to the one trained on the full training split.

## [0.2.56] - 2026-05-25

### Changed
- **MAJOR: Dispatch wiring refactor** — Replaced large inline main-loop body in `src/main.py` with structured pre-dispatch + route-dispatch wiring using `CycleContext` and `run_*_route()` handlers.
- Added `initialize_loop_state()` factory in `src/pre_dispatch.py` to centralize one-time runtime object initialization (wrapper + ML buffers).
- Updated test patch targets to `src.pre_dispatch` / `src.cycle_routes`; added integration test module `tests/integration/test_dispatch_wiring.py` for dispatch routing coverage.
- Dashboard settings metadata and rendering are now English-only (German translation dependency removed from schema loading path).
- Dashboard settings regrouped into finer-grained sections (including Blocking Recovery and Trajectory Tuning) for clearer configuration navigation.
- `_cross_validate_threshold` in `cooling_ml_calibration.py` clarified to reflect that it computes per-segment thresholds using a model already fit on the full training set (in-sample predictions), not truly held-out temporal folds.

## [0.2.55] - 2026-05-22

### Fixed
- Cooling recovery gate now bypasses EMA smoothing so inlet-temp passthrough is preserved during recovery cycles.
- Cooling trajectory correction now skips undershoot-only correction, always applies overshoot correction, and forces physics/Newton correction when `HEATING_CORRECTION_MODE="ml"` in cooling mode.

## [0.2.54] - 2026-05-20

### Added
- **`shading_proxy` feature**: Continuous solar shading proxy (`max(0, T_indoor−23) × PV_W`, units K×W) added to heating correction ML pipeline (calibration + inference). Captures solar overheat protection (Übergangszeit) more accurately than hard binary flags.
- **`heat_loss_interaction` feature**: Wind × temperature-difference interaction (`(T_indoor − AT) × wind_speed`) added to heating correction ML pipeline. Encodes convective heat-loss effect that linear `wind_speed` alone cannot capture.
- **`thermal_power_w` feature**: Replaced `thermal_power_kw` feature with `thermal_power_w` (= thermal_power_kw × 1000) so all thermal power features are consistently in Watts.

### Changed
- Zero-PI features from prior sessions flagged with `# PI=0.0000` comments in `heating_correction_ml_model.py` and `heating_correction_ml_calibration.py` for visibility in future pruning pass.
- `thermal_power_rolling_1h` now computed from the W column in calibration and returns kW×1000 at inference — consistent units (W) with `thermal_power_w`.
- `shading_proxy` formula updated: `PV_Generate` is in W, so `/1000` division removed; units now K×W instead of K×kW.

## [0.2.53] - 2026-05-20

### Added
- **Physics-motivated features** for the heating correction ML model (`heating_correction_ml_model.py`, `heating_correction_ml_calibration.py`):
  - `heat_loss_driving_force` (T_indoor − T_outdoor): Newton's law interaction term — primary heat loss driver
  - `delta_T_indoor_lag1` (ΔT indoor over 1 cycle): autoregressive momentum term capturing thermal inertia of the floor slab
  - `Q_wp` (flow_rate × ΔT × c_p): actual heat output in Watts — captures combined effect of flow and temperature difference
  - `solar_thermal_proxy` (PV_Generate × cos_hour): passive solar gain proxy encoding sun angle and intensity
  - `pv_forecast_delta` (pv_forecast_2h − pv_now): anticipatory solar signal for forward-looking correction

### Fixed
- Removed duplicated `control_deviation` feature from heating-correction ML calibration/inference feature construction to avoid redundant model inputs.
- Updated `Q_wp` to derive from `SPECIFIC_HEAT_CAPACITY` (kJ/kgK → J/kgK conversion) so calibration and inference use consistent, dimensionally correct thermal constants.
- Ensured calibration always derives `pv_forecast_2h` for `pv_forecast_delta`, even when `HEATING_ML_PV_FORECAST_HOURS` excludes `2`, preserving train/infer parity.
- Added unit tests for new physics-motivated feature extraction and calibration feature-column presence/fallback behavior.

## [0.2.52] - 2026-05-19

### Added
- **`d_inlet_temp_60min` feature**: Change in return temperature (inlet) over 60 minutes (6 cycles × 10 min), added to both inference (`physics_features.py`) and training (`heating_correction_ml_calibration.py`). Represents the thermal loading trend of the floor slab: positive → slab absorbing heat, near zero → equilibrium, negative → cool-down.
- **`is_equilibrium` feature**: Binary flag (0.0/1.0) set to 1.0 when `|d_inlet_temp_60min| < 0.3 K`, indicating thermal steady state. Added to both inference and training pipelines.
- `fetch_inlet_history(steps)` convenience method on `InfluxService`, consistent with `fetch_outlet_history` / `fetch_indoor_history` / `fetch_pv_history`.

### Changed
- Cooling cycle start gating now uses strict start conditions (`inlet - required_outlet > MIN_COOLING_DELTA_K` and `inlet + delta_t_floor > COOLING_CLAMP_MIN_ABS + COOLING_SHUTDOWN_MARGIN_K`) while allowing pass-through required outlet when the heat pump is already active.

### Fixed
- `heating_correction_ml_model.py`: `_extract_heating_feature()` now handles `d_inlet_temp_60min` and `is_equilibrium` — previously both fell through to the catch-all `return 0.0` path, silently zeroing both features at inference regardless of actual slab state.
- `physics_features.py`: `d_inlet_temp_60min` now derives lag steps from `HISTORY_STEP_MINUTES` (with `CYCLE_INTERVAL_MINUTES` fallback) so the feature consistently represents a true 60-minute delta even when cycle cadence changes.
- `physics_features.py`: inlet-history fallback series from Influx (`[30.0, ...]`) are now treated as unavailable history, forcing a neutral `d_inlet_temp_60min=0.0` to avoid artificial slab-trend signals and false non-equilibrium states.
- `influx_service.py`: added shared `INLET_HISTORY_FALLBACK_DEFAULT` constant and reused it in slab-trend detection to prevent drift between fallback source and consumer logic.
- `tests/unit/test_heating_correction_ml_calibration.py`: `_run_calibration_capture_X` now fails if `model.fit()` is not reached and no longer swallows all exceptions, preventing false-positive feature-wiring tests.
- Cooling control no longer issues script-driven shutdown by forcing inlet target while the heat pump is already running; shutdown is now left to device-side behavior.

## [0.2.51] - 2026-05-18

### Added
- **Training Data Export**: Both heating and cooling ML calibration pipelines now export the full training DataFrame as compressed CSV (`heating_training_data.csv.gz` / `cooling_training_data.csv.gz`) next to `unified_thermal_state.json` after each calibration run, enabling offline Optuna HPO and notebook-based autotuning
- Shared `src/calibration_data_export.py` module with atomic-write export helper
- 9 unit tests for `export_training_data()` covering happy path, missing config, exception handling, column filtering, directory creation, and file overwrite

## [0.2.50] - 2026-05-17

### Added
- **Training Data Export**: Both heating and cooling ML calibration pipelines now export the full training DataFrame as compressed CSV (`heating_training_data.csv.gz` / `cooling_training_data.csv.gz`) next to `unified_thermal_state.json` after each calibration run, enabling offline Optuna HPO and notebook-based autotuning
- Shared `src/calibration_data_export.py` module with atomic-write export helper
- 9 unit tests for `export_training_data()` covering happy path, missing config, exception handling, column filtering, directory creation, and file overwrite

## [0.2.49] - 2026-05-17

### Fixed
- Fixed Docker image packaging to include `ml_heating_underfloor/config.yaml` and translation files under `/app/ml_heating_underfloor`, preventing dashboard startup `FileNotFoundError` in container runtime.

## [0.2.48] - 2026-05-17

### Added
- Streamlit dashboard **Settings** page with grouped expanders, German labels, English tooltips, confirmation flow, and Supervisor API-backed option load/save support.
- Shared dashboard settings metadata/service helpers plus unit coverage for settings metadata loading and Supervisor API request payloads.

### Changed
- Added a full `ml_heating_underfloor/translations/de.yaml` file and prefixed English/German add-on option labels so Home Assistant's flat config UI is visually grouped by section.
- Hardened dashboard settings option handling by filtering unknown keys from Supervisor/local payloads and by making boolean/numeric widget coercion robust against string and out-of-range values.

## [0.2.47] - 2026-05-16

### Added
- **ML Calibration Feature Pruning**: Automatic removal of features with permutation importance ≤ threshold (default 0.0), with retrain and MAE regression guard (≤ 0.5%). Configurable via `heating_ml_feature_pruning_enabled` and `heating_ml_prune_pi_threshold`.
- **LightGBM Regularisation**: Configurable L1/L2 regularisation (`heating_ml_reg_alpha`, `heating_ml_reg_lambda`) to reduce overfitting. Defaults: α=0.1, λ=1.0.
- **Optuna Hyper-Parameter Optimisation**: Optional Optuna-based HPO during ML calibration (`heating_ml_optuna_enabled`). Searches learning rate, depth, leaves, min_child_samples, and regularisation over configurable trial count.
- **Time-Series Cross-Validation**: Optional TimeSeriesSplit-based CV for more robust validation metrics (`heating_ml_cv_enabled`, `heating_ml_cv_n_splits`).
- **PV Trajectory Rescue Decoupling**: New `pv_traj_rescue_min_hours` config (default 1) decouples the forecast rescue threshold from `pv_traj_min_steps`. Fixes bug where gradual late-afternoon PV decline caused premature trajectory collapse and unwanted overshoot correction.
- **Holdout-Isolation Regression Test**: Added a dedicated unit test asserting Optuna/CV training fits do not consume temporal holdout rows.

### Fixed
- **Overshoot Correction Bug**: During PV trajectory rescue, the rescue condition was compared against `min_steps` (default 4), requiring 4 future forecast hours above PV threshold. A gradual PV decline (e.g. 1930W→1440W) with only 1 remaining hour above threshold caused rescue to fail, trajectory to collapse to min_steps, and overshoot correction to fire incorrectly with a −0.98°C blend. Now uses independent `rescue_min_hours` (default 1).
- **Calibration Holdout Leakage**: Optuna HPO and optional time-series CV now run on the fit split only, keeping the temporal holdout untouched for final validation metrics.
- **Calibration Edge-Case Robustness**: Optional CV now skips cleanly when the fit split is too short for `TimeSeriesSplit` instead of failing.
- **PV Heat Weight Bounds Mismatch**: Aligned `pv_heat_weight` lower bound to `0.0001` in thermal config bounds to match tests and add-on schema.

### Changed
- **Permutation Importance Execution**: Switched permutation importance to single-process execution (`n_jobs=1`) for better stability with mocked/non-picklable estimators in test and constrained runtime environments.
- **CV Tooltip Clarification**: Updated `heating_ml_cv_enabled` tooltip text in add-on config to match implementation (additional CV diagnostics plus dedicated temporal holdout, not replacement).
- **Unit Test Compatibility**: ML calibration fake regressors now use sklearn-compatible estimator mixins, removing deprecation-warning noise and future sklearn 1.8 breakage risk.

## [0.2.46] - 2026-05-16

### Changed
- Refined forecast-mode correction suppression: `PV_TRAJ_DISABLE_OVERSHOOT_CORRECTION` now skips overshoot/undershoot correction only while `PV_TRAJ_FORECAST_MODE_ENABLED=true` **and** `TRAJECTORY_STEPS > PV_TRAJ_MIN_STEPS`; at `TRAJECTORY_STEPS == PV_TRAJ_MIN_STEPS` correction is re-enabled.
- Added boundary-focused regression coverage for forecast-mode correction suppression to verify both `TRAJECTORY_STEPS > PV_TRAJ_MIN_STEPS` (skip) and `TRAJECTORY_STEPS == PV_TRAJ_MIN_STEPS` (correction path executes).

## [0.2.45] - 2026-05-16

### Added
- **`pv_traj_disable_overshoot_correction` config switch**: New boolean option (default `false`) in `config.yaml` that, when enabled together with `pv_traj_forecast_mode_enabled: true`, skips the overshoot/undershoot outlet-temperature correction inside `_verify_trajectory_and_correct`. The forecast-driven trajectory scaling already adapts the planning horizon to remaining solar hours; the new switch prevents conflicting adjustments when both mechanisms are active simultaneously.

### Fixed
- CI docker smoke test now imports `CYCLE_INTERVAL_MINUTES` from `src.config` instead of removed `POLL_INTERVAL`, and validates `EnhancedModelWrapper` (current class name) in the "Core module smoke test" step in `.github/workflows/build.yaml`.
- Integration smoke test expectation in `tests/integration/test_image_smoke.py` now matches the same valid config import and wrapper class name to prevent false CI failures.

## [0.2.43] - 2026-05-16

### Fixed
- **Calibration `UserWarning` spam**: `heating_correction_ml_calibration.py` now passes DataFrames (with named columns) to `LGBMRegressor.fit()` and `permutation_importance()` instead of stripping names via `.values`. This eliminates hundreds of `UserWarning: X does not have valid feature names` messages that appeared during every permutation-importance run, and ensures training format is consistent with inference (`HeatingCorrectionMLModel.predict()` already used a named DataFrame).

## [0.2.41] - 2026-05-15

### Fixed
- **Critical — Newton correction always clamped to ±2.5°C**: `_calculate_physics_newton_correction()` evaluated S(t) at t_worst which was typically step 0 (t≈0.17h) for underfloor heating. At this early time S(t)≈0.03, causing ε/S(t) to always exceed the ±2.5°C clamp. Added τ/2 floor: both ε and S(t) are now evaluated at max(t_worst, τ_room/2), preventing degenerate corrections from the thermal-inertia transient. If the trajectory has recovered by τ/2 (sign flip), the correction is suppressed entirely.

### Added
- **ML Heating correction parameter tooltips**: Added 13 missing Home Assistant UI descriptions for `heating_ml_*` parameters and `pv_traj_forecast_rescue_enabled` in `en.yaml`.
- **Dashboard "Calibrate ML Heating Model" button**: Added calibration trigger button to the Streamlit control page, mirroring the existing ML Cooling button pattern.
- **Newton correction τ/2 floor tests**: Two new unit tests — `test_tau_half_floor_suppresses_degenerate_correction` (test 12) and `test_tau_half_floor_sign_flip_suppresses_correction` (test 13).

## [0.2.40] - 2026-05-15

### Fixed
- **Critical — Newton correction always clamped to ±2.5°C**: `_calculate_physics_newton_correction()` evaluated S(t) at t_worst which was typically step 0 (t≈0.17h) for underfloor heating. At this early time S(t)≈0.03, causing ε/S(t) to always exceed the ±2.5°C clamp. Added τ/2 floor: both ε and S(t) are now evaluated at max(t_worst, τ_room/2), preventing degenerate corrections from the thermal-inertia transient. If the trajectory has recovered by τ/2 (sign flip), the correction is suppressed entirely.

### Added
- **ML Heating correction parameter tooltips**: Added 13 missing Home Assistant UI descriptions for `heating_ml_*` parameters and `pv_traj_forecast_rescue_enabled` in `en.yaml`.
- **Dashboard "Calibrate ML Heating Model" button**: Added calibration trigger button to the Streamlit control page, mirroring the existing ML Cooling button pattern.
- **Newton correction τ/2 floor tests**: Two new unit tests — `test_tau_half_floor_suppresses_degenerate_correction` (test 12) and `test_tau_half_floor_sign_flip_suppresses_correction` (test 13).

## [0.2.38] - 2026-05-15

### Added
- **Heating Correction ML: Online Learning** (`HeatingCorrectionObservationBuffer`): Mirrors the pre-cooling sliding-window observation buffer pattern for the LightGBM heating regressor.
  - `src/heating_correction_ml_observation_buffer.py` — new `HeatingCorrectionObservationBuffer` class; stores heating-cycle feature snapshots, resolves regression labels `−(T_indoor[t+N] − T_target) / S_H` after `label_horizon_steps` cycles, auto-triggers retrain via `calibrate_heating_correction_ml()` when `n_labeled ≥ min_training_samples AND labeled_since_last_train ≥ retrain_trigger_k`; JSON persistence with atomic tmp→replace writes
  - Per-cycle integration in `src/main.py`: `push_pending`, `resolve_labels`, and auto-retrain all run on heating cycles only; successful retrains hot-reload by resetting `EnhancedModelWrapper._heating_correction_ml_model = None`
  - Buffer collects observations regardless of `HEATING_CORRECTION_MODE` so data accumulates even before ML mode is activated
  - S_H recomputed at resolve-time from current calibrated thermal parameters (`_compute_s_h` / `_read_baseline_thermal_params`)
- **New config vars**: `HEATING_ML_OBSERVATION_BUFFER_PATH` (default: `_UNIFIED_STATE_DIR/heating_correction_ml_obs_buffer.json`), `HEATING_ML_RETRAIN_TRIGGER_K` (default `50`), `HEATING_ML_BUFFER_MAX_N` (default `500`)
- 25 new unit tests in `tests/unit/test_heating_correction_observation_buffer.py`


  - `src/heating_correction_ml_model.py` — inference class `HeatingCorrectionMLModel`; loads joblib model + metadata, exposes `predict(features, target_indoor)` and `r2_score`
  - `src/heating_correction_ml_calibration.py` — one-shot training: cold-season filter (AT < 18 °C), feature vector with AT hindcast, PV hindcast, dynamic fireplace/TV lags, regression label `−(T_future − T_target) / S_H`
  - Blended dispatch in `model_wrapper._calculate_ml_correction()`: confidence-weighted blend `w = R²` (clamped, with `HEATING_ML_BLEND_MIN_R2` minimum threshold)
  - `--calibrate-heating-correction-ml` CLI flag and `/data/config/calibrate_heating_correction_ml_flag` flag file
- **Heating ML feature expansion**:
  - PV hindcast features (`pv_forecast_1h`–`pv_forecast_Nh`) controlled by `HEATING_ML_PV_FORECAST_HOURS` (default `"1,2,3,4"`)
  - PV instantaneous and rolling features (`PV_Generate`, `pv_roll_1h`, `pv_roll_2h`) at both training and inference time; prefers `pv_now_electrical`/`pv_forecast_electrical_Xh` keys to match training scale
  - Dynamic fireplace lag windows (`fireplace_lag_1h`, `fireplace_lag_2h`, …) controlled by `HEATING_ML_FIREPLACE_LAG_HOURS` (default `"1,2"`)
  - Dynamic TV lag windows (`tv_lag_30m`, `tv_lag_1h`, …) controlled by `HEATING_ML_TV_LAG_HOURS` (default `"0.5,1"`)
  - Regex-based feature extraction in inference model handles any `fireplace_lag_Xh/m`, `tv_lag_Xh/m`, `pv_forecast_Xh`, `AT_roh_Xh` pattern without hardcoding individual names
- **New config vars**: `HEATING_ML_COLD_THRESHOLD_C`, `HEATING_ML_CALIBRATION_START_DATE`, `HEATING_ML_AT_FORECAST_HOURS`, `HEATING_ML_PV_FORECAST_HOURS`, `HEATING_ML_FIREPLACE_LAG_HOURS`, `HEATING_ML_TV_LAG_HOURS`, `HEATING_ML_CORRECTION_MODEL_PATH`, `HEATING_ML_CORRECTION_METADATA_PATH`, `HEATING_ML_MIN_TRAINING_SAMPLES`, `HEATING_ML_LABEL_HORIZON_H`, `HEATING_ML_BLEND_MIN_R2`
- `_parse_heating_start_date()` helper in `config.py` (mirrors `_parse_cooling_start_date`)
- 60 new unit tests across 3 test files (calibration, inference, blend dispatch)
- Documentation: section 7 of `docs/HEATING_CORRECTION_PHYSICS_VS_ML_ANALYSIS.md` updated with final feature list, label construction, and blend formula

### Fixed
- **Heating Correction ML: `indoor_temp` key mismatch at inference time** (`src/heating_correction_ml_model.py`): `_extract_heating_feature("indoor_temp")` and `_extract_heating_feature("indoor_margin")` returned 0.0 at runtime because `build_physics_features()` stores the indoor temperature under `indoor_temp_lag_30m` (not `indoor_temp`). Added fallback so inference correctly reads `indoor_temp_lag_30m` when `indoor_temp` is absent.  3 new regression tests added in `tests/unit/test_heating_correction_ml_model.py`.
- **Heating Correction ML calibration: duplicated warning format arg** (`src/heating_correction_ml_calibration.py`): The `S_H from persisted params` warning message logged the fallback `s_h` value for both format args, hiding the original degenerate value. Fixed by saving the original before overwriting.
- **Config adapter / config.yaml missing `HEATING_ML_RETRAIN_VAL_FRACTION`** (`config_adapter.py`, `ml_heating_underfloor/config.yaml`): The validation-split fraction for the heating ML regressor was defined in `config.py` but not wired to the HA add-on config schema. Added `heating_ml_retrain_val_fraction` option (default 0.25, range 0.05–0.5).

## [0.2.37] - 2026-05-15

### Fixed
- **Binary search range-collapse bypass** (`model_wrapper.py`): when the binary search range collapsed to < 0.05 °C (e.g. saturating at 21 °C min outlet due to high PV forecast), the early-exit path returned immediately without running `_verify_trajectory_and_correct`. The correction layer is now called before returning in this path, matching the converged and non-converged paths.
- **`projected_indoor` linear over-estimation** (`model_wrapper.py`, both `_calculate_physics_based_correction` and `_calculate_physics_newton_correction`): the self-correction gate computed `projected_indoor = current + TRAJECTORY_STEPS × trend` (linear). At H=4 h this overestimated the room's natural travel by 2–3× compared to the actual trajectory, causing legitimate overshoot/undershoot corrections to be skipped. Replaced with the exponential-decay integral `current + trend × τ × (1 − exp(−H/τ))` using `TREND_DECAY_TAU_HOURS` (default 1.5 h), matching exactly how the trajectory model accumulates the trend bias.
- **Newton `else` branch threshold inconsistency** (`model_wrapper.py`, `_calculate_physics_newton_correction`): the internal fallback branch used `reaches_target_at > cycle_hours` (1× cycle) while the outer gate filters at `cycle_hours + tolerance_hours` (3× cycle). Aligned the Newton branch to `cycle_hours + tolerance_hours` for consistency.
- **Fragile exact float equality** (`model_wrapper.py`, `_calculate_physics_newton_correction`): replaced `if temp_error == 0.0` with `if abs(temp_error) < 1e-6` to avoid potential floating-point precision issues.
- **Newton uses `S(H)` instead of `S(t_worst)`** (`model_wrapper.py`, `_calculate_physics_newton_correction`): sensitivity was always evaluated at the full horizon H via `S_H = [η/(η+U)] × [1 − exp(−H/τ_room)]`, but ε was measured at the worst trajectory point which may occur at `t_worst < H`. Since `S(H) > S(t_worst)`, dividing by `S_H` under-corrects systematically — worst when PV drives a mid-horizon overshoot (solar gain peaks early in the day). Fixed by looking up the time-step index of the worst point and evaluating `S(t_worst)` there. The trajectory `times` array is used when present; otherwise the step size is inferred as `H / n_steps`.

### Added
- **Physics Newton-Step Heating Correction** (`_calculate_physics_newton_correction()` in `model_wrapper.py`): implements `ΔT_outlet = ε / S(t_worst)` where `S(t) = [η/(η+U)] × [1 − exp(−t/τ_room)]` is evaluated at the time of the worst trajectory violation. Symmetric for under- and overshoot, corrects PV-driven mid-horizon errors, and ~2× more accurate than the legacy formula after calibration. Shares all boundary-violation guards and clamp logic with the existing method.
- **ML Correction Stub** (`_calculate_ml_correction()` in `model_wrapper.py`): placeholder that warns and falls back to the Newton step, ready to be replaced with a LightGBM regressor once sufficient historical data is available.
- **`HEATING_CORRECTION_MODE` config variable** (`src/config.py`): selects the active correction algorithm at runtime. Accepted values: `"legacy"` (default), `"physics"`, `"ml"`.
- **Home Assistant dropdown selector** (`ml_heating_underfloor/config.yaml`): `heating_correction_mode: "list(legacy|physics|ml)"` renders as a dropdown in the HA add-on UI — no text entry required.
- **config_adapter wiring** (`config_adapter.py`): `heating_correction_mode` option is now mapped to `HEATING_CORRECTION_MODE` env var in `convert_addon_to_env()`.
- **Translation entry** (`ml_heating_underfloor/translations/en.yaml`): descriptive label and tooltip for the new dropdown.
- **11 unit tests** (`tests/unit/test_heating_correction.py`): cover Newton undershoot/overshoot accuracy (±0.01°C tolerance), degenerate-S_H fallback, clamp guard, mode dispatch for all three modes, and config_adapter mapping.

## [0.2.36] - 2026-05-14

### Fixed
- **`calculate_optimal_outlet_temperature` cooling mode support** — Method was heating-only (bounds `[outdoor+5, 70]`), always returning outlet ≥25°C in cooling scenarios. Added `climate_mode` parameter; cooling mode uses `[COOLING_CLAMP_MIN_ABS, COOLING_CLAMP_MAX_ABS]` bounds and skips the "outlet below outdoor" fallback. Also fixed `_calculate_equilibrium_outlet_temperature` with same cooling bounds. Production unaffected (uses binary search via `model_wrapper`), but analytical method now works for notebooks and offline simulation.

### Changed
- **Cooling ML calibration: dedicated fetch path** — `fetch_historical_data_for_calibration()` accepts `purpose="cooling"` to fetch only 7 entities instead of 15, reducing InfluxDB and HA API load by ~50%
- **Warm-season filter decoupled** — New `COOLING_ML_WARM_THRESHOLD_C` config (default 10°C) replaces the derived `PRE_COOL_MIN_OUTDOOR_FORECAST_C - 6` formula, including shoulder-season data for better label balance
- **Forecast defaults aligned to lead time** — `COOLING_ML_AT_FORECAST_HOURS` and `COOLING_ML_PV_FORECAST_HOURS` now default to `1..PRE_COOL_LEAD_TIME_HOURS` (8h) instead of hardcoded 12h

### Fixed
- **`PRE_COOL_LEAD_TIME_HOURS` default mismatch** — `config.py` default changed from 3.0 to 8.0 to match `config_adapter.py`
- **`_field` gap-detection artifact** — InfluxDB pivot metadata column `_field` no longer triggers misleading coverage-gap warnings
- **24 pre-existing test failures resolved** — Fixed config module identity pollution (`test_config.py` deleting `sys.modules['src.config']` without restore), dashboard data-service isolation (missing `_COOLING_STATE_FILE_CANDIDATES` patch), streamlit import skip for dashboard component tests, overheating predictor peak-hour assertion aligned to 8h lead time, PV weight adaptive-learning test robustness, and TDD-fixture-sensitive default assertion

## [0.2.35] - 2026-05-14

### Added
- **Cooling ML: Configurable calibration start date** — `calibrate_cooling_ml()` now reads `COOLING_ML_CALIBRATION_START_DATE` (format `DD.MM.YYYY`) from config/env and converts it to `lookback_hours` automatically, allowing the training window to be pinned to a specific seasonal start date instead of a fixed relative offset. Falls back to the default 2160 h (90 days) when the field is empty or invalid; logs a warning on bad input. The computed lookback uses ceiling arithmetic so the full start date is always included in the training window.
- New config var `COOLING_ML_CALIBRATION_START_DATE` (default `""`) and helper `_parse_cooling_start_date() → Optional[datetime]` in `src/config.py`.
- New HA add-on option `cooling_ml_calibration_start_date` in `ml_heating_underfloor/config.yaml` (schema type `str?`) with UI tooltip in `ml_heating_underfloor/translations/en.yaml`. The option is now fully wired into `config_adapter.py::convert_addon_to_env()` so it takes effect at runtime.
- 6 new unit tests in `TestCoolingStartDate` covering valid date, empty fallback, invalid string warning, and `_parse_cooling_start_date` edge cases.
- **Cooling ML: Full forecast horizon features (⚠ model signature change)** — `cooling_ml_calibration.py` now includes all 12 outdoor-temperature hindcast columns (`AT_roh_1h`–`AT_roh_12h`) and all 12 PV-power hindcast columns (`pv_forecast_1h`–`pv_forecast_12h`) in the training feature set by default. This changes the default model signature; any previously saved model trained with fewer features must be retrained after upgrading. The exact feature list is saved to the model metadata JSON so inference stays consistent.
- New config vars `COOLING_ML_AT_FORECAST_HOURS` and `COOLING_ML_PV_FORECAST_HOURS` (comma-separated hour lists, default `"1,2,3,4,5,6,7,8,9,10,11,12"`) to control which forecast horizons are included; the legacy `COOLING_ML_FORECAST_HOURS` env var remains as a backward-compatible alias for `COOLING_ML_AT_FORECAST_HOURS`. Invalid values now log a warning and fall back to the full 12-hour list.

## [0.2.34] - 2026-05-14

### Fixed
- Build workflow now triggers automatically on every push to `main` (in addition to manual `workflow_dispatch`), preventing Docker images from being missing after PR merges. A `paths-ignore` filter skips rebuilds for documentation-only commits.

## [0.2.33] - 2026-05-14

### Fixed
- Switch Docker base image from `python:3.11-alpine3.18` to `python:3.11-slim` to fix aarch64 build: Alpine uses musl libc which has no pre-built scikit-learn wheels for aarch64, causing source compilation to fail with a GCC error on the native ARM runner.

## [0.2.32] - 2026-05-14

### Changed
- **Cooling ML calibration lead-time semantics**: Reduced default `PRE_COOL_LEAD_TIME_HOURS` from 8.0 to 3.0 for more responsive pre-cooling label assignment, aligning model training and inference semantics.
- **Cooling ML PV feature contract hardening**: All cooling ML PV features (`pv_roll_*`, `PV_Generate`, `pv_forecast_*h`) now strictly prefer raw electrical keys (`pv_now_electrical`, `pv_power_history_electrical`, `pv_forecast_electrical_*h`) and only fall back to thermal-corrected keys if electrical keys are absent, ensuring feature scale matches training data.

### Fixed
- **Pre-cooling calibration bugs**: Fixed bugs in pre-cooling calibration including:
  - Use of correct PV keys for feature extraction and rolling PV history.
  - Alignment of feature scale between training and inference.
  - Buffer persistence: cooling observation buffer now saves after every push/resolve cycle, preserving pending entries and evolving label state across restarts.
  - Lead-time and label horizon calculation now matches intended semantics.
- **Missing `scikit-learn` dependency**: Added `scikit-learn>=1.0.0` to `requirements.txt` to fix silent failures in calibration metrics.

### Added
- **Test coverage for cooling calibration workflow**: Added and clarified unit tests for cooling ML calibration and PV feature extraction, including tighter assertions for raw vs thermal PV history and column-count expectations.

### Changed
- **CI: GitHub Actions workflow versions and architecture**: Updated `.github/workflows/build.yaml` to use newer versions of GitHub Actions (`actions/checkout@v4`, `docker/login-action@v3`, `docker/setup-buildx-action@v3`, `docker/build-push-action@v6`) and improved architecture handling. Native runners are now used per architecture (no QEMU required), and build cache is separated per arch for improved reliability and performance.

### Added
- **PV Feature Key Contract documentation**: Added a canonical, highly-visible `⚠️ AI MODEL NOTICE — PV Feature Key Contract` section at the top of `memory-bank/systemPatterns.md` that maps every consumer of `pv_now_electrical` / `pv_forecast_electrical_*` (electrical, raw) vs `pv_now` / `pv_forecast_{h}h` (thermal, corrected). Includes a table, explicit rules, anti-patterns, and source-code citations.
- **ML Cooling Guide PV warning**: Added a `⚠️ PV Feature Key Contract` warning block to `docs/ML_COOLING_MODEL_GUIDE.md` clarifying that `OverheatingPredictor` and ML cooling paths must use thermal keys.
- **PV key contract regression tests** (`tests/unit/test_overheating_predictor.py`): 5 new tests in `TestPVKeyContract` that:
  - Confirm `OverheatingPredictor` reads `pv_now` (thermal) for its guard check and works without `pv_now_electrical`
  - Confirm trajectory PV forecast is built from `pv_forecast_{h}h` (thermal) even when electrical keys are absent
  - Confirm `pv_now_electrical` alone (with `pv_now=0`) cannot pass the guard
  - Confirm `HLCCycle._build_cycle()` reads `pv_now_electrical` (not `pv_now`) from context
  - Confirm `_build_cycle()` defaults `pv_now_electrical` to 0.0 when the key is absent
- **Reviewer-follow-up regression hardening**: Strengthened 2 `TestPVKeyContract` tests to assert `predict_thermal_trajectory()` call kwargs (`pv_power`, `pv_forecasts`) directly, preventing false positives from mocked trajectory outputs.

### Fixed
- **Merge conflict resolution (latest sync)**: Resolved newly introduced conflicts while merging latest `origin/main` into the PR branch, reconciling `memory-bank/activeContext.md` and `memory-bank/progress.md` and preserving entries from both branches.
- **Post-merge cleanup**: Repaired a truncated sentence in `memory-bank/activeContext.md` and normalized non-English inline comments in `.github/workflows/build.yaml` to English for consistency.
- **Post-merge review cleanup**: Restored the missing `Files changed` block in the PV contract context entry, removed an extra trailing separator in `memory-bank/activeContext.md`, and reformatted `new_addon_lines` in `.github/workflows/build.yaml` for readability.
- **[HIGH] Cooling observation buffer durability gap before label maturity**: Pre-cooling loop now persists the observation buffer after every `push_pending()`/`resolve_labels()` cycle, so pending samples and evolving label state survive restarts even before labels mature.
- **[HIGH] Remaining PV roll scale drift in cooling ML inference**: Added raw `pv_power_history_electrical` to physics features and updated cooling ML `pv_roll_*` extraction to prefer the raw electrical history used during training.
- **Merge conflict resolution for PR branch**: Resolved conflicts against `origin/main` in `CHANGELOG.md`, `memory-bank/activeContext.md`, and `memory-bank/progress.md` by preserving entries from both branches and removing conflict markers.
- **[CRITICAL] Missing `scikit-learn` dependency**: Added `scikit-learn>=1.0.0` to `requirements.txt`; its absence caused `roc_auc_score` import to silently fail, writing `null` AUC to model metadata.
- **[HIGH] Wrong PV/forecast feature keys in pre-cooling integration tests**: `_make_features()` in `test_pre_cooling_integration.py` used `pv_now_electrical`, `pv_forecast_electrical_{h}h`, and `outdoor_forecast_{h}h` — none of which `OverheatingPredictor` reads. Fixed to `pv_now`, `pv_forecast_{h}h`, and `temp_forecast_{h}h` so the PV guard is actually exercised.
- **[HIGH] Missing PV contract assertion in pre-cooling integration tests**: Added an explicit assertion that `OverheatingPredictor` passes the corrected PV values into `predict_thermal_trajectory()` as `pv_power` and `pv_forecasts`, so PV-guard regressions are caught.
- **[MEDIUM] Training/inference PV scale mismatch for LGBM cooling model**: `_extract_feature()` in `cooling_ml_model.py` used thermally-corrected `pv_now`/`pv_forecast_{h}h` at inference while training used raw electrical watts. Now prefers `pv_now_electrical`/`pv_forecast_electrical_{h}h` with graceful fallback to corrected values.
- **[LOW] Incorrect `PRE_COOL_LEAD_TIME_HOURS` fallback in calibration**: Hardcoded default was `8.0` in `cooling_ml_calibration.py`; corrected to `3.0` to match `config.py`.
- **[LOW] Cooling observation buffer not persisted between cycles**: Buffer was only saved on successful retrain. Now saved whenever `resolve_labels()` returns newly-labeled observations, preventing data loss on restart.
- **[LOW] Stale cooling ML test defaults**: Updated cooling ML test fixtures and fake configs to use the runtime default `PRE_COOL_LEAD_TIME_HOURS=3.0` instead of the old `8.0`, keeping calibration tests aligned with production behavior.

## [0.2.31] - 2026-05-13

### Fixed
- **HP false-active detection from residual slab heat**: `_is_heat_pump_active()` outlet/inlet temperature fallback now suppressed when both `thermal_power` and `delta_t` are near zero (< 0.1). Prevents HP from co-learning with PV via mixed-source attribution when HP is off but floor slab retains residual warmth, which contaminated `outlet_effectiveness` and `heat_loss_coefficient` parameters.

### Added
- **Predictive Pre-Cooling with ML Model**: LightGBM-based overheating classifier (`CoolingMLModel`) as drop-in alternative to trajectory-based `OverheatingPredictor`, selectable via `PRE_COOL_MODEL_TYPE` config
- **Online Learning Observation Buffer**: `CoolingObservationBuffer` with sliding-window labeled-observation store, automatic label resolution after horizon steps, and auto-retrain trigger
- **ML Cooling Calibration Pipeline**: `calibrate_cooling_ml` one-shot training from InfluxDB historical data with hindcast substitution for forecast features, LightGBM with class weighting, and F1-optimized threshold tuning
- **Overheating Predictor**: Physics-based trajectory simulation for passive (HP OFF) overheating risk forecasting with PV and outdoor temperature forecasts
- **Shadow Mode for Pre-Cooling**: Active/shadow dual-strategy logging — trajectory and LGBM models run simultaneously, inactive strategy logs as shadow
- **Epsilon Sensitivity Analysis Script**: Automated sensitivity analysis for cooling mode parameters
- **Offline Calibration Comparison Scripts**: Tools for comparing physics-direct calibration approaches
- **Pre-cooling configuration parameters**: `PRE_COOL_ENABLED`, `PRE_COOL_MODEL_TYPE`, `PRE_COOL_TRIGGER_MARGIN_K`, `PRE_COOL_HORIZON_HOURS`, `PRE_COOL_LEAD_TIME_HOURS`, `PRE_COOL_TARGET_OFFSET_K`, `PRE_COOL_MIN_PV_FORECAST_W`, `PRE_COOL_MIN_OUTDOOR_FORECAST_C`, and `COOLING_ML_*` parameters

### Changed
- **Physics-Direct Calibration Accuracy**: Enhanced calibration with 7 algorithmic and quality fixes, 3-level parameter fallback (#43)
- **Stable Periods Path**: Write `stable_periods.json` to `UNIFIED_STATE_FILE` directory instead of hardcoded path (#44)

### Fixed
- **NaN/Inf serialization in observation buffer**: `CoolingObservationBuffer.save()` now recursively sanitizes NaN/Inf values in feature dicts to `null` before JSON serialization, preventing data corruption
- **Retrain backoff loop**: Failed cooling ML retrain no longer immediately re-triggers — back-off now subtracts `trigger_k//2 + 1` instead of `trigger_k//2`
- **HP Channel Learning Blocked by PV**: Fixed PV blocking heat pump channel learning; trajectory steps override; recovery gate deadlock (#41)
- **Cooling Mode Bug Fixes**: Review-round fixes including HP idle guard clamping outlet to inlet when gap < `MIN_COOLING_DELTA_K` (#39)
- **CI/CD**: Resolved Node.js 20 deprecation and Copilot API token rejection in workflows (#42); fixed duplicate `env` key and upgraded actions to Node.js 24 (#40)

## [0.2.30] - 2026-05-13

### Added
- **Extended Unit Tests for ML Pre-Cooling**: Comprehensive unit tests for ML pre-cooling modules, including cold start scenarios, observation buffer edge cases (NaN/Inf handling, label resolution), CoolingMLModel inference edge cases, OverheatingPredictor missing forecast/reactive logic, calibration label logic, online learning retrain flow, and configuration default consistency checks.
- **Baseline Model State JSON**: Added baseline `model_metadata.json` for ML cooling model calibration state and parameters.

### Fixed
- **HP false-active detection from residual slab heat**: `_is_heat_pump_active()` outlet/inlet temperature fallback now suppressed when both `thermal_power` and `delta_t` are near zero (< 0.1). Prevents HP from co-learning with PV via mixed-source attribution when HP is off but floor slab retains residual warmth, which contaminated `outlet_effectiveness` and `heat_loss_coefficient` parameters.

### Added
- **Predictive Pre-Cooling with ML Model**: LightGBM-based overheating classifier (`CoolingMLModel`) as drop-in alternative to trajectory-based `OverheatingPredictor`, selectable via `PRE_COOL_MODEL_TYPE` config
- **Online Learning Observation Buffer**: `CoolingObservationBuffer` with sliding-window labeled-observation store, automatic label resolution after horizon steps, and auto-retrain trigger
- **ML Cooling Calibration Pipeline**: `calibrate_cooling_ml` one-shot training from InfluxDB historical data with hindcast substitution for forecast features, LightGBM with class weighting, and F1-optimized threshold tuning
- **Overheating Predictor**: Physics-based trajectory simulation for passive (HP OFF) overheating risk forecasting with PV and outdoor temperature forecasts
- **Shadow Mode for Pre-Cooling**: Active/shadow dual-strategy logging — trajectory and LGBM models run simultaneously, inactive strategy logs as shadow
- **Epsilon Sensitivity Analysis Script**: Automated sensitivity analysis for cooling mode parameters
- **Offline Calibration Comparison Scripts**: Tools for comparing physics-direct calibration approaches
- **Pre-cooling configuration parameters**: `PRE_COOL_ENABLED`, `PRE_COOL_MODEL_TYPE`, `PRE_COOL_TRIGGER_MARGIN_K`, `PRE_COOL_HORIZON_HOURS`, `PRE_COOL_LEAD_TIME_HOURS`, `PRE_COOL_TARGET_OFFSET_K`, `PRE_COOL_MIN_PV_FORECAST_W`, `PRE_COOL_MIN_OUTDOOR_FORECAST_C`, and `COOLING_ML_*` parameters

### Changed
- **Physics-Direct Calibration Accuracy**: Enhanced calibration with 7 algorithmic and quality fixes, 3-level parameter fallback (#43)
- **Stable Periods Path**: Write `stable_periods.json` to `UNIFIED_STATE_FILE` directory instead of hardcoded path (#44)

### Fixed
- **NaN/Inf serialization in observation buffer**: `CoolingObservationBuffer.save()` now recursively sanitizes NaN/Inf values in feature dicts to `null` before JSON serialization, preventing data corruption
- **Retrain backoff loop**: Failed cooling ML retrain no longer immediately re-triggers — back-off now subtracts `trigger_k//2 + 1` instead of `trigger_k//2`
- **HP Channel Learning Blocked by PV**: Fixed PV blocking heat pump channel learning; trajectory steps override; recovery gate deadlock (#41)
- **Cooling Mode Bug Fixes**: Review-round fixes including HP idle guard clamping outlet to inlet when gap < `MIN_COOLING_DELTA_K` (#39)
- **CI/CD**: Resolved Node.js 20 deprecation and Copilot API token rejection in workflows (#42); fixed duplicate `env` key and upgraded actions to Node.js 24 (#40)

## [0.2.29] - 2026-05-06

### Added
- **Scipy optimization failure logging**: Added detailed logging and error handling for scipy optimizer failures during OE and transient parameter calibration, improving robustness and traceability.
- **Enhanced documentation**: Improved inline documentation and comments for calibration routines, clarifying algorithmic steps and parameter meanings.

### Changed
- **Solar lag calibration**: `_calibrate_solar_lag_xcorr()` now correlates PV with the rate of change of residuals (d(residual)/dt), reducing maximum lag from 36 to 12 steps and increasing correlation threshold from 0.1 to 0.3, addressing slab-mass delay bias and improving lag accuracy.
- **OE calibration**: `_calibrate_oe_analytical()` now uses a two-stage approach: analytical weighted-median OE as initial guess, followed by scipy `minimize_scalar` refinement, increasing outlet effectiveness (OE) accuracy from ~0.72 to ~0.95.
- **Thermal time constant calibration**: Calibration now prioritizes transient parameter estimation using `calibrate_transient_parameters()` and `filter_transient_periods()`, falling back to cooling curve analysis only if necessary.
- **Unit labels**: Corrected unit labels for `outlet_effectiveness` and `heat_loss_coefficient` in `ThermalParameterConfig` from "dimensionless" and "1/hour" to "kW/K".

### Fixed
- **OE calibration accuracy**: Added scipy 1-D refinement pass using full `ThermalEquilibriumModel.predict_equilibrium_temperature()` — matches the scipy path's objective function exactly. Removed the `drive >= 3°C` filter that was discarding 68% of HP-only periods and biasing OE downward; now uses all HP-only periods (drive > 0) with drive-weighted median for the analytical initial guess
- **HLC calibration quality gates**: When `target_temp` sensor is unavailable, HLC calibration now synthesises a constant column from `HLC_DEFAULT_TARGET_TEMP` (default 22.6°C) instead of silently disabling the `indoor_far_from_target` and `low_heating_demand` filters. This was causing HLC=0.119 (R²=-0.06) instead of correct ~0.133, which cascaded to OE=0.81 instead of ~0.92
- **Solar lag calibration**: Fixed `_calibrate_solar_lag_xcorr()` producing 180 min (upper bound) instead of correct ~40 min. Three changes: (1) cross-correlate PV with d(residual)/dt instead of residual level to remove slab-mass smoothing, (2) reduce max lag from 180->60 min since slab delay is modeled separately, (3) raise correlation threshold from 0.1->0.3 and use weighted median instead of brittle mode
- **Thermal time constant calibration**: Added transient calibration from heating sequences as primary method (was only trying cooling curves which require HP-off >=2h, rarely available in well-controlled UFH). Falls back to cooling curves, then persisted value
- **OE/HLC unit labels**: Corrected `outlet_effectiveness` and `heat_loss_coefficient` units in `ThermalParameterConfig` from "dimensionless"/"1/hour" to "kW/K" -- both are thermal conductances added in the equilibrium equation

## [0.2.28] - 2026-05-06

### Fixed
- `stable_periods.json` is now saved to the same directory as `unified_thermal_state.json` (derived from `config.UNIFIED_STATE_FILE`) instead of the hardcoded `/opt/ml_heating/` path, fixing a `FileNotFoundError` when running in Home Assistant add-on environments.

## [0.2.27] - 2026-05-05

### Added
- **Physics-Direct calibration path** — Added a fully analytical, sequential calibration method (`Physics Direct`) that estimates all thermal model parameters from first principles, without relying on scipy optimization. This path is selectable from the dashboard and exposes all parameters for user editing in `config.yaml`.
- **Calibration method selector in dashboard** — The dashboard now allows users to choose between "Scipy Optimizer" (default) and "Physics Direct" calibration methods when triggering model recalibration.

### Changed
- **Calibration method config option** — Added `CALIBRATION_METHOD` to `src/config.py` and `config.yaml`, allowing explicit selection of calibration path via config/environment.
- **Config schema validation** — Updated `config.yaml` schema to include bounds for `cloud_factor_exponent` and `solar_decay_tau_hours`.
- **Magic numbers refactored** — Extracted magic numbers as constants in calibration code; improved comments for cloud exponent logic.

### Fixed
- **Config default mismatches** — Fixed 6 mismatches between `src/config.py` defaults and `ThermalParameterConfig.DEFAULTS` (PV, fireplace, TV weights, thermal time constant, slab tau, total conductance). Now config defaults are aligned and validated.
- **State-file bounds validation** — Persisted calibration parameters are now validated against bounds before being accepted as fallback, preventing corrupted values from overriding config defaults.
- **Test coverage** — Updated and expanded unit tests for physics-direct calibration, including TV weight and solar lag xcorr edge cases; all tests pass.

### Fixed
- **Solar lag xcorr: non-contiguous data bug** — `_calibrate_solar_lag_xcorr()` in `src/physics_calibration_direct.py` previously operated on `stable_periods` (non-adjacent 20-min windows scattered across weeks), making lag shifts meaningless. Rewrote to operate on the raw time-sorted DataFrame, computing xcorr within each **contiguous PV-active episode** and returning the modal best-lag across episodes. Added 3 new edge-case tests.
- **Slab tau step-ordering dependency** — `_calibrate_slab_tau_grid_search()` used the config default for `delta_t_floor` even though the calibrated value was available from the immediately preceding step 8. Added `delta_t_floor` parameter; `calibrate_thermal_model_physics()` now passes the step-8 calibrated value so the slab-tau estimate is not biased by an incorrect default.
- **OE docstring incorrect** — Corrected the docstring in `_calibrate_oe_analytical()`: weight description now consistently uses the term `drive = T_outlet − T_indoor` to avoid confusion with the reciprocal.
- **IQR outlier rejection in residual weight estimator** — `_residual_heat_source_weight()` now applies a 1.5-IQR fence to the collected sample distribution before taking the percentile, preventing extreme residuals from transient slab effects or sensor spikes from biasing the estimate.
- **bfill NaN gap warning** — `calibrate_thermal_model_physics()` now logs a `⚠️` warning for each key column (flow_rate, inlet_temp, target_outlet_temp) that has more than 6 consecutive NaN rows (>30 min gap) after imputation, making silent bfill contamination visible.
- **Tau calibration duration gate** — `calculate_cooling_time_constant()` in `src/physics_calibration.py` now requires HP-off blocks to span at least 2 hours before including their tau estimate in the weighted average, preventing short blocks (typical in underfloor systems) from systematically underestimating the room thermal time constant.

### Added
- **State-file fallback for all calibration parameters** — `calibrate_thermal_model_physics()` now resolves the active `ThermalStateManager` early and uses a `_state_fallback()` helper. When a calibration step cannot produce a value (e.g. no fireplace-active rows in the dataset), it uses the previously persisted value from `unified_thermal_state.json` instead of the hardcoded default, preserving any prior calibration result. If the state file also has no valid value, the `config.yaml`-editable default is used as the final fallback.
- **`cloud_factor_exponent` and `solar_decay_tau_hours` persisted to state file** — `set_calibrated_baseline()` in `unified_thermal_state.py` and `_get_default_state()` now include these two parameters so they survive restarts and are available as warm-start fallbacks on the next calibration run.

### Changed
- **PV `min_periods` raised from 5 to 15** — `calibrate_thermal_model_physics()` now requires at least 15 qualifying stable periods for PV heat-weight estimation, reducing sensitivity to occupancy-correlated noise when PV-active days are few.
- **All calibration parameters now editable in `config.yaml`** — `ThermalParameterConfig.get_default()` now reads from `config` module variables first (which are sourced from `config.yaml` / environment variables) before falling back to the hardcoded `DEFAULTS` dict. Added 7 new config vars to `src/config.py` that were previously missing: `HEAT_LOSS_COEFFICIENT`, `OUTLET_EFFECTIVENESS`, `DELTA_T_FLOOR`, `FP_DECAY_TIME_CONSTANT`, `ROOM_SPREAD_DELAY_MINUTES`, `CLOUD_FACTOR_EXPONENT`, `SOLAR_DECAY_TAU_HOURS`. Both `.env_sample` and `config.yaml` are updated with the two previously undocumented entries (`cloud_factor_exponent`, `solar_decay_tau_hours`).


### Added
- **Physics-Direct Calibration Path** (`src/physics_calibration_direct.py`): new `calibrate_thermal_model_physics()` function that estimates every thermal parameter analytically — no scipy optimizer, no MAE fitting.  Sequential decoupling derives each parameter after locking previous ones:
  1. HLC via `calibrate_hlc()` (OLS flow-meter regression)
  2. OE via per-window algebra from HP-only stable periods
  3. τ_room from log-linear OLS on HP-off cooling curves
  4. `pv_heat_weight` via residual energy balance on PV-on periods
  5. `fireplace_heat_weight` via residual energy balance on FP-on periods
  6. `tv_heat_weight` via residual energy balance on TV-on periods
  7. `solar_lag_minutes` via PV ↔ indoor-residual cross-correlation
  8. `delta_t_floor` via P25 percentile of (outlet − inlet)
  9. `slab_time_constant_hours` via 1-D grid search over [0.1, 4.0 h] (replaces scipy dependency)
  10. `fp_decay_time_constant` via existing log-linear OLS
  11. `room_spread_delay_minutes` via existing cross-correlation
  12. `cloud_factor_exponent` via log-OLS (when `CLOUD_COVER_CORRECTION_ENABLED`)
  13. `solar_decay_tau_hours` via existing log-linear OLS
- `CALIBRATION_METHOD` config variable (`"scipy"` default, or `"physics"`): selects the calibration path system-wide.
- `--calibrate-physics-direct` CLI flag to `src/main.py`: runs the physics-direct path explicitly, exits after calibration.
- Flag-file support in `src/main.py`: writing `/data/config/calibrate_physics_direct_flag` triggers the physics-direct path on next startup (same pattern as the existing HLC flag).
- Dashboard calibration method radio toggle in `dashboard/components/control.py`: "Scipy Optimizer" vs "Physics Direct" — selecting Physics Direct writes the `calibrate_physics_direct_flag`.
- 19 new unit tests in `tests/unit/test_physics_calibration_direct.py` covering all new analytical estimators.

### Changed
- `train_thermal_equilibrium_model()` in `src/physics_calibration.py` now accepts a `method` parameter (`"scipy"` or `"physics"`).  Existing callers are unaffected (default remains `"scipy"`).  When `CALIBRATION_METHOD="physics"` is set in config and `method="scipy"` is passed (the default), the config value takes precedence.
- `--calibrate-physics` CLI flag now respects `CALIBRATION_METHOD` from config rather than always running scipy.

## [0.2.26] - 2026-05-05

### Added
- **Predictive Pre-Cooling**: Forecast-driven overheating prevention that simulates passive indoor trajectory using PV and outdoor temperature forecasts. Starts cooling before the room overheats by shifting the binary-search target temperature down. Only active in cooling mode.
- New `OverheatingPredictor` class (`src/overheating_predictor.py`) with configurable guard thresholds, horizon, and lead time
- 7 new configuration parameters (`PRE_COOL_*`) for fine-tuning pre-cooling behavior
- Pre-cooling state persistence and HA sensor attributes (`pre_cool_active`, `pre_cool_peak_temp`, `pre_cool_peak_hour`)
- 37 unit tests covering predictor logic, mode isolation, guard thresholds, and integration scenarios

### Fixed
- **CI: Node.js 20 deprecation** — upgraded `actions/checkout@v4` to `@v6` in `auto-docs.yaml`
- **CI: AI API token error** — switched `auto-docs.yaml` and `ai-code-review.yaml` from `https://api.githubcopilot.com` to `https://models.inference.ai.azure.com` (GitHub Models); server-to-server tokens are not supported on the Copilot endpoint
- **Pre-cooling guard bypass for reactive cooling**: Room already above target now bypasses PV/outdoor guards — cooling activates even at night with no PV
- **PV forecast consistency**: Predictor now uses thermal-corrected `pv_forecast_{h}h` values consistently (was mixing raw electrical with thermal-corrected anchor)
- **Cloud cover key mismatch**: Predictor now reads per-hour `cloud_cover_forecast_{h}h` keys from features_dict (was reading nonexistent `avg_cloud_cover` key, always falling back to 50%)

## [0.2.25] - 2026-05-05

### Changed
- **Cooling test helper cleanup**: Refactored `tests/unit/test_heat_source_channels.py::make_context()` into an override-based helper so the new cooling regression coverage stays readable without a long multi-parameter test helper signature.

### Fixed
- **Cooling follow-up review fixes**: `HeatPumpChannel._learn_from_recent()` now learns cooling `delta_t_floor` from the positive magnitude of negative `delta_t` samples, so the learned floor does not collapse toward zero. `temperature_control.py` now includes `climate_mode` in both active and shadow `prediction_context` payloads so downstream channel routing keeps using cooling-specific logic during learning. Added regression tests for cooling HP+PV routing, `climate_mode` propagation, positive `delta_t_floor` learning, and RUNNING→RECOVERY gate behavior.
- **HP channel never learns in cooling mode**: `route_learning()` now short-circuits for cooling mode before the PV-isolation block, always routing a record to the HP channel. PV co-learns in parallel when active. Previously, sunny cooling days had PV always active, so `any_external_active` was always `True` and HP history stayed permanently empty.
- **HeatPumpChannel `_learn_from_recent()` mode-aware fixes**: Delta-t filter now uses `< -0.5` for cooling (was `> 0.5`, rejecting all cooling samples). Outlet-effectiveness gradient sign is negated for cooling (`-avg_error`) to correctly drive OE upward when the model under-predicts cooling. Added mode label to the self-learned debug log.
- **Trajectory steps ignored when `PV_TRAJ_SCALING_ENABLED=true` and forecast mode disabled**: Removed the `PV_TRAJ_SCALING_ENABLED` block that pre-mutated `config.TRAJECTORY_STEPS` to `PV_TRAJ_MAX_STEPS` before feature-building. `physics_features.py` already expands the forecast horizon via `_n_fc_full = max(TRAJECTORY_STEPS, PV_TRAJ_MAX_STEPS)` when `PV_TRAJ_FORECAST_MODE_ENABLED=true`, making the pre-mutation redundant when forecast mode is on and harmful (TRAJECTORY_STEPS never reset) when forecast mode is off.
- **`temperature_control.py` HP-active detection**: Made `heat_pump_active` inference mode-aware — cooling path checks `thermal_power_kw <= COOLING_MIN_THERMAL_POWER_KW` or `delta_t < -0.5`; heating path retains the original `>= HP_ACTIVE_MIN_POWER_KW` / `delta_t > 0.5` logic.
- **Cooling recovery gate deadlock resolved**: RUNNING→RECOVERY transition now uses `_is_heat_pump_active()` (the shared HP detection helper from `heat_source_channels`) instead of a dedicated `delta_t < -HP_ACTIVE_COOLING_DELTA_T` check. This reuses the same logic (thermal_power, delta_t, outlet-vs-inlet) as learning and temperature_control, removing the need for the separate `HP_ACTIVE_COOLING_DELTA_T` config constant. When the HP was already idle and the model wants outlet close to inlet (mild cooling demand), the gate stays in RUNNING and simply clamps outlet to inlet_temp. This prevents a deadlock where mild cooling need → RECOVERY, then RECOVERY→RUNNING also requires a 2K gap that is never met, leaving the HP permanently disabled.

### Added
- `HP_ACTIVE_COOLING_DELTA_T` config constant (default `0.5` K) — threshold for the cooling cycle gate to determine whether the HP was actively cooling in the previous cycle.

### Removed
- `HP_ACTIVE_COOLING_DELTA_T` config constant — replaced by reusing `_is_heat_pump_active()` from `heat_source_channels`, which already combines thermal_power, delta_t, and outlet-vs-inlet signals consistently with learning and temperature_control.

## [0.2.24] - 2026-05-04

### Changed
- **Runtime-replay epsilon tuning**: Finalized finite-difference epsilon calibration using sensitivity analysis and the calibration review notebook so each runtime-reachable parameter produces ΔT ≈ 0.1–0.3°C while remaining in the linear regime
  - `THERMAL_TIME_CONSTANT_EPSILON`: 2.0 → 0.2
  - `HEAT_LOSS_COEFFICIENT_EPSILON`: 0.005 → 0.008
  - `OUTLET_EFFECTIVENESS_EPSILON`: 0.05 → 0.1
  - `TV_HEAT_WEIGHT_EPSILON`: 0.05 → 0.1
  - `SLAB_TIME_CONSTANT_EPSILON`: 0.5 → 1.595
  - `SOLAR_LAG_EPSILON`: kept at 5.0 because the current runtime replay path cannot reach the target signal window (best sweep at 22.5 only yields ΔT ≈ 0.0097°C)
- **Consolidated epsilon constants**: Added `SOLAR_LAG_EPSILON` and `SLAB_TIME_CONSTANT_EPSILON` to `PhysicsConstants`; wrapper methods now reference constants instead of hardcoded values
- `_is_heat_pump_active()` signature: now reads `climate_mode` from context dict
- `_resolve_delta_t_floor()`: accepts optional `climate_mode` parameter for mode-aware behavior
- `predict_thermal_trajectory()`: accepts `climate_mode` kwarg, propagated through binary search
- `COOLING_DEFAULTS`: `pv_heat_weight` 0.0003 → 0.002, `slab_time_constant_hours` 0.8 → 3.19
- `COOLING_BOUNDS`: `slab_time_constant_hours` upper bound 2.5 → 8.0
- Cooling inlet guard replaced with full cooling cycle gate state machine
- `main.py` learning context: removed inline `heat_pump_active` calculation, uses `_is_heat_pump_active()` via `climate_mode` in context

### Added
- **Cooling cycle gate** (Bug 11): State machine with `RUNNING`/`RECOVERY` states prevents HP short-cycling in cooling mode using gradient-based transitions with existing `cooling_shutdown_margin_k` parameter
- **`TARGET_INDOOR_TEMP_COOLING_ENTITY_ID`** (Bug 5): Separate target temperature entity for cooling mode in `config.py`, `config.yaml`, `.env_sample`, and `config_adapter.py`
- **Early climate mode detection** (Bug 3): Climate mode determined before learning step so learning context uses correct mode
- Comprehensive cooling bugfix test suite (`test_cooling_bugfixes.py`) with 19 tests

### Fixed
- **Previous-cycle learning context after mode changes**: Persist `last_climate_mode` and `last_target_indoor_temp`, reuse them during next-cycle online learning, and switch the wrapper to the previous cycle's mode before feedback learning runs
- **Cooling forecast demand semantics in feature building**: `build_physics_features()` now accepts climate mode plus a resolved target override, uses the cooling target consistently, and computes forecast demand as `forecast - target` in cooling mode
- **HP active detection in cooling** (Bug 1): `_is_heat_pump_active()` now mode-aware — uses `HEATING_MIN_THERMAL_POWER_KW` (0.5) for heating, `COOLING_MIN_THERMAL_POWER_KW` (-0.5) for cooling; delta_t and outlet checks inverted for cooling
- **Slab model pump_on gate** (Bug 1b): Slab pump-on detection in `thermal_equilibrium_model.py` now works for cooling (outlet < t_slab, delta_t <= -1.0)
- **HP-OFF delta_t floor substitution** (Bug 1c): In cooling mode, HP-off detected when delta_t > -1.0 (not < 1.0), simulated delta_t is negative for binary search
- **PV surplus offset inverted in cooling** (Bug 6): High PV now lowers target (more cooling) instead of raising it
- **Price offset inverted in cooling** (Bug 7): Cheap electricity now lowers target in cooling mode
- **`heating_demand_forecast` hardcoded 21°C** (Bug 8/9): Replaced with actual `target_temp_f` from sensor data
- **Cooling `pv_heat_weight` 7× too low** (Bug 4): Set to 0.002 (same as heating — building property)
- **Cooling `slab_time_constant_hours` wrong** (Bug 2): Set to 3.19h (same as heating — same slab mass)
- **HP channel never learns in cooling**: All fixes combined enable HP learning in cooling mode (previously 0 history entries after 69 cycles)

## [0.2.23] - 2026-05-04

### Fixed
- Duplicate `env:` key in `.github/workflows/ai-code-review.yaml` (merged `PR_TITLE`/`PR_BODY` into the existing step `env:` block)

### Changed
- Updated GitHub Actions to Node.js 24-compatible versions: `actions/checkout` v4→v6, `docker/login-action` v3→v4, `docker/setup-qemu-action` v3→v4, `docker/setup-buildx-action` v3→v4, `docker/build-push-action` v5→v7

### Changed
- **Runtime-replay epsilon tuning**: Finalized finite-difference epsilon calibration using sensitivity analysis and the calibration review notebook so each runtime-reachable parameter produces ΔT ≈ 0.1–0.3°C while remaining in the linear regime
  - `THERMAL_TIME_CONSTANT_EPSILON`: 2.0 → 0.2
  - `HEAT_LOSS_COEFFICIENT_EPSILON`: 0.005 → 0.008
  - `OUTLET_EFFECTIVENESS_EPSILON`: 0.05 → 0.1
  - `TV_HEAT_WEIGHT_EPSILON`: 0.05 → 0.1
  - `SLAB_TIME_CONSTANT_EPSILON`: 0.5 → 1.595
  - `SOLAR_LAG_EPSILON`: kept at 5.0 because the current runtime replay path cannot reach the target signal window (best sweep at 22.5 only yields ΔT ≈ 0.0097°C)
- **Consolidated epsilon constants**: Added `SOLAR_LAG_EPSILON` and `SLAB_TIME_CONSTANT_EPSILON` to `PhysicsConstants`; wrapper methods now reference constants instead of hardcoded values
- `_is_heat_pump_active()` signature: now reads `climate_mode` from context dict
- `_resolve_delta_t_floor()`: accepts optional `climate_mode` parameter for mode-aware behavior
- `predict_thermal_trajectory()`: accepts `climate_mode` kwarg, propagated through binary search
- `COOLING_DEFAULTS`: `pv_heat_weight` 0.0003 → 0.002, `slab_time_constant_hours` 0.8 → 3.19
- `COOLING_BOUNDS`: `slab_time_constant_hours` upper bound 2.5 → 8.0
- Cooling inlet guard replaced with full cooling cycle gate state machine
- `main.py` learning context: removed inline `heat_pump_active` calculation, uses `_is_heat_pump_active()` via `climate_mode` in context

### Added
- **Cooling cycle gate** (Bug 11): State machine with `RUNNING`/`RECOVERY` states prevents HP short-cycling in cooling mode using gradient-based transitions with existing `cooling_shutdown_margin_k` parameter
- **`TARGET_INDOOR_TEMP_COOLING_ENTITY_ID`** (Bug 5): Separate target temperature entity for cooling mode in `config.py`, `config.yaml`, `.env_sample`, and `config_adapter.py`
- **Early climate mode detection** (Bug 3): Climate mode determined before learning step so learning context uses correct mode
- Comprehensive cooling bugfix test suite (`test_cooling_bugfixes.py`) with 19 tests

### Fixed
- **Previous-cycle learning context after mode changes**: Persist `last_climate_mode` and `last_target_indoor_temp`, reuse them during next-cycle online learning, and switch the wrapper to the previous cycle's mode before feedback learning runs
- **Cooling forecast demand semantics in feature building**: `build_physics_features()` now accepts climate mode plus a resolved target override, uses the cooling target consistently, and computes forecast demand as `forecast - target` in cooling mode
- **HP active detection in cooling** (Bug 1): `_is_heat_pump_active()` now mode-aware — uses `HEATING_MIN_THERMAL_POWER_KW` (0.5) for heating, `COOLING_MIN_THERMAL_POWER_KW` (-0.5) for cooling; delta_t and outlet checks inverted for cooling
- **Slab model pump_on gate** (Bug 1b): Slab pump-on detection in `thermal_equilibrium_model.py` now works for cooling (outlet < t_slab, delta_t <= -1.0)
- **HP-OFF delta_t floor substitution** (Bug 1c): In cooling mode, HP-off detected when delta_t > -1.0 (not < 1.0), simulated delta_t is negative for binary search
- **PV surplus offset inverted in cooling** (Bug 6): High PV now lowers target (more cooling) instead of raising it
- **Price offset inverted in cooling** (Bug 7): Cheap electricity now lowers target in cooling mode
- **`heating_demand_forecast` hardcoded 21°C** (Bug 8/9): Replaced with actual `target_temp_f` from sensor data
- **Cooling `pv_heat_weight` 7× too low** (Bug 4): Set to 0.002 (same as heating — building property)
- **Cooling `slab_time_constant_hours` wrong** (Bug 2): Set to 3.19h (same as heating — same slab mass)
- **HP channel never learns in cooling**: All fixes combined enable HP learning in cooling mode (previously 0 history entries after 69 cycles)

## [0.2.22] - 2026-05-03

### Fixed
- **Cooling inlet guard** — in cooling mode, when the binary search converges to an outlet temperature within `MIN_COOLING_DELTA_K` of the actual inlet (return-water) temperature, the NIBE compressor cannot operate — the gap is too small. Previously the impossible setpoint was sent as-is, causing the heat pump to short-cycle or reject the command.
  - `src/model_wrapper.py` (`_calculate_required_outlet_temp`): the binary search upper bound is now tightened with `inlet − MIN_COOLING_DELTA_K` when `inlet_temp` is available in features, in addition to the existing `indoor − MIN_COOLING_DELTA_K` proxy.
  - `src/model_wrapper.py` (`calculate_optimal_outlet_temp`): new post-search **inlet guard** — when the result is `> inlet − MIN_COOLING_DELTA_K`, the outlet is clamped to `inlet_temp` so the compressor stays idle (circulator only). The HP idle signal is `outlet = inlet` (supply water at return temperature = no compressor work needed).
  - 6 new tests in `tests/unit/test_cooling_mode.py` covering: gap too small → clamp, gap sufficient → pass-through, exact boundary → pass-through, heating mode not affected, inlet unavailable → pass-through, binary search bound tightened by inlet.
- **State file reload on both heating↔cooling transitions** — previously operational state (`last_final_temp`, `setpoint_hold_cycles_remaining`, etc.) was only reloaded from the new file when switching TO cooling. Switching FROM cooling BACK TO heating left `state` stale (still pointing at the cooling file's data).
  - `src/main.py`: captures `_prev_state_manager` before `set_climate_mode()` and reloads `state` whenever `_active_state_manager is not _prev_state_manager`, covering both directions of the transition.
- **HLC calibration `window_size` validation** — if `HLC_WINDOW_SIZE_ROWS` was misconfigured to 0 or a negative value, `calibrate_hlc()` would raise a `ValueError` from `range()` (step must not be zero). Added an explicit guard that resets the value to the default (12) and logs a warning.
  - `src/hlc_learner.py`: clamp `window_size` to `max(1, window_size)` with a warning log.
- **"Sliding window" wording corrected** — `calibrate_hlc()` processes data in non-overlapping blocks (stride == window size), not a sliding window. The misleading description has been updated in:
  - `src/config.py`: comment for `HLC_WINDOW_SIZE_ROWS`
  - `ml_heating_underfloor/config.yaml`: inline comment for `hlc_window_size_rows`
  - `ml_heating_underfloor/translations/en.yaml`: UI description for `hlc_window_size_rows`
- **Cooling state isolation** — operational state, blocking state, and end-of-cycle saves were always written to the heating `unified_thermal_state.json` even during cooling-mode cycles, because `state_manager.save_state()` / `load_state()` were hardwired to the heating singleton (`get_thermal_state_manager()`).
  - `src/state_manager.py`: `load_state()` and `save_state()` now accept an optional `state_manager` parameter (defaults to the heating singleton so all existing callers are unaffected).
  - `src/main.py`: At the top of each cycle `_active_state_manager` is resolved from the wrapper's current mode manager; all three `save_state()` call sites pass `state_manager=_active_state_manager`. When cooling mode is detected, operational state is immediately reloaded from the cooling file.
  - `src/physics_calibration.py`: `train_thermal_equilibrium_model()`, `optimize_thermal_parameters()`, and `backup_existing_calibration()` each accept an optional `state_manager` parameter so calibration results can be directed to the correct file.
  - `src/main.py`: `HLCSessionLearner.apply_to_thermal_state()` call now passes `thermal_state_manager=_active_state_manager` so HLC updates go to the active mode's file.
  - `dashboard/data_service.py`: `load_thermal_state()` and `get_state_file_info()` automatically switch to the cooling state file when it is detected as more recently modified than the heating file (cooling mode active heuristic). New helpers `_find_cooling_state_file()` and `_is_cooling_mode_active()` encapsulate the detection logic.

### Added
- **HLC calibration quality improvements** — 9 targeted fixes to `calibrate_hlc()` in `src/hlc_learner.py`:
  - **Fix 1**: Date range in log and return dict now shows actual datetime strings (uses `_time` column) instead of integer indices after `reset_index`
  - **Fix 2**: New `HLC_MIN_FLOW_RATE_LPM` config gate (default 0.5 L/min) rejects low/zero-flow windows before thermal-power computation, preventing forward-filled standby rows from passing quality filters
  - **Fix 3**: Explicit warning when `target_temp` column is absent (indoor_far_from_target and low_heating_demand quality gates disabled)
  - **Fix 4**: Per-window timestamp-continuity check rejects windows that straddle a `> 10 min` time gap in the `_time` column
  - **Fix 5**: Three fit-quality metrics now logged and returned: standard R², FTO-R² (forced-through-origin), and Pearson r between Q and ΔT
  - **Fix 6**: `physics_calibration.py` warns when quality-gate columns (`defrost`, `tv`, `dhw`, `fireplace`) are bfill-filled for > 24 h at the dataset start — the corresponding rejection filter is silently inactive for that period
  - **Fix 7**: New `HLC_WINDOW_SIZE_ROWS` config var (default 12 = 60 min) for the calibration window size, replacing the hardcoded 20-minute (4-row) window
  - **Fix 8**: Optional with-intercept regression diagnostic via `HLC_REGRESSION_INTERCEPT=true` — fits `Q = HLC×ΔT + Q0` and logs Q0 as a contamination indicator
  - **Fix 9**: `HLC_MIN_THERMAL_POWER_KW` promoted to `HEATING_MIN_THERMAL_POWER_KW` (default 0.5 kW), shared across HLC calibration, physics calibration, and session learner
- **Thermal power gate standardisation** — replaced all hardcoded `0.5 kW` and `> 0` thermal-power comparisons with shared config vars:
  - `HEATING_MIN_THERMAL_POWER_KW = 0.5` — calibration quality gate applied in `hlc_learner.py` (calibration + session learner) and `physics_calibration.py` (7 call sites: slab tau, HP-off detection, direct heat loss, `_filter_hp_only_periods`, delta-T floor)
  - `COOLING_MIN_THERMAL_POWER_KW = -0.5` — reserved for cooling-side calibration quality gates (thermal power is negative in cooling mode)
  - `HP_ACTIVE_MIN_POWER_KW = 0.05` — runtime HP-running noise-floor check in `heat_source_channels._is_heat_pump_active()` and `temperature_control._perform_learning()`
- New config vars: `HLC_WINDOW_SIZE_ROWS`, `HLC_MIN_FLOW_RATE_LPM`, `HLC_REGRESSION_INTERCEPT`, `HEATING_MIN_THERMAL_POWER_KW`, `COOLING_MIN_THERMAL_POWER_KW`, `HP_ACTIVE_MIN_POWER_KW`
- All new vars synchronised in `ml_heating_underfloor/config.yaml` (options + schema), `.env_sample`, and `ml_heating_underfloor/translations/en.yaml` (tooltips)
- Return dict of `calibrate_hlc` now includes `r2_fto` and `r_pearson` fields
- 4 new unit tests in `tests/unit/test_hlc_learner.py` covering: datetime date_range, high-R² on perfect linear data, standby window rejection, missing target_temp warning

## [0.2.21] - 2026-05-02

### Fixed
- **Cooling-mode state contamination**: `EnhancedModelWrapper` and `ThermalEquilibriumModel` always used the heating-mode state manager (`unified_thermal_state.json`), so prediction records, learning parameter adjustments, and channel states written during cooling cycles contaminated the heating file. Each mode now uses its own state manager: `_heating_state_manager` (heating JSON) and `_cooling_state_manager` (cooling JSON). `set_climate_mode()` swaps the active `thermal_model`, `state_manager`, `prediction_metrics`, and reloads `cycle_count` from the correct file. `ThermalEquilibriumModel.__init__` now accepts an optional `state_manager` injection; the new `_get_state_manager()` helper returns the injected manager or falls back to the heating singleton, replacing all four inline `get_thermal_state_manager()` call-sites inside the model.
- **HLC calibration `Missing required columns: {'indoor_temp'}`**: `calibrate_hlc()` in `hlc_learner.py` previously used keyword-based heuristics (e.g. "indoor" + "temp") to identify DataFrame columns, which silently failed for non-English entity IDs such as `rt_mittelwert`. The function now uses the shared `fetch_historical_data_for_calibration()` helper from `physics_calibration.py` (same strategy as model calibration), which respects `TRAINING_DATA_SOURCE` and performs HA history fallback/supplement in auto mode. Column identification uses `config.*_ENTITY_ID.split(".", 1)[-1]` — the exact short names produced by InfluxDB and HA history, with no language assumptions.

## [0.2.20] - 2026-05-02

### Fixed
- Dashboard: replaced deprecated `use_container_width` parameter with `width='stretch'` in all `st.plotly_chart()` and `st.dataframe()` calls (`performance.py`, `backup.py`, `overview.py`)
- Dashboard: replaced non-existent `supervisorctl` subprocess calls in `control.py` with signal-based process management (`os.kill(pid, SIGTERM)`) so the HLC Calibrate, Restart, and Stop buttons work correctly in the containerised environment; `start_ml_system()` now returns an informative message instead of raising a `FileNotFoundError`
- `app.py`: moved `st.set_page_config()` to be the first Streamlit command in `main()`; removed a `st.write()` call from `setup_ingress_config()` that violated this requirement and caused a crash when running under HA ingress
- `health.py`: replaced `timedelta.seconds` with `timedelta.total_seconds()` in `check_ml_system()` so log files older than 24 h no longer falsely appear as "active"
- `control.py`: added `os.makedirs('/data/config', exist_ok=True)` in `trigger_model_recalibration()` and `save_config_changes()` to prevent `FileNotFoundError` when the config directory does not yet exist
- `data_service.py`: use `datetime.now(timezone.utc)` when `last_run_time` carries timezone info and `datetime.now()` when it is naive, so the age calculation is always correct regardless of UTC offset; added two regression tests for UTC-offset timestamps
- `control.py`: replaced `pgrep -f src.main` subprocess call with a direct `/proc` filesystem scan so that the `procps` package is not required in the Alpine container
- `control.py`: updated `stop_ml_system()` docstring and UI message to accurately describe that SIGTERM to the ML backend triggers the whole add-on to restart via `run.sh wait -n`
- `backup.py`: replaced all placeholder download stubs with real `st.download_button` calls for state file, backup ZIP, and export JSON downloads; state file download now resolves the path via `_find_state_file()` (honours `UNIFIED_STATE_FILE` env-var and `*_shadow` variants) instead of a hardcoded `/data/models` path
- `backup.py`: added `render_view_details_interface()` function and wired it into `render_backup()` so the "View Details" button actually renders backup metadata
- `backup.py`: added `render_delete_interface()` function and wired it into `render_backup()` so the "Delete" button presents a confirmation dialog and physically removes the backup file

## [0.2.19] - 2026-05-01

### Added
- **Historical HLC Calibration**: New `calibrate_hlc()` function fetches historical data from InfluxDB, filters stable HP-only periods, and runs OLS regression to estimate building heat loss coefficient
- **`--calibrate-hlc` CLI argument**: One-shot HLC calibration from historical data and exit
- **HLC calibration flag detection**: Main loop detects `/data/config/hlc_calibrate_flag` at startup and runs calibration automatically
- **Dashboard "Calibrate HLC" button**: Writes flag file and restarts the ML system to trigger HLC calibration
- **Cold start file creation**: `HLCSessionLearner.load_day_records()` now creates an empty stub file when no session file exists
- **HLC calibration config params**: `HLC_CALIBRATION_LOOKBACK_HOURS` (default 720) and `HLC_CALIBRATION_MIN_PERIODS` (default 20)

### Removed
- **Online HLC Learner**: Removed `HLCLearner` class and `HLCWindow` dataclass — replaced by day-level session learner and historical calibration
- **Online HLC config params**: Removed `HLC_LEARNER_ENABLED`, `HLC_WINDOW_MINUTES`, `HLC_CYCLES_PER_WINDOW_MIN_FRAC`, `HLC_MIN_WINDOWS`, `HLC_MAX_WINDOWS`, `HLC_MAX_UPDATE_FRACTION` from config, config.yaml, config_adapter, and translations

### Changed
- **`_build_cycle()` extracted as module-level function**: Previously `HLCLearner._build_cycle()` static method, now shared by `HLCSessionLearner`
- **main.py HLC push_cycle simplified**: Single session learner block instead of dual online + session blocks
- **Tests rewritten**: `test_hlc_learner.py` now tests `_build_cycle()`, `calibrate_hlc()`, and `HLCCycle` instead of removed classes

### Fixed
- **Shared HLC validation params restored**: 6 validation gate params (`HLC_PV_MAX_W`, `HLC_MAX_INDOOR_DELTA`, `HLC_MAX_TREND`, `HLC_OUTDOOR_TEMP_MIN`, `HLC_OUTDOOR_TEMP_MAX`, `HLC_MIN_HEATING_DEMAND_K`) were accidentally removed with the online learner but are used by `_close_day()` and `calibrate_hlc()` via `getattr()` — now restored under "HLC Validation Gates" section
- **Greedy column name matching in `calibrate_hlc()`**: Derived columns (e.g. `indoor_temp_delta_60m`) could overwrite base temperature mappings; now uses `setdefault()` and skips columns containing delta/lag/diff/trend/gradient/forecast
- **Uncapped HLC written to thermal state**: `calibrate_hlc()` now rejects estimates outside [0.01, 2.0] kW/K to prevent physically implausible values from corrupting the model
- **Flag file removal race**: If `/data/config/hlc_calibrate_flag` cannot be removed, calibration is skipped with an error log instead of running on every restart
- **Missing indoor trend gate in `calibrate_hlc()`**: Added first-to-last indoor temperature change check (max_trend) to match the session learner's quality gates

## [0.2.18] - 2026-05-01

### Added
- **Historical HLC Calibration**: New `calibrate_hlc()` function fetches historical data from InfluxDB, filters stable HP-only periods, and runs OLS regression to estimate building heat loss coefficient
- **`--calibrate-hlc` CLI argument**: One-shot HLC calibration from historical data and exit
- **HLC calibration flag detection**: Main loop detects `/data/config/hlc_calibrate_flag` at startup and runs calibration automatically
- **Dashboard "Calibrate HLC" button**: Writes flag file and restarts the ML system to trigger HLC calibration
- **Cold start file creation**: `HLCSessionLearner.load_day_records()` now creates an empty stub file when no session file exists
- **HLC calibration config params**: `HLC_CALIBRATION_LOOKBACK_HOURS` (default 720) and `HLC_CALIBRATION_MIN_PERIODS` (default 20)

### Removed
- **Online HLC Learner**: Removed `HLCLearner` class and `HLCWindow` dataclass — replaced by day-level session learner and historical calibration
- **Online HLC config params**: Removed `HLC_LEARNER_ENABLED`, `HLC_WINDOW_MINUTES`, `HLC_CYCLES_PER_WINDOW_MIN_FRAC`, `HLC_MIN_WINDOWS`, `HLC_MAX_WINDOWS`, `HLC_MAX_UPDATE_FRACTION` from config, config.yaml, config_adapter, and translations

### Changed
- **`_build_cycle()` extracted as module-level function**: Previously `HLCLearner._build_cycle()` static method, now shared by `HLCSessionLearner`
- **main.py HLC push_cycle simplified**: Single session learner block instead of dual online + session blocks
- **Tests rewritten**: `test_hlc_learner.py` now tests `_build_cycle()`, `calibrate_hlc()`, and `HLCCycle` instead of removed classes

### Fixed
- **Shared HLC validation params restored**: 6 validation gate params (`HLC_PV_MAX_W`, `HLC_MAX_INDOOR_DELTA`, `HLC_MAX_TREND`, `HLC_OUTDOOR_TEMP_MIN`, `HLC_OUTDOOR_TEMP_MAX`, `HLC_MIN_HEATING_DEMAND_K`) were accidentally removed with the online learner but are used by `_close_day()` and `calibrate_hlc()` via `getattr()` — now restored under "HLC Validation Gates" section
- **Greedy column name matching in `calibrate_hlc()`**: Derived columns (e.g. `indoor_temp_delta_60m`) could overwrite base temperature mappings; now uses `setdefault()` and skips columns containing delta/lag/diff/trend/gradient/forecast
- **Uncapped HLC written to thermal state**: `calibrate_hlc()` now rejects estimates outside [0.01, 2.0] kW/K to prevent physically implausible values from corrupting the model
- **Flag file removal race**: If `/data/config/hlc_calibrate_flag` cannot be removed, calibration is skipped with an error log instead of running on every restart
- **Missing indoor trend gate in `calibrate_hlc()`**: Added first-to-last indoor temperature change check (max_trend) to match the session learner's quality gates

## [0.2.17] - 2026-04-30

### Added
- **Day-Level HLC Session Learner** (`HLCSessionLearner` class in `src/hlc_learner.py`): accumulates HP cycles per calendar day, validates each day against the same quality gates as the existing 60-min HLC learner, and persists validated `DayRecord`s to a rolling JSON file. OLS regression over stored day records produces a multi-day HLC estimate that survives process restarts.
- `DayRecord` dataclass with fields: `date`, `mean_thermal_power_kw`, `mean_delta_t`, `n_cycles`, `outdoor_temp_mean`, `indoor_temp_mean`, `avg_power_w` (mean thermal power in Watts = mean_thermal_power_kw × 1000).
- 6 new configuration variables: `HLC_SESSION_ENABLED`, `HLC_SESSION_FILE`, `HLC_SESSION_MIN_CYCLES`, `HLC_SESSION_MAX_DAYS`, `HLC_SESSION_MIN_DAYS`, `HLC_SESSION_MAX_UPDATE_FRACTION`. `HLC_SESSION_FILE` defaults to the same directory as `UNIFIED_STATE_FILE`.
- Tooltip descriptions for all 6 new config parameters in `ml_heating_underfloor/translations/en.yaml`.
- 18 unit tests in `tests/unit/test_hlc_session_learner.py` covering `DayRecord`, no-HP-activity guard, minimum-cycle rejection, day rollover, load/save round-trip, OLS correctness, and apply-to-thermal-state capping.

## [0.2.16] - 2026-04-29

### Added
- Comprehensive test coverage improvements: 161 new unit tests across 5 modules
  - `tests/unit/test_thermal_constants.py`: `ThermalUnits`, `ThermalParameterValidator`, and convenience function coverage (55% → 98%)
  - `tests/unit/test_prediction_metrics_extended.py`: file I/O, 24h window methods, simplified accuracy breakdown, state-manager integration (63% → 84%)
  - `tests/unit/test_ha_history_service_extended.py`: `_build_entity_map`, duplicate timestamp handling, edge cases (75% → 90%)
  - `tests/unit/test_adaptive_fireplace_learning_extended.py`: `get_enhanced_fireplace_features`, `get_learning_summary`, integration helper (73% → 89%)
  - `tests/unit/test_multi_heat_source_physics_extended.py`: `enhance_physics_features_with_heat_sources`, `_encode_heat_source` (72% → 81%)
- Overall test count increased from 785 to 945 passing tests; overall source coverage improved from 74% to 77%

### Changed
- **`pv_scalar` calculation in binary search** (`src/model_wrapper.py`): reverted the stateful EMA back to the rolling-window average (`mean(pv_power_history)`). End-of-sun override: when `pv_forecast_electrical_1h` (fallback `pv_forecast_1h`) ≤ `PV_TRAJ_ZERO_W`, the rolling window is cleared and `pv_scalar` snaps to `pv_now` so the binary search plans without stale high averages. No new stateful attribute; `PV_SCALAR_EMA_ALPHA` removed.
- **PV surplus CHEAP offset** (`src/model_wrapper.py`): replaced binary on/off at `PV_SURPLUS_CHEAP_THRESHOLD_W` with a linear soft-ramp over a configurable `PV_SURPLUS_CHEAP_RAMP_W` band below the threshold. In the ramp zone `[threshold - ramp_w, threshold]` the offset scales from 0 to `PRICE_TARGET_OFFSET`; below the ramp floor offset is 0; at or above threshold full offset applies. The `new_adjusted > target_adjusted` guard is preserved.
- **Overshoot dampening numerator** (`src/model_wrapper.py`): increased from `0.4` to `1.0` in `overshoot_dampening = 1.0 / max(slab_tau, 1.0)`. Pull-back correction is 2.5× stronger when overshoot is detected. The `/ slab_tau` denominator still protects slow slabs from oscillation.

### Added
- `PV_SURPLUS_CHEAP_RAMP_W` config variable (default equals `PV_SURPLUS_CHEAP_THRESHOLD_W`, in `src/config.py`) — controls the blend-zone width for the soft-ramp CHEAP offset.

### Removed
- `PV_SCALAR_EMA_ALPHA` config variable (`src/config.py`) — EMA replaced by rolling-window average.

## [0.2.15] - 2026-04-28

### Added
- `PV_TRAJ_FORECAST_RESCUE_ENABLED` config flag (default `true`): when a passing rain cloud drops `pv_now` below `PV_TRAJ_THRESHOLD_W`, the forecast-driven trajectory mode stays active if at least `PV_TRAJ_MIN_STEPS` forecast hours still exceed the threshold — preventing an abrupt collapse of the pre-heat plan.

### Fixed
- `physics_features.py` now fetches forecasts up to `PV_TRAJ_MAX_STEPS` hours (instead of only `TRAJECTORY_STEPS` hours) when `PV_TRAJ_FORECAST_MODE_ENABLED=true`. Previously `pv_forecast_5h … pv_forecast_12h` were always 0.0 W (= "night"), artificially capping the planning horizon at `TRAJECTORY_STEPS` even when the forecast showed many remaining solar hours.

## [0.2.14] - 2026-04-28

### Removed
- Classic PV trajectory scaling mode (pv_ratio × time-of-day factor formula) including morning/midday/afternoon/night factors, system KWP normalisation, and seasonal KWP scaling. The forecast-driven mode is now the only available trajectory scaling algorithm.
- `PV_TRAJ_SCALING_ENABLED` config flag — no longer required. Forecast-driven trajectory is enabled directly via `PV_TRAJ_FORECAST_MODE_ENABLED`.
- Config parameters: `PV_TRAJ_SYSTEM_KWP`, `PV_TRAJ_MORNING_FACTOR`, `PV_TRAJ_MIDDAY_FACTOR`, `PV_TRAJ_AFTERNOON_FACTOR`, `PV_TRAJ_NIGHT_FACTOR`, `PV_TRAJ_SEASONAL_SCALING_ENABLED`, `PV_TRAJ_LATITUDE`, `PV_TRAJ_SEASONAL_MIN_FACTOR`.

### Changed
- `compute_forecast_driven_trajectory_steps()` now adds `PV_TRAJ_MIN_STEPS` to the count of remaining solar hours before clamping (`steps = clamp(remaining_pv_hours + MIN_STEPS, MIN, MAX)`). This reserves the minimum trajectory window for the post-sunset period, giving a fuller planning horizon (e.g. 9 solar hours + 4 MIN_STEPS → 13 → clamped to MAX 12).
- `compute_dynamic_trajectory_steps()` now gates on `PV_TRAJ_FORECAST_MODE_ENABLED` directly (was previously gated by `PV_TRAJ_SCALING_ENABLED` with an inner check for `PV_TRAJ_FORECAST_MODE_ENABLED`). When disabled it returns the static `TRAJECTORY_STEPS` value unchanged.
- Documentation (PARAMETER_REFERENCE.md, config.yaml help texts, .env_sample, translations/en.yaml) updated to reflect removal of classic mode parameters.

## [0.2.13] - 2026-04-28

### Added
- **Forecast-Driven Dynamic Trajectory Mode**: New `PV_TRAJ_FORECAST_MODE_ENABLED` option that replaces the `pv_ratio × tod_factor` formula with a forecast-driven algorithm. When enabled, trajectory steps equal the number of consecutive forecast hours with PV above `PV_TRAJ_ZERO_W` (50 W default), giving a long planning horizon in the morning that shrinks naturally toward sunset without any time-of-day factor or kWp normalisation. Requires `PV_TRAJ_SCALING_ENABLED=true`.
- `PV_TRAJ_THRESHOLD_W` (default 3000 W): minimum current PV to activate forecast mode.
- `PV_TRAJ_ZERO_W` (default 50 W): PV threshold below which a forecast slot counts as night.
- `PV_TRAJ_DISABLE_PRICE_IN_FORECAST_MODE` (default true): suppress electricity price target offset while forecast trajectory is active.
- `compute_forecast_driven_trajectory_steps()` and `is_forecast_trajectory_active()` public functions in `src/pv_trajectory.py`.
- 17 new unit tests in `TestForecastDrivenTrajectorySteps` covering all activation/deactivation paths, night mode, step clamping, and delegation from `compute_dynamic_trajectory_steps`.
- UI descriptions (`name` + `description`) added to `translations/en.yaml` for all 16 previously undocumented parameters: 12 Online HLC Learner params (`hlc_*`) and 4 Forecast-Driven Trajectory params (`pv_traj_forecast_mode_enabled`, `pv_traj_threshold_w`, `pv_traj_zero_w`, `pv_traj_disable_price_in_forecast_mode`).

## [0.2.12] - 2026-04-27

### Added
- **Online HLC Learner** (`src/hlc_learner.py`): new `HLCLearner` class that accumulates validated 60-minute windows of live HP-only, near-equilibrium cycle data and runs OLS regression (Q_hp = HLC × ΔT) to estimate the building's Heat Loss Coefficient in kW/K. Disabled by default (`HLC_LEARNER_ENABLED=false`). When enabled it pushes data from `main.py` every control cycle and can apply the resulting estimate to the unified thermal state baseline.
- Twelve new config variables for the HLC learner: `HLC_LEARNER_ENABLED`, `HLC_WINDOW_MINUTES`, `HLC_CYCLES_PER_WINDOW_MIN_FRAC`, `HLC_PV_MAX_W`, `HLC_MAX_INDOOR_DELTA`, `HLC_MAX_TREND`, `HLC_OUTDOOR_TEMP_MIN`, `HLC_OUTDOOR_TEMP_MAX`, `HLC_MIN_HEATING_DEMAND_K`, `HLC_MIN_WINDOWS`, `HLC_MAX_WINDOWS`, `HLC_MAX_UPDATE_FRACTION`.
- 46 unit tests in `tests/unit/test_hlc_learner.py` covering window validation (all rejection paths), OLS regression accuracy, cap logic, rolling-window eviction, and end-to-end push/estimate flow.

## [0.2.11] - 2026-04-26

### Added
- **Parameter documentation**: Added `ml_heating_underfloor/translations/en.yaml` with human-readable names and descriptions for all ~120 add-on configuration parameters, displayed in the Home Assistant Configuration tab. Added `docs/PARAMETER_REFERENCE.md` with the full parameter reference (all 30 sections, defaults, ranges, and guidance). Updated `README.md` with a new Configuration Reference section linking to the full reference.
- **Seasonal PV KWP Scaling**: New `seasonal_kwp_factor()` function in `src/pv_trajectory.py` scales the effective PV peak by the ratio of today's maximum solar elevation to the summer-solstice maximum. This normalises PV production so that a clear winter day (full output for the season) correctly maps to `pv_ratio=1.0`, giving the trajectory optimizer a full planning horizon even in winter.
- New config vars `PV_TRAJ_SEASONAL_SCALING_ENABLED` (default `false`), `PV_TRAJ_LATITUDE` (default `51.0`), and `PV_TRAJ_SEASONAL_MIN_FACTOR` (default `0.1`) in `src/config.py`, `ml_heating_underfloor/config.yaml`, `config_adapter.py`, `.env`, and `.env_sample`.
- 13 new unit tests in `TestSeasonalKwpFactor` and `TestComputeDynamicStepsWithSeasonal` in `tests/unit/test_pv_trajectory.py`.

### Changed
- **Config synchronization**: `.env` and `.env_sample` reorganised into 16 labelled sections aligned with `config.yaml` section headings. All duplicate parameter blocks removed from `.env`. Missing params added to all three config files: `TREND_DECAY_TAU_HOURS`, `PV_ROOM_DECAY_MULTIPLIER`, `DECAY_CANCEL_MARGIN`, `OUTLET_SMOOTHING_ALPHA`, `OUTLET_SMOOTHING_BYPASS`, `MIN_SETPOINT_HOLD_CYCLES`, `DEFROST_RECOVERY_GRACE_MINUTES`, `TRAINING_DATA_SOURCE`, all `PV_TRAJ_*` trajectory scaling params, `UNIFIED_STATE_FILE_COOLING`.
- `ml_heating_underfloor/config.yaml`: added `trend_decay_tau_hours`, `pv_room_decay_multiplier`, `decay_cancel_margin`, seasonal trajectory scaling options, and their schema entries.
- `config_adapter.py`: added mappings for `TREND_DECAY_TAU_HOURS`, `PV_ROOM_DECAY_MULTIPLIER`, `DECAY_CANCEL_MARGIN`, and the three seasonal scaling vars. Removed deprecated `safety_max_temp`/`safety_min_temp` validation dead code.

### Removed
- **`ELECTRICITY_PRICE_ENTITY_ID`** config var removed from all config surfaces (`src/config.py`, `.env`, `.env_sample`, `ml_heating_underfloor/config.yaml`, `config_adapter.py`). Prices are fetched exclusively via the `tibber.get_prices` HA service call through `PriceOptimizer.refresh_prices_if_needed()` — a sensor entity is not needed or polled.
- **`HAClient.get_electricity_price()`** method removed from `src/ha_client.py`. This method was already marked deprecated, was never called by any production code path, and relied on `ELECTRICITY_PRICE_ENTITY_ID`.

## [0.2.10] - 2026-04-25

### Added
- Extended trajectory horizon from 6 to up to 12 hours: `TRAJECTORY_STEPS` env var now accepted up to 12 (previously 8 via HA addon validation)
- `src/ha_client.py`: `get_hourly_forecast()`, `get_hourly_cloud_cover()`, and `get_calibrated_hourly_forecast()` now fetch up to `TRAJECTORY_STEPS` hourly slots from the HA weather API instead of hard-coding 6
- `src/physics_features.py`: `temp_forecast_{h}h`, `pv_forecast_{h}h`, and `cloud_cover_forecast_{h}h` feature keys are now generated dynamically up to `TRAJECTORY_STEPS` via a loop (previously hard-coded 1h–6h)
- `src/prediction_context.py`: forecast and fallback arrays are now `TRAJECTORY_STEPS` elements long; the cycle-aligned slot selection uses a general formula `min(round(cycle_hours), TRAJECTORY_STEPS) - 1` replacing the previous 6-branch if/elif ladder
- `src/model_wrapper.py`: forecast display dict for multi-horizon outlet-temp predictions is now built dynamically up to `TRAJECTORY_STEPS` steps; average divisor updated accordingly
- `src/forecast_analytics.py`: fallback strategy dict in `get_forecast_fallback_strategy()` and trend computation in `calculate_thermal_forecast_impact()` respect `TRAJECTORY_STEPS`; `[3]` hard-codes replaced with `[-1]`
- 13 new unit tests in `tests/unit/test_trajectory_12h.py` covering every pipeline layer at 12-hour horizon
- PV surplus CHEAP override (`PV_SURPLUS_CHEAP_ENABLED`, `PV_SURPLUS_CHEAP_THRESHOLD_W`): when current PV ≥ threshold the binary-search target is raised by `+PRICE_TARGET_OFFSET`, treating solar surplus identically to a cheap Tibber period
- Minimum setpoint hold (`MIN_SETPOINT_HOLD_CYCLES`): once a setpoint is emitted it is held for at least this many cycles before the optimizer may produce a new value; `setpoint_hold_cycles_remaining` persisted in `SystemState`
- Dynamic trajectory scaling (`PV_TRAJ_SCALING_ENABLED`): new module `src/pv_trajectory.py` with `compute_dynamic_trajectory_steps()` — each cycle, `TRAJECTORY_STEPS` and `MIN_SETPOINT_HOLD_CYCLES` are overridden based on actual PV power relative to `PV_TRAJ_SYSTEM_KWP` and time-of-day factors (morning 0.5 / midday 1.0 / afternoon 0.75 / night 0.0); more solar → longer horizon → bolder pre-heating commitment
- 6 new tests in `TestPvSurplusCheapOverride`, 21 new tests in `tests/unit/test_pv_trajectory.py` covering all time windows, boundary cases, 15 kWp example, and misconfiguration handling

### Changed
- `ml_heating_underfloor/config.yaml`: `trajectory_steps` validation widened from `int(2,8)` to `int(2,12)`; inline comment updated; new option groups for PV Surplus Optimization, Setpoint Stability, and Dynamic Trajectory Scaling

## [0.2.9] - 2026-04-24

### Added
- Startup sensor validation on first cycle in main loop — validates HA sensor availability before processing
- Prediction drift detection (`_check_prediction_drift`) in model_wrapper.py — detects sustained MAE degradation over 50 cycles and boosts learning confidence (+2.0, cap 10.0) to accelerate re-adaptation
- Dynamic confidence cap (`_max_learning_confidence`) on ThermalEquilibriumModel — allows drift-boosted confidence up to 10.0, normal cap 5.0
- Model health computation (`_compute_model_health`) with improvement-aware downgrade logic
- Prediction metrics persistence — `_save_to_state()` now writes `accuracy_stats` (MAE/RMSE per window) and `recent_performance` (last 10 predictions) to unified thermal state
- `.github/copilot-instructions.md` — project-wide Copilot instructions ensuring changelog, memory-bank, and docs are updated automatically every session

### Fixed
- Indoor temperature log bug — shadow-mode comparison `else` branch was at wrong indentation, producing misleading "indoor temp unavailable" log messages
- Bare `except Exception` blocks in ha_client.py — replaced with specific `except (requests.RequestException, KeyError, ValueError)` with warning logs
- Dashboard health error masking — replaced bare `except Exception` in health.py with specific `except OSError` / `except (json.JSONDecodeError, OSError)` with warning logs
- JSON string corruption in unified_thermal_state.py — `update_operational_state()` now validates `last_run_features` at write time, re-validates decoded JSON values, and logs failed `to_dict()` normalization attempts
- Grace period duplication — removed dead second `if is_grace_period:` block in main.py (first block does `continue`, second was unreachable)
- Drift detection metric keys — fixed `mae_recent`/`mae_all_time` to correct `metrics['1h']['mae']`/`metrics['all']['mae']` (method was non-functional, never fired)
- Drift detection direction — reversed from reducing confidence (slowing learning) to boosting confidence by +2.0 (accelerating re-adaptation)
- Prediction metrics persistence schema — restored established `mae_all_time` / `rmse_all_time` keys so unified state readers and HA export consume live values again
- Learning confidence reset path — boosted confidence is now clamped back to 5.0 when drift subsides and on restart, preventing stale drift-only boosts from persisting
- Startup sensor validation retry — transient validation failures no longer permanently disable the one-time startup check

### Changed
- Learning confidence clamp uses dynamic `_max_learning_confidence` attribute (default 5.0) instead of hardcoded 5.0, allowing drift detection to temporarily raise cap to 10.0
- Unified state defaults now include RMSE window fields and `last_10_count` so persisted prediction metrics match the live write schema

## [0.2.8] - 2026-04-23

### Added
- **Indoor Temperature Trend Bias in Trajectory Prediction**: `predict_thermal_trajectory()` now incorporates `indoor_temp_delta_60m` as a decaying momentum bias. Observed indoor temperature trend (°C over last 60 min) captures unmeasured heat sources (solar through windows, body heat, appliances, thermal mass) that the physics model cannot see. The bias uses exponential decay controlled by `TREND_DECAY_TAU_HOURS` (default 1.5h) so near-future predictions strongly reflect observed momentum while far-future predictions rely on physics.
  - New config variable `TREND_DECAY_TAU_HOURS` (default `1.5`, env-overridable) controls decay time constant.
  - Trend bias is clamped to ±0.05°C per step and gated on `abs(trend) > 0.01` to prevent floating-point noise.
  - Passed from both binary search optimization and trajectory verification callers in `model_wrapper.py`.
- **Binary search diagnostic logging**: Added debug logs on first iteration of binary search to show resolved `inlet_temp`, `delta_t_floor`, `indoor_temp_delta_60m`, optimization horizon, and trajectory result (steps, start→end temperatures). Helps verify the `_features` fix is working correctly in production.
- **Electricity Price-Aware Optimization**: Tibber-integrated price classification that shifts the binary search target temperature based on current electricity price relative to today's distribution.
  - `PriceOptimizer` class with percentile-based classification (CHEAP/NORMAL/EXPENSIVE) using daily price arrays from Tibber sensor.
  - CHEAP → target +0.2°C (heat more), EXPENSIVE → target −0.2°C (heat less), NORMAL → unchanged. Convergence precision stays at ±0.01°C.
  - Trajectory correction: EXPENSIVE tightens future overshoot threshold from +0.5°C to +0.2°C, preventing unnecessary heating during expensive hours.
  - Feature flag `ELECTRICITY_PRICE_ENABLED` (default: `false`) — zero behaviour change until explicitly enabled.
  - New module: `src/price_optimizer.py`.
  - New config variables: `ELECTRICITY_PRICE_ENTITY_ID`, `PRICE_CHEAP_PERCENTILE`, `PRICE_EXPENSIVE_PERCENTILE`, `PRICE_TARGET_OFFSET`, `PRICE_EXPENSIVE_OVERSHOOT`.
- **`sensor.ml_heating_features`**: New HA sensor exporting all last-run features as attributes for debugging and diagnostics.
- **`sensor.ml_heating_price_level`**: New HA sensor showing current price classification, thresholds, and target offset.
- **Enhanced `sensor.ml_heating_learning`**: Now exports ALL learnable parameters unconditionally (previously gated behind `ENABLE_HEAT_SOURCE_CHANNELS`), plus per-channel diagnostics (`ch_{name}_history_count`, `ch_{name}_last_error`).
- **29 unit tests** for price optimizer: classification, offsets, trajectory thresholds, feature flag, integration with binary search, singleton, edge cases.
- **Heat Source Channel Architecture (Phase 2-4)**: Decomposed heat-source learning with independent channels for heat pump, solar/PV, fireplace, and TV/electronics. Each channel has its own learnable parameters and prediction history, preventing cross-contamination of learned parameters.
  - `HeatSourceChannel` abstract base class with `estimate_heat_contribution()`, `estimate_decay_contribution()`, `get_learnable_parameters()`, and `apply_gradient_update()` methods. Channels self-learn via `_learn_from_recent()` triggered on each `record_learning()` call.
  - `HeatPumpChannel`: wraps existing slab model (outlet effectiveness, slab time constant, delta-T floor).
  - `SolarChannel`: forecast-aware PV heat estimation with cloud factor, solar lag, solar decay τ (0.5 h default for sun-warmed surface residual heat), and `predict_future_contribution()` with decay-smoothed evening transitions.
  - `FireplaceChannel`: exponential decay model after fireplace off (τ ~ 45 min) with room spread delay. **Learns independently** via gradient descent from prediction errors — no dependency on `adaptive_fireplace_learning.py`.
  - `TVChannel`: simple additive heat source for TV/electronics (~0.25 kW).
  - `HeatSourceChannelOrchestrator`: routes learning updates to correct channel, combines all channels for total heat prediction, proportional error attribution across active channels.
- **`ENABLE_HEAT_SOURCE_CHANNELS` config variable**: Enable/disable decomposed heat-source learning (default: `true`). Existing Phase 1 guards (fireplace, PV, pump-OFF) remain active independently.
- **Channel-isolated gradient descent (Phase 3)**: HP channel learns only from clean cycles (no fireplace, low PV); solar channel only from PV > 500 W; fireplace channel only when fireplace active.
- **Solar transition forecasting (Phase 4)**: `SolarChannel.predict_future_contribution()` uses PV forecast array to predict future solar heat per 10-min step, with exponential decay smoothing when PV drops (solar_decay_tau_hours). Enables proactive outlet temperature increase before sunset.
- **Orchestrator integration (Steps 10-11)**: `ThermalEquilibriumModel` initializes orchestrator when `ENABLE_HEAT_SOURCE_CHANNELS` is true and routes learning through it in `update_prediction_feedback()`.
- **New module**: `src/heat_source_channels.py` — 4 channel implementations + orchestrator.
- **Comprehensive scenario tests**: Evening (Step 17: PV 3000→0 W), morning (PV 0→3000 W with slab residual heat), solar decay τ, fireplace independent learning, and orchestrator integration — 36 tests total.
- **UFH Slab (Estrich) Thermal Model**: First-order lag between commanded outlet temperature and effective heating temperature: `T_slab(t+Δt) = T_slab(t) + Δt/τ_slab · (T_cmd − T_slab)`. `T_slab(0)` is initialised from `inlet_temp` (Rücklauf = current slab state). This prevents the trajectory model from applying a cold outlet command instantly to the room, which caused spurious `+15°C` corrections in cycles with PV-recovery paths.
- **`slab_time_constant_hours` as learnable parameter**: New adaptive parameter (default 1.0 h, bounds 0.25–4.0 h) using the same finite-difference gradient framework as all other parameters (`_calculate_parameter_gradient`). Gradient is non-zero only when `inlet_temp ≠ outlet_cmd` (transient phases), zero at equilibrium — correct physics.
- **`SLAB_TIME_CONSTANT_HOURS` config variable**: Overridable via environment variable, default `1.0`.
- **Test suite** (`tests/unit/test_slab_model.py`): 6 test classes covering slab dynamics (buffering, monotonicity, backward-compat), gradient observability (non-zero at disequilibrium, zero at equilibrium), parameter update/clipping, persistence of both new delta keys, and config bounds.
- **`slab_passive_delta` sensor**: New diagnostic metric (`inlet_temp - indoor_temp`) exported to HA. Positive = slab warmer than room (passive heating available), negative = slab absorbing heat. Visible in thermal features and HA sensor attributes.
- **`_search_delta_t_floor`**: Internal variable ensuring both binary search pre-check, loop, and trajectory verification use the same (potentially simulated) delta_t value per cycle.
- **`PV_CALIBRATION_INDOOR_CEILING` config variable**: Indoor temperature ceiling (default 23.0°C) for filtering blind-contaminated PV calibration periods. When automated blinds close (rooms ≥ 22.9°C), real solar heating drops 70–90% while the roof PV sensor still reads high — this causes the optimizer to push `pv_heat_weight` to its lower bound. Periods with `indoor_temp >= ceiling` are now excluded from PV Pass 2 calibration.
- **`LIVING_ROOM_TEMP_ENTITY_ID` in InfluxDB query**: Living room temperature sensor now included in the Flux query entity filter, ensuring indoor temperature data is available for calibration.

### Changed
- `predict_thermal_trajectory`: new optional `inlet_temp` parameter; when provided the slab model is active; when `None` the existing behaviour is preserved (backward-compatible).
- `_calculate_parameter_gradient`: passes `inlet_temp` from prediction context to both `+ε` and `−ε` trajectory evaluations.
- `unified_thermal_state.py`: `parameter_adjustments` default dict and `set_calibrated_baseline` reset dict extended with `solar_lag_minutes_delta` and `slab_time_constant_delta`; `update_learning_state` now accepts any key (no longer silently drops unknown delta keys).
- `physics_calibration.py`: `calibrated_params` now includes `slab_time_constant_hours` (preserved from current runtime value, not re-optimised — stable-period data cannot identify slab dynamics).
- `physics_calibration.py`: `_filter_pv_only_periods()` filters periods with `indoor_temp >= PV_CALIBRATION_INDOOR_CEILING` before PV Pass 2 scipy optimization.
- `physics_calibration.py`: `filter_pv_decay_periods()` uses 6-step sliding-window crossing detection instead of single-step sharp-drop filter.
- `heat_source_channels.py`: `SolarChannel._learn_from_recent()` and `apply_gradient_update()` skip `cloud_factor_exponent` updates when `CLOUD_COVER_CORRECTION_ENABLED=false`.
- `thermal_config.py`: `pv_heat_weight` default 0.0005 → 0.0002, bounds (0.0005, 0.005) → (0.0001, 0.005).
- `influx_service.py`: Flux query entity filter now includes `LIVING_ROOM_TEMP_ENTITY_ID`.
- `config.py`: Removed duplicate `LIVING_ROOM_TEMP_ENTITY_ID` definition.
- `inlet_temp` is now included in the `prediction_context` dict stored in `prediction_history`, enabling the slab gradient to be reconstructed from historical records.

### Fixed
- **Critical: Binary search `_features` NameError causing 35°C fallback**: `predict_thermal_trajectory` failed every binary search iteration with `name '_features' is not defined`, causing silent fallback to max outlet temperature (35°C). The gradual temperature control then capped/smoothed this down, masking the root cause but producing suboptimal heating decisions. Fixed by replacing bare `_features.get(...)` with `self._current_features.get(...)` using the safe `hasattr` guard pattern used elsewhere.
- **Dashboard `titlefont` crash**: Replaced deprecated Plotly `titlefont` → `title_font` in `dashboard/components/overview.py` confidence/error dual-axis chart. Plotly 6.x removed `titlefont`, causing `ValueError` on every dashboard load.
- **Noisy "Logging MAE"/"Logging RMSE" debug messages**: Removed unnecessary `logging.debug("Logging MAE")` and `logging.debug("Logging RMSE")` in `ha_client.py` that produced low-value noise every 10-minute cycle. The actual HA state updates and their results already provide sufficient logging.
- **Test `test_learning_isolation`**: Fixed `test_hp_params_update_when_no_contamination` to provide enough prediction feedback records (≥ `RECENT_ERRORS_WINDOW`) and use pump-ON context (`delta_t=5.0`) so gradient adaptation is actually triggered.
- **`solar_lag_minutes_delta` persistence**: `solar_lag_minutes` learning updates were accumulated in-memory but never persisted across restarts. Both `solar_lag_minutes_delta` and the new `slab_time_constant_delta` are now written to `unified_thermal_state.json` via `_save_learning_to_thermal_state`.
- **Control Stability:** Fixed "Deadbeat Control" oscillation by decoupling the control interval (30m) from the optimization horizon (4h). This prevents excessive outlet temperature spikes when correcting small deviations.
- **HP-off outlet spike (35°C)**: When heat pump is off (`delta_t < 1.0`), the binary search now simulates "HP on" using the learned `delta_t_floor` (~2.55°C) from the HP channel. Previously, all outlet candidates produced identical slab-passive trajectories → "unreachable" → outlet spiked to max 35°C pointlessly. The simulated HP-on delta_t lets candidates differentiate so the binary search converges to a sensible setpoint that tells NIBE when to start heating.
- **PV routing at sunset**: `_is_pv_active()` now uses `max(pv_power_current, pv_power_smoothed)` against `PV_LEARNING_THRESHOLD` (default 50, in watts). This captures solar thermal lag where smoothed PV stays high after instantaneous PV drops.
- **PV smoothing window**: Shortened from 3h (18 readings) to `solar_decay_tau` (~30min, 3 readings) in `temperature_control.py`. The old 3h window included stale morning PV values in the afternoon.
- **Slab pump-on gate**: Pump-ON branch now requires `measured_delta_t >= 1.0` in addition to `outlet_temp > t_slab`. Prevents slab model from entering active heating when HP is actually off (delta_t ≈ 0 but outlet reads higher than inlet due to stale setpoint).
- **Cloud discount on PV scalar**: Applied 1h cloud forecast discount to the PV scalar in `_extract_thermal_features()` before it enters the binary search. Raw sensor spikes during brief sun breaks (e.g. 4kW) no longer cause the binary search to snap outlet to 18°C, preventing 6am–11am outlet oscillation (21.8–24.9°C).
- **Blind-contaminated PV calibration data**: Root cause fix for `pv_heat_weight` stuck at lower bound. Automated blinds close when rooms > 22.9°C → real solar heating drops 70–90% → roof PV sensor still reads ~2000W → optimizer sees high PV with flat indoor temp → pushes weight to lower bound. `_filter_pv_only_periods()` now excludes periods where `indoor_temp >= PV_CALIBRATION_INDOOR_CEILING` (default 23.0°C).
- **`pv_heat_weight` bounds**: Default lowered from 0.0005 → 0.0002, lower bound from 0.0005 → 0.0001. Previous default = lower bound prevented the optimizer from exploring below the initial value.
- **`cloud_factor_exponent` learning when disabled**: Online learning (`SolarChannel._learn_from_recent()`) and batch calibration (`calibrate_cloud_factor()`) now gated behind `CLOUD_COVER_CORRECTION_ENABLED`. Previously both ran unconditionally — when the flag was `false`, the prediction path returned 1.0 but gradients still updated the exponent, causing parameter drift without feedback.
- **`calibrate_delta_t_floor` sensitivity**: Raised minimum delta_t threshold from 0.5 → 1.0°C and minimum calibration result from 0.5 → 1.0°C. Prevents floor from converging to sub-1°C values where HP is effectively off.
- **PV decay period detection**: Replaced single-step sharp-drop filter with 6-step (30 min) sliding-window crossing detection in `filter_pv_decay_periods()`. Old method required an exact single-step PV drop below threshold, missing gradual sunset transitions. New method detects when a 6-reading window crosses from above to below the PV threshold.
- **`cloud_cover_pct` calibration default**: Changed all 4 hardcoded fallback values from 50.0 → 0.0. When cloud cover data is unavailable, assuming clear sky (0%) is physically correct — the calibration should learn the actual heating at the measured PV power, not discount it by an assumed 50% cloud cover.

## [0.2.7] - 2026-04-18

### Added
- **Indoor Temperature Trend Bias in Trajectory Prediction**: `predict_thermal_trajectory()` now incorporates `indoor_temp_delta_60m` as a decaying momentum bias. Observed indoor temperature trend (°C over last 60 min) captures unmeasured heat sources (solar through windows, body heat, appliances, thermal mass) that the physics model cannot see. The bias uses exponential decay controlled by `TREND_DECAY_TAU_HOURS` (default 1.5h) so near-future predictions strongly reflect observed momentum while far-future predictions rely on physics.
  - New config variable `TREND_DECAY_TAU_HOURS` (default `1.5`, env-overridable) controls decay time constant.
  - Trend bias is clamped to ±0.05°C per step and gated on `abs(trend) > 0.01` to prevent floating-point noise.
  - Passed from both binary search optimization and trajectory verification callers in `model_wrapper.py`.
- **Binary search diagnostic logging**: Added debug logs on first iteration of binary search to show resolved `inlet_temp`, `delta_t_floor`, `indoor_temp_delta_60m`, optimization horizon, and trajectory result (steps, start→end temperatures). Helps verify the `_features` fix is working correctly in production.

### Fixed
- **Critical: Binary search `_features` NameError causing 35°C fallback**: `predict_thermal_trajectory` failed every binary search iteration with `name '_features' is not defined`, causing silent fallback to max outlet temperature (35°C). The gradual temperature control then capped/smoothed this down, masking the root cause but producing suboptimal heating decisions. Fixed by replacing bare `_features.get(...)` with `self._current_features.get(...)` using the safe `hasattr` guard pattern used elsewhere.
- **Dashboard `titlefont` crash**: Replaced deprecated Plotly `titlefont` → `title_font` in `dashboard/components/overview.py` confidence/error dual-axis chart. Plotly 6.x removed `titlefont`, causing `ValueError` on every dashboard load.
- **Noisy "Logging MAE"/"Logging RMSE" debug messages**: Removed unnecessary `logging.debug("Logging MAE")` and `logging.debug("Logging RMSE")` in `ha_client.py` that produced low-value noise every 10-minute cycle. The actual HA state updates and their results already provide sufficient logging.

### Added
- **Electricity Price-Aware Optimization**: Tibber-integrated price classification that shifts the binary search target temperature based on current electricity price relative to today's distribution.
  - `PriceOptimizer` class with percentile-based classification (CHEAP/NORMAL/EXPENSIVE) using daily price arrays from Tibber sensor.
  - CHEAP → target +0.2°C (heat more), EXPENSIVE → target −0.2°C (heat less), NORMAL → unchanged. Convergence precision stays at ±0.01°C.
  - Trajectory correction: EXPENSIVE tightens future overshoot threshold from +0.5°C to +0.2°C, preventing unnecessary heating during expensive hours.
  - Feature flag `ELECTRICITY_PRICE_ENABLED` (default: `false`) — zero behaviour change until explicitly enabled.
  - New module: `src/price_optimizer.py`.
  - New config variables: `ELECTRICITY_PRICE_ENTITY_ID`, `PRICE_CHEAP_PERCENTILE`, `PRICE_EXPENSIVE_PERCENTILE`, `PRICE_TARGET_OFFSET`, `PRICE_EXPENSIVE_OVERSHOOT`.
- **`sensor.ml_heating_features`**: New HA sensor exporting all last-run features as attributes for debugging and diagnostics.
- **`sensor.ml_heating_price_level`**: New HA sensor showing current price classification, thresholds, and target offset.
- **Enhanced `sensor.ml_heating_learning`**: Now exports ALL learnable parameters unconditionally (previously gated behind `ENABLE_HEAT_SOURCE_CHANNELS`), plus per-channel diagnostics (`ch_{name}_history_count`, `ch_{name}_last_error`).
- **29 unit tests** for price optimizer: classification, offsets, trajectory thresholds, feature flag, integration with binary search, singleton, edge cases.

### Added
- **Heat Source Channel Architecture (Phase 2-4)**: Decomposed heat-source learning with independent channels for heat pump, solar/PV, fireplace, and TV/electronics. Each channel has its own learnable parameters and prediction history, preventing cross-contamination of learned parameters.
  - `HeatSourceChannel` abstract base class with `estimate_heat_contribution()`, `estimate_decay_contribution()`, `get_learnable_parameters()`, and `apply_gradient_update()` methods. Channels self-learn via `_learn_from_recent()` triggered on each `record_learning()` call.
  - `HeatPumpChannel`: wraps existing slab model (outlet effectiveness, slab time constant, delta-T floor).
  - `SolarChannel`: forecast-aware PV heat estimation with cloud factor, solar lag, solar decay τ (0.5 h default for sun-warmed surface residual heat), and `predict_future_contribution()` with decay-smoothed evening transitions.
  - `FireplaceChannel`: exponential decay model after fireplace off (τ ~ 45 min) with room spread delay. **Learns independently** via gradient descent from prediction errors — no dependency on `adaptive_fireplace_learning.py`.
  - `TVChannel`: simple additive heat source for TV/electronics (~0.25 kW).
  - `HeatSourceChannelOrchestrator`: routes learning updates to correct channel, combines all channels for total heat prediction, proportional error attribution across active channels.
- **`ENABLE_HEAT_SOURCE_CHANNELS` config variable**: Enable/disable decomposed heat-source learning (default: `true`). Existing Phase 1 guards (fireplace, PV, pump-OFF) remain active independently.
- **Channel-isolated gradient descent (Phase 3)**: HP channel learns only from clean cycles (no fireplace, low PV); solar channel only from PV > 500 W; fireplace channel only when fireplace active.
- **Solar transition forecasting (Phase 4)**: `SolarChannel.predict_future_contribution()` uses PV forecast array to predict future solar heat per 10-min step, with exponential decay smoothing when PV drops (solar_decay_tau_hours). Enables proactive outlet temperature increase before sunset.
- **Orchestrator integration (Steps 10-11)**: `ThermalEquilibriumModel` initializes orchestrator when `ENABLE_HEAT_SOURCE_CHANNELS` is true and routes learning through it in `update_prediction_feedback()`.
- **New module**: `src/heat_source_channels.py` — 4 channel implementations + orchestrator.
- **Comprehensive scenario tests**: Evening (Step 17: PV 3000→0 W), morning (PV 0→3000 W with slab residual heat), solar decay τ, fireplace independent learning, and orchestrator integration — 36 tests total.

### Fixed
- **Test `test_learning_isolation`**: Fixed `test_hp_params_update_when_no_contamination` to provide enough prediction feedback records (≥ `RECENT_ERRORS_WINDOW`) and use pump-ON context (`delta_t=5.0`) so gradient adaptation is actually triggered.

- **UFH Slab (Estrich) Thermal Model**: First-order lag between commanded outlet temperature and effective heating temperature: `T_slab(t+Δt) = T_slab(t) + Δt/τ_slab · (T_cmd − T_slab)`. `T_slab(0)` is initialised from `inlet_temp` (Rücklauf = current slab state). This prevents the trajectory model from applying a cold outlet command instantly to the room, which caused spurious `+15°C` corrections in cycles with PV-recovery paths.
- **`slab_time_constant_hours` as learnable parameter**: New adaptive parameter (default 1.0 h, bounds 0.25–4.0 h) using the same finite-difference gradient framework as all other parameters (`_calculate_parameter_gradient`). Gradient is non-zero only when `inlet_temp ≠ outlet_cmd` (transient phases), zero at equilibrium — correct physics.
- **`solar_lag_minutes_delta` persistence fix**: `solar_lag_minutes` learning updates were accumulated in-memory but never persisted across restarts. Both `solar_lag_minutes_delta` and the new `slab_time_constant_delta` are now written to `unified_thermal_state.json` via `_save_learning_to_thermal_state`.
- **`inlet_temp` in prediction context**: `inlet_temp` (Rücklauf) is now included in the `prediction_context` dict stored in `prediction_history`, enabling the slab gradient to be reconstructed from historical records.
- **`SLAB_TIME_CONSTANT_HOURS` config variable**: Overridable via environment variable, default `1.0`.
- **Test suite** (`tests/unit/test_slab_model.py`): 6 test classes covering slab dynamics (buffering, monotonicity, backward-compat), gradient observability (non-zero at disequilibrium, zero at equilibrium), parameter update/clipping, persistence of both new delta keys, and config bounds.

### Changed
- `predict_thermal_trajectory`: new optional `inlet_temp` parameter; when provided the slab model is active; when `None` the existing behaviour is preserved (backward-compatible).
- `_calculate_parameter_gradient`: passes `inlet_temp` from prediction context to both `+ε` and `−ε` trajectory evaluations.
- `unified_thermal_state.py`: `parameter_adjustments` default dict and `set_calibrated_baseline` reset dict extended with `solar_lag_minutes_delta` and `slab_time_constant_delta`; `update_learning_state` now accepts any key (no longer silently drops unknown delta keys).
- `physics_calibration.py`: `calibrated_params` now includes `slab_time_constant_hours` (preserved from current runtime value, not re-optimised — stable-period data cannot identify slab dynamics).
- `physics_calibration.py`: `_filter_pv_only_periods()` filters periods with `indoor_temp >= PV_CALIBRATION_INDOOR_CEILING` before PV Pass 2 scipy optimization.
- `physics_calibration.py`: `filter_pv_decay_periods()` uses 6-step sliding-window crossing detection instead of single-step sharp-drop filter.
- `heat_source_channels.py`: `SolarChannel._learn_from_recent()` and `apply_gradient_update()` skip `cloud_factor_exponent` updates when `CLOUD_COVER_CORRECTION_ENABLED=false`.
- `thermal_config.py`: `pv_heat_weight` default 0.0005 → 0.0002, bounds (0.0005, 0.005) → (0.0001, 0.005).
- `influx_service.py`: Flux query entity filter now includes `LIVING_ROOM_TEMP_ENTITY_ID`.
- `config.py`: Removed duplicate `LIVING_ROOM_TEMP_ENTITY_ID` definition.

### Fixed
- **Control Stability:** Fixed "Deadbeat Control" oscillation by decoupling the control interval (30m) from the optimization horizon (4h). This prevents excessive outlet temperature spikes when correcting small deviations.
- **HP-off outlet spike (35°C)**: When heat pump is off (`delta_t < 1.0`), the binary search now simulates "HP on" using the learned `delta_t_floor` (~2.55°C) from the HP channel. Previously, all outlet candidates produced identical slab-passive trajectories → "unreachable" → outlet spiked to max 35°C pointlessly. The simulated HP-on delta_t lets candidates differentiate so the binary search converges to a sensible setpoint that tells NIBE when to start heating.
- **PV routing at sunset**: `_is_pv_active()` now uses `max(pv_power_current, pv_power_smoothed)` against the 500W threshold. This captures solar thermal lag where smoothed PV stays high after instantaneous PV drops.
- **PV smoothing window**: Shortened from 3h (18 readings) to `solar_decay_tau` (~30min, 3 readings) in `temperature_control.py`. The old 3h window included stale morning PV values in the afternoon.
- **Slab pump-on gate**: Pump-ON branch now requires `measured_delta_t >= 1.0` in addition to `outlet_temp > t_slab`. Prevents slab model from entering active heating when HP is actually off (delta_t ≈ 0 but outlet reads higher than inlet due to stale setpoint).
- **Cloud discount on PV scalar**: Applied 1h cloud forecast discount to the PV scalar in `_extract_thermal_features()` before it enters the binary search. Raw sensor spikes during brief sun breaks (e.g. 4kW) no longer cause the binary search to snap outlet to 18°C, preventing 6am–11am outlet oscillation (21.8–24.9°C).
- **Blind-contaminated PV calibration data**: Root cause fix for `pv_heat_weight` stuck at lower bound. Automated blinds close when rooms > 22.9°C → real solar heating drops 70–90% → roof PV sensor still reads ~2000W → optimizer sees high PV with flat indoor temp → pushes weight to lower bound. `_filter_pv_only_periods()` now excludes periods where `indoor_temp >= PV_CALIBRATION_INDOOR_CEILING` (default 23.0°C).
- **`pv_heat_weight` bounds**: Default lowered from 0.0005 → 0.0002, lower bound from 0.0005 → 0.0001. Previous default = lower bound prevented the optimizer from exploring below the initial value.
- **`cloud_factor_exponent` learning when disabled**: Online learning (`SolarChannel._learn_from_recent()`) and batch calibration (`calibrate_cloud_factor()`) now gated behind `CLOUD_COVER_CORRECTION_ENABLED`. Previously both ran unconditionally — when the flag was `false`, the prediction path returned 1.0 but gradients still updated the exponent, causing parameter drift without feedback.
- **`calibrate_delta_t_floor` sensitivity**: Raised minimum delta_t threshold from 0.5 → 1.0°C and minimum calibration result from 0.5 → 1.0°C. Prevents floor from converging to sub-1°C values where HP is effectively off.
- **PV decay period detection**: Replaced single-step sharp-drop filter with 6-step (30 min) sliding-window crossing detection in `filter_pv_decay_periods()`. Old method required an exact single-step PV drop below threshold, missing gradual sunset transitions. New method detects when a 6-reading window crosses from above to below the PV threshold.
- **`cloud_cover_pct` calibration default**: Changed all 4 hardcoded fallback values from 50.0 → 0.0. When cloud cover data is unavailable, assuming clear sky (0%) is physically correct — the calibration should learn the actual heating at the measured PV power, not discount it by an assumed 50% cloud cover.

### Added
- **`slab_passive_delta` sensor**: New diagnostic metric (`inlet_temp - indoor_temp`) exported to HA. Positive = slab warmer than room (passive heating available), negative = slab absorbing heat. Visible in thermal features and HA sensor attributes.
- **`_search_delta_t_floor`**: Internal variable ensuring both binary search pre-check, loop, and trajectory verification use the same (potentially simulated) delta_t value per cycle.
- **`PV_CALIBRATION_INDOOR_CEILING` config variable**: Indoor temperature ceiling (default 23.0°C) for filtering blind-contaminated PV calibration periods. When automated blinds close (rooms ≥ 22.9°C), real solar heating drops 70–90% while the roof PV sensor still reads high — this causes the optimizer to push `pv_heat_weight` to its lower bound. Periods with `indoor_temp >= ceiling` are now excluded from PV Pass 2 calibration.
- **`LIVING_ROOM_TEMP_ENTITY_ID` in InfluxDB query**: Living room temperature sensor now included in the Flux query entity filter, ensuring indoor temperature data is available for calibration.

### Technical Achievements

## [0.2.6] - 2026-04-18

### Added
- **Indoor Temperature Trend Bias in Trajectory Prediction**: `predict_thermal_trajectory()` now incorporates `indoor_temp_delta_60m` as a decaying momentum bias. Observed indoor temperature trend (°C over last 60 min) captures unmeasured heat sources (solar through windows, body heat, appliances, thermal mass) that the physics model cannot see. The bias uses exponential decay controlled by `TREND_DECAY_TAU_HOURS` (default 1.5h) so near-future predictions strongly reflect observed momentum while far-future predictions rely on physics.
  - New config variable `TREND_DECAY_TAU_HOURS` (default `1.5`, env-overridable) controls decay time constant.
  - Trend bias is clamped to ±0.05°C per step and gated on `abs(trend) > 0.01` to prevent floating-point noise.
  - Passed from both binary search optimization and trajectory verification callers in `model_wrapper.py`.
- **Binary search diagnostic logging**: Added debug logs on first iteration of binary search to show resolved `inlet_temp`, `delta_t_floor`, `indoor_temp_delta_60m`, optimization horizon, and trajectory result (steps, start→end temperatures). Helps verify the `_features` fix is working correctly in production.

### Fixed
- **Critical: Binary search `_features` NameError causing 35°C fallback**: `predict_thermal_trajectory` failed every binary search iteration with `name '_features' is not defined`, causing silent fallback to max outlet temperature (35°C). The gradual temperature control then capped/smoothed this down, masking the root cause but producing suboptimal heating decisions. Fixed by replacing bare `_features.get(...)` with `self._current_features.get(...)` using the safe `hasattr` guard pattern used elsewhere.
- **Dashboard `titlefont` crash**: Replaced deprecated Plotly `titlefont` → `title_font` in `dashboard/components/overview.py` confidence/error dual-axis chart. Plotly 6.x removed `titlefont`, causing `ValueError` on every dashboard load.
- **Noisy "Logging MAE"/"Logging RMSE" debug messages**: Removed unnecessary `logging.debug("Logging MAE")` and `logging.debug("Logging RMSE")` in `ha_client.py` that produced low-value noise every 10-minute cycle. The actual HA state updates and their results already provide sufficient logging.

### Added
- **Electricity Price-Aware Optimization**: Tibber-integrated price classification that shifts the binary search target temperature based on current electricity price relative to today's distribution.
  - `PriceOptimizer` class with percentile-based classification (CHEAP/NORMAL/EXPENSIVE) using daily price arrays from Tibber sensor.
  - CHEAP → target +0.2°C (heat more), EXPENSIVE → target −0.2°C (heat less), NORMAL → unchanged. Convergence precision stays at ±0.01°C.
  - Trajectory correction: EXPENSIVE tightens future overshoot threshold from +0.5°C to +0.2°C, preventing unnecessary heating during expensive hours.
  - Feature flag `ELECTRICITY_PRICE_ENABLED` (default: `false`) — zero behaviour change until explicitly enabled.
  - New module: `src/price_optimizer.py`.
  - New config variables: `ELECTRICITY_PRICE_ENTITY_ID`, `PRICE_CHEAP_PERCENTILE`, `PRICE_EXPENSIVE_PERCENTILE`, `PRICE_TARGET_OFFSET`, `PRICE_EXPENSIVE_OVERSHOOT`.
- **`sensor.ml_heating_features`**: New HA sensor exporting all last-run features as attributes for debugging and diagnostics.
- **`sensor.ml_heating_price_level`**: New HA sensor showing current price classification, thresholds, and target offset.
- **Enhanced `sensor.ml_heating_learning`**: Now exports ALL learnable parameters unconditionally (previously gated behind `ENABLE_HEAT_SOURCE_CHANNELS`), plus per-channel diagnostics (`ch_{name}_history_count`, `ch_{name}_last_error`).
- **29 unit tests** for price optimizer: classification, offsets, trajectory thresholds, feature flag, integration with binary search, singleton, edge cases.

### Added
- **Heat Source Channel Architecture (Phase 2-4)**: Decomposed heat-source learning with independent channels for heat pump, solar/PV, fireplace, and TV/electronics. Each channel has its own learnable parameters and prediction history, preventing cross-contamination of learned parameters.
  - `HeatSourceChannel` abstract base class with `estimate_heat_contribution()`, `estimate_decay_contribution()`, `get_learnable_parameters()`, and `apply_gradient_update()` methods. Channels self-learn via `_learn_from_recent()` triggered on each `record_learning()` call.
  - `HeatPumpChannel`: wraps existing slab model (outlet effectiveness, slab time constant, delta-T floor).
  - `SolarChannel`: forecast-aware PV heat estimation with cloud factor, solar lag, solar decay τ (0.5 h default for sun-warmed surface residual heat), and `predict_future_contribution()` with decay-smoothed evening transitions.
  - `FireplaceChannel`: exponential decay model after fireplace off (τ ~ 45 min) with room spread delay. **Learns independently** via gradient descent from prediction errors — no dependency on `adaptive_fireplace_learning.py`.
  - `TVChannel`: simple additive heat source for TV/electronics (~0.25 kW).
  - `HeatSourceChannelOrchestrator`: routes learning updates to correct channel, combines all channels for total heat prediction, proportional error attribution across active channels.
- **`ENABLE_HEAT_SOURCE_CHANNELS` config variable**: Enable/disable decomposed heat-source learning (default: `true`). Existing Phase 1 guards (fireplace, PV, pump-OFF) remain active independently.
- **Channel-isolated gradient descent (Phase 3)**: HP channel learns only from clean cycles (no fireplace, low PV); solar channel only from PV > 500 W; fireplace channel only when fireplace active.
- **Solar transition forecasting (Phase 4)**: `SolarChannel.predict_future_contribution()` uses PV forecast array to predict future solar heat per 10-min step, with exponential decay smoothing when PV drops (solar_decay_tau_hours). Enables proactive outlet temperature increase before sunset.
- **Orchestrator integration (Steps 10-11)**: `ThermalEquilibriumModel` initializes orchestrator when `ENABLE_HEAT_SOURCE_CHANNELS` is true and routes learning through it in `update_prediction_feedback()`.
- **New module**: `src/heat_source_channels.py` — 4 channel implementations + orchestrator.
- **Comprehensive scenario tests**: Evening (Step 17: PV 3000→0 W), morning (PV 0→3000 W with slab residual heat), solar decay τ, fireplace independent learning, and orchestrator integration — 36 tests total.

### Fixed
- **Test `test_learning_isolation`**: Fixed `test_hp_params_update_when_no_contamination` to provide enough prediction feedback records (≥ `RECENT_ERRORS_WINDOW`) and use pump-ON context (`delta_t=5.0`) so gradient adaptation is actually triggered.

- **UFH Slab (Estrich) Thermal Model**: First-order lag between commanded outlet temperature and effective heating temperature: `T_slab(t+Δt) = T_slab(t) + Δt/τ_slab · (T_cmd − T_slab)`. `T_slab(0)` is initialised from `inlet_temp` (Rücklauf = current slab state). This prevents the trajectory model from applying a cold outlet command instantly to the room, which caused spurious `+15°C` corrections in cycles with PV-recovery paths.
- **`slab_time_constant_hours` as learnable parameter**: New adaptive parameter (default 1.0 h, bounds 0.25–4.0 h) using the same finite-difference gradient framework as all other parameters (`_calculate_parameter_gradient`). Gradient is non-zero only when `inlet_temp ≠ outlet_cmd` (transient phases), zero at equilibrium — correct physics.
- **`solar_lag_minutes_delta` persistence fix**: `solar_lag_minutes` learning updates were accumulated in-memory but never persisted across restarts. Both `solar_lag_minutes_delta` and the new `slab_time_constant_delta` are now written to `unified_thermal_state.json` via `_save_learning_to_thermal_state`.
- **`inlet_temp` in prediction context**: `inlet_temp` (Rücklauf) is now included in the `prediction_context` dict stored in `prediction_history`, enabling the slab gradient to be reconstructed from historical records.
- **`SLAB_TIME_CONSTANT_HOURS` config variable**: Overridable via environment variable, default `1.0`.
- **Test suite** (`tests/unit/test_slab_model.py`): 6 test classes covering slab dynamics (buffering, monotonicity, backward-compat), gradient observability (non-zero at disequilibrium, zero at equilibrium), parameter update/clipping, persistence of both new delta keys, and config bounds.

### Changed
- `predict_thermal_trajectory`: new optional `inlet_temp` parameter; when provided the slab model is active; when `None` the existing behaviour is preserved (backward-compatible).
- `_calculate_parameter_gradient`: passes `inlet_temp` from prediction context to both `+ε` and `−ε` trajectory evaluations.
- `unified_thermal_state.py`: `parameter_adjustments` default dict and `set_calibrated_baseline` reset dict extended with `solar_lag_minutes_delta` and `slab_time_constant_delta`; `update_learning_state` now accepts any key (no longer silently drops unknown delta keys).
- `physics_calibration.py`: `calibrated_params` now includes `slab_time_constant_hours` (preserved from current runtime value, not re-optimised — stable-period data cannot identify slab dynamics).
- `physics_calibration.py`: `_filter_pv_only_periods()` filters periods with `indoor_temp >= PV_CALIBRATION_INDOOR_CEILING` before PV Pass 2 scipy optimization.
- `physics_calibration.py`: `filter_pv_decay_periods()` uses 6-step sliding-window crossing detection instead of single-step sharp-drop filter.
- `heat_source_channels.py`: `SolarChannel._learn_from_recent()` and `apply_gradient_update()` skip `cloud_factor_exponent` updates when `CLOUD_COVER_CORRECTION_ENABLED=false`.
- `thermal_config.py`: `pv_heat_weight` default 0.0005 → 0.0002, bounds (0.0005, 0.005) → (0.0001, 0.005).
- `influx_service.py`: Flux query entity filter now includes `LIVING_ROOM_TEMP_ENTITY_ID`.
- `config.py`: Removed duplicate `LIVING_ROOM_TEMP_ENTITY_ID` definition.

### Fixed
- **Control Stability:** Fixed "Deadbeat Control" oscillation by decoupling the control interval (30m) from the optimization horizon (4h). This prevents excessive outlet temperature spikes when correcting small deviations.
- **HP-off outlet spike (35°C)**: When heat pump is off (`delta_t < 1.0`), the binary search now simulates "HP on" using the learned `delta_t_floor` (~2.55°C) from the HP channel. Previously, all outlet candidates produced identical slab-passive trajectories → "unreachable" → outlet spiked to max 35°C pointlessly. The simulated HP-on delta_t lets candidates differentiate so the binary search converges to a sensible setpoint that tells NIBE when to start heating.
- **PV routing at sunset**: `_is_pv_active()` now uses `max(pv_power_current, pv_power_smoothed)` against the 500W threshold. This captures solar thermal lag where smoothed PV stays high after instantaneous PV drops.
- **PV smoothing window**: Shortened from 3h (18 readings) to `solar_decay_tau` (~30min, 3 readings) in `temperature_control.py`. The old 3h window included stale morning PV values in the afternoon.
- **Slab pump-on gate**: Pump-ON branch now requires `measured_delta_t >= 1.0` in addition to `outlet_temp > t_slab`. Prevents slab model from entering active heating when HP is actually off (delta_t ≈ 0 but outlet reads higher than inlet due to stale setpoint).
- **Cloud discount on PV scalar**: Applied 1h cloud forecast discount to the PV scalar in `_extract_thermal_features()` before it enters the binary search. Raw sensor spikes during brief sun breaks (e.g. 4kW) no longer cause the binary search to snap outlet to 18°C, preventing 6am–11am outlet oscillation (21.8–24.9°C).
- **Blind-contaminated PV calibration data**: Root cause fix for `pv_heat_weight` stuck at lower bound. Automated blinds close when rooms > 22.9°C → real solar heating drops 70–90% → roof PV sensor still reads ~2000W → optimizer sees high PV with flat indoor temp → pushes weight to lower bound. `_filter_pv_only_periods()` now excludes periods where `indoor_temp >= PV_CALIBRATION_INDOOR_CEILING` (default 23.0°C).
- **`pv_heat_weight` bounds**: Default lowered from 0.0005 → 0.0002, lower bound from 0.0005 → 0.0001. Previous default = lower bound prevented the optimizer from exploring below the initial value.
- **`cloud_factor_exponent` learning when disabled**: Online learning (`SolarChannel._learn_from_recent()`) and batch calibration (`calibrate_cloud_factor()`) now gated behind `CLOUD_COVER_CORRECTION_ENABLED`. Previously both ran unconditionally — when the flag was `false`, the prediction path returned 1.0 but gradients still updated the exponent, causing parameter drift without feedback.
- **`calibrate_delta_t_floor` sensitivity**: Raised minimum delta_t threshold from 0.5 → 1.0°C and minimum calibration result from 0.5 → 1.0°C. Prevents floor from converging to sub-1°C values where HP is effectively off.
- **PV decay period detection**: Replaced single-step sharp-drop filter with 6-step (30 min) sliding-window crossing detection in `filter_pv_decay_periods()`. Old method required an exact single-step PV drop below threshold, missing gradual sunset transitions. New method detects when a 6-reading window crosses from above to below the PV threshold.
- **`cloud_cover_pct` calibration default**: Changed all 4 hardcoded fallback values from 50.0 → 0.0. When cloud cover data is unavailable, assuming clear sky (0%) is physically correct — the calibration should learn the actual heating at the measured PV power, not discount it by an assumed 50% cloud cover.

### Added
- **`slab_passive_delta` sensor**: New diagnostic metric (`inlet_temp - indoor_temp`) exported to HA. Positive = slab warmer than room (passive heating available), negative = slab absorbing heat. Visible in thermal features and HA sensor attributes.
- **`_search_delta_t_floor`**: Internal variable ensuring both binary search pre-check, loop, and trajectory verification use the same (potentially simulated) delta_t value per cycle.
- **`PV_CALIBRATION_INDOOR_CEILING` config variable**: Indoor temperature ceiling (default 23.0°C) for filtering blind-contaminated PV calibration periods. When automated blinds close (rooms ≥ 22.9°C), real solar heating drops 70–90% while the roof PV sensor still reads high — this causes the optimizer to push `pv_heat_weight` to its lower bound. Periods with `indoor_temp >= ceiling` are now excluded from PV Pass 2 calibration.
- **`LIVING_ROOM_TEMP_ENTITY_ID` in InfluxDB query**: Living room temperature sensor now included in the Flux query entity filter, ensuring indoor temperature data is available for calibration.

### Technical Achievements

## [0.2.5] - 2026-04-17

### Added
- **Electricity Price-Aware Optimization**: Tibber-integrated price classification that shifts the binary search target temperature based on current electricity price relative to today's distribution.
  - `PriceOptimizer` class with percentile-based classification (CHEAP/NORMAL/EXPENSIVE) using daily price arrays from Tibber sensor.
  - CHEAP → target +0.2°C (heat more), EXPENSIVE → target −0.2°C (heat less), NORMAL → unchanged. Convergence precision stays at ±0.01°C.
  - Trajectory correction: EXPENSIVE tightens future overshoot threshold from +0.5°C to +0.2°C, preventing unnecessary heating during expensive hours.
  - Feature flag `ELECTRICITY_PRICE_ENABLED` (default: `false`) — zero behaviour change until explicitly enabled.
  - New module: `src/price_optimizer.py`.
  - New config variables: `ELECTRICITY_PRICE_ENTITY_ID`, `PRICE_CHEAP_PERCENTILE`, `PRICE_EXPENSIVE_PERCENTILE`, `PRICE_TARGET_OFFSET`, `PRICE_EXPENSIVE_OVERSHOOT`.
- **`sensor.ml_heating_features`**: New HA sensor exporting all last-run features as attributes for debugging and diagnostics.
- **`sensor.ml_heating_price_level`**: New HA sensor showing current price classification, thresholds, and target offset.
- **Enhanced `sensor.ml_heating_learning`**: Now exports ALL learnable parameters unconditionally (previously gated behind `ENABLE_HEAT_SOURCE_CHANNELS`), plus per-channel diagnostics (`ch_{name}_history_count`, `ch_{name}_last_error`).
- **29 unit tests** for price optimizer: classification, offsets, trajectory thresholds, feature flag, integration with binary search, singleton, edge cases.

### Added
- **Heat Source Channel Architecture (Phase 2-4)**: Decomposed heat-source learning with independent channels for heat pump, solar/PV, fireplace, and TV/electronics. Each channel has its own learnable parameters and prediction history, preventing cross-contamination of learned parameters.
  - `HeatSourceChannel` abstract base class with `estimate_heat_contribution()`, `estimate_decay_contribution()`, `get_learnable_parameters()`, and `apply_gradient_update()` methods. Channels self-learn via `_learn_from_recent()` triggered on each `record_learning()` call.
  - `HeatPumpChannel`: wraps existing slab model (outlet effectiveness, slab time constant, delta-T floor).
  - `SolarChannel`: forecast-aware PV heat estimation with cloud factor, solar lag, solar decay τ (0.5 h default for sun-warmed surface residual heat), and `predict_future_contribution()` with decay-smoothed evening transitions.
  - `FireplaceChannel`: exponential decay model after fireplace off (τ ~ 45 min) with room spread delay. **Learns independently** via gradient descent from prediction errors — no dependency on `adaptive_fireplace_learning.py`.
  - `TVChannel`: simple additive heat source for TV/electronics (~0.25 kW).
  - `HeatSourceChannelOrchestrator`: routes learning updates to correct channel, combines all channels for total heat prediction, proportional error attribution across active channels.
- **`ENABLE_HEAT_SOURCE_CHANNELS` config variable**: Enable/disable decomposed heat-source learning (default: `true`). Existing Phase 1 guards (fireplace, PV, pump-OFF) remain active independently.
- **Channel-isolated gradient descent (Phase 3)**: HP channel learns only from clean cycles (no fireplace, low PV); solar channel only from PV > 500 W; fireplace channel only when fireplace active.
- **Solar transition forecasting (Phase 4)**: `SolarChannel.predict_future_contribution()` uses PV forecast array to predict future solar heat per 10-min step, with exponential decay smoothing when PV drops (solar_decay_tau_hours). Enables proactive outlet temperature increase before sunset.
- **Orchestrator integration (Steps 10-11)**: `ThermalEquilibriumModel` initializes orchestrator when `ENABLE_HEAT_SOURCE_CHANNELS` is true and routes learning through it in `update_prediction_feedback()`.
- **New module**: `src/heat_source_channels.py` — 4 channel implementations + orchestrator.
- **Comprehensive scenario tests**: Evening (Step 17: PV 3000→0 W), morning (PV 0→3000 W with slab residual heat), solar decay τ, fireplace independent learning, and orchestrator integration — 36 tests total.

### Fixed
- **Test `test_learning_isolation`**: Fixed `test_hp_params_update_when_no_contamination` to provide enough prediction feedback records (≥ `RECENT_ERRORS_WINDOW`) and use pump-ON context (`delta_t=5.0`) so gradient adaptation is actually triggered.

- **UFH Slab (Estrich) Thermal Model**: First-order lag between commanded outlet temperature and effective heating temperature: `T_slab(t+Δt) = T_slab(t) + Δt/τ_slab · (T_cmd − T_slab)`. `T_slab(0)` is initialised from `inlet_temp` (Rücklauf = current slab state). This prevents the trajectory model from applying a cold outlet command instantly to the room, which caused spurious `+15°C` corrections in cycles with PV-recovery paths.
- **`slab_time_constant_hours` as learnable parameter**: New adaptive parameter (default 1.0 h, bounds 0.25–4.0 h) using the same finite-difference gradient framework as all other parameters (`_calculate_parameter_gradient`). Gradient is non-zero only when `inlet_temp ≠ outlet_cmd` (transient phases), zero at equilibrium — correct physics.
- **`solar_lag_minutes_delta` persistence fix**: `solar_lag_minutes` learning updates were accumulated in-memory but never persisted across restarts. Both `solar_lag_minutes_delta` and the new `slab_time_constant_delta` are now written to `unified_thermal_state.json` via `_save_learning_to_thermal_state`.
- **`inlet_temp` in prediction context**: `inlet_temp` (Rücklauf) is now included in the `prediction_context` dict stored in `prediction_history`, enabling the slab gradient to be reconstructed from historical records.
- **`SLAB_TIME_CONSTANT_HOURS` config variable**: Overridable via environment variable, default `1.0`.
- **Test suite** (`tests/unit/test_slab_model.py`): 6 test classes covering slab dynamics (buffering, monotonicity, backward-compat), gradient observability (non-zero at disequilibrium, zero at equilibrium), parameter update/clipping, persistence of both new delta keys, and config bounds.

### Changed
- `predict_thermal_trajectory`: new optional `inlet_temp` parameter; when provided the slab model is active; when `None` the existing behaviour is preserved (backward-compatible).
- `_calculate_parameter_gradient`: passes `inlet_temp` from prediction context to both `+ε` and `−ε` trajectory evaluations.
- `unified_thermal_state.py`: `parameter_adjustments` default dict and `set_calibrated_baseline` reset dict extended with `solar_lag_minutes_delta` and `slab_time_constant_delta`; `update_learning_state` now accepts any key (no longer silently drops unknown delta keys).
- `physics_calibration.py`: `calibrated_params` now includes `slab_time_constant_hours` (preserved from current runtime value, not re-optimised — stable-period data cannot identify slab dynamics).
- `physics_calibration.py`: `_filter_pv_only_periods()` filters periods with `indoor_temp >= PV_CALIBRATION_INDOOR_CEILING` before PV Pass 2 scipy optimization.
- `physics_calibration.py`: `filter_pv_decay_periods()` uses 6-step sliding-window crossing detection instead of single-step sharp-drop filter.
- `heat_source_channels.py`: `SolarChannel._learn_from_recent()` and `apply_gradient_update()` skip `cloud_factor_exponent` updates when `CLOUD_COVER_CORRECTION_ENABLED=false`.
- `thermal_config.py`: `pv_heat_weight` default 0.0005 → 0.0002, bounds (0.0005, 0.005) → (0.0001, 0.005).
- `influx_service.py`: Flux query entity filter now includes `LIVING_ROOM_TEMP_ENTITY_ID`.
- `config.py`: Removed duplicate `LIVING_ROOM_TEMP_ENTITY_ID` definition.

### Fixed
- **Control Stability:** Fixed "Deadbeat Control" oscillation by decoupling the control interval (30m) from the optimization horizon (4h). This prevents excessive outlet temperature spikes when correcting small deviations.
- **HP-off outlet spike (35°C)**: When heat pump is off (`delta_t < 1.0`), the binary search now simulates "HP on" using the learned `delta_t_floor` (~2.55°C) from the HP channel. Previously, all outlet candidates produced identical slab-passive trajectories → "unreachable" → outlet spiked to max 35°C pointlessly. The simulated HP-on delta_t lets candidates differentiate so the binary search converges to a sensible setpoint that tells NIBE when to start heating.
- **PV routing at sunset**: `_is_pv_active()` now uses `max(pv_power_current, pv_power_smoothed)` against the 500W threshold. This captures solar thermal lag where smoothed PV stays high after instantaneous PV drops.
- **PV smoothing window**: Shortened from 3h (18 readings) to `solar_decay_tau` (~30min, 3 readings) in `temperature_control.py`. The old 3h window included stale morning PV values in the afternoon.
- **Slab pump-on gate**: Pump-ON branch now requires `measured_delta_t >= 1.0` in addition to `outlet_temp > t_slab`. Prevents slab model from entering active heating when HP is actually off (delta_t ≈ 0 but outlet reads higher than inlet due to stale setpoint).
- **Cloud discount on PV scalar**: Applied 1h cloud forecast discount to the PV scalar in `_extract_thermal_features()` before it enters the binary search. Raw sensor spikes during brief sun breaks (e.g. 4kW) no longer cause the binary search to snap outlet to 18°C, preventing 6am–11am outlet oscillation (21.8–24.9°C).
- **Blind-contaminated PV calibration data**: Root cause fix for `pv_heat_weight` stuck at lower bound. Automated blinds close when rooms > 22.9°C → real solar heating drops 70–90% → roof PV sensor still reads ~2000W → optimizer sees high PV with flat indoor temp → pushes weight to lower bound. `_filter_pv_only_periods()` now excludes periods where `indoor_temp >= PV_CALIBRATION_INDOOR_CEILING` (default 23.0°C).
- **`pv_heat_weight` bounds**: Default lowered from 0.0005 → 0.0002, lower bound from 0.0005 → 0.0001. Previous default = lower bound prevented the optimizer from exploring below the initial value.
- **`cloud_factor_exponent` learning when disabled**: Online learning (`SolarChannel._learn_from_recent()`) and batch calibration (`calibrate_cloud_factor()`) now gated behind `CLOUD_COVER_CORRECTION_ENABLED`. Previously both ran unconditionally — when the flag was `false`, the prediction path returned 1.0 but gradients still updated the exponent, causing parameter drift without feedback.
- **`calibrate_delta_t_floor` sensitivity**: Raised minimum delta_t threshold from 0.5 → 1.0°C and minimum calibration result from 0.5 → 1.0°C. Prevents floor from converging to sub-1°C values where HP is effectively off.
- **PV decay period detection**: Replaced single-step sharp-drop filter with 6-step (30 min) sliding-window crossing detection in `filter_pv_decay_periods()`. Old method required an exact single-step PV drop below threshold, missing gradual sunset transitions. New method detects when a 6-reading window crosses from above to below the PV threshold.
- **`cloud_cover_pct` calibration default**: Changed all 4 hardcoded fallback values from 50.0 → 0.0. When cloud cover data is unavailable, assuming clear sky (0%) is physically correct — the calibration should learn the actual heating at the measured PV power, not discount it by an assumed 50% cloud cover.

### Added
- **`slab_passive_delta` sensor**: New diagnostic metric (`inlet_temp - indoor_temp`) exported to HA. Positive = slab warmer than room (passive heating available), negative = slab absorbing heat. Visible in thermal features and HA sensor attributes.
- **`_search_delta_t_floor`**: Internal variable ensuring both binary search pre-check, loop, and trajectory verification use the same (potentially simulated) delta_t value per cycle.
- **`PV_CALIBRATION_INDOOR_CEILING` config variable**: Indoor temperature ceiling (default 23.0°C) for filtering blind-contaminated PV calibration periods. When automated blinds close (rooms ≥ 22.9°C), real solar heating drops 70–90% while the roof PV sensor still reads high — this causes the optimizer to push `pv_heat_weight` to its lower bound. Periods with `indoor_temp >= ceiling` are now excluded from PV Pass 2 calibration.
- **`LIVING_ROOM_TEMP_ENTITY_ID` in InfluxDB query**: Living room temperature sensor now included in the Flux query entity filter, ensuring indoor temperature data is available for calibration.

### Technical Achievements

## [0.2.4] - 2026-04-17

### Added
- **Electricity Price-Aware Optimization**: Tibber-integrated price classification (CHEAP/NORMAL/EXPENSIVE) that shifts the binary search target temperature based on current electricity price relative to today's distribution. Feature flag `ELECTRICITY_PRICE_ENABLED` (default: `false`) — zero behaviour change until explicitly enabled.
- **`sensor.ml_heating_features`**: New HA sensor exporting all last-run features as attributes for debugging and diagnostics.
- **`sensor.ml_heating_price_level`**: New HA sensor showing current price classification, thresholds, and target offset.
- **Enhanced `sensor.ml_heating_learning`**: Now exports ALL learnable parameters unconditionally, plus per-channel diagnostics.
- **Heat Source Channel Architecture**: Decomposed heat-source learning with independent channels for heat pump, solar/PV, fireplace, and TV/electronics. Each channel has its own learnable parameters and prediction history.
- **`ENABLE_HEAT_SOURCE_CHANNELS` config variable**: Enable/disable decomposed heat-source learning (default: `true`).
- **Solar transition forecasting**: `SolarChannel.predict_future_contribution()` uses PV forecast array to predict future solar heat per 10-min step with exponential decay smoothing at sunset.
- **UFH Slab (Estrich) Thermal Model**: First-order lag between commanded outlet temperature and effective heating temperature, preventing spurious `+15°C` trajectory corrections.
- **`slab_time_constant_hours` as learnable parameter**: New adaptive parameter (default 1.0 h, bounds 0.25–4.0 h).
- **`slab_passive_delta` sensor**: New diagnostic metric (`inlet_temp - indoor_temp`) exported to HA.
- **`PV_CALIBRATION_INDOOR_CEILING` config variable**: Indoor temperature ceiling (default 23.0°C) for filtering blind-contaminated PV calibration periods.
- **`LIVING_ROOM_TEMP_ENTITY_ID` in InfluxDB query**: Living room temperature now included in entity filter for calibration.
- **New config variables**: `ELECTRICITY_PRICE_ENTITY_ID`, `PRICE_CHEAP_PERCENTILE`, `PRICE_EXPENSIVE_PERCENTILE`, `PRICE_TARGET_OFFSET`, `PRICE_EXPENSIVE_OVERSHOOT`, `SLAB_TIME_CONSTANT_HOURS`.

### Fixed
- **Control Stability**: Fixed "Deadbeat Control" oscillation by decoupling the control interval (30m) from the optimization horizon (4h).
- **HP-off outlet spike (35°C)**: Binary search now simulates "HP on" using the learned `delta_t_floor` when heat pump is off, preventing pointless 35°C setpoints.
- **PV routing at sunset**: `_is_pv_active()` now uses `max(pv_power_current, pv_power_smoothed)` to capture solar thermal lag.
- **PV smoothing window**: Shortened from 3h to `solar_decay_tau` (~30min), eliminating stale morning PV values in the afternoon.
- **Blind-contaminated PV calibration data**: Root cause fix for `pv_heat_weight` stuck at lower bound — periods with indoor temp above ceiling are now excluded from PV calibration.
- **`pv_heat_weight` bounds**: Default lowered from 0.0005 → 0.0002; lower bound from 0.0005 → 0.0001.
- **`cloud_factor_exponent` learning when disabled**: Online learning and batch calibration now correctly gated behind `CLOUD_COVER_CORRECTION_ENABLED`.
- **`solar_lag_minutes_delta` persistence**: Learning updates now persisted across restarts in `unified_thermal_state.json`.
- **`calibrate_delta_t_floor` sensitivity**: Raised minimum delta_t threshold from 0.5 → 1.0°C to prevent convergence to sub-1°C values.
- **PV decay period detection**: Replaced single-step filter with 6-step sliding-window crossing detection for gradual sunset transitions.

### Changed
- `pv_heat_weight` default 0.0005 → 0.0002, bounds lower limit 0.0005 → 0.0001.
- `predict_thermal_trajectory`: new optional `inlet_temp` parameter for slab model (backward-compatible).
- InfluxDB Flux query entity filter now includes `LIVING_ROOM_TEMP_ENTITY_ID`.

## [0.2.0] - 2026-02-10

### Added
- Initial release of ML Heating Underfloor addon
- Physics-based machine learning heating control optimized for underfloor heating
- Underfloor-specific thermal defaults (lower outlet temps, higher effectiveness)
- Complete parameter sync with .env configuration
- Cooling mode support with underfloor-specific bounds
- Heat source channel architecture for isolated learning
- Indoor trend protection to prevent parameter drift
- Full InfluxDB v2 integration with features bucket
- Solar correction and PV forecast integration
- Delta forecast calibration for local weather offsets

### Optimized for Underfloor
- CLAMP_MAX_ABS set to 35°C (protects floor covering)
- OUTLET_EFFECTIVENESS at 0.93 (large radiating surface)
- Conservative learning rates for slow thermal mass
- Extended training lookback (1800 hours) for screed slab dynamics
- Slab time constant parameter for Estrich thermal modeling
