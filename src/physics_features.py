"""
Enhanced feature builder for RealisticPhysicsModel with thermal momentum
analysis.

This module builds comprehensive physics features including:
- Original 19 features for backward compatibility
- NEW: 15 thermal momentum and extended lag features for enhanced temperature
  stability
- Thermal gradient analysis for overshoot prevention
- Extended lag features (10m, 60m) for thermal mass understanding
- Cyclical time encoding for daily/seasonal patterns
- Outlet effectiveness analysis for heat transfer optimization

Total: 34 sophisticated thermal intelligence features for ±0.1°C control
precision.
"""
import logging
import math
from datetime import datetime, timedelta, timezone
from typing import Dict, List, Optional, Tuple

import pandas as pd

# Support both package-relative and direct import
try:
    from . import config
    from .ha_client import HAClient
    from .influx_service import InfluxService, INLET_HISTORY_FALLBACK_DEFAULT
    from .live_history import fetch_live_histories
    from .sensor_buffer import SensorBuffer
except ImportError:
    import config  # type: ignore
    from ha_client import HAClient  # type: ignore
    from influx_service import InfluxService, INLET_HISTORY_FALLBACK_DEFAULT  # type: ignore
    from live_history import fetch_live_histories  # type: ignore
    from sensor_buffer import SensorBuffer  # type: ignore


def parse_hourly_pv_forecast(
    all_states: Optional[dict],
    max_hours: int,
    now: Optional[datetime] = None,
) -> List[float]:
    """Return raw electrical PV forecast [W] for hours 1..max_hours.

    Index 0 is the hour starting one hour from *now* (same convention as
    ``pv_forecast_{h}h``).  The list ends where the forecast entity has no
    more data, so its length equals the number of available hours (may be
    shorter than *max_hours*, or empty without a forecast).
    """
    if not config.PV_FORECAST_ENTITY_ID or not all_states or max_hours <= 0:
        return []
    state = all_states.get(config.PV_FORECAST_ENTITY_ID)
    attrs = state.get("attributes") if state else None
    if not attrs or "watts" not in attrs:
        return []
    now = now or datetime.now(timezone.utc)
    series: Dict[datetime, float] = {}
    for ts_str, watts in attrs["watts"].items():
        try:
            ts = datetime.fromisoformat(ts_str)
            if ts.tzinfo is None:
                ts = ts.replace(tzinfo=timezone.utc)
            series[ts.astimezone(timezone.utc)] = float(watts)
        except (TypeError, ValueError):
            continue
    if not series:
        return []
    last_ts = max(series)
    hourly: List[float] = []
    for hour in range(1, max_hours + 1):
        start = now + timedelta(hours=hour)
        if start > last_ts:
            break
        end = start + timedelta(hours=1)
        vals = [w for t, w in series.items() if start <= t < end]
        hourly.append(round(sum(vals) / len(vals), 1) if vals else 0.0)
    return hourly


# Forecast points further apart than this are not connected.
_MAX_FORECAST_GAP = timedelta(hours=3)


def _interpolate_forecast(series: pd.Series, moment: datetime) -> float:
    """
    Linear interpolation of a time-indexed power forecast at ``moment``.

    Returns 0 beyond the last point and inside long gaps.
    """
    points = [
        (
            stamp.tz_convert("UTC") if stamp.tz else stamp.tz_localize("UTC"),
            float(value),
        )
        for stamp, value in series.items()
    ]
    target = pd.Timestamp(moment)
    before = [p for p in points if p[0] <= target]
    after = [p for p in points if p[0] >= target]
    if not after:
        return 0.0
    right = min(after, key=lambda p: p[0])
    if not before:
        near = right[0] - target <= timedelta(hours=1)
        return right[1] if near else 0.0
    left = max(before, key=lambda p: p[0])
    span = right[0] - left[0]
    if span.total_seconds() <= 0:
        return left[1]
    if span > _MAX_FORECAST_GAP:
        return 0.0
    share = (target - left[0]) / span
    return left[1] + (right[1] - left[1]) * share


def calculate_thermodynamic_metrics(
    outlet_temp: float,
    inlet_temp: Optional[float],
    flow_rate: Optional[float],
    power_consumption: Optional[float],
    thermal_power_direct_w: Optional[float] = None,
    climate_mode: str = "heating",
    defrosting: bool = False,
) -> dict:
    """
    Calculate thermodynamic metrics (COP, Power, Delta T).
    """
    # Process inputs
    inlet_temp_f = float(inlet_temp) if inlet_temp is not None else outlet_temp
    flow_rate_f = float(flow_rate) if flow_rate is not None else 0.0
    power_consumption_f = (
        float(power_consumption) if power_consumption is not None else 0.0
    )

    # Delta T
    delta_t = outlet_temp - inlet_temp_f

    # Thermal Power (kW)
    # Q = m * c * dT
    # Flow rate L/min -> kg/s (approx / 60)
    # Specific heat capacity kJ/kg*K
    spread_thermal_power_kw = (
        (flow_rate_f / 60.0) * config.SPECIFIC_HEAT_CAPACITY * delta_t
    )
    thermal_power_kw = spread_thermal_power_kw
    thermal_power_source = "spread"
    if (
        getattr(config, "THERMAL_POWER_SOURCE", "spread") == "direct"
        and thermal_power_direct_w is not None
    ):
        try:
            direct_kw = float(thermal_power_direct_w) / 1000.0
        except (TypeError, ValueError):
            direct_kw = float("nan")
        if math.isfinite(direct_kw):
            thermal_power_kw = direct_kw
            thermal_power_source = "direct"
            if climate_mode == "heating" and not defrosting:
                thermal_power_kw = max(0.0, thermal_power_kw)

    # COP
    electrical_power_kw = power_consumption_f / 1000.0
    if electrical_power_kw > 0.1:
        cop_realtime = thermal_power_kw / electrical_power_kw
    else:
        cop_realtime = 0.0

    return {
        "inlet_temp": inlet_temp_f,
        "flow_rate": flow_rate_f,
        "power_consumption": power_consumption_f,
        "delta_t": delta_t,
        "thermal_power_kw": thermal_power_kw,
        "cop_realtime": cop_realtime,
        "thermal_power_source": thermal_power_source,
    }


def build_physics_features(
    ha_client: HAClient,
    influx_service: InfluxService,
    sensor_buffer: Optional[SensorBuffer] = None,
    climate_mode: str = "heating",
    target_indoor_temp_override: Optional[float] = None,
) -> Tuple[Optional[pd.DataFrame], list[float]]:
    """
    Build enhanced features for RealisticPhysicsModel with thermal momentum.
    
    Creates 40 physics features including original 19 + 15 new thermal features
    + 6 thermodynamic:
    - Core temperatures: outlet, inlet, indoor_lag_30m, target, outdoor
    - System states: dhw_heating, dhw_disinfection, dhw_boost_heater,
      defrosting
    - External sources: pv_now, fireplace_on, tv_on
    - Forecasts: temp_forecast_1h-12h, pv_forecast_1h-12h
    - NEW: Thermal momentum, extended lag, delta analysis, cyclical time
    - THERMODYNAMIC: Delta T, Thermal Power, COP
    
    Args:
        ha_client: Home Assistant client
        influx_service: InfluxDB service
        sensor_buffer: Optional in-memory buffer for sensor smoothing
        climate_mode: Current climate mode for mode-aware demand features
        target_indoor_temp_override: Pre-resolved target temperature to use
            instead of reading Home Assistant again
        
    Returns:
        DataFrame with single row containing all features, or None if missing
    """
    # Fetch current sensor values
    all_states = ha_client.get_all_states()
    normalized_climate_mode = (
        str(climate_mode).lower() if climate_mode else "heating"
    )
    if normalized_climate_mode not in {"heating", "cooling"}:
        normalized_climate_mode = "heating"

    actual_indoor = ha_client.get_state(
        config.INDOOR_TEMP_ENTITY_ID, all_states
    )
    # Fetch living room temp for fireplace analysis
    living_room_temp = ha_client.get_state(
        config.LIVING_ROOM_TEMP_ENTITY_ID, all_states
    )
    outdoor_temp = ha_client.get_state(
        config.OUTDOOR_TEMP_ENTITY_ID, all_states
    )
    outlet_temp = ha_client.get_state(
        config.ACTUAL_OUTLET_TEMP_ENTITY_ID, all_states
    )
    target_entity_id = config.TARGET_INDOOR_TEMP_ENTITY_ID
    if (
        target_indoor_temp_override is None
        and normalized_climate_mode == "cooling"
        and getattr(config, "TARGET_INDOOR_TEMP_COOLING_ENTITY_ID", "")
    ):
        target_entity_id = config.TARGET_INDOOR_TEMP_COOLING_ENTITY_ID

    target_indoor_temp = (
        target_indoor_temp_override
        if target_indoor_temp_override is not None
        else ha_client.get_state(target_entity_id, all_states)
    )
    
    # Fetch thermodynamic sensors (New in Feature/Sensor-Update)
    inlet_temp = ha_client.get_state(config.INLET_TEMP_ENTITY_ID, all_states)
    flow_rate = ha_client.get_state(config.FLOW_RATE_ENTITY_ID, all_states)
    power_consumption = ha_client.get_state(
        config.POWER_CONSUMPTION_ENTITY_ID, all_states
    )
    use_direct_thermal_power = (
        getattr(config, "THERMAL_POWER_SOURCE", "spread") == "direct"
    )
    thermal_power_direct = (
        ha_client.get_state(config.THERMAL_POWER_ENTITY_ID, all_states)
        if use_direct_thermal_power and getattr(config, "THERMAL_POWER_ENTITY_ID", "")
        else None
    )
    defrosting_now = (
        ha_client.get_state(
            config.DEFROST_STATUS_ENTITY_ID, all_states, is_binary=True
        )
        or False
        if use_direct_thermal_power
        else False
    )

    flow_rate_available = flow_rate is not None
    inlet_temp_available = inlet_temp is not None
    try:
        flow_rate_available = flow_rate_available and math.isfinite(float(flow_rate))
    except (TypeError, ValueError):
        flow_rate_available = False
    try:
        inlet_temp_available = inlet_temp_available and math.isfinite(float(inlet_temp))
    except (TypeError, ValueError):
        inlet_temp_available = False

    # Apply sensor smoothing if buffer is available
    if sensor_buffer:
        # Indoor Temp (15 min smoothing)
        avg_indoor = sensor_buffer.get_average(
            config.INDOOR_TEMP_ENTITY_ID, 15
        )
        if avg_indoor is not None:
            actual_indoor = avg_indoor

        # Outdoor Temp (30 min smoothing)
        avg_outdoor = sensor_buffer.get_average(
            config.OUTDOOR_TEMP_ENTITY_ID, 30
        )
        if avg_outdoor is not None:
            outdoor_temp = avg_outdoor

        # Outlet Temp (5 min smoothing)
        avg_outlet = sensor_buffer.get_average(
            config.ACTUAL_OUTLET_TEMP_ENTITY_ID, 5
        )
        if avg_outlet is not None:
            outlet_temp = avg_outlet

        # Inlet Temp (5 min smoothing)
        avg_inlet = sensor_buffer.get_average(config.INLET_TEMP_ENTITY_ID, 5)
        if avg_inlet is not None:
            inlet_temp = avg_inlet

        # Flow Rate (5 min smoothing)
        avg_flow = sensor_buffer.get_average(config.FLOW_RATE_ENTITY_ID, 5)
        if avg_flow is not None:
            flow_rate = avg_flow

    # Check for missing critical data
    if None in [actual_indoor, outdoor_temp, outlet_temp, target_indoor_temp]:
        logging.error("Missing critical sensor data. Cannot build features.")
        return None, []
    
    # Get extended history for thermal momentum features
    # Need 18 steps for 180-minute solar lag buffer (18 * 10min = 180min)
    extended_steps = max(18, config.HISTORY_STEPS)
    # Need enough points to represent a 60-minute inlet lag at current history cadence.
    history_step_minutes = max(
        1,
        int(
            getattr(
                config,
                "HISTORY_STEP_MINUTES",
                getattr(config, "CYCLE_INTERVAL_MINUTES", 10),
            )
        ),
    )
    steps_per_hour = max(1, int(round(60 / history_step_minutes)))
    # HA history first, InfluxDB as fallback (see live_history).
    # +1 keeps indexing stable for the "now vs N-steps-ago" delta pattern.
    histories = fetch_live_histories(
        ha_client, influx_service, extended_steps, steps_per_hour + 1
    )
    outlet_history = histories["outlet"][0]
    indoor_history, history_sample_count = histories["indoor"]
    pv_history = histories["pv"][0]
    inlet_lag_history = histories["inlet"][0]
    indoor_history_available = history_sample_count >= 6
    
    if len(indoor_history) < 6 or len(outlet_history) < 3:
        logging.error(
            "Insufficient history for enhanced features. "
            f"Need 6 indoor + 3 outlet, got {len(indoor_history)} "
            f"+ {len(outlet_history)}."
        )
        return None, []
    
    # System states (binary) - default to False if unavailable
    dhw_heating = ha_client.get_state(
        config.DHW_STATUS_ENTITY_ID, all_states, is_binary=True
    ) or False
    dhw_disinfection = ha_client.get_state(
        config.DISINFECTION_STATUS_ENTITY_ID, all_states, is_binary=True
    ) or False
    dhw_boost_heater = ha_client.get_state(
        config.DHW_BOOST_HEATER_STATUS_ENTITY_ID, all_states, is_binary=True
    ) or False
    defrosting = ha_client.get_state(
        config.DEFROST_STATUS_ENTITY_ID, all_states, is_binary=True
    ) or False
    minutes_since_defrost = (
        sensor_buffer.get_minutes_since_active(config.DEFROST_STATUS_ENTITY_ID)
        if sensor_buffer is not None
        and hasattr(sensor_buffer, "get_minutes_since_active")
        else None
    )
    if minutes_since_defrost is None:
        minutes_since_defrost = (
            0.0
            if defrosting
            else max(
                1_000_000.0,
                float(getattr(config, "DEFROST_RECOVERY_GRACE_MINUTES", 45))
                + 1.0,
            )
        )
    
    # External heat sources
    # Sum all PV power sources
    pv_now = ha_client.get_state(config.PV_POWER_ENTITY_ID, all_states) or 0.0
    pv_now = float(pv_now)

    # Solar correction helper (input_number percentage from Home Assistant)
    solar_correction_enabled = getattr(config, "SOLAR_CORRECTION_ENABLED", True)
    solar_percent_default = getattr(
        config, "SOLAR_CORRECTION_DEFAULT_PERCENT", 100.0
    )
    solar_percent_min = getattr(config, "SOLAR_CORRECTION_MIN_PERCENT", 0.0)
    solar_percent_max = getattr(config, "SOLAR_CORRECTION_MAX_PERCENT", 100.0)
    solar_correction_percent = float(solar_percent_default)
    solar_correction_factor = 1.0

    if solar_correction_enabled:
        solar_percent_raw = ha_client.get_state(
            config.SOLAR_CORRECTION_ENTITY_ID, all_states
        )
        if solar_percent_raw is None:
            logging.warning(
                "Solar correction sensor unavailable (%s). Using default %.1f%%",
                config.SOLAR_CORRECTION_ENTITY_ID,
                solar_percent_default,
            )
        else:
            try:
                solar_correction_percent = float(solar_percent_raw)
            except (TypeError, ValueError):
                logging.warning(
                    "Invalid solar correction value '%s'. Using default %.1f%%",
                    solar_percent_raw,
                    solar_percent_default,
                )
                solar_correction_percent = float(solar_percent_default)

        solar_correction_percent = max(
            solar_percent_min,
            min(solar_percent_max, solar_correction_percent),
        )
        solar_correction_factor = solar_correction_percent / 100.0
    
    # Wind speed for ML correction (affects convective heat loss)
    wind_speed = ha_client.get_state(config.WIND_SPEED_ENTITY_ID, all_states) or 0.0
    wind_speed = float(wind_speed)

    fireplace_on = ha_client.get_state(
        config.FIREPLACE_STATUS_ENTITY_ID, all_states, is_binary=True
    ) or False
    tv_on = ha_client.get_state(
        config.TV_STATUS_ENTITY_ID, all_states, is_binary=True
    ) or False
    
    # PV Forecasts with correct 'watts' attribute parsing (support up to _n_fc_full hours:
    # TRAJECTORY_STEPS when forecast mode is off, max(TRAJECTORY_STEPS, PV_TRAJ_MAX_STEPS) when on)
    _n_fc = config.TRAJECTORY_STEPS
    _pre_cool_horizon = int(getattr(config, "PRE_COOL_HORIZON_HOURS", _n_fc))
    # When cooling pre-cool is active, fetch the full pre-cool horizon so
    # runtime decisions can use live 1h..12h forecasts instead of falling back
    # to repeated current conditions beyond TRAJECTORY_STEPS.
    _cooling_forecast_horizon = (
        max(_n_fc, _pre_cool_horizon)
        if (
            normalized_climate_mode == "cooling"
            and getattr(config, "PRE_COOL_ENABLED", True)
        )
        else _n_fc
    )
    # When forecast-driven trajectory mode is active, fetch a wider horizon so
    # compute_forecast_driven_trajectory_steps() can see beyond TRAJECTORY_STEPS.
    _n_fc_full = (
        max(_cooling_forecast_horizon, int(getattr(config, "PV_TRAJ_MAX_STEPS", _cooling_forecast_horizon)))
        if getattr(config, "PV_TRAJ_FORECAST_MODE_ENABLED", False)
        else _cooling_forecast_horizon
    )
    if _n_fc_full > _n_fc:
        logging.debug(
            "Extending runtime forecast feature horizon: base=%dh full=%dh "
            "(mode=%s, pre_cool_horizon=%s)",
            _n_fc,
            _n_fc_full,
            normalized_climate_mode,
            (
                f"{_pre_cool_horizon}h"
                if _cooling_forecast_horizon > _n_fc
                else "n/a"
            ),
        )
    pv_forecasts = [0.0] * _n_fc_full
    if config.PV_FORECAST_ENTITY_ID:
        try:
            from datetime import timezone, timedelta
            pv_state = all_states.get(config.PV_FORECAST_ENTITY_ID)
            pv_forecast_data = (
                pv_state.get("attributes") if pv_state else None
            )
            # CORRECT: Look for 'watts' attribute, not 'forecast'
            if pv_forecast_data and "watts" in pv_forecast_data:
                now = datetime.now(timezone.utc)
                watts_data = pv_forecast_data["watts"]
                # Convert timestamp strings to pandas timestamps
                forecast_dict = {}
                for ts_str, watts in watts_data.items():
                    try:
                        ts = datetime.fromisoformat(ts_str)
                        forecast_dict[pd.Timestamp(ts)] = float(watts)
                    except Exception as e_parse:
                        logging.debug(
                            f"Could not parse timestamp {ts_str}: {e_parse}"
                        )
                        continue
                if forecast_dict:
                    s = pd.Series(forecast_dict, dtype=float).sort_index()
                    # Value expected exactly h hours from now: the
                    # trajectory uses entry h as the state at t = +h.
                    hourly = [
                        round(
                            _interpolate_forecast(
                                s, now + timedelta(hours=hour)
                            ),
                            1,
                        )
                        for hour in range(1, _n_fc_full + 1)
                    ]
                    # Pad to _n_fc_full if less
                    while len(hourly) < _n_fc_full:
                        hourly.append(hourly[-1] if hourly else 0.0)
                    pv_forecasts = hourly[:_n_fc_full]
                    logging.debug(
                        f"PV forecast parsed successfully: {pv_forecasts}W"
                    )
                else:
                    logging.debug("No valid PV forecast timestamps parsed")
            else:
                keys = (
                    list(pv_forecast_data.keys())
                    if pv_forecast_data
                    else 'no attributes'
                )
                logging.debug(
                    f"PV forecast entity missing 'watts' attribute: {keys}"
                )
        except Exception as e:
            logging.debug(f"Could not fetch PV forecast: {e}")
            pv_forecasts = [0.0] * _n_fc_full

    # Preserve raw electrical PV output before applying the thermal
    # solar-correction factor.  This uncorrected value is used for
    # purely-electrical decisions (PV surplus CHEAP override, trajectory
    # scaling) where we want to know the actual panel output, not the
    # fraction that contributes to house thermal gain.
    pv_now_electrical = float(pv_now)
    # Preserve raw PV history for ML features that are trained on electrical
    # (uncorrected) PV generation scale.
    pv_history_electrical = list(pv_history)
    # Preserve raw electrical PV forecasts before applying the thermal
    # correction factor.  compute_forecast_driven_trajectory_steps() compares
    # against PV_TRAJ_THRESHOLD_W which is defined in electrical watts, so it
    # must receive uncorrected values (matching pv_now_electrical).
    pv_forecasts_electrical = list(pv_forecasts)

    def _scale_pv_value(value: object) -> float:
        try:
            return float(value) * solar_correction_factor
        except (TypeError, ValueError):
            return 0.0

    # Apply global solar correction consistently to all thermal PV inputs.
    pv_now *= solar_correction_factor
    pv_forecasts = [_scale_pv_value(p) for p in pv_forecasts]
    pv_history = [_scale_pv_value(p) for p in pv_history]

    logging.debug(
        "Solar correction: enabled=%s, percent=%.1f%%, factor=%.3f",
        solar_correction_enabled,
        solar_correction_percent,
        solar_correction_factor,
    )
    
    # Convert to float for calculations first
    actual_indoor_f = (
        float(actual_indoor) if actual_indoor is not None else 20.0
    )
    outdoor_temp_f = (
        float(outdoor_temp) if outdoor_temp is not None else 0.0
    )
    outlet_temp_f = (
        float(outlet_temp) if outlet_temp is not None else 30.0
    )
    target_temp_f = (
        float(target_indoor_temp) if target_indoor_temp is not None else 20.0
    )

    # Process thermodynamic sensors
    thermo_metrics = calculate_thermodynamic_metrics(
        outlet_temp_f,
        inlet_temp,
        flow_rate,
        power_consumption,
        thermal_power_direct_w=thermal_power_direct,
        climate_mode=normalized_climate_mode,
        defrosting=bool(defrosting_now),
    )

    inlet_temp_f = thermo_metrics["inlet_temp"]
    flow_rate_f = thermo_metrics["flow_rate"]
    power_consumption_f = thermo_metrics["power_consumption"]
    delta_t = thermo_metrics["delta_t"]
    thermal_power_kw = thermo_metrics["thermal_power_kw"]
    cop_realtime = thermo_metrics["cop_realtime"]

    # Thermal loading trend of the floor slab over 60 min:
    # positive → slab absorbing heat; near zero → equilibrium; negative → cool-down.
    # If inlet history falls back to all-default values (e.g. query failure),
    # treat history as unavailable and force neutral trend.
    inlet_history_default = INLET_HISTORY_FALLBACK_DEFAULT
    has_only_default_inlet_history = (
        len(inlet_lag_history) > 0
        and all(
            abs(float(v) - inlet_history_default) < 1e-9
            for v in inlet_lag_history
        )
    )
    if has_only_default_inlet_history:
        d_inlet_temp_60min = 0.0
    elif len(inlet_lag_history) >= steps_per_hour:
        d_inlet_temp_60min = inlet_temp_f - float(inlet_lag_history[-steps_per_hour])
    else:
        d_inlet_temp_60min = 0.0  # fallback: inlet history not yet filled
    # Binary equilibrium flag: |ΔT_rl over 60 min| < 0.3 K → thermal steady state
    is_equilibrium = 1.0 if abs(d_inlet_temp_60min) < 0.3 else 0.0

    # Get calibrated temperature forecasts using delta correction (support up to _n_fc_full hours)
    try:
        # Check if delta calibration is enabled and available
        if (
            hasattr(config, 'ENABLE_DELTA_FORECAST_CALIBRATION') and
            config.ENABLE_DELTA_FORECAST_CALIBRATION and
            hasattr(ha_client, 'get_calibrated_hourly_forecast')
        ):
            temp_forecasts = ha_client.get_calibrated_hourly_forecast(
                current_outdoor_temp=outdoor_temp_f,
                enable_delta_calibration=True,
                n=_n_fc_full,
            )
        else:
            temp_forecasts = ha_client.get_hourly_forecast(n=_n_fc_full)
        # Ensure we have a valid list of forecasts
        if not isinstance(temp_forecasts, list) or len(temp_forecasts) == 0:
            # Fallback to default values if forecasts are invalid
            temp_forecasts = [outdoor_temp_f] * _n_fc_full
        # Pad short-but-valid arrays from the last available forecast so we
        # preserve real forecast structure instead of replacing it with the
        # current outdoor temperature.
        while len(temp_forecasts) < _n_fc_full:
            temp_forecasts.append(temp_forecasts[-1] if temp_forecasts else outdoor_temp_f)
    except Exception as e:
        logging.debug(f"Could not fetch temperature forecasts: {e}")
        temp_forecasts = [outdoor_temp_f] * _n_fc_full
    
    # Get cloud cover forecasts (only when cloud correction is enabled)
    cloud_cover_forecasts = [0.0] * _n_fc_full  # Default: clear sky (no correction)
    if getattr(config, "CLOUD_COVER_CORRECTION_ENABLED", False):
        try:
            if hasattr(ha_client, 'get_hourly_cloud_cover'):
                cloud_cover_forecasts = ha_client.get_hourly_cloud_cover(n=_n_fc_full)
                # Ensure we have a valid list
                if not isinstance(cloud_cover_forecasts, list) or len(cloud_cover_forecasts) < _n_fc_full:
                    cloud_cover_forecasts = [0.0] * _n_fc_full
                # Pad to _n_fc_full if less
                while len(cloud_cover_forecasts) < _n_fc_full:
                    cloud_cover_forecasts.append(cloud_cover_forecasts[-1] if cloud_cover_forecasts else 0.0)
        except Exception as e:
            logging.debug(f"Could not fetch cloud cover forecasts: {e}")
            cloud_cover_forecasts = [0.0] * _n_fc_full

        avg_cc = sum(cloud_cover_forecasts) / len(cloud_cover_forecasts)
        _cc_labels = " ".join(
            f"{h}h={cloud_cover_forecasts[h - 1]:.0f}%" for h in range(1, _n_fc_full + 1)
        )
        logging.debug(
            "☁️ Cloud cover features: %s (avg=%.1f%%)",
            _cc_labels,
            avg_cc,
        )

    # Get current time for cyclical encoding
    now = datetime.now()
    current_hour = now.hour
    current_month = now.month
    
    # Calculate time period for gradient (in hours)
    time_period = config.HISTORY_STEP_MINUTES / 60.0

    forecast_temp_at_horizon = temp_forecasts[_n_fc - 1]
    thermal_demand_delta = (
        forecast_temp_at_horizon - target_temp_f
        if normalized_climate_mode == "cooling"
        else target_temp_f - forecast_temp_at_horizon
    )
    thermal_demand_forecast = max(0.0, thermal_demand_delta * 0.1)

    # Without any history the placeholder values would fake a temperature
    # jump: use the current reading. A measured 21.0 is a normal value.
    if history_sample_count == 0:
        indoor_history = [actual_indoor_f] * len(indoor_history)
    hist_start = float(indoor_history[0])
    hist_10m = float(indoor_history[-1])
    hist_60m = float(indoor_history[-6])
    hist_30m = float(indoor_history[-3])

    # Build enhanced feature dictionary with thermal momentum features
    features = {
        # Living room temp for fireplace analysis
        'living_room_temp': float(living_room_temp) if living_room_temp is not None else None,
        # === ORIGINAL 19 FEATURES (for backward compatibility) ===
        # Core temperatures
        'outlet_temp': outlet_temp_f,
        'indoor_temp_lag_30m': hist_30m,  # 30 min ago
        'target_temp': target_temp_f,
        'outdoor_temp': outdoor_temp_f,
        # System states
        'dhw_heating': float(dhw_heating),
        'dhw_disinfection': float(dhw_disinfection),
        'dhw_boost_heater': float(dhw_boost_heater),
        'defrosting': float(defrosting),
        'minutes_since_defrost': minutes_since_defrost,
        # External heat sources
        'pv_now': float(pv_now),
        'pv_now_electrical': float(pv_now_electrical),
        'solar_correction_percent': float(solar_correction_percent),
        'solar_correction_factor': float(solar_correction_factor),
        'solar_correction_enabled': float(solar_correction_enabled),
        'fireplace_on': float(fireplace_on),
        'tv_on': float(tv_on),
        # Weather forecasts (1-_n_fc_full hours; includes extended horizon when forecast mode is active)
        **{f'temp_forecast_{h}h': float(temp_forecasts[h - 1]) for h in range(1, _n_fc_full + 1)},
        # PV forecasts (1-_n_fc_full hours; includes extended horizon when forecast mode is active)
        **{f'pv_forecast_{h}h': float(pv_forecasts[h - 1]) for h in range(1, _n_fc_full + 1)},
        # Raw electrical PV forecasts for trajectory algorithm — only written when
        # PV_TRAJ_FORECAST_MODE_ENABLED is true.  These match the scale of
        # pv_now_electrical and PV_TRAJ_THRESHOLD_W (compare against raw watts).
        **(
            {f'pv_forecast_electrical_{h}h': float(pv_forecasts_electrical[h - 1]) for h in range(1, _n_fc_full + 1)}
            if getattr(config, "PV_TRAJ_FORECAST_MODE_ENABLED", False)
            else {}
        ),
        # Cloud cover forecasts (1-_n_fc_full hours, 0-100%)
        **{f'cloud_cover_forecast_{h}h': float(cloud_cover_forecasts[h - 1]) for h in range(1, _n_fc_full + 1)},
        # P0 Priority: Thermal momentum analysis (3 features)
        'temp_diff_indoor_outdoor': actual_indoor_f - outdoor_temp_f,
        # Change per hour between the two newest history steps (matches the
        # per-cycle gradient used in the ML calibrations).
        'indoor_temp_gradient': (
            (float(indoor_history[-1]) - float(indoor_history[-2]))
            / time_period
        ),
        'outlet_indoor_diff': outlet_temp_f - actual_indoor_f,
        # P0 Priority: Extended lag features (4 features)
        'indoor_temp_lag_10m': hist_10m,  # 10 min ago
        'indoor_temp_lag_60m': hist_60m,  # 60 min ago
        'outlet_temp_lag_30m': float(outlet_history[-3]),  # 30 min ago
        'outlet_temp_change': outlet_temp_f - float(outlet_history[-1]),
        # P1 Priority: Delta analysis (3 features)
        'indoor_temp_delta_10m': actual_indoor_f - hist_10m,
        'indoor_temp_delta_30m': actual_indoor_f - hist_30m,
        'indoor_temp_delta_60m': actual_indoor_f - hist_60m,
        # P1 Priority: Cyclical time encoding (4 features)
        'hour_sin': math.sin(2 * math.pi * current_hour / 24),
        'hour_cos': math.cos(2 * math.pi * current_hour / 24),
        'month_sin': math.sin(2 * math.pi * (current_month - 1) / 12),
        'month_cos': math.cos(2 * math.pi * (current_month - 1) / 12),
        # P2 Priority: Outlet effectiveness analysis (1 feature)
        'outlet_effectiveness_ratio': ((actual_indoor_f - target_temp_f) / max(0.1, outlet_temp_f - actual_indoor_f)),
        # === THERMODYNAMIC FEATURES (Feature/Sensor-Update) ===
        'inlet_temp': inlet_temp_f,
        'flow_rate': flow_rate_f,
        'power_consumption': power_consumption_f,
        'delta_t': delta_t,
        'thermal_power_kw': thermal_power_kw,
        'cop_realtime': cop_realtime,
        # === WEEK 4 ENHANCED FORECAST FEATURES ===
        # Enhanced forecast analysis (3 new features)
        # °C/hour trend (use up to TRAJECTORY_STEPS hours)
        'temp_trend_forecast': ((forecast_temp_at_horizon - outdoor_temp_f) / _n_fc),
        # Legacy feature name retained for compatibility; value is mode-aware.
        'heating_demand_forecast': thermal_demand_forecast,
        # Net thermal load (use TRAJECTORY_STEPS hours)
        'combined_forecast_thermal_load': (
            thermal_demand_forecast
            - (pv_forecasts[_n_fc - 1] * 0.001)
        ),
        # PV power history for solar lag computation
        'pv_power_history': pv_history,
        # Raw electrical PV history for cooling ML feature extraction.
        'pv_power_history_electrical': pv_history_electrical,
        # === ML CORRECTION ADDITIONAL FEATURES ===
        'wind_speed': wind_speed,
        'is_weekend': 1.0 if datetime.now().weekday() >= 5 else 0.0,
        'indoor_margin_rate': 0.0,  # computed by calibration from history; 0.0 at inference
        # === SLAB THERMAL STATE FEATURES ===
        # Change in return temp over 60 min: thermal loading trend of the floor slab
        'd_inlet_temp_60min': d_inlet_temp_60min,
        # Binary flag: 1.0 when |ΔT_rl over 60 min| < 0.3 K → system in thermal steady state
        'is_equilibrium': is_equilibrium,
    }
    feature_frame = pd.DataFrame([features])
    feature_frame.attrs["balance_observation_availability"] = {
        "flow_rate_available": flow_rate_available,
        "inlet_temp_available": inlet_temp_available,
        "indoor_history_available": indoor_history_available,
    }
    return feature_frame, outlet_history
