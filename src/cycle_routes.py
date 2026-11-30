"""
Cycle route handlers for each system state.

Each route handler encapsulates the logic for one system state (HEATING,
COOLING, BLOCKING, IDLE).  The main loop determines the state once, then
calls the appropriate route.

Shared steps that run across multiple states are defined as standalone
functions and called explicitly from each route that needs them, giving
full control over execution order.
"""
from __future__ import annotations

import logging
import math
import os
import time
from datetime import datetime, timezone

import numpy as np
import pandas as pd

from . import config
from .building_curve import BuildingCurvePublisher
from .building_gain_window import BalanceSettings, BuildingGainWindow
from .cycle_context import CycleContext
from .ha_client import get_sensor_attributes
from .heat_source_channels import _is_heat_pump_active
from .heating_controller import SensorDataManager
from .model_wrapper import simplified_outlet_prediction
from .outlet_stability import has_heat_demand, slew_limit
from .physics_features import build_physics_features
from .shadow_mode import get_shadow_output_entity_id
from .state_manager import load_state, save_state
from .temperature_control import apply_ema_smoothing
from .thermal_constants import PhysicsConstants


# ---------------------------------------------------------------------------
# Shared step functions (used by multiple routes)
# ---------------------------------------------------------------------------


def step_get_sensor_data(ctx: CycleContext) -> bool:
    """Fetch current sensor values.  Returns False if critical sensors missing."""
    sensor_manager = SensorDataManager()
    sensor_data, missing_sensors = sensor_manager.get_sensor_data(
        ctx.ha_client, ctx.cycle_number
    )
    if missing_sensors:
        sensor_manager.handle_missing_sensors(ctx.ha_client, missing_sensors)
        return False

    ctx.sensor_data = sensor_data
    ctx.target_indoor_temp = sensor_data["target_indoor_temp"]
    ctx.actual_indoor = sensor_data["actual_indoor"]
    ctx.actual_outlet_temp = sensor_data["actual_outlet_temp"]
    ctx.avg_other_rooms_temp = sensor_data["avg_other_rooms_temp"]
    ctx.fireplace_on = sensor_data["fireplace_on"]
    ctx.outdoor_temp = sensor_data["outdoor_temp"]
    ctx.owm_temp = sensor_data["owm_temp"]
    return True


def step_apply_cooling_target(ctx: CycleContext) -> None:
    """In cooling mode, override target from cooling-specific entity."""
    if (
        ctx.climate_mode == "cooling"
        and getattr(config, "TARGET_INDOOR_TEMP_COOLING_ENTITY_ID", "")
    ):
        _cooling_target = ctx.ha_client.get_state(
            config.TARGET_INDOOR_TEMP_COOLING_ENTITY_ID, ctx.all_states
        )
        if _cooling_target is not None:
            try:
                ctx.target_indoor_temp = float(_cooling_target)
                logging.info(
                    "❄️ Using cooling target entity: %.1f°C",
                    ctx.target_indoor_temp,
                )
            except (TypeError, ValueError):
                logging.warning(
                    "❄️ Cooling target entity returned non-numeric value '%s'"
                    " — using heating target %.1f°C instead.",
                    _cooling_target,
                    float(ctx.target_indoor_temp),
                )


def step_determine_prediction_indoor(ctx: CycleContext) -> None:
    """Choose prediction indoor temp (fireplace-aware + transient drop filter)."""
    if ctx.fireplace_on:
        ctx.prediction_indoor_temp = ctx.avg_other_rooms_temp
        logging.debug("Fireplace ON. Using avg other rooms temp for prediction.")
    else:
        ctx.prediction_indoor_temp = ctx.actual_indoor
        logging.debug("Fireplace is OFF. Using main indoor temp for prediction.")

    # TRANSIENT DROP FILTER: Only applies in HEATING mode.
    if (
        ctx.climate_mode != "cooling"
        and ctx.last_indoor_temp is not None
        and ctx.prediction_indoor_temp is not None
    ):
        _drop = ctx.last_indoor_temp - ctx.prediction_indoor_temp
        if _drop > 0.25:
            _extrapolated = ctx.last_indoor_temp - 0.02
            logging.warning(
                "🚪 Transient drop filter: indoor temp dropped "
                "%.3f°C (%.2f → %.2f). Using extrapolated temp "
                "%.2f instead to prevent unnecessary heating.",
                _drop,
                ctx.last_indoor_temp,
                ctx.prediction_indoor_temp,
                _extrapolated,
            )
            ctx.prediction_indoor_temp = _extrapolated


def step_build_features(ctx: CycleContext) -> bool:
    """Build physics features.  Returns False if features unavailable."""
    features, outlet_history = build_physics_features(
        ctx.ha_client,
        ctx.influx_service,
        ctx.sensor_buffer,
        climate_mode=ctx.climate_mode,
        target_indoor_temp_override=ctx.target_indoor_temp,
    )
    if features is None:
        logging.warning("Feature building failed, skipping cycle.")
        return False

    ctx.features = features
    ctx.outlet_history = outlet_history

    # Convert DataFrame to dict for safe access
    if isinstance(features, pd.DataFrame):
        ctx.features_dict = (
            features.iloc[0].to_dict() if not features.empty else {}
        )
        ctx.features_dict.update(
            features.attrs.get("balance_observation_availability", {})
        )
    else:
        ctx.features_dict = features if isinstance(features, dict) else {}
    return True


def _attach_hp_learning_weight(ctx: CycleContext) -> None:
    """Feature ``hp_run_weight`` for HP learning (opt-in, sensor required)."""
    if not (
        getattr(config, "HP_START_ESTIMATE_ENABLED", False)
        and getattr(config, "HP_START_ESTIMATE_USE_FOR_LEARNING", False)
        and ctx.features_dict is not None
    ):
        return
    try:
        from .hp_start_estimate import learning_weight, read_hp_start_estimate

        weight = learning_weight(
            read_hp_start_estimate(
                ctx.all_states or {}, getattr(ctx, "climate_mode", "heating")
            ),
            float(config.CYCLE_INTERVAL_MINUTES),
        )
    except Exception as exc:
        logging.warning("HP learning weight unavailable: %s", exc)
        weight = None
    if weight is not None:
        ctx.features_dict["hp_run_weight"] = weight


def _attach_hp_start_window(ctx: CycleContext) -> None:
    """Expose the external start/runtime window to the trajectory model."""
    if not (
        getattr(config, "HP_START_ESTIMATE_ENABLED", False)
        and getattr(config, "HP_START_ESTIMATE_USE_FOR_TRAJECTORY", False)
    ):
        if ctx.wrapper is not None:
            ctx.wrapper._hp_start_window = None
            ctx.wrapper._hp_start_estimate = None
        return
    try:
        from .hp_start_estimate import read_hp_start_estimate, trajectory_window

        mode = getattr(ctx, "climate_mode", "heating")
        estimate = read_hp_start_estimate(ctx.all_states or {}, mode)
        window = trajectory_window(estimate)
    except Exception as exc:
        logging.warning("HP start estimate unavailable: %s", exc)
        estimate = None
        window = None
    if ctx.wrapper is not None:
        ctx.wrapper._hp_start_window = window
        ctx.wrapper._hp_start_estimate = estimate
        try:
            required = float(estimate.attributes["required_supply_c"])
            reference = required - float(
                config.HP_START_ESTIMATE_REQUIRED_OFFSET_K
            )
            ctx.wrapper._hp_start_reference_outlet = (
                reference if math.isfinite(reference) else None
            )
        except (AttributeError, KeyError, TypeError, ValueError):
            ctx.wrapper._hp_start_reference_outlet = None


def _attach_cost_offset(ctx: CycleContext, optimizer) -> None:
    """Add the PV/feed-in aware ``cost_target_offset`` to ``ctx.price_data``."""
    from .price_optimizer import get_hp_power_tracker

    now = datetime.now(timezone.utc)
    features = ctx.features_dict or {}
    tracker = get_hp_power_tracker()
    tracker.record(
        features, getattr(ctx, "climate_mode", "heating"), now=now
    )
    hp_kw = tracker.expected_power_kw(now=now)
    household_offset_kw = max(
        0.0,
        float(
            getattr(config, "PRICE_COST_HOUSEHOLD_POWER_OFFSET_KW", 0.7)
        ),
    )
    expected_load_kw = hp_kw + household_offset_kw

    # Use every available PV forecast hour up to the look-ahead window,
    # independent of the (mode dependent) trajectory feature horizon.
    from .physics_features import parse_hourly_pv_forecast

    n_hours = int(getattr(config, "PRICE_COST_LOOKAHEAD_HOURS", 24))
    pv_hourly = [float(features.get("pv_now_electrical", 0.0))]
    forecast_start = optimizer._to_local(now).replace(
        minute=0, second=0, microsecond=0
    )
    pv_hourly += parse_hourly_pv_forecast(
        ctx.all_states, n_hours - 1, forecast_start
    )

    result = optimizer.compute_cost_target_offset(
        pv_hourly, expected_load_kw, now=now
    )
    if result is not None:
        result["hp_power_base_kw"] = hp_kw
        result["household_power_offset_kw"] = household_offset_kw
        ctx.price_data["cost_target_offset"] = result["offset"]
        ctx.price_data["cost_info"] = result
        logging.info(
            "💰 Cost mode components: cheap=%+.2fK PV=%+.2fK "
            "negative=%+.2fK look-ahead=%+.2fK/%+.2fK "
            "final=%+.2fK source=%s",
            result["cheap_offset"],
            result["pv_offset"],
            result["negative_grid_offset"],
            result["lookahead_up_offset"],
            result["lookahead_down_offset"],
            result["offset"],
            result["offset_source"],
        )
        logging.info(
            "💰 Cost mode: grid=%.3f PV-share=%.0f%% p_eff now=%.3f "
            "mean=%.3f min=%.3f max=%.3f €/kWh | window=%dh "
            "(prices %dh, PV %dh) | load=%.2fkW "
            "(HP %.2f + household %.2f; %d samples, %s) "
            "→ offset %+.2f°C",
            result["p_grid_now"], result["pv_share_now"] * 100,
            result["p_eff_now"], result["p_eff_mean"], result["p_eff_min"],
            result["p_eff_max"], result["hours"],
            result["price_hours_available"], result["pv_hours_available"],
            expected_load_kw, hp_kw, household_offset_kw, tracker.sample_count,
            "measured" if tracker.sample_count else "fallback",
            result["offset"],
        )
    else:
        logging.info("💰 Cost mode: no price window available → no offset")


_COST_MODE_WARNED = False


def step_dynamic_trajectory(ctx: CycleContext) -> None:
    """Dynamic trajectory scaling (PV-aware). Heating-specific but shared infra."""
    _pv_forecast_traj: list[float] | None = None
    _forecast_state = None
    if getattr(config, "PV_TRAJ_FORECAST_MODE_ENABLED", False):
        try:
            from .pv_trajectory import get_forecast_trajectory_state

            _pv_now_traj = float(
                ctx.features_dict.get("pv_now_electrical", 0.0)
            )
            _pv_forecast_traj = [
                float(
                    ctx.features_dict.get(
                        f"pv_forecast_electrical_{h}h",
                        ctx.features_dict.get(f"pv_forecast_{h}h", 0.0),
                    )
                )
                for h in range(
                    1, int(getattr(config, "PV_TRAJ_MAX_STEPS", 12)) + 1
                )
            ]
            _forecast_state = get_forecast_trajectory_state(
                _pv_now_traj,
                pv_forecast=_pv_forecast_traj,
            )
            config.TRAJECTORY_STEPS = _forecast_state.dynamic_steps
            ctx.dynamic_hold_cycles = _forecast_state.dynamic_steps
        except Exception as _exc:
            logging.warning("Dynamic trajectory scaling failed: %s", _exc)

    global _COST_MODE_WARNED
    if (
        getattr(config, "PRICE_COST_MODE_ENABLED", False)
        and not getattr(config, "ELECTRICITY_PRICE_ENABLED", False)
        and not _COST_MODE_WARNED
    ):
        _COST_MODE_WARNED = True
        logging.warning(
            "💰 PRICE_COST_MODE_ENABLED has no effect while "
            "ELECTRICITY_PRICE_ENABLED is false – enable both."
        )

    # Read electricity price
    ctx.price_data = None
    if getattr(config, "ELECTRICITY_PRICE_ENABLED", False):
        try:
            from .price_optimizer import get_price_optimizer

            optimizer = get_price_optimizer()
            optimizer.refresh_prices_if_needed(ctx.ha_client)
            ctx.price_data = optimizer.get_price_data_for_features()
            if ctx.price_data is not None and getattr(
                config, "PRICE_COST_MODE_ENABLED", False
            ):
                _attach_cost_offset(ctx, optimizer)
        except Exception as exc:
            logging.warning("Failed to read electricity price: %s", exc)

    _attach_hp_start_window(ctx)
    _attach_hp_learning_weight(ctx)

    # Suppress price in forecast trajectory mode (cost mode works together
    # with forecast scaling and is therefore not suppressed)
    if (
        ctx.price_data is not None
        and not getattr(config, "PRICE_COST_MODE_ENABLED", False)
        and getattr(config, "PV_TRAJ_FORECAST_MODE_ENABLED", False)
        and getattr(config, "PV_TRAJ_DISABLE_PRICE_IN_FORECAST_MODE", True)
    ):
        try:
            if _forecast_state is None:
                from .pv_trajectory import get_forecast_trajectory_state

                _fc_pv_now = float(
                    ctx.features_dict.get("pv_now_electrical", 0.0)
                )
                _fc_forecast = (
                    _pv_forecast_traj
                    if _pv_forecast_traj is not None
                    else [
                        float(
                            ctx.features_dict.get(
                                f"pv_forecast_electrical_{h}h",
                                ctx.features_dict.get(f"pv_forecast_{h}h", 0.0),
                            )
                        )
                        for h in range(
                            1,
                            int(getattr(config, "PV_TRAJ_MAX_STEPS", 12)) + 1,
                        )
                    ]
                )
                _forecast_state = get_forecast_trajectory_state(
                    _fc_pv_now,
                    _fc_forecast,
                )
            if _forecast_state.active:
                ctx.price_data = None
                logging.info(
                    "☀️ Forecast trajectory active: price offset suppressed"
                )
        except Exception as _exc:
            logging.debug(
                "Forecast trajectory price suppression check failed: %s", _exc
            )


def step_prediction(ctx: CycleContext) -> None:
    """Run simplified_outlet_prediction."""
    error_target_vs_actual = ctx.target_indoor_temp - ctx.prediction_indoor_temp

    baseline_outlet = ctx.state.get("last_final_temp")
    if baseline_outlet is None:
        baseline_outlet = getattr(ctx, "actual_outlet_temp", None)

    suggested_temp, confidence, metadata = simplified_outlet_prediction(
        ctx.features,
        ctx.prediction_indoor_temp,
        ctx.target_indoor_temp,
        price_data=ctx.price_data,
        baseline_outlet=baseline_outlet,
    )
    ctx.suggested_temp = suggested_temp
    ctx.final_temp = suggested_temp
    ctx.confidence = confidence
    ctx.metadata = metadata
    ctx.predicted_indoor = metadata.get(
        "predicted_indoor", ctx.prediction_indoor_temp
    )

    logging.debug(
        "Model Wrapper: temp=%.1f°C, error=%.3f°C, confidence=%.3f",
        suggested_temp,
        abs(error_target_vs_actual),
        confidence,
    )


def _resolve_pre_cool_min_target(
    ctx: CycleContext, original_target: float, offset: float
) -> float:
    """Resolve the minimum allowed indoor target for pre-cooling."""
    entity_minimum = None
    entity_id = getattr(config, "TARGET_INDOOR_TEMP_COOLING_ENTITY_ID", "")
    if entity_id:
        entity_state = (ctx.all_states or {}).get(entity_id) or {}
        attrs = entity_state.get("attributes") or {}
        minimum = attrs.get("min")
        if minimum is not None:
            try:
                entity_minimum = float(minimum)
            except (TypeError, ValueError):
                logging.debug(
                    "Ignoring non-numeric cooling target min attribute %r",
                    minimum,
                )
    max_offset = min(
        float(getattr(config, "PRE_COOL_MAX_OFFSET_K", offset)),
        float(offset),
    )
    target = original_target - max_offset
    return max(entity_minimum, target) if entity_minimum is not None else target


def _apply_shadow_pre_cool_guard(
    ctx: CycleContext, trajectory_result: dict, lgbm_result: dict | None
) -> dict:
    """Suppress implausible trajectory-triggered pre-cool when shadow disagrees."""
    if (
        not lgbm_result
        or not getattr(
            config, "PRE_COOL_SHADOW_DISAGREEMENT_GUARD_ENABLED", True
        )
        or ctx.cooling_ml_model_type != "trajectory"
        or not trajectory_result.get("should_cool_now")
        or ctx.prediction_indoor_temp > ctx.target_indoor_temp
    ):
        return trajectory_result

    lgbm_proba = float(lgbm_result.get("lgbm_proba", 0.0))
    lgbm_peak = float(
        lgbm_result.get(
            "predicted_max_temp",
            lgbm_result.get("peak_temp", ctx.prediction_indoor_temp),
        )
    )
    trajectory_peak = float(
        trajectory_result.get("peak_temp", ctx.prediction_indoor_temp)
    )
    peak_gap = trajectory_peak - lgbm_peak
    max_lgbm_proba = float(
        getattr(config, "PRE_COOL_SHADOW_MAX_LGBM_PROBA", 0.10)
    )
    min_peak_gap = float(
        getattr(config, "PRE_COOL_SHADOW_MIN_PEAK_GAP_K", 2.0)
    )
    if (
        lgbm_result.get("should_cool_now")
        or lgbm_result.get("risk")
        or lgbm_proba > max_lgbm_proba
        or peak_gap < min_peak_gap
    ):
        return trajectory_result

    blocked = dict(trajectory_result)
    blocked["risk"] = False
    blocked["should_cool_now"] = False
    blocked["shadow_blocked"] = True
    blocked["shadow_peak_temp"] = lgbm_peak
    blocked["shadow_lgbm_proba"] = lgbm_proba
    _existing_reason = trajectory_result.get("reason", "")
    _shadow_reason = (
        f"blocked by LGBM shadow (p={lgbm_proba:.3f}, "
        f"peak={lgbm_peak:.1f}°C, Δpeak={peak_gap:.1f}K)"
    )
    blocked["reason"] = (
        f"{_existing_reason}; {_shadow_reason}"
        if _existing_reason
        else _shadow_reason
    )
    logging.info(
        "❄️ PRE-COOL shadow guard blocked trajectory trigger: %s",
        blocked["reason"],
    )
    return blocked


def _calm_conditions(ctx: CycleContext) -> bool:
    """True when neither proven heat demand nor a target change is present.

    Missing data and cooling mode count as not calm so the stabilisers never
    act blindly.
    """
    if ctx.climate_mode == "cooling":
        logging.debug("Calm check: cooling mode -> not calm")
        return False
    indoor = ctx.prediction_indoor_temp
    if indoor is None:
        indoor = ctx.actual_indoor
    target = ctx.target_indoor_temp
    if indoor is None or target is None:
        logging.debug("Calm check: indoor/target missing -> not calm")
        return False
    last_target = ctx.state.get("last_target_indoor_temp")
    try:
        if last_target is not None and abs(
            float(target) - float(last_target)
        ) > 0.15:
            logging.debug(
                "Calm check: target changed %.2f -> %.2f -> not calm",
                float(last_target), float(target),
            )
            return False
        # Judge demand against the price/PV adjusted target the optimizer
        # solved for (same as the surplus check); the raw target above is
        # only used to detect user target changes.
        demand_target = float(target)
        if isinstance(ctx.metadata, dict):
            demand_target = float(
                ctx.metadata.get("target_temp_adjusted", demand_target)
            )
        trend = (ctx.features_dict or {}).get("indoor_temp_delta_60m")
        return not has_heat_demand(
            float(indoor),
            demand_target,
            trend,
            float(getattr(config, "OUTLET_DEMAND_DEFICIT_K", 0.3)),
            float(getattr(config, "OUTLET_DEMAND_TREND_K_PER_H", 0.1)),
        )
    except (TypeError, ValueError):
        return False


def _heating_surplus_without_demand(ctx: CycleContext) -> bool:
    """Detect heating surplus independently of a recent target change."""
    if ctx.climate_mode == "cooling":
        return False
    indoor = ctx.prediction_indoor_temp
    if indoor is None:
        indoor = ctx.actual_indoor
    target = ctx.target_indoor_temp
    if indoor is None or target is None:
        logging.debug("Heating surplus check: indoor/target missing")
        return False
    try:
        # Compare against the price/PV/forecast adjusted target the optimizer
        # solved for, otherwise cost-mode offsets cause false surplus/overshoot.
        if isinstance(ctx.metadata, dict):
            target = float(ctx.metadata.get("target_temp_adjusted", target))

        return float(indoor) > float(target) and not has_heat_demand(
            float(indoor),
            float(target),
            (ctx.features_dict or {}).get("indoor_temp_delta_60m"),
            float(getattr(config, "OUTLET_DEMAND_DEFICIT_K", 0.3)),
            float(getattr(config, "OUTLET_DEMAND_TREND_K_PER_H", 0.1)),
        )
    except (TypeError, ValueError):
        logging.debug("Heating surplus check: invalid indoor/target or thresholds")
        return False


def step_trajectory_bias_begin(ctx: CycleContext) -> None:
    """Resolve due predictions and update the trajectory level bias.

    Best effort: a failure here must never affect the control loop.  The model
    offset is always reset first so a failure cannot leave a stale value.
    """
    model = getattr(ctx.wrapper, "thermal_model", None)
    if model is not None:
        model.eq_bias_k = 0.0
    if ctx.wrapper is not None:
        ctx.wrapper._bias_sim = None
    if config.TRAJECTORY_BIAS_MODE == "off" or ctx.climate_mode == "cooling":
        return
    try:
        from .trajectory_bias import get_tracker
        from .unified_thermal_state import get_thermal_state_manager

        manager = ctx.state_manager or get_thermal_state_manager()
        tracker = get_tracker(manager)
        features = ctx.features_dict or {}
        delta_t = features.get("delta_t")
        hp_on = bool(
            delta_t is not None and float(delta_t) >= 1.0
        ) if delta_t is not None else False
        indoor = (
            ctx.prediction_indoor_temp
            if ctx.prediction_indoor_temp is not None
            else ctx.actual_indoor
        )
        summary = tracker.begin_cycle(
            now=ctx.cycle_start_time,
            indoor=indoor,
            hp_on=hp_on,
            fireplace_on=bool(ctx.fireplace_on),
            model=model,
            cycle=ctx.cycle_number,
        )
        logging.debug(
            "Trajectory bias (%s): est=%+.3f K used=%+.3f K n_fit=%d resolved=%d",
            summary["mode"], summary["delta_est"], summary["delta_used"],
            summary["n_fit"], summary["resolved"],
        )
    except Exception:
        logging.warning("Trajectory bias begin step failed", exc_info=True)


def step_trajectory_bias_end(ctx: CycleContext) -> None:
    """Store the raw prediction for later resolution and write the JSONL log."""
    # The offset belongs to this cycle's planning only; learning calls must
    # see the raw model.
    _clear_trajectory_bias(ctx)
    if config.TRAJECTORY_BIAS_MODE == "off" or ctx.climate_mode == "cooling":
        return
    try:
        from .trajectory_bias import get_tracker
        from .unified_thermal_state import get_thermal_state_manager

        manager = ctx.state_manager or get_thermal_state_manager()
        tracker = get_tracker(manager)
        features = ctx.features_dict or {}
        model = getattr(ctx.wrapper, "thermal_model", None)
        delta_t = _safe_float(features.get("delta_t"))
        outlet = (
            ctx.applied_outlet_temp
            if ctx.applied_outlet_temp is not None
            else ctx.final_temp
        )
        # In shadow deployment (or when nothing was published) the recommended
        # outlet is not what the plant ran, so it must not feed the learning.
        applied = (
            ctx.applied_outlet_temp is not None
            and not ctx.effective_shadow_mode
        )
        params = None
        if model is not None:
            params = {
                "tau": _safe_float(getattr(model, "thermal_time_constant", None)),
                "hlc": _safe_float(getattr(model, "heat_loss_coefficient", None)),
                "oe": _safe_float(getattr(model, "outlet_effectiveness", None)),
                "slab_tau": _safe_float(
                    getattr(model, "slab_time_constant_hours", None)
                ),
                "pv_w": _safe_float(getattr(model, "pv_heat_weight", None)),
            }
        info = {
            "cycle": ctx.cycle_number,
            "indoor": (
                ctx.prediction_indoor_temp
                if ctx.prediction_indoor_temp is not None
                else ctx.actual_indoor
            ),
            "target": ctx.target_indoor_temp,
            "trend60": features.get("indoor_temp_delta_60m"),
            "outdoor": features.get("outdoor_temp", ctx.outdoor_temp),
            "pv_now": features.get("pv_now"),
            "inlet": features.get("inlet_temp"),
            "delta_t": delta_t,
            "hp_on": delta_t is not None and delta_t >= 1.0,
            "fireplace_on": bool(ctx.fireplace_on),
            "outlet_published": outlet,
            "outlet_calc": ctx.suggested_temp,
            "applied": applied,
            "params": params,
        }
        tracker.record_cycle(
            ctx.cycle_start_time, getattr(ctx.wrapper, "_bias_sim", None), info
        )
        tracker.persist()
    except Exception:
        logging.warning("Trajectory bias end step failed", exc_info=True)


def _clear_trajectory_bias(ctx: CycleContext) -> None:
    model = getattr(ctx.wrapper, "thermal_model", None)
    if model is not None:
        model.eq_bias_k = 0.0


def step_trajectory_bias_blocked(ctx: CycleContext) -> None:
    """Exclude windows with a non-defrost interruption (DHW etc.) from fitting.

    Short regular defrosts stay usable (see ``MAX_WINDOW_GAP_S``).
    """
    if config.TRAJECTORY_BIAS_MODE == "off" or ctx.climate_mode == "cooling":
        return
    reasons = ctx.blocking_reasons or []
    if not any(r != config.DEFROST_STATUS_ENTITY_ID for r in reasons):
        return
    try:
        from .trajectory_bias import get_tracker
        from .unified_thermal_state import get_thermal_state_manager

        manager = ctx.state_manager or get_thermal_state_manager()
        tracker = get_tracker(manager)
        tracker.mark_blocked(ctx.cycle_start_time)
        tracker.persist()
    except Exception:
        logging.warning("Trajectory bias blocking mark failed", exc_info=True)


def step_trajectory_bias_observe(ctx: CycleContext, hp_on: bool) -> None:
    """Record the room temperature in a non-planning cycle for the bias tracker.

    Blocking, grace and idle cycles skip the planning steps, so without this
    every defrost / DHW run left a hole in the observations and the windows
    across it could not be resolved.
    """
    if config.TRAJECTORY_BIAS_MODE == "off" or ctx.climate_mode == "cooling":
        return
    try:
        from .trajectory_bias import get_tracker
        from .unified_thermal_state import get_thermal_state_manager

        if ctx.actual_indoor is not None:
            # Sensor data of this cycle are loaded (idle route).
            indoor = ctx.actual_indoor
            fireplace = bool(ctx.fireplace_on)
        else:
            # Blocking / grace cycles do not fetch the sensor set.
            indoor = _read_entity_float(ctx, config.INDOOR_TEMP_ENTITY_ID)
            fireplace = _read_entity_flag(
                ctx, config.FIREPLACE_STATUS_ENTITY_ID
            )
        manager = ctx.state_manager or get_thermal_state_manager()
        tracker = get_tracker(manager)
        tracker.observe(ctx.cycle_start_time, indoor, hp_on, fireplace)
        tracker.persist()
    except Exception:
        logging.warning("Trajectory bias observation failed", exc_info=True)


TWO_NODE_SENSORS = {
    "slab": "sensor.ml_heating_two_node_slab_temp",
    "pred": "sensor.ml_heating_two_node_predicted_indoor",
    "b": "sensor.ml_heating_two_node_outlet_long_horizon",
    "c": "sensor.ml_heating_two_node_outlet_cascade",
    "mae": "sensor.ml_heating_two_node_mae",
    "fit": "sensor.ml_heating_two_node_fit",
}


def _publish_two_node(ctx: CycleContext, key: str, value, attrs: dict) -> None:
    if value is None:
        return
    entity = get_shadow_output_entity_id(TWO_NODE_SENSORS[key])
    attributes = get_sensor_attributes(entity)
    attributes.update(attrs)
    attributes["last_updated"] = datetime.now(timezone.utc).isoformat()
    ctx.ha_client.set_state(entity, float(value), attributes, round_digits=None)


def _two_node_runtime(ctx: CycleContext, variant: str = "config"):
    from .two_node_shadow import get_runtime
    from .unified_thermal_state import get_thermal_state_manager

    return get_runtime(ctx.state_manager or get_thermal_state_manager(), variant)


def _publish_two_node_fit(ctx: CycleContext) -> None:
    """Status of the nightly fit (state: validation MAE after 4 h of the auto set)."""
    from . import two_node_fit

    status = two_node_fit.status()
    if not status:
        return
    fit = status.get("fit") or {}
    auto = two_node_fit._read_json(
        os.path.join(two_node_fit.data_dir(), two_node_fit.PARAMS_FILE)
    ) or {}
    value = auto.get("val_mae_4h")
    if value is None:
        value = (fit.get("val_mae_new") or {}).get("4h", 0.0)
    _publish_two_node(ctx, "fit", value, {
        "last_run": status.get("finished_at"),
        "last_status": fit.get("status"),
        "last_reasons": fit.get("reasons"),
        "store_rows": status.get("store_rows"),
        "store_from": status.get("store_from"),
        "store_to": status.get("store_to"),
        "ingest": (status.get("ingest") or {}).get("status"),
        "auto_params": auto.get("params"),
        "auto_accepted_at": auto.get("accepted_at"),
        "auto_val_mae_4h_previous": auto.get("val_mae_4h_previous"),
        "last_clipped": fit.get("clipped"),
        "last_fixed": fit.get("fixed"),
        "duration_s": status.get("duration_s"),
    })


def step_two_node_observe(ctx: CycleContext) -> None:
    """Two-node shadow: update the screed observers (every route, every cycle).

    Runs the parameter sets "config" and (once fitted) "auto" in parallel.
    Inputs are read straight from Home Assistant, so blocking and grace cycles
    keep the observers continuous; the heat into the floor is the mean over the
    interval since the last update (HA history).  Also starts the nightly fit
    when due.  Never changes control.
    """
    from . import two_node_fit
    from . import two_node_shadow as tns

    if not tns.enabled(ctx.climate_mode):
        return
    try:
        two_node_fit.maybe_start()
    except Exception:
        logging.warning("Two-node nightly fit scheduler failed", exc_info=True)
    try:
        now = ctx.cycle_start_time
        m = tns.read_measurement(ctx.ha_client, ctx.all_states)
        ctx.two_node_measurement = m
        variants = tns.active_variants(m.flow_lpm)
        pub = tns.published_variant(variants)
        power_cache: dict = {}
        infos, runtimes = {}, {}
        for variant, p in variants.items():
            runtime = _two_node_runtime(ctx, variant)
            last_t = runtime.state.get("t")
            interval_power = None
            if last_t is not None:
                key = round(float(last_t), 1)
                if key not in power_cache:
                    power_cache[key] = tns.interval_mean_power(ctx.ha_client, float(last_t), now)
                interval_power = power_cache[key]
            infos[variant] = runtime.observe(now, m, p, interval_power)
            runtime.resolve(now)
            runtime.persist()
            runtimes[variant] = runtime
        runtime, info = runtimes[pub], infos[pub]
        x = runtime.state.get("x")
        if x is not None:
            attrs = {
                "variant": pub,
                "room_estimate": round(x[0], 3),
                "disturbance_kw": round(x[2], 4),
                "screed_measured": info.get("screed_measured"),
                "observer_status": info.get("status"),
                "heat_into_floor_interval_kw": info.get("power_kw"),
                "heat_source": info.get("power_source"),
                "return_temp": m.inlet,
                "heat_into_floor_now_kw": m.power_kw,
                "dhw": m.dhw,
                "mode": "shadow",
            }
            for other, rt in runtimes.items():
                ox = rt.state.get("x")
                if other != pub and ox is not None:
                    attrs[f"{other}_screed"] = round(ox[1], 2)
                    attrs[f"{other}_disturbance_kw"] = round(ox[2], 4)
            _publish_two_node(ctx, "slab", round(x[1], 2), attrs)
            acc = runtime.accuracy()
            if acc.get("mae_p3b_4h") is not None:
                for other, rt in runtimes.items():
                    if other != pub:
                        acc.update({f"{other}_{k}": v for k, v in rt.accuracy().items()})
                acc["variant"] = pub
                _publish_two_node(ctx, "mae", acc["mae_p3b_4h"], acc)
        _publish_two_node_fit(ctx)
        logging.debug("Two-node observers: %s", infos)
    except Exception:
        logging.warning("Two-node observer step failed", exc_info=True)


def step_two_node_shadow(ctx: CycleContext) -> None:
    """Two-node shadow: predictions and controller variants B / C (log only)."""
    from . import two_node_shadow as tns

    if not tns.enabled(ctx.climate_mode) or ctx.climate_mode != "heating":
        return
    try:
        m = ctx.two_node_measurement or tns.read_measurement(
            ctx.ha_client, ctx.all_states
        )
        published = (
            ctx.applied_outlet_temp
            if ctx.applied_outlet_temp is not None else ctx.final_temp
        )
        target = ctx.target_indoor_temp
        if isinstance(ctx.metadata, dict):
            target = ctx.metadata.get("target_temp_adjusted", target)
        legacy_sim = None
        bias_sim = getattr(ctx.wrapper, "_bias_sim", None)
        if isinstance(bias_sim, dict) and callable(bias_sim.get("simulate")):
            used = 0.0
            if config.TRAJECTORY_BIAS_MODE == "apply":
                from .trajectory_bias import get_tracker

                used = get_tracker(ctx.state_manager).delta_used()
            legacy_sim = lambda o, _s=bias_sim["simulate"], _b=used: _s(o, _b)  # noqa: E731
        variants = tns.active_variants(m.flow_lpm)
        pub = tns.published_variant(variants)
        rows = {}
        for variant, p in variants.items():
            runtime = _two_node_runtime(ctx, variant)
            row = runtime.plan(
                ctx.cycle_start_time, m, p, ctx.features_dict or {},
                _safe_float(published), _safe_float(target), legacy_sim,
                config.get_outlet_bounds("heating"),
            )
            runtime.persist()
            if row.get("type") == "cycle":
                rows[variant] = row
        if pub not in rows:
            return
        row = rows[pub]
        a, b, c = row.get("A") or {}, row["B"], row["C"]
        pred4 = (a.get("pred") or {}).get("4") or {}
        others = {}
        for other, orow in rows.items():
            if other != pub:
                opred = ((orow.get("A") or {}).get("pred") or {}).get("4") or {}
                others.update({f"{other}_rt_4h": opred.get("p3b"),
                               f"{other}_b_outlet": orow["B"]["outlet"],
                               f"{other}_c_outlet": orow["C"]["outlet"]})
        _publish_two_node(ctx, "pred", pred4.get("p3b"), {
            "variant": pub, "outlet": a.get("outlet"), "target": row["target"],
            "legacy_4h": pred4.get("legacy"),
            "predictions": a.get("pred"), "min": a.get("min"), "max": a.get("max"),
            "horizon_end": a.get("end"), "horizon_h": row["horizon_h"], **others,
        })
        _publish_two_node(ctx, "b", b["outlet"], {
            "variant": pub, "comfort_cost_k2h": b["cost"], "rt_4h": b["rt_4h"],
            "min": b["min"], "max": b["max"], "horizon_end": b["end"],
            "published_outlet": a.get("outlet"), **others,
        })
        _publish_two_node(ctx, "c", c["outlet"], {
            k: v for k, v in c.items() if k != "outlet"
        } | {"variant": pub, "published_outlet": a.get("outlet"), **others})
        for variant, vrow in rows.items():
            va, vb, vc = vrow.get("A") or {}, vrow["B"], vrow["C"]
            vpred = ((va.get("pred") or {}).get("4") or {})
            logging.info(
                "🧱 Two-node shadow [%s]: published %s°C → P3b RT+4h %s (legacy %s) | "
                "B %.1f°C | C %.1f°C (screed %.2f→%.2f, %s kW)",
                variant, va.get("outlet"), vpred.get("p3b"), vpred.get("legacy"),
                vb["outlet"], vc["outlet"], vrow["state"]["screed"], vc["slab_target"],
                vc["power_kw"],
            )
    except Exception:
        logging.warning("Two-node shadow step failed", exc_info=True)


def _safe_float(value):
    try:
        out = float(value)
    except (TypeError, ValueError):
        return None
    return out if out == out and out not in (float("inf"), float("-inf")) else None


def step_gradual_control(ctx: CycleContext) -> None:
    """Apply gradual temperature change limiting."""
    if ctx.actual_outlet_temp is None:
        return

    max_change = config.MAX_TEMP_CHANGE_PER_CYCLE
    original_temp = ctx.final_temp

    last_blocking_reasons = ctx.state.get("last_blocking_reasons", []) or []
    last_final_temp = ctx.state.get("last_final_temp")

    dhw_like_blockers = {
        config.DHW_STATUS_ENTITY_ID,
        config.DISINFECTION_STATUS_ENTITY_ID,
        config.DHW_BOOST_HEATER_STATUS_ENTITY_ID,
    }

    if ctx.effective_shadow_mode:
        baseline = ctx.actual_outlet_temp
        logging.info(
            "Gradual control baseline in shadow mode set to "
            "actual_outlet_temp: %.1f°C",
            baseline,
        )
    elif last_final_temp is not None:
        baseline = last_final_temp
        if any(b in dhw_like_blockers for b in last_blocking_reasons):
            _lo, _hi = config.get_outlet_bounds(ctx.climate_mode)
            if _lo <= ctx.actual_outlet_temp <= _hi:
                baseline = ctx.actual_outlet_temp
            else:
                # The supply still carries hot DHW water: it is no setpoint
                # the space-heating loop ran with, so ramp from the last
                # published value instead.
                logging.info(
                    "Gradual control: post-DHW supply %.1f°C outside outlet "
                    "bounds %.1f–%.1f°C; keeping baseline %.1f°C",
                    ctx.actual_outlet_temp, _lo, _hi, last_final_temp,
                )
    else:
        baseline = ctx.actual_outlet_temp

    calm = _calm_conditions(ctx)
    max_change = slew_limit(
        max_change,
        float(getattr(config, "OUTLET_CALM_SLEW_K", 1.0)),
        demand=not calm,
        target_jump=False,
    )

    logging.debug(
        "Gradual control: baseline=%.1f°C, limit=%.1f K (%s)",
        baseline, max_change, "calm" if calm else "demand/target change",
    )
    if (
        config.SETPOINT_HOLD_ENABLED
        and ctx.final_temp > baseline
        and _heating_surplus_without_demand(ctx)
    ):
        logging.info(
            "Heating surplus without heat demand: limiting outlet increase "
            "%.1f°C to baseline %.1f°C",
            ctx.final_temp, baseline,
        )
        ctx.final_temp = baseline
    delta = ctx.final_temp - baseline
    if abs(delta) > max_change:
        ctx.final_temp = baseline + np.clip(delta, -max_change, max_change)
        logging.info("--- Gradual Temperature Control ---")
        logging.info(
            "Change from baseline %.1f°C to suggested %.1f°C "
            "exceeds max change of %.1f°C. Capping at %.1f°C.",
            baseline,
            original_temp,
            max_change,
            ctx.final_temp,
        )


def step_ema_smoothing(ctx: CycleContext) -> None:
    """Apply EMA smoothing (bypassed in cooling recovery)."""
    last_final = ctx.state.get("last_final_temp")
    _cooling_recovery_active = (
        ctx.climate_mode == "cooling"
        and getattr(ctx.wrapper, "_cooling_cycle_state", None) == "recovery"
    )
    if _cooling_recovery_active:
        logging.debug(
            "❄️ Cooling recovery: bypassing EMA smoothing "
            "(preserving inlet_temp=%.1f°C)",
            ctx.final_temp,
        )
    else:
        ctx.final_temp = apply_ema_smoothing(ctx.final_temp, last_final)


def step_setpoint_hold(ctx: CycleContext) -> None:
    """Apply the bounded setpoint hold and its demand hysteresis.

    Disabling the hold also disables the hysteresis; EMA smoothing stays.
    """
    hold_enabled = config.SETPOINT_HOLD_ENABLED
    max_hold = config.MAX_SETPOINT_HOLD_CYCLES
    min_hold = config.MIN_SETPOINT_HOLD_CYCLES
    if hold_enabled and 0 < max_hold < min_hold:
        logging.warning(
            "Setpoint hold minimum (%d) exceeds maximum (%d); using maximum",
            min_hold, max_hold,
        )
    hold_duration = min(
        max_hold, max(min_hold, ctx.dynamic_hold_cycles or 0)
    )
    hold_remaining = min(
        ctx.state.get("setpoint_hold_cycles_remaining", 0) or 0,
        max(0, max_hold - 1),
    ) if hold_enabled else 0
    held_temp = ctx.state.get("last_final_temp")

    if (
        held_temp is not None
        and ctx.final_temp < held_temp
        and _heating_surplus_without_demand(ctx)
    ):
        logging.info(
            "Heating surplus without heat demand: bypassing setpoint hold "
            "and hysteresis for reduction %.1f°C → %.1f°C",
            held_temp, ctx.final_temp,
        )
        ctx.new_hold_cycles = 0
        return

    if hold_remaining > 0 and held_temp is not None:
        logging.info(
            "⏱️ Setpoint hold: keeping %.1f°C for %d more cycle(s) "
            "(computed=%.1f°C)",
            held_temp,
            hold_remaining,
            ctx.final_temp,
        )
        ctx.final_temp = held_temp
        ctx.new_hold_cycles = hold_remaining - 1
    else:
        hysteresis = (
            float(getattr(config, "OUTLET_HYSTERESIS_K", 0.0))
            if hold_enabled else 0.0
        )
        if (
            held_temp is not None
            and abs(ctx.final_temp - held_temp) < hysteresis
            and _calm_conditions(ctx)
        ):
            logging.info(
                "⏱️ Setpoint hysteresis: keeping %.1f°C (computed=%.1f°C, "
                "|Δ| < %.2f K, no heat demand)",
                held_temp,
                ctx.final_temp,
                hysteresis,
            )
            ctx.final_temp = held_temp
            ctx.new_hold_cycles = 0
            return
        setpoint_changed = (
            held_temp is None
            or abs(ctx.final_temp - held_temp)
            > PhysicsConstants.SETPOINT_CHANGE_THRESHOLD_C
        )
        ctx.new_hold_cycles = (
            max(0, hold_duration - 1)
            if hold_enabled and setpoint_changed else 0
        )


def step_clamp_outlet(ctx: CycleContext) -> None:
    """Keep the published outlet inside the configured absolute bounds.

    Runs after gradual control, EMA smoothing and the setpoint hold, which all
    work relative to earlier values and can otherwise leave the range (e.g. a
    hot DHW supply used as gradual-control baseline).  In cooling only the
    lower bound is enforced: the cycle gate deliberately publishes the inlet
    temperature in RECOVERY to keep the heat pump off, and lowering that to the
    upper cooling bound could start it.
    """
    if ctx.final_temp is None:
        return
    lower, upper = config.get_outlet_bounds(ctx.climate_mode)
    clamped = max(lower, ctx.final_temp)
    if ctx.climate_mode != "cooling":
        clamped = min(upper, clamped)
    if clamped != ctx.final_temp:
        logging.warning(
            "🛡️ Final outlet %.1f°C outside bounds %.1f–%.1f°C (%s); "
            "clamped to %.1f°C",
            ctx.final_temp, lower, upper, ctx.climate_mode, clamped,
        )
        ctx.final_temp = clamped


def step_update_ha(ctx: CycleContext) -> None:
    """Update Home Assistant with the final temperature and metrics."""
    from .model_wrapper import get_enhanced_model_wrapper
    from .prediction_context import prediction_context_manager

    ctx.applied_outlet_temp = None
    target_output_entity_id = get_shadow_output_entity_id(
        config.TARGET_OUTLET_TEMP_ENTITY_ID
    )

    if ctx.effective_shadow_mode and not ctx.shadow_mode.shadow_deployment:
        logging.info(
            "🔍 SHADOW MODE: ML prediction calculated but not "
            "applied to heating system"
        )
        logging.info(
            "   Final temp: %.1f°C (calculated but not sent to HA)",
            ctx.final_temp,
        )
    else:
        smart_rounded_temp = ctx.final_temp
        if not ctx.effective_shadow_mode and config.SMART_ROUNDING_ENABLED:
            # Smart rounding must use the price/PV/forecast adjusted target
            # the optimizer solved for, not the raw user target.
            rounding_target = ctx.target_indoor_temp
            if isinstance(ctx.metadata, dict):
                rounding_target = float(
                    ctx.metadata.get(
                        "target_temp_adjusted", ctx.target_indoor_temp
                    )
                )
            floor_temp = np.floor(ctx.final_temp)
            ceiling_temp = np.ceil(ctx.final_temp)

            if floor_temp == ceiling_temp:
                smart_rounded_temp = int(ctx.final_temp)
            else:
                try:
                    wrapper = get_enhanced_model_wrapper()
                    pv_hist = (
                        ctx.features_dict.get("pv_power_history", [])
                        if isinstance(ctx.features_dict, dict)
                        else []
                    )
                    pv_now_test = (
                        ctx.features_dict.get("pv_now", 0.0)
                        if isinstance(ctx.features_dict, dict)
                        else 0.0
                    )
                    if pv_now_test == 0:
                        pv_val = 0.0
                    else:
                        pv_val = (
                            (sum(pv_hist) / len(pv_hist))
                            if (pv_hist and len(pv_hist) > 0)
                            else pv_now_test
                        )

                    prediction_context_manager.set_features(ctx.features_dict)
                    thermal_features = {
                        "pv_power": pv_val,
                        "pv_power_history": pv_hist,
                        "fireplace_on": (
                            float(ctx.fireplace_on)
                            if ctx.fireplace_on is not None
                            else 0.0
                        ),
                        "tv_on": ctx.features_dict.get("tv_on", 0.0),
                    }
                    prediction_context_manager.create_context(
                        outdoor_temp=ctx.outdoor_temp,
                        pv_power=thermal_features["pv_power"],
                        thermal_features=thermal_features,
                        target_temp=ctx.target_indoor_temp,
                        current_temp=ctx.prediction_indoor_temp,
                    )
                    thermal_params = (
                        prediction_context_manager.get_thermal_model_params()
                    )

                    floor_predicted = wrapper.predict_indoor_temp(
                        outlet_temp=floor_temp,
                        outdoor_temp=thermal_params["outdoor_temp"],
                        current_indoor=ctx.prediction_indoor_temp,
                        pv_power=thermal_params["pv_power"],
                        fireplace_on=thermal_params["fireplace_on"],
                        tv_on=thermal_params["tv_on"],
                        # One cycle barely reacts to the outlet: compare the
                        # candidates over the planning horizon.
                        horizon_hours=config.TRAJECTORY_STEPS,
                    )
                    ceiling_predicted = wrapper.predict_indoor_temp(
                        outlet_temp=ceiling_temp,
                        outdoor_temp=thermal_params["outdoor_temp"],
                        current_indoor=ctx.prediction_indoor_temp,
                        pv_power=thermal_params["pv_power"],
                        fireplace_on=thermal_params["fireplace_on"],
                        tv_on=thermal_params["tv_on"],
                        # One cycle barely reacts to the outlet: compare the
                        # candidates over the planning horizon.
                        horizon_hours=config.TRAJECTORY_STEPS,
                    )

                    if floor_predicted is None or ceiling_predicted is None:
                        smart_rounded_temp = round(ctx.final_temp)
                    else:
                        floor_error = abs(
                            floor_predicted - rounding_target
                        )
                        ceiling_error = abs(
                            ceiling_predicted - rounding_target
                        )
                        if floor_error <= ceiling_error:
                            smart_rounded_temp = int(floor_temp)
                        else:
                            smart_rounded_temp = int(ceiling_temp)

                        logging.debug(
                            "Smart rounding: %.2f°C → %d°C "
                            "(floor→%.2f°C [err=%.3f], "
                            "ceiling→%.2f°C [err=%.3f], "
                            "target=%.1f°C)",
                            ctx.final_temp,
                            smart_rounded_temp,
                            floor_predicted,
                            floor_error,
                            ceiling_predicted,
                            ceiling_error,
                            rounding_target,
                        )
                except Exception as e:
                    smart_rounded_temp = round(ctx.final_temp)
                    logging.warning(
                        "Smart rounding failed (%s), using regular "
                        "rounding: %.2f°C → %d°C",
                        e,
                        ctx.final_temp,
                        smart_rounded_temp,
                    )
        elif ctx.effective_shadow_mode:
            smart_rounded_temp = round(ctx.final_temp, 1)
            logging.info(
                "🔍 SHADOW DEPLOYMENT: Publishing ML recommendation to %s",
                target_output_entity_id,
            )
        else:
            logging.debug(
                "Smart rounding disabled: publishing final outlet temp %s°C",
                ctx.final_temp,
            )

        logging.debug("Setting target outlet temp")
        ctx.ha_client.set_state(
            target_output_entity_id,
            float(smart_rounded_temp),
            get_sensor_attributes(target_output_entity_id),
            round_digits=None,
        )
        if not ctx.effective_shadow_mode:
            ctx.applied_outlet_temp = float(smart_rounded_temp)


def step_log_metrics(ctx: CycleContext) -> None:
    """Log thermodynamic metrics to InfluxDB."""
    if not ctx.effective_shadow_mode:
        logging.debug("Logging thermal model metrics")

    if not ctx.thermodynamic_metrics_written_in_sensor_update:
        try:
            thermodynamic_metrics = {
                "cop_realtime": ctx.features_dict.get("cop_realtime", 0.0),
                "thermal_power_kw": ctx.features_dict.get(
                    "thermal_power_kw", 0.0
                ),
                "delta_t": ctx.features_dict.get("delta_t", 0.0),
                "flow_rate": ctx.features_dict.get("flow_rate", 0.0),
                "inlet_temp": ctx.features_dict.get("inlet_temp", 0.0),
            }
            ctx.influx_service.write_thermodynamic_metrics(
                thermodynamic_metrics
            )
        except Exception as e:
            error_msg = str(e)
            if "unauthorized" in error_msg.lower() or "401" in error_msg:
                logging.error(
                    "Failed to write thermodynamic metrics: %s. "
                    "Check that INFLUX_TOKEN has write permission to "
                    "INFLUX_FEATURES_BUCKET.",
                    e,
                )
            else:
                logging.warning(
                    "Failed to log thermodynamic metrics: %s", e
                )


def step_update_ml_state_sensor(ctx: CycleContext) -> None:
    """Update the ML state sensor in Home Assistant."""
    if ctx.shadow_mode.should_publish_output_entities:
        try:
            heating_state_entity_id = get_shadow_output_entity_id(
                "sensor.ml_heating_state"
            )
            attributes_state = get_sensor_attributes(heating_state_entity_id)
            attributes_state.update(
                {
                    "state_description": "Confidence - Too Low"
                    if ctx.confidence < config.CONFIDENCE_THRESHOLD
                    else "OK - Prediction done",
                    "confidence": round(ctx.confidence, 4),
                    "suggested_temp": round(ctx.suggested_temp, 2),
                    "final_temp": round(ctx.final_temp, 2),
                    "predicted_indoor": round(ctx.predicted_indoor, 2),
                    "last_prediction_time": (
                        datetime.now(timezone.utc).isoformat()
                    ),
                    "temperature_error": round(
                        abs(ctx.target_indoor_temp - ctx.prediction_indoor_temp),
                        3,
                    ),
                    "pre_cool_active": ctx.pre_cool_active,
                    "pre_cool_peak_temp": round(
                        float(ctx.pre_cool_result.get("peak_temp", 0)), 1
                    )
                    if ctx.pre_cool_result
                    else None,
                    "pre_cool_peak_hour": round(
                        float(ctx.pre_cool_result.get("peak_hour", 0)), 1
                    )
                    if ctx.pre_cool_result
                    else None,
                }
            )
            ctx.ha_client.set_state(
                heating_state_entity_id,
                1 if ctx.confidence < config.CONFIDENCE_THRESHOLD else 0,
                attributes_state,
                round_digits=None,
            )
        except Exception:
            logging.debug("Failed to write ML state to HA.", exc_info=True)
    else:
        logging.debug("🔍 SHADOW MODE: Skipping ML state sensor updates")


def step_shadow_comparison(ctx: CycleContext) -> None:
    """Log shadow mode comparison between ML and heat curve."""
    if not ctx.effective_shadow_mode:
        return

    heat_curve_temp = ctx.ha_client.get_state(
        config.ACTUAL_TARGET_OUTLET_TEMP_ENTITY_ID, ctx.all_states
    )
    if heat_curve_temp is not None and heat_curve_temp != ctx.final_temp:
        logging.debug(
            "SHADOW MODE: ML would set %.1f°C, HC set %.1f°C | "
            "Target: %.1f°C",
            ctx.final_temp,
            heat_curve_temp,
            ctx.target_indoor_temp,
        )


def step_save_state(ctx: CycleContext) -> None:
    """Persist cycle state for next iteration."""
    ctx.features_dict["fireplace_on"] = (
        float(ctx.fireplace_on) if ctx.fireplace_on else 0.0
    )
    state_to_save = {
        "last_run_features": ctx.features_dict,
        "last_indoor_temp": ctx.actual_indoor,
        "last_avg_other_rooms_temp": ctx.avg_other_rooms_temp,
        "last_fireplace_on": ctx.fireplace_on,
        "last_final_temp": ctx.final_temp,
        "last_computed_temp": ctx.suggested_temp,
        "last_climate_mode": ctx.climate_mode,
        "last_active_climate_mode": getattr(
            ctx.wrapper, "last_active_climate_mode", ctx.climate_mode
        ),
        "last_target_indoor_temp": (
            float(ctx.target_indoor_temp)
            if ctx.target_indoor_temp is not None
            else None
        ),
        "last_predicted_indoor": ctx.predicted_indoor,
        "last_is_blocking": ctx.is_blocking,
        "last_blocking_reasons": (
            ctx.blocking_reasons if ctx.is_blocking else []
        ),
        "setpoint_hold_cycles_remaining": ctx.new_hold_cycles,
    }
    save_state(state_manager=ctx.state_manager, **state_to_save)
    ctx.state.update(state_to_save)
    if config.HEAT_FORECAST_NEAR_CONTROLLER_ENABLED:
        from .forecast_near_controller import save_snapshot

        active = ctx.climate_mode in (None, "heating") and not ctx.is_blocking
        save_snapshot(
            ctx.wrapper,
            outlet=(
                ctx.applied_outlet_temp
                if active and not ctx.effective_shadow_mode
                else None
            ),
            indoor=ctx.actual_indoor,
        )


_BUILDING_CURVE_PUBLISHER = BuildingCurvePublisher(
    gain_window=BuildingGainWindow(
        path=config.BUILDING_GAIN_WINDOW_PATH,
        settings=BalanceSettings.from_config(config),
    )
)


def _read_entity_float(ctx: CycleContext, entity_id: str) -> float | None:
    if not entity_id:
        return None
    try:
        value = ctx.ha_client.get_state(entity_id, ctx.all_states)
        return float(value) if value is not None else None
    except (TypeError, ValueError):
        return None


def _read_entity_flag(ctx: CycleContext, entity_id: str) -> bool:
    if not entity_id:
        return False
    return bool(
        ctx.ha_client.get_state(entity_id, ctx.all_states, is_binary=True)
    )


def step_record_building_sample(ctx: CycleContext) -> None:
    """Record one raw sample for the rolling building-gain window.

    Runs in every route.  Defrost needs no special case: its negative thermal
    power is recorded as measured.  DHW-type intervals are flagged so the
    window can apply the configured floor-power policy.
    """
    if not getattr(config, "BUILDING_CURVE_ENABLED", True):
        return
    if ctx.wrapper is None:
        return
    try:
        outdoor = (
            ctx.outdoor_temp
            if ctx.outdoor_temp is not None
            else _read_entity_float(ctx, config.OUTDOOR_TEMP_ENTITY_ID)
        )
        indoor = (
            ctx.actual_indoor
            if ctx.actual_indoor is not None
            else _read_entity_float(ctx, config.INDOOR_TEMP_ENTITY_ID)
        )
        outlet = _read_entity_float(ctx, config.ACTUAL_OUTLET_TEMP_ENTITY_ID)
        inlet = _read_entity_float(ctx, config.INLET_TEMP_ENTITY_ID)
        flow = _read_entity_float(ctx, config.FLOW_RATE_ENTITY_ID)
        thermal_power = None
        if None not in (outlet, inlet, flow):
            thermal_power = (
                (flow / 60.0)
                * config.SPECIFIC_HEAT_CAPACITY
                * (outlet - inlet)
            )

        dhw_active = any(
            _read_entity_flag(ctx, entity_id)
            for entity_id in (
                config.DHW_STATUS_ENTITY_ID,
                config.DISINFECTION_STATUS_ENTITY_ID,
                config.DHW_BOOST_HEATER_STATUS_ENTITY_ID,
            )
        )
        raw_mode = getattr(ctx.wrapper, "last_raw_climate_mode", None)
        mode = (
            raw_mode
            if raw_mode in ("heating", "cooling")
            else getattr(ctx.wrapper, "last_active_climate_mode", None)
        )
        _BUILDING_CURVE_PUBLISHER.record_sample(
            {
                "heating": ctx.wrapper._heating_thermal_model,
                "cooling": ctx.wrapper._cooling_thermal_model,
            },
            {
                "t": time.time(),
                "outdoor": outdoor,
                "indoor": indoor,
                "pv": _read_entity_float(ctx, config.PV_POWER_ENTITY_ID),
                "fireplace": float(
                    _read_entity_flag(ctx, config.FIREPLACE_STATUS_ENTITY_ID)
                ),
                "tv": float(
                    _read_entity_flag(ctx, config.TV_STATUS_ENTITY_ID)
                ),
                "thermal_power_kw": thermal_power,
                "return_temp": inlet,
                "outlet_temp": outlet,
                "flow": flow,
                "mode": mode,
                "dhw_active": dhw_active,
            },
        )
    except Exception:
        logging.debug("Failed to record building gain sample.", exc_info=True)


def step_publish_building_curves(
    ctx: CycleContext, allow_balance_observation: bool = False
) -> None:
    """Publish the base-outlet and building-kW curve sensors."""
    if not getattr(config, "BUILDING_CURVE_ENABLED", True):
        return
    try:
        if ctx.target_indoor_temp is None or ctx.wrapper is None:
            return
        mode = ctx.climate_mode if ctx.climate_mode == "cooling" else "heating"
        current_target = float(ctx.target_indoor_temp)
        if mode == "cooling":
            heat = _read_entity_float(ctx, config.TARGET_INDOOR_TEMP_ENTITY_ID)
            cool = _read_entity_float(
                ctx, getattr(config, "TARGET_INDOOR_TEMP_COOLING_ENTITY_ID", "")
            )
            targets = {
                "heating": heat if heat is not None else current_target,
                "cooling": cool if cool is not None else current_target,
            }
        else:
            cool = _read_entity_float(
                ctx, getattr(config, "TARGET_INDOOR_TEMP_COOLING_ENTITY_ID", "")
            )
            targets = {
                "heating": current_target,
                "cooling": cool if cool is not None else current_target,
            }

        balance_observation = None
        invalidate_balance_mode = (
            mode
            if not allow_balance_observation
            or not isinstance(ctx.features_dict, dict)
            else None
        )
        if allow_balance_observation and isinstance(ctx.features_dict, dict):
            indoor_drift = ctx.features_dict.get("indoor_temp_delta_60m")
            thermal_power = ctx.features_dict.get("thermal_power_kw")
            observation_mode = getattr(
                ctx.wrapper, "last_active_climate_mode", mode
            )
            if observation_mode not in ("heating", "cooling"):
                observation_mode = mode
            balance_observation = {
                "mode": observation_mode,
                "indoor_temp": ctx.actual_indoor,
                "outdoor_temp": ctx.outdoor_temp,
                "indoor_temp_delta_60m": indoor_drift,
                "thermal_power_kw": thermal_power,
                "inlet_temp_available": ctx.features_dict.get(
                    "inlet_temp_available", False
                ),
                "indoor_history_available": ctx.features_dict.get(
                    "indoor_history_available", False
                ),
            }
        _BUILDING_CURVE_PUBLISHER.publish(
            ctx.ha_client,
            {
                "heating": ctx.wrapper._heating_thermal_model,
                "cooling": ctx.wrapper._cooling_thermal_model,
            },
            targets,
            mode,
            ctx.outdoor_temp,
            degree=getattr(config, "BUILDING_CURVE_POLY_DEGREE", 4),
            balance_observation=balance_observation,
            invalidate_balance_mode=invalidate_balance_mode,
        )
    except Exception:
        logging.debug("Failed to publish building curves.", exc_info=True)


def step_publish_auxiliary_sensors(ctx: CycleContext) -> None:
    """Publish feature and price sensors."""
    step_publish_features(ctx)

    step_publish_building_curves(ctx)

    if ctx.price_data is not None:
        try:
            price_info = {
                k: ctx.metadata.get(k)
                for k in (
                    "price_eur_kwh",
                    "price_level",
                    "grid_price_level",
                    "price_cheap_threshold",
                    "price_expensive_threshold",
                    "price_target_offset",
                )
                if ctx.metadata.get(k) is not None
            }
            if price_info:
                ctx.ha_client.publish_price_level(price_info)
        except Exception:
            logging.debug(
                "Failed to publish price level sensor.", exc_info=True
            )
        cost_info = ctx.price_data.get("cost_info")
        if cost_info:
            try:
                from .price_optimizer import get_hp_power_tracker

                ctx.ha_client.publish_cost_mode_sensors(
                    cost_info, get_hp_power_tracker().sample_count
                )
            except Exception:
                logging.debug(
                    "Failed to publish cost mode sensors.", exc_info=True
                )


def step_publish_features(ctx: CycleContext) -> None:
    """Publish the latest calculated feature set."""
    try:
        ctx.ha_client.publish_last_run_features(ctx.features_dict)
    except Exception:
        logging.debug("Failed to publish features sensor.", exc_info=True)


# ---------------------------------------------------------------------------
# Pre-cooling step (cooling-only)
# ---------------------------------------------------------------------------


def step_pre_cooling(ctx: CycleContext) -> None:
    """Predictive overheating prevention (cooling mode only)."""
    if not getattr(config, "PRE_COOL_ENABLED", True):
        return

    try:
        from .overheating_predictor import OverheatingPredictor

        _pre_cool_predictor = OverheatingPredictor()
        _traj_result = _pre_cool_predictor.predict_overheating_risk(
            current_indoor=ctx.prediction_indoor_temp,
            target_cooling=ctx.target_indoor_temp,
            features=ctx.features_dict,
            thermal_model=ctx.wrapper.thermal_model,
            climate_mode=ctx.climate_mode,
        )

        # LGBM result
        _lgbm_result = None
        if (
            ctx.cooling_ml_model is not None
            and ctx.cooling_ml_model.is_loaded
        ):
            # Inject trajectory from OverheatingPredictor so that LGBM model
            # can use trajectory-derived features (traj_predicted_error, etc.)
            _lgbm_features = ctx.features_dict
            if _traj_result and _traj_result.get("trajectory"):
                _lgbm_features = dict(ctx.features_dict)
                _lgbm_features["_last_trajectory"] = {
                    "trajectory": _traj_result["trajectory"],
                    "max_predicted": _traj_result.get("peak_temp"),
                    "reaches_target_at": _traj_result.get("peak_hour"),
                }
            _lgbm_result = ctx.cooling_ml_model.predict_overheating_risk(
                current_indoor=ctx.prediction_indoor_temp,
                target_cooling=ctx.target_indoor_temp,
                features=_lgbm_features,
                climate_mode=ctx.climate_mode,
            )

        # Select active vs. shadow strategy
        if (
            ctx.cooling_ml_model_type == "lgbm_model"
            and _lgbm_result is not None
        ):
            ctx.pre_cool_result = _lgbm_result
            logging.debug(
                "❄️ SHADOW (trajectory): risk=%s peak=%.1f°C in %.1fh",
                _traj_result.get("risk"),
                _traj_result.get("peak_temp", 0),
                _traj_result.get("peak_hour", 0),
            )
        else:
            ctx.pre_cool_result = _traj_result
            if _lgbm_result is not None:
                logging.debug(
                    "❄️ SHADOW (lgbm): risk=%s p=%.3f should_cool=%s",
                    _lgbm_result.get("risk"),
                    _lgbm_result.get("lgbm_proba", 0.0),
                    _lgbm_result.get("should_cool_now"),
                )
                ctx.pre_cool_result = _apply_shadow_pre_cool_guard(
                    ctx, ctx.pre_cool_result, _lgbm_result
                )

        # Observation buffer: accumulate features + resolve labels
        if ctx.cooling_obs_buffer is not None:
            ctx.cooling_obs_buffer.push_pending(
                features=ctx.features_dict,
                indoor_temp=ctx.prediction_indoor_temp,
                cooling_target=ctx.target_indoor_temp,
                timestamp=datetime.now(timezone.utc).isoformat(),
            )
            _newly_labeled = ctx.cooling_obs_buffer.resolve_labels(
                ctx.prediction_indoor_temp
            )
            if _newly_labeled > 0:
                logging.debug(
                    "Cooling obs buffer: resolved %d new labels this cycle",
                    _newly_labeled,
                )
            try:
                ctx.cooling_obs_buffer.save()
            except Exception as _save_err:
                logging.warning(
                    "Cooling obs buffer save failed (non-fatal): %s",
                    _save_err,
                )
            # Auto-retrain
            if ctx.cooling_obs_buffer.should_retrain():
                logging.info(
                    "🤖 Cooling ML: retrain trigger reached "
                    "(%d labeled) — starting retrain",
                    ctx.cooling_obs_buffer.n_labeled,
                )
                try:
                    from .cooling_ml_calibration import calibrate_cooling_ml

                    if calibrate_cooling_ml():
                        ctx.cooling_ml_model.load()
                        logging.info(
                            "✅ Cooling ML model retrained and reloaded"
                        )
                        ctx.cooling_obs_buffer.reset_retrain_counter()
                        ctx.cooling_obs_buffer.save()
                    else:
                        logging.warning(
                            "Cooling ML retrain returned False — "
                            "will retry after %d more new observations",
                            max(
                                1,
                                ctx.cooling_obs_buffer._retrain_trigger_k // 2
                                + 1,
                            ),
                        )
                        with ctx.cooling_obs_buffer._lock:
                            ctx.cooling_obs_buffer._labeled_since_last_train = max(
                                0,
                                ctx.cooling_obs_buffer._labeled_since_last_train
                                - ctx.cooling_obs_buffer._retrain_trigger_k
                                // 2
                                - 1,
                            )
                except Exception as _retrain_err:
                    logging.warning(
                        "Cooling ML retrain failed (non-fatal): %s",
                        _retrain_err,
                    )

        # Apply pre-cool target shift
        _offset = 0.0  # initialise; set below if should_cool_now
        if ctx.pre_cool_result.get("should_cool_now"):
            # Proportional offset from regression (if available), else fixed
            _use_proportional = (
                getattr(config, "PRE_COOL_PROPORTIONAL", True)
                and ctx.pre_cool_result.get("predicted_delta", 0.0) > 0.0
            )
            if _use_proportional:
                _predicted_max = float(
                    ctx.pre_cool_result.get("predicted_max_temp", 0)
                )
                _overshoot = _predicted_max - ctx.target_indoor_temp
                _gain = float(
                    getattr(config, "PRE_COOL_OVERSHOOT_GAIN", 0.7)
                )
                _min_k = float(
                    getattr(config, "PRE_COOL_MIN_OFFSET_K", 0.2)
                )
                _max_k = float(
                    getattr(config, "PRE_COOL_MAX_OFFSET_K", 1.0)
                )
                _offset = max(_min_k, min(_max_k, _overshoot * _gain))
            else:
                _offset = float(
                    getattr(config, "PRE_COOL_TARGET_OFFSET_K", 0.5)
                )
            _original_target = ctx.target_indoor_temp
            _min_target = _resolve_pre_cool_min_target(
                ctx, _original_target, _offset
            )
            ctx.target_indoor_temp = _min_target
            ctx.pre_cool_active = True
            logging.info(
                "❄️ PRE-COOL [%s]: target shifted %.1f → %.1f°C "
                "(room %.1f°C, offset=%.2fK%s, predicted peak %.1f°C in %.1fh). "
                "Reason: %s",
                ctx.cooling_ml_model_type,
                _original_target,
                ctx.target_indoor_temp,
                ctx.prediction_indoor_temp,
                _offset,
                " [proportional]" if _use_proportional else " [fixed]",
                ctx.pre_cool_result.get("peak_temp", 0),
                ctx.pre_cool_result.get("peak_hour", 0),
                ctx.pre_cool_result.get("reason", ""),
            )

        # Persist pre-cooling state
        try:
            ctx.state_manager.update_operational_state(
                pre_cool_active=ctx.pre_cool_active,
                pre_cool_peak_temp=float(
                    ctx.pre_cool_result.get("peak_temp", 0)
                ),
                pre_cool_peak_hour=float(
                    ctx.pre_cool_result.get("peak_hour", 0)
                ),
                pre_cool_risk=bool(ctx.pre_cool_result.get("risk", False)),
                pre_cool_offset_k=float(_offset) if ctx.pre_cool_active else 0.0,
                pre_cool_predicted_max=float(
                    ctx.pre_cool_result.get("predicted_max_temp", 0)
                ) if ctx.pre_cool_active else 0.0,
                pre_cool_shadow_peak_temp=float(
                    _lgbm_result.get(
                        "predicted_max_temp",
                        _lgbm_result.get("peak_temp", 0),
                    )
                ) if _lgbm_result is not None else 0.0,
                pre_cool_shadow_lgbm_proba=float(
                    _lgbm_result.get("lgbm_proba", 0.0)
                ) if _lgbm_result is not None else 0.0,
            )
        except Exception:
            pass
    except Exception as _pre_cool_exc:
        logging.debug("Pre-cooling check failed: %s", _pre_cool_exc)


# ---------------------------------------------------------------------------
# Heating observation buffer step (heating-only)
# ---------------------------------------------------------------------------


def step_heating_obs_buffer(ctx: CycleContext) -> None:
    """Heating correction ML observation buffer (push + resolve + retrain)."""
    if ctx.heating_obs_buffer is None:
        return

    try:
        from .heating_correction_ml_calibration import (
            _compute_s_h,
            _read_baseline_thermal_params,
        )

        _hob_eta, _hob_u, _hob_tau = _read_baseline_thermal_params(config)
        _hob_label_h = float(
            getattr(config, "HEATING_ML_LABEL_HORIZON_H", 4)
        )
        _hob_s_h = _compute_s_h(_hob_eta, _hob_u, _hob_tau, _hob_label_h)

        # Push pending observation
        _hob_features = (
            ctx.features_dict if isinstance(ctx.features_dict, dict) else {}
        )
        ctx.heating_obs_buffer.push_pending(
            features=_hob_features,
            indoor_temp=ctx.prediction_indoor_temp,
            heating_target=ctx.target_indoor_temp,
            timestamp=datetime.now(timezone.utc).isoformat(),
        )

        # Resolve labels
        _hob_newly_labeled = ctx.heating_obs_buffer.resolve_labels(
            ctx.prediction_indoor_temp, _hob_s_h
        )
        if _hob_newly_labeled > 0:
            logging.debug(
                "Heating obs buffer: resolved %d new label(s) this cycle",
                _hob_newly_labeled,
            )

        # Persist
        try:
            ctx.heating_obs_buffer.save()
        except Exception as _hob_save_err:
            logging.warning(
                "Heating obs buffer save failed (non-fatal): %s",
                _hob_save_err,
            )

        # Auto-retrain
        if ctx.heating_obs_buffer.should_retrain():
            logging.info(
                "🤖 Heating ML: retrain trigger reached "
                "(%d labeled) — starting retrain",
                ctx.heating_obs_buffer.n_labeled,
            )
            try:
                from .heating_correction_ml_calibration import (
                    calibrate_heating_correction_ml,
                )

                if calibrate_heating_correction_ml():
                    from .model_wrapper import EnhancedModelWrapper

                    EnhancedModelWrapper._heating_correction_ml_model = None
                    logging.info(
                        "✅ Heating correction ML model retrained and reloaded"
                    )
                    ctx.heating_obs_buffer.reset_retrain_counter()
                    ctx.heating_obs_buffer.save()
                else:
                    logging.warning(
                        "Heating ML retrain returned False — "
                        "will retry after %d more new observations",
                        max(
                            1,
                            ctx.heating_obs_buffer.retrain_trigger_k // 2 + 1,
                        ),
                    )
                    with ctx.heating_obs_buffer._lock:
                        ctx.heating_obs_buffer._labeled_since_last_train = max(
                            0,
                            ctx.heating_obs_buffer._labeled_since_last_train
                            - ctx.heating_obs_buffer.retrain_trigger_k // 2
                            - 1,
                        )
            except Exception as _hob_retrain_err:
                logging.warning(
                    "Heating ML retrain failed (non-fatal): %s",
                    _hob_retrain_err,
                )
    except Exception as _hob_err:
        logging.debug(
            "Heating obs buffer cycle failed (non-fatal): %s", _hob_err
        )


# ---------------------------------------------------------------------------
# Route handlers
# ---------------------------------------------------------------------------


def run_blocking_route(ctx: CycleContext) -> None:
    """BLOCKING state: DHW / Defrost / Disinfection active.

    Actions:
    1. Write BLOCKED state to HA sensor
    2. Save blocking state for next cycle
    """
    logging.info("Blocking process active (DHW/Defrost), skipping.")
    step_record_building_sample(ctx)
    step_two_node_observe(ctx)
    try:
        heating_state_entity_id = get_shadow_output_entity_id(
            "sensor.ml_heating_state"
        )
        blocking_reasons = [
            e
            for e in ctx.blocking_entities
            if ctx.ha_client.get_state(e, ctx.all_states, is_binary=True)
        ]
        ctx.blocking_reasons = blocking_reasons
        attributes_state = get_sensor_attributes(heating_state_entity_id)
        attributes_state.update(
            {
                "state_description": "Blocking activity - Skipping",
                "blocking_reasons": blocking_reasons,
                "last_updated": datetime.now(timezone.utc).isoformat(),
            }
        )
        ctx.ha_client.set_state(
            heating_state_entity_id,
            2,
            attributes_state,
            round_digits=None,
        )
    except Exception:
        logging.debug("Failed to write BLOCKED state to HA.", exc_info=True)

    # A short defrost keeps the heating window usable (the simulation treats
    # it as running); DHW windows are excluded via mark_blocked anyway.
    step_trajectory_bias_observe(
        ctx,
        hp_on=all(
            r == config.DEFROST_STATUS_ENTITY_ID
            for r in (ctx.blocking_reasons or [])
        ),
    )
    step_trajectory_bias_blocked(ctx)

    # Save blocking state for next cycle
    save_state(
        state_manager=ctx.state_manager,
        last_is_blocking=True,
        last_final_temp=ctx.state.get("last_final_temp"),
        last_blocking_reasons=ctx.blocking_reasons,
        last_blocking_end_time=None,
    )


def run_grace_period_route(ctx: CycleContext) -> None:
    """GRACE_PERIOD state: transition after blocking ends.

    Preserves the previous valid target temperature to avoid state poisoning.
    Marks this cycle as a grace period passthrough so the next cycle's
    online learning knows not to learn from a non-calculated target.
    Uses the heating state manager (same as IDLE).
    """
    logging.info("⏳ Grace period active - Passive learning mode")
    step_record_building_sample(ctx)
    step_two_node_observe(ctx)

    preserved_target = ctx.state.get("last_final_temp")
    if preserved_target is None:
        try:
            preserved_target = float(
                ctx.ha_client.get_state(
                    config.ACTUAL_OUTLET_TEMP_ENTITY_ID, ctx.all_states
                )
            )
        except (ValueError, TypeError):
            preserved_target = 20.0

    logging.info(
        "Preserving last_final_temp=%.1f°C during grace period", preserved_target
    )
    # The heat pump resumes with the preserved outlet during grace.
    step_trajectory_bias_observe(ctx, hp_on=True)

    save_state(
        state_manager=ctx.state_manager,
        last_final_temp=preserved_target,
        last_is_blocking=False,
        last_blocking_end_time=ctx.state.get("last_blocking_end_time"),
        last_run_features={"learning_mode": "grace_period_passthrough"},
    )


def _run_active_control_steps(ctx: CycleContext) -> None:
    """Run the prediction and setpoint pipeline for the selected climate mode."""
    step_dynamic_trajectory(ctx)
    if ctx.climate_mode == "cooling":
        step_pre_cooling(ctx)
    else:
        step_heating_obs_buffer(ctx)

    step_trajectory_bias_begin(ctx)
    try:
        step_prediction(ctx)
        step_gradual_control(ctx)
        step_ema_smoothing(ctx)
        step_setpoint_hold(ctx)
        step_clamp_outlet(ctx)
        step_update_ha(ctx)
        step_trajectory_bias_end(ctx)
        step_two_node_shadow(ctx)
    finally:
        _clear_trajectory_bias(ctx)
    step_log_metrics(ctx)
    step_update_ml_state_sensor(ctx)
    step_shadow_comparison(ctx)
    step_save_state(ctx)
    step_publish_auxiliary_sensors(ctx)


def run_idle_route(ctx: CycleContext) -> None:
    """Handle idle cycles and continue control during an active HP shutdown.

    Full feature calculation and state saving so that:
    - Online learning (pre-dispatch) has valid last_run_features next cycle
    - The heating observation buffer still resolves labels
    - Outlet control continues until the heat pump actually stops

    Normal idle state is saved to the heating state file; a residual active
    cycle uses the last active mode's state file.
    """
    if not step_get_sensor_data(ctx):
        return

    active_mode = getattr(ctx.wrapper, "last_active_climate_mode", "heating")
    if active_mode not in ("heating", "cooling"):
        active_mode = "heating"
    heating_target = ctx.target_indoor_temp
    ctx.climate_mode = active_mode

    step_record_building_sample(ctx)
    step_two_node_observe(ctx)
    if active_mode == "cooling":
        step_apply_cooling_target(ctx)
    step_determine_prediction_indoor(ctx)

    if not step_build_features(ctx):
        ctx.climate_mode = "heating"
        ctx.target_indoor_temp = heating_target
        step_publish_building_curves(ctx)
        return

    heat_pump_active = _is_heat_pump_active(
        {
            "climate_mode": active_mode,
            "thermal_power": ctx.features_dict.get("thermal_power_kw"),
            "delta_t": ctx.features_dict.get("delta_t"),
            "outlet_temp": ctx.features_dict.get(
                "outlet_temp", ctx.actual_outlet_temp
            ),
            "inlet_temp": ctx.features_dict.get("inlet_temp"),
            "current_indoor": ctx.actual_indoor,
        }
    )

    if heat_pump_active:
        step_publish_building_curves(ctx)
        step_publish_features(ctx)
        ctx.wrapper.set_climate_mode(active_mode)
        ctx.state_manager = ctx.wrapper.state_manager
        if (
            ctx.state_manager is not None
            and ctx.state_manager
            is not getattr(ctx.wrapper, "_heating_state_manager", None)
        ):
            ctx.state = load_state(state_manager=ctx.state_manager)
        logging.info(
            "IDLE climate state with heat pump still active; continuing %s outlet control",
            active_mode,
        )
        _run_active_control_steps(ctx)
        return

    # Preserve the normal idle semantics once the heat pump has stopped.
    ctx.climate_mode = "heating"
    if active_mode == "cooling":
        ctx.target_indoor_temp = heating_target
        step_determine_prediction_indoor(ctx)
        if not step_build_features(ctx):
            step_publish_building_curves(ctx)
            return
    step_publish_building_curves(ctx, allow_balance_observation=True)
    step_publish_features(ctx)

    # Dynamic trajectory / price still calculated for feature completeness.
    # NOTE: step_dynamic_trajectory mutates config.TRAJECTORY_STEPS and may
    # trigger electricity-price network calls. The trajectory mutation is
    # intentional for the next HEATING/COOLING cycle.
    step_dynamic_trajectory(ctx)

    # Heating obs buffer: resolve labels even while idle so pending
    # observations get their labels assigned (the indoor temp is still
    # changing due to thermal decay).
    step_heating_obs_buffer(ctx)

    # Log metrics (thermodynamic sensors useful even in idle)
    step_log_metrics(ctx)

    # Keep the bias observations continuous while the heat pump is off.
    step_trajectory_bias_observe(ctx, hp_on=False)

    # Save state so next cycle's online learning has valid features.
    # IDLE always uses the heating state manager.
    step_save_state(ctx)

    logging.debug(
        "IDLE: system inactive, features built and state saved for learning"
    )


def run_heating_route(ctx: CycleContext) -> None:
    """HEATING state: active heating mode.

    Steps executed in order:
    1. Get sensor data
    2. Determine prediction indoor temp (with transient drop filter)
    3. Build features
    4. Dynamic trajectory / price
    5. Heating obs buffer (push + resolve + retrain)
    6. Prediction
    7. Gradual control
    8. EMA smoothing
    9. Setpoint hold
    10. Update HA
    11. Log metrics
    12. Update ML state sensor
    13. Shadow comparison
    14. Save state
    15. Publish auxiliary sensors
    """
    if not step_get_sensor_data(ctx):
        return

    step_record_building_sample(ctx)
    step_two_node_observe(ctx)
    step_determine_prediction_indoor(ctx)

    if not step_build_features(ctx):
        return

    _run_active_control_steps(ctx)


def run_cooling_route(ctx: CycleContext) -> None:
    """COOLING state: active cooling mode.

    Steps executed in order:
    1. Get sensor data
    2. Apply cooling target override
    3. Determine prediction indoor temp (no transient drop filter)
    4. Build features
    5. Dynamic trajectory / price
    6. Pre-cooling (overheating prediction + obs buffer)
    7. Prediction
    8. Gradual control
    9. EMA smoothing (bypassed during recovery)
    10. Setpoint hold
    11. Update HA
    12. Log metrics
    13. Update ML state sensor
    14. Shadow comparison
    15. Save state
    16. Publish auxiliary sensors
    """
    if not step_get_sensor_data(ctx):
        return

    step_record_building_sample(ctx)
    step_apply_cooling_target(ctx)
    step_determine_prediction_indoor(ctx)

    if not step_build_features(ctx):
        return

    _run_active_control_steps(ctx)
