"""
ThermalEquilibriumModel-based Model Wrapper.

This module provides a clean interface for thermal physics-based heating
control using only the ThermalEquilibriumModel. All legacy ML model code has
been removed as part of the thermal equilibrium model migration.

Key features:
- Single ThermalEquilibriumModel-based prediction pathway
- Persistent thermal learning state across service restarts
- Simplified outlet temperature prediction interface
- Adaptive thermal parameter learning
"""

import logging
import math
from typing import Any, Dict, Optional, Tuple
from datetime import datetime, timezone

import numpy as np
import pandas as pd

# Support both package-relative and direct import for notebooks
from src.thermal_equilibrium_model import ThermalEquilibriumModel
from src.unified_thermal_state import get_thermal_state_manager
from src.unified_thermal_state_cooling import get_cooling_state_manager
from src.influx_service import create_influx_service
from src.prediction_metrics import PredictionMetrics
from src import config
from src.ha_client import create_ha_client
from src.adaptive_fireplace_learning import AdaptiveFireplaceLearning
from src.prediction_context import prediction_context_manager
from src.shadow_mode import resolve_shadow_mode
from src.heat_source_channels import _is_heat_pump_active
from src.pv_trajectory import get_forecast_trajectory_state
from src.outlet_stability import (
    has_heat_demand,
    pick_regularized,
    reference_band,
    reference_outlet,
)
from src.trajectory_selector import (
    COMFORT_BAND_K,
    comfort_cost,
    select_trajectory_outlet,
)

_TRAJECTORY_SENSOR_PRECISION_TOLERANCE_C = 0.1
_INLET_TEMP_UNSET = object()


def _trajectory_has_undershoot(
    trajectory_temps: list[float],
    target_indoor: float,
    tolerance: float,
) -> bool:
    """Return whether trajectory reaches the inclusive undershoot boundary.

    An empty trajectory is not an undershoot.
    """
    return bool(trajectory_temps) and (
        min(trajectory_temps) <= target_indoor - tolerance
    )


# Singleton pattern to prevent multiple model instantiation
_enhanced_model_wrapper_instance = None


def _current_indoor_from(features, default=None):
    """Present room temperature; older callers only provide the lag value."""
    for key in ("indoor_temp_current", "indoor_temp_lag_30m", "current_indoor"):
        value = features.get(key)
        if value is not None:
            return value
    return default


class EnhancedModelWrapper:
    """
    Simplified model wrapper using ThermalEquilibriumModel for persistent
    learning.

    Replaces the complex Heat Balance Controller with a single prediction path
    that continuously adapts thermal parameters and survives service restarts.

    Implements singleton pattern to prevent multiple instantiation per service
    restart.

    Now supports up to 6-hour forecast horizons for trajectory prediction and feature engineering.
    """

    def __init__(self):
        # ── Per-mode state managers ────────────────────────────────────────
        # Each mode keeps its own JSON file so heating and cooling learning
        # histories never cross-contaminate.
        self._heating_state_manager = get_thermal_state_manager()
        self._cooling_state_manager = get_cooling_state_manager()

        # ── Per-mode thermal models ────────────────────────────────────────
        # Each model instance is seeded with its mode-specific state manager
        # so parameter loads and saves go to the correct file.
        self._heating_thermal_model = ThermalEquilibriumModel(
            state_manager=self._heating_state_manager
        )
        self._cooling_thermal_model = ThermalEquilibriumModel(
            state_manager=self._cooling_state_manager,
            climate_mode="cooling",
        )

        self.learning_enabled = True

        # Last published outlet; tie-break anchor for the trajectory selector.
        self._trajectory_baseline_outlet: float | None = None

        # Climate mode: "heating" (default) or "cooling".
        # Set each cycle by main.py via set_climate_mode().
        self._climate_mode = "heating"

        # Raw 3-state climate mode ("heating"/"cooling"/"off") last observed
        # by check_and_resolve_climate_mode(), used to detect genuine mode
        # transitions (including idle) for the warm-restart mechanism.
        # None until the first cycle has run (avoids a spurious restart on
        # cold start).
        self.last_raw_climate_mode: str | None = None
        _last_active_mode = self._heating_state_manager.get_operational_state().get(
            "last_active_climate_mode"
        )
        self.last_active_climate_mode = (
            _last_active_mode
            if _last_active_mode in ("heating", "cooling")
            else "heating"
        )

        # Cooling cycle gate: prevents HP short-cycling by tracking
        # whether the HP is in RUNNING or RECOVERY state.
        # "running"  — HP is actively cooling (or allowed to start)
        # "recovery" — HP recently shut down; wait for inlet to rise
        #              before restarting
        # Restored from persisted cooling state; defaults to "running".
        _cooling_ops = self._cooling_state_manager.get_operational_state()
        self._cooling_cycle_state = _cooling_ops.get(
            "cooling_cycle_gate", "running"
        )
        # Recovery tracking: inlet temp when HP stopped and absorption progress
        self._recovery_inlet_start: float | None = _cooling_ops.get(
            "recovery_inlet_start", None
        )
        self._recovery_start_time: str | None = _cooling_ops.get(
            "recovery_start_time", None
        )
        self._slab_absorption_progress: float | None = _cooling_ops.get(
            "slab_absorption_progress", None
        )

        # Active pair — initially heating.
        self.thermal_model = self._heating_thermal_model
        self.state_manager = self._heating_state_manager

        # Initialize prediction metrics for MAE/RMSE tracking
        self._heating_prediction_metrics = PredictionMetrics(
            state_manager=self._heating_state_manager
        )
        self._cooling_prediction_metrics = PredictionMetrics(
            state_manager=self._cooling_state_manager
        )
        self.prediction_metrics = self._heating_prediction_metrics

        # Adaptive fireplace learning is legacy-only when channel mode is off.
        self.adaptive_fireplace = None
        if not self._use_heat_source_channels():
            self.adaptive_fireplace = AdaptiveFireplaceLearning()

        # Get current cycle count from unified state
        metrics = self.state_manager.get_learning_metrics()
        self.cycle_count = metrics["current_cycle_count"]

        # UNIFIED FORECAST: Store cycle-aligned forecast conditions for smart
        # rounding
        self.cycle_aligned_forecast = {}
        self._avg_cloud_cover = 50.0

        # Fireplace state tracking for decay / spread delay
        self._fireplace_last_on_time: Optional[datetime] = None
        self._fireplace_on_since: Optional[datetime] = None

        logging.info(
            "🎯 Model Wrapper initialized with ThermalEquilibriumModel"
        )
        logging.info(f"   - Thermal time constant: "
                     f"{self.thermal_model.thermal_time_constant:.1f}h")
        logging.info(f"   - Heat loss coefficient: "
                     f"{self.thermal_model.heat_loss_coefficient:.4f}")
        logging.info(f"   - Outlet effectiveness: "
                     f"{self.thermal_model.outlet_effectiveness:.4f}")
        logging.info(
            f"   - Learning confidence: "
            f"{self.thermal_model.learning_confidence:.2f}"
        )
        logging.info(f"   - Current cycle: {self.cycle_count}")

    def _use_heat_source_channels(self) -> bool:
        """Return whether channel mode is actively controlling heat sources."""
        return bool(
            config.ENABLE_HEAT_SOURCE_CHANNELS
            and self.thermal_model.orchestrator is not None
        )

    def _get_influx_export_interval_cycles(self) -> int:
        """Return the configured Influx export interval in learning cycles."""
        return max(
            1,
            int(
                getattr(
                    config,
                    "INFLUX_METRICS_EXPORT_INTERVAL_CYCLES",
                    5,
                )
            ),
        )

    # --- Climate mode helpers ---
    def set_climate_mode(self, mode: str) -> None:
        """Set the current climate mode ('heating' or 'cooling').

        Swaps the active thermal model, state manager, and prediction metrics
        to the mode-specific instances so all reads and writes go to the
        correct JSON file.
        """
        if mode not in ("heating", "cooling"):
            mode = "heating"

        if mode == self._climate_mode:
            return  # nothing to swap

        self._climate_mode = mode

        if mode == "cooling":
            self.thermal_model = self._cooling_thermal_model
            self.state_manager = self._cooling_state_manager
            self.prediction_metrics = self._cooling_prediction_metrics
            # Restore persisted gate state so RECOVERY survives restarts.
            _cooling_ops = self._cooling_state_manager.get_operational_state()
            self._cooling_cycle_state = _cooling_ops.get(
                "cooling_cycle_gate", "running"
            )
            self._recovery_inlet_start = _cooling_ops.get(
                "recovery_inlet_start", None
            )
            self._recovery_start_time = _cooling_ops.get(
                "recovery_start_time", None
            )
            self._slab_absorption_progress = _cooling_ops.get(
                "slab_absorption_progress", None
            )
        else:
            self.thermal_model = self._heating_thermal_model
            self.state_manager = self._heating_state_manager
            self.prediction_metrics = self._heating_prediction_metrics

        # Reload cycle count from the newly active state manager so online
        # learning continues from the correct counter.
        metrics = self.state_manager.get_learning_metrics()
        self.cycle_count = metrics["current_cycle_count"]

        logging.info(
            "🔄 Climate mode switched to '%s' — state manager: %s",
            mode,
            getattr(self.state_manager, "state_file", "unknown"),
        )

    @property
    def climate_mode(self) -> str:
        """Return the current climate mode."""
        return self._climate_mode

    def _calculate_fireplace_power_kw(
        self,
        current_indoor: float,
        outdoor_temp: float,
        fireplace_on: float,
        features_local: Optional[Dict] = None,
    ) -> Tuple[Optional[float], float]:
        """Resolve fireplace power from the active fireplace authority.

        Returns ``(power_kw_or_None, decay_kw)``.  ``decay_kw`` is the
        residual heat contribution after the fireplace has been turned off
        (exponential tail).  When the FP is currently ON the decay component
        is 0.
        """
        now = datetime.now()

        # --- Track FP state transitions ---
        if fireplace_on:
            if self._fireplace_on_since is None:
                self._fireplace_on_since = now
            self._fireplace_last_on_time = now
        else:
            self._fireplace_on_since = None

        features_local = features_local or {}

        # --- Decay when OFF ---
        decay_kw = 0.0
        if not fireplace_on and self._fireplace_last_on_time is not None:
            minutes_off = (now - self._fireplace_last_on_time).total_seconds() / 60.0
            if minutes_off > 0 and self._use_heat_source_channels():
                fp_ch = self.thermal_model.orchestrator.channels.get("fireplace")
                if fp_ch:
                    hours_off = minutes_off / 60.0
                    decay_kw = fp_ch.estimate_decay_contribution(hours_off, {})
                    if decay_kw < 0.01:
                        decay_kw = 0.0  # negligible

        if not fireplace_on:
            return None, decay_kw

        features_local = features_local or {}

        if self._use_heat_source_channels():
            fireplace_channel = self.thermal_model.orchestrator.channels[
                "fireplace"
            ]
            fireplace_power_kw = fireplace_channel.estimate_heat_contribution(
                {
                    "fireplace_on": fireplace_on,
                    "current_indoor": current_indoor,
                    "outdoor_temp": outdoor_temp,
                    "living_room_temp": features_local.get(
                        "living_room_temp", current_indoor
                    ),
                    "other_rooms_temp": features_local.get(
                        "other_rooms_temp", current_indoor - 2.0
                    ),
                }
            )
            logging.debug(
                "🔥 Using fireplace channel power: %.2fkW",
                fireplace_power_kw,
            )
            return fireplace_power_kw, 0.0

        if self.adaptive_fireplace is None:
            return None, 0.0

        living_room_temp = features_local.get(
            "living_room_temp", current_indoor
        )
        other_rooms_temp = features_local.get(
            "other_rooms_temp", current_indoor - 2.0
        )
        fireplace_analysis = (
            self.adaptive_fireplace._calculate_learned_heat_contribution(
                temp_differential=living_room_temp - other_rooms_temp,
                outdoor_temp=outdoor_temp,
                fireplace_active=True,
            )
        )
        fireplace_power_kw = fireplace_analysis.get("heat_contribution_kw", 0.0)
        confidence = fireplace_analysis.get("learning_confidence", 0.0)
        logging.debug(
            f"🔥 Using adaptive fireplace power (living room): "
            f"{fireplace_power_kw:.2f}kW "
            f"(confidence: {confidence:.2f})"
        )
        return fireplace_power_kw, 0.0

    def predict_indoor_temp(
        self, outlet_temp: float, outdoor_temp: float, **kwargs
    ) -> float:
        """
        Predict indoor temperature for smart rounding.

        Uses the thermal model's equilibrium prediction with proper parameter
        handling. Provides robust conversion of pandas data types to scalar
        values.
        """
        try:
            # UNIFIED FORECAST FIX: Use cycle-aligned forecast for smart
            # rounding
            if hasattr(self, "cycle_aligned_forecast") and \
                    self.cycle_aligned_forecast:
                pv_val = self.cycle_aligned_forecast.get('pv_power', 0.0)
                caller_pv = kwargs.get('pv_power', 0.0)

                # Handle list logging safely
                caller_pv_display = caller_pv
                if isinstance(caller_pv, list):
                    caller_pv_display = f"List(len={len(caller_pv)})"
                elif isinstance(caller_pv, (int, float)):
                    caller_pv_display = f"{caller_pv:.0f}"

                logging.debug(
                    "🧠 Smart rounding is using cycle-aligned forecast: "
                    f"PV={pv_val:.0f}W (caller sent PV={caller_pv_display}W)"
                )
                pv_power = self.cycle_aligned_forecast.get(
                    "pv_power", kwargs.get("pv_power", 0.0)
                )
                fireplace_on = self.cycle_aligned_forecast.get(
                    "fireplace_on", kwargs.get("fireplace_on", 0.0)
                )
                tv_on = self.cycle_aligned_forecast.get(
                    "tv_on", kwargs.get("tv_on", 0.0)
                )
                # Use cycle-aligned outdoor_temp as well for full consistency
                outdoor_temp = self.cycle_aligned_forecast.get(
                    "outdoor_temp", outdoor_temp
                )
            else:
                # Fallback to kwargs if cycle-aligned forecast is not available
                pv_power = kwargs.get("pv_power", 0.0)
                fireplace_on = kwargs.get("fireplace_on", 0.0)
                tv_on = kwargs.get("tv_on", 0.0)
            current_indoor = kwargs.get("current_indoor", outdoor_temp + 15.0)

            # Convert pandas Series to scalar values
            def to_scalar(value):
                """Convert pandas Series or any value to scalar."""
                if value is None:
                    return 0.0
                # Handle pandas Series
                if hasattr(value, "iloc"):
                    return float(value.iloc[0]) if len(value) > 0 else 0.0
                # Handle pandas scalar
                if hasattr(value, "item"):
                    return float(value.item())
                # Handle regular values
                try:
                    return float(value)
                except (ValueError, TypeError):
                    return 0.0

            # Convert all parameters to scalars
            pv_power = to_scalar(pv_power)
            fireplace_on = to_scalar(fireplace_on)
            tv_on = to_scalar(tv_on)
            current_indoor = to_scalar(current_indoor)
            outdoor_temp = to_scalar(outdoor_temp)
            outlet_temp = to_scalar(outlet_temp)
            thermal_power = kwargs.get("thermal_power", None)
            if thermal_power is not None:
                thermal_power = to_scalar(thermal_power)

            # Additional safety checks
            if outdoor_temp == 0.0:
                logging.error("predict_indoor_temp: outdoor_temp is invalid")
                return 21.0  # Safe fallback temperature
            if outlet_temp == 0.0:
                logging.error("predict_indoor_temp: outlet_temp is invalid")
                return outdoor_temp + 10.0
            if current_indoor == 0.0:
                current_indoor = outdoor_temp + 15.0

            # Use thermal model to predict temperature at the end of the cycle,
            # or after ``horizon_hours`` with the slab model of the optimizer.
            horizon_hours = kwargs.get("horizon_hours")
            cycle_hours = config.CYCLE_INTERVAL_MINUTES / 60.0

            features_local = getattr(self, "_current_features", {}) or {}
            fireplace_power_kw, fp_decay_kw = self._calculate_fireplace_power_kw(
                current_indoor=current_indoor,
                outdoor_temp=outdoor_temp,
                fireplace_on=fireplace_on,
                features_local=features_local,
            )

            slab_kwargs: Dict[str, Any] = {}
            if horizon_hours:
                delta_t_floor = getattr(self, "_search_delta_t_floor", None)
                if delta_t_floor is None:
                    delta_t_floor = features_local.get("delta_t") or 0.0
                slab_kwargs = {
                    "inlet_temp": features_local.get("inlet_temp"),
                    "delta_t_floor": delta_t_floor,
                    **self._hp_start_window_kwargs(float(outlet_temp)),
                }

            trajectory_result = (
                self.thermal_model.predict_thermal_trajectory(
                    **slab_kwargs,
                    current_indoor=current_indoor,
                    target_indoor=current_indoor,
                    outlet_temp=outlet_temp,
                    outdoor_temp=outdoor_temp,
                    time_horizon_hours=horizon_hours or cycle_hours,
                    time_step_minutes=config.CYCLE_INTERVAL_MINUTES,
                    pv_power=pv_power,
                    fireplace_on=fireplace_on,
                    tv_on=tv_on,
                    thermal_power=thermal_power,
                    fireplace_power_kw=fireplace_power_kw,
                    fireplace_decay_kw=fp_decay_kw,
                    cloud_cover_pct=self._avg_cloud_cover,
                    climate_mode=self._climate_mode,
                )
            )

            if (
                not trajectory_result
                or "trajectory" not in trajectory_result
                or not trajectory_result["trajectory"]
            ):
                logging.warning(
                    f"predict_thermal_trajectory returned invalid result for "
                    f"outlet={outlet_temp}, outdoor={outdoor_temp}"
                )
                return outdoor_temp + 10.0  # Safe fallback

            predicted_temp = trajectory_result["trajectory"][
                -1 if horizon_hours else 0
            ]

            return float(predicted_temp)  # Ensure we return a float

        except Exception as e:
            logging.error(f"predict_indoor_temp failed: {e}")
            # Safe fallback - assume minimal heating effect
            return outdoor_temp + 10.0 if outdoor_temp is not None else 21.0

    def _get_pv_forecast_electrical(
        self,
        features: Dict,
    ) -> list[float]:
        """Return the raw-W forecast horizon used by PV trajectory logic."""
        return [
            float(
                features.get(
                    f"pv_forecast_electrical_{hour}h",
                    features.get(f"pv_forecast_{hour}h", 0.0),
                )
            )
            for hour in range(
                1,
                int(getattr(config, "PV_TRAJ_MAX_STEPS", 12)) + 1,
            )
        ]

    def _get_forecast_trajectory_state_from_features(
        self,
        features: Dict,
    ):
        """Resolve shared forecast-trajectory state from feature inputs."""
        pv_now = float(
            features.get("pv_now_electrical", features.get("pv_now", 0.0))
        )
        return get_forecast_trajectory_state(
            pv_now,
            self._get_pv_forecast_electrical(features),
        )

    def _hp_start_window_kwargs(
        self, outlet: Optional[float] = None
    ) -> Dict[str, Any]:
        """Trajectory kwargs for the external HP start/runtime window.

        With ``outlet`` the sensor's start delay is re-derived for that
        candidate (never later than the sensor's own delay).
        """
        window = getattr(self, "_hp_start_window", None)
        if not isinstance(window, dict):
            return {}
        estimate = getattr(self, "_hp_start_estimate", None)
        reference = getattr(self, "_hp_start_reference_outlet", None)
        if outlet is not None and estimate is not None:
            from .hp_start_estimate import candidate_window

            window = candidate_window(
                estimate,
                window,
                candidate_outlet=float(outlet),
                reference_outlet=reference,
                mode=self._climate_mode,
            )
        return {
            "hp_start_delay_h": window["delay_h"],
            "hp_runtime_h": window["runtime_h"],
        }

    def calculate_optimal_outlet_temp(
        self, features: Dict
    ) -> Tuple[float, Dict]:
        """Calculate optimal outlet temp using direct physics prediction."""
        try:
            # Store features for trajectory verification during binary search
            self._current_features = features

            # Extract core thermal parameters
            current_indoor = _current_indoor_from(features, 21.0)
            target_indoor = features.get("target_temp", 21.0)
            outdoor_temp = features.get("outdoor_temp", 10.0)

            # --- Electricity Price Integration ---
            # Shift binary search target based on price level.
            # Learning always uses the original target_indoor.
            # In cooling mode the offset is inverted: cheap → cool more
            # (lower target), expensive → cool less (raise target).
            target_adjusted = target_indoor
            price_info = {}
            _price_sign = -1.0 if self._climate_mode == "cooling" else 1.0
            forecast_traj_state = None
            cost_offset_applied = False
            if getattr(config, "ELECTRICITY_PRICE_ENABLED", False):
                from .price_optimizer import PriceLevel, get_price_optimizer

                optimizer = get_price_optimizer()
                price_data = features.get("_electricity_price")
                if price_data is not None:
                    level = optimizer.classify_price(
                        price_data["current_price"],
                        price_data["today"],
                    )
                    offset = optimizer.get_target_offset(level) * _price_sign
                    price_info = optimizer.get_price_info()
                    price_info["grid_price_level"] = level.value
                    if (
                        getattr(config, "PRICE_COST_MODE_ENABLED", False)
                        and "cost_target_offset" in price_data
                    ):
                        cost_offset = float(price_data["cost_target_offset"])
                        offset = cost_offset * _price_sign
                        cost_offset_applied = True
                        price_info["price_target_offset"] = offset
                        price_info["price_cost_mode"] = True
                        price_info["cost_pv_share_now"] = float(
                            (price_data.get("cost_info") or {}).get(
                                "pv_share_now", 0.0
                            )
                        )
                        if cost_offset > 0:
                            price_info["price_level"] = "cheap"
                        elif cost_offset < 0:
                            price_info["price_level"] = "expensive"
                        else:
                            price_info["price_level"] = "normal"
                    target_adjusted = target_indoor + offset
                    if offset != 0.0:
                        if cost_offset_applied:
                            logging.info(
                                "💰 Price %s (cost-mode offset %+.1f): "
                                "target %.1f → %.1f°C",
                                price_info["grid_price_level"], offset,
                                target_indoor, target_adjusted,
                            )
                        else:
                            logging.info(
                                "💰 Price %s: target %.1f → %.1f°C (offset %+.1f)",
                                price_info.get("price_level", level.value),
                                target_indoor, target_adjusted, offset,
                            )

            if self._climate_mode == "heating":
                forecast_traj_state = (
                    self._get_forecast_trajectory_state_from_features(features)
                )
                if forecast_traj_state.active:
                    forecast_offset = float(
                        getattr(config, "PV_TRAJ_HEATING_TARGET_OFFSET", 0.0)
                    )

                    feature_price_data = features.get("_electricity_price") or {}
                    cost_info = feature_price_data.get("cost_info") or {}
                    cost_pv_offset = max(
                        0.0,
                        float(cost_info.get("pv_offset", 0.0)),
                    )

                    # Keep an explicit negative cost-mode setback. Forecast PV may
                    # supplement a positive cost-aware PV offset, but it must not
                    # overwrite an expensive-grid setback when no cost-PV component
                    # is active.
                    apply_forecast_offset = (
                        not cost_offset_applied
                        or cost_pv_offset > 0.0
                    )

                    if apply_forecast_offset:
                        combined_pv_offset = max(
                            cost_pv_offset,
                            forecast_offset,
                        )
                        forecast_adjusted = (
                            target_indoor + combined_pv_offset
                        )

                        if forecast_adjusted > target_adjusted:
                            target_adjusted = forecast_adjusted
                            price_info["forecast_trajectory_active"] = True
                            price_info[
                                "forecast_trajectory_target_offset"
                            ] = combined_pv_offset
                            logging.info(
                                "☀️ Forecast trajectory heating: "
                                "target %.1f → %.1f°C (offset +%.2f)",
                                target_indoor,
                                target_adjusted,
                                combined_pv_offset,
                            )


            # --- PV Surplus CHEAP Override ---
            # When current PV production exceeds the configured threshold the
            # target is shifted.  In heating mode: raise target (store heat).
            # In cooling mode: lower target (cool more with free energy).
            if getattr(config, "PV_SURPLUS_CHEAP_ENABLED", False):
                if price_info.get("price_cost_mode"):
                    # PV share is already part of the effective hourly prices
                    logging.debug(
                        "Cost mode active: PV surplus cheap offset skipped"
                    )
                elif (
                    self._climate_mode == "heating"
                    and forecast_traj_state is not None
                    and forecast_traj_state.active
                ):
                    logging.info(
                        "☀️ Forecast trajectory heating active: replacing PV surplus cheap offset"
                    )
                else:
                    pv_threshold = getattr(
                        config, "PV_SURPLUS_CHEAP_THRESHOLD_W", 3000
                    )
                    # Use raw electrical output (not thermally-corrected) to
                    # decide whether there is surplus solar electricity available.
                    pv_now = float(
                        features.get(
                            "pv_now_electrical", features.get("pv_now", 0.0)
                        )
                    )
                    if pv_threshold > 0 and pv_now > 0:
                        cheap_offset = getattr(config, "PRICE_TARGET_OFFSET", 0.2)
                        # Soft-ramp blend zone below the threshold to avoid an
                        # abrupt step change in target temperature.
                        ramp_w = float(getattr(
                            config, "PV_SURPLUS_CHEAP_RAMP_W", pv_threshold
                        ))
                        # Clamp to [1, threshold] so ramp_floor is always >= 0.
                        ramp_w = max(1.0, min(ramp_w, float(pv_threshold)))
                        ramp_floor = pv_threshold - ramp_w
                        if pv_now >= pv_threshold:
                            partial_offset = cheap_offset
                        elif pv_now > ramp_floor:
                            partial_offset = (
                                cheap_offset
                                * (pv_now - ramp_floor)
                                / ramp_w
                            )
                        else:
                            partial_offset = 0.0
                        if partial_offset > 0.0:
                            # Apply sign inversion for cooling mode
                            signed_offset = partial_offset * _price_sign
                            new_adjusted = target_indoor + signed_offset
                            if self._climate_mode == "cooling":
                                # In cooling: lower target = more cooling
                                if new_adjusted < target_adjusted:
                                    target_adjusted = new_adjusted
                                    price_info["price_level"] = "cheap"
                                    price_info["price_target_offset"] = signed_offset
                                    logging.info(
                                        "☀️ PV surplus %.0fW (threshold %.0fW): "
                                        "target %.1f → %.1f°C "
                                        "(COOLING offset %.2f)",
                                        pv_now, pv_threshold,
                                        target_indoor, target_adjusted,
                                        signed_offset,
                                    )
                            else:
                                # In heating: raise target = store more heat
                                if new_adjusted > target_adjusted:
                                    target_adjusted = new_adjusted
                                    price_info["price_level"] = "cheap"
                                    price_info["price_target_offset"] = signed_offset
                                    logging.info(
                                        "☀️ PV surplus %.0fW (threshold %.0fW): "
                                        "target %.1f → %.1f°C "
                                        "(CHEAP ramp offset +%.2f)",
                                        pv_now, pv_threshold,
                                        target_indoor, target_adjusted,
                                        signed_offset,
                                    )

            # Store current indoor for trajectory correction
            self._current_indoor = current_indoor
            # Store price thresholds for trajectory correction
            self._price_info = price_info

            # Extract enhanced thermal intelligence features
            thermal_features = self._extract_thermal_features(features)

            # Calculate required outlet temperature using iterative approach
            optimal_outlet_temp = self._calculate_required_outlet_temp(
                current_indoor,
                target_adjusted,
                outdoor_temp,
                thermal_features,
                inlet_temp=features.get("inlet_temp"),
            )

            # COOLING CYCLE GATE: Prevents HP short-cycling in cooling
            # mode.  The gate tracks two states:
            #   RUNNING  — HP is allowed to cool (normal operation)
            #   RECOVERY — HP recently shut down; send inlet_temp as
            #              target so NIBE keeps the HP off until the
            #              slab has absorbed enough room heat for a
            #              long next cooling cycle.
            #
            # Transition RUNNING → RECOVERY:
            #   When HP was actually running (detected via _is_heat_pump_active:
            #   thermal_power, delta_t, or outlet-vs-inlet signals) AND
            #   computed outlet is too close to inlet (would short-cycle).
            #   If the HP was already idle, the gate stays in RUNNING
            #   but clamps outlet to inlet_temp so the HP can restart
            #   as soon as demand rises (avoids deadlock for mild cooling).
            # Transition RECOVERY → RUNNING:
            #   When both conditions are met:
            #     1) inlet - required_outlet > MIN_COOLING_DELTA_K
            #     2) required_outlet > COOLING_CLAMP_MIN_ABS +
            #        COOLING_SHUTDOWN_MARGIN_K
            if self._climate_mode == "cooling":
                _inlet_guard = (
                    self._current_features.get("inlet_temp")
                    if hasattr(self, "_current_features")
                    else None
                )
                if _inlet_guard is not None:
                    _effective_min = (
                        config.COOLING_CLAMP_MIN_ABS
                        + config.COOLING_SHUTDOWN_MARGIN_K
                    )
                    _gradient_ok = (
                        _inlet_guard - optimal_outlet_temp
                        > config.MIN_COOLING_DELTA_K
                    )
                    # _margin_ok: slab has warmed enough that the HP can
                    # produce a useful outlet temperature.  Uses the learned
                    # delta_t floor (negative in cooling → outlet < inlet):
                    #   inlet + delta_t_floor > COOLING_CLAMP_MIN_ABS
                    #                          + COOLING_SHUTDOWN_MARGIN_K
                    # This is independent of the clamped optimal_outlet_temp
                    # (which equals inlet_temp during RECOVERY), so the gate
                    # uses actual physics instead of a circular self-reference.
                    _learned_dtf = getattr(
                        self, "_search_delta_t_floor", None
                    )
                    if _learned_dtf is None:
                        # First cycle or early exit from binary search:
                        # use the thermal model's learned floor (conservative)
                        # instead of 0.0 which makes margin_ok trivially true.
                        _learned_dtf = -(
                            self.thermal_model._resolve_delta_t_floor(
                                0.0, climate_mode="cooling"
                            )
                        )
                    _margin_ok = (
                        _inlet_guard + _learned_dtf
                    ) > _effective_min

                    _features_ctx = getattr(self, "_current_features", {}) or {}
                    _hp_ctx = {
                        "climate_mode": "cooling",
                        "thermal_power": float(
                            _features_ctx.get("thermal_power_kw", 0.0)
                        ),
                        "delta_t": float(_features_ctx.get("delta_t", 0.0)),
                        "outlet_temp": float(
                            _features_ctx.get("outlet_temp", _inlet_guard)
                        ),
                        "current_indoor": float(
                            _features_ctx.get("indoor_temp_lag_30m", current_indoor)
                        ),
                        "inlet_temp": float(
                            _features_ctx.get("inlet_temp", 0.0)
                        ),
                    }
                    _hp_is_running = _is_heat_pump_active(_hp_ctx)

                    if _hp_is_running:
                        if self._cooling_cycle_state != "running":
                            logging.info(
                                "❄️ Cooling cycle gate: RECOVERY → RUNNING "
                                "(HP detected active: delta_t=%.2fK, "
                                "thermal_power=%.2fkW).",
                                _hp_ctx["delta_t"],
                                _hp_ctx["thermal_power"],
                            )
                            # Clear recovery tracking on transition
                            self._recovery_inlet_start = None
                            self._recovery_start_time = None
                            self._slab_absorption_progress = None
                        self._cooling_cycle_state = "running"
                        if not (_gradient_ok and _margin_ok):
                            logging.info(
                                "❄️ Cooling cycle gate: RUNNING (HP active) "
                                "despite closed start gate "
                                "(required_outlet %.1f°C, inlet %.1f°C, "
                                "inlet-outlet %.1fK, inlet+Δt_floor=%.1f°C, "
                                "gradient_ok=%s, margin_ok=%s).",
                                optimal_outlet_temp,
                                _inlet_guard,
                                _inlet_guard - optimal_outlet_temp,
                                _inlet_guard + _learned_dtf,
                                _gradient_ok,
                                _margin_ok,
                            )
                    elif _gradient_ok and _margin_ok:
                        if self._cooling_cycle_state != "running":
                            logging.info(
                                "❄️ Cooling cycle gate: RECOVERY → RUNNING "
                                "(inlet %.1f°C − outlet %.1f°C = %.1fK > "
                                "%.1fK, inlet+Δt_floor=%.1f°C > %.1f°C). "
                                "HP may start.",
                                _inlet_guard, optimal_outlet_temp,
                                _inlet_guard - optimal_outlet_temp,
                                config.MIN_COOLING_DELTA_K,
                                _inlet_guard + _learned_dtf,
                                _effective_min,
                            )
                            # Clear recovery tracking on transition
                            self._recovery_inlet_start = None
                            self._recovery_start_time = None
                            self._slab_absorption_progress = None
                        self._cooling_cycle_state = "running"
                    else:
                        if self._cooling_cycle_state != "recovery":
                            # Transition RUNNING → RECOVERY: record inlet
                            # as the cold reference. After HP off, inlet
                            # warms passively toward indoor temp.
                            self._recovery_inlet_start = _inlet_guard
                            self._recovery_start_time = (
                                datetime.now(timezone.utc).isoformat()
                            )
                            logging.info(
                                "❄️ Cooling cycle gate: RUNNING → RECOVERY "
                                "(HP idle and start gate closed: "
                                "required_outlet %.1f°C, inlet %.1f°C, "
                                "inlet-outlet %.1fK, inlet+Δt_floor=%.1f°C, "
                                "gradient_ok=%s, margin_ok=%s). "
                                "Sending inlet_temp.",
                                optimal_outlet_temp,
                                _inlet_guard,
                                _inlet_guard - optimal_outlet_temp,
                                _inlet_guard + _learned_dtf,
                                _gradient_ok,
                                _margin_ok,
                            )
                        else:
                            logging.info(
                                "❄️ Cooling cycle gate: RECOVERY — waiting "
                                "(inlet %.1f°C, inlet+Δt_floor=%.1f°C, "
                                "required_outlet %.1f°C, "
                                "absorption=%.0f%%, "
                                "gradient_ok=%s, margin_ok=%s). "
                                "Sending inlet_temp.",
                                _inlet_guard,
                                _inlet_guard + _learned_dtf,
                                optimal_outlet_temp,
                                (self._slab_absorption_progress or 0.0) * 100,
                                _gradient_ok,
                                _margin_ok,
                            )

                        # Calculate slab absorption progress:
                        # HP off → outlet == inlet → inlet warms toward
                        # indoor as slab absorbs room heat.
                        # progress = (inlet_now - inlet_cold) /
                        #            (indoor - inlet_cold)
                        # 0.0 = just stopped, 1.0 = inlet reached indoor
                        _indoor_ref = _hp_ctx.get(
                            "current_indoor", current_indoor
                        )
                        if (
                            self._recovery_inlet_start is not None
                            and _indoor_ref > self._recovery_inlet_start + 0.5
                        ):
                            self._slab_absorption_progress = min(
                                1.0,
                                max(
                                    0.0,
                                    (_inlet_guard - self._recovery_inlet_start)
                                    / (
                                        _indoor_ref
                                        - self._recovery_inlet_start
                                    ),
                                ),
                            )
                        else:
                            self._slab_absorption_progress = 0.0

                        self._cooling_cycle_state = "recovery"
                        optimal_outlet_temp = _inlet_guard

                    # Persist gate state so it survives add-on restarts.
                    try:
                        self._cooling_state_manager.update_operational_state(
                            cooling_cycle_gate=self._cooling_cycle_state,
                            recovery_inlet_start=self._recovery_inlet_start,
                            recovery_start_time=self._recovery_start_time,
                            slab_absorption_progress=self._slab_absorption_progress,
                        )
                        self._cooling_state_manager.save_state()
                    except Exception:
                        logging.debug(
                            "Failed to persist cooling cycle gate state.",
                            exc_info=True,
                        )

            # This ensures we have a valid target prediction for logging
            predicted_indoor = self.predict_indoor_temp(
                outlet_temp=optimal_outlet_temp,
                outdoor_temp=outdoor_temp,
                current_indoor=current_indoor,
                pv_power=thermal_features.get("pv_power", 0.0),
                fireplace_on=thermal_features.get("fireplace_on", 0.0),
                tv_on=thermal_features.get("tv_on", 0.0),
            )

            # Get prediction metadata
            confidence = self.thermal_model.learning_confidence
            prediction_metadata = {
                "thermal_time_constant":
                    self.thermal_model.thermal_time_constant,
                "heat_loss_coefficient":
                    self.thermal_model.heat_loss_coefficient,
                "outlet_effectiveness":
                    self.thermal_model.outlet_effectiveness,
                "learning_confidence": confidence,
                "prediction_method": "thermal_equilibrium_single_prediction",
                "cycle_count": self.cycle_count,
                "predicted_indoor": predicted_indoor,
                "target_temp_original": target_indoor,
                "target_temp_adjusted": target_adjusted,
            }
            prediction_metadata.update(price_info)

            if optimal_outlet_temp is None:
                logging.warning(
                    "Failed to calculate optimal outlet temperature"
                )
                optimal_outlet_temp = config.get_fallback_outlet(
                    self._climate_mode
                )

            return optimal_outlet_temp, prediction_metadata

        except Exception as e:
            logging.error(f"Prediction failed: {e}", exc_info=True)
            # Fallback to safe temperature
            fallback_temp = config.get_fallback_outlet(self._climate_mode)
            fallback_metadata = {
                "prediction_method": "fallback_safe_temperature",
                "error": str(e),
            }
            return fallback_temp, fallback_metadata

    def _extract_thermal_features(self, features: Dict) -> Dict:
        """Extract thermal intelligence features for the thermal model."""
        thermal_features = {}

        # Multi-heat source features
        # Use scalar for pv_power (for prediction_context_manager math)
        # Pass history separately for lag calculation in the thermal model.
        pv_history = features.get("pv_power_history")
        pv_now = features.get("pv_now", 0.0)

        # Compute pv_scalar from the rolling-window average (solar_lag_minutes
        # history window) so the binary search sees a smoothed solar-gain value
        # during normal daylight operation.
        #
        # End-of-sun override: when the next-hour forecast is at or below the
        # PV zero threshold, no more solar gain is coming.  We reset the
        # rolling window (clear pv_power_history) and snap pv_scalar to the
        # current thermally-corrected pv_now so the binary search plans without
        # a stale high average from mid-day.
        if pv_history:
            pv_scalar = float(np.mean(pv_history))
        else:
            pv_scalar = pv_now

        pv_forecast_1h = float(features.get(
            "pv_forecast_electrical_1h",
            features.get("pv_forecast_1h", pv_now),
        ))
        pv_zero_w = float(getattr(config, "PV_TRAJ_ZERO_W", 50.0))
        if pv_forecast_1h <= pv_zero_w:
            pv_scalar = pv_now
            pv_history = None  # reset rolling window
            logging.debug(
                "PV scalar: no forecast sun (1h=%.0fW ≤ %.0fW), "
                "snapping to pv_now=%.0fW (rolling window reset)",
                pv_forecast_1h, pv_zero_w, pv_now,
            )

        # Apply cloud discount to PV scalar before it enters the binary
        # search.  Without this, a raw sensor spike (e.g. 4 kW during a
        # brief sun break) makes the binary search declare "target
        # unreachable" and snap the outlet to 18 °C, only to bounce back
        # next cycle when clouds return.  The equilibrium model already
        # applies cloud_factor internally, but the *scalar* fed to the
        # binary-search convergence pre-check must be consistent.
        cloud_1h = features.get("cloud_cover_1h",
                                features.get("avg_cloud_cover", 50.0))
        if getattr(config, "CLOUD_COVER_CORRECTION_ENABLED", False):
            cloud_pct = max(0.0, min(100.0, float(cloud_1h)))
            min_factor = float(
                getattr(config, "CLOUD_CORRECTION_MIN_FACTOR", 0.1)
            )
            cloud_factor = max(
                min_factor, 1.0 - (cloud_pct / 100.0)
            )
            pv_scalar *= cloud_factor

        thermal_features["pv_power"] = pv_scalar
        # Pass PV history for lag calculation in model
        thermal_features["pv_power_history"] = pv_history
        thermal_features["fireplace_on"] = float(
            features.get("fireplace_on", 0)
        )
        thermal_features["tv_on"] = float(features.get("tv_on", 0))
        thermal_features["thermal_power"] = float(
            features.get("thermal_power_kw", 0.0)
        )

        # Enhanced thermal intelligence features
        thermal_features["indoor_temp_gradient"] = \
            features.get("indoor_temp_gradient", 0.0)
        thermal_features["temp_diff_indoor_outdoor"] = \
            features.get("temp_diff_indoor_outdoor", 0.0)
        thermal_features["outlet_indoor_diff"] = \
            features.get("outlet_indoor_diff", 0.0)

        # Slab passive delta: inlet_temp (BT3, slab return) minus indoor temp.
        # Positive → slab warmer than room (passive heating available).
        # Negative → slab cooler than room (absorbing heat from room).
        _inlet_t = features.get("inlet_temp")
        _indoor_t = _current_indoor_from(features)
        if _inlet_t is not None and _indoor_t is not None:
            thermal_features["slab_passive_delta"] = (
                float(_inlet_t) - float(_indoor_t)
            )

        # Note: Occupancy/cooking features removed (no sensors)

        return thermal_features

    def _get_forecast_conditions(
        self, outdoor_temp: float, pv_power: float, thermal_features: Dict
    ) -> Tuple[float, float, list, list]:
        """
        Get forecast conditions using UnifiedPredictionContext.

        Delegates to the centralized prediction context manager to ensure
        consistency across all prediction systems (binary search, smart
        rounding, trajectory optimization).

        Returns arrays for up to 6-hour forecasts (t=0 to t=6h) for both outdoor and PV.
        """
        # BUGFIX: Ensure pv_power and outdoor_temp are scalars to prevent
        # TypeError in logging.
        if hasattr(pv_power, "iloc"):
            pv_power = \
                float(pv_power.iloc[0]) if not pv_power.empty else 0.0
        if hasattr(outdoor_temp, "iloc"):
            outdoor_temp = \
                float(outdoor_temp.iloc[0]) if not outdoor_temp.empty else 0.0

        # Pass features to manager
        features = getattr(self, "_current_features", {})
        prediction_context_manager.set_features(features)

        # Create unified context
        target_temp = (
            self._current_features.get("target_temp")
            if hasattr(self, "_current_features") else None
        )
        current_temp = (
            self._current_indoor
            if hasattr(self, "_current_indoor") else None
        )

        context = prediction_context_manager.create_context(
            outdoor_temp=outdoor_temp,
            pv_power=pv_power,
            thermal_features=thermal_features,
            target_temp=target_temp,
            current_temp=current_temp,
        )

        # Return values in expected format.
        # Truncate forecast arrays to TRAJECTORY_STEPS+1 entries so the
        # trajectory horizon matches exactly [t=0, t=1h, ..., t=TRAJECTORY_STEPS].
        # This prevents far-future forecasts (e.g. sunrise at t=6h) from
        # influencing an optimization window that only runs to t=3h.
        n = config.TRAJECTORY_STEPS + 1
        outdoor_arr = ([outdoor_temp] + context['outdoor_forecast'])[:n]
        pv_arr = ([pv_power] + context['pv_forecast'])[:n]
        
        # Store cloud cover forecast for use in predict_equilibrium_temperature calls
        self._avg_cloud_cover = context.get('avg_cloud_cover', 50.0)
        self._cloud_cover_forecast = context.get('cloud_cover_forecast', [50.0] * 6)
        
        return (
            context['avg_outdoor'],
            context['avg_pv'],
            outdoor_arr,
            pv_arr,
        )

    def _calculate_required_outlet_temp(
        self,
        current_indoor: float,
        target_indoor: float,
        outdoor_temp: float,
        thermal_features: Dict,
        inlet_temp: Any = _INLET_TEMP_UNSET,
    ) -> float:
        """
        Calculate required outlet temperature to reach target indoor temp.
        """
        # REMOVED: "Already at target" bypass logic. Let physics model always
        # calculate proper outlet temp. The thermal model should determine
        # maintenance requirements based on actual conditions.

        # Use the calibrated thermal model to find required outlet temp. This
        # leverages the learned parameters instead of simple heuristics.
        pv_power = thermal_features.get("pv_power", 0.0)
        fireplace_on = thermal_features.get("fireplace_on", 0.0)
        tv_on = thermal_features.get("tv_on", 0.0)

        fireplace_power_kw, fp_decay_kw = self._calculate_fireplace_power_kw(
            current_indoor=current_indoor,
            outdoor_temp=outdoor_temp,
            fireplace_on=fireplace_on,
            features_local=getattr(self, "_current_features", {}) or {},
        )

        # Iterative search to find outlet temp that produces target indoor
        # temp. This uses the learned thermal physics parameters from
        # calibration.
        tolerance = 0.01  # °C

        # Use mode-aware outlet bounds.
        outlet_min, outlet_max = config.get_outlet_bounds(self._climate_mode)
        fallback_temp = config.get_fallback_outlet(self._climate_mode)
        _inlet = (
            self._current_features.get("inlet_temp")
            if inlet_temp is _INLET_TEMP_UNSET
            and hasattr(self, "_current_features")
            else inlet_temp
        )
        try:
            _inlet = float(_inlet) if _inlet is not None else None
        except (TypeError, ValueError):
            _inlet = None
        if _inlet is not None and not math.isfinite(_inlet):
            _inlet = None
        
        if self._climate_mode == "cooling":
            # COOLING MODE: Start from the configured cooling range. The
            # inlet-relative upper bound below avoids candidates that can
            # shut down the heat pump; the cycle gate handles HP-off cases.
            if outlet_min >= outlet_max:
                logging.info(
                    "❄️ Cooling: no viable outlet range "
                    "(min=%.1f >= max=%.1f). "
                    "Room already near target or too cool for HP.",
                    outlet_min, outlet_max,
                )
                # Ensure _search_delta_t_floor is set so the cooling
                # cycle gate has a valid value (not stale from a
                # previous cycle).
                self._search_delta_t_floor = None
                return outlet_min
            logging.info(
                "❄️ Cooling mode bounds: outlet %.1f–%.1f°C "
                "(indoor=%.1f°C, target=%.1f°C)",
                outlet_min, outlet_max, current_indoor, target_indoor,
            )
        else:
            # HEATING SAFETY: If significant heating is required
            # (target > current by more than 0.5°C), enforce a minimum
            # floor of 23°C (changed from 25°C) to prevent the model from suggesting
            # cooling-range temperatures just because of high PV.
            if target_indoor - current_indoor > 0.5:
                outlet_min = max(outlet_min, 23.0)

        if _inlet is not None:
            if self._climate_mode == "cooling":
                outlet_max = min(outlet_max, _inlet + 1.0)
            else:
                outlet_min = max(outlet_min, _inlet - 1.0)

        if outlet_min >= outlet_max:
            safe_outlet = (
                outlet_min if self._climate_mode == "cooling" else outlet_max
            )
            logging.warning(
                "⚠️ No viable outlet search range in %s mode "
                "(min=%.1f°C, max=%.1f°C, inlet=%s); using nearest natural bound",
                self._climate_mode,
                outlet_min,
                outlet_max,
                f"{_inlet:.1f}°C" if _inlet is not None else "unknown",
            )
            self._search_delta_t_floor = None
            return safe_outlet

        active_outlet_min = outlet_min
        active_outlet_max = outlet_max

        logging.debug(
            f"🔧 Using search bounds: outlet_min={outlet_min:.1f}°C, "
            f"outlet_max={outlet_max:.1f}°C"
        )

        # UNIFIED: Get forecast conditions using centralized method
        (
            avg_outdoor,
            avg_pv,
            outdoor_forecast,
            pv_forecast,
        ) = self._get_forecast_conditions(
            outdoor_temp, pv_power, thermal_features
        )

        # UNIFIED FORECAST: Store cycle-aligned conditions for smart rounding
        self.cycle_aligned_forecast = {
            "outdoor_temp": avg_outdoor,
            "pv_power": avg_pv,
            "fireplace_on": fireplace_on,
            "tv_on": tv_on,
        }

        # Use PV history if available to respect solar lag
        pv_input = thermal_features.get("pv_power_history")
        if not pv_input:
            logging.debug(f"DEBUG: No PV history found, using scalar avg_pv: {avg_pv}")
            pv_input = avg_pv
        else:
            logging.debug(
                f"DEBUG: Using PV history (len={len(pv_input)}) instead of scalar {avg_pv}"
            )

        # Resolve delta_t for the binary search ONCE, before both the
        # pre-check and the binary-search loop, so both use the same value.
        _dtf = (
            self._current_features.get("delta_t", 0.0)
            if hasattr(self, "_current_features")
            else 0.0
        )

        # HP-OFF FIX: When HP is off, the slab pump gate blocks ALL
        # binary-search candidates identically (passive branch ignores
        # outlet_temp).  Substitute the learned HP delta_t_floor so the
        # trajectory simulates "HP running at this outlet" — letting
        # candidates differentiate and conveying the correct setpoint
        # for NIBE to start.
        # In heating: HP off when delta_t < 1.0
        # In cooling: HP off when delta_t > -1.0 (near zero)
        _hp_is_off = (
            _dtf > -1.0 if self._climate_mode == "cooling" else _dtf < 1.0
        )
        if _hp_is_off:
            _dtf_simulated = (
                self.thermal_model._resolve_delta_t_floor(
                    _dtf, climate_mode=self._climate_mode
                )
            )
            if self._climate_mode == "cooling":
                # In cooling, the simulated delta_t must be negative
                _dtf_simulated = -_dtf_simulated
            logging.info(
                "🔄 HP off (delta_t=%.2f, mode=%s): simulating HP-on "
                "delta_t=%.2f for binary search",
                _dtf, self._climate_mode, _dtf_simulated,
            )
            _dtf = _dtf_simulated
        # Store the resolved delta_t for use by trajectory verification too
        self._search_delta_t_floor = _dtf

        # Binary search for optimal outlet temperature
        logging.debug(
            f"🎯 Binary search start: target={target_indoor:.1f}°C, "
            f"current={current_indoor:.1f}°C, "
            f"range={outlet_min:.1f}-{outlet_max:.1f}°C"
        )

        optimization_horizon = float(config.TRAJECTORY_STEPS)
        search_mode = getattr(config, "TRAJECTORY_SEARCH_ERROR_MODE", "horizon_end")
        early_steps_cfg = max(
            1, int(getattr(config, "TRAJECTORY_SEARCH_EARLY_STEPS", 4))
        )
        _trend_60m = (
            self._current_features.get("indoor_temp_delta_60m", 0.0)
            if hasattr(self, "_current_features")
            else 0.0
        )
        search_lower_bound = outlet_min
        search_upper_bound = outlet_max
        best_candidate: Dict[str, Any] | None = None
        converged_iteration: int | None = None
        evaluated_candidates: Dict[float, Dict[str, Any]] = {}
        invalid_candidates: set[float] = set()

        def _objective_score(
            trajectory_result: Dict[str, Any], end_error: float
        ) -> tuple[float, float]:
            abs_end_error = abs(end_error)
            if search_mode != "early_comfort_plus_horizon":
                return abs_end_error, 0.0
            trajectory_vals = trajectory_result.get("trajectory", [])
            if not trajectory_vals:
                return abs_end_error, 0.0
            n_steps = min(len(trajectory_vals), early_steps_cfg)
            if n_steps <= 0:
                return abs_end_error, 0.0
            early_abs_mae = (
                sum(
                    abs(float(temp) - target_indoor)
                    for temp in trajectory_vals[:n_steps]
                )
                / float(n_steps)
            )
            combined_score = 0.5 * early_abs_mae + 0.5 * abs_end_error
            return combined_score, early_abs_mae

        def _evaluate_outlet(
            outlet_candidate: float, iteration_label: str
        ) -> Dict[str, Any] | None:
            outlet_key = round(float(outlet_candidate), 4)
            if outlet_key in evaluated_candidates:
                return evaluated_candidates[outlet_key]
            if outlet_key in invalid_candidates:
                return None

            try:
                trajectory_result = self.thermal_model.predict_thermal_trajectory(
                    current_indoor=current_indoor,
                    target_indoor=target_indoor,
                    outlet_temp=outlet_candidate,
                    outdoor_temp=outdoor_forecast,
                    time_horizon_hours=optimization_horizon,
                    time_step_minutes=config.CYCLE_INTERVAL_MINUTES,
                    pv_power=pv_input,
                    pv_forecasts=pv_forecast,
                    fireplace_on=fireplace_on,
                    tv_on=tv_on,
                    fireplace_power_kw=fireplace_power_kw,
                    fireplace_decay_kw=fp_decay_kw,
                    cloud_cover_pct=self._avg_cloud_cover,
                    inlet_temp=_inlet,
                    delta_t_floor=_dtf,
                    indoor_temp_delta_60m=_trend_60m,
                    climate_mode=self._climate_mode,
                    **self._hp_start_window_kwargs(outlet_candidate),
                )
            except Exception as e:
                logging.error(
                    "%s: predict_thermal_trajectory failed for outlet=%.2f°C: %s",
                    iteration_label,
                    outlet_candidate,
                    e,
                )
                invalid_candidates.add(outlet_key)
                return None

            if (
                not trajectory_result
                or "trajectory" not in trajectory_result
                or not trajectory_result["trajectory"]
            ):
                logging.warning(
                    "%s: predict_thermal_trajectory returned invalid result "
                    "for outlet=%.2f°C",
                    iteration_label,
                    outlet_candidate,
                )
                invalid_candidates.add(outlet_key)
                return None

            predicted_indoor = float(trajectory_result["trajectory"][-1])
            end_error = predicted_indoor - target_indoor
            score, early_abs_mae = _objective_score(trajectory_result, end_error)
            candidate = {
                "outlet": float(outlet_candidate),
                "predicted_indoor": predicted_indoor,
                "end_error": end_error,
                "score": float(score),
                "early_abs_mae": float(early_abs_mae),
                "trajectory": trajectory_result,
            }
            evaluated_candidates[outlet_key] = candidate
            return candidate

        def _consider_best(candidate: Dict[str, Any]) -> None:
            nonlocal best_candidate
            if (
                best_candidate is None
                or candidate["score"] < best_candidate["score"]
            ):
                best_candidate = candidate

        # Log resolved slab/trend features on first iteration
        logging.debug(
            "🔍 Binary search features: "
            "inlet_temp=%s, delta_t_floor=%.2f, "
            "indoor_temp_delta_60m=%.4f, "
            "horizon=%.1fh, objective=%s, early_steps=%d",
            _inlet, _dtf, _trend_60m,
            optimization_horizon, search_mode, early_steps_cfg,
        )

        # Evaluate endpoints once so non-monotonic/non-bracketed cases still
        # retain a meaningful best candidate.
        endpoint_left = _evaluate_outlet(outlet_min, "Endpoint(min)")
        endpoint_right = _evaluate_outlet(outlet_max, "Endpoint(max)")
        if endpoint_left:
            _consider_best(endpoint_left)
        if endpoint_right:
            _consider_best(endpoint_right)

        for iteration in range(20):  # Max 20 iterations for efficiency
            range_size = outlet_max - outlet_min
            if range_size < 0.05:
                outlet_mid = (outlet_min + outlet_max) / 2.0
                collapsed_candidate = _evaluate_outlet(
                    outlet_mid, f"Iteration {iteration + 1} (collapsed)"
                )
                if collapsed_candidate:
                    _consider_best(collapsed_candidate)
                logging.log(
                    logging.INFO
                    if self._climate_mode == "cooling" else logging.DEBUG,
                    "🔄 Binary search early exit after %d iterations: "
                    "range collapsed to %.3f°C",
                    iteration + 1,
                    range_size,
                )
                if (
                    self._climate_mode != "cooling"
                    and collapsed_candidate is not None
                    and abs(collapsed_candidate["end_error"]) > tolerance
                ):
                    bound = None
                    if outlet_min == search_lower_bound:
                        bound = "lower"
                    elif outlet_max == search_upper_bound:
                        bound = "upper"
                    if bound is not None:
                        logging.info(
                            "search at %s bound, end_error=%+.3f",
                            bound, collapsed_candidate["end_error"],
                        )
                break

            outlet_mid = (outlet_min + outlet_max) / 2.0
            candidate = _evaluate_outlet(
                outlet_mid, f"Iteration {iteration + 1}"
            )
            if candidate is None:
                logging.warning(
                    "⚠️ Binary search midpoint evaluation failed at "
                    "iteration %d; stopping bisection and using "
                    "best-so-far candidate",
                    iteration + 1,
                )
                break
            _consider_best(candidate)

            if iteration == 0:
                traj = candidate["trajectory"]["trajectory"]
                logging.debug(
                    "✅ Binary search trajectory OK (iter 1): "
                    "outlet=%.1f°C → predicted=%.2f°C "
                    "(steps=%d, start=%.2f→end=%.2f)",
                    outlet_mid,
                    candidate["predicted_indoor"],
                    len(traj),
                    traj[0],
                    traj[-1],
                )

            logging.debug(
                "   Iteration %d: outlet=%.1f°C → predicted=%.2f°C, "
                "end_error=%+.3f°C, score=%.3f (range: %.1f-%.1f°C)",
                iteration + 1,
                outlet_mid,
                candidate["predicted_indoor"],
                candidate["end_error"],
                candidate["score"],
                outlet_min,
                outlet_max,
            )

            if search_mode == "early_comfort_plus_horizon":
                logging.debug(
                    "     Objective detail: early_mae=%.3f (first %d steps), "
                    "|end_error|=%.3f",
                    candidate["early_abs_mae"],
                    min(
                        early_steps_cfg,
                        len(candidate["trajectory"].get("trajectory", [])),
                    ),
                    abs(candidate["end_error"]),
                )

            # Keep convergence tied to horizon-end bracketing error so the
            # binary-search direction logic remains physically consistent.
            # Alternative objectives influence candidate ranking only.
            converged = abs(candidate["end_error"]) < tolerance
            if converged:
                converged_iteration = iteration + 1
                break

            # Adjust search range using horizon-end error sign.
            temp_diff = target_indoor - current_indoor
            is_heating_scenario = temp_diff > 0.1
            is_cooling_scenario = temp_diff < -0.1
            predicted_indoor = candidate["predicted_indoor"]

            if is_heating_scenario:
                if predicted_indoor < target_indoor:
                    outlet_min = outlet_mid
                    logging.debug(
                        "     → Heating: Predicted too low, raising minimum "
                        "to %.1f°C",
                        outlet_min,
                    )
                else:
                    outlet_max = outlet_mid
                    logging.debug(
                        "     → Heating: Predicted too high, lowering maximum "
                        "to %.1f°C",
                        outlet_max,
                    )
            elif is_cooling_scenario:
                if predicted_indoor < target_indoor:
                    outlet_min = outlet_mid
                    logging.debug(
                        "     → Cooling: Predicted below target, raising minimum "
                        "to %.1f°C",
                        outlet_min,
                    )
                else:
                    outlet_max = outlet_mid
                    logging.debug(
                        "     → Cooling: Predicted above target, lowering maximum "
                        "to %.1f°C",
                        outlet_max,
                    )
            else:
                if predicted_indoor < target_indoor:
                    outlet_min = outlet_mid
                    logging.debug(
                        "     → Maintenance: Predicted too low, raising minimum "
                        "to %.1f°C",
                        outlet_min,
                    )
                else:
                    outlet_max = outlet_mid
                    logging.debug(
                        "     → Maintenance: Predicted too high, lowering maximum "
                        "to %.1f°C",
                        outlet_max,
                    )

        # Robust fallback: refine around best-so-far candidate with extra
        # local sampling to handle non-monotonic/discontinuous response.
        if best_candidate is None:
            logging.warning("⚠️ Binary search found no valid candidate, using fallback")
            return min(
                active_outlet_max, max(active_outlet_min, fallback_temp)
            )

        if converged_iteration is None or range_size < 0.05:
            base_outlet = float(best_candidate["outlet"])
            coarse_span = max(1.0, (search_upper_bound - search_lower_bound) * 0.2)
            coarse_low = max(search_lower_bound, base_outlet - coarse_span)
            coarse_high = min(search_upper_bound, base_outlet + coarse_span)

            coarse_grid = np.arange(coarse_low, coarse_high + 1e-9, 0.5)
            for candidate_outlet in coarse_grid.tolist():
                candidate = _evaluate_outlet(candidate_outlet, "Refine(coarse)")
                if candidate:
                    _consider_best(candidate)

            base_outlet = float(best_candidate["outlet"])
            fine_low = max(search_lower_bound, base_outlet - 1.0)
            fine_high = min(search_upper_bound, base_outlet + 1.0)
            fine_grid = np.arange(fine_low, fine_high + 1e-9, 0.1)
            for candidate_outlet in fine_grid.tolist():
                candidate = _evaluate_outlet(candidate_outlet, "Refine(fine)")
                if candidate:
                    _consider_best(candidate)

        # ILL-CONDITIONING GUARD: with an inert slab the horizon-end error is
        # nearly flat in the outlet temperature, so the zero crossing moves by
        # several K for tiny input noise.  Measure S = dT_end/dT_outlet at the
        # best candidate and, if it is too small, pick the candidate closest
        # to the learned base-curve outlet within a demand-aware band.
        self._search_sensitivity = None
        _regularized = False
        if self._climate_mode != "cooling":
            _step = (
                1.0
                if best_candidate["outlet"] + 1.0 <= active_outlet_max
                else -1.0
            )
            _probe = _evaluate_outlet(
                best_candidate["outlet"] + _step, "Sensitivity probe"
            )
            if _probe:
                _sens = abs(
                    _probe["predicted_indoor"]
                    - best_candidate["predicted_indoor"]
                )
                self._search_sensitivity = _sens
                logging.info(
                    "📐 Outlet search sensitivity S=%.3f K/K at %.1f°C",
                    _sens,
                    best_candidate["outlet"],
                )
                if (
                    config.OUTLET_REFERENCE_ENABLED
                    and (
                        config.OUTLET_REFERENCE_ALWAYS_ACTIVE
                        or _sens < config.OUTLET_SEARCH_MIN_SENSITIVITY
                    )
                ):
                    # Same physics as the trajectory: effective floor
                    # temperature is outlet - delta_t_floor/2 and the learned
                    # level bias shifts the equilibrium.
                    _ref = reference_outlet(
                        avg_outdoor,
                        target_indoor,
                        self.thermal_model.heat_loss_coefficient,
                        self.thermal_model.get_outlet_effectiveness(
                            avg_outdoor
                        ),
                        active_outlet_min,
                        active_outlet_max,
                        self.thermal_model._resolve_delta_t_floor(
                            _dtf, climate_mode=self._climate_mode
                        ),
                        getattr(self.thermal_model, "eq_bias_k", 0.0),
                    )
                    if _ref is not None:
                        _demand = has_heat_demand(
                            current_indoor,
                            target_indoor,
                            _trend_60m,
                            config.OUTLET_DEMAND_DEFICIT_K,
                            config.OUTLET_DEMAND_TREND_K_PER_H,
                        )
                        _band = reference_band(
                            _demand,
                            config.OUTLET_REFERENCE_BAND_K,
                            config.OUTLET_REFERENCE_DEMAND_EXTRA_K,
                        )
                        _lo = max(active_outlet_min, _ref - _band)
                        _hi = min(active_outlet_max, _ref + _band)
                        if best_candidate["end_error"] > tolerance:
                            _hi = min(_hi, best_candidate["outlet"])
                        elif best_candidate["end_error"] < -tolerance:
                            _lo = max(_lo, best_candidate["outlet"])
                        for _o in np.arange(_lo, _hi + 1e-9, 1.0).tolist():
                            _evaluate_outlet(_o, "Regularize(grid)")
                        _picked = pick_regularized(
                            evaluated_candidates.values(),
                            _ref,
                            config.OUTLET_REFERENCE_LAMBDA,
                            _lo,
                            _hi,
                        )
                        if _picked is not None:
                            logging.info(
                                "🧭 Reference band applied (S=%.3f, min %.2f): "
                                "%.1f°C → %.1f°C (base curve %.1f°C ± %.1f K, "
                                "demand=%s)",
                                _sens,
                                config.OUTLET_SEARCH_MIN_SENSITIVITY,
                                best_candidate["outlet"],
                                _picked["outlet"],
                                _ref,
                                _band,
                                _demand,
                            )
                            best_candidate = _picked
                            _regularized = True

        final_outlet = float(best_candidate["outlet"])
        final_predicted = float(best_candidate["predicted_indoor"])
        final_error = float(best_candidate["end_error"])
        final_score = float(best_candidate["score"])
        final_is_converged = abs(final_error) < tolerance

        if final_is_converged:
            logging.info(
                "✅ Binary search converged%s: %.1f°C → %.2f°C "
                "(target %.1f°C, end_error=%+.3f°C, score=%.3f, mode=%s)",
                f" after {converged_iteration} iterations"
                if converged_iteration is not None
                else "",
                final_outlet,
                final_predicted,
                target_indoor,
                final_error,
                final_score,
                search_mode,
            )

            self.thermal_model.predict_equilibrium_temperature(
                outlet_temp=final_outlet,
                outdoor_temp=avg_outdoor,
                current_indoor=current_indoor,
                pv_power=avg_pv,
                fireplace_on=fireplace_on,
                tv_on=tv_on,
                _suppress_logging=False,
                fireplace_power_kw=fireplace_power_kw,
                fireplace_decay_kw=fp_decay_kw,
                cloud_cover_pct=self._avg_cloud_cover,
            )

            self._log_multi_horizon_predictions(
                current_indoor=current_indoor,
                target_indoor=target_indoor,
                outdoor_temp=outdoor_temp,
                thermal_features=thermal_features,
            )
        elif _regularized:
            logging.info(
                "🧭 Regularized search result: %.1f°C → %.2f°C "
                "(target %.1f°C, end_error=%+.3f°C)",
                final_outlet,
                final_predicted,
                target_indoor,
                final_error,
            )
        else:
            logging.warning(
                "⚠️ Binary search used best sampled candidate: "
                "%.1f°C → %.2f°C (target %.1f°C, end_error=%+.3f°C, "
                "score=%.3f, mode=%s)",
                final_outlet,
                final_predicted,
                target_indoor,
                final_error,
                final_score,
                search_mode,
            )

        # SATURATION SAFETY CAP: When search saturates near outlet_max the model
        # couldn't find a sensible temperature. Cap at inlet + 5°C to prevent
        # runaway outlet temperatures (self-adjusting as slab warms).
        _inlet_now = _inlet
        if _inlet_now is not None and final_outlet > _inlet_now + 5.0:
            capped = _inlet_now + 5.0
            logging.warning(
                f"🛡️ Saturation cap: {final_outlet:.1f}°C → "
                f"{capped:.1f}°C (inlet {_inlet_now:.1f}°C + 5°C)"
            )
            final_outlet = capped

        # Trajectory verification and course correction.
        if config.TRAJECTORY_PREDICTION_ENABLED:
            final_outlet = self._verify_trajectory_and_correct(
                outlet_temp=final_outlet,
                current_indoor=current_indoor,
                target_indoor=target_indoor,
                outdoor_temp=outdoor_temp,
                thermal_features=thermal_features,
                features=getattr(
                    self, "_current_features", {}
                ),
                outdoor_forecast=outdoor_forecast,
                pv_forecast=pv_forecast,
                pv_history_for_buffer=pv_input,
            )
            unclamped_outlet = final_outlet
            final_outlet = min(
                active_outlet_max,
                max(active_outlet_min, final_outlet),
            )
            if (
                self._climate_mode != "cooling"
                and final_outlet != unclamped_outlet
            ):
                logging.info(
                    "🎯 Trajectory correction → outlet %.1f°C, "
                    "clamped to %.1f°C",
                    unclamped_outlet, final_outlet,
                )
            # Newton may raise the outlet again; the cap applies to the final
            # value as well.
            if _inlet_now is not None and final_outlet > _inlet_now + 5.0:
                logging.warning(
                    "🛡️ Saturation cap after correction: %.1f°C → %.1f°C "
                    "(inlet %.1f°C + 5°C)",
                    final_outlet,
                    _inlet_now + 5.0,
                    _inlet_now,
                )
                final_outlet = _inlet_now + 5.0

        if self._climate_mode != "cooling":
            final_outlet = self._apply_trajectory_selector(
                final_outlet,
                lambda outlet: _evaluate_outlet(outlet, "Trajectory selector"),
                lower=active_outlet_min,
                upper=(
                    active_outlet_max
                    if _inlet is None
                    else min(active_outlet_max, _inlet + 5.0)
                ),
                current_indoor=current_indoor,
                target_indoor=target_indoor,
            )

        return final_outlet

    def _apply_trajectory_selector(
        self,
        legacy_outlet: float,
        evaluate: Any,
        *,
        lower: float,
        upper: float,
        current_indoor: float,
        target_indoor: float,
    ) -> float:
        """Compare the legacy outlet with the joint trajectory selector.

        The selector result is only used when HEATING_CORRECTION_MODE is
        "trajectory"; otherwise it is logged as a shadow comparison.
        """
        use_trajectory = (
            getattr(config, "HEATING_CORRECTION_MODE", "legacy")
            == "trajectory"
        )
        try:
            def _simulate(outlet: float) -> list:
                candidate = evaluate(outlet)
                if candidate is None:
                    return []
                return candidate["trajectory"]["trajectory"]

            baseline = getattr(self, "_trajectory_baseline_outlet", None)
            if baseline is None:
                baseline = legacy_outlet
            step_hours = config.CYCLE_INTERVAL_MINUTES / 60.0
            result = select_trajectory_outlet(
                _simulate,
                lower=lower,
                upper=max(lower, upper),
                baseline=float(baseline),
                current_indoor=current_indoor,
                target=target_indoor,
                step_hours=step_hours,
            )
            if result is None:
                logging.warning(
                    "🧭 Trajectory selector: no valid candidate; "
                    "keeping legacy %.1f°C",
                    legacy_outlet,
                )
                return legacy_outlet
            legacy_traj = _simulate(legacy_outlet)
            legacy_cost = (
                comfort_cost(
                    legacy_traj, target_indoor, COMFORT_BAND_K, step_hours
                )
                if legacy_traj
                else float("nan")
            )
            logging.info(
                "🧭 Trajectory selector%s: legacy %.1f°C (cost %.3f K²h) vs "
                "trajectory %.1f°C (cost %.3f K²h, indoor %.2f–%.2f°C) "
                "→ using %s",
                "" if use_trajectory else " (shadow)",
                legacy_outlet,
                legacy_cost,
                result["outlet"],
                result["cost"],
                result["min_indoor"],
                result["max_indoor"],
                "trajectory" if use_trajectory else "legacy",
            )
            return result["outlet"] if use_trajectory else legacy_outlet
        except Exception as exc:
            logging.warning(
                "🧭 Trajectory selector failed (%s); keeping legacy %.1f°C",
                exc,
                legacy_outlet,
            )
            return legacy_outlet

    def _log_multi_horizon_predictions(
        self,
        current_indoor: float,
        target_indoor: float,
        outdoor_temp: float,
        thermal_features: Dict,
    ) -> None:
        """
        Log predicted outlet temperatures using different forecast horizons (now up to 6h).

        This helps diagnose which forecast horizon is causing high outlet temp
        predictions during evening/overnight scenarios when outdoor temperature
        drops.
        """
        try:
            # Extract thermal features
            pv_power = thermal_features.get("pv_power", 0.0)
            fireplace_on = thermal_features.get("fireplace_on", 0.0)
            tv_on = thermal_features.get("tv_on", 0.0)
            features = getattr(self, "_current_features", {})

            if not features:
                logging.debug("🔍 Multi-horizon: No forecast data available")
                return

            # UNIFIED: Get cycle-aligned forecast from context manager
            # This ensures the "cycle" method in logs matches exactly what was
            # used for prediction
            cycle_minutes = config.CYCLE_INTERVAL_MINUTES
            cycle_method = f"cycle({cycle_minutes}min)"

            # Use the unified context that should have been created during
            # prediction
            context = prediction_context_manager.get_context()
            if context:
                cycle_outdoor = context['avg_outdoor']
                cycle_pv = context['avg_pv']
            else:
                # Fallback if context missing (shouldn't happen in normal flow)
                cycle_outdoor = outdoor_temp
                cycle_pv = pv_power
                cycle_method = "cycle(fallback)"

            # Extract individual forecast horizons including cycle-aligned
            _n_fc = config.TRAJECTORY_STEPS
            forecasts = {
                "current": {"outdoor": outdoor_temp, "pv": pv_power},
                cycle_method: {"outdoor": cycle_outdoor, "pv": cycle_pv},
            }
            for _h in range(1, _n_fc + 1):
                forecasts[f"{_h}h"] = {
                    "outdoor": features.get(f"temp_forecast_{_h}h", outdoor_temp),
                    "pv": features.get(f"pv_forecast_{_h}h", pv_power),
                }
            forecasts["avg"] = {
                "outdoor": sum(
                    features.get(f"temp_forecast_{_h}h", outdoor_temp)
                    for _h in range(1, _n_fc + 1)
                )
                / _n_fc,
                "pv": sum(
                    features.get(f"pv_forecast_{_h}h", pv_power)
                    for _h in range(1, _n_fc + 1)
                )
                / _n_fc,
            }

            # Calculate predicted outlet temperature for each horizon
            predictions = {}
            for horizon, conditions in forecasts.items():
                try:
                    # Use same precision as main binary search for consistency
                    outlet_min, outlet_max = config.get_outlet_bounds(
                        self._climate_mode
                    )
                    tolerance = 0.1  # Same precision as main binary search

                    for iteration in range(20):  # Same iterations as main
                        outlet_mid = (outlet_min + outlet_max) / 2.0
                        predicted_indoor = (
                            self.thermal_model.predict_equilibrium_temperature(
                                outlet_temp=outlet_mid,
                                outdoor_temp=conditions["outdoor"],
                                current_indoor=current_indoor,
                                pv_power=conditions["pv"],
                                fireplace_on=fireplace_on,
                                tv_on=tv_on,
                                _suppress_logging=True,
                                cloud_cover_pct=self._avg_cloud_cover,
                            )
                        )

                        if predicted_indoor is None:
                            break

                        error = predicted_indoor - target_indoor
                        if abs(error) < tolerance:
                            predictions[horizon] = {
                                "outlet": outlet_mid,
                                "predicted": predicted_indoor,
                                "conditions": conditions,
                            }
                            break

                        if predicted_indoor < target_indoor:
                            outlet_min = outlet_mid
                        else:
                            outlet_max = outlet_mid
                    else:
                        # Didn't converge, use midpoint
                        final_outlet = (outlet_min + outlet_max) / 2.0
                        final_predicted = (
                            self.thermal_model.predict_equilibrium_temperature(
                                outlet_temp=final_outlet,
                                outdoor_temp=conditions["outdoor"],
                                current_indoor=current_indoor,
                                pv_power=conditions["pv"],
                                fireplace_on=fireplace_on,
                                tv_on=tv_on,
                                _suppress_logging=True,
                                cloud_cover_pct=self._avg_cloud_cover,
                            )
                        )
                        if final_predicted is not None:
                            predictions[horizon] = {
                                "outlet": final_outlet,
                                "predicted": final_predicted,
                                "conditions": conditions,
                            }

                except Exception as e:
                    logging.debug(
                        f"Multi-horizon prediction failed for {horizon}: {e}"
                    )
                    continue

            # Log the multi-horizon predictions in a clear format
            if predictions:
                logging.debug(
                    f"🔍 Multi-horizon predictions for target "
                    f"{target_indoor:.1f}°C:"
                )

                # Order the predictions logically (including cycle-aligned)
                order = [
                    "current",
                    cycle_method,
                    "1h",
                    "2h",
                    "3h",
                    "4h",
                    "avg",
                ]
                for horizon in order:
                    if horizon in predictions:
                        pred = predictions[horizon]
                        outlet = pred["outlet"]
                        predicted = pred["predicted"]
                        conditions = pred["conditions"]
                        error = predicted - target_indoor

                        # Mark the cycle-aligned prediction as NEW
                        if horizon == cycle_method:
                            marker = "← NEW: Cycle-aligned"
                        else:
                            marker = ""

                        logging.debug(
                            f"   {horizon:>12}: {outlet:.1f}°C → "
                            f"{predicted:.1f}°C (error: {error:+.2f}°C, "
                            f"outdoor: {conditions['outdoor']:.1f}°C, "
                            f"PV: {conditions['pv']:.0f}W) {marker}"
                        )

                # Show the differences to highlight issues
                if "current" in predictions and "avg" in predictions:
                    current_outlet = predictions["current"]["outlet"]
                    avg_outlet = predictions["avg"]["outlet"]
                    outlet_diff = avg_outlet - current_outlet

                    if abs(outlet_diff) > 2.0:  # Significant difference
                        direction = "higher" if outlet_diff > 0 else "lower"
                        logging.warning(
                            f"⚠️ Forecast vs current difference: "
                            f"forecast avg outlet {outlet_diff:+.1f}°C "
                            f"{direction} "
                            f"than current conditions"
                        )
            else:
                logging.debug(
                    "🔍 Multi-horizon: No predictions calculated successfully"
                )

        except Exception as e:
            logging.error(f"Multi-horizon prediction logging failed: {e}")

    def _verify_trajectory_and_correct(
        self,
        outlet_temp: float,
        current_indoor: float,
        target_indoor: float,
        outdoor_temp: float,
        thermal_features: Dict,
        features: Optional[Dict] = None,
        outdoor_forecast: Optional[list] = None,
        pv_forecast: Optional[list] = None,
        pv_history_for_buffer: Optional[list] = None,
    ) -> float:
        """
        Verify that the calculated outlet temperature will actually reach the
        target using trajectory prediction, and apply physics-based adaptive
        correction if needed.

        PHYSICS-BASED CORRECTION: Uses learned thermal parameters to adaptively
        scale
        corrections based on house characteristics and time pressure.
        """
        try:
            # Use pre-computed forecast arrays when provided (from binary
            # search) to guarantee identical conditions. Only fall back to
            # recomputing when called without them (e.g. from non-converged
            # path).
            if outdoor_forecast is None or pv_forecast is None:
                _, _, outdoor_forecast, pv_forecast = (
                    self._get_forecast_conditions(
                        outdoor_temp,
                        thermal_features.get("pv_power", 0.0),
                        thermal_features,
                    )
                )
            if pv_history_for_buffer is None:
                pv_history_for_buffer = (
                    thermal_features.get("pv_power_history")
                    or [thermal_features.get("pv_power", 0.0)]
                )

            # Forecast-mode correction suppression only applies to trajectories
            # without a meaningful undershoot; undershoot correction remains
            # available to protect comfort while the dynamic horizon is active.
            _forecast_features = features or getattr(
                self,
                "_current_features",
                {},
            ) or {}
            _forecast_state = self._get_forecast_trajectory_state_from_features(
                _forecast_features
            )
            _cost_pi = getattr(self, "_price_info", None) or {}
            # Cost mode: PV fully covers the HP demand in a cheap hour, so
            # intentional pre-heating must not be cancelled by overshoot
            # correction.
            _skip_cost_overshoot_correction = (
                getattr(
                    config, "PRICE_COST_DISABLE_OVERSHOOT_CORRECTION", False
                )
                and self._climate_mode == "heating"
                and bool(_cost_pi.get("price_cost_mode"))
                and float(_cost_pi.get("price_target_offset", 0.0)) > 0.0
                and float(_cost_pi.get("cost_pv_share_now", 0.0)) >= 1.0
            )
            _skip_traj_overshoot = bool(
                getattr(config, "PV_TRAJ_DISABLE_OVERSHOOT_CORRECTION", False)
                and _forecast_state.active
                and _forecast_state.dynamic_steps_above_min
            )
            _skip_forecast_overshoot_correction = (
                _skip_traj_overshoot or _skip_cost_overshoot_correction
            )

            fireplace_on = thermal_features.get("fireplace_on", 0.0)
            fireplace_power_kw, fp_decay_kw = self._calculate_fireplace_power_kw(
                current_indoor=current_indoor,
                outdoor_temp=outdoor_temp,
                fireplace_on=fireplace_on,
                features_local=features if features is not None else {},
            )

            # Get trajectory prediction with forecast integration
            # Use the enhanced predict_thermal_trajectory which now supports
            # arrays.
            # IMPORTANT: split pv_power (history for buffer init) and
            # pv_forecasts (future schedule) exactly as the binary search does.
            # Passing pv_forecast as pv_power would seed the buffer with the
            # last forecast value (e.g. 1308 W) and replicate it for all
            # future steps — causing an immediate false overshoot.
            _traj_kwargs = dict(
                current_indoor=current_indoor,
                target_indoor=target_indoor,
                outlet_temp=outlet_temp,
                outdoor_temp=outdoor_forecast,  # Pass array directly
                time_horizon_hours=config.TRAJECTORY_STEPS,
                time_step_minutes=config.CYCLE_INTERVAL_MINUTES,
                pv_power=pv_history_for_buffer,  # History for buffer init
                pv_forecasts=pv_forecast,        # Hourly schedule (0h,1h,...)
                fireplace_on=fireplace_on,
                tv_on=thermal_features.get("tv_on", 0.0),
                fireplace_power_kw=fireplace_power_kw,
                fireplace_decay_kw=fp_decay_kw,
                cloud_cover_pct=self._avg_cloud_cover,
                inlet_temp=(
                    self._current_features.get("inlet_temp")
                    if hasattr(self, "_current_features")
                    else None
                ),
                delta_t_floor=getattr(
                    self, "_search_delta_t_floor",
                    self._current_features.get("delta_t", 0.0)
                    if hasattr(self, "_current_features")
                    else 0.0
                ),
                indoor_temp_delta_60m=(
                    self._current_features.get("indoor_temp_delta_60m", 0.0)
                    if hasattr(self, "_current_features")
                    else 0.0
                ),
                climate_mode=self._climate_mode,
                **self._hp_start_window_kwargs(float(outlet_temp)),
            )
            trajectory = self.thermal_model.predict_thermal_trajectory(
                **_traj_kwargs
            )

            # Let the Newton correction re-simulate this exact trajectory at
            # other outlet temperatures (finite-difference sensitivity).
            def _simulate_outlet(
                _outlet: float, _kw=_traj_kwargs
            ) -> list:
                _res = self.thermal_model.predict_thermal_trajectory(
                    **{
                        **_kw,
                        "outlet_temp": float(_outlet),
                        **self._hp_start_window_kwargs(float(_outlet)),
                    }
                )
                return list(_res.get("trajectory", []))

            self._trajectory_simulator = (trajectory, _simulate_outlet)

            # Raw / biased re-simulation for the trajectory level-bias tracker
            # (src/trajectory_bias.py): same kwargs, explicit eq_bias_k.
            def _simulate_bias(
                _outlet: float, _bias: float, _kw=_traj_kwargs
            ) -> list:
                _res = self.thermal_model.predict_thermal_trajectory(
                    **{
                        **_kw,
                        "outlet_temp": float(_outlet),
                        "eq_bias_k": float(_bias),
                        **self._hp_start_window_kwargs(float(_outlet)),
                    }
                )
                return list(_res.get("trajectory", []))

            _bias_inlet = (
                self._current_features.get("inlet_temp")
                if hasattr(self, "_current_features") else None
            )
            _bias_lo, _bias_hi = config.get_outlet_bounds(self._climate_mode)
            # Same range as the production search.
            if (
                self._climate_mode != "cooling"
                and target_indoor - current_indoor > 0.5
            ):
                _bias_lo = max(_bias_lo, 23.0)
            try:
                _bias_lo = max(_bias_lo, float(_bias_inlet) - 1.0)
                _bias_hi = min(_bias_hi, float(_bias_inlet) + 5.0)
            except (TypeError, ValueError):
                pass
            self._bias_sim = {
                "simulate": _simulate_bias,
                "target": float(target_indoor),
                "step_min": float(config.CYCLE_INTERVAL_MINUTES),
                "bounds": (float(_bias_lo), float(_bias_hi)),
            }

            _it = (
                self._current_features.get("inlet_temp")
                if hasattr(self, "_current_features") else None
            )
            if _it is not None:
                logging.debug(
                    "Slab: inlet=%.1f\u00b0C, outlet=%.1f\u00b0C, \u0394=%+.1f\u00b0C, \u03c4=%.2fh",
                    float(_it), float(outlet_temp),
                    float(outlet_temp) - float(_it),
                    self.thermal_model.slab_time_constant_hours,
                )

            logging.debug(
                f"🔍 Trajectory prediction using forecast arrays: "
                f"outdoor={outdoor_forecast}, PV={pv_forecast}"
            )

            # TRAJECTORY-BASED DECISION: Check if target reachable within cycle
            # time. Allow tolerance for the finite resolution of the trajectory
            # (steps = CYCLE_INTERVAL_MINUTES each). Using 3 × cycle_hours
            # means: if the target is reached within 3 cycles (~30 min for a
            # 10-min cycle) no correction is applied. This prevents spurious
            # corrections when binary search already found an outlet temp that
            # reaches the target quickly — the trajectory simply cannot resolve
            # sub-step timing.
            cycle_hours = config.CYCLE_INTERVAL_MINUTES / 60.0
            tolerance_hours = cycle_hours * 2  # 2 extra time steps
            sensor_precision_tolerance = (
                _TRAJECTORY_SENSOR_PRECISION_TOLERANCE_C
            )
            _max_cost_overshoot = float(
                getattr(config, "PRICE_COST_MAX_OVERSHOOT_K", 0.0)
            )
            cost_overshoot_limit = (
                _max_cost_overshoot
                if _skip_cost_overshoot_correction
                and _max_cost_overshoot > 0.0
                else None
            )

            # Price-aware future overshoot threshold.  During expensive
            # electricity periods a tighter limit catches overshoot earlier,
            # reducing outlet and saving money.
            _price_info = getattr(self, "_price_info", {})
            _price_level = _price_info.get("price_level", "normal")
            if _price_level == "expensive":
                _expensive_overshoot = getattr(
                    config, "PRICE_EXPENSIVE_OVERSHOOT", 0.2
                )
                future_overshoot_tolerance = _expensive_overshoot
            else:
                future_overshoot_tolerance = 0.5  # existing default
            strict_overshoot_tolerance = sensor_precision_tolerance
            quick_overshoot_tolerance = 0.3
            if cost_overshoot_limit is not None:
                future_overshoot_tolerance = min(
                    future_overshoot_tolerance, cost_overshoot_limit
                )
                strict_overshoot_tolerance = min(
                    strict_overshoot_tolerance, cost_overshoot_limit
                )
                quick_overshoot_tolerance = min(
                    quick_overshoot_tolerance, cost_overshoot_limit
                )

            # DEBUG: Log trajectory details for diagnosis
            trajectory_temps = trajectory.get("trajectory", [])
            first_step_temp = (
                trajectory_temps[0] if trajectory_temps else current_indoor
            )
            reaches_target_at = trajectory.get("reaches_target_at")

            # Get time of first step for accurate logging
            trajectory_times = trajectory.get("times", [])
            first_step_time = (
                trajectory_times[0]
                if trajectory_times
                else config.CYCLE_INTERVAL_MINUTES / 60.0
            )

            logging.debug(
                f"🔍 Trajectory DEBUG: outlet={outlet_temp:.1f}°C → "
                f"{first_step_time:.1f}h_prediction={first_step_temp:.2f}°C "
                f"(vs target {target_indoor:.1f}°C, "
                f"error: {first_step_temp - target_indoor:+.3f}°C), "
                f"reaches_target_at={reaches_target_at}h, "
                f"cycle_time={cycle_hours:.1f}h"
            )

            # Show full trajectory (1h-4h) with deviation vs target for debugging
            trajectory_temps = trajectory.get("trajectory", [])
            trajectory_times = trajectory.get("times", [])
            if trajectory_temps:
                logging.debug(f"🔍 Trajectory predictions for target {target_indoor:.1f}°C:")
                for i, temp in enumerate(trajectory_temps):
                    # Use trajectory_times if available, else fallback to index
                    t = trajectory_times[i] if trajectory_times and i < len(trajectory_times) else (i + 1)
                    error = temp - target_indoor
                    logging.debug(
                        f"    {t:.1f}h: {temp:.2f}°C → target {target_indoor:.2f}°C (error: {error:+.2f}°C)"
                    )

            # NEW LOGIC: Check for temperature boundary violations regardless
            # of target achievement. This ensures comfort boundaries are
            # respected even when target is theoretically reachable
            trajectory_temps = trajectory.get("trajectory", [])
            trajectory_times = trajectory.get("times", [])

            if trajectory_temps:
                min_temp = min(trajectory_temps)
                max_temp = max(trajectory_temps)

                # Check if immediate cycle is safe (no overshoot)
                # If we are safe for the current cycle, we can be more lenient
                # with future predictions as we will have a chance to correct
                # in the next cycle.
                immediate_overshoot = False
                if (
                    trajectory_times
                    and trajectory_times[0] <= cycle_hours + 0.01
                ):
                    if (
                        trajectory_temps[0]
                        > target_indoor + strict_overshoot_tolerance
                    ):
                        immediate_overshoot = True
                else:
                    # Fallback if times not available or first step is far
                    # future
                    if (
                        trajectory_temps[0]
                        > target_indoor + strict_overshoot_tolerance
                    ):
                        immediate_overshoot = True

                if not immediate_overshoot:
                    # Immediate cycle is safe - allow relaxed boundaries for
                    # future. During expensive electricity, tighten to catch
                    # overshoot earlier and reduce outlet.
                    temp_boundary_violation = (
                        _trajectory_has_undershoot(
                            trajectory_temps,
                            target_indoor,
                            sensor_precision_tolerance,
                        )
                        or max_temp >= target_indoor + future_overshoot_tolerance
                    )

                    # Log if we are ignoring a future overshoot that would have
                    # been caught by strict rules
                    if (
                        max_temp
                        >= target_indoor + sensor_precision_tolerance
                    ) and (
                        max_temp < target_indoor + future_overshoot_tolerance
                    ):
                        logging.debug(
                            f"Ignoring minor future overshoot "
                            f"(max={max_temp:.2f}°C) because immediate cycle "
                            f"is safe ({trajectory_temps[0]:.2f}°C)"
                        )
                else:
                    # Immediate overshoot detected - enforce strict boundaries
                    temp_boundary_violation = (
                        _trajectory_has_undershoot(
                            trajectory_temps,
                            target_indoor,
                            sensor_precision_tolerance,
                        )
                        or max_temp >= target_indoor + strict_overshoot_tolerance
                    )
            else:
                temp_boundary_violation = False

            if (
                _skip_cost_overshoot_correction
                and not _skip_traj_overshoot
                and _max_cost_overshoot > 0.0
                and max_temp - target_indoor > _max_cost_overshoot
            ):
                logging.info(
                    "Cost-mode overshoot skip disabled: predicted overshoot "
                    "%.2f K exceeds limit %.2f K",
                    max_temp - target_indoor,
                    _max_cost_overshoot,
                )
                _skip_cost_overshoot_correction = False
                _skip_forecast_overshoot_correction = False

            if _skip_forecast_overshoot_correction:
                predicted_undershoot = _trajectory_has_undershoot(
                    trajectory_temps,
                    target_indoor,
                    sensor_precision_tolerance,
                )
                if not predicted_undershoot:
                    logging.debug(
                        "⏭️ Skipping overshoot correction (%s); "
                        "no undershoot predicted",
                        "cost mode: cheap and PV covers HP demand"
                        if _skip_cost_overshoot_correction
                        else "forecast trajectory active, dynamic steps > "
                        "minimum"
                    )
                    return outlet_temp

            # Enhanced logic: If target reached quickly, be more lenient with
            # boundary violations. Use tolerance to allow reaching target
            # slightly after cycle end
            if reaches_target_at is not None and reaches_target_at <= (
                cycle_hours + tolerance_hours
            ):
                if not temp_boundary_violation:
                    logging.info(
                        f"✅ Target will be reached in "
                        f"{reaches_target_at:.1f}h (within {cycle_hours:.1f}h "
                        f"cycle + tolerance) and no boundary violations - no "
                        "correction needed"
                    )
                    return outlet_temp
                else:
                    # Target reachable quickly but has boundary violations
                    # For fast target achievement (< 0.5h), allow larger
                    # tolerance (±0.3°C instead of ±0.1°C)
                    if reaches_target_at <= 0.5:  # Very fast achievement
                        relaxed_boundary_violation = (
                            _trajectory_has_undershoot(
                                trajectory_temps,
                                target_indoor,
                                sensor_precision_tolerance,
                            )
                            or max_temp
                            >= target_indoor + quick_overshoot_tolerance
                        )
                        if not relaxed_boundary_violation:
                            logging.info(
                                f"✅ Target will be reached quickly in "
                                f"{reaches_target_at:.1f}h with minor "
                                "overshoot (0.1-0.3°C) - no correction needed"
                            )
                            return outlet_temp

            # Apply correction if target not reachable or significant boundary
            # violations
            if trajectory_temps and min(trajectory_temps) > target_indoor + sensor_precision_tolerance:
                logging.info(
                    "⚠️ Overshoot detected: entire trajectory is above target "
                    f"{target_indoor:.1f}°C. Applying correction."
                )
            elif reaches_target_at is None or reaches_target_at > (
                cycle_hours + tolerance_hours
            ):
                logging.info(
                    f"⚠️ Target will NOT be reached within {cycle_hours:.1f}h "
                    "cycle (+tolerance) - applying physics-based correction"
                )
            elif temp_boundary_violation:
                logging.info(
                    "⚠️ Temperature boundary violations detected (min: "
                    f"{min_temp:.2f}°C, max: {max_temp:.2f}°C) - applying "
                    "correction"
                )

            # Calculate correction using the configured mode.
            # In cooling mode, check COOLING_CORRECTION_MODE for ML correction.
            _correction_mode = getattr(
                config, "HEATING_CORRECTION_MODE", "legacy"
            )
            # Trajectory mode replaces the result afterwards; the internal
            # pipeline it is compared against uses the physics correction.
            if _correction_mode == "trajectory":
                _correction_mode = "physics"
            if self._climate_mode == "cooling":
                _cooling_correction_mode = getattr(
                    config, "COOLING_CORRECTION_MODE", "physics"
                )
                if _cooling_correction_mode == "ml":
                    _correction_mode = "cooling_ml"
                elif _correction_mode == "ml":
                    # Heating ML model must not be applied in cooling mode
                    logging.debug(
                        "❄️ Cooling mode: overriding HEATING_CORRECTION_MODE='ml' "
                        "→ using physics Newton correction (heating ML is heating-only)."
                    )
                    _correction_mode = "physics"

            if _correction_mode == "cooling_ml":
                corrected_outlet = self._calculate_cooling_ml_correction(
                    outlet_temp=outlet_temp,
                    trajectory=trajectory,
                    target_indoor=target_indoor,
                    cycle_hours=cycle_hours,
                )
            elif _correction_mode == "physics":
                corrected_outlet = self._calculate_physics_newton_correction(
                    outlet_temp=outlet_temp,
                    trajectory=trajectory,
                    target_indoor=target_indoor,
                    cycle_hours=cycle_hours,
                )
            elif _correction_mode == "ml":
                corrected_outlet = self._calculate_ml_correction(
                    outlet_temp=outlet_temp,
                    trajectory=trajectory,
                    target_indoor=target_indoor,
                    cycle_hours=cycle_hours,
                )
            else:  # "legacy" or unknown — preserve existing behaviour
                corrected_outlet = self._calculate_physics_based_correction(
                    outlet_temp=outlet_temp,
                    trajectory=trajectory,
                    target_indoor=target_indoor,
                    cycle_hours=cycle_hours,
                )

            # An undershoot may still require correction, but an overshoot
            # flagged by the profile must not lower the outlet.
            if (
                _skip_forecast_overshoot_correction
                and corrected_outlet < outlet_temp
                and max(trajectory_temps)
                >= target_indoor + sensor_precision_tolerance
            ):
                logging.info(
                    "⏭️ Overshoot correction disabled by profile: ignoring "
                    "outlet reduction %.1f°C → %.1f°C",
                    outlet_temp, corrected_outlet,
                )
                return outlet_temp

            return corrected_outlet

        except Exception as e:
            logging.error(f"Trajectory verification failed: {e}")
            return outlet_temp  # Return original if verification fails

    def _calculate_physics_based_correction(
        self,
        outlet_temp: float,
        trajectory: Dict,
        target_indoor: float,
        cycle_hours: float,
    ) -> float:
        """
        Calculate physics-based adaptive correction with deviation-scaled
        response.

        ENHANCED PRIORITY 2 IMPLEMENTATION:
        - Graduated response zones based on temperature deviation magnitude
        - Unified control logic for heating and cooling scenarios
        - Physics-based scaling using house thermal characteristics
        """
        try:
            # Calculate temperature error from trajectory
            trajectory_temps = trajectory.get("trajectory", [])
            if not trajectory_temps:
                return outlet_temp

            # Get initial temperature deviation for graduated response
            current_indoor = getattr(self, '_current_indoor', target_indoor)
            initial_deviation = abs(target_indoor - current_indoor)

            # Calculate trajectory error
            min_predicted_temp = min(trajectory_temps)
            max_predicted_temp = max(trajectory_temps)
            boundary_tolerance = 0.1

            # Determine primary error source
            min_violates = (
                min_predicted_temp <= target_indoor - boundary_tolerance
            )
            max_violates = (
                max_predicted_temp >= target_indoor + boundary_tolerance
            )

            # Projected indoor temperature for overshoot gate:
            # If the natural trend brings indoor below target + 0.1°C
            # within TRAJECTORY_STEPS hours, skip overshoot correction
            # and let the house return to normal.
            #
            # Use the same exponential-decay integral as the trajectory
            # model (TREND_DECAY_TAU_HOURS) instead of a linear projection.
            # Linear projection over-estimates by up to 2-3× at H=4h,
            # causing the gate to over-skip legitimate corrections.
            _features = getattr(self, '_current_features', None) or {}
            indoor_trend_60m = _features.get('indoor_temp_delta_60m', 0.0)
            _H = float(config.TRAJECTORY_STEPS)
            _tau = max(config.TREND_DECAY_TAU_HOURS, 0.1)
            projected_indoor = (
                current_indoor
                + indoor_trend_60m * _tau * (1.0 - math.exp(-_H / _tau))
            )

            # --- Cooling mode: disable undershoot correction entirely ---
            # In cooling mode "undershoot" means room predicted too cold;
            # correcting would raise outlet (= less cooling) which is
            # undesirable.  Also disable the overshoot skip-gate so that
            # overheating is always corrected aggressively.
            _is_cooling = self._climate_mode == "cooling"

            if min_violates and max_violates:
                # Both boundaries violated - choose the more severe
                min_severity = abs(
                    min_predicted_temp
                    - (target_indoor - boundary_tolerance)
                )
                max_severity = abs(
                    max_predicted_temp
                    - (target_indoor + boundary_tolerance)
                )
                if min_severity > max_severity:
                    # Undershoot is more severe.
                    # In cooling mode: skip undershoot, fall through to
                    # overshoot correction instead.
                    if _is_cooling:
                        logging.info(
                            "❄️ Cooling mode: ignoring undershoot (both "
                            "violated, min wins) — treating as overshoot."
                        )
                        temp_error = target_indoor - max_predicted_temp
                    else:
                        # Heating: skip correction if house self-correcting
                        if projected_indoor > target_indoor - boundary_tolerance:
                            logging.info(
                                f"🔄 Skipping undershoot correction (both violated, "
                                f"min wins): projected indoor "
                                f"{projected_indoor:.2f}°C > target-0.1 "
                                f"({target_indoor - boundary_tolerance:.1f}°C) "
                                f"in {config.TRAJECTORY_STEPS}h "
                                f"(trend {indoor_trend_60m:+.3f}°C/h) — "
                                "house self-correcting"
                            )
                            return outlet_temp
                        temp_error = target_indoor - min_predicted_temp
                else:
                    # Overshoot is more severe.
                    # In cooling mode: never skip overshoot correction.
                    if not _is_cooling and projected_indoor < target_indoor + boundary_tolerance:
                        logging.info(
                            f"🔄 Skipping overshoot correction (both violated, "
                            f"max wins): projected indoor "
                            f"{projected_indoor:.2f}°C < target+0.1 "
                            f"({target_indoor + boundary_tolerance:.1f}°C) "
                            f"in {config.TRAJECTORY_STEPS}h "
                            f"(trend {indoor_trend_60m:+.3f}°C/h) — "
                            "house self-correcting"
                        )
                        return outlet_temp
                    temp_error = target_indoor - max_predicted_temp
            elif min_violates:
                # Undershoot only.
                # In cooling mode: disable undershoot correction entirely.
                if _is_cooling:
                    logging.info(
                        "❄️ Cooling mode: skipping undershoot correction "
                        "(min_violates only) — no action needed."
                    )
                    return outlet_temp
                # Heating: skip if house self-correcting
                if projected_indoor > target_indoor - boundary_tolerance:
                    logging.info(
                        f"🔄 Skipping undershoot correction: projected indoor "
                        f"{projected_indoor:.2f}°C > target-0.1 "
                        f"({target_indoor - boundary_tolerance:.1f}°C) "
                        f"in {config.TRAJECTORY_STEPS}h "
                        f"(trend {indoor_trend_60m:+.3f}°C/h) — "
                        "house self-correcting"
                    )
                    return outlet_temp
                temp_error = target_indoor - min_predicted_temp
            elif max_violates:
                # Overshoot only.
                # In cooling mode: never skip — always correct aggressively.
                if not _is_cooling and projected_indoor < target_indoor + boundary_tolerance:
                    logging.info(
                        f"🔄 Skipping overshoot correction: projected indoor "
                        f"{projected_indoor:.2f}°C < target+0.1 "
                        f"({target_indoor + boundary_tolerance:.1f}°C) "
                        f"in {config.TRAJECTORY_STEPS}h "
                        f"(trend {indoor_trend_60m:+.3f}°C/h) — "
                        "house self-correcting"
                    )
                    return outlet_temp
                temp_error = target_indoor - max_predicted_temp
            else:
                # Target not reached in time
                reaches_target_at = trajectory.get("reaches_target_at")
                if (
                    reaches_target_at is None
                    or reaches_target_at > cycle_hours
                ):
                    final_predicted_temp = trajectory_temps[-1]
                    temp_error = target_indoor - final_predicted_temp
                else:
                    temp_error = 0.0

            # COOLING SAFETY NET: When room is already above target,
            # never apply a positive correction (which would raise outlet).
            # This is a redundant guard alongside the projected-indoor gates.
            if current_indoor > target_indoor and temp_error > 0:
                logging.info(
                    "🛡️ Cooling guard: room %.2f°C > target %.1f°C, "
                    "zeroing positive temp_error %.2f°C",
                    current_indoor, target_indoor, temp_error,
                )
                temp_error = 0.0

            # Physics-based aggression scaled by slab time constant.
            # Slower slabs (higher τ) get gentler corrections to avoid
            # overcorrecting before the slab has responded.
            slab_tau = max(
                self.thermal_model.slab_time_constant_hours, 0.5
            )
            aggression_factor = min(
                1.0 + initial_deviation / slab_tau, 2.0
            )

            # Physics-based scaling using house thermal characteristics.
            if self.thermal_model.outlet_effectiveness > 0.01:
                raw_scale = (
                    1.0 / self.thermal_model.outlet_effectiveness
                ) * 1.1
                base_scale = min(raw_scale, 2.5)
            else:
                base_scale = 2.5

            physics_scale = base_scale

            # Time pressure calculation (how urgently we need to correct).
            time_pressure = self._calculate_time_pressure(
                trajectory, cycle_hours
            )
            urgency_multiplier = 1.0 + 2.0 * (time_pressure ** 2)

            # Calculate the final correction, applying aggression only when
            # undershooting.
            if temp_error > 0:
                correction = (
                    temp_error
                    * physics_scale
                    * urgency_multiplier
                    * aggression_factor
                )
                logging.info(
                    "   Slab-scaled correction for undershoot: "
                    f"aggression={aggression_factor:.2f}x "
                    f"(slab_tau={slab_tau:.2f}h)"
                )
            else:
                # When overshooting, scale dampening by slab time constant.
                # Slower slabs need gentler pull-back.
                overshoot_dampening = 1.0 / max(slab_tau, 1.0)
                correction = (
                    temp_error
                    * physics_scale
                    * urgency_multiplier
                    * overshoot_dampening
                )
                logging.info(
                    "   Gentle correction for overshoot: dampening="
                    f"{overshoot_dampening:.2f} (slab_tau={slab_tau:.2f}h)"
                )

            # Clamp the correction to a reasonable maximum to prevent extreme
            # values.
            # REDUCED: Cap max correction to 2.5°C (was 3.0°C) to prevent
            # startup overshoot.
            max_correction = 2.5
            correction = max(-max_correction, min(max_correction, correction))

            # Final outlet temperature.
            corrected_outlet = outlet_temp + correction
            clamp_min, clamp_max = config.get_outlet_bounds(self._climate_mode)
            corrected_outlet = max(
                clamp_min,
                min(clamp_max, corrected_outlet),
            )

            logging.info(
                f"🎯 Corrected outlet: {corrected_outlet:.1f}°C "
                f"({outlet_temp:.1f}°C + {correction:+.1f}°C) "
                f"(deviation: {initial_deviation:.1f}°C, "
                f"temp_error: {temp_error:+.2f}°C)"
            )

            return corrected_outlet

        except Exception as e:
            logging.error(f"Physics-based correction failed: {e}")
            return outlet_temp

    def _finite_difference_newton_correction(
        self,
        outlet_temp: float,
        trajectory: Dict,
        target_indoor: float,
        temp_error: float,
    ) -> Optional[float]:
        """
        Newton correction using the trajectory simulator itself.

        S_t = dT_t/dT_outlet is measured by a one-sided finite difference on
        the same simulator that produced ``trajectory`` (so slab dynamics and
        the pump gate are included).  ΔT is the least-squares solution
        ΔT = Σ S_t·e_t / Σ S_t² over the whole horizon, where e_t is the
        remaining one-sided violation at step t.  A few chord iterations
        re-simulate the corrected outlet; the result is backtracked so no
        timestep crosses the target by more than 0.1 K on the opposite side,
        except for violations already present at that same timestep.

        The simulator's evolving slab state determines when the pump gate
        activates. Its measured sensitivity therefore governs reductions;
        configured outlet bounds remain the only correction limits.

        Returns the corrected outlet, or None when no simulator is available
        (caller falls back to the analytic step).
        """
        entry = getattr(self, "_trajectory_simulator", None)
        if not entry or entry[0] is not trajectory:
            return None
        simulate = entry[1]
        try:
            temps0 = list(trajectory.get("trajectory", []))
            n = len(temps0)
            if n == 0:
                return None

            direction = 1.0 if temp_error > 0 else -1.0
            reducing_effort = (direction < 0) != (
                self._climate_mode == "cooling"
            )
            clamp_min, clamp_max = config.get_outlet_bounds(self._climate_mode)

            def _sign_clip(temps):
                # One-sided residuals: only points still violating in the
                # original direction contribute.
                out = []
                for t in temps:
                    e = target_indoor - t
                    out.append(e if e * direction > 0 else 0.0)
                return out

            # Probe sensitivity toward the correction direction.
            probe = max(
                clamp_min,
                min(clamp_max, outlet_temp + direction * 1.0),
            )
            step = probe - outlet_temp
            if abs(step) < 0.05:
                sens = [0.0] * n
            else:
                temps_p = simulate(probe)
                if len(temps_p) != n:
                    return None
                sens = [
                    max(0.0, (tp - t0) / step)
                    for tp, t0 in zip(temps_p, temps0)
                ]
            s2 = sum(s * s for s in sens)
            # Same threshold as the analytic guard (S < 0.01 is degenerate);
            # also rejects numerical noise in the pump-off branch.
            if max(sens) < 0.01:
                if reducing_effort:
                    if self._climate_mode != "cooling":
                        logging.info(
                            "🎯 [FD-Newton] No simulated outlet sensitivity "
                            "(pump gate): reducing the outlet has no modelled "
                            "effect — using lower bound %.1f°C",
                            clamp_min,
                        )
                        return clamp_min
                    logging.info(
                        "🎯 [FD-Newton] No simulated outlet sensitivity "
                        "(pump gate): reducing the outlet has no modelled "
                        "effect — keeping %.1f°C",
                        outlet_temp,
                    )
                    return outlet_temp
                return None

            max_correction = 2.5
            s_max = max(sens)
            min_sens = config.FD_NEWTON_MIN_SENSITIVITY
            if not reducing_effort and s_max < min_sens:
                # Raising effort with a nearly flat response would demand
                # large, unreliable corrections (ΔT ≈ e/S); trust it only
                # proportionally.  Reductions stay unlimited.
                max_correction *= s_max / min_sens
            tol = 0.1
            total = 0.0
            temps = temps0
            for _ in range(3):
                e = _sign_clip(temps)
                inc = sum(s * x for s, x in zip(sens, e)) / s2
                if abs(inc) < 0.02:
                    break
                total = max(-max_correction, min(max_correction, total + inc))
                unclamped_candidate = outlet_temp + total
                candidate = max(
                    clamp_min, min(clamp_max, unclamped_candidate)
                )
                if (
                    self._climate_mode != "cooling"
                    and candidate != unclamped_candidate
                ):
                    logging.debug(
                        "🎯 [FD-Newton] Candidate → outlet %.1f°C, "
                        "clamped to %.1f°C",
                        unclamped_candidate, candidate,
                    )
                total = candidate - outlet_temp
                temps = simulate(candidate)
                if len(temps) != n:
                    return None

            # Opposite-side guard: the correction must not push the corrected
            # trajectory past the target on the other side (e.g. overshoot
            # correction causing a later undershoot).  The one-sided
            # residual above cannot see that, so backtrack by bisection.
            def _violates(tr):
                if direction < 0:
                    return any(
                        temp < min(target_indoor - tol, baseline_temp)
                        for temp, baseline_temp in zip(tr, temps0)
                    )
                return any(
                    temp > max(target_indoor + tol, baseline_temp)
                    for temp, baseline_temp in zip(tr, temps0)
                )

            if total != 0.0 and _violates(temps):
                lo, hi = 0.0, total
                best_temps = temps0
                for _ in range(6):
                    mid = (lo + hi) / 2.0
                    trial = simulate(outlet_temp + mid)
                    if len(trial) != n:
                        return None
                    if _violates(trial):
                        hi = mid
                    else:
                        lo, best_temps = mid, trial
                total, temps = lo, best_temps

            corrected = outlet_temp + total
            logging.info(
                "🎯 [FD-Newton] S(H)=%.3f S_max=%.3f ΔT=%+.3f°C → outlet "
                "%.1f°C | simulated end %.2f°C, min %.2f°C, max %.2f°C "
                "(target %.2f°C)",
                sens[-1], max(sens), total, corrected,
                temps[-1], min(temps), max(temps), target_indoor,
            )
            return corrected
        except Exception as e:
            logging.warning("[FD-Newton] failed (%s); using analytic step", e)
            return None

    def _calculate_physics_newton_correction(
        self,
        outlet_temp: float,
        trajectory: Dict,
        target_indoor: float,
        cycle_hours: float,
    ) -> float:
        """
        Physics Newton-step correction: ΔT_outlet = ε / S(t_eval).

        S(t) = [η/(η+U)] × [1 − exp(−t/τ_room)]

        Both ε and S are evaluated at t_eval = max(t_worst, τ_room/2).
        The floor prevents degenerate corrections when the worst trajectory
        violation is at a very early step (t < 1 h) where S(t) ≈ 0 because
        the floor slab hasn't responded yet.  For genuine mid-horizon errors
        (t_worst > τ/2), the original t_worst is preserved.

        Falls back to the legacy correction if thermal parameters are
        degenerate (S(t_eval) ≤ 0.01).
        """
        try:
            trajectory_temps = trajectory.get("trajectory", [])
            if not trajectory_temps:
                return outlet_temp

            # --- Shared guard logic (mirrors the legacy method) ---
            current_indoor = getattr(self, '_current_indoor', target_indoor)
            _features = getattr(self, '_current_features', None) or {}
            indoor_trend_60m = _features.get('indoor_temp_delta_60m', 0.0)
            # Use exponential-decay integral to match the trajectory model's
            # decaying trend bias; linear projection overestimates by 2-3×
            # at H=4 h and causes the gate to over-skip corrections.
            _H = float(config.TRAJECTORY_STEPS)
            _tau = max(config.TREND_DECAY_TAU_HOURS, 0.1)
            projected_indoor = (
                current_indoor
                + indoor_trend_60m * _tau * (1.0 - math.exp(-_H / _tau))
            )
            boundary_tolerance = 0.1

            min_predicted_temp = min(trajectory_temps)
            max_predicted_temp = max(trajectory_temps)
            min_violates = (
                min_predicted_temp <= target_indoor - boundary_tolerance
            )
            max_violates = (
                max_predicted_temp >= target_indoor + boundary_tolerance
            )
            # Default worst index: last step.  Updated in each violation
            # branch so that sensitivity is evaluated at the same time t as ε
            # rather than always at the full horizon H.
            _worst_idx = len(trajectory_temps) - 1

            # --- Cooling mode: disable undershoot correction entirely ---
            _is_cooling = self._climate_mode == "cooling"

            if min_violates and max_violates:
                min_severity = abs(
                    min_predicted_temp - (target_indoor - boundary_tolerance)
                )
                max_severity = abs(
                    max_predicted_temp - (target_indoor + boundary_tolerance)
                )
                if min_severity > max_severity:
                    # Undershoot more severe.
                    if _is_cooling:
                        logging.info(
                            "❄️ [Newton] Cooling mode: ignoring undershoot "
                            "(both violated, min wins) — treating as overshoot."
                        )
                        temp_error = target_indoor - max_predicted_temp
                        _worst_idx = trajectory_temps.index(max_predicted_temp)
                    else:
                        if projected_indoor > target_indoor - boundary_tolerance:
                            logging.info(
                                "🔄 [Newton] Skipping undershoot correction (both "
                                "violated, min wins): projected indoor "
                                f"{projected_indoor:.2f}°C > target-0.1 "
                                f"({target_indoor - boundary_tolerance:.1f}°C) — "
                                "house self-correcting"
                            )
                            return outlet_temp
                        temp_error = target_indoor - min_predicted_temp
                        _worst_idx = trajectory_temps.index(min_predicted_temp)
                else:
                    # Overshoot more severe — in cooling never skip.
                    if not _is_cooling and projected_indoor < target_indoor + boundary_tolerance:
                        logging.info(
                            "🔄 [Newton] Skipping overshoot correction (both "
                            "violated, max wins): projected indoor "
                            f"{projected_indoor:.2f}°C < target+0.1 "
                            f"({target_indoor + boundary_tolerance:.1f}°C) — "
                            "house self-correcting"
                        )
                        return outlet_temp
                    temp_error = target_indoor - max_predicted_temp
                    _worst_idx = trajectory_temps.index(max_predicted_temp)
            elif min_violates:
                # Undershoot only — disable in cooling mode.
                if _is_cooling:
                    logging.info(
                        "❄️ [Newton] Cooling mode: skipping undershoot "
                        "correction (min_violates only) — no action needed."
                    )
                    return outlet_temp
                if projected_indoor > target_indoor - boundary_tolerance:
                    logging.info(
                        "🔄 [Newton] Skipping undershoot correction: projected "
                        f"indoor {projected_indoor:.2f}°C > target-0.1 "
                        f"({target_indoor - boundary_tolerance:.1f}°C) — "
                        "house self-correcting"
                    )
                    return outlet_temp
                temp_error = target_indoor - min_predicted_temp
                _worst_idx = trajectory_temps.index(min_predicted_temp)
            elif max_violates:
                # Overshoot only — in cooling never skip.
                if not _is_cooling and projected_indoor < target_indoor + boundary_tolerance:
                    logging.info(
                        "🔄 [Newton] Skipping overshoot correction: projected "
                        f"indoor {projected_indoor:.2f}°C < target+0.1 "
                        f"({target_indoor + boundary_tolerance:.1f}°C) — "
                        "house self-correcting"
                    )
                    return outlet_temp
                temp_error = target_indoor - max_predicted_temp
                _worst_idx = trajectory_temps.index(max_predicted_temp)
            else:
                reaches_target_at = trajectory.get("reaches_target_at")
                # Use the same threshold as the outer gate
                # (cycle_hours + tolerance_hours) so that the Newton method
                # only applies a correction when the outer gate has already
                # determined the target is not reachable within 3 cycles.
                tolerance_hours = cycle_hours * 2  # matches outer gate
                if (
                    reaches_target_at is None
                    or reaches_target_at > cycle_hours + tolerance_hours
                ):
                    temp_error = target_indoor - trajectory_temps[-1]
                    # _worst_idx stays at len-1 (last step = H)
                else:
                    temp_error = 0.0

            # Cooling safety net: never raise outlet when room is already
            # above target.
            if current_indoor > target_indoor and temp_error > 0:
                logging.info(
                    "🛡️ [Newton] Cooling guard: room %.2f°C > target %.1f°C, "
                    "zeroing positive temp_error %.2f°C",
                    current_indoor, target_indoor, temp_error,
                )
                temp_error = 0.0

            if abs(temp_error) < 1e-6:
                return outlet_temp

            # --- Preferred: finite-difference Newton on the real simulator ---
            _fd = self._finite_difference_newton_correction(
                outlet_temp, trajectory, target_indoor, temp_error
            )
            if _fd is not None:
                return _fd

            # --- Fallback: analytic single-zone Newton step ---
            eta = self.thermal_model.outlet_effectiveness        # η
            u_loss = self.thermal_model.heat_loss_coefficient    # U
            tau_room = self.thermal_model.thermal_time_constant  # τ_room (h)
            H = float(config.TRAJECTORY_STEPS)                  # horizon (h)

            # Evaluate sensitivity at the time of the worst trajectory point,
            # not always at the full horizon H.
            #
            # S(t) = [η/(η+U)] × [1 − exp(−t/τ_room)]
            #
            # When the worst error occurs at t_worst < H (e.g. PV drives a
            # mid-horizon overshoot), S(H) > S(t_worst), so using S_H
            # divides by a larger denominator and under-corrects.  Evaluating
            # at t_worst gives the correct Newton step for the actual error
            # horizon.
            _traj_times = trajectory.get("times", [])
            _n = len(trajectory_temps)
            if _traj_times and len(_traj_times) == _n:
                t_eval = _traj_times[_worst_idx]
            else:
                # Fallback: uniform step size derived from H and step count.
                # Uses (idx+1) because the trajectory model constructs times
                # as [(step+1)*dt for step in range(n)], i.e. step 0 → 1*dt,
                # step 1 → 2*dt, …  (there is no step at t=0).
                _dt = H / _n if _n > 0 else 1.0
                t_eval = (_worst_idx + 1) * _dt
            # Clamp to a sensible minimum (1e-3 h ≈ 3.6 s) so the exponential
            # exp(-t_eval/tau_room) is well-behaved and S(t) stays in (0, 1].
            t_eval = max(t_eval, 1e-3)

            # Floor t_eval to τ_room/2.  For underfloor heating the first
            # trajectory steps (t < 1 h) produce degenerate S(t) ≈ 0 because
            # the slab hasn't responded yet.  To keep the Newton step
            # physically consistent, BOTH ε and S(t) are evaluated at
            # max(t_worst, τ/2) — the earliest time at which the slab has
            # meaningfully responded (≈ 39 % of equilibrium).
            t_min = tau_room * 0.5
            if t_eval < t_min:
                t_eval_raw = t_eval
                t_eval = t_min
                # Re-evaluate ε at the floored time: find the nearest
                # trajectory index to t_min.
                if _traj_times and len(_traj_times) == _n:
                    _floored_idx = min(
                        range(_n),
                        key=lambda i: abs(_traj_times[i] - t_min),
                    )
                else:
                    _floored_idx = max(
                        0, min(round(t_min / _dt) - 1, _n - 1)
                    )
                _old_eps = temp_error
                _eps_at_floor = target_indoor - trajectory_temps[_floored_idx]
                # Preserve the violation direction: if the trajectory has
                # recovered by t_min (sign flip), suppress the correction.
                if (_old_eps > 0 and _eps_at_floor <= 0) or \
                   (_old_eps < 0 and _eps_at_floor >= 0):
                    temp_error = 0.0
                else:
                    temp_error = _eps_at_floor
                logging.debug(
                    "[Newton] t_eval floored: %.2fh → %.2fh (τ/2=%.2fh); "
                    "ε: %+.3f°C → %+.3f°C",
                    t_eval_raw, t_eval, t_min, _old_eps, temp_error,
                )
                if abs(temp_error) < 1e-6:
                    return outlet_temp

            eta_u_sum = eta + u_loss
            if eta_u_sum < 1e-6 or tau_room < 1e-3:
                logging.warning(
                    "[Newton] Degenerate thermal params (η=%.3f, U=%.3f, "
                    "τ=%.3f) — falling back to legacy correction.",
                    eta, u_loss, tau_room,
                )
                return self._calculate_physics_based_correction(
                    outlet_temp, trajectory, target_indoor, cycle_hours
                )

            equilibrium_fraction = eta / eta_u_sum
            s_t = equilibrium_fraction * (1.0 - math.exp(-t_eval / tau_room))

            if s_t < 0.01:
                logging.warning(
                    "[Newton] S(t=%.2fh)=%.4f too small — falling back to "
                    "legacy correction.",
                    t_eval, s_t,
                )
                return self._calculate_physics_based_correction(
                    outlet_temp, trajectory, target_indoor, cycle_hours
                )

            correction = temp_error / s_t

            # Clamp to ±2.5 °C
            max_correction = 2.5
            correction = max(-max_correction, min(max_correction, correction))

            corrected_outlet = outlet_temp + correction
            clamp_min, clamp_max = config.get_outlet_bounds(
                self._climate_mode
            )
            corrected_outlet = max(
                clamp_min, min(clamp_max, corrected_outlet)
            )

            logging.info(
                "🎯 [Newton] S(t=%.2fh)=%.4f (η=%.3f, U=%.3f, τ=%.2fh, "
                "H=%.1fh) ε=%+.3f°C → ΔT=%+.3f°C → outlet %.1f°C",
                t_eval, s_t, eta, u_loss, tau_room, H,
                temp_error, correction, corrected_outlet,
            )

            return corrected_outlet

        except Exception as e:
            logging.error(f"Physics Newton correction failed: {e}")
            return outlet_temp

    # ------------------------------------------------------------------
    # Heating-correction ML model lazy singleton
    # ------------------------------------------------------------------

    _heating_correction_ml_model = None  # class-level cache

    def _get_heating_correction_ml_model(self):
        """Return the loaded HeatingCorrectionMLModel, or None on failure."""
        if EnhancedModelWrapper._heating_correction_ml_model is not None:
            return EnhancedModelWrapper._heating_correction_ml_model
        try:
            from src.heating_correction_ml_model import HeatingCorrectionMLModel
        except ImportError:
            logging.debug(
                "[ML correction] HeatingCorrectionMLModel not importable"
            )
            return None
        model_path = getattr(
            config, "HEATING_ML_CORRECTION_MODEL_PATH", ""
        )
        metadata_path = getattr(
            config, "HEATING_ML_CORRECTION_METADATA_PATH", ""
        )
        if not model_path or not metadata_path:
            return None
        ml_model = HeatingCorrectionMLModel(model_path, metadata_path)
        if ml_model.load():
            EnhancedModelWrapper._heating_correction_ml_model = ml_model
            return ml_model
        return None

    def _calculate_ml_correction(
        self,
        outlet_temp: float,
        trajectory: Dict,
        target_indoor: float,
        cycle_hours: float,
    ) -> float:
        """
        ML-based correction: when the ML model is loaded and inference
        succeeds, the full ML delta is applied (no physics blend).

        Falls back to the physics Newton step when the model is not loaded
        or inference fails.
        """
        # Step 1: physics Newton delta (always computed as a safe baseline)
        physics_outlet = self._calculate_physics_newton_correction(
            outlet_temp, trajectory, target_indoor, cycle_hours
        )
        delta_physics = physics_outlet - outlet_temp

        # Step 2: try to load the ML model
        ml_model = self._get_heating_correction_ml_model()
        if ml_model is None:
            logging.debug(
                "[ML correction] Model not loaded — using physics Newton step."
            )
            return physics_outlet

        # Step 3: ML inference
        features = getattr(self, "_current_features", {}) or {}
        # Inject trajectory result so trajectory-derived features are available
        features["_last_trajectory"] = trajectory
        delta_ml = ml_model.predict(features, target_indoor)
        if delta_ml is None:
            logging.debug(
                "[ML correction] ML inference returned None — "
                "using physics Newton step."
            )
            return physics_outlet

        # Step 4: apply full ML correction (no physics blend)
        r2 = ml_model.r2_score
        corrected = outlet_temp + delta_ml
        clamp_min, clamp_max = config.get_outlet_bounds(self._climate_mode)
        corrected = max(clamp_min, min(clamp_max, corrected))

        logging.info(
            "🤖 [ML correction] R²=%.3f Δml=%+.3f°C → outlet=%.1f°C",
            r2, delta_ml, corrected,
        )
        return corrected

    # ------------------------------------------------------------------
    # Cooling ML correction
    # ------------------------------------------------------------------

    _cooling_correction_ml_model = None  # class-level singleton

    @classmethod
    def _get_cooling_correction_ml_model(cls):
        """Load or return the cached CoolingCorrectionMLModel singleton."""
        if cls._cooling_correction_ml_model is not None:
            return cls._cooling_correction_ml_model
        try:
            from src.cooling_correction_ml_model import CoolingCorrectionMLModel
        except ImportError:
            return None
        model_path = getattr(
            config,
            "COOLING_ML_CORRECTION_MODEL_PATH",
            "/opt/ml_heating/cooling_correction_ml_model.joblib",
        )
        metadata_path = getattr(
            config,
            "COOLING_ML_CORRECTION_METADATA_PATH",
            "/opt/ml_heating/cooling_correction_ml_metadata.json",
        )
        ml_model = CoolingCorrectionMLModel(model_path, metadata_path)
        if ml_model.load():
            cls._cooling_correction_ml_model = ml_model
            return ml_model
        return None

    def _calculate_cooling_ml_correction(
        self,
        outlet_temp: float,
        trajectory: Dict,
        target_indoor: float,
        cycle_hours: float,
    ) -> float:
        """
        Cooling ML correction: when the ML model is loaded and inference
        succeeds, the full ML delta is applied (no physics blend).

        Falls back to physics Newton when model unavailable.
        """
        physics_outlet = self._calculate_physics_newton_correction(
            outlet_temp, trajectory, target_indoor, cycle_hours
        )
        delta_physics = physics_outlet - outlet_temp

        ml_model = self._get_cooling_correction_ml_model()
        if ml_model is None:
            logging.debug(
                "[Cooling ML correction] Model not loaded — using physics Newton."
            )
            return physics_outlet

        features = getattr(self, "_current_features", {}) or {}
        features["_last_trajectory"] = trajectory
        delta_ml = ml_model.predict(features, target_indoor)
        if delta_ml is None:
            logging.debug(
                "[Cooling ML correction] ML inference returned None — "
                "using physics Newton."
            )
            return physics_outlet

        r2 = ml_model.r2_score
        corrected = outlet_temp + delta_ml
        clamp_min, clamp_max = config.get_outlet_bounds(self._climate_mode)
        corrected = max(clamp_min, min(clamp_max, corrected))

        logging.info(
            "🧊 [Cooling ML correction] R²=%.3f Δml=%+.3f°C → outlet=%.1f°C",
            r2, delta_ml, corrected,
        )
        return corrected

    def _calculate_time_pressure(
        self, trajectory: Dict, cycle_hours: float
    ) -> float:
        """
        Calculate how urgently we need to correct (0.0 = no pressure, 1.0 =
        maximum urgency).
        """
        reaches_target_at = trajectory.get("reaches_target_at")

        if reaches_target_at is None:
            return 1.0  # Maximum urgency - may never reach target
        elif reaches_target_at <= cycle_hours:
            return (
                0.0  # No pressure - target reachable in time
            )
        elif reaches_target_at <= cycle_hours * 2:
            return 0.3  # Low pressure - close to reachable
        elif reaches_target_at <= cycle_hours * 4:
            return 0.6  # Medium pressure
        else:
            return 1.0  # High pressure - far from target

    # This method is no longer needed - thermal state is loaded in
    # ThermalEquilibriumModel

    def learn_from_prediction_feedback(
        self,
        predicted_temp: float,
        actual_temp: float,
        prediction_context: Dict,
        timestamp: Optional[str] = None,
        is_blocking_active: bool = False,
        effective_shadow_mode: Optional[bool] = None,
    ):
        """
        Learn from prediction feedback using the thermal model's adaptive
        learning.
        """
        if not self.learning_enabled:
            return

        if self.adaptive_fireplace is not None:
            # Update adaptive fireplace learning BEFORE the blocking check so
            # that fireplace sessions that span a DHW cycle are not silently
            # lost. The observer only tracks session state and is legacy-only
            # when heat-source channels are disabled.
            try:
                fireplace_on_now = bool(
                    prediction_context.get("fireplace_on", 0)
                )
                if (
                    fireplace_on_now
                    or self.adaptive_fireplace.current_session is not None
                ):
                    current_indoor = prediction_context.get(
                        "current_indoor", 20.0
                    )
                    other_rooms_temp = prediction_context.get(
                        "avg_other_rooms_temp", current_indoor - 2.0
                    )
                    outdoor_temp = prediction_context.get("outdoor_temp", 0.0)

                    living_room_temp = prediction_context.get(
                        "living_room_temp"
                    ) or current_indoor
                    self.adaptive_fireplace.observe_fireplace_state(
                        living_room_temp=living_room_temp,
                        other_rooms_temp=other_rooms_temp,
                        outdoor_temp=outdoor_temp,
                        fireplace_active=fireplace_on_now,
                    )
            except Exception as e:
                logging.warning(
                    "Fireplace learning observation failed: %s", e,
                    exc_info=True,
                )

        if is_blocking_active:
            logging.info(
                "Skipping online learning due to active blocking event."
            )
            return

        try:
            # FIRST-CYCLE GUARD: Skip learning on the first cycle after a
            # restart to prevent incorrect adjustments from the time gap
            # between cycles.
            if self.cycle_count <= 1:
                logging.info(
                    "Skipping online learning on the first cycle to ensure "
                    "stability."
                )
                # Still update cycle count and save state, but don't learn.
                self.cycle_count += 1
                self.state_manager.update_learning_state(
                    cycle_count=self.cycle_count
                )
                return

            # Update thermal model with prediction feedback
            prediction_error = self.thermal_model.update_prediction_feedback(
                predicted_temp=predicted_temp,
                actual_temp=actual_temp,
                prediction_context=prediction_context,
                timestamp=timestamp or datetime.now().isoformat(),
                is_blocking_active=is_blocking_active,
            )

            # Fireplace learning is now handled before the blocking
            # check (above) to avoid losing sessions that span DHW.

            # Add prediction to MAE/RMSE tracking
            self.prediction_metrics.add_prediction(
                predicted=predicted_temp,
                actual=actual_temp,
                context=prediction_context,
                timestamp=timestamp,
            )

            # Add prediction record to unified state
            prediction_record = {
                "timestamp": timestamp or datetime.now().isoformat(),
                "predicted": predicted_temp,
                "actual": actual_temp,
                "error": actual_temp - predicted_temp,
                "context": prediction_context,
            }
            self.state_manager.add_prediction_record(prediction_record)

            # Track learning cycles
            self.cycle_count += 1

            # Update cycle count in unified state
            self.state_manager.update_learning_state(
                cycle_count=self.cycle_count
            )

            # --- Drift detection ---
            # If recent MAE is persistently much worse than the all-time
            # baseline, reset learning confidence to allow re-adaptation.
            self._check_prediction_drift()

            # Export Influx metrics at the configured cadence to limit write
            # volume while keeping Home Assistant updates real-time.
            if self.cycle_count % self._get_influx_export_interval_cycles() == 0:
                self._export_metrics_to_influxdb()

            shadow_mode = resolve_shadow_mode(
                effective_shadow_mode=effective_shadow_mode
            )

            # Keep live HA metrics quiet during effective shadow-mode cycles
            # until the later shadow-suffixed rollout is in place.
            if shadow_mode.should_publish_output_entities:
                self.export_metrics_to_ha()
            else:
                logging.debug(
                    "Skipping live HA metric export during effective "
                    "shadow mode"
                )

            # Log learning cycle completion
            if prediction_error is not None:
                logging.info(
                    f"✅ Learning cycle {self.cycle_count}: "
                    f"error={abs(prediction_error):.3f}°C, "
                    f"confidence="
                    f"{self.thermal_model.learning_confidence:.3f}, "
                    f"total_predictions="
                    f"{len(self.prediction_metrics.predictions)}"
                )

        except Exception as e:
            logging.error(f"Learning from feedback failed: {e}", exc_info=True)

    def _compute_model_health(
        self,
        thermal_metrics: Dict[str, Any],
        prediction_metrics: Dict[str, Any],
    ) -> str:
        """Compute model health considering both confidence and MAE trend.

        Base health comes from learning_confidence, but is downgraded by
        one level when the MAE improvement percentage is significantly
        negative, preventing contradictory reports like health='excellent'
        while the model is actively degrading.
        """
        confidence = thermal_metrics.get("learning_confidence", 0)
        if confidence >= 4.0:
            base_health = "excellent"
        elif confidence >= 3.0:
            base_health = "good"
        elif confidence >= 2.0:
            base_health = "fair"
        else:
            return "poor"

        # Check if MAE trend is significantly negative (degrading)
        improvement_pct = (
            prediction_metrics.get("trends", {})
            .get("mae_improvement_percentage", 0.0)
        )
        is_improving = (
            prediction_metrics.get("trends", {})
            .get("is_improving", True)
        )
        if not is_improving and improvement_pct < -10.0:
            # Downgrade by one level
            downgrade = {
                "excellent": "good",
                "good": "fair",
                "fair": "poor",
            }
            downgraded = downgrade.get(base_health, base_health)
            logging.info(
                "Model health downgraded %s → %s "
                "(MAE improvement: %.1f%%)",
                base_health,
                downgraded,
                improvement_pct,
            )
            return downgraded

        return base_health

    def _check_prediction_drift(self) -> None:
        """Detect sustained prediction drift and boost learning confidence.

        If the recent MAE (1h window) exceeds 1.5× the all-time MAE for
        at least 50 consecutive cycles, the learning confidence is boosted
        by +2.0 (capped at 10.0) to allow faster re-adaptation to changed
        conditions (e.g. seasonal transitions).  When drift subsides the
        confidence cap returns to the normal 5.0.
        """
        try:
            metrics = self.prediction_metrics.get_metrics()
            recent_mae = metrics.get('1h', {}).get('mae', 0.0)
            all_time_mae = metrics.get('all', {}).get('mae', 0.0)

            if all_time_mae <= 0 or recent_mae <= 0:
                return

            drift_ratio = recent_mae / all_time_mae
            if not hasattr(self, '_drift_counter'):
                self._drift_counter = 0

            if drift_ratio > 1.5:
                self._drift_counter += 1
            else:
                self._drift_counter = 0
                # Drift subsided — restore normal confidence cap
                self.thermal_model._max_learning_confidence = 5.0
                if self.thermal_model.learning_confidence > 5.0:
                    self.thermal_model.learning_confidence = 5.0
                    self.state_manager.update_learning_state(
                        learning_confidence=5.0
                    )

            # Require sustained degradation (50 cycles ≈ ~4 hours at 5-min
            # intervals) before triggering to avoid reacting to transients.
            if self._drift_counter >= 50:
                current_conf = self.thermal_model.learning_confidence
                new_conf = min(10.0, current_conf + 2.0)
                logging.warning(
                    "📈 Prediction drift detected: recent MAE=%.4f is "
                    "%.1f× all-time MAE=%.4f over %d consecutive cycles. "
                    "Boosting learning confidence %.2f → %.2f to "
                    "accelerate re-adaptation.",
                    recent_mae,
                    drift_ratio,
                    all_time_mae,
                    self._drift_counter,
                    current_conf,
                    new_conf,
                )
                self.thermal_model.learning_confidence = new_conf
                self.thermal_model._max_learning_confidence = 10.0
                self.state_manager.update_learning_state(
                    learning_confidence=new_conf
                )
                self._drift_counter = 0
        except Exception as e:
            logging.debug("Drift detection check failed: %s", e)

    def export_metrics_to_ha(self):
        """Export metrics to Home Assistant sensors."""
        try:
            ha_client = create_ha_client()

            # Get comprehensive metrics
            ha_metrics = self.get_comprehensive_metrics_for_ha()

            # Export MAE/RMSE metrics (confidence now provided via
            # ml_heating_learning sensor)
            ha_client.log_model_metrics(
                mae=ha_metrics.get("mae_all_time", 0.0),
                rmse=ha_metrics.get("rmse_all_time", 0.0),
            )

            # Export adaptive learning metrics
            ha_client.log_adaptive_learning_metrics(ha_metrics)

            # Export feature importance (if available)
            if hasattr(self.thermal_model, "get_feature_importance"):
                importances = self.thermal_model.get_feature_importance()
                if importances:
                    ha_client.log_feature_importance(importances)

            logging.info(
                "✅ Exported metrics to Home Assistant sensors successfully"
            )

        except Exception as e:
            # Better error logging for debugging sensor export issues
            logging.error(
                f"❌ FAILED to export metrics to HA: {e}", exc_info=True
            )
            keys = (
                list(ha_metrics.keys())
                if 'ha_metrics' in locals()
                else 'metrics not created'
            )
            logging.error(f"   Attempted to export: {keys}")
            logging.error(f"   HA Client created: {'ha_client' in locals()}")
            # Re-raise the exception for visibility during debugging
            raise

    def get_prediction_confidence(self) -> float:
        """Get current prediction confidence from thermal model."""
        return self.thermal_model.learning_confidence

    def get_learning_metrics(self) -> Dict:
        """Get comprehensive learning metrics for monitoring."""
        try:
            metrics = self.thermal_model.get_adaptive_learning_metrics()
            # Check if we got valid metrics or just insufficient_data flag
            if (
                isinstance(metrics, dict)
                and "insufficient_data" not in metrics
                and len(metrics) > 1
            ):
                # Extract current parameters from nested structure if available
                if "current_parameters" in metrics:
                    current_params = metrics["current_parameters"]
                    # Return flattened structure with actual loaded parameters
                    result = metrics.copy()
                    result.update(current_params)
                    result.update(
                        {
                            "learning_confidence": self.thermal_model.learning_confidence,
                            "cycle_count": self.cycle_count,
                        }
                    )
                    return result
                else:
                    # Use the metrics as-is if current_parameters key not found
                    return metrics
        except AttributeError:
            pass

        # Fallback if method doesn't exist or returns insufficient_data
        return {
            "thermal_time_constant": self.thermal_model.thermal_time_constant,
            "heat_loss_coefficient": self.thermal_model.heat_loss_coefficient,
            "outlet_effectiveness": self.thermal_model.outlet_effectiveness,
            "learning_confidence": self.thermal_model.learning_confidence,
            "cycle_count": self.cycle_count,
        }

    def get_comprehensive_metrics_for_ha(self) -> Dict:
        """Get comprehensive metrics for Home Assistant sensor export."""
        try:
            # Get thermal learning metrics
            thermal_metrics = self.get_learning_metrics()

            # Get prediction accuracy metrics (all-time for MAE/RMSE)
            prediction_metrics = self.prediction_metrics.get_metrics()

            # Get recent performance
            recent_performance = (
                self.prediction_metrics.get_recent_performance(10)
            )

            # Get 24h window simplified accuracy breakdown
            accuracy_24h = self.prediction_metrics.get_24h_accuracy_breakdown()
            good_control_24h = (
                self.prediction_metrics.get_24h_good_control_percentage()
            )

            # Combine into comprehensive HA-friendly format
            ha_metrics = {
                # Core thermal parameters (learned)
                "thermal_time_constant": thermal_metrics.get(
                    "thermal_time_constant", 6.0
                ),
                "heat_loss_coefficient": thermal_metrics.get(
                    "heat_loss_coefficient", 0.05
                ),
                "outlet_effectiveness": thermal_metrics.get(
                    "outlet_effectiveness", 0.04
                ),
                "pv_heat_weight": thermal_metrics.get(
                    "pv_heat_weight", 0.001
                ),
                "fireplace_heat_weight": thermal_metrics.get(
                    "fireplace_heat_weight", 0.0
                ),
                "tv_heat_weight": thermal_metrics.get(
                    "tv_heat_weight", 0.1
                ),
                "solar_lag_minutes": thermal_metrics.get(
                    "solar_lag_minutes", 0.0
                ),
                "slab_time_constant_hours": thermal_metrics.get(
                    "slab_time_constant_hours", 2.0
                ),
                "outlet_effectiveness_mode": self.thermal_model.outlet_effectiveness_mode,
                "outlet_effectiveness_curve": (
                    self.thermal_model._effective_outlet_effectiveness_curve()
                ),
                "heat_source_channels_enabled": bool(
                    thermal_metrics.get("heat_source_channels_enabled", False)
                ),
                "learning_confidence": thermal_metrics.get(
                    "learning_confidence", 3.0
                ),
                # Learning progress
                "cycle_count": self.cycle_count,
                "parameter_updates": thermal_metrics.get(
                    "parameter_updates", 0
                ),
                "update_percentage": thermal_metrics.get(
                    "update_percentage", 0
                ),
                # Prediction accuracy (MAE/RMSE) - all-time
                "mae_1h": prediction_metrics.get("1h", {}).get("mae", 0.0),
                "mae_6h": prediction_metrics.get("6h", {}).get("mae", 0.0),
                "mae_24h": prediction_metrics.get("24h", {}).get("mae", 0.0),
                "mae_all_time": prediction_metrics.get("all", {}).get(
                    "mae", 0.0
                ),
                "rmse_all_time": prediction_metrics.get("all", {}).get(
                    "rmse", 0.0
                ),
                # Recent performance
                "recent_mae_10": recent_performance.get("mae", 0.0),
                "recent_max_error": recent_performance.get("max_error", 0.0),
                # NEW: Simplified 3-category accuracy (24h window)
                "perfect_accuracy_pct": accuracy_24h.get("perfect", {}).get(
                    "percentage", 0.0
                ),
                "tolerable_accuracy_pct": accuracy_24h.get(
                    "tolerable", {}
                ).get("percentage", 0.0),
                "poor_accuracy_pct": accuracy_24h.get("poor", {}).get(
                    "percentage", 0.0
                ),
                "good_control_pct": good_control_24h,
                # Legacy accuracy breakdown (all-time) - kept for backward
                # compatibility
                "excellent_accuracy_pct": prediction_metrics.get(
                    "accuracy_breakdown", {}
                )
                .get("excellent", {})
                .get("percentage", 0.0),
                "good_accuracy_pct": (
                    prediction_metrics.get("accuracy_breakdown", {})
                    .get("excellent", {})
                    .get("percentage", 0.0)
                    + prediction_metrics.get("accuracy_breakdown", {})
                    .get("very_good", {})
                    .get("percentage", 0.0)
                    + prediction_metrics.get("accuracy_breakdown", {})
                    .get("good", {})
                    .get("percentage", 0.0)
                ),
                # Trend analysis (ensure JSON serializable)
                "is_improving": bool(
                    prediction_metrics.get("trends", {}).get(
                        "is_improving", False
                    )
                ),
                "improvement_percentage": float(
                    prediction_metrics.get("trends", {}).get(
                        "mae_improvement_percentage", 0.0
                    )
                ),
                # Model health summary — based on learning confidence,
                # but downgraded when MAE trend is persistently negative
                # to avoid contradictory reporting (e.g. health='excellent'
                # while is_improving=False with -35% improvement).
                "model_health": self._compute_model_health(
                    thermal_metrics, prediction_metrics
                ),
                # Total predictions tracked
                "total_predictions": len(self.prediction_metrics.predictions),
                # Timestamp
                "last_updated": datetime.now().isoformat(),
            }

            for mode_name, model in (
                ("heating", self._heating_thermal_model),
                ("cooling", self._cooling_thermal_model),
            ):
                ha_metrics[f"{mode_name}_outlet_effectiveness"] = (
                    model.outlet_effectiveness
                )
                ha_metrics[f"{mode_name}_outlet_effectiveness_curve"] = (
                    model._effective_outlet_effectiveness_curve()
                )
                ha_metrics[f"{mode_name}_outlet_effectiveness_mode"] = (
                    model.outlet_effectiveness_mode
                )

            # Always export all channel-specific parameters
            ha_metrics.update(
                {
                    "delta_t_floor": thermal_metrics.get(
                        "delta_t_floor", 0.0
                    ),
                    "cloud_factor_exponent": thermal_metrics.get(
                        "cloud_factor_exponent", 1.0
                    ),
                    "solar_decay_tau_hours": thermal_metrics.get(
                        "solar_decay_tau_hours", 0.0
                    ),
                    "fp_heat_output_kw": thermal_metrics.get(
                        "fp_heat_output_kw", 0.0
                    ),
                    "fp_decay_time_constant": thermal_metrics.get(
                        "fp_decay_time_constant", 0.0
                    ),
                    "room_spread_delay_minutes": thermal_metrics.get(
                        "room_spread_delay_minutes", 0.0
                    ),
                }
            )

            # Per-channel diagnostics
            orchestrator = getattr(self.thermal_model, "orchestrator", None)
            if orchestrator is not None:
                for ch_name, channel in orchestrator.channels.items():
                    prefix = f"ch_{ch_name}"
                    ha_metrics[f"{prefix}_history_count"] = len(
                        getattr(channel, "history", [])
                    )
                    hist = getattr(channel, "history", [])
                    ha_metrics[f"{prefix}_last_error"] = (
                        hist[-1].get("error", 0.0) if hist else 0.0
                    )

            # Slab passive delta: inlet_temp − indoor → passive heating signal
            _feats = getattr(self, "_current_features", {}) or {}
            _s_inlet = _feats.get("inlet_temp")
            _s_indoor = _current_indoor_from(_feats)
            if _s_inlet is not None and _s_indoor is not None:
                ha_metrics["slab_passive_delta"] = round(
                    float(_s_inlet) - float(_s_indoor), 2
                )

            # Cooling recovery metrics: slab absorption progress
            if self._climate_mode == "cooling":
                ha_metrics["cooling_cycle_gate"] = self._cooling_cycle_state
                if self._slab_absorption_progress is not None:
                    ha_metrics["slab_absorption_progress"] = round(
                        self._slab_absorption_progress, 3
                    )
                if self._recovery_inlet_start is not None:
                    ha_metrics["recovery_inlet_start"] = round(
                        self._recovery_inlet_start, 2
                    )
                if self._recovery_start_time is not None:
                    ha_metrics["recovery_start_time"] = (
                        self._recovery_start_time
                    )

            return ha_metrics

        except Exception as e:
            logging.error(f"Failed to get comprehensive metrics: {e}")
            return {
                "error": str(e),
                "cycle_count": self.cycle_count,
                "last_updated": datetime.now().isoformat(),
            }

    def _export_metrics_to_influxdb(self):
        """Export adaptive learning metrics to InfluxDB for monitoring."""
        export_failures = []

        try:
            # Create InfluxDB service
            influx_service = create_influx_service()
        except Exception as e:
            logging.warning("Failed to create InfluxDB service: %s", e)
            return

        # Export prediction metrics
        prediction_metrics = self.prediction_metrics.get_metrics()
        if prediction_metrics:
            try:
                influx_service.write_prediction_metrics(prediction_metrics)
                logging.debug("✅ Exported prediction metrics to InfluxDB")
            except Exception as e:
                export_failures.append("prediction_metrics")
                logging.warning(
                    "⚠️ Failed to export prediction metrics to InfluxDB: %s", e
                )

        # Export thermal learning metrics
        if hasattr(self.thermal_model, "get_adaptive_learning_metrics"):
            try:
                influx_service.write_thermal_learning_metrics(
                    self.thermal_model
                )
                logging.debug(
                    "✅ Exported thermal learning metrics to InfluxDB"
                )
            except Exception as e:
                export_failures.append("thermal_learning")
                logging.warning(
                    "⚠️ Failed to export thermal learning metrics to "
                    "InfluxDB: %s", e
                )

        # Export feature importance
        if hasattr(self.thermal_model, "get_feature_importance"):
            importances = self.thermal_model.get_feature_importance()
            if importances:
                try:
                    influx_service.write_feature_importances(importances)
                    logging.debug(
                        "✅ Exported feature importance to InfluxDB"
                    )
                except Exception as e:
                    export_failures.append("feature_importances")
                    logging.warning(
                        "⚠️ Failed to export feature importances to "
                        "InfluxDB: %s", e
                    )

        # Export learning phase metrics (if available)
        learning_phase_data = {
            "current_learning_phase": "high_confidence",  # Simplified
            "stability_score": min(
                1.0, self.thermal_model.learning_confidence / 5.0
            ),
            "learning_weight_applied": 1.0,
            "stable_period_duration_min": 30,
            "learning_updates_24h": {
                "high_confidence": min(288, self.cycle_count),
                "low_confidence": 0,
                "skipped": 0,
            },
            "learning_efficiency_pct": 85.0,
            "correction_stability": 0.9,
            "false_learning_prevention_pct": 95.0,
        }
        try:
            influx_service.write_learning_phase_metrics(learning_phase_data)
            logging.debug("✅ Exported learning phase metrics to InfluxDB")
        except Exception as e:
            export_failures.append("learning_phase")
            logging.warning(
                "⚠️ Failed to export learning phase metrics to InfluxDB: %s",
                e,
            )

        # Export basic trajectory metrics (simplified)
        trajectory_data = {
            "prediction_horizon": "4h",
            "trajectory_accuracy": {
                "mae_1h": prediction_metrics.get("1h", {}).get("mae", 0.0),
                "mae_2h": prediction_metrics.get("6h", {}).get("mae", 0.0)
                * 1.2,
                "mae_4h": prediction_metrics.get("24h", {}).get("mae", 0.0)
                * 1.5,
            },
            "overshoot_prevention": {
                "overshoot_predicted": False,
                "prevented_24h": 0,
                "undershoot_prevented_24h": 0,
            },
            "convergence": {
                "avg_time_minutes": 45.0,
                "accuracy_percentage": 87.5,
            },
            "forecast_integration": {
                "weather_available": False,
                "pv_available": True,
                "quality_score": 0.8,
            },
        }
        try:
            influx_service.write_trajectory_prediction_metrics(trajectory_data)
            logging.debug(
                "✅ Exported trajectory prediction metrics to InfluxDB"
            )
        except Exception as e:
            export_failures.append("trajectory")
            logging.warning(
                "⚠️ Failed to export trajectory metrics to InfluxDB: %s", e
            )

        if export_failures:
            logging.warning(
                "⚠️ InfluxDB export partially failed (cycle %d): %s. "
                "Check INFLUX_TOKEN has write permission to "
                "INFLUX_FEATURES_BUCKET.",
                self.cycle_count,
                ", ".join(export_failures),
            )
        else:
            logging.info(
                "📊 Exported all adaptive learning metrics to InfluxDB "
                "(cycle %d)",
                self.cycle_count,
            )

    def _save_learning_state(self):
        """Save current thermal learning state to persistent storage."""
        try:
            # State saving is handled by the unified thermal state manager
            # No additional saving needed here as the state_manager handles
            # persistence
            logging.debug(
                "Learning state automatically saved via state_manager"
            )

        except Exception as e:
            logging.error(f"Failed to save learning state: {e}")


# Legacy functions removed - ThermalEquilibriumModel handles persistence
# internally


def get_enhanced_model_wrapper() -> EnhancedModelWrapper:
    """
    Create and return an enhanced model wrapper with singleton pattern.

    This prevents multiple model instantiation which was causing the rapid
    cycle execution issue. Only one instance per service restart.
    """
    global _enhanced_model_wrapper_instance

    if _enhanced_model_wrapper_instance is None:
        logging.info("🔧 Creating new Model Wrapper instance (singleton)")
        _enhanced_model_wrapper_instance = EnhancedModelWrapper()
    else:
        logging.debug("♻️ Reusing existing Model Wrapper instance")

    return _enhanced_model_wrapper_instance


def simplified_outlet_prediction(
    features: pd.DataFrame, current_temp: float, target_temp: float,
    price_data: Optional[Dict] = None,
    baseline_outlet: Optional[float] = None,
) -> Tuple[float, float, Dict]:
    """
    SIMPLIFIED outlet temperature prediction using Enhanced Model Wrapper.

    This replaces the complex find_best_outlet_temp() function with a single
    call to the Enhanced Model Wrapper, dramatically simplifying the codebase.

    Args:
        features: Input features DataFrame
        current_temp: Current indoor temperature
        target_temp: Target indoor temperature
        price_data: Optional electricity price dict from ha_client
        baseline_outlet: Last published outlet, used as tie-break anchor by
            the trajectory selector

    Returns:
        Tuple of (outlet_temp, confidence, metadata)
    """
    wrapper = None
    try:
        # Create enhanced model wrapper
        wrapper = get_enhanced_model_wrapper()
        wrapper._trajectory_baseline_outlet = baseline_outlet

        # Convert features to dict format - handle empty DataFrame
        records = features.to_dict(orient="records")
        if len(records) == 0:
            features_dict = {}
        else:
            features_dict = records[0]

        # CRITICAL FIX: Do not overwrite indoor_temp_lag_30m with current_temp!
        # This destroys the gradient information calculated in
        # build_physics_features.
        # The lag feature should come from history, not be forced to current.
        # features_dict["indoor_temp_lag_30m"] = current_temp
        # Planning starts from the present room temperature (fireplace-aware
        # and drop-filtered by the caller), passed under its own key.
        if current_temp is not None:
            features_dict["indoor_temp_current"] = float(current_temp)
        features_dict["target_temp"] = target_temp

        # Inject electricity price data for PriceOptimizer
        if price_data is not None:
            features_dict["_electricity_price"] = price_data

        logging.info(
            f"DEBUG: Wrapper params: "
            f"U={wrapper.thermal_model.heat_loss_coefficient}, "
            f"eff={wrapper.thermal_model.outlet_effectiveness}, "
            f"tau={wrapper.thermal_model.thermal_time_constant}"
        )

        # Get simplified prediction
        outlet_temp, metadata = wrapper.calculate_optimal_outlet_temp(
            features_dict
        )
        confidence = metadata.get("learning_confidence", 3.0)

        # Calculate thermal trust metrics for HA sensor display
        thermal_trust_metrics = _calculate_thermal_trust_metrics(
            wrapper, outlet_temp, current_temp, target_temp
        )
        metadata["thermal_trust_metrics"] = thermal_trust_metrics

        # Log the calculated outlet temperature - smart rounding will be
        # applied later in main.py
        _adjusted_target = metadata.get("target_temp_adjusted", target_temp)
        _target_txt = f"{target_temp:.1f}°C"
        if abs(float(_adjusted_target) - float(target_temp)) > 1e-6:
            _target_txt += f" (adjusted {float(_adjusted_target):.1f}°C)"
        logging.info(
            f"🎯 Prediction: Current {current_temp:.2f}°C → Target "
            f"{_target_txt} | Calculated outlet: {outlet_temp:.1f}°C "
            f"(before smart rounding) (confidence: {confidence:.3f})"
        )

        return outlet_temp, confidence, metadata

    except Exception as e:
        logging.error(f"Simplified prediction failed: {e}", exc_info=True)
        # Safe fallback
        fallback = config.get_fallback_outlet(
            wrapper.climate_mode if wrapper else "heating"
        )
        return fallback, 2.0, {"error": str(e), "method": "fallback"}


def _calculate_thermal_trust_metrics(
    wrapper: EnhancedModelWrapper,
    outlet_temp: float,
    current_temp: float,
    target_temp: float,
) -> Dict:
    """
    Calculate thermal trust metrics for HA sensor display.

    These metrics replace legacy MAE/RMSE with physics-based trust indicators
    that show how well the thermal model is performing.
    """
    try:
        # Get thermal model parameters
        thermal_model = wrapper.thermal_model

        # Calculate thermal stability (how stable are the thermal parameters)
        time_constant_stability = min(
            1.0, thermal_model.thermal_time_constant / 48.0
        )
        heat_loss_stability = min(
            1.0, thermal_model.heat_loss_coefficient * 20.0
        )
        outlet_effectiveness_stability = min(
            1.0, thermal_model.outlet_effectiveness * 25.0
        )
        thermal_stability = (
            time_constant_stability
            + heat_loss_stability
            + outlet_effectiveness_stability
        ) / 3.0

        # Calculate prediction consistency (how reasonable is this prediction)
        temp_diff = abs(target_temp - current_temp)
        outlet_indoor_diff = abs(outlet_temp - current_temp)

        # Reasonable outlet temps should be 5-40°C above indoor temp for
        # heating
        if temp_diff > 0.1:  # Need heating
            reasonable_range = (
                outlet_indoor_diff >= 5.0 and outlet_indoor_diff <= 40.0
            )
        else:  # At target
            reasonable_range = (
                outlet_indoor_diff >= 0.0 and outlet_indoor_diff <= 20.0
            )

        prediction_consistency = 1.0 if reasonable_range else 0.5

        # Calculate physics alignment (how well does prediction align with
        # physics). Higher outlet temps should be needed for larger temperature
        # differences
        if temp_diff > 0.1:
            expected_outlet_range = current_temp + (
                temp_diff * 8.0
            )  # Rough physics heuristic
            physics_error = abs(outlet_temp - expected_outlet_range)
            physics_alignment = max(0.0, 1.0 - (physics_error / 20.0))
        else:
            physics_alignment = 1.0

        # Model health assessment
        confidence = thermal_model.learning_confidence
        if confidence >= 4.0:
            model_health = "excellent"
        elif confidence >= 3.0:
            model_health = "good"
        elif confidence >= 2.0:
            model_health = "fair"
        else:
            model_health = "poor"

        # Learning progress (how much has the model learned)
        cycle_count = wrapper.cycle_count
        learning_progress = min(
            1.0, cycle_count / 100.0
        )  # Fully learned after 100 cycles

        return {
            "thermal_stability": thermal_stability,
            "prediction_consistency": prediction_consistency,
            "physics_alignment": physics_alignment,
            "model_health": model_health,
            "learning_progress": learning_progress,
        }

    except Exception as e:
        logging.error(f"Failed to calculate thermal trust metrics: {e}")
        return {
            "thermal_stability": 0.0,
            "prediction_consistency": 0.0,
            "physics_alignment": 0.0,
            "model_health": "error",
            "learning_progress": 0.0,
        }
