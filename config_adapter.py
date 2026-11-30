#!/usr/bin/env python3
"""
ML Heating Add-on Configuration Adapter

Maps Home Assistant add-on configuration options to environment variables
for compatibility with the existing ML heating system.
"""

import json
import os
import shlex
import sys
from pathlib import Path
from datetime import datetime
import shutil

def log_info(message):
    """Log info message"""
    print(f"[INFO] {message}")


def log_warning(message):
    """Log warning message"""
    print(f"[WARNING] {message}")


def log_error(message):
    """Log error message"""
    print(f"[ERROR] {message}")


def load_addon_config():
    """Load Home Assistant add-on configuration"""
    try:
        with open('/data/options.json', 'r') as f:
            config = json.load(f)
        log_info("Add-on configuration loaded successfully")
        return config
    except FileNotFoundError:
        log_error("/data/options.json not found")
        sys.exit(1)
    except json.JSONDecodeError as e:
        log_error(f"Invalid JSON in options.json: {e}")
        sys.exit(1)

def setup_data_directories():
    """Create necessary data directories with proper permissions"""
    directories = [
        '/data/models',
        '/data/backups',
        '/data/logs',
        '/data/config',
        # /config/ml_heating is the default location for the unified thermal
        # state file in HA addon deployments (accessible via File Editor).
        # Created preemptively so the runtime can write to it on first start.
        '/config/ml_heating',
    ]

    for directory in directories:
        Path(directory).mkdir(parents=True, exist_ok=True)
        log_info(f"Created directory: {directory}")


def convert_addon_to_env(config):
    """Convert add-on options to environment variables for existing ML system.

    Maps every config.yaml option to the environment variable name expected by
    ``src/config.py``.  Keys that are not present in ``config`` are silently
    skipped so that both the legacy ``ml_heating`` / ``ml_heating_dev`` config
    schemas and the comprehensive ``ml_heating_underfloor`` schema work.
    """

    # ╔════════════════════════════════════════════════════════════════╗
    # ║  SYNC NOTICE: Every option in ml_heating_underfloor/config.yaml ║
    # ║  must have a corresponding env-var mapping below.               ║
    # ║  When adding or removing a config.yaml option, update this      ║
    # ║  function AND src/config.py to match.                           ║
    # ╚════════════════════════════════════════════════════════════════╝

    # Home Assistant API configuration (internal supervisor access)
    env_vars = {
        'HASS_URL': 'http://supervisor/core',
        'HASS_TOKEN': os.environ.get('SUPERVISOR_TOKEN', ''),

        # --- Core Entity Mappings (must match src/config.py variable names) --
        'TARGET_INDOOR_TEMP_ENTITY_ID': config.get(
            'target_indoor_temp_entity', ''
        ),
        'TARGET_INDOOR_TEMP_COOLING_ENTITY_ID': config.get(
            'target_indoor_temp_cooling_entity', ''
        ),
        'INDOOR_TEMP_ENTITY_ID': config.get('indoor_temp_entity', ''),
        'OUTDOOR_TEMP_ENTITY_ID': config.get('outdoor_temp_entity', ''),
        'HEATING_STATUS_ENTITY_ID': config.get('heating_control_entity', ''),
        'ACTUAL_OUTLET_TEMP_ENTITY_ID': config.get('outlet_temp_entity', ''),
        'INLET_TEMP_ENTITY_ID': config.get('inlet_temp_entity', ''),
        'FLOW_RATE_ENTITY_ID': config.get('flow_rate_entity', ''),
        'POWER_CONSUMPTION_ENTITY_ID': config.get(
            'power_consumption_entity', ''
        ),
        'THERMAL_POWER_ENTITY_ID': config.get(
            'thermal_power_entity', ''
        ),
        'THERMAL_POWER_SOURCE': config.get('thermal_power_source', 'spread'),
        'SPECIFIC_HEAT_CAPACITY': str(
            config.get('specific_heat_capacity', 4.186)
        ),
        'TARGET_OUTLET_TEMP_ENTITY_ID': config.get(
            'target_outlet_temp_entity', ''
        ),
        'ACTUAL_TARGET_OUTLET_TEMP_ENTITY_ID': config.get(
            'actual_target_outlet_temp_entity', ''
        ),
        'OPENWEATHERMAP_TEMP_ENTITY_ID': config.get(
            'openweathermap_temp_entity', ''
        ),
        'AVG_OTHER_ROOMS_TEMP_ENTITY_ID': config.get(
            'avg_other_rooms_temp_entity', ''
        ),
        'PV_FORECAST_ENTITY_ID': config.get('pv_forecast_entity', ''),
        'LIVING_ROOM_TEMP_ENTITY_ID': config.get(
            'living_room_temp_entity', ''
        ),

        # --- External Heat Sources ---
        'PV_POWER_ENTITY_ID': config.get('pv_power_entity', ''),
        'WIND_SPEED_ENTITY_ID': config.get('wind_speed_entity', ''),
        'SOLAR_CORRECTION_ENTITY_ID': config.get(
            'solar_correction_entity', ''
        ),
        'SOLAR_CORRECTION_DEFAULT_PERCENT': str(
            config.get('solar_correction_default_percent', 100.0)
        ),
        'SOLAR_CORRECTION_MIN_PERCENT': str(
            config.get('solar_correction_min_percent', 0.0)
        ),
        'SOLAR_CORRECTION_MAX_PERCENT': str(
            config.get('solar_correction_max_percent', 100.0)
        ),
        'FIREPLACE_STATUS_ENTITY_ID': config.get(
            'fireplace_status_entity', ''
        ),
        # tv_status_entity → TV_STATUS_ENTITY_ID (config.py name)
        'TV_STATUS_ENTITY_ID': config.get(
            'tv_status_entity',
            config.get('tv_power_entity', '')
        ),

        # --- Blocking Detection ---
        'DHW_STATUS_ENTITY_ID': config.get('dhw_status_entity', ''),
        'DEFROST_STATUS_ENTITY_ID': config.get('defrost_status_entity', ''),
        'DISINFECTION_STATUS_ENTITY_ID': config.get(
            'disinfection_status_entity', ''
        ),
        'DHW_BOOST_HEATER_STATUS_ENTITY_ID': config.get(
            'dhw_boost_heater_entity', ''
        ),

        # --- ML Learning Parameters ---
        'HISTORY_STEPS': str(config.get('history_steps', 6)),
        'HISTORY_STEP_MINUTES': str(config.get('history_step_minutes', 10)),
        'PREDICTION_HORIZON_STEPS': str(
            config.get('prediction_horizon_steps', 24)
        ),
        'TRAINING_LOOKBACK_HOURS': str(
            config.get('training_lookback_hours', 168)
        ),
        'PHYSICS_CALIBRATION_START_DATE': config.get(
            'physics_calibration_start_date', ''
        ),
        'COOLING_PHYSICS_CALIBRATION_START_DATE': config.get(
            'cooling_physics_calibration_start_date', ''
        ),
        'COOLING_PHYSICS_MIN_OUTDOOR_ROLLING_24H_C': str(
            config.get('cooling_physics_min_outdoor_rolling_24h_c', 16.0)
        ),
        'CYCLE_INTERVAL_MINUTES': str(
            config.get('cycle_interval_minutes', 10)
        ),
        'MAX_TEMP_CHANGE_PER_CYCLE': str(
            config.get('max_temp_change_per_cycle', 2)
        ),
        'TRAINING_DATA_SOURCE': config.get('training_data_source', 'auto'),

        # --- Safety Configuration ---
        'CLAMP_MIN_ABS': str(config.get('clamp_min_abs', 18.0)),
        'CLAMP_MAX_ABS': str(config.get('clamp_max_abs', 35.0)),

        # --- Cooling Mode ---
        'COOLING_CLAMP_MIN_ABS': str(
            config.get('cooling_clamp_min_abs', 18.0)
        ),
        'COOLING_CLAMP_MAX_ABS': str(
            config.get('cooling_clamp_max_abs', 24.0)
        ),
        'MIN_COOLING_DELTA_K': str(
            config.get('min_cooling_delta_k', 2.0)
        ),
        'COOLING_SHUTDOWN_MARGIN_K': str(
            config.get('cooling_shutdown_margin_k', 1.0)
        ),

        # --- InfluxDB Configuration ---
        # config.py expects INFLUX_URL (full URL), INFLUX_TOKEN, INFLUX_ORG,
        # INFLUX_BUCKET.  The underfloor config uses these directly.
        # Legacy ml_heating configs use influxdb_host/port; we build the URL.
        'INFLUX_VERSION': config.get('influx_version', 'v2'),
        'INFLUX_USERNAME': config.get('influx_username', ''),
        'INFLUX_PASSWORD': config.get('influx_password', ''),
        'INFLUX_URL': config.get(
            'influx_url',
            'http://{}:{}'.format(
                config.get('influxdb_host', 'a0d7b954-influxdb'),
                config.get('influxdb_port', 8086)
            )
        ),
        'INFLUX_TOKEN': config.get(
            'influx_token',
            config.get('influxdb_token', '')
        ),
        'INFLUX_ORG': config.get(
            'influx_org',
            config.get('influxdb_org', '')
        ),
        'INFLUX_BUCKET': config.get(
            'influx_bucket',
            config.get('influxdb_bucket', 'home_assistant')
        ),
        'INFLUX_FEATURES_BUCKET': config.get(
            'influx_features_bucket', 'ml_heating_features'
        ),
        'INFLUX_METRICS_EXPORT_INTERVAL_CYCLES': str(
            config.get('influx_metrics_export_interval_cycles', 5)
        ),

        # --- Add-on specific paths ---
        # unified_state_file defaults to /config/ml_heating/ so it is
        # accessible from the HA File Editor add-on (same directory as
        # configuration.yaml). Users can override via config option.
        'UNIFIED_STATE_FILE': config.get(
            'unified_state_file',
            '/config/ml_heating/unified_thermal_state.json'
        ),
        'UNIFIED_STATE_FILE_COOLING': config.get(
            'unified_state_file_cooling',
            '/config/ml_heating/unified_thermal_state_cooling.json'
        ),
        'HEAT_FORECAST_ENABLED': str(
            config.get('heat_forecast_enabled', False)
        ).lower(),
        'HEAT_FORECAST_INCLUDE_DHW': str(
            config.get('heat_forecast_include_dhw', True)
        ).lower(),
        'HEAT_FORECAST_SENSOR_ENTITY_ID': config.get(
            'heat_forecast_sensor_entity',
            'sensor.ml_heating_wp_load_forecast'
        ),
        'HEAT_FORECAST_STATE_FILE': config.get(
            'heat_forecast_state_file',
            '/config/ml_heating/heat_forecast_state.json'
        ),
        'HEAT_FORECAST_HORIZON_HOURS': str(
            config.get('heat_forecast_horizon_hours', 48)
        ),
        'HEAT_FORECAST_STEP_MINUTES': str(
            config.get('heat_forecast_step_minutes', 15)
        ),
        'HEAT_FORECAST_MAX_HEATING_KW': str(
            config.get('heat_forecast_max_heating_kw', 8.0)
        ),
        'HEAT_FORECAST_BASE_GAIN_KW': str(
            config.get('heat_forecast_base_gain_kw', 0.3)
        ),
        'HEAT_FORECAST_NEAR_CONTROLLER_ENABLED': str(
            config.get('heat_forecast_near_controller_enabled', False)
        ).lower(),
        'HEAT_FORECAST_NEAR_HOURS': str(
            config.get('heat_forecast_near_hours', 6.0)
        ),
        'HEAT_FORECAST_NEAR_BLEND_HOURS': str(
            config.get('heat_forecast_near_blend_hours', 2.0)
        ),
        'HEAT_FORECAST_LOOKAHEAD_HOURS': str(
            config.get('heat_forecast_lookahead_hours', 3.0)
        ),
        'HEAT_FORECAST_MAX_RAMP_KW_PER_STEP': str(
            config.get('heat_forecast_max_ramp_kw_per_step', 1.5)
        ),
        'HEAT_FORECAST_SMOOTHING_ENABLED': str(
            config.get('heat_forecast_smoothing_enabled', False)
        ).lower(),
        'HEAT_FORECAST_PV_GAP_MODE': str(
            config.get('heat_forecast_pv_gap_mode', 'daily_profile')
        ),
        'HEAT_FORECAST_COP_EXTRAPOLATION_MARGIN': str(
            config.get('heat_forecast_cop_extrapolation_margin', 0.3)
        ),
        'HEAT_FORECAST_FIREPLACE_DURATION_H': str(
            config.get('heat_forecast_fireplace_duration_h', 3.5)
        ),
        'HEAT_FORECAST_REUSE_PRICES': str(
            config.get('heat_forecast_reuse_prices', True)
        ).lower(),
        'HEAT_FORECAST_INFLUX_TIMEOUT_SECONDS': str(
            max(10, min(300, int(config.get(
                'heat_forecast_influx_timeout_seconds', 60
            ))))
        ),
        'HEAT_FORECAST_ANCHOR_MAX_GAP_MINUTES': str(config.get('heat_forecast_anchor_max_gap_minutes', 30)),
        'HEAT_FORECAST_ANCHOR_TOLERANCE_MINUTES': str(config.get('heat_forecast_anchor_tolerance_minutes', 5)),
        'HEAT_FORECAST_START_POWER_WINDOW_MINUTES': str(config.get('heat_forecast_start_power_window_minutes', 45)),
        'HEAT_FORECAST_START_POWER_CAP_FACTOR': str(config.get('heat_forecast_start_power_cap_factor', 1.5)),
        'HEAT_FORECAST_START_MAX_RUNTIME_HOURS': str(config.get('heat_forecast_start_max_runtime_hours', 3.0)),
        'HEAT_FORECAST_START_BLEND_HOURS': str(config.get('heat_forecast_start_blend_hours', 1.0)),
        'HEAT_FORECAST_BLOCK_HOLD_ENABLED': str(config.get('heat_forecast_block_hold_enabled', True)).lower(),
        'HEAT_FORECAST_BLOCK_HOLD_MAX_HOURS': str(config.get('heat_forecast_block_hold_max_hours', 3.0)),
        'HEAT_FORECAST_BLOCK_GRACE_MINUTES': str(config.get('heat_forecast_block_grace_minutes', 10)),
        'HEAT_FORECAST_BLOCK_PUBLISH_INTERVAL_SECONDS': str(config.get('heat_forecast_block_publish_interval_seconds', 120)),
        'COP_BIN_WIDTH_K': str(config.get('cop_bin_width_k', 2.0)),
        'COP_MAX_BIN_WEIGHT_SHARE': str(config.get('cop_max_bin_weight_share', 0.4)),
        'COP_ONLINE_CORRECTION_ENABLED': str(config.get('cop_online_correction_enabled', True)).lower(),
        'COP_ONLINE_CORRECTION_HOURS': str(config.get('cop_online_correction_hours', 36)),
        'COP_ONLINE_CORRECTION_LIMIT': str(config.get('cop_online_correction_limit', 0.2)),
        'COP_ONLINE_CORRECTION_MIN_HOURS': str(config.get('cop_online_correction_min_hours', 12)),
        'HEAT_FORECAST_SLOT0_WINDOW_MINUTES': str(config.get('heat_forecast_slot0_window_minutes', 45)),
        'HEAT_FORECAST_SLOT0_MEASURED_WEIGHT': str(config.get('heat_forecast_slot0_measured_weight', 0.5)),
        'HEAT_FORECAST_SLOT0_CAP_FACTOR': str(config.get('heat_forecast_slot0_cap_factor', 1.5)),
        'HEAT_FORECAST_SUM_STABILIZATION_ENABLED': str(config.get('heat_forecast_sum_stabilization_enabled', True)).lower(),
        'HEAT_FORECAST_SUM_BASELINE_BAND': str(config.get('heat_forecast_sum_baseline_band', 0.15)),
        'HEAT_FORECAST_SUM_SMOOTHING_ALPHA': str(config.get('heat_forecast_sum_smoothing_alpha', 0.5)),
        'HEAT_FORECAST_SUM_HYSTERESIS': str(config.get('heat_forecast_sum_hysteresis', 0.03)),
        'HEAT_FORECAST_MIN_CALIBRATION_HOURS': str(
            max(1, int(config.get('heat_forecast_min_calibration_hours', 48)))
        ),
        'HEAT_FORECAST_ELECTRICITY_COUNTER_ENTITY_ID': config.get(
            'heat_forecast_electricity_counter_entity', ''
        ),
        'HEAT_FORECAST_THERMAL_COUNTER_ENTITY_ID': config.get(
            'heat_forecast_thermal_counter_entity', ''
        ),
        'HEAT_FORECAST_DHW_COUNTER_ENTITY_ID': config.get(
            'heat_forecast_dhw_counter_entity', ''
        ),
        'HEAT_FORECAST_STANDBY_COUNTER_ENTITY_ID': config.get(
            'heat_forecast_standby_counter_entity', ''
        ),
        'HEAT_FORECAST_DEFROST_ELECTRICITY_COUNTER_ENTITY_ID': config.get(
            'heat_forecast_defrost_electricity_counter_entity', ''
        ),
        'HEAT_FORECAST_DEFROST_THERMAL_COUNTER_ENTITY_ID': config.get(
            'heat_forecast_defrost_thermal_counter_entity', ''
        ),
        'COP_CALIBRATION_ENABLED': str(
            config.get('cop_calibration_enabled', False)
        ).lower(),
        'COP_DEFROST_HANDLING': config.get('cop_defrost_handling', 'net'),
        'COP_DEFROST_EL_IN_HEATING_COUNTER': config.get(
            'cop_defrost_el_in_heating_counter', 'true'
        ),
        'COP_DEFROST_BLEND_COLD_RUN_HOURS': str(
            config.get('cop_defrost_blend_cold_run_hours', 100)
        ),
        'DEFROST_DEFAULT_HEAT_FRACTION': str(
            config.get('defrost_default_heat_fraction', 0.08)
        ),
        'DEFROST_DEFAULT_EL_FRACTION': str(
            config.get('defrost_default_el_fraction', 0.06)
        ),
        'COP_HALF_LIFE_DAYS': str(config.get('cop_half_life_days', 45)),
        'COP_MIN_HOURS_PER_BIN': str(
            config.get('cop_min_hours_per_bin', 2)
        ),
        'COP_START_INTERCEPT': str(config.get('cop_start_intercept', 5.0)),
        'COP_START_SLOPE': str(config.get('cop_start_slope', 0.2)),
        'COP_MIN_VALUE': str(config.get('cop_min_value', 1.5)),
        'COP_MAX_VALUE': str(config.get('cop_max_value', 10.0)),
        'STANDBY_DEFAULT_KW': str(config.get('standby_default_kw', 0.05)),
        'CALIBRATION_BASELINE_FILE': config.get(
            'calibration_baseline_file', '/data/calibrated_baseline.json'
        ),
        'BACKUP_DIR': '/data/backups',
        'LOG_FILE_PATH': '/data/logs/ml_heating.log',

        # --- Performance Tuning ---
        'CONFIDENCE_THRESHOLD': str(
            config.get('confidence_threshold', 2.0)
        ),
        'TRAJECTORY_STEPS': str(config.get('trajectory_steps', 4)),
        'GRACE_PERIOD_MAX_MINUTES': str(
            config.get('grace_period_max_minutes', 15)
        ),
        'GRACE_STAGNATION_WINDOW_MINUTES': str(
            config.get('grace_stagnation_window_minutes', 4.0)
        ),
        'GRACE_STAGNATION_MIN_DROP_K': str(
            config.get('grace_stagnation_min_drop_k', 0.3)
        ),
        'DEFROST_RECOVERY_GRACE_MINUTES': str(
            config.get('defrost_recovery_grace_minutes', 45)
        ),
        'BLOCKING_POLL_INTERVAL_SECONDS': str(
            config.get('blocking_poll_interval_seconds', 60)
        ),
        'TREND_DECAY_TAU_HOURS': str(
            config.get('trend_decay_tau_hours', 1.5)
        ),
        'TRAJECTORY_BIAS_MODE': str(
            config.get('trajectory_bias_mode', 'shadow')
        ),
        'TRAJECTORY_BIAS_ALPHA': str(
            config.get('trajectory_bias_alpha', 0.3)
        ),
        'TRAJECTORY_BIAS_CAP_K': str(
            config.get('trajectory_bias_cap_k', 1.5)
        ),
        'TRAJECTORY_BIAS_MIN_SAMPLES': str(
            config.get('trajectory_bias_min_samples', 3)
        ),
        'TRAJECTORY_BIAS_FIT_SPACING_H': str(
            config.get('trajectory_bias_fit_spacing_h', 0.5)
        ),
        'TRAJECTORY_COMPARISON_EXPORT': str(
            config.get('trajectory_comparison_export', True)
        ).lower(),
        'TWO_NODE_MODE': str(
            config.get('two_node_mode', 'off')
        ),
        'TWO_NODE_CR': str(
            config.get('two_node_cr', 24.4607)
        ),
        'TWO_NODE_CS': str(
            config.get('two_node_cs', 4.2857)
        ),
        'TWO_NODE_R': str(
            config.get('two_node_r', 1.1068)
        ),
        'TWO_NODE_U': str(
            config.get('two_node_u', 0.1307)
        ),
        'TWO_NODE_GPV': str(
            config.get('two_node_gpv', 0.7783)
        ),
        'TWO_NODE_BL': str(
            config.get('two_node_bl', 0.3819)
        ),
        'TWO_NODE_GFP': str(
            config.get('two_node_gfp', 1.1828)
        ),
        'TWO_NODE_Q0': str(
            config.get('two_node_q0', 0.1521)
        ),
        'TWO_NODE_S0': str(
            config.get('two_node_s0', 0.4722)
        ),
        'TWO_NODE_ETA': str(
            config.get('two_node_eta', 1.0)
        ),
        'TWO_NODE_FLOW_LPM': str(
            config.get('two_node_flow_lpm', 13.2)
        ),
        'TWO_NODE_HORIZON_HOURS': str(
            config.get('two_node_horizon_hours', 12)
        ),
        'TWO_NODE_DISTURBANCE_SIGMA_KW': str(
            config.get('two_node_disturbance_sigma_kw', 0.001)
        ),
        'TWO_NODE_DISTURBANCE_DECAY_HOURS': str(
            config.get('two_node_disturbance_decay_hours', 3.0)
        ),
        'TWO_NODE_CASCADE_KP': str(
            config.get('two_node_cascade_kp', 2.0)
        ),
        'TWO_NODE_CASCADE_TI_HOURS': str(
            config.get('two_node_cascade_ti_hours', 0.0)
        ),
        'TWO_NODE_CASCADE_SLAB_HOURS': str(
            config.get('two_node_cascade_slab_hours', 2.5)
        ),
        'TWO_NODE_FIT_ENABLED': str(
            config.get('two_node_fit_enabled', True)
        ).lower(),
        'TWO_NODE_FIT_TIME': str(
            config.get('two_node_fit_time', '03:15')
        ),
        'TWO_NODE_FIT_WINDOW_DAYS': str(
            config.get('two_node_fit_window_days', 60)
        ),
        'TWO_NODE_FIT_VALIDATION_DAYS': str(
            config.get('two_node_fit_validation_days', 4)
        ),
        'TWO_NODE_FIT_MAX_STEP': str(
            config.get('two_node_fit_max_step', 0.15)
        ),
        'TWO_NODE_PARAMS_SOURCE': str(
            config.get('two_node_params_source', 'config')
        ),
        'SUN_PROTECTION_ENTITY_ID': str(
            config.get('sun_protection_entity', '')
        ),

        # --- Shadow Mode ---
        'SHADOW_MODE': str(config.get('shadow_mode', False)).lower(),
        'ML_HEATING_CONTROL_ENTITY_ID': config.get(
            'ml_heating_control_entity', 'input_boolean.ml_heating'
        ),

        # --- Logging and Development ---
        'LOG_LEVEL': config.get('log_level', 'INFO'),
        'DEBUG': '1' if config.get('debug', False) else '0',
        'ENABLE_DEV_API': str(config.get('enable_dev_api', False)),
        'DEV_API_KEY': config.get('dev_api_key', ''),

        # --- Dashboard ---
        'DASHBOARD_UPDATE_INTERVAL': str(
            config.get('dashboard_update_interval', 30)
        ),
        'SHOW_ADVANCED_METRICS': str(
            config.get('show_advanced_metrics', True)
        ),
        'DASHBOARD_THEME': config.get('dashboard_theme', 'auto'),

        # --- Model Management ---
        'AUTO_BACKUP_ENABLED': str(config.get('auto_backup_enabled', True)),
        'BACKUP_RETENTION_DAYS': str(config.get('backup_retention_days', 30)),

        # --- Thermal Model Parameters ---
        # Defaults are calibrated baseline values used when no calibration
        # file or unified thermal state file is available.
        'THERMAL_TIME_CONSTANT': str(
            config.get('thermal_time_constant', 4.390554703745845)
        ),
        'HEAT_LOSS_COEFFICIENT': str(
            config.get('heat_loss_coefficient', 0.1245214561975565)
        ),
        'OUTLET_EFFECTIVENESS': str(
            config.get('outlet_effectiveness', 0.9526723072021629)
        ),
        'OUTLET_EFFECTIVENESS_MODE': str(
            config.get('outlet_effectiveness_mode', 'scalar')
        ),
        'OUTDOOR_COUPLING': str(config.get('outdoor_coupling', 0.3)),
        'THERMAL_BRIDGE_FACTOR': str(
            config.get('thermal_bridge_factor', 0.1)
        ),
        'EQUILIBRIUM_RATIO': str(config.get('equilibrium_ratio', 0.17)),
        'TOTAL_CONDUCTANCE': str(config.get('total_conductance', 0.8)),
        'SLAB_TIME_CONSTANT_HOURS': str(
            config.get('slab_time_constant_hours', 3.19)
        ),
        'SOLAR_LAG_MINUTES': str(config.get('solar_lag_minutes', 45.0)),
        'CLOUD_CORRECTION_MIN_FACTOR': str(
            config.get('cloud_correction_min_factor', 0.1)
        ),

        # --- External Heat Source Weights ---
        'PV_HEAT_WEIGHT': str(
            config.get('pv_heat_weight', 0.0020704649305198215)
        ),
        'FIREPLACE_HEAT_WEIGHT': str(
            config.get('fireplace_heat_weight', 0.387)
        ),
        'TV_HEAT_WEIGHT': str(config.get('tv_heat_weight', 0.35)),
        'DELTA_T_FLOOR': str(config.get('delta_t_floor', 2.3)),
        'FP_DECAY_TIME_CONSTANT': str(
            config.get('fp_decay_time_constant', 3.9144707244638868)
        ),
        'ROOM_SPREAD_DELAY_MINUTES': str(
            config.get('room_spread_delay_minutes', 18.0)
        ),
        'CLOUD_FACTOR_EXPONENT': str(
            config.get('cloud_factor_exponent', 1.0)
        ),
        'SOLAR_DECAY_TAU_HOURS': str(
            config.get('solar_decay_tau_hours', 1.0)
        ),

        'BUILDING_CURVE_ENABLED': str(
            config.get('building_curve_enabled', True)
        ),
        'BUILDING_CURVE_POLY_DEGREE': str(
            config.get('building_curve_poly_degree', 4)
        ),
        'BUILDING_BALANCE_METHOD': str(
            config.get('building_balance_method', 'measured_with_fallback')
        ),
        'BUILDING_BALANCE_WINDOW_HOURS': str(
            config.get('building_balance_window_hours', 24)
        ),
        'BUILDING_BALANCE_MIN_PROVISIONAL_HOURS': str(
            config.get('building_balance_min_provisional_hours', 6.0)
        ),
        'BUILDING_BALANCE_FULL_COVERAGE_FRACTION': str(
            config.get('building_balance_full_coverage_fraction', 0.9)
        ),
        'BUILDING_BALANCE_MAX_INTERVAL_MINUTES': str(
            config.get('building_balance_max_interval_minutes', 30)
        ),
        'BUILDING_BALANCE_STORAGE_ENABLED': str(
            config.get('building_balance_storage_enabled', True)
        ).lower(),
        'BUILDING_BALANCE_CAPACITY_MODE': str(
            config.get('building_balance_capacity_mode', 'model')
        ),
        'BUILDING_BALANCE_ROOM_CAPACITY_KWH_PER_K': str(
            config.get('building_balance_room_capacity_kwh_per_k', 5.0)
        ),
        'BUILDING_BALANCE_SLAB_CAPACITY_KWH_PER_K': str(
            config.get('building_balance_slab_capacity_kwh_per_k', 4.0)
        ),
        'BUILDING_BALANCE_DHW_INTERVALS': str(
            config.get('building_balance_dhw_intervals', 'zero_floor_power')
        ),
        'BUILDING_BALANCE_HVAC_OFF_MIN_SAMPLES': str(
            config.get('building_balance_hvac_off_min_samples', 3)
        ),
        'BUILDING_BALANCE_HVAC_OFF_MIN_WINDOW_HOURS': str(
            config.get('building_balance_hvac_off_min_window_hours', 2.0)
        ),
        'BUILDING_BALANCE_HVAC_OFF_MAX_GAP_MINUTES': str(
            config.get('building_balance_hvac_off_max_gap_minutes', 60)
        ),
        'BUILDING_BALANCE_HVAC_OFF_MAX_INDOOR_DRIFT_60M': str(
            config.get('building_balance_hvac_off_max_indoor_drift_60m', 0.25)
        ),
        'BUILDING_BALANCE_HVAC_OFF_MAX_HVAC_POWER_KW': str(
            config.get('building_balance_hvac_off_max_hvac_power_kw', 0.1)
        ),
        'BUILDING_BALANCE_HVAC_OFF_MAX_GAIN_KW': str(
            config.get('building_balance_hvac_off_max_gain_kw', 5.0)
        ),
        'BUILDING_BALANCE_HVAC_OFF_MAX_SPREAD_K': str(
            config.get('building_balance_hvac_off_max_spread_k', 2.0)
        ),

        # --- Thermal Power Gate Thresholds ---
        'HEATING_MIN_THERMAL_POWER_KW': str(
            config.get('heating_min_thermal_power_kw', 0.5)
        ),
        'COOLING_MIN_THERMAL_POWER_KW': str(
            config.get('cooling_min_thermal_power_kw', -0.5)
        ),
        'HP_ACTIVE_MIN_POWER_KW': str(
            config.get('hp_active_min_power_kw', 0.05)
        ),

        # --- Adaptive Learning Parameters ---
        'ADAPTIVE_LEARNING_RATE': str(
            config.get('adaptive_learning_rate', 0.01)
        ),
        'MIN_LEARNING_RATE': str(config.get('min_learning_rate', 0.001)),
        'MAX_LEARNING_RATE': str(config.get('max_learning_rate', 0.01)),
        'LEARNING_CONFIDENCE': str(config.get('learning_confidence', 3.0)),
        'RECENT_ERRORS_WINDOW': str(
            config.get('recent_errors_window', 10)
        ),
        'LEARNING_DEAD_ZONE': str(config.get('learning_dead_zone', 0.01)),
        'PV_LEARNING_THRESHOLD': str(
            config.get('pv_learning_threshold', 50)
        ),

        # --- Hybrid Learning Strategy ---
        'HYBRID_LEARNING_ENABLED': str(
            config.get('hybrid_learning_enabled', True)
        ).lower(),
        'STABILITY_CLASSIFICATION_ENABLED': str(
            config.get('stability_classification_enabled', True)
        ).lower(),
        'HIGH_CONFIDENCE_WEIGHT': str(
            config.get('high_confidence_weight', 1.0)
        ),
        'LOW_CONFIDENCE_WEIGHT': str(
            config.get('low_confidence_weight', 0.3)
        ),
        'LEARNING_PHASE_SKIP_WEIGHT': str(
            config.get('learning_phase_skip_weight', 0.0)
        ),

        # --- Prediction Metrics ---
        'PREDICTION_METRICS_ENABLED': str(
            config.get('prediction_metrics_enabled', True)
        ).lower(),
        'METRICS_WINDOW_1H': str(config.get('metrics_window_1h', 12)),
        'METRICS_WINDOW_6H': str(config.get('metrics_window_6h', 72)),
        'METRICS_WINDOW_24H': str(config.get('metrics_window_24h', 288)),
        'PREDICTION_ACCURACY_THRESHOLD': str(
            config.get('prediction_accuracy_threshold', 0.3)
        ),
        'MAE_ENTITY_ID': config.get('mae_entity', 'sensor.ml_model_mae'),
        'RMSE_ENTITY_ID': config.get('rmse_entity', 'sensor.ml_model_rmse'),

        # --- Trajectory Prediction ---
        'TRAJECTORY_PREDICTION_ENABLED': str(
            config.get('trajectory_prediction_enabled', True)
        ).lower(),
        'WEATHER_FORECAST_INTEGRATION': str(
            config.get('weather_forecast_integration', True)
        ).lower(),
        'PV_FORECAST_INTEGRATION': str(
            config.get('pv_forecast_integration', True)
        ).lower(),
        'SOLAR_CORRECTION_ENABLED': str(
            config.get('solar_correction_enabled', True)
        ).lower(),
        'CLOUD_COVER_CORRECTION_ENABLED': str(
            config.get('cloud_cover_correction_enabled', False)
        ).lower(),
        'OVERSHOOT_DETECTION_ENABLED': str(
            config.get('overshoot_detection_enabled', True)
        ).lower(),

        # --- Multi-Lag Learning ---
        'ENABLE_MULTI_LAG_LEARNING': str(
            config.get('enable_multi_lag_learning', True)
        ).lower(),
        'PV_LAG_STEPS': str(config.get('pv_lag_steps', 4)),
        'FIREPLACE_LAG_STEPS': str(config.get('fireplace_lag_steps', 4)),
        'TV_LAG_STEPS': str(config.get('tv_lag_steps', 2)),

        # --- Seasonal Adaptation ---
        'ENABLE_SEASONAL_ADAPTATION': str(
            config.get('enable_seasonal_adaptation',
                       config.get('seasonal_learning_enabled', True))
        ).lower(),
        'SEASONAL_LEARNING_RATE': str(
            config.get('seasonal_learning_rate', 0.01)
        ),
        'MIN_SEASONAL_SAMPLES': str(
            config.get('min_seasonal_samples', 100)
        ),

        # --- Summer Learning ---
        'ENABLE_SUMMER_LEARNING': str(
            config.get('enable_summer_learning', True)
        ).lower(),

        # --- Historical Calibration ---
        'STABILITY_TEMP_CHANGE_THRESHOLD': str(
            config.get('stability_temp_change_threshold', 0.1)
        ),
        'MIN_STABLE_PERIOD_MINUTES': str(
            config.get('min_stable_period_minutes', 30)
        ),
        'OPTIMIZATION_METHOD': config.get('optimization_method', 'L-BFGS-B'),
        'PV_CALIBRATION_INDOOR_CEILING': str(
            config.get('pv_calibration_indoor_ceiling', 23.0)
        ),

        # --- HLC Validation Gates ---
        'HLC_PV_MAX_W': str(
            config.get('hlc_pv_max_w', 50.0)
        ),
        'HLC_MAX_INDOOR_DELTA': str(
            config.get('hlc_max_indoor_delta', 0.3)
        ),
        'HLC_MAX_TREND': str(
            config.get('hlc_max_trend', 0.2)
        ),
        'HLC_OUTDOOR_TEMP_MIN': str(
            config.get('hlc_outdoor_temp_min', -10.0)
        ),
        'HLC_OUTDOOR_TEMP_MAX': str(
            config.get('hlc_outdoor_temp_max', 15.0)
        ),
        'HLC_MIN_HEATING_DEMAND_K': str(
            config.get('hlc_min_heating_demand_k', 1.0)
        ),

        # --- Historical HLC Calibration ---
        'HLC_CALIBRATION_LOOKBACK_HOURS': str(
            config.get('hlc_calibration_lookback_hours', 720)
        ),
        'HLC_CALIBRATION_MIN_PERIODS': str(
            config.get('hlc_calibration_min_periods', 20)
        ),
        'HLC_WINDOW_SIZE_ROWS': str(
            config.get('hlc_window_size_rows', 12)
        ),
        'HLC_MIN_FLOW_RATE_LPM': str(
            config.get('hlc_min_flow_rate_lpm', 0.5)
        ),
        'HLC_REGRESSION_INTERCEPT': str(
            config.get('hlc_regression_intercept', False)
        ).lower(),

        # --- Delta Forecast Calibration ---
        'ENABLE_DELTA_FORECAST_CALIBRATION': str(
            config.get('enable_delta_forecast_calibration', True)
        ).lower(),
        'DELTA_CALIBRATION_MAX_OFFSET': str(
            config.get('delta_calibration_max_offset', 10.0)
        ),

        # --- Learning History ---
        'MAX_PREDICTION_HISTORY': str(
            config.get('max_prediction_history', 700)
        ),
        'MAX_PARAMETER_HISTORY': str(
            config.get('max_parameter_history', 700)
        ),

        # --- Indoor Trend Protection ---
        'INDOOR_COOLING_TREND_THRESHOLD': str(
            config.get('indoor_cooling_trend_threshold', -0.05)
        ),
        'INDOOR_COOLING_DAMPING_FACTOR': str(
            config.get('indoor_cooling_damping_factor', 0.3)
        ),
        'INDOOR_WARMING_TREND_THRESHOLD': str(
            config.get('indoor_warming_trend_threshold', 0.10)
        ),
        'INDOOR_WARMING_DAMPING_FACTOR': str(
            config.get('indoor_warming_damping_factor', 0.3)
        ),

        # --- Heat Source Channels ---
        'ENABLE_HEAT_SOURCE_CHANNELS': str(
            config.get('enable_heat_source_channels', True)
        ).lower(),
        'ENABLE_MIXED_SOURCE_ATTRIBUTION': str(
            config.get('enable_mixed_source_attribution', False)
        ).lower(),
        'PV_ROOM_DECAY_MULTIPLIER': str(
            config.get('pv_room_decay_multiplier', 3.0)
        ),
        'DECAY_CANCEL_MARGIN': str(
            config.get('decay_cancel_margin', 0.1)
        ),

        # --- Electricity Price Optimization ---
        'ELECTRICITY_PRICE_ENABLED': str(
            config.get('electricity_price_enabled', False)
        ).lower(),
        'PRICE_CHEAP_PERCENTILE': str(
            config.get('price_cheap_percentile', 33)
        ),
        'PRICE_EXPENSIVE_PERCENTILE': str(
            config.get('price_expensive_percentile', 67)
        ),
        'PRICE_TARGET_OFFSET': str(
            config.get('price_target_offset', 0.2)
        ),
        'PRICE_EXPENSIVE_OVERSHOOT': str(
            config.get('price_expensive_overshoot', 0.2)
        ),
        'PRICE_CACHE_REFRESH_MINUTES': str(
            config.get('price_cache_refresh_minutes', 60)
        ),
        'PRICE_COST_MODE_ENABLED': str(
            config.get('price_cost_mode_enabled', False)
        ).lower(),
        'PRICE_COST_DISABLE_OVERSHOOT_CORRECTION': str(
            config.get('price_cost_disable_overshoot_correction', False)
        ).lower(),
        'FEED_IN_TARIFF_EUR_KWH': str(
            config.get('feed_in_tariff_eur_kwh', 0.079)
        ),
        'PRICE_BAND_UP_C': str(config.get('price_band_up_c', 0.5)),
        'PRICE_BAND_DOWN_C': str(config.get('price_band_down_c', 0.2)),
        'PRICE_COST_LOOKAHEAD_HOURS': str(
            config.get('price_cost_lookahead_hours', 24)
        ),
        'PRICE_COST_MIN_SPREAD_EUR_KWH': str(
            config.get('price_cost_min_spread_eur_kwh', 0.02)
        ),
        'PRICE_COST_MAX_OVERSHOOT_K': str(
            config.get('price_cost_max_overshoot_k', 0.0)
        ),
        'PRICE_COST_HOUSEHOLD_POWER_OFFSET_KW': str(
            config.get('price_cost_household_power_offset_kw', 0.7)
        ),
        'PRICE_COST_PRICE_LOOKAHEAD_HOURS': str(
            config.get('price_cost_price_lookahead_hours', 3)
        ),
        'PRICE_COST_PV_LOOKAHEAD_HOURS': str(
            config.get('price_cost_pv_lookahead_hours', 3)
        ),
        'PRICE_COST_PV_TARGET_OFFSET_K': str(
            config.get('price_cost_pv_target_offset_k', 0.5)
        ),
        'HP_START_ESTIMATE_ENABLED': str(
            config.get('hp_start_estimate_enabled', False)
        ).lower(),
        'HP_START_ESTIMATE_HEATING_ENTITY_ID': str(
            config.get('hp_start_estimate_heating_entity_id', '') or ''
        ),
        'HP_START_ESTIMATE_COOLING_ENTITY_ID': str(
            config.get('hp_start_estimate_cooling_entity_id', '') or ''
        ),
        'HP_START_ESTIMATE_HEATING_RUNTIME_ENTITY_ID': str(
            config.get('hp_start_estimate_heating_runtime_entity_id', '')
            or ''
        ),
        'HP_START_ESTIMATE_COOLING_RUNTIME_ENTITY_ID': str(
            config.get('hp_start_estimate_cooling_runtime_entity_id', '')
            or ''
        ),
        'HEAT_FORECAST_RAMP_START_FROM_MEASURED': str(
            config.get('heat_forecast_ramp_start_from_measured', False)
        ).lower(),
        'HP_START_ESTIMATE_MAX_AGE_MIN': str(
            config.get('hp_start_estimate_max_age_min', 5)
        ),
        'HP_START_ESTIMATE_MIN_CONFIDENCE': str(
            config.get('hp_start_estimate_min_confidence', 0.3)
        ),
        'HP_START_ESTIMATE_REQUIRED_OFFSET_K': str(
            config.get('hp_start_estimate_required_offset_k', 0.0)
        ),
        'HP_START_ESTIMATE_USE_FOR_FORECAST': str(
            config.get('hp_start_estimate_use_for_forecast', False)
        ).lower(),
        'HP_START_ESTIMATE_USE_FOR_TRAJECTORY': str(
            config.get('hp_start_estimate_use_for_trajectory', False)
        ).lower(),
        'HP_START_ESTIMATE_USE_FOR_LEARNING': str(
            config.get('hp_start_estimate_use_for_learning', False)
        ).lower(),
        'HP_START_ESTIMATE_USE_FOR_GRACE': str(
            config.get('hp_start_estimate_use_for_grace', False)
        ).lower(),
        'HP_POWER_MIN_SAMPLES': str(
            config.get('hp_power_min_samples', 1)
        ),
        'HP_EXPECTED_POWER_FALLBACK_KW': str(
            config.get('hp_expected_power_fallback_kw', 1.5)
        ),
        'HP_POWER_WINDOW_HOURS': str(
            config.get('hp_power_window_hours', 6)
        ),
        'HP_POWER_MIN_ON_W': str(config.get('hp_power_min_on_w', 300)),
        'PV_SURPLUS_CHEAP_ENABLED': str(
            config.get('pv_surplus_cheap_enabled', False)
        ).lower(),
        'PV_SURPLUS_CHEAP_THRESHOLD_W': str(
            config.get('pv_surplus_cheap_threshold_w', 3000)
        ),
        'SETPOINT_HOLD_ENABLED': str(
            config.get('setpoint_hold_enabled', True)
        ).lower(),
        'MIN_SETPOINT_HOLD_CYCLES': str(
            config.get('min_setpoint_hold_cycles', 4)
        ),
        'MAX_SETPOINT_HOLD_CYCLES': str(
            config.get('max_setpoint_hold_cycles', 20)
        ),
        'TRAJECTORY_SEARCH_ERROR_MODE': config.get(
            'trajectory_search_error_mode', 'horizon_end'
        ),
        'TRAJECTORY_SEARCH_EARLY_STEPS': str(
            config.get('trajectory_search_early_steps', 4)
        ),

        # --- Forecast-Driven Trajectory Mode ---
        'PV_TRAJ_MIN_STEPS': str(
            config.get('pv_traj_min_steps', 2)
        ),
        'PV_TRAJ_MAX_STEPS': str(
            config.get('pv_traj_max_steps', 12)
        ),
        'PV_TRAJ_FORECAST_MODE_ENABLED': str(
            config.get('pv_traj_forecast_mode_enabled', False)
        ).lower(),
        'PV_TRAJ_THRESHOLD_W': str(
            config.get('pv_traj_threshold_w', 3000.0)
        ),
        'PV_TRAJ_ZERO_W': str(
            config.get('pv_traj_zero_w', 50.0)
        ),
        'PV_TRAJ_DISABLE_PRICE_IN_FORECAST_MODE': str(
            config.get('pv_traj_disable_price_in_forecast_mode', True)
        ).lower(),
        'PV_TRAJ_FORECAST_RESCUE_ENABLED': str(
            config.get('pv_traj_forecast_rescue_enabled', True)
        ).lower(),
        'PV_TRAJ_RESCUE_MIN_HOURS': str(
            config.get('pv_traj_rescue_min_hours', 1)
        ),
        'PV_TRAJ_HEATING_TARGET_OFFSET': str(
            config.get('pv_traj_heating_target_offset', 0.2)
        ),
        'PV_TRAJ_DISABLE_OVERSHOOT_CORRECTION': str(
            config.get('pv_traj_disable_overshoot_correction', False)
        ).lower(),

        # --- Outlet Smoothing ---
        'SMART_ROUNDING_ENABLED': str(
            config.get('smart_rounding_enabled', True)
        ).lower(),
        'OUTLET_SMOOTHING_ALPHA': str(
            config.get('outlet_smoothing_alpha', 0.3)
        ),
        'OUTLET_SMOOTHING_BYPASS': str(
            config.get('outlet_smoothing_bypass', 2.0)
        ),
        'OUTLET_SEARCH_MIN_SENSITIVITY': str(
            config.get('outlet_search_min_sensitivity', 0.1)
        ),
        'OUTLET_REFERENCE_ENABLED': str(
            config.get('outlet_reference_enabled', True)
        ).lower(),
        'OUTLET_REFERENCE_ALWAYS_ACTIVE': str(
            config.get('outlet_reference_always_active', True)
        ).lower(),
        'OUTLET_REFERENCE_LAMBDA': str(
            config.get('outlet_reference_lambda', 0.01)
        ),
        'OUTLET_REFERENCE_BAND_K': str(
            config.get('outlet_reference_band_k', 2.0)
        ),
        'OUTLET_REFERENCE_DEMAND_EXTRA_K': str(
            config.get('outlet_reference_demand_extra_k', 4.0)
        ),
        'OUTLET_DEMAND_DEFICIT_K': str(
            config.get('outlet_demand_deficit_k', 0.3)
        ),
        'OUTLET_DEMAND_TREND_K_PER_H': str(
            config.get('outlet_demand_trend_k_per_h', 0.1)
        ),
        'OUTLET_CALM_SLEW_K': str(config.get('outlet_calm_slew_k', 1.0)),
        'OUTLET_HYSTERESIS_K': str(config.get('outlet_hysteresis_k', 0.3)),
        'FD_NEWTON_MIN_SENSITIVITY': str(
            config.get('fd_newton_min_sensitivity', 0.1)
        ),

        # --- Heating Correction Mode ---
        'HEATING_CORRECTION_MODE': config.get(
            'heating_correction_mode', 'legacy'
        ),

        # --- Pre-Cooling (Predictive Overheating Prevention) ---
        'PRE_COOL_ENABLED': str(
            config.get('pre_cool_enabled', True)
        ).lower(),
        'PRE_COOL_TRIGGER_MARGIN_K': str(
            config.get('pre_cool_trigger_margin_k', 0.5)
        ),
        'PRE_COOL_HORIZON_HOURS': str(
            config.get('pre_cool_horizon_hours', 12)
        ),
        'PRE_COOL_LEAD_TIME_HOURS': str(
            config.get('pre_cool_lead_time_hours', 8.0)
        ),
        'PRE_COOL_TARGET_OFFSET_K': str(
            config.get('pre_cool_target_offset_k', 0.5)
        ),
        'PRE_COOL_MIN_PV_FORECAST_W': str(
            config.get('pre_cool_min_pv_forecast_w', 1000.0)
        ),
        'PRE_COOL_MIN_OUTDOOR_FORECAST_C': str(
            config.get('pre_cool_min_outdoor_forecast_c', 22.0)
        ),

        # --- ML-Based Pre-Cooling Model (LightGBM Overheating Classifier) ---
        'PRE_COOL_MODEL_TYPE': config.get('pre_cool_model_type', 'trajectory'),
        'PRE_COOL_DUAL_OUTPUT_STRATEGY': config.get(
            'pre_cool_dual_output_strategy', 'classifier_gate'
        ),
        'PRE_COOL_PROPORTIONAL': str(
            config.get('pre_cool_proportional', True)
        ).lower(),
        'COOLING_ML_MIN_TRAINING_SAMPLES': str(
            config.get('cooling_ml_min_training_samples', 200)
        ),
        'COOLING_ML_RETRAIN_TRIGGER_K': str(
            config.get('cooling_ml_retrain_trigger_k', 50)
        ),
        'COOLING_ML_BUFFER_MAX_N': str(
            config.get('cooling_ml_buffer_max_n', 500)
        ),
        'COOLING_ML_RETRAIN_VAL_FRACTION': str(
            config.get('cooling_ml_retrain_val_fraction', 0.25)
        ),
        'COOLING_ML_CALIBRATION_START_DATE': config.get(
            'cooling_ml_calibration_start_date', ''
        ),
        'COOLING_ML_WARM_THRESHOLD_C': str(
            config.get('cooling_ml_warm_threshold_c', 10.0)
        ),

        # --- ML-Based Heating Correction (LightGBM Regressor) ---
        'HEATING_ML_COLD_THRESHOLD_C': str(
            config.get('heating_ml_cold_threshold_c', 18.0)
        ),
        'HEATING_ML_CALIBRATION_START_DATE': config.get(
            'heating_ml_calibration_start_date', ''
        ),
        'HEATING_ML_AT_FORECAST_HOURS': config.get(
            'heating_ml_at_forecast_hours', '1,2,3,4'
        ),
        'HEATING_ML_PV_FORECAST_HOURS': config.get(
            'heating_ml_pv_forecast_hours', '1,2,3,4'
        ),
        'HEATING_ML_FIREPLACE_LAG_HOURS': config.get(
            'heating_ml_fireplace_lag_hours', '1,2'
        ),
        'HEATING_ML_TV_LAG_HOURS': config.get(
            'heating_ml_tv_lag_hours', '0.5,1'
        ),
        'HEATING_ML_MIN_TRAINING_SAMPLES': str(
            config.get('heating_ml_min_training_samples', 200)
        ),
        'HEATING_ML_LABEL_HORIZON_H': str(
            config.get('heating_ml_label_horizon_h', 4)
        ),
        'HEATING_ML_RETRAIN_VAL_FRACTION': str(
            config.get('heating_ml_retrain_val_fraction', 0.25)
        ),
        'HEATING_ML_RETRAIN_TRIGGER_K': str(
            config.get('heating_ml_retrain_trigger_k', 50)
        ),
        'HEATING_ML_BUFFER_MAX_N': str(
            config.get('heating_ml_buffer_max_n', 500)
        ),
        'HEATING_ML_FEATURE_PRUNING_ENABLED': str(
            config.get('heating_ml_feature_pruning_enabled', True)
        ).lower(),
        'HEATING_ML_PRUNE_PI_THRESHOLD': str(
            config.get('heating_ml_prune_pi_threshold', 0.0)
        ),
        'HEATING_ML_INCREMENTAL_PRUNING_ENABLED': str(
            config.get('heating_ml_incremental_pruning_enabled', False)
        ).lower(),
        'HEATING_ML_INCREMENTAL_PRUNE_PI_THRESHOLD': str(
            config.get('heating_ml_incremental_prune_pi_threshold', 0.001)
        ),
        'HEATING_ML_REG_ALPHA': str(
            config.get('heating_ml_reg_alpha', 0.1)
        ),
        'HEATING_ML_REG_LAMBDA': str(
            config.get('heating_ml_reg_lambda', 1.0)
        ),
        'HEATING_ML_OPTUNA_ENABLED': str(
            config.get('heating_ml_optuna_enabled', False)
        ).lower(),
        'HEATING_ML_OPTUNA_N_TRIALS': str(
            config.get('heating_ml_optuna_n_trials', 20)
        ),
        'HEATING_ML_CV_ENABLED': str(
            config.get('heating_ml_cv_enabled', False)
        ).lower(),
        'HEATING_ML_CV_N_SPLITS': str(
            config.get('heating_ml_cv_n_splits', 3)
        ),

        # --- ML-Based Cooling Correction (LightGBM Regressor) ---
        'COOLING_CORRECTION_MODE': config.get(
            'cooling_correction_mode', 'physics'
        ),
        'COOLING_ML_CORRECTION_WARM_THRESHOLD_C': str(
            config.get('cooling_ml_correction_warm_threshold_c', 18.0)
        ),
        'COOLING_ML_CORRECTION_CALIBRATION_START_DATE': config.get(
            'cooling_ml_correction_calibration_start_date', ''
        ),
        'COOLING_ML_CORRECTION_AT_FORECAST_HOURS': config.get(
            'cooling_ml_correction_at_forecast_hours', '1,2,3,4'
        ),
        'COOLING_ML_CORRECTION_PV_FORECAST_HOURS': config.get(
            'cooling_ml_correction_pv_forecast_hours', '1,2,3,4'
        ),
        'COOLING_ML_CORRECTION_FIREPLACE_LAG_HOURS': config.get(
            'cooling_ml_correction_fireplace_lag_hours', '1,2'
        ),
        'COOLING_ML_CORRECTION_TV_LAG_HOURS': config.get(
            'cooling_ml_correction_tv_lag_hours', '0.5,1'
        ),
        'COOLING_ML_CORRECTION_MIN_TRAINING_SAMPLES': str(
            config.get('cooling_ml_correction_min_training_samples', 200)
        ),
        'COOLING_ML_CORRECTION_LABEL_HORIZON_H': str(
            config.get('cooling_ml_correction_label_horizon_h', 4)
        ),
        'COOLING_ML_CORRECTION_RETRAIN_VAL_FRACTION': str(
            config.get('cooling_ml_correction_retrain_val_fraction', 0.25)
        ),
        'COOLING_ML_CORRECTION_RETRAIN_TRIGGER_K': str(
            config.get('cooling_ml_correction_retrain_trigger_k', 50)
        ),
        'COOLING_ML_CORRECTION_BUFFER_MAX_N': str(
            config.get('cooling_ml_correction_buffer_max_n', 500)
        ),
        'COOLING_ML_CORRECTION_FEATURE_PRUNING_ENABLED': str(
            config.get('cooling_ml_correction_feature_pruning_enabled', True)
        ).lower(),
        'COOLING_ML_CORRECTION_PRUNE_PI_THRESHOLD': str(
            config.get('cooling_ml_correction_prune_pi_threshold', 0.0)
        ),
        'COOLING_ML_CORRECTION_INCREMENTAL_PRUNING_ENABLED': str(
            config.get('cooling_ml_correction_incremental_pruning_enabled', False)
        ).lower(),
        'COOLING_ML_CORRECTION_INCREMENTAL_PRUNE_PI_THRESHOLD': str(
            config.get('cooling_ml_correction_incremental_prune_pi_threshold', 0.001)
        ),
        'COOLING_ML_CORRECTION_REG_ALPHA': str(
            config.get('cooling_ml_correction_reg_alpha', 0.1)
        ),
        'COOLING_ML_CORRECTION_REG_LAMBDA': str(
            config.get('cooling_ml_correction_reg_lambda', 1.0)
        ),
        'COOLING_ML_CORRECTION_OPTUNA_ENABLED': str(
            config.get('cooling_ml_correction_optuna_enabled', False)
        ).lower(),
        'COOLING_ML_CORRECTION_OPTUNA_N_TRIALS': str(
            config.get('cooling_ml_correction_optuna_n_trials', 20)
        ),
        'COOLING_ML_CORRECTION_CV_ENABLED': str(
            config.get('cooling_ml_correction_cv_enabled', False)
        ).lower(),
        'COOLING_ML_CORRECTION_CV_N_SPLITS': str(
            config.get('cooling_ml_correction_cv_n_splits', 3)
        ),
    }

    # Set environment variables for the ML system
    for key, value in env_vars.items():
        if value is not None and value != '':
            os.environ[key] = str(value)

    # Write env vars to a shell-sourceable file so that child processes
    # started later by run.sh (e.g. ``python3 -m src.main``) inherit them.
    env_file_path = "/data/config/env_vars"
    try:
        os.makedirs(os.path.dirname(env_file_path), exist_ok=True)
        with open(env_file_path, "w") as fh:
            for key, value in env_vars.items():
                if value is not None and value != '':
                    fh.write(f"export {key}={shlex.quote(str(value))}\n")
        # Restrict permissions – the file may contain tokens.
        os.chmod(env_file_path, 0o600)
        log_info(f"Environment file written to {env_file_path}")
    except Exception as e:
        log_warning(f"Failed to write environment file: {e}")

    log_info(
        f"Set {len([v for v in env_vars.values() if v])} environment variables"
    )
    return env_vars


def import_existing_model(source_path):
    """Import existing unified state from standalone installation"""
    try:
        if not os.path.exists(source_path):
            log_warning(f"State file not found: {source_path}")
            return False
            
        # Backup existing state if present
        target_path = '/data/models/unified_thermal_state.json'
        if os.path.exists(target_path):
            timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
            backup_name = f"pre_import_{timestamp}.json"
            backup_path = f"/data/backups/{backup_name}"
            shutil.copy(target_path, backup_path)
            log_info(f"Backed up existing state to {backup_path}")

        # Import new state
        shutil.copy(source_path, target_path)
        log_info(f"State imported successfully from {source_path}")
        return True

    except Exception as e:
        log_error(f"State import failed: {e}")
        return False


def validate_configuration(config):
    """Validate critical configuration settings"""
    required_entities = [
        ('target_indoor_temp_entity', 'Target Indoor Temperature Entity'),
        ('indoor_temp_entity', 'Indoor Temperature Entity'),
        ('outdoor_temp_entity', 'Outdoor Temperature Entity'), 
        ('heating_control_entity', 'Heating Control Entity'),
        ('outlet_temp_entity', 'Outlet Temperature Entity')
    ]
    
    missing_entities = []
    for key, description in required_entities:
        if not config.get(key) or config.get(key).strip() == '':
            missing_entities.append(description)
    
    if missing_entities:
        log_error("Missing required entity configurations:")
        for entity in missing_entities:
            log_error(f"  - {entity}")
        log_error(
            "Please configure all required entities in the add-on settings"
        )
        return False

    # Validate numeric ranges
    learning_rate = config.get('adaptive_learning_rate', 0.01)
    if not (0.001 <= learning_rate <= 0.1):
        log_warning(
            f"Learning rate {learning_rate} outside recommended range "
            "[0.001, 0.1]"
        )

    log_info("Configuration validation passed")
    return True


def save_config_backup(config):
    """Save configuration backup for troubleshooting"""
    try:
        config_backup = {
            'timestamp': datetime.now().isoformat(),
            'addon_version': '1.0.0',
            'config': config
        }
        
        backup_path = '/data/config/addon_config_backup.json'
        with open(backup_path, 'w') as f:
            json.dump(config_backup, f, indent=2)
        
        log_info(f"Configuration backup saved to {backup_path}")
        
    except Exception as e:
        log_warning(f"Failed to save config backup: {e}")


def initialize_addon_environment():
    """Initialize add-on environment for ML system"""
    try:
        log_info("Initializing ML Heating Add-on environment...")
        
        # Load add-on configuration
        addon_config = load_addon_config()
        
        # Validate configuration
        if not validate_configuration(addon_config):
            log_error("Configuration validation failed")
            return False
        
        # Setup directories
        setup_data_directories()
        
        # Save config backup
        save_config_backup(addon_config)
        
        # Convert to environment variables
        env_vars = convert_addon_to_env(addon_config)

        # Import existing model if specified
        if (addon_config.get('import_existing_model') and
                addon_config.get('existing_model_path')):
            import_existing_model(addon_config['existing_model_path'])

        log_info("Add-on environment initialized successfully")
        return env_vars

    except Exception as e:
        log_error(f"Add-on environment initialization failed: {e}")
        return False


def main():
    """Main configuration adapter function"""
    try:
        log_info("ML Heating Add-on Configuration Adapter Starting...")
        
        # Initialize environment
        env_vars = initialize_addon_environment()
        
        if not env_vars:
            log_error("Environment initialization failed")
            sys.exit(1)
        
        log_info("Configuration adapter completed successfully")
        
        # Print summary for debugging
        addon_config = load_addon_config()
        log_info("=== Configuration Summary ===")
        log_info(
            f"Target Indoor Temp Entity: "
            f"{addon_config.get('target_indoor_temp_entity')}"
        )
        log_info(
            f"Indoor Temp Entity: {addon_config.get('indoor_temp_entity')}"
        )
        log_info(
            f"Outdoor Temp Entity: {addon_config.get('outdoor_temp_entity')}"
        )
        log_info(f"Learning Rate: {addon_config.get('adaptive_learning_rate')}")
        log_info(
            f"Cycle Interval: "
            f"{addon_config.get('cycle_interval_minutes')} minutes"
        )
        log_info("=============================")

    except Exception as e:
        log_error(f"Configuration adapter failed: {e}")
        sys.exit(1)


if __name__ == '__main__':
    main()
