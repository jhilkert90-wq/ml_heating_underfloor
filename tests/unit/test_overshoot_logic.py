
import unittest
from unittest.mock import MagicMock, patch
import sys
import os

# Add project root to path
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '../../')))

from src.model_wrapper import (
    EnhancedModelWrapper as ModelWrapper,
    _TRAJECTORY_SENSOR_PRECISION_TOLERANCE_C,
)
from src import config

def _restore_config_after(test_case):
    """Undo the config changes of one test."""
    for name in ("CYCLE_INTERVAL_MINUTES", "TRAJECTORY_STEPS"):
        patcher = patch.object(config, name, getattr(config, name))
        patcher.start()
        test_case.addCleanup(patcher.stop)


class TestOvershootLogic(unittest.TestCase):
    def setUp(self):
        self.wrapper = ModelWrapper()
        self.wrapper.thermal_model = MagicMock()
        # Ensure predict_thermal_trajectory_with_forecasts is not present so it falls back to predict_thermal_trajectory
        if hasattr(self.wrapper.thermal_model, 'predict_thermal_trajectory_with_forecasts'):
            del self.wrapper.thermal_model.predict_thermal_trajectory_with_forecasts
        
        # Mock config
        _restore_config_after(self)
        config.CYCLE_INTERVAL_MINUTES = 30
        config.TRAJECTORY_STEPS = 4
        
    def test_fast_push_logic(self):
        """
        Test that the system allows a 'fast push' when the immediate cycle is safe
        but future steps might slightly overshoot.
        """
        # Setup inputs
        outlet_temp = 33.1
        current_indoor = 21.0
        target_indoor = 21.2
        outdoor_temp = 8.6
        thermal_features = {"pv_power": 0, "fireplace_on": 0, "tv_on": 0}
        
        # Mock predict_thermal_trajectory to return a trajectory that:
        # 1. Is safe at 30 min (21.15 < 21.3)
        # 2. Overshoots at 60 min (21.33 > 21.3) but is within relaxed bound (21.7)
        
        # The wrapper now calls predict_thermal_trajectory with time_step_minutes=30
        # So we expect steps at 30, 60, 90, ...
        
        mock_trajectory = {
            "trajectory": [21.15, 21.33, 21.4, 21.4],
            "times": [0.5, 1.0, 1.5, 2.0],
            "reaches_target_at": 0.6, # Reaches target shortly after 30 mins
            "overshoot_predicted": True # The model might flag it, but wrapper re-evaluates
        }
        
        self.wrapper.thermal_model.predict_thermal_trajectory.return_value = mock_trajectory
        
        # Mock _get_forecast_conditions to return simple values
        self.wrapper._get_forecast_conditions = MagicMock(return_value=(outdoor_temp, 0, [], []))
        
        # Mock _calculate_physics_based_correction to return a dampened value
        # We want to ensure this is NOT called
        self.wrapper._calculate_physics_based_correction = MagicMock(return_value=32.8)
        
        # Execute
        result = self.wrapper._verify_trajectory_and_correct(
            outlet_temp=outlet_temp,
            current_indoor=current_indoor,
            target_indoor=target_indoor,
            outdoor_temp=outdoor_temp,
            thermal_features=thermal_features
        )
        
        # Verification
        
        # 1. Verify predict_thermal_trajectory was called with correct time step
        # Note: The actual call might include additional arguments or defaults, so we check the critical ones
        call_args = self.wrapper.thermal_model.predict_thermal_trajectory.call_args
        self.assertIsNotNone(call_args, "predict_thermal_trajectory should have been called")
        
        kwargs = call_args[1]
        actual_time_step = kwargs.get('time_step_minutes')
        
        self.assertEqual(actual_time_step, config.CYCLE_INTERVAL_MINUTES,
                        f"Should use configured time step ({config.CYCLE_INTERVAL_MINUTES}), got {actual_time_step}")
        self.assertEqual(kwargs.get('outlet_temp'), outlet_temp)
        self.assertEqual(kwargs.get('current_indoor'), current_indoor)
        
        # 2. Verify NO correction was applied (returned original outlet_temp)
        # If correction was applied, it would return the mocked 32.8
        self.assertEqual(result, outlet_temp, "Should return original outlet temp for fast push scenario")

    def test_immediate_overshoot_prevented(self):
        """
        Test that the system still prevents overshoot if it happens in the immediate cycle.
        """
        # Setup inputs
        outlet_temp = 40.0 # Very hot
        current_indoor = 21.0
        target_indoor = 21.2
        outdoor_temp = 8.6
        thermal_features = {"pv_power": 0, "fireplace_on": 0, "tv_on": 0}
        
        # Mock trajectory that overshoots immediately
        mock_trajectory = {
            "trajectory": [21.4, 21.6, 21.8, 22.0], # 21.4 > 21.2 + 0.1
            "times": [0.5, 1.0, 1.5, 2.0],
            "reaches_target_at": 0.2,
            "overshoot_predicted": True
        }
        
        self.wrapper.thermal_model.predict_thermal_trajectory.return_value = mock_trajectory
        self.wrapper._get_forecast_conditions = MagicMock(return_value=(outdoor_temp, 0, [], []))
        self.wrapper._calculate_physics_based_correction = MagicMock(return_value=35.0)
        
        # Execute
        result = self.wrapper._verify_trajectory_and_correct(
            outlet_temp=outlet_temp,
            current_indoor=current_indoor,
            target_indoor=target_indoor,
            outdoor_temp=outdoor_temp,
            thermal_features=thermal_features
        )
        
        # Verification
        # Should return corrected value
        self.assertEqual(result, 35.0, "Should apply correction for immediate overshoot")

    def test_cooling_min_violates_only_returns_unchanged(self):
        """Cooling mode must skip undershoot-only correction."""
        self.wrapper._climate_mode = "cooling"
        self.wrapper._current_features = {"indoor_temp_delta_60m": 0.4}
        self.wrapper.thermal_model.slab_time_constant_hours = 3.0
        self.wrapper.thermal_model.outlet_effectiveness = 0.5

        trajectory = {"trajectory": [21.8, 21.9, 22.0, 22.0]}
        outlet_temp = 35.0
        result = self.wrapper._calculate_physics_based_correction(
            outlet_temp=outlet_temp,
            trajectory=trajectory,
            target_indoor=22.0,
            cycle_hours=0.5,
        )
        self.assertEqual(
            result,
            outlet_temp,
            "Cooling min_violates-only path should return outlet_temp unchanged",
        )

    def test_cooling_overshoot_still_corrected_when_projected_self_correcting(self):
        """Cooling mode must still correct overshoot even when projected_indoor would skip in heating."""
        self.wrapper._climate_mode = "cooling"
        self.wrapper._current_features = {"indoor_temp_delta_60m": -1.0}
        self.wrapper.thermal_model.slab_time_constant_hours = 3.0
        self.wrapper.thermal_model.outlet_effectiveness = 0.5

        trajectory = {"trajectory": [22.0, 22.2, 22.3, 22.25]}
        outlet_temp = 35.0
        result = self.wrapper._calculate_physics_based_correction(
            outlet_temp=outlet_temp,
            trajectory=trajectory,
            target_indoor=22.0,
            cycle_hours=0.5,
        )
        self.assertLess(
            result,
            outlet_temp,
            "Cooling overshoot path should apply a negative correction",
        )


class TestDisableOvershootCorrectionInCostMode(unittest.TestCase):
    """PRICE_COST_DISABLE_OVERSHOOT_CORRECTION guard in cost mode."""

    def setUp(self):
        self.wrapper = ModelWrapper()
        self.wrapper.thermal_model = MagicMock()
        _restore_config_after(self)
        config.CYCLE_INTERVAL_MINUTES = 30
        config.TRAJECTORY_STEPS = 4
        config.PV_TRAJ_FORECAST_MODE_ENABLED = False
        config.PRICE_COST_DISABLE_OVERSHOOT_CORRECTION = True
        config.PRICE_COST_MAX_OVERSHOOT_K = 0.5
        self.wrapper._current_features = {}
        self.wrapper._climate_mode = "heating"
        self.wrapper._price_info = {
            "price_cost_mode": True,
            "price_target_offset": 0.3,
            "cost_pv_share_now": 1.0,
        }
        self.wrapper._get_forecast_conditions = MagicMock(
            return_value=(8.6, 0, [], [])
        )
        self.wrapper.thermal_model.predict_thermal_trajectory.return_value = {
            "trajectory": [21.6, 21.7, 21.8, 21.9],
            "times": [0.5, 1.0, 1.5, 2.0],
            "reaches_target_at": None,
        }
        self.wrapper._calculate_physics_based_correction = MagicMock(
            return_value=32.0
        )

    def tearDown(self):
        config.PRICE_COST_DISABLE_OVERSHOOT_CORRECTION = False
        config.PRICE_COST_MAX_OVERSHOOT_K = 0.3

    def _call(self):
        return self.wrapper._verify_trajectory_and_correct(
            outlet_temp=35.0,
            current_indoor=21.0,
            target_indoor=21.5,
            outdoor_temp=8.6,
            thermal_features={"pv_power": 0, "fireplace_on": 0, "tv_on": 0},
        )

    def test_skips_when_pv_covers_hp_and_cheap(self):
        self.assertEqual(self._call(), 35.0)
        self.wrapper._calculate_physics_based_correction.assert_not_called()

    def test_no_hp_start_gate_on_skip(self):
        # the old HP-start sensor gate was removed: a stale attribute must
        # not re-enable the correction
        self.wrapper._hp_cost_skip_allowed = False
        self.assertEqual(self._call(), 35.0)
        self.wrapper._calculate_physics_based_correction.assert_not_called()

    def test_corrects_when_overshoot_exceeds_cost_limit(self):
        config.PRICE_COST_MAX_OVERSHOOT_K = 0.3  # predicted overshoot 0.4 K
        self._call()
        self.wrapper._calculate_physics_based_correction.assert_called()

    def test_corrects_when_pv_share_below_one(self):
        self.wrapper._price_info["cost_pv_share_now"] = 0.9
        self.assertEqual(self._call(), 32.0)

    def test_corrects_when_flag_off(self):
        config.PRICE_COST_DISABLE_OVERSHOOT_CORRECTION = False
        self.assertEqual(self._call(), 32.0)

    def test_corrects_when_not_cheap(self):
        self.wrapper._price_info["price_target_offset"] = -0.1
        self.assertEqual(self._call(), 32.0)

    def test_corrects_in_cooling(self):
        self.wrapper._climate_mode = "cooling"
        self.wrapper._price_info["price_target_offset"] = -0.3
        self.assertEqual(self._call(), 32.0)

    def test_still_corrects_predicted_undershoot(self):
        self.wrapper.thermal_model.predict_thermal_trajectory.return_value = {
            "trajectory": [21.0, 21.1, 21.2, 21.3],
            "times": [0.5, 1.0, 1.5, 2.0],
            "reaches_target_at": None,
        }
        self.assertEqual(self._call(), 32.0)


class TestDisableOvershootCorrectionInForecastMode(unittest.TestCase):
    """Tests for PV_TRAJ_DISABLE_OVERSHOOT_CORRECTION guard in _verify_trajectory_and_correct."""

    def setUp(self):
        self.wrapper = ModelWrapper()
        self.wrapper.thermal_model = MagicMock()
        _restore_config_after(self)
        config.CYCLE_INTERVAL_MINUTES = 30
        config.TRAJECTORY_STEPS = 4
        config.PV_TRAJ_MIN_STEPS = 2
        config.PV_TRAJ_THRESHOLD_W = 3000.0
        config.PV_TRAJ_ZERO_W = 50.0
        config.PV_TRAJ_MAX_STEPS = 12
        self.wrapper._current_features = {
            "pv_now_electrical": 4000.0,
            "pv_forecast_electrical_1h": 4000.0,
            "pv_forecast_electrical_2h": 0.0,
        }
        self.wrapper._get_forecast_conditions = MagicMock(
            return_value=(8.6, 0, [], [])
        )
        self.wrapper.thermal_model.predict_thermal_trajectory.return_value = {
            "trajectory": [21.6, 21.7, 21.8, 21.9],
            "times": [0.5, 1.0, 1.5, 2.0],
            "reaches_target_at": None,
        }
        self.wrapper._calculate_physics_based_correction = MagicMock(return_value=36.0)

    def _call(self, outlet_temp=35.0, target_indoor=21.5):
        return self.wrapper._verify_trajectory_and_correct(
            outlet_temp=outlet_temp,
            current_indoor=21.0,
            target_indoor=target_indoor,
            outdoor_temp=8.6,
            thermal_features={"pv_power": 0, "fireplace_on": 0, "tv_on": 0},
        )

    def test_flag_true_and_forecast_mode_true_skips_correction(self):
        """Forecast-mode correction remains suppressed when no undershoot is predicted."""
        config.PV_TRAJ_DISABLE_OVERSHOOT_CORRECTION = True
        config.PV_TRAJ_FORECAST_MODE_ENABLED = True
        try:
            result = self._call(outlet_temp=35.0)
        finally:
            config.PV_TRAJ_DISABLE_OVERSHOOT_CORRECTION = False
            config.PV_TRAJ_FORECAST_MODE_ENABLED = False
        self.assertEqual(result, 35.0)
        self.wrapper.thermal_model.predict_thermal_trajectory.assert_called_once()
        self.wrapper._calculate_physics_based_correction.assert_not_called()

    def test_disabled_overshoot_ignores_outlet_reduction_when_both_violated(self):
        """A predicted overshoot is not corrected even alongside undershoot."""
        config.PV_TRAJ_DISABLE_OVERSHOOT_CORRECTION = True
        config.PV_TRAJ_FORECAST_MODE_ENABLED = True
        self.wrapper.thermal_model.predict_thermal_trajectory.return_value = {
            "trajectory": [21.0, 21.1, 21.6, 21.8],
            "times": [0.5, 1.0, 1.5, 2.0],
            "reaches_target_at": None,
        }
        self.wrapper._calculate_physics_based_correction = MagicMock(
            return_value=32.0
        )
        try:
            result = self._call(outlet_temp=35.0)
        finally:
            config.PV_TRAJ_DISABLE_OVERSHOOT_CORRECTION = False
            config.PV_TRAJ_FORECAST_MODE_ENABLED = False
        self.assertEqual(result, 35.0)

    def test_forecast_mode_still_corrects_predicted_undershoot(self):
        """Forecast mode must not suppress correction for a predicted undershoot."""
        config.PV_TRAJ_DISABLE_OVERSHOOT_CORRECTION = True
        config.PV_TRAJ_FORECAST_MODE_ENABLED = True
        self.wrapper.thermal_model.predict_thermal_trajectory.return_value = {
            "trajectory": [21.0, 21.1, 21.2, 21.3],
            "times": [0.5, 1.0, 1.5, 2.0],
            "reaches_target_at": None,
        }
        try:
            result = self._call(outlet_temp=35.0)
        finally:
            config.PV_TRAJ_DISABLE_OVERSHOOT_CORRECTION = False
            config.PV_TRAJ_FORECAST_MODE_ENABLED = False
        self.assertEqual(result, 36.0)
        self.wrapper.thermal_model.predict_thermal_trajectory.assert_called_once()
        self.wrapper._calculate_physics_based_correction.assert_called_once()

    def test_forecast_mode_corrects_undershoot_at_tolerance_boundary(self):
        """The inclusive correction boundary is treated as an undershoot."""
        config.PV_TRAJ_DISABLE_OVERSHOOT_CORRECTION = True
        config.PV_TRAJ_FORECAST_MODE_ENABLED = True
        target_indoor = 21.5
        boundary_temp = (
            target_indoor - _TRAJECTORY_SENSOR_PRECISION_TOLERANCE_C
        )
        self.wrapper.thermal_model.predict_thermal_trajectory.return_value = {
            "trajectory": [boundary_temp] * 4,
            "times": [0.5, 1.0, 1.5, 2.0],
            "reaches_target_at": None,
        }
        try:
            result = self._call(
                outlet_temp=35.0,
                target_indoor=target_indoor,
            )
        finally:
            config.PV_TRAJ_DISABLE_OVERSHOOT_CORRECTION = False
            config.PV_TRAJ_FORECAST_MODE_ENABLED = False
        self.assertEqual(result, 36.0)
        self.wrapper._calculate_physics_based_correction.assert_called_once()

    def test_forecast_mode_skips_undershoot_just_above_tolerance(self):
        """A near-target trajectory above the inclusive boundary stays skipped."""
        config.PV_TRAJ_DISABLE_OVERSHOOT_CORRECTION = True
        config.PV_TRAJ_FORECAST_MODE_ENABLED = True
        target_indoor = 21.5
        just_above_boundary = (
            target_indoor - _TRAJECTORY_SENSOR_PRECISION_TOLERANCE_C + 0.01
        )
        self.wrapper.thermal_model.predict_thermal_trajectory.return_value = {
            "trajectory": [just_above_boundary] * 4,
            "times": [0.5, 1.0, 1.5, 2.0],
            "reaches_target_at": None,
        }
        try:
            result = self._call(
                outlet_temp=35.0,
                target_indoor=target_indoor,
            )
        finally:
            config.PV_TRAJ_DISABLE_OVERSHOOT_CORRECTION = False
            config.PV_TRAJ_FORECAST_MODE_ENABLED = False
        self.assertEqual(result, 35.0)
        self.wrapper._calculate_physics_based_correction.assert_not_called()

    def test_forecast_mode_skips_when_trajectory_is_empty(self):
        """An empty trajectory has no predicted undershoot to correct."""
        config.PV_TRAJ_DISABLE_OVERSHOOT_CORRECTION = True
        config.PV_TRAJ_FORECAST_MODE_ENABLED = True
        self.wrapper.thermal_model.predict_thermal_trajectory.return_value = {
            "trajectory": [],
            "times": [],
            "reaches_target_at": None,
        }
        try:
            result = self._call(outlet_temp=35.0)
        finally:
            config.PV_TRAJ_DISABLE_OVERSHOOT_CORRECTION = False
            config.PV_TRAJ_FORECAST_MODE_ENABLED = False
        self.assertEqual(result, 35.0)
        self.wrapper._calculate_physics_based_correction.assert_not_called()

    def test_flag_true_forecast_mode_false_does_not_skip(self):
        """When disable flag is true but forecast mode is off, correction still runs."""
        config.PV_TRAJ_DISABLE_OVERSHOOT_CORRECTION = True
        config.PV_TRAJ_FORECAST_MODE_ENABLED = False
        mock_traj = {
            "trajectory": [22.0, 22.1, 22.2, 22.3],
            "times": [0.5, 1.0, 1.5, 2.0],
            "reaches_target_at": None,
        }
        self.wrapper.thermal_model.predict_thermal_trajectory.return_value = mock_traj
        try:
            self._call(outlet_temp=35.0)
        finally:
            config.PV_TRAJ_DISABLE_OVERSHOOT_CORRECTION = False
        self.wrapper.thermal_model.predict_thermal_trajectory.assert_called_once()

    def test_flag_false_forecast_mode_true_does_not_skip(self):
        """When forecast mode is on but disable flag is false, correction still runs."""
        config.PV_TRAJ_DISABLE_OVERSHOOT_CORRECTION = False
        config.PV_TRAJ_FORECAST_MODE_ENABLED = True
        mock_traj = {
            "trajectory": [22.0, 22.1, 22.2, 22.3],
            "times": [0.5, 1.0, 1.5, 2.0],
            "reaches_target_at": None,
        }
        self.wrapper.thermal_model.predict_thermal_trajectory.return_value = mock_traj
        try:
            self._call(outlet_temp=35.0)
        finally:
            config.PV_TRAJ_FORECAST_MODE_ENABLED = False
        self.wrapper.thermal_model.predict_thermal_trajectory.assert_called_once()

    def test_flag_true_but_inactive_forecast_state_does_not_skip(self):
        """Skip requires the shared forecast state to be active, not just the flag."""
        config.PV_TRAJ_DISABLE_OVERSHOOT_CORRECTION = True
        config.PV_TRAJ_FORECAST_MODE_ENABLED = True
        config.PV_TRAJ_FORECAST_RESCUE_ENABLED = False
        self.wrapper._current_features["pv_now_electrical"] = 800.0
        mock_traj = {
            "trajectory": [22.0, 22.1, 22.2, 22.3],
            "times": [0.5, 1.0, 1.5, 2.0],
            "reaches_target_at": None,
        }
        self.wrapper.thermal_model.predict_thermal_trajectory.return_value = mock_traj
        try:
            self._call(outlet_temp=35.0)
        finally:
            config.PV_TRAJ_DISABLE_OVERSHOOT_CORRECTION = False
            config.PV_TRAJ_FORECAST_MODE_ENABLED = False
            config.PV_TRAJ_FORECAST_RESCUE_ENABLED = True
            self.wrapper._current_features["pv_now_electrical"] = 4000.0
        self.wrapper.thermal_model.predict_thermal_trajectory.assert_called_once()

    def test_flag_true_and_rescue_active_still_skips(self):
        """Rescue-active forecast state still counts as active for skip logic."""
        config.PV_TRAJ_DISABLE_OVERSHOOT_CORRECTION = True
        config.PV_TRAJ_FORECAST_MODE_ENABLED = True
        config.PV_TRAJ_FORECAST_RESCUE_ENABLED = True
        config.PV_TRAJ_RESCUE_MIN_HOURS = 1
        self.wrapper._current_features["pv_now_electrical"] = 800.0
        self.wrapper._current_features["pv_forecast_electrical_1h"] = 4000.0
        mock_traj = {
            "trajectory": [22.0, 22.1, 22.2, 22.3],
            "times": [0.5, 1.0, 1.5, 2.0],
            "reaches_target_at": None,
        }
        self.wrapper.thermal_model.predict_thermal_trajectory.return_value = mock_traj
        try:
            result = self._call(outlet_temp=35.0)
        finally:
            config.PV_TRAJ_DISABLE_OVERSHOOT_CORRECTION = False
            config.PV_TRAJ_FORECAST_MODE_ENABLED = False
            config.PV_TRAJ_FORECAST_RESCUE_ENABLED = True
            config.PV_TRAJ_RESCUE_MIN_HOURS = 1
            self.wrapper._current_features["pv_now_electrical"] = 4000.0
        self.assertEqual(result, 35.0)
        self.wrapper.thermal_model.predict_thermal_trajectory.assert_called_once()
        self.wrapper._calculate_physics_based_correction.assert_not_called()

    def test_default_flag_value_is_false(self):
        """Default value of PV_TRAJ_DISABLE_OVERSHOOT_CORRECTION is False."""
        import importlib
        import src.config as cfg_module
        original = os.environ.pop("PV_TRAJ_DISABLE_OVERSHOOT_CORRECTION", None)
        try:
            importlib.reload(cfg_module)
            self.assertFalse(cfg_module.PV_TRAJ_DISABLE_OVERSHOOT_CORRECTION)
        finally:
            if original is not None:
                os.environ["PV_TRAJ_DISABLE_OVERSHOOT_CORRECTION"] = original
            importlib.reload(cfg_module)

    def test_skip_only_when_trajectory_steps_above_min_steps(self):
        """Skip remains active only when TRAJECTORY_STEPS > PV_TRAJ_MIN_STEPS."""
        config.PV_TRAJ_DISABLE_OVERSHOOT_CORRECTION = True
        config.PV_TRAJ_FORECAST_MODE_ENABLED = True
        config.PV_TRAJ_MIN_STEPS = 2
        config.TRAJECTORY_STEPS = 4
        try:
            result = self._call(outlet_temp=35.0)
        finally:
            config.PV_TRAJ_DISABLE_OVERSHOOT_CORRECTION = False
            config.PV_TRAJ_FORECAST_MODE_ENABLED = False
            config.PV_TRAJ_MIN_STEPS = 2
            config.TRAJECTORY_STEPS = 4
        self.assertEqual(result, 35.0)
        self.wrapper.thermal_model.predict_thermal_trajectory.assert_called_once()
        self.wrapper._calculate_physics_based_correction.assert_not_called()

    def test_min_steps_boundary_reenables_correction_path(self):
        """At TRAJECTORY_STEPS == PV_TRAJ_MIN_STEPS, correction path must run."""
        config.PV_TRAJ_DISABLE_OVERSHOOT_CORRECTION = True
        config.PV_TRAJ_FORECAST_MODE_ENABLED = True
        config.PV_TRAJ_MIN_STEPS = 2
        config.TRAJECTORY_STEPS = 2
        self.wrapper._current_features["pv_forecast_electrical_1h"] = 0.0
        mock_traj = {
            "trajectory": [21.0, 21.1],
            "times": [0.5, 1.0],
            "reaches_target_at": None,
        }
        self.wrapper.thermal_model.predict_thermal_trajectory.return_value = mock_traj
        try:
            result = self._call(outlet_temp=35.0)
        finally:
            config.PV_TRAJ_DISABLE_OVERSHOOT_CORRECTION = False
            config.PV_TRAJ_FORECAST_MODE_ENABLED = False
            config.PV_TRAJ_MIN_STEPS = 2
            config.TRAJECTORY_STEPS = 4
            self.wrapper._current_features["pv_forecast_electrical_1h"] = 4000.0
        self.assertEqual(
            result,
            self.wrapper._calculate_physics_based_correction.return_value
        )
        self.wrapper.thermal_model.predict_thermal_trajectory.assert_called_once()
        self.wrapper._calculate_physics_based_correction.assert_called_once()


if __name__ == '__main__':
    unittest.main()
