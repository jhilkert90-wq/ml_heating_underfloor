"""Tests for outlet search stabilisation (flat objective, demand, state)."""
from unittest.mock import Mock, patch

import pytest

from src import config
from src.outlet_stability import (
    has_heat_demand,
    pick_regularized,
    reference_band,
    reference_outlet,
    slew_limit,
)


class TestHelpers:
    def test_demand_when_room_below_target(self):
        assert has_heat_demand(22.0, 22.5, 0.0, 0.3, 0.1)

    def test_no_demand_when_room_above_target(self):
        assert not has_heat_demand(23.0, 22.5, 0.0, 0.3, 0.1)

    def test_demand_when_falling_towards_target(self):
        assert has_heat_demand(22.45, 22.5, -0.2, 0.3, 0.1)

    def test_falling_far_above_target_is_no_demand(self):
        assert not has_heat_demand(23.2, 22.5, -0.2, 0.3, 0.1)

    def test_reference_matches_base_curve_and_clamps(self):
        ref = reference_outlet(0.0, 22.5, 0.12, 0.83, 20.0, 35.0)
        assert ref == pytest.approx(22.5 * 0.95 / 0.83)
        assert reference_outlet(-30.0, 22.5, 0.12, 0.83, 20.0, 30.0) == 30.0
        assert reference_outlet(0.0, 22.5, 0.12, 0.0, 20.0, 35.0) is None

    def test_reference_adds_half_loop_spread_and_bias(self):
        base = reference_outlet(0.0, 22.3, 0.13, 0.69, 20.0, 35.0)
        assert reference_outlet(
            0.0, 22.3, 0.13, 0.69, 20.0, 35.0, 4.0
        ) == pytest.approx(base + 2.0)
        # A negative level bias (model too warm) needs a higher outlet.
        biased = reference_outlet(0.0, 22.3, 0.13, 0.69, 20.0, 35.0, 0.0, -0.3)
        assert biased == pytest.approx(
            reference_outlet(0.0, 22.6, 0.13, 0.69, 20.0, 35.0)
        )
        assert biased > base
        # Invalid extras fall back to the plain base curve.
        assert reference_outlet(
            0.0, 22.3, 0.13, 0.69, 20.0, 35.0, float("nan"), None
        ) == pytest.approx(base)

    @pytest.mark.parametrize("delta_t, bias", [(2.5, 0.0), (4.5, -0.3)])
    def test_reference_is_steady_state_of_trajectory_model(self, delta_t, bias):
        """The simulated room settles at the target with the reference outlet."""
        from src.thermal_equilibrium_model import ThermalEquilibriumModel

        model = ThermalEquilibriumModel()
        model.orchestrator = None
        model.thermal_time_constant = 4.0
        model.heat_loss_coefficient = 0.13
        model.outlet_effectiveness = 0.69
        model.slab_time_constant_hours = 4.0
        target, outdoor = 22.3, 0.0
        ref = reference_outlet(
            outdoor, target, 0.13, model.get_outlet_effectiveness(outdoor),
            20.0, 40.0, delta_t, bias,
        )
        result = model.predict_thermal_trajectory(
            current_indoor=target, target_indoor=target, outlet_temp=ref,
            outdoor_temp=outdoor, time_horizon_hours=72,
            time_step_minutes=10, pv_power=0.0, inlet_temp=ref - delta_t,
            delta_t_floor=delta_t, indoor_temp_delta_60m=0.0, eq_bias_k=bias,
        )
        assert result["trajectory"][-1] == pytest.approx(target, abs=0.02)

    def test_band_widens_with_demand(self):
        assert reference_band(False, 4.0, 3.0) == 4.0
        assert reference_band(True, 4.0, 3.0) == 7.0

    def test_pick_prefers_reference_on_flat_scores(self):
        cands = [
            {"outlet": o, "score": 0.03 * abs(o - 34.0)}
            for o in (24.0, 26.0, 28.0, 30.0, 34.0)
        ]
        best = pick_regularized(cands, 26.0, 0.01, 22.0, 30.0)
        assert best["outlet"] == 28.0

    def test_pick_ignores_candidates_outside_band(self):
        cands = [{"outlet": 34.0, "score": 0.0}, {"outlet": 28.0, "score": 0.5}]
        assert pick_regularized(cands, 26.0, 0.01, 22.0, 30.0)["outlet"] == 28.0

    def test_slew_relaxed_on_demand_or_target_jump(self):
        assert slew_limit(2.0, 1.0, demand=False, target_jump=False) == 1.0
        assert slew_limit(2.0, 1.0, demand=True, target_jump=False) == 2.0
        assert slew_limit(2.0, 1.0, demand=False, target_jump=True) == 2.0
        assert slew_limit(0.5, 1.0, demand=False, target_jump=False) == 0.5


class TestFlatSearchRegularisation:
    @pytest.fixture
    def wrapper(self):
        from src.model_wrapper import EnhancedModelWrapper

        return EnhancedModelWrapper()

    def _run(self, wrapper, slope):
        def trajectory(**kwargs):
            end = 22.5 + slope * (kwargs["outlet_temp"] - 30.0)
            return {"trajectory": [end] * 24}

        wrapper.thermal_model.predict_thermal_trajectory = Mock(
            side_effect=trajectory
        )
        wrapper.thermal_model.predict_equilibrium_temperature = Mock()
        wrapper.thermal_model.heat_loss_coefficient = 0.12
        wrapper.thermal_model.outlet_effectiveness = 0.83
        wrapper._log_multi_horizon_predictions = Mock()
        wrapper._current_features = {"inlet_temp": 25.3, "delta_t": 3.0}
        wrapper._get_forecast_conditions = Mock(
            return_value=(0.0, 0.0, [0.0] * 24, [0.0] * 24)
        )
        with patch.object(config, "TRAJECTORY_PREDICTION_ENABLED", False):
            return wrapper._calculate_required_outlet_temp(
                current_indoor=22.6,
                target_indoor=22.5,
                outdoor_temp=0.0,
                thermal_features={"pv_power": 0.0},
            )

    def test_flat_objective_is_pulled_towards_base_curve(self, wrapper):
        result = self._run(wrapper, slope=0.03)
        assert wrapper._search_sensitivity == pytest.approx(0.03, abs=1e-6)
        assert 25.0 < result < 29.5  # unregularised zero crossing is 30 °C

    def test_well_conditioned_search_is_unchanged(self, wrapper, monkeypatch):
        monkeypatch.setattr(config, "OUTLET_REFERENCE_ALWAYS_ACTIVE", False)
        result = self._run(wrapper, slope=0.5)
        assert result == pytest.approx(30.0, abs=0.1)

    def test_always_active_band_limits_well_conditioned_search(
        self, wrapper, monkeypatch
    ):
        monkeypatch.setattr(config, "OUTLET_REFERENCE_ALWAYS_ACTIVE", True)
        result = self._run(wrapper, slope=0.5)
        assert result < 29.5

    def _run_directional(
        self, wrapper, monkeypatch, response, inlet=25.0,
        verify=False, bounds=(24.0, 35.0),
    ):
        monkeypatch.setattr(config, "get_outlet_bounds", lambda mode: bounds)
        monkeypatch.setattr(config, "TRAJECTORY_PREDICTION_ENABLED", verify)
        monkeypatch.setattr(config, "TRAJECTORY_SEARCH_ERROR_MODE", "horizon_end")
        monkeypatch.setattr(config, "TRAJECTORY_STEPS", 4)
        monkeypatch.setattr(config, "OUTLET_REFERENCE_ENABLED", True)
        monkeypatch.setattr(config, "OUTLET_REFERENCE_ALWAYS_ACTIVE", True)
        monkeypatch.setattr(config, "OUTLET_REFERENCE_BAND_K", 2.0)
        monkeypatch.setattr(config, "OUTLET_REFERENCE_LAMBDA", 0.01)
        monkeypatch.setattr(
            "src.model_wrapper.reference_outlet", lambda *args: 26.5
        )
        wrapper._climate_mode = "heating"
        wrapper._current_indoor = 23.23
        wrapper._current_features = {"inlet_temp": inlet, "delta_t": 2.68}
        wrapper._log_multi_horizon_predictions = Mock()
        wrapper._get_forecast_conditions = Mock(
            return_value=(0.0, 0.0, [0.0] * 4, [0.0] * 4)
        )
        wrapper.thermal_model.predict_thermal_trajectory = Mock(
            side_effect=lambda **kw: {
                "trajectory": [response(kw["outlet_temp"])] * 24
            }
        )
        wrapper.thermal_model.predict_equilibrium_temperature = Mock()
        return wrapper._calculate_required_outlet_temp(
            current_indoor=23.23, target_indoor=22.5, outdoor_temp=0.0,
            thermal_features={"pv_power": 0.0},
        )

    def test_flat_overshoot_keeps_lower_bound(self, wrapper, monkeypatch):
        result = self._run_directional(
            wrapper, monkeypatch, lambda outlet: 23.2
        )
        assert wrapper._search_sensitivity == 0.0
        assert result == 24.0

    def test_flat_undershoot_does_not_lower_best(self, wrapper, monkeypatch):
        result = self._run_directional(
            wrapper, monkeypatch, lambda outlet: 22.0
        )
        assert wrapper._search_sensitivity == 0.0
        assert result >= 24.0

    def test_undershoot_plateau_does_not_pull_best_down(
        self, wrapper, monkeypatch
    ):
        result = self._run_directional(
            wrapper, monkeypatch,
            lambda outlet: 22.0 if outlet >= 30.0 else 21.0,
            inlet=None,
        )
        assert wrapper._search_sensitivity == 0.0
        assert result == 35.0

    @pytest.mark.parametrize("error", [-0.005, 0.0, 0.005])
    def test_within_tolerance_keeps_symmetric_band(
        self, wrapper, monkeypatch, error
    ):
        with patch(
            "src.model_wrapper.pick_regularized", wraps=pick_regularized
        ) as pick:
            result = self._run_directional(
                wrapper, monkeypatch, lambda outlet: 22.5 + error
            )
        assert pick.call_args.args[3:] == (24.5, 28.5)
        assert result == pytest.approx(26.5)

    def test_normal_sensitivity_keeps_symmetric_band(
        self, wrapper, monkeypatch
    ):
        with patch(
            "src.model_wrapper.pick_regularized", wraps=pick_regularized
        ) as pick:
            result = self._run_directional(
                wrapper, monkeypatch,
                lambda outlet: 22.5 + 0.3 * (outlet - 26.5),
            )
        assert wrapper._search_sensitivity == pytest.approx(0.3)
        assert pick.call_args.args[3:] == (24.5, 28.5)
        assert result == pytest.approx(26.5)

    @pytest.mark.parametrize("end,side,error", [
        (23.2, "lower", "+0.700"), (22.0, "upper", "-0.500"),
    ])
    def test_collapsed_bound_search_logs_error_without_info_convergence(
        self, wrapper, monkeypatch, caplog, end, side, error
    ):
        with caplog.at_level("DEBUG"):
            self._run_directional(wrapper, monkeypatch, lambda outlet: end)
        collapsed = [
            record for record in caplog.records
            if "range collapsed" in record.getMessage()
        ]
        assert collapsed
        assert all(record.levelname == "DEBUG" for record in collapsed)
        assert any(
            record.levelname == "INFO"
            and f"search at {side} bound, end_error={error}" in record.getMessage()
            for record in caplog.records
        )

    def test_interior_discontinuity_does_not_log_a_false_bound(
        self, wrapper, monkeypatch, caplog
    ):
        with caplog.at_level("DEBUG"):
            self._run_directional(
                wrapper, monkeypatch,
                lambda outlet: 22.0 if outlet < 27.0 else 23.0,
            )
        collapsed = [
            record for record in caplog.records
            if "range collapsed" in record.getMessage()
        ]
        assert collapsed
        assert all(record.levelname == "DEBUG" for record in collapsed)
        assert "search at lower bound" not in caplog.text
        assert "search at upper bound" not in caplog.text

    def test_fd_result_logs_raw_and_active_lower_bound(
        self, wrapper, monkeypatch, caplog
    ):
        monkeypatch.setattr(config, "HEATING_CORRECTION_MODE", "physics")
        monkeypatch.setattr(config, "PV_TRAJ_FORECAST_MODE_ENABLED", False)
        with caplog.at_level("INFO"):
            result = self._run_directional(
                wrapper, monkeypatch, lambda outlet: 23.2,
                verify=True, bounds=(23.5, 35.0),
            )
        assert result == 24.0
        assert "outlet 23.5°C, clamped to 24.0°C" in caplog.text


class TestOperationalStatePersistence:
    def test_keys_missing_in_old_state_files_are_persisted(self, tmp_path):
        from src.unified_thermal_state import ThermalStateManager

        manager = ThermalStateManager(str(tmp_path / "state.json"))
        manager.state["operational_state"].pop(
            "setpoint_hold_cycles_remaining", None
        )
        manager.update_operational_state(
            setpoint_hold_cycles_remaining=3,
            last_climate_mode="heating",
            last_target_indoor_temp=22.5,
            last_predicted_indoor=22.4,
        )
        op = manager.get_operational_state()
        assert op["setpoint_hold_cycles_remaining"] == 3
        assert op["last_climate_mode"] == "heating"
        assert op["last_target_indoor_temp"] == 22.5
        # Learning must re-predict with the applied outlet.
        assert "last_predicted_indoor" not in op

    def test_cooling_manager_persists_hold_cycles(self, tmp_path):
        from src.unified_thermal_state_cooling import (
            CoolingThermalStateManager,
        )

        manager = CoolingThermalStateManager(str(tmp_path / "cool.json"))
        manager.update_operational_state(setpoint_hold_cycles_remaining=2)
        assert (
            manager.get_operational_state()["setpoint_hold_cycles_remaining"]
            == 2
        )


class TestControlQualityMetrics:
    def _metrics(self):
        from src.prediction_metrics import PredictionMetrics

        m = PredictionMetrics(state_manager=Mock())
        m._save_to_state = Mock()
        m.predictions.clear()
        return m

    def test_reports_outlet_steps_and_separates_target_changes(self):
        m = self._metrics()
        rows = [
            (26.0, 0.0, 0.0, 0.02),
            (30.0, 1.0, 0.0, 0.04),
            (26.0, -1.0, 0.5, 0.40),
        ]
        for outlet, deviation, target_change, error in rows:
            m.add_prediction(
                predicted=22.0,
                actual=22.0 + error,
                context={
                    "outlet_temp": outlet,
                    "outlet_applied_vs_computed_k": deviation,
                    "target_temp_change_k": target_change,
                },
            )
        quality = m._calculate_control_quality()
        assert quality["outlet_step_max"] == pytest.approx(4.0)
        assert quality["outlet_step_mean"] == pytest.approx(4.0)
        assert quality["applied_vs_computed_mean"] == pytest.approx(2 / 3)
        assert quality["mae_steady_target"] == pytest.approx(0.03)
        assert quality["mae_target_change"] == pytest.approx(0.40)

    def test_missing_context_yields_none(self):
        quality = self._metrics()._calculate_control_quality()
        assert quality["outlet_step_mean"] is None
        assert quality["mae_target_change"] is None
