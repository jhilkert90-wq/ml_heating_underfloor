"""Tests for the persistent trajectory level-bias tracker."""

import json
import math
from types import SimpleNamespace

import pytest

from src import config
from src import trajectory_bias as tb


class FakeStateManager:
    """Minimal stand-in for ThermalStateManager (operational state only)."""

    def __init__(self, state_file):
        self.state_file = str(state_file)
        self.operational = {}

    def get_operational_state(self):
        return dict(self.operational)

    def update_operational_state(self, **kwargs):
        self.operational.update(kwargs)


class SyntheticRoom:
    """First-order room whose true equilibrium is TRUE_BIAS below the model's."""

    TAU_H = 4.0
    STEP_MIN = 10

    def __init__(self, true_bias=-1.0, t0=22.2):
        self.true_bias = true_bias
        self.temp = t0

    @staticmethod
    def eq(outlet, bias):
        return 22.0 + 0.6 * (outlet - 28.0) + bias

    def simulate_fn(self):
        t_start = self.temp

        def simulate(outlet, bias):
            temp, out = t_start, []
            k = 1.0 - math.exp(-(self.STEP_MIN / 60.0) / self.TAU_H)
            for _ in range(36):
                temp += (self.eq(outlet, bias) - temp) * k
                out.append(temp)
            return out

        return simulate

    def advance(self, outlet):
        k = 1.0 - math.exp(-(self.STEP_MIN / 60.0) / self.TAU_H)
        self.temp += (self.eq(outlet, self.true_bias) - self.temp) * k


@pytest.fixture(autouse=True)
def _bias_config(monkeypatch):
    monkeypatch.setattr(config, "TRAJECTORY_BIAS_MODE", "shadow")
    monkeypatch.setattr(config, "TRAJECTORY_BIAS_ALPHA", 0.3)
    monkeypatch.setattr(config, "TRAJECTORY_BIAS_CAP_K", 1.5)
    monkeypatch.setattr(config, "TRAJECTORY_BIAS_MIN_SAMPLES", 3)
    monkeypatch.setattr(config, "TRAJECTORY_BIAS_FIT_LEAD_H", 1.0)
    # Legacy spacing (no overlap); the faster default is tested explicitly.
    monkeypatch.setattr(config, "TRAJECTORY_BIAS_FIT_SPACING_H", 1.0)
    monkeypatch.setattr(config, "TRAJECTORY_BIAS_STALE_H", 3.0)
    monkeypatch.setattr(config, "TRAJECTORY_BIAS_DECAY_TAU_H", 12.0)
    monkeypatch.setattr(config, "TRAJECTORY_BIAS_WHATIF", True)
    monkeypatch.setattr(config, "TRAJECTORY_BIAS_LOG_FILE", "")
    monkeypatch.setattr(config, "TRAJECTORY_BIAS_LOG_MAX_MB", 20.0)


def _run(tracker, room, cycles, outlet=28.0, model=None, start=1_000_000.0,
         hp_on=True, fireplace=False):
    now = start
    for n in range(cycles):
        tracker.begin_cycle(now, room.temp, hp_on, fireplace, model=model, cycle=n)
        sim = {
            "simulate": room.simulate_fn(),
            "target": 22.7,
            "step_min": room.STEP_MIN,
            "bounds": (24.0, 35.0),
        }
        info = {"cycle": n, "indoor": room.temp, "target": 22.3,
                "outlet_published": outlet, "outlet_calc": outlet,
                "hp_on": hp_on, "fireplace_on": fireplace}
        tracker.record_cycle(now, sim, info)
        tracker.persist()
        room.advance(outlet)
        now += 600.0
    return now


def _rows(path):
    with open(path, encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


# --- pure helpers --------------------------------------------------------
def test_lead_values_interpolates_and_is_horizon_independent():
    traj = [22.0 + 0.1 * (i + 1) for i in range(12)]  # 10 min steps, 2 h
    values = tb.lead_values(22.0, traj, 10)
    assert values["1"] == pytest.approx(22.6)
    assert values["0.5"] == pytest.approx(22.3)
    assert values["2"] == pytest.approx(23.2)
    assert "3" not in values  # beyond the horizon -> omitted, not extrapolated
    # a longer horizon does not change the shared lead values
    longer = tb.lead_values(22.0, traj + [24.0] * 20, 10)
    assert longer["1"] == pytest.approx(values["1"])
    assert "3" in longer


def test_interpolate_obs_rejects_gaps():
    obs = [[0.0, 22.0, 1, 0], [600.0, 22.2, 1, 0], [4000.0, 23.0, 1, 0]]
    assert tb.interpolate_obs(obs, 300.0) == pytest.approx(22.1)
    assert tb.interpolate_obs(obs, 2000.0) is None  # gap > 45 min
    assert tb.interpolate_obs(obs, 9000.0) is None  # outside


def test_bisect_outlet_and_bounds():
    room = SyntheticRoom(t0=22.0)
    sim = room.simulate_fn()
    outlet, status = tb.bisect_outlet(sim, 0.0, 22.7, 24.0, 35.0)
    assert status == "ok"
    assert sim(outlet, 0.0)[-1] == pytest.approx(22.7, abs=0.02)
    _, status_hi = tb.bisect_outlet(sim, 0.0, 40.0, 24.0, 35.0)
    assert status_hi == "upper_bound"
    _, status_lo = tb.bisect_outlet(sim, 0.0, 10.0, 24.0, 35.0)
    assert status_lo == "lower_bound"


# --- learning --------------------------------------------------------------
def test_bias_is_learned_from_one_hour_residuals(tmp_path):
    manager = FakeStateManager(tmp_path / "unified_thermal_state.json")
    tracker = tb.TrajectoryBiasTracker(manager)
    room = SyntheticRoom(true_bias=-1.0)
    _run(tracker, room, cycles=120)
    assert tracker.delta_est == pytest.approx(-1.0, abs=0.05)
    assert tracker.n_fit >= 3


def test_cap_limits_learned_offset(tmp_path):
    manager = FakeStateManager(tmp_path / "unified_thermal_state.json")
    tracker = tb.TrajectoryBiasTracker(manager)
    room = SyntheticRoom(true_bias=-4.0)
    _run(tracker, room, cycles=40)
    assert tracker.delta_est == pytest.approx(-1.5, abs=1e-6)
    assert tracker.delta_used() == pytest.approx(-1.5, abs=1e-6)


def test_no_correction_before_min_samples(tmp_path):
    manager = FakeStateManager(tmp_path / "unified_thermal_state.json")
    tracker = tb.TrajectoryBiasTracker(manager)
    _run(tracker, SyntheticRoom(), cycles=5)
    assert tracker.n_fit == 0
    assert tracker.delta_used() == 0.0


def test_fireplace_windows_are_not_used_for_fitting(tmp_path):
    manager = FakeStateManager(tmp_path / "unified_thermal_state.json")
    tracker = tb.TrajectoryBiasTracker(manager, log_path=str(tmp_path / "x.jsonl"))
    _run(tracker, SyntheticRoom(), cycles=20, fireplace=True)
    assert tracker.n_fit == 0
    assert tracker.delta_est == 0.0


def test_hp_off_windows_are_not_learned_without_unnoticed_cooling(tmp_path):
    manager = FakeStateManager(tmp_path / "unified_thermal_state.json")
    tracker = tb.TrajectoryBiasTracker(manager, log_path=str(tmp_path / "x.jsonl"))
    # HP off while the room stays above the target
    _run(tracker, SyntheticRoom(true_bias=0.0, t0=23.4), cycles=20, hp_on=False)
    assert tracker.n_fit == 0
    rows = [r for r in _rows(tracker.log_path) if r["type"] == "resolved"]
    assert rows and {r["skip_reason"] for r in rows} == {"hp_off"}


def test_setpoint_change_excludes_window(tmp_path):
    manager = FakeStateManager(tmp_path / "unified_thermal_state.json")
    tracker = tb.TrajectoryBiasTracker(manager)
    room = SyntheticRoom()
    now = _run(tracker, room, cycles=2, outlet=28.0)
    # jump the setpoint by 3 K for the following hour
    _run(tracker, room, cycles=8, outlet=31.0, start=now)
    rows = [r for r in _rows(tracker.log_path) if r["type"] == "resolved"]
    assert any(r["skip_reason"] == "setpoint_changed" for r in rows)


def test_stale_offset_decays(tmp_path):
    manager = FakeStateManager(tmp_path / "unified_thermal_state.json")
    tracker = tb.TrajectoryBiasTracker(manager)
    now = _run(tracker, SyntheticRoom(true_bias=-1.0), cycles=25)
    before = tracker.delta_est
    # 6 h without valid samples (fireplace): decay starts after STALE_H
    room = SyntheticRoom(true_bias=-1.0)
    _run(tracker, room, cycles=36, start=now, fireplace=True)
    assert abs(tracker.delta_est) < abs(before)


# --- persistence + log -------------------------------------------------------
def test_state_roundtrip_survives_restart(tmp_path):
    manager = FakeStateManager(tmp_path / "unified_thermal_state.json")
    tracker = tb.TrajectoryBiasTracker(manager)
    _run(tracker, SyntheticRoom(true_bias=-1.0), cycles=20)
    stored = manager.operational[tb.STATE_KEY]
    assert stored["version"] == tb.SCHEMA_VERSION
    json.dumps(stored)  # JSON serialisable
    restarted = tb.TrajectoryBiasTracker(manager)
    assert restarted.delta_est == pytest.approx(tracker.delta_est)
    assert restarted.n_fit == tracker.n_fit
    assert len(restarted.state["pending"]) == len(tracker.state["pending"])


def test_corrupt_state_is_ignored(tmp_path):
    manager = FakeStateManager(tmp_path / "unified_thermal_state.json")
    manager.operational[tb.STATE_KEY] = {"version": 99, "delta_eq_k": "garbage"}
    tracker = tb.TrajectoryBiasTracker(manager)
    assert tracker.delta_est == 0.0


def test_log_is_written_next_to_state_file_with_both_row_types(tmp_path):
    manager = FakeStateManager(tmp_path / "unified_thermal_state.json")
    tracker = tb.TrajectoryBiasTracker(manager)
    assert tracker.log_path == str(tmp_path / tb.LOG_FILE_NAME)
    _run(tracker, SyntheticRoom(true_bias=-1.0), cycles=120)
    rows = _rows(tracker.log_path)
    cycles = [r for r in rows if r["type"] == "cycle"]
    resolved = [r for r in rows if r["type"] == "resolved"]
    assert len(cycles) == 120 and resolved
    last = cycles[-1]
    for key in ("raw", "corr", "sens", "outlet_published", "outlet_no_bias",
                "outlet_with_bias", "delta_used", "n_fit", "horizon_h"):
        assert key in last
    # bias lowers the model equilibrium -> the biased request must be higher
    assert last["outlet_with_bias"] > last["outlet_no_bias"] + 1.0
    fit_rows = [r for r in resolved if r["used_in_fit"]]
    assert fit_rows and all(r["lead_h"] == 1.0 for r in fit_rows)
    late = [r for r in resolved if r["lead_h"] == 1.0 and r["n_fit"] > 10][-1]
    assert abs(late["e_corr"]) < abs(late["e_raw"])


def test_log_rotates(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "TRAJECTORY_BIAS_LOG_MAX_MB", 0.001)
    manager = FakeStateManager(tmp_path / "unified_thermal_state.json")
    tracker = tb.TrajectoryBiasTracker(manager)
    _run(tracker, SyntheticRoom(), cycles=20)
    assert (tmp_path / (tb.LOG_FILE_NAME + ".1")).exists()


def test_missing_simulator_is_logged_not_raised(tmp_path):
    manager = FakeStateManager(tmp_path / "unified_thermal_state.json")
    tracker = tb.TrajectoryBiasTracker(manager)
    tracker.record_cycle(1.0, None, {"cycle": 1, "indoor": 22.0, "outlet_published": 28.0})
    assert _rows(tracker.log_path)[-1]["skipped"] == "no_simulator"


# --- modes ---------------------------------------------------------------
@pytest.mark.parametrize("mode,expect_applied", [("shadow", False), ("apply", True)])
def test_mode_controls_model_offset(tmp_path, monkeypatch, mode, expect_applied):
    monkeypatch.setattr(config, "TRAJECTORY_BIAS_MODE", mode)
    manager = FakeStateManager(tmp_path / "unified_thermal_state.json")
    tracker = tb.TrajectoryBiasTracker(manager)
    model = SimpleNamespace(eq_bias_k=0.0)
    room = SyntheticRoom(true_bias=-1.0)
    now = _run(tracker, room, cycles=25, model=model)
    tracker.begin_cycle(now, room.temp, True, False, model=model)
    if expect_applied:
        assert model.eq_bias_k == pytest.approx(tracker.delta_used())
        assert model.eq_bias_k < -0.5
    else:
        assert model.eq_bias_k == 0.0
        assert tracker.delta_used() < -0.5  # still learned + logged


# --- integration with the real trajectory model ----------------------------
def test_trajectory_model_applies_eq_bias_only_in_heating():
    from src.thermal_equilibrium_model import ThermalEquilibriumModel

    model = ThermalEquilibriumModel()
    model.orchestrator = None
    kwargs = dict(
        current_indoor=22.2, target_indoor=22.7, outlet_temp=28.3,
        outdoor_temp=[-1.5] * 5, time_horizon_hours=4, time_step_minutes=10,
        pv_power=0.0, pv_forecasts=[0.0] * 5, inlet_temp=25.6,
        delta_t_floor=2.6, climate_mode="heating",
    )
    base = model.predict_thermal_trajectory(**kwargs)["trajectory"]
    model.eq_bias_k = -1.0
    via_attr = model.predict_thermal_trajectory(**kwargs)["trajectory"]
    explicit_zero = model.predict_thermal_trajectory(**kwargs, eq_bias_k=0.0)["trajectory"]
    assert via_attr[-1] < base[-1] - 0.1
    assert explicit_zero == pytest.approx(base)
    cooling = dict(kwargs, climate_mode="cooling", outlet_temp=18.0, delta_t_floor=-2.0)
    model.eq_bias_k = 0.0
    c0 = model.predict_thermal_trajectory(**cooling)["trajectory"]
    model.eq_bias_k = -1.0
    c1 = model.predict_thermal_trajectory(**cooling)["trajectory"]
    assert c1 == pytest.approx(c0)


# --- cycle hooks -------------------------------------------------------------
def _hook_ctx(tmp_path, climate_mode="heating"):
    room = SyntheticRoom(true_bias=-1.0)
    wrapper = SimpleNamespace(
        thermal_model=SimpleNamespace(
            eq_bias_k=0.7, thermal_time_constant=4.0, heat_loss_coefficient=0.13,
            outlet_effectiveness=0.7, slab_time_constant_hours=4.0, pv_heat_weight=0.001,
        ),
        _bias_sim=None,
    )
    ctx = SimpleNamespace(
        wrapper=wrapper, state_manager=FakeStateManager(tmp_path / "unified_thermal_state.json"),
        features_dict={"delta_t": 2.5, "indoor_temp_delta_60m": 0.03, "outdoor_temp": -1.0,
                       "pv_now": 900.0, "inlet_temp": 25.6},
        cycle_start_time=2_000_000.0, cycle_number=7, prediction_indoor_temp=room.temp,
        actual_indoor=room.temp, fireplace_on=False, climate_mode=climate_mode,
        effective_shadow_mode=False,
        target_indoor_temp=22.3, applied_outlet_temp=28.0, final_temp=28.0,
        suggested_temp=27.9, outdoor_temp=-1.0, metadata={},
    )
    return ctx, room


def test_cycle_hooks_shadow_mode_log_but_do_not_touch_control(tmp_path):
    from src import cycle_routes

    ctx, room = _hook_ctx(tmp_path)
    cycle_routes.step_trajectory_bias_begin(ctx)
    assert ctx.wrapper.thermal_model.eq_bias_k == 0.0  # reset every cycle
    assert ctx.wrapper._bias_sim is None
    ctx.wrapper._bias_sim = {"simulate": room.simulate_fn(), "target": 22.7,
                             "step_min": 10, "bounds": (24.0, 35.0)}
    cycle_routes.step_trajectory_bias_end(ctx)
    assert tb.STATE_KEY in ctx.state_manager.operational
    rows = _rows(tmp_path / tb.LOG_FILE_NAME)
    assert rows[-1]["type"] == "cycle" and rows[-1]["cycle"] == 7
    assert rows[-1]["params"]["oe"] == pytest.approx(0.7)
    assert rows[-1]["hp_on"] is True


def test_cycle_hooks_skip_cooling_and_off(tmp_path, monkeypatch):
    from src import cycle_routes

    ctx, _ = _hook_ctx(tmp_path, climate_mode="cooling")
    cycle_routes.step_trajectory_bias_begin(ctx)
    cycle_routes.step_trajectory_bias_end(ctx)
    assert not (tmp_path / tb.LOG_FILE_NAME).exists()
    monkeypatch.setattr(config, "TRAJECTORY_BIAS_MODE", "off")
    ctx, _ = _hook_ctx(tmp_path)
    cycle_routes.step_trajectory_bias_begin(ctx)
    cycle_routes.step_trajectory_bias_end(ctx)
    assert not (tmp_path / tb.LOG_FILE_NAME).exists()
    assert ctx.wrapper.thermal_model.eq_bias_k == 0.0


def test_cycle_hooks_never_raise(tmp_path):
    from src import cycle_routes

    ctx, _ = _hook_ctx(tmp_path)
    ctx.state_manager = SimpleNamespace(state_file=str(tmp_path / "s.json"))  # broken manager
    cycle_routes.step_trajectory_bias_begin(ctx)
    cycle_routes.step_trajectory_bias_end(ctx)


# --- review fixes ---------------------------------------------------------------
def test_round_helper_maps_non_finite_to_none():
    assert tb._r(float("nan")) is None
    assert tb._r(float("inf")) is None
    assert tb._r(None) is None
    assert tb._r(1.234567, 2) == 1.23


def test_fit_lead_snaps_to_stored_lead(monkeypatch):
    monkeypatch.setattr(config, "TRAJECTORY_BIAS_FIT_LEAD_H", 1.5)  # not stored
    assert tb.fit_lead_key() in {"1", "2"}
    monkeypatch.setattr(config, "TRAJECTORY_BIAS_FIT_LEAD_H", 1.0)
    assert tb.fit_lead_key() == "1"
    monkeypatch.setattr(config, "TRAJECTORY_BIAS_FIT_LEAD_H", 2.9)
    assert tb.fit_lead_key() == "3"


def test_clock_stepping_backwards_drops_future_entries(tmp_path):
    manager = FakeStateManager(tmp_path / "unified_thermal_state.json")
    tracker = tb.TrajectoryBiasTracker(manager)
    now = _run(tracker, SyntheticRoom(true_bias=-1.0), cycles=8, start=5_000_000.0)
    assert tracker.state["pending"]
    # clock jumps back by a day: stale "future" entries must not linger
    tracker.begin_cycle(now - 86_400.0, 22.2, True, False)
    assert all(p["ts"] <= now - 86_400.0 + 120 for p in tracker.state["pending"])
    assert all(o[0] <= now - 86_400.0 + 120 for o in tracker.state["obs"])
    assert [o[0] for o in tracker.state["obs"]] == sorted(o[0] for o in tracker.state["obs"])


def test_duplicate_timestamp_is_not_appended_twice(tmp_path):
    tracker = tb.TrajectoryBiasTracker(FakeStateManager(tmp_path / "s.json"))
    tracker.begin_cycle(1000.0, 22.0, True, False)
    tracker.begin_cycle(1000.0, 22.1, True, False)
    assert len(tracker.state["obs"]) == 1


def test_not_applied_outlet_is_logged_but_never_learned(tmp_path):
    manager = FakeStateManager(tmp_path / "unified_thermal_state.json")
    tracker = tb.TrajectoryBiasTracker(manager)
    room = SyntheticRoom(true_bias=-1.0)
    now = 1_000_000.0
    for n in range(20):
        tracker.begin_cycle(now, room.temp, True, False, cycle=n)
        sim = {"simulate": room.simulate_fn(), "target": 22.7, "step_min": 10,
               "bounds": (24.0, 35.0)}
        tracker.record_cycle(now, sim, {"cycle": n, "indoor": room.temp,
                                        "outlet_published": 28.0, "hp_on": True,
                                        "fireplace_on": False, "applied": False})
        room.advance(28.0)
        now += 600.0
    assert tracker.n_fit == 0 and tracker.delta_est == 0.0
    resolved = [r for r in _rows(tracker.log_path) if r["type"] == "resolved"]
    assert resolved and {r["skip_reason"] for r in resolved} == {"not_applied"}


def test_whatif_is_not_computed_twice_without_bias(tmp_path):
    manager = FakeStateManager(tmp_path / "unified_thermal_state.json")
    tracker = tb.TrajectoryBiasTracker(manager)
    room = SyntheticRoom()
    calls = []
    inner = room.simulate_fn()

    def counting(outlet, bias):
        calls.append(bias)
        return inner(outlet, bias)

    tracker.record_cycle(
        1.0, {"simulate": counting, "target": 22.7, "step_min": 10, "bounds": (24.0, 35.0)},
        {"cycle": 1, "indoor": room.temp, "outlet_published": 28.0, "hp_on": True},
    )
    row = _rows(tracker.log_path)[-1]
    assert row["outlet_with_bias"] == row["outlet_no_bias"]
    assert all(b in (0.0, tb.PROBE_K) for b in calls)  # no bisection with delta != 0


def test_model_tolerates_invalid_eq_bias_attribute():
    from src.thermal_equilibrium_model import ThermalEquilibriumModel

    model = ThermalEquilibriumModel()
    model.orchestrator = None
    kwargs = dict(
        current_indoor=22.2, target_indoor=22.7, outlet_temp=28.3,
        outdoor_temp=[-1.5] * 5, time_horizon_hours=2, time_step_minutes=10,
        pv_power=0.0, pv_forecasts=[0.0] * 5, inlet_temp=25.6,
        delta_t_floor=2.6, climate_mode="heating",
    )
    base = model.predict_thermal_trajectory(**kwargs)["trajectory"]
    for bad in (None, float("nan"), "abc"):
        model.eq_bias_k = bad
        assert model.predict_thermal_trajectory(**kwargs)["trajectory"] == pytest.approx(base)


def test_real_state_manager_roundtrip_through_file(tmp_path):
    from src.unified_thermal_state import ThermalStateManager

    state_file = tmp_path / "unified_thermal_state.json"
    manager = ThermalStateManager(str(state_file))
    tracker = tb.TrajectoryBiasTracker(manager)
    assert tracker.log_path == str(tmp_path / tb.LOG_FILE_NAME)
    _run(tracker, SyntheticRoom(true_bias=-1.0), cycles=20)
    assert manager.save_state()
    on_disk = json.loads(state_file.read_text())
    assert on_disk["operational_state"][tb.STATE_KEY]["n_fit"] == tracker.n_fit

    reloaded = ThermalStateManager(str(state_file))  # fresh process
    tracker2 = tb.TrajectoryBiasTracker(reloaded)
    assert tracker2.delta_est == pytest.approx(tracker.delta_est)
    assert tracker2.n_fit == tracker.n_fit
    assert len(tracker2.state["pending"]) == len(tracker.state["pending"])


def test_window_with_observation_gap_is_not_used_for_fitting(tmp_path):
    manager = FakeStateManager(tmp_path / "unified_thermal_state.json")
    tracker = tb.TrajectoryBiasTracker(manager, log_path=str(tmp_path / "x.jsonl"))
    room = SyntheticRoom()
    now = _run(tracker, room, cycles=2)
    # blocking (e.g. defrost): no cycles / observations for 40 minutes
    for _ in range(4):
        room.advance(28.0)
    _run(tracker, room, cycles=8, start=now + 3000.0)
    rows = [r for r in _rows(tracker.log_path) if r["type"] == "resolved"]
    gapped = [r for r in rows if r["skip_reason"] == "obs_gap"]
    assert gapped
    assert all(not r["used_in_fit"] for r in gapped)


def test_regime_features_are_logged(tmp_path):
    manager = FakeStateManager(tmp_path / "unified_thermal_state.json")
    tracker = tb.TrajectoryBiasTracker(manager, log_path=str(tmp_path / "x.jsonl"))
    room = SyntheticRoom()
    now = _run(tracker, room, cycles=8, outlet=28.0)
    _run(tracker, room, cycles=10, outlet=29.0, start=now)
    rows = _rows(tracker.log_path)
    cyc = [r for r in rows if r["type"] == "cycle"]
    assert cyc[0]["d_outlet_60"] is None and cyc[0]["sp_age_min"] is None
    assert cyc[11]["d_outlet_60"] == 1.0   # step happened at cycle 8
    assert cyc[11]["sp_age_min"] == 30.0
    assert cyc[-1]["d_outlet_60"] == 0.0
    res = [r for r in rows if r["type"] == "resolved" and r.get("regime")]
    assert res and "d_outlet_60" in res[-1]["regime"]


def test_regular_defrost_gap_is_still_learned(tmp_path):
    """Defrost every ~84 min leaves ~40 min without cycles: that is normal."""
    manager = FakeStateManager(tmp_path / "unified_thermal_state.json")
    tracker = tb.TrajectoryBiasTracker(manager, log_path=str(tmp_path / "x.jsonl"))
    room = SyntheticRoom()
    now = 1_000_000.0
    for _ in range(6):
        now = _run(tracker, room, cycles=4, start=now)
        now += 1800.0  # 40 min between two cycles
        for _ in range(3):
            room.advance(28.0)
    rows = [r for r in _rows(tracker.log_path) if r["type"] == "resolved"]
    assert not any(r["skip_reason"] == "obs_gap" for r in rows)
    assert tracker.n_fit > 0


def test_only_non_overlapping_windows_are_fitted(tmp_path):
    manager = FakeStateManager(tmp_path / "unified_thermal_state.json")
    tracker = tb.TrajectoryBiasTracker(manager)
    _run(tracker, SyntheticRoom(), cycles=37)  # 6 h
    assert tracker.n_fit == 6


def test_low_sensitivity_residuals_get_less_weight():
    strong, _ = tb.update_offset(0.0, 10, -0.3, 0.3, 0.3, 1.5)
    weak, measured = tb.update_offset(0.0, 10, -0.15, 0.15, 0.3, 1.5)
    assert measured == pytest.approx(-1.0)
    assert weak == pytest.approx(strong / 2)


def test_blocked_window_is_not_fitted(tmp_path):
    manager = FakeStateManager(tmp_path / "unified_thermal_state.json")
    tracker = tb.TrajectoryBiasTracker(manager)
    room = SyntheticRoom()
    now = _run(tracker, room, cycles=2)
    tracker.mark_blocked(now)
    _run(tracker, room, cycles=6, start=now + 600.0)
    first = [r for r in _rows(tracker.log_path)
             if r["type"] == "resolved" and r["lead_h"] == 1.0][0]
    assert first["skip_reason"] == "blocked"


def test_offset_is_dropped_after_a_state_reset(tmp_path):
    manager = FakeStateManager(tmp_path / "unified_thermal_state.json")
    tracker = tb.TrajectoryBiasTracker(manager)
    now = _run(tracker, SyntheticRoom(true_bias=-1.0), cycles=40)
    assert tracker.n_fit > 0
    manager.operational.pop(tb.STATE_KEY)
    tracker.begin_cycle(now, 22.0, True, False)
    assert tracker.n_fit == 0 and tracker.delta_est == 0.0


@pytest.mark.parametrize("reasons, marked", [
    (["binary_sensor.defrost_x"], False), (["binary_sensor.dhw_x"], True),
])
def test_only_non_defrost_blocking_is_marked(
    tmp_path, monkeypatch, reasons, marked
):
    from src import cycle_routes

    monkeypatch.setattr(
        config, "DEFROST_STATUS_ENTITY_ID", "binary_sensor.defrost_x"
    )
    ctx, _ = _hook_ctx(tmp_path)
    ctx.blocking_reasons = reasons
    cycle_routes.step_trajectory_bias_blocked(ctx)
    stored = ctx.state_manager.operational.get(tb.STATE_KEY, {})
    assert bool(stored.get("blocked")) is marked


def test_replay_does_not_look_ahead():
    import importlib.util
    from pathlib import Path

    path = Path(__file__).parents[2] / "scripts" / "analyze_trajectory_bias.py"
    spec = importlib.util.spec_from_file_location("analyze_bias", path)
    script = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(script)
    rows = [
        {"made_ts": f"2026-01-01T10:{m:02d}", "ts": f"2026-01-01T11:{m:02d}",
         "e_raw": -0.3, "sens": 0.3}
        for m in (0, 10, 20)
    ]
    # All were made before the first one resolved: no correction anywhere.
    assert script.replay_errors(rows, 0.3, 1.5, 1) == [-0.3] * 3


@pytest.mark.parametrize("start, true_bias, learned", [
    (22.2, -2.5, True),   # cooling below target: the HP has to start again
    (23.4, -1.0, False),  # cooling, but still warm enough (e.g. after PV)
])
def test_hp_off_cooling_is_learned_only_below_target(
    tmp_path, start, true_bias, learned
):
    target = 22.3
    manager = FakeStateManager(tmp_path / "unified_thermal_state.json")
    tracker = tb.TrajectoryBiasTracker(manager)
    room = SyntheticRoom(true_bias=true_bias, t0=start)
    now = 1_000_000.0
    for n in range(14):
        tracker.begin_cycle(now, room.temp, False, False, cycle=n)
        sim = {"simulate": room.simulate_fn(), "target": target,
               "step_min": 10, "bounds": (24.0, 35.0)}
        tracker.record_cycle(now, sim, {
            "cycle": n, "indoor": room.temp, "target": target,
            "outlet_published": 28.0, "hp_on": False, "fireplace_on": False,
        })
        room.advance(28.0)
        now += 600.0
    assert room.temp < start
    if learned:
        # every window after the first hour counts, with full weight
        assert tracker.n_fit >= 5 and tracker.delta_used() < -0.5
    else:
        assert tracker.n_fit == 0 and tracker.delta_used() == 0.0


def test_fit_spacing_allows_two_fits_per_hour(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "TRAJECTORY_BIAS_FIT_SPACING_H", 0.5)
    manager = FakeStateManager(tmp_path / "unified_thermal_state.json")
    tracker = tb.TrajectoryBiasTracker(manager)
    _run(tracker, SyntheticRoom(), cycles=37)  # 6 h
    assert tracker.n_fit == 11


def test_faster_spacing_converges_sooner(tmp_path, monkeypatch):
    results = {}
    for spacing in (1.0, 0.5):
        monkeypatch.setattr(config, "TRAJECTORY_BIAS_FIT_SPACING_H", spacing)
        manager = FakeStateManager(tmp_path / f"s{spacing}" / "state.json")
        tracker = tb.TrajectoryBiasTracker(manager, log_path=str(tmp_path / f"{spacing}.jsonl"))
        _run(tracker, SyntheticRoom(true_bias=-1.0), cycles=25)  # 4 h
        results[spacing] = tracker.delta_est
    assert results[0.5] < results[1.0] < 0.0


def test_spacing_is_capped_at_fit_lead(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "TRAJECTORY_BIAS_FIT_SPACING_H", 5.0)
    manager = FakeStateManager(tmp_path / "unified_thermal_state.json")
    tracker = tb.TrajectoryBiasTracker(manager)
    _run(tracker, SyntheticRoom(), cycles=37)
    assert tracker.n_fit == 6


def test_observe_bridges_blocking_cycles(tmp_path):
    """Observations recorded in blocking cycles avoid the obs_gap skip."""
    manager = FakeStateManager(tmp_path / "unified_thermal_state.json")
    tracker = tb.TrajectoryBiasTracker(manager, log_path=str(tmp_path / "x.jsonl"))
    room = SyntheticRoom()
    now = _run(tracker, room, cycles=2)
    for _ in range(5):  # 50 min defrost: no planning, but the room is measured
        tracker.observe(now, room.temp, hp_on=True)
        room.advance(28.0)
        now += 600.0
    _run(tracker, room, cycles=8, start=now)
    rows = [r for r in _rows(tracker.log_path) if r["type"] == "resolved"]
    assert rows
    assert not any(r["skip_reason"] in ("obs_gap", "no_observation") for r in rows)
    assert tracker.n_fit > 0


def test_observe_ignores_missing_and_duplicate_values(tmp_path):
    manager = FakeStateManager(tmp_path / "unified_thermal_state.json")
    tracker = tb.TrajectoryBiasTracker(manager)
    tracker.observe(1_000_000.0, None, hp_on=True)
    assert tracker.state["obs"] == []
    tracker.observe(1_000_000.0, 22.1, hp_on=False, fireplace_on=True)
    tracker.observe(1_000_000.0, 22.2, hp_on=True)
    assert tracker.state["obs"] == [[1_000_000.0, 22.1, 0, 1]]


@pytest.mark.parametrize("reasons, hp_flag", [
    (["binary_sensor.defrost_x"], 1), (["binary_sensor.dhw_x"], 0),
])
def test_blocking_route_records_observation(tmp_path, monkeypatch, reasons, hp_flag):
    from src import cycle_routes

    monkeypatch.setattr(
        config, "DEFROST_STATUS_ENTITY_ID", "binary_sensor.defrost_x"
    )
    monkeypatch.setattr(config, "INDOOR_TEMP_ENTITY_ID", "sensor.indoor")
    ctx, _ = _hook_ctx(tmp_path)
    ctx.actual_indoor = None
    ctx.blocking_reasons = reasons
    ctx.all_states = {}

    class HA:
        def get_state(self, entity_id, all_states=None, is_binary=False):
            return False if is_binary else "21.9"

    ctx.ha_client = HA()
    cycle_routes.step_trajectory_bias_observe(
        ctx, hp_on=all(r == config.DEFROST_STATUS_ENTITY_ID for r in reasons)
    )
    obs = ctx.state_manager.operational[tb.STATE_KEY]["obs"]
    assert obs == [[2_000_000.0, 21.9, hp_flag, 0]]


def test_observe_hook_skips_cooling(tmp_path):
    from src import cycle_routes

    ctx, _ = _hook_ctx(tmp_path, climate_mode="cooling")
    cycle_routes.step_trajectory_bias_observe(ctx, hp_on=True)
    assert tb.STATE_KEY not in ctx.state_manager.operational
